// sfm_host xpass: offline cross-pass point association on a map dump (S0 diagnostics for the
// streaming whole-scene design: "add cross-pass associations to a desk dump, then rerun the
// oracle").
//
//   sfm_host xpass DUMP IMAGES (--split FRAME | --gap KF) --out OUT [--radius PX] [--max-ham H]
//                  [--ratio R] [--min-votes N] [--max-sep MM] [--only PAIRS] [--truth-scene N]
//                  [--euroc-undistort] [--truth-triangulate [--truth-csv CSV]] [--verify [--verify-px PX]]
//
// IMAGES: a dataset with frames.csv (phone recordings), a frame-cache folder of NNNNNN.jpg
// (synthetic scenes), or a EuRoC cam0 folder (data.csv, data/; with --euroc-undistort the images
// are undistorted with sensor.yaml's distortion and the dump's K, as the replay does).
// --split: the dump's points are split by the dataset frames of the keyframes that observe them:
// pass 1 (every observation before FRAME), pass 2 (every observation at or after it), and mixed
// (already shared; left alone). --gap KF instead pairs an earlier point P with a later point Q
// when Q's first keyframe is more than KF keyframes after P's last, searching P in the
// keyframes that far after it (revisits within one run). Each observation gets an ORB descriptor at its pixel in that keyframe's
// image as stored (upright, size 31). For every pass-2 keyframe, each pass-1 point is projected
// with the dump's poses; the pass-2 points observed in that keyframe within --radius pixels of
// the projection, and within --max-sep mm of the pass-1 point in 3D (default 30), are compared
// by Hamming distance (the smallest over the pass-1 point's
// descriptors). The best is a vote if it is <= --max-ham and < --ratio times the second best.
// --verify adds geometric verification per later keyframe: a PnP RANSAC (--verify-px, default
// 3) of the earlier points against the keyframe's observations of their candidates; keyframes
// with fewer than 8 inliers (or under 20% of the candidates) give no votes, the others vote
// through a guided search, every earlier point projected with the verified pose and matched
// within --verify-px (Hamming and ratio tests as before, no 3D gate).
// A pass-1 point is merged with the pass-2 point that got most of its votes when that is at least
// --min-votes and the choice is mutual: the pass-2 point's observations join the pass-1 point's
// (keyframes it already has are skipped), at the pass-1 point's position, and the pass-2 point
// is removed. Nothing else in the dump changes. sfm_vitime then solves over the merged map.
// OUT.pairs lists the merges (input point ids, votes, both positions, and with --truth-scene the
// true separation); OUT.merged lists each merged point's id in OUT and the keyframes of the
// observations it had (1) and was given (2). --only PAIRS (a .pairs file, or any subset of its
// lines) merges exactly those pairs, skipping the search.
// --truth-scene N (synthetic dumps with truth poses; the scenario's scene number, 0 = the
// default scene): each point's true surface point is the mean of the scene raycasts through its
// observations from the true camera poses, so a merge's true separation tells a correct merge
// (same surface point, within a few mm) from a false one. --truth-triangulate (real recordings
// with ground-truth poses, e.g. EuRoC): each point's true position is instead triangulated from
// its observations through the true poses (linear, then Gauss-Newton); the pixel test below
// applies unchanged, and its "own point" figure shows how well the truth poses fit.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>

#include "mapdump.hpp"
#include "synth.hpp"
#include "trajectory.hpp"

namespace {

int hamming(const cv::Mat& a, const cv::Mat& b) { return (int)cv::norm(a, b, cv::NORM_HAMMING); }

bool frameFiles(const std::string& dir, std::map<int, std::string>& files) {
  std::string line;
  {
    std::ifstream f(dir + "/frames.csv");
    while (std::getline(f, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::stringstream ss(line);
      std::string a, b, c;
      if (!std::getline(ss, a, ',') || !std::getline(ss, b, ',') || !std::getline(ss, c, ',')) continue;
      files[std::atoi(a.c_str())] = dir + "/" + c;
    }
  }
  if (!files.empty()) return true;
  {
    std::ifstream f(dir + "/data.csv");  // EuRoC cam0: timestamp,filename; frame = row
    int k = 0;
    while (std::getline(f, line)) {
      if (line.empty() || line[0] == '#') continue;
      const size_t c = line.find(',');
      if (c == std::string::npos) continue;
      std::string name = line.substr(c + 1);
      while (!name.empty() && (name.back() == '\r' || name.back() == ' ')) name.pop_back();
      files[k++] = dir + "/data/" + name;
    }
  }
  if (!files.empty()) return true;
  for (int k = 0;; k++) {  // frame cache
    char b[32];
    std::snprintf(b, sizeof b, "/%06d.jpg", k);
    std::ifstream t(dir + b);
    if (!t) break;
    files[k] = dir + b;
  }
  return !files.empty();
}

// --truth-csv FILE (EuRoC cam0 folder as IMAGES): replaces the dump's truth poses with ones built
// from a state_groundtruth-format CSV (e.g. OpenVINS's recomputed one) at each keyframe's camera
// timestamp, T_WC = T_WB T_BS(cam0).
bool truthFromCsv(const std::string& csv, const std::string& cam0, mapdump::Dump& d) {
  std::vector<long long> camNs;
  {
    std::ifstream f(cam0 + "/data.csv");
    std::string line;
    while (std::getline(f, line))
      if (!line.empty() && line[0] != '#') camNs.push_back(std::atoll(line.c_str()));
  }
  std::vector<double> Tbs;
  {
    std::ifstream f(cam0 + "/sensor.yaml");
    std::string line, all;
    while (std::getline(f, line)) all += line + " ";
    const size_t a = all.find("T_BS"), b = all.find("data:", a), l = all.find('[', b), r = all.find(']', l);
    if (a == std::string::npos || l == std::string::npos || r == std::string::npos) return false;
    std::stringstream ss(all.substr(l + 1, r - l - 1));
    std::string tok;
    while (std::getline(ss, tok, ',')) Tbs.push_back(std::atof(tok.c_str()));
  }
  if (Tbs.size() != 16 || camNs.empty()) return false;
  const cv::Matx33d R_BC(Tbs[0], Tbs[1], Tbs[2], Tbs[4], Tbs[5], Tbs[6], Tbs[8], Tbs[9], Tbs[10]);
  const cv::Vec3d t_BC(Tbs[3], Tbs[7], Tbs[11]);
  struct G {
    long long t;
    cv::Vec3d p;
    cv::Matx33d R;
  };
  std::vector<G> gt;
  std::ifstream f(csv);
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::vector<double> v;
    std::stringstream ss(line);
    std::string tok;
    long long t = 0;
    for (int c = 0; std::getline(ss, tok, ','); c++) {
      if (c == 0) t = std::atoll(tok.c_str());
      else v.push_back(std::atof(tok.c_str()));
    }
    if (v.size() < 7) continue;
    const double n = std::sqrt(v[3] * v[3] + v[4] * v[4] + v[5] * v[5] + v[6] * v[6]);
    const double w = v[3] / n, x = v[4] / n, y = v[5] / n, z = v[6] / n;
    gt.push_back({t, cv::Vec3d(v[0], v[1], v[2]),
                  cv::Matx33d(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z),
                              1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x),
                              1 - 2 * (x * x + y * y))});
  }
  int n = 0;
  for (mapdump::Keyframe& kf : d.kfs) {
    kf.hasTruth = false;
    if (kf.frame < 0 || kf.frame >= (int)camNs.size()) continue;
    const long long t = camNs[kf.frame];
    auto it = std::upper_bound(gt.begin(), gt.end(), t, [](long long a, const G& b) { return a < b.t; });
    if (it == gt.begin() || it == gt.end()) continue;
    const G &a = *(it - 1), &b = *it;
    if (b.t - a.t > 200000000LL) continue;
    const double u = double(t - a.t) / double(b.t - a.t);
    const cv::Matx33d R_WB = a.R * synth::expSO3(u * synth::logSO3(a.R.t() * b.R));
    const cv::Vec3d p_WB = (1 - u) * a.p + u * b.p;
    const cv::Matx33d R_WC = R_WB * R_BC;
    const cv::Vec3d C = p_WB + R_WB * t_BC;
    kf.truth.R = R_WC.t();
    kf.truth.t = -(kf.truth.R * C);
    kf.hasTruth = true;
    n++;
  }
  std::printf("xpass: truth poses for %d of %zu keyframes from %s\n", n, d.kfs.size(), csv.c_str());
  return n > 0;
}

bool eurocDistortion(const std::string& dir, double D[5]) {
  std::ifstream f(dir + "/sensor.yaml");
  std::string line;
  while (std::getline(f, line)) {
    const size_t a = line.find("distortion_coefficients:");
    if (a == std::string::npos) continue;
    const size_t l = line.find('[', a);
    if (l == std::string::npos) return false;
    for (int i = 0; i < 5; i++) D[i] = 0;
    return std::sscanf(line.c_str() + l + 1, "%lf, %lf, %lf, %lf", &D[0], &D[1], &D[2], &D[3]) == 4;
  }
  return false;
}

}  // namespace

int runXPass(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: sfm_host xpass DUMP DATASET --split FRAME --out OUT [--radius PX] [--max-ham H] "
                         "[--ratio R] [--min-votes N] [--max-sep MM]\n");
    return 2;
  }
  const std::string dumpPath = argv[2], dataset = argv[3];
  std::string out;
  int split = -1, gap = -1, maxHam = 50, minVotes = 2, truthScene = -1;
  bool truthTri = false, verify = false;
  std::string truthCsv;
  double verifyPx = 3.0;
  double radius = 16, ratio = 0.8, maxSep = 0.03;
  std::string only;
  bool eurocUndistort = false;
  for (int i = 4; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    if (a == "--split") split = std::atoi(next().c_str());
    else if (a == "--out") out = next();
    else if (a == "--radius") radius = std::atof(next().c_str());
    else if (a == "--max-ham") maxHam = std::atoi(next().c_str());
    else if (a == "--ratio") ratio = std::atof(next().c_str());
    else if (a == "--min-votes") minVotes = std::atoi(next().c_str());
    else if (a == "--max-sep") maxSep = 1e-3 * std::atof(next().c_str());
    else if (a == "--gap") gap = std::atoi(next().c_str());
    else if (a == "--only") only = next();
    else if (a == "--truth-scene") truthScene = std::atoi(next().c_str());
    else if (a == "--truth-triangulate") truthTri = true;
    else if (a == "--verify") verify = true;
    else if (a == "--truth-csv") truthCsv = next();
    else if (a == "--verify-px") verifyPx = std::atof(next().c_str());
    else if (a == "--euroc-undistort") eurocUndistort = true;
    else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }
  mapdump::Dump d;
  std::string err;
  if ((split < 0) == (gap < 0) || out.empty() || !mapdump::load(dumpPath, d, &err)) {
    std::fprintf(stderr, "xpass: need DUMP, one of --split and --gap, and --out (%s)\n", err.c_str());
    return 2;
  }
  std::map<int, std::string> files;
  if (!frameFiles(dataset, files)) {
    std::fprintf(stderr, "xpass: no frames.csv, data.csv or frame cache in %s\n", dataset.c_str());
    return 2;
  }
  if (!truthCsv.empty() && !truthFromCsv(truthCsv, dataset, d)) {
    std::fprintf(stderr, "xpass: cannot build truth poses from %s and %s\n", truthCsv.c_str(), dataset.c_str());
    return 2;
  }
  double distortion[5] = {0, 0, 0, 0, 0};
  if (eurocUndistort && !eurocDistortion(dataset, distortion)) {
    std::fprintf(stderr, "xpass: no distortion_coefficients in %s/sensor.yaml\n", dataset.c_str());
    return 2;
  }
  const int K = (int)d.kfs.size(), N = (int)d.pts.size();

  // Descriptors per observation, computed keyframe by keyframe.
  std::vector<std::vector<cv::Mat>> desc(N);
  std::vector<std::vector<int>> obsAt(K);  // point ids observed in each keyframe
  for (int i = 0; i < N; i++) {
    desc[i].resize(d.pts[i].kf.size());
    for (int j : d.pts[i].kf) obsAt[j].push_back(i);
  }
  cv::Ptr<cv::ORB> orb = cv::ORB::create(500, 1.2f, 1, 31, 0, 2, cv::ORB::HARRIS_SCORE, 31);
  for (int k = 0; k < K; k++) {
    auto it = files.find(d.kfs[k].frame);
    if (it == files.end()) continue;
    cv::Mat img = cv::imread(it->second, cv::IMREAD_GRAYSCALE);
    if (img.empty()) continue;
    if (eurocUndistort) {
      const cv::Matx33d Km = d.K.K();
      cv::Mat u;
      cv::undistort(img, u, Km, cv::Mat(1, 5, CV_64F, distortion), Km);
      img = u;
    }
    std::vector<cv::KeyPoint> kps;
    std::vector<std::pair<int, int>> who;  // (point, observation index)
    for (int i : obsAt[k]) {
      const mapdump::Point& p = d.pts[i];
      for (size_t j = 0; j < p.kf.size(); j++)
        if (p.kf[j] == k) {
          cv::KeyPoint kp(p.px[j], 31.f, 0.f);
          kp.class_id = (int)who.size();
          kps.push_back(kp);
          who.push_back({i, (int)j});
        }
    }
    cv::Mat D;
    orb->compute(img, kps, D);  // drops keypoints too near the border
    for (size_t r = 0; r < kps.size(); r++) {
      const auto& w = who[kps[r].class_id];
      desc[w.first][w.second] = D.row((int)r).clone();
    }
  }

  // Pass of each point (--split), or its keyframe span (--gap).
  std::vector<int> pass(N, 0), kfLo(N, K), kfHi(N, -1);
  int n1 = 0, n2 = 0, nMixed = 0;
  for (int i = 0; i < N; i++) {
    bool a = false, b = false;
    for (int j : d.pts[i].kf) {
      kfLo[i] = std::min(kfLo[i], j);
      kfHi[i] = std::max(kfHi[i], j);
      if (split >= 0) (d.kfs[j].frame < split ? a : b) = true;
    }
    if (split < 0) continue;
    pass[i] = a && b ? 3 : a ? 1 : 2;
    (pass[i] == 1 ? n1 : pass[i] == 2 ? n2 : nMixed)++;
  }
  // Whether point i may be searched in keyframe k, and point q (observed in k) may be its partner.
  auto searchIn = [&](int i, int k) { return split >= 0 ? pass[i] == 1 && d.kfs[k].frame >= split : k > kfHi[i] + gap; };
  auto partner = [&](int i, int q) { return split >= 0 ? pass[q] == 2 : kfLo[q] > kfHi[i] + gap; };

  // True surface points (--truth-scene).
  std::vector<cv::Vec3d> trueX(N, cv::Vec3d(NAN, NAN, NAN));
  std::vector<double> trueSpread(N, NAN);
  // Triangulation through the true poses of point p's observations whose keyframe passes `use`.
  auto triangulate = [&](const mapdump::Point& p, const std::function<bool(int)>& use, cv::Vec3d& X,
                         double* worstPx) {
      std::vector<std::pair<const sfm::Pose*, cv::Point2d>> v;
      for (size_t j = 0; j < p.kf.size(); j++)
        if (d.kfs[p.kf[j]].hasTruth && use(p.kf[j]))
          v.push_back({&d.kfs[p.kf[j]].truth, cv::Point2d((p.px[j].x - d.K.cx) / d.K.fx, (p.px[j].y - d.K.cy) / d.K.fy)});
      if (v.size() < 2) return false;
      // Linear: minimise sum |(I - b b^T)(X - C)|^2 over the rays.
      cv::Matx33d A = cv::Matx33d::zeros();
      cv::Vec3d rhs(0, 0, 0);
      for (const auto& o : v) {
        cv::Vec3d b = o.first->R.t() * cv::Vec3d(o.second.x, o.second.y, 1.0);
        b *= 1.0 / cv::norm(b);
        const cv::Matx33d M = cv::Matx33d::eye() - b * b.t();
        A += M;
        rhs += M * o.first->center();
      }
      if (!cv::solve(A, rhs, X, cv::DECOMP_SVD)) return false;
      for (int it = 0; it < 5; it++) {  // Gauss-Newton on the normalised reprojection error
        cv::Matx33d H = cv::Matx33d::zeros();
        cv::Vec3d g(0, 0, 0);
        bool ok = true;
        for (const auto& o : v) {
          const cv::Vec3d c = o.first->apply(X);
          if (c[2] < 1e-3) {
            ok = false;
            break;
          }
          const cv::Vec2d r(c[0] / c[2] - o.second.x, c[1] / c[2] - o.second.y);
          const cv::Matx23d Jc(1 / c[2], 0, -c[0] / (c[2] * c[2]), 0, 1 / c[2], -c[1] / (c[2] * c[2]));
          const cv::Matx23d J = Jc * o.first->R;
          H += J.t() * J;
          g += J.t() * r;
        }
        cv::Vec3d dx;
        if (!ok || !cv::solve(H, -g, dx, cv::DECOMP_SVD)) break;
        X += dx;
      }
      double sp = 0;
      for (const auto& o : v) {
        const cv::Vec3d c = o.first->apply(X);
        sp = std::max(sp, cv::norm(cv::Vec2d(d.K.fx * (c[0] / c[2] - o.second.x), d.K.fy * (c[1] / c[2] - o.second.y))));
      }
      if (worstPx) *worstPx = sp;
      return true;
  };
  if (truthTri) {
    std::vector<double> spreads, cross;
    for (int i = 0; i < N; i++) {
      cv::Vec3d X;
      double sp;
      if (!triangulate(d.pts[i], [](int) { return true; }, X, &sp)) continue;
      trueX[i] = X;
      trueSpread[i] = sp;
      spreads.push_back(sp);
      // Baseline for the cross-visit pixel test: points the scanner itself kept across a gap
      // (--gap), triangulated from their early observations and checked in their late ones.
      if (gap < 0 || kfHi[i] - kfLo[i] <= gap) continue;
      const int lo = kfLo[i];
      cv::Vec3d Xe;
      if (!triangulate(d.pts[i], [&](int k) { return k <= lo + gap / 2; }, Xe, nullptr)) continue;
      std::vector<double> e;
      const mapdump::Point& p = d.pts[i];
      for (size_t j = 0; j < p.kf.size(); j++) {
        const mapdump::Keyframe& kf = d.kfs[p.kf[j]];
        cv::Point2d uv;
        if (p.kf[j] <= lo + gap || !kf.hasTruth || !sfm::project(d.K, kf.truth, Xe, uv)) continue;
        e.push_back(cv::norm(uv - cv::Point2d(p.px[j])));
      }
      if (e.empty()) continue;
      std::nth_element(e.begin(), e.begin() + e.size() / 2, e.end());
      cross.push_back(e[e.size() / 2]);
    }
    std::sort(cross.begin(), cross.end());
    if (!cross.empty())
      std::printf("xpass: baseline, the scanner's own points kept across the gap (%zu): early observations' true point "
                  "in the late true cameras p50 %.2f p90 %.2f px, over 3 px %.1f%%\n",
                  cross.size(), cross[cross.size() / 2], cross[cross.size() * 9 / 10],
                  100.0 * (cross.end() - std::upper_bound(cross.begin(), cross.end(), 3.0)) / cross.size());
    std::sort(spreads.begin(), spreads.end());
    if (!spreads.empty())
      std::printf("xpass: points triangulated with the true poses: %zu of %d; largest reprojection error per point p50 "
                  "%.2f p90 %.2f px\n",
                  spreads.size(), N, spreads[spreads.size() / 2], spreads[spreads.size() * 9 / 10]);
  }
  if (truthScene >= 0) {
    const synth::Scene scene =
        truthScene == 0 ? synth::makeScene(7) : synth::makeRoomScene(truthScene, 7);  // as scenario.cpp
    std::vector<double> spreads;
    for (int i = 0; i < N; i++) {
      std::vector<cv::Vec3d> hits;
      const mapdump::Point& p = d.pts[i];
      for (size_t j = 0; j < p.kf.size(); j++) {
        const mapdump::Keyframe& kf = d.kfs[p.kf[j]];
        if (!kf.hasTruth) continue;
        const cv::Vec3d ray((p.px[j].x - d.K.cx) / d.K.fx, (p.px[j].y - d.K.cy) / d.K.fy, 1.0);
        const cv::Vec3d dir = kf.truth.R.t() * (ray / cv::norm(ray)), C = kf.truth.center();
        const double t = scene.raycast(C, dir);
        if (t > 0 && std::isfinite(t)) hits.push_back(C + t * dir);
      }
      if (hits.empty()) continue;
      cv::Vec3d m(0, 0, 0);
      for (const cv::Vec3d& h : hits) m += h;
      m *= 1.0 / hits.size();
      double sp = 0;
      for (const cv::Vec3d& h : hits) sp = std::max(sp, cv::norm(h - m));
      trueX[i] = m;
      trueSpread[i] = sp;
      spreads.push_back(sp);
    }
    std::sort(spreads.begin(), spreads.end());
    if (!spreads.empty())
      std::printf("xpass: true surface points for %zu of %d points; largest raycast spread per point p50 %.1f p90 "
                  "%.1f mm\n",
                  spreads.size(), N, 1e3 * spreads[spreads.size() / 2], 1e3 * spreads[spreads.size() * 9 / 10]);
  }

  // Votes: projection search of earlier points into each later keyframe. best match of point i
  // among the partners observed in keyframe k within `gate` pixels of uv (and, if sep3d > 0, that
  // close in 3D); -1 if the Hamming / ratio tests fail.
  auto bestMatch = [&](int i, int k, const cv::Point2d& uv, double gate, double sep3d, long* nCand) {
    int best = 1 << 20, second = 1 << 20, bestId = -1;
    for (int q : obsAt[k]) {
      if (!partner(i, q)) continue;
      const mapdump::Point& p2 = d.pts[q];
      size_t j = 0;
      while (p2.kf[j] != k) j++;
      if (cv::norm(cv::Point2d(p2.px[j]) - uv) > gate || desc[q][j].empty() ||
          (sep3d > 0 && cv::norm(p2.X - d.pts[i].X) > sep3d))
        continue;
      if (nCand) (*nCand)++;
      int h = 1 << 20;
      for (const cv::Mat& m : desc[i])
        if (!m.empty()) h = std::min(h, hamming(m, desc[q][j]));
      if (h < best) {
        second = best;
        best = h;
        bestId = q;
      } else if (h < second) {
        second = h;
      }
    }
    return bestId >= 0 && best <= maxHam && best < ratio * second ? bestId : -1;
  };
  auto obsPx = [&](int q, int k) {
    const mapdump::Point& p2 = d.pts[q];
    size_t j = 0;
    while (p2.kf[j] != k) j++;
    return cv::Point2d(p2.px[j]);
  };
  std::map<std::pair<int, int>, int> votes;
  long tries = 0, cand = 0;
  int kfSearched = 0, kfVerified = 0;
  long pnpCand = 0, pnpInl = 0, guided = 0;
  for (int k = 0; k < K && only.empty(); k++) {
    std::vector<std::pair<int, int>> m;  // (i, q) candidates in keyframe k
    for (int i = 0; i < N; i++) {
      if (!searchIn(i, k)) continue;
      cv::Point2d uv;
      double z;
      if (!sfm::project(d.K, d.kfs[k].pose, d.pts[i].X, uv, &z) || uv.x < 0 || uv.y < 0 || uv.x >= d.width ||
          uv.y >= d.height)
        continue;
      tries++;
      const int q = bestMatch(i, k, uv, radius, maxSep, &cand);
      if (q >= 0) m.push_back({i, q});
    }
    if (m.empty()) continue;
    kfSearched++;
    if (!verify) {
      for (const auto& c : m) votes[c]++;
      continue;
    }
    // Geometric verification: PnP RANSAC of the earlier points against this keyframe's
    // observations of their candidates (3 px), then a guided search through the verified pose.
    if ((int)m.size() < 8) continue;
    std::vector<cv::Point3d> obj;
    std::vector<cv::Point2d> img;
    for (const auto& c : m) {
      obj.push_back(cv::Point3d(d.pts[c.first].X));
      img.push_back(obsPx(c.second, k));
    }
    cv::Mat rvec, tvec;
    cv::Rodrigues(cv::Mat(d.kfs[k].pose.R), rvec);
    tvec = cv::Mat(d.kfs[k].pose.t).clone();
    std::vector<int> inl;
    pnpCand += (long)m.size();
    if (!cv::solvePnPRansac(obj, img, cv::Mat(d.K.K()), cv::noArray(), rvec, tvec, true, 500, (float)verifyPx, 0.999,
                            inl, cv::SOLVEPNP_ITERATIVE) ||
        (int)inl.size() < std::max(8, (int)(0.2 * m.size())))
      continue;
    kfVerified++;
    pnpInl += (long)inl.size();
    cv::Matx33d R;
    cv::Rodrigues(rvec, R);
    sfm::Pose P;
    P.R = R;
    P.t = cv::Vec3d(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));
    for (int i = 0; i < N; i++) {
      if (!searchIn(i, k)) continue;
      cv::Point2d uv;
      if (!sfm::project(d.K, P, d.pts[i].X, uv) || uv.x < 0 || uv.y < 0 || uv.x >= d.width || uv.y >= d.height)
        continue;
      const int q = bestMatch(i, k, uv, verifyPx, 0, nullptr);
      if (q < 0) continue;
      votes[{i, q}]++;
      guided++;
    }
  }
  if (verify)
    std::printf("xpass: verification: %d of %d keyframes with candidates passed PnP (%ld of %ld candidates inliers "
                "at %.1f px); %ld guided matches\n",
                kfVerified, kfSearched, pnpInl, pnpCand, verifyPx, guided);

  // Mutual majority choice.
  std::map<int, std::pair<int, int>> best1, best2;  // point -> (votes, partner)
  for (const auto& v : votes) {
    auto& a = best1[v.first.first];
    if (v.second > a.first) a = {v.second, v.first.second};
    auto& b = best2[v.first.second];
    if (v.second > b.first) b = {v.second, v.first.first};
  }
  std::vector<std::array<int, 3>> chosen;  // (i, q, votes)
  if (!only.empty()) {
    std::ifstream f(only);
    std::string line;
    while (std::getline(f, line)) {
      int i, q, v;
      if (line.empty() || line[0] == '#' || std::sscanf(line.c_str(), "%d %d %d", &i, &q, &v) != 3) continue;
      if (i >= 0 && i < N && q >= 0 && q < N) chosen.push_back({i, q, v});
    }
  } else {
    for (const auto& b1 : best1) {
      const int i = b1.first, q = b1.second.second;
      if (b1.second.first >= minVotes && best2[q].second == i) chosen.push_back({i, q, b1.second.first});
    }
  }
  const mapdump::Dump in = d;
  // Largest angle between two of a point's viewing rays (live poses): its depth's conditioning.
  auto parallax = [&](const mapdump::Point& p) {
    double best = 0;
    for (size_t a = 0; a < p.kf.size(); a++)
      for (size_t b = a + 1; b < p.kf.size(); b++) {
        const cv::Vec3d u = p.X - in.kfs[p.kf[a]].pose.center(), v = p.X - in.kfs[p.kf[b]].pose.center();
        best = std::max(best, std::acos(std::max(-1.0, std::min(1.0, u.dot(v) / (cv::norm(u) * cv::norm(v))))));
      }
    return best * 180 / CV_PI;
  };
  std::vector<bool> removed(N, false), grown(N, false);
  std::vector<std::vector<int>> given(N);
  std::vector<double> sep, tsep;
  int merged = 0, added = 0, falseMerges = 0, falsePx = 0;
  std::vector<double> pxErr, selfErr;
  // Median distance (px) between q's observations and the true projections of point i's true
  // surface point through q's true cameras: about the tracking noise for a correct merge.
  auto truePx = [&](const cv::Vec3d& X, const mapdump::Point& q) {
    std::vector<double> e;
    for (size_t j = 0; j < q.kf.size(); j++) {
      const mapdump::Keyframe& kf = d.kfs[q.kf[j]];
      cv::Point2d uv;
      if (!kf.hasTruth || !sfm::project(d.K, kf.truth, X, uv)) continue;
      e.push_back(cv::norm(uv - cv::Point2d(q.px[j])));
    }
    if (e.empty()) return -1.0;
    std::nth_element(e.begin(), e.begin() + e.size() / 2, e.end());
    return e[e.size() / 2];
  };
  FILE* fp = std::fopen((out + ".pairs").c_str(), "w");
  if (fp)
    std::fprintf(fp, "# p1 p2 votes sep_mm true_sep_mm X1(3) X2(3) true_px nobs1 nobs2 parallax1_deg parallax2_deg (input "
                    "point ids; true_sep, true_px -1 "
                    "without truth; true_px: median distance of p2's observations from p1's true point's true "
                    "projections)\n");
  for (const auto& c : chosen) {
    const int i = c[0], q = c[1];
    if (removed[i] || removed[q] || grown[q]) continue;  // each point in at most one merge
    mapdump::Point& p1 = d.pts[i];
    const mapdump::Point& p2 = d.pts[q];
    for (size_t j = 0; j < p2.kf.size(); j++) {
      if (std::find(p1.kf.begin(), p1.kf.end(), p2.kf[j]) != p1.kf.end()) continue;
      p1.kf.push_back(p2.kf[j]);
      p1.px.push_back(p2.px[j]);
      given[i].push_back(p2.kf[j]);
      added++;
    }
    const double s = cv::norm(in.pts[i].X - p2.X);
    const double ts = std::isfinite(trueX[i][0]) && std::isfinite(trueX[q][0]) ? cv::norm(trueX[i] - trueX[q]) : -1;
    sep.push_back(s);
    double pe = -1;
    if (ts >= 0) {
      tsep.push_back(ts);
      falseMerges += ts > 0.01;
      pe = truePx(trueX[i], in.pts[q]);
      const double se = truePx(trueX[q], in.pts[q]);
      if (pe >= 0) {
        pxErr.push_back(pe);
        falsePx += pe > 3;
      }
      if (se >= 0) selfErr.push_back(se);
    }
    if (fp)
      std::fprintf(fp, "%d %d %d %.2f %.2f %.5f %.5f %.5f %.5f %.5f %.5f %.2f %zu %zu %.1f %.1f\n", i, q, c[2], 1e3 * s,
                   ts >= 0 ? 1e3 * ts : -1,
                   in.pts[i].X[0], in.pts[i].X[1], in.pts[i].X[2], p2.X[0], p2.X[1], p2.X[2], pe, in.pts[i].kf.size(),
                   p2.kf.size(), parallax(in.pts[i]), parallax(p2));
    removed[q] = true;
    grown[i] = true;
    merged++;
  }
  if (fp) std::fclose(fp);
  std::vector<mapdump::Point> kept;
  FILE* fm = std::fopen((out + ".merged").c_str(), "w");
  if (fm) std::fprintf(fm, "# out_point in_point kf origin (1 its own observation, 2 given by the merge)\n");
  for (int i = 0; i < N; i++) {
    if (removed[i]) continue;
    if (fm && grown[i])
      for (int k : d.pts[i].kf)
        std::fprintf(fm, "%zu %d %d %d\n", kept.size(), i, k,
                     std::find(given[i].begin(), given[i].end(), k) != given[i].end() ? 2 : 1);
    kept.push_back(d.pts[i]);
  }
  if (fm) std::fclose(fm);
  d.pts = kept;
  std::sort(sep.begin(), sep.end());
  auto pct = [&](double f) { return sep.empty() ? -1.0 : 1e3 * sep[std::min(sep.size() - 1, (size_t)(f * sep.size()))]; };
  std::printf("xpass: %d points (pass 1 %d, pass 2 %d, already shared %d); %ld projections, %ld candidates within "
              "%.0f px and %.0f mm, %zu voted pairs; merged %d (min votes %d, mutual), %d observations moved\n",
              N, n1, n2, nMixed, tries, cand, radius, 1e3 * maxSep, votes.size(), merged, minVotes, added);
  std::printf("xpass: separation of merged pairs before the solve, mm: p10 %.1f p50 %.1f p90 %.1f max %.1f\n",
              pct(0.1), pct(0.5), pct(0.9), sep.empty() ? -1.0 : 1e3 * sep.back());
  if (!tsep.empty()) {
    std::sort(tsep.begin(), tsep.end());
    std::printf("xpass: true separation of merged pairs, mm: p50 %.1f p90 %.1f p99 %.1f; false (> 10 mm) %d of %zu "
                "(%.1f%%)\n",
                1e3 * tsep[tsep.size() / 2], 1e3 * tsep[tsep.size() * 9 / 10], 1e3 * tsep[tsep.size() * 99 / 100],
                falseMerges, tsep.size(), 100.0 * falseMerges / tsep.size());
    auto med = [](std::vector<double> v, double f) {
      std::sort(v.begin(), v.end());
      return v.empty() ? -1.0 : v[std::min(v.size() - 1, (size_t)(f * v.size()))];
    };
    std::printf("xpass: pixel test (p2's observations against p1's true point, true cameras): p50 %.2f p90 %.2f px; "
                "false (> 3 px) %d of %zu (%.1f%%); p2 against its own true point p50 %.2f p90 %.2f px\n",
                med(pxErr, 0.5), med(pxErr, 0.9), falsePx, pxErr.size(), 100.0 * falsePx / std::max<size_t>(1, pxErr.size()),
                med(selfErr, 0.5), med(selfErr, 0.9));
  }
  if (!mapdump::save(out, d)) {
    std::fprintf(stderr, "xpass: cannot write %s\n", out.c_str());
    return 1;
  }
  std::printf("wrote %s\n", out.c_str());
  return 0;
}
