// sfm_host xpass: offline cross-pass point association on a map dump (S0 diagnostics for the
// streaming whole-scene design: "add cross-pass associations to a desk dump, then rerun the
// oracle").
//
//   sfm_host xpass DUMP IMAGES (--split FRAME | --gap KF) --out OUT [--radius PX] [--max-ham H]
//                  [--ratio R] [--min-votes N] [--max-sep MM] [--only PAIRS] [--truth-scene N]
//                  [--euroc-undistort]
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
// (same surface point, within a few mm) from a false one.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>

#include "mapdump.hpp"
#include "synth.hpp"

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

  // Votes: projection search of pass-1 points into each pass-2 keyframe.
  std::map<std::pair<int, int>, int> votes;
  long tries = 0, cand = 0;
  for (int k = 0; k < K && only.empty(); k++) {
    for (int i = 0; i < N; i++) {
      if (!searchIn(i, k)) continue;
      cv::Point2d uv;
      double z;
      if (!sfm::project(d.K, d.kfs[k].pose, d.pts[i].X, uv, &z) || uv.x < 0 || uv.y < 0 || uv.x >= d.width ||
          uv.y >= d.height)
        continue;
      tries++;
      int best = 1 << 20, second = 1 << 20, bestId = -1;
      for (int q : obsAt[k]) {
        if (!partner(i, q)) continue;
        const mapdump::Point& p2 = d.pts[q];
        size_t j = 0;
        while (p2.kf[j] != k) j++;
        if (cv::norm(cv::Point2d(p2.px[j]) - uv) > radius || desc[q][j].empty() ||
            cv::norm(p2.X - d.pts[i].X) > maxSep)
          continue;
        cand++;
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
      if (bestId >= 0 && best <= maxHam && best < ratio * second) votes[{i, bestId}]++;
    }
  }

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
