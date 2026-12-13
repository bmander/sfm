// sfm_host mapperpass: the S4a global mapper's pass (core/mapper.hpp) on a map dump, offline.
//
//   sfm_host mapperpass DUMP [--iters N] [--passes N] [--full N] [--force]
//                            [--no-kernel] [--merged FILE] [--pairs FILE] [--readout S] [--imu-noise K]
//                            [--truth-audit] [--truth-obs SIGMA] [--drop-points FILE] [--drop-random N SEED]
//                            [--drift RATE SEED] [--split-points FILE K]
//                            [--start-scale E] [--tight] [--label-col N] [--gauge A|B|C|D]
//
// Runs --passes (5) capped passes of --iters (8) iterations each, every one warm-started from the
// previous one's result (as the scanner's next pass starts from the map the last one left), and
// one uncapped pass of --full (100) iterations from the dump. Per pass: cost before and after,
// iterations, time per iteration, scale and tilt of the keyframe centres against the dump's
// (similarity fit) and the result gate's verdict; then the number of capped passes needed to come
// within 0.1% of the full solve's cost and 0.1 points of its scale (the phone budget gate).
// Observations are not dropped between passes, so the costs compare. --force runs a pass the
// revisit detector refuses (as SFM_S4A_FORCE does).
//
// Cross-visit observations (MapperOptions::crossVisitGap): on a dump with merges injected by
// `sfm_host xpass` (its OUT), --merged OUT.merged says which observations the merges gave
// (origin 2) and --pairs OUT.pairs the true separation of each merged pair (false merge: over
// 10 mm); the full solve reports how many merge-given observations are flagged, and which
// merged points it un-merges, against the truth. --no-kernel solves the flagged observations
// under Huber like the rest.
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "imu_log.hpp"
#include "eval.hpp"
#include "mapdump.hpp"
#include "mapper.hpp"
#include "vi_ba_sparse.hpp"

namespace {

struct Fit {
  double scale = 1, tiltDeg = 0;
};

Fit centresFit(const sfm::MapperJob& ref, const std::vector<sfm::Pose>& poses) {
  std::vector<cv::Vec3d> A, B;
  for (size_t k = 0; k < poses.size(); k++) {
    A.push_back(ref.kfs[k].pose.center());
    B.push_back(poses[k].center());
  }
  Fit f;
  cv::Matx33d R;
  cv::Vec3d t;
  if (sfm::fitSimilarity(A, B, &f.scale, &R, &t)) {
    const cv::Vec3d z = R * cv::Vec3d(0, 0, 1);
    f.tiltDeg = std::acos(std::max(-1.0, std::min(1.0, z[2]))) * 180 / CV_PI;
  }
  return f;
}

}  // namespace

int runMapperPassTool(int argc, char** argv) {
  std::string path;
  int iters = 8, passes = 5, full = 100;
  bool force = false, kernel = true;
  double readout = 0;  // --readout SECONDS: rolling-shutter readout (Config::readoutS)
  double imuScale = 1;
  // Diagnostics against the dump's truth poses: --truth-audit prints the observations' residuals
  // against points triangulated through the true poses, by track age (keyframes since the
  // point's first) and image region; --truth-obs SIGMA replaces every observation by that
  // point's true projection plus iid Gaussian noise of SIGMA px (0: none) before the solves.
  bool truthAudit = false;
  // --start-scale E: the start (keyframe positions, velocities and points) rescaled about the
  // origin so that its scale against truth (estimated / true - 1) is E, e.g. -0.03.
  double startScale = 0;
  bool haveStartScale = false;
  // --drift RATE SEED (with --truth-obs): each track drifts in its own fixed random direction,
  // RATE px per frame per axis RMS, from its first observation (frame index).
  double driftRate = 0;
  unsigned driftSeed = 1;
  // --drop-points FILE: lines "<dump point index> <0|1>", points labelled 1 are left out of the
  // job; --drop-random N SEED: N points chosen at random are left out (the control).
  std::string dropPath;
  int labelCol = 0;  // --label-col N: which label column of a label file (0: the last)
  // --gauge A|B|C|D: keyframe 0's velocity and biases. C (the default, MapperOptions'): velocity
  // free, biases under the window's prior; A: both held (the pre-ruling gauge); B: velocity free,
  // biases held (a 1e-7 / 1e-6 prior); D: both free, no prior.
  char gauge = 'C';
  // --split-points FILE K: points labelled 1 are split into segments of at most K keyframes.
  std::string splitPath;
  int splitK = 0;
  int dropRandom = 0;
  unsigned dropSeed = 1;
  double truthObs = -1;  // --imu-noise K: the IMU's noise and bias walk densities times K (a diagnostic)
  std::string mergedPath, pairsPath;
  for (int i = 2; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&] { return i + 1 < argc ? std::atoi(argv[++i]) : 0; };
    if (a == "--iters") iters = next();
    else if (a == "--passes") passes = next();
    else if (a == "--full") full = next();
    else if (a == "--force") force = true;
    else if (a == "--no-kernel") kernel = false;
    else if (a == "--readout" && i + 1 < argc) readout = std::atof(argv[++i]);
    else if (a == "--imu-noise" && i + 1 < argc) imuScale = std::atof(argv[++i]);
    else if (a == "--truth-audit") truthAudit = true;
    else if (a == "--label-col") labelCol = next();
    else if (a == "--gauge" && i + 1 < argc) {
      gauge = argv[++i][0];
      if (gauge < 'A' || gauge > 'D') {
        std::fprintf(stderr, "mapperpass: --gauge takes A, B, C or D\n");
        return 2;
      }
    }
    else if (a == "--tight") {
      sfm::viBASparseStopGain() = 1e-14;  // run to the minimum (with --full for the iteration cap)
    }
    else if (a == "--start-scale" && i + 1 < argc) {
      startScale = std::atof(argv[++i]);
      haveStartScale = true;
    }
    else if (a == "--split-points" && i + 2 < argc) {
      splitPath = argv[++i];
      splitK = std::atoi(argv[++i]);
    }
    else if (a == "--drift" && i + 2 < argc) {
      driftRate = std::atof(argv[++i]);
      driftSeed = (unsigned)std::atoi(argv[++i]);
    }
    else if (a == "--drop-points" && i + 1 < argc) dropPath = argv[++i];
    else if (a == "--drop-random" && i + 2 < argc) {
      dropRandom = std::atoi(argv[++i]);
      dropSeed = (unsigned)std::atoi(argv[++i]);
    }
    else if (a == "--truth-obs" && i + 1 < argc) truthObs = std::atof(argv[++i]);
    else if (a == "--merged" && i + 1 < argc) mergedPath = argv[++i];
    else if (a == "--pairs" && i + 1 < argc) pairsPath = argv[++i];
    else if (a[0] != '-' && path.empty()) path = a;
    else {
      std::fprintf(stderr, "mapperpass: unknown option %s\n", a.c_str());
      return 2;
    }
  }
  mapdump::Dump d;
  std::string err;
  if (path.empty() || !mapdump::load(path, d, &err)) {
    std::fprintf(stderr, "usage: sfm_host mapperpass DUMP [--iters N] [--passes N] [--full N] [--force] (%s)\n",
                 err.c_str());
    return 2;
  }
  if (force) setenv("SFM_S4A_FORCE", "1", 1);
  sfm::ImuLog log;
  for (const auto& s : d.gyro) log.addGyro(s.t, s.v);
  for (const auto& s : d.accel) log.addAccel(s.t, s.v);

  sfm::MapperJob job0;
  job0.ks = (int)d.kfs.size() - 1;
  job0.td = d.td;
  job0.K = d.K;
  job0.size = cv::Size(d.width, d.height);
  job0.imu.enabled = true;
  job0.imu.R_cam_imu = d.R_cam_imu;
  job0.imu.p_cam_imu = d.p_cam_imu;
  job0.imu.gyroNoise = d.gyroNoise;
  job0.imu.accelNoise = d.accelNoise;
  job0.imu.gyroBiasWalk = d.gyroBiasWalk;
  job0.imu.accelBiasWalk = d.accelBiasWalk;
  job0.imu.gyroNoise *= imuScale;
  job0.imu.accelNoise *= imuScale;
  job0.imu.gyroBiasWalk *= imuScale;
  job0.imu.accelBiasWalk *= imuScale;
  job0.imu.gravity = d.gravity;
  job0.gravity = cv::Vec3d(0, 0, -d.gravity);
  for (const auto& k : d.kfs) job0.kfs.push_back({k.t, k.pose, k.v, k.bg, k.ba, k.hasState});
  // Label files: "<point index> <label> [<label> ...]" per line; --label-col picks the label
  // column (1 = the first after the index; 0, the default, = the last).
  auto readLabels = [&](const std::string& path, std::vector<char>& out) {
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
      std::istringstream is(line);
      long idx;
      std::vector<int> labs;
      int v;
      if (!(is >> idx)) continue;
      while (is >> v) labs.push_back(v);
      if (labs.empty() || idx < 0 || idx >= (long)out.size()) continue;
      const int c = labelCol <= 0 ? (int)labs.size() : std::min(labelCol, (int)labs.size());
      if (labs[c - 1]) out[idx] = 1;
    }
  };
  std::vector<char> drop(d.pts.size(), 0);
  std::vector<char> split(d.pts.size(), 0);
  size_t splitPts = 0, splitSegs = 0, splitLost = 0;
  if (!splitPath.empty()) {
    readLabels(splitPath, split);
  }
  if (!dropPath.empty()) {
    readLabels(dropPath, drop);
  }
  if (dropRandom > 0) {
    cv::RNG rng(dropSeed);
    std::vector<size_t> cand;
    for (size_t m = 0; m < d.pts.size(); m++)
      if (!drop[m]) cand.push_back(m);
    for (int n = 0; n < dropRandom && !cand.empty(); n++) {
      const size_t c = (size_t)rng.uniform(0, (int)cand.size());
      drop[cand[c]] = 1;
      cand[c] = cand.back();
      cand.pop_back();
    }
  }
  size_t droppedPts = 0, droppedObs = 0, keptObs = 0;
  for (size_t m = 0; m < d.pts.size(); m++) {
    if (drop[m]) {
      droppedPts++;
      for (int k : d.pts[m].kf) droppedObs += k >= 0 && k <= job0.ks;
      continue;
    }
    std::vector<std::pair<int, cv::Point2f>> ob;
    for (size_t i = 0; i < d.pts[m].kf.size(); i++)
      if (d.pts[m].kf[i] >= 0 && d.pts[m].kf[i] <= job0.ks) ob.push_back({d.pts[m].kf[i], d.pts[m].px[i]});
    if (ob.size() < 2) continue;
    if (splitK > 0 && split[m]) {
      // Segment test: a labelled track becomes consecutive points of at most splitK keyframes
      // each (from the segment's first), each starting at the original point; one-observation
      // segments are left out.
      std::sort(ob.begin(), ob.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
      size_t a = 0;
      while (a < ob.size()) {
        size_t b = a;
        while (b < ob.size() && ob[b].first - ob[a].first < splitK) b++;
        if (b - a >= 2) {
          job0.pointId.push_back((int)m);
          job0.X.push_back(d.pts[m].X);
          job0.obs.push_back(std::vector<std::pair<int, cv::Point2f>>(ob.begin() + a, ob.begin() + b));
          splitSegs++;
        } else {
          splitLost += b - a;
        }
        a = b;
      }
      splitPts++;
      continue;
    }
    job0.pointId.push_back((int)m);
    job0.X.push_back(d.pts[m].X);
    job0.obs.push_back(ob);
  }
  if (splitK > 0)
    std::printf("split: %zu labelled points into %zu segments of at most %d keyframes; %zu single observations left out\n",
                splitPts, splitSegs, splitK, splitLost);
  for (const auto& ob : job0.obs) keptObs += ob.size();
  if (droppedPts)
    std::printf("dropped: %zu of %zu dump points (%.1f%%), %zu observations (%.1f%% of those within the job)\n", droppedPts,
                d.pts.size(), 100.0 * droppedPts / d.pts.size(), droppedObs, 100.0 * droppedObs / (droppedObs + keptObs));
  sfm::MapperOptions o;  // the scanner's defaults: outlier 3 px, Huber 1.5 px, pixel sigma 1 (640 px)
  o.huberPx = d.huberPx * 640.0 / d.width;
  o.pixelSigma = d.pixelSigma * 640.0 / d.width;
  o.crossVisitKernel = kernel;
  o.fixFirstState = gauge == 'A';
  if (gauge == 'B') {
    o.firstBiasSigmaG = 1e-7;
    o.firstBiasSigmaA = 1e-6;
  } else if (gauge == 'D') {
    o.firstBiasSigmaG = o.firstBiasSigmaA = 0;
  }
  std::printf("gauge %c: keyframe 0's pose fixed; %s\n", gauge,
              gauge == 'A' ? "velocity and biases held" : gauge == 'B' ? "velocity free, biases held"
              : gauge == 'C' ? "velocity free, biases under the window's prior" : "velocity and biases free");
  o.readoutS = readout;
  if (haveStartScale) {
    std::vector<cv::Vec3d> e, t;
    for (const auto& k : d.kfs) {
      if (!k.hasTruth) continue;
      e.push_back(k.pose.center());
      t.push_back(k.truth.center());
    }
    if (e.size() < 3) {
      std::fprintf(stderr, "mapperpass: --start-scale needs truth poses\n");
      return 1;
    }
    const double e0 = 1 / eval::align(e, t, true).s - 1, f = (1 + startScale) / (1 + e0);
    for (auto& k : job0.kfs) {
      k.pose.t *= f;
      k.v *= f;
    }
    for (auto& X : job0.X) X *= f;
    std::printf("start rescaled by %.5f: scale against truth %+.3f%% -> %+.3f%%\n", f, 100 * e0, 100 * startScale);
  }
  {
    bool all = !d.kfs.empty();
    for (const auto& k : d.kfs) all = all && k.hasTruth;
    if ((truthAudit || truthObs >= 0) && !all) {
      std::fprintf(stderr, "mapperpass: the dump has no truth pose for every keyframe\n");
      return 1;
    }
    if (all && (truthAudit || truthObs >= 0)) {
      const sfm::Intrinsics& K = job0.K;
      auto project = [&](const sfm::Pose& P, const cv::Vec3d& X, cv::Point2d& uv) {
        const cv::Vec3d c = P.R * X + P.t;
        if (c[2] <= 1e-6) return false;
        uv = cv::Point2d(K.fx * c[0] / c[2] + K.cx, K.fy * c[1] / c[2] + K.cy);
        return true;
      };
      // Triangulate each job point through the true poses: linear, then Gauss-Newton.
      std::vector<cv::Vec3d> Xt(job0.X.size());
      std::vector<char> ok(job0.X.size(), 0);
      for (size_t j = 0; j < job0.X.size(); j++) {
        const auto& ob = job0.obs[j];
        cv::Mat A((int)(2 * ob.size()), 4, CV_64F);
        for (size_t i = 0; i < ob.size(); i++) {
          const sfm::Pose& P = d.kfs[ob[i].first].truth;
          const double x = (ob[i].second.x - K.cx) / K.fx, y = (ob[i].second.y - K.cy) / K.fy;
          for (int c = 0; c < 4; c++) {
            const double r0 = c < 3 ? P.R(0, c) : P.t[0], r1 = c < 3 ? P.R(1, c) : P.t[1], r2 = c < 3 ? P.R(2, c) : P.t[2];
            A.at<double>((int)(2 * i), c) = x * r2 - r0;
            A.at<double>((int)(2 * i + 1), c) = y * r2 - r1;
          }
        }
        cv::Mat w, u, vt;
        cv::SVD::compute(A, w, u, vt);
        const double h = vt.at<double>(3, 3);
        if (std::abs(h) < 1e-12) continue;
        cv::Vec3d X(vt.at<double>(3, 0) / h, vt.at<double>(3, 1) / h, vt.at<double>(3, 2) / h);
        bool good = true;
        for (int it = 0; it < 5 && good; it++) {
          cv::Matx33d H = cv::Matx33d::zeros();
          cv::Vec3d g(0, 0, 0);
          for (const auto& o : ob) {
            const sfm::Pose& P = d.kfs[o.first].truth;
            const cv::Vec3d c = P.R * X + P.t;
            if (c[2] <= 1e-6) { good = false; break; }
            const double iz = 1 / c[2];
            const cv::Matx23d Jc(K.fx * iz, 0, -K.fx * c[0] * iz * iz, 0, K.fy * iz, -K.fy * c[1] * iz * iz);
            const cv::Matx23d J = Jc * P.R;
            const cv::Vec2d r(K.fx * c[0] * iz + K.cx - o.second.x, K.fy * c[1] * iz + K.cy - o.second.y);
            H += J.t() * J;
            g += J.t() * r;
          }
          if (good) X -= H.inv(cv::DECOMP_CHOLESKY) * g;
        }
        if (!good) continue;
        Xt[j] = X;
        ok[j] = 1;
      }
      if (truthObs >= 0) {
        cv::RNG rng(4242);
        size_t replaced = 0, dropped = 0;
        double frames = 0;
        size_t tracks = 0;
        for (size_t j = 0; j < job0.X.size(); j++) {
          int f0 = 1 << 30, f1 = -1;
          for (const auto& o : job0.obs[j]) f0 = std::min(f0, d.kfs[o.first].frame), f1 = std::max(f1, d.kfs[o.first].frame);
          frames += f1 - f0 + 1;
          tracks++;
          // S2d: a per-track drift in a fixed random direction, growing linearly with frames
          // since the track's first observation (per-axis RMS rate driftRate px/frame).
          cv::RNG tr(driftSeed * 1000003u + (unsigned)job0.pointId[j]);
          const double ang = tr.uniform(0.0, 2 * CV_PI), mag = driftRate * std::sqrt(2.0);
          const cv::Vec2d u(std::cos(ang), std::sin(ang));
          for (auto& o : job0.obs[j]) {
            cv::Point2d uv;
            if (!ok[j] || !project(d.kfs[o.first].truth, Xt[j], uv)) {
              dropped++;
              continue;
            }
            const double df = d.kfs[o.first].frame - f0;
            o.second = cv::Point2f((float)(uv.x + mag * df * u[0] + rng.gaussian(truthObs)),
                                   (float)(uv.y + mag * df * u[1] + rng.gaussian(truthObs)));
            replaced++;
          }
        }
        std::printf("truth observations: %zu replaced by true projections + %.2f px noise + drift %.4f px/frame per axis "
                    "(seed %u) (%zu left as they were); mean frames per track %.1f\n",
                    replaced, truthObs, driftRate, driftSeed, dropped, tracks ? frames / tracks : 0.0);
      }
      if (truthAudit) {
        // Mean residual by track age (keyframes since the point's first observation), along the
        // track's image motion at that observation (towards the next observation of the point;
        // the last one uses the previous) and across it. SE clustered by point: the per-point
        // mean in the bin, its spread over points / sqrt(points).
        const int nb = 6;
        const char* ageName[nb] = {"0", "1", "2-4", "5-9", "10-19", "20+"};
        auto bin = [](int a) { return a == 0 ? 0 : a == 1 ? 1 : a <= 4 ? 2 : a <= 9 ? 3 : a <= 19 ? 4 : 5; };
        std::vector<std::vector<double>> ptAlong(nb), ptAcross(nb);
        size_t nObs[nb] = {};
        double rms[nb] = {};
        for (size_t j = 0; j < job0.X.size(); j++) {
          if (!ok[j]) continue;
          std::vector<std::pair<int, cv::Point2f>> ob = job0.obs[j];
          std::sort(ob.begin(), ob.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
          if (ob.size() < 2) continue;
          double sa[nb] = {}, sc[nb] = {};
          int cnt[nb] = {};
          for (size_t i = 0; i < ob.size(); i++) {
            cv::Point2d uv;
            if (!project(d.kfs[ob[i].first].truth, Xt[j], uv)) continue;
            const cv::Point2f other = i + 1 < ob.size() ? ob[i + 1].second : ob[i - 1].second;
            cv::Vec2d m(other.x - ob[i].second.x, other.y - ob[i].second.y);
            if (i + 1 >= ob.size()) m = -m;
            const double mn = cv::norm(m);
            if (mn < 0.5) continue;  // too little motion to give a direction
            m *= 1 / mn;
            const cv::Vec2d r(ob[i].second.x - uv.x, ob[i].second.y - uv.y);
            const int b = bin(ob[i].first - ob[0].first);
            sa[b] += r.dot(m);
            sc[b] += r[0] * -m[1] + r[1] * m[0];
            cnt[b]++;
            nObs[b]++;
            rms[b] += r.dot(r);
          }
          for (int b = 0; b < nb; b++)
            if (cnt[b]) {
              ptAlong[b].push_back(sa[b] / cnt[b]);
              ptAcross[b].push_back(sc[b] / cnt[b]);
            }
        }
        auto meanSe = [](const std::vector<double>& v, double& m, double& se) {
          m = 0;
          for (double x : v) m += x;
          m /= std::max<size_t>(1, v.size());
          double s2 = 0;
          for (double x : v) s2 += (x - m) * (x - m);
          se = v.size() > 1 ? std::sqrt(s2 / (v.size() - 1) / v.size()) : 0;
        };
        std::printf("truth audit: observation minus the true-pose projection of the point triangulated through the true "
                    "poses (px), by age in keyframes; along / across the track's image motion; SE clustered by point\n");
        for (int b = 0; b < nb; b++) {
          if (!nObs[b]) continue;
          double ma, sea, mc, sec;
          meanSe(ptAlong[b], ma, sea);
          meanSe(ptAcross[b], mc, sec);
          std::printf("  age %-5s: %6zu obs on %5zu points, RMS %.3f; along %+.4f (SE %.4f, %+.1f SE); across %+.4f (SE %.4f, "
                      "%+.1f SE)\n",
                      ageName[b], nObs[b], ptAlong[b].size(), std::sqrt(rms[b] / nObs[b]), ma, sea, sea > 0 ? ma / sea : 0.0, mc,
                      sec, sec > 0 ? mc / sec : 0.0);
        }
      }
    }
  }
  int nState = 0;
  for (const auto& k : job0.kfs) nState += k.hasState;
  size_t nObs = 0;
  for (const auto& ob : job0.obs) nObs += ob.size();
  std::printf("mapperpass: %s: %zu keyframes (%d with state), %zu points, %zu observations, %zu gyro / %zu accel samples\n",
              d.name.c_str(), job0.kfs.size(), nState, job0.X.size(), nObs, d.gyro.size(), d.accel.size());

  auto describePass = [&](const char* what, const sfm::MapperJob& job, const sfm::MapperResult& r) {
    if (r.refused) {
      std::printf("%s: REFUSED by the revisit detector (%d unassociated / %d associated pairs) [%.0f ms]\n", what,
                  r.revisit.unassociated, r.revisit.associated, r.ms);
      return;
    }
    const Fit f = centresFit(job0, r.poses);
    const sfm::MapperGate g = sfm::gateMapperResult(job, r, false);
    const double tilt = std::acos(std::max(-1.0, std::min(1.0, r.level(2, 2)))) * 180 / CV_PI;
    std::printf("%s: links %d (%d dropped), cost %.2f -> %.2f in %d it (%.1f ms/it, %.0f ms), inliers %.2f -> %.2f%%; "
                "against the dump: scale %+.3f%%, tilt %.3f deg; levelling %.3f deg; gate %s%s\n",
                what, r.links, r.linksDropped, r.initialCost, r.finalCost, r.iterations,
                r.iterations > 0 ? r.ms / r.iterations : 0.0, r.ms, 100 * r.inlierBefore, 100 * r.inlierAfter,
                100 * (f.scale - 1), f.tiltDeg, tilt, g.pass ? "pass" : "REJECT: ", g.reason.c_str());
    // Against the dump's truth poses, when every keyframe has one: the camera centres' median
    // error after a similarity alignment (the suite's "cam" column), for the dump and the pass.
    bool all = !d.kfs.empty();
    for (const auto& k : d.kfs) all = all && k.hasTruth;
    if (all) {
      double lastScaleErr = 0;
      auto camMed = [&](const std::vector<sfm::Pose>& ps) {
        std::vector<cv::Vec3d> e, t;
        for (size_t i = 0; i < ps.size(); i++) {
          e.push_back(ps[i].center());
          t.push_back(d.kfs[i].truth.center());
        }
        const eval::Similarity S = eval::align(e, t, true);
        std::vector<double> err;
        for (size_t i = 0; i < e.size(); i++) err.push_back(cv::norm(S.apply(e[i]) - t[i]));
        lastScaleErr = 100 * (1 / S.s - 1);  // estimated / true - 1, as eval::evalMetric
        return 1000 * eval::pct(err, 0.5);
      };
      std::vector<sfm::Pose> dumpPoses;
      for (const auto& k : d.kfs) dumpPoses.push_back(k.pose);
      const double cd = camMed(dumpPoses), sd = lastScaleErr, cp = camMed(r.poses), sp = lastScaleErr;
      std::printf("  against truth: camera median after similarity: dump %.2f mm, pass %.2f mm; scale (estimated / true - 1, "
                  "keyframe centres): dump %+.3f%%, pass %+.3f%%\n", cd, cp, sd, sp);
      if (!r.bg.empty() && !r.ba.empty())
        std::printf("  kf 0 biases: dump bg (%+.5f %+.5f %+.5f) ba (%+.4f %+.4f %+.4f); pass bg (%+.5f %+.5f %+.5f) ba "
                    "(%+.4f %+.4f %+.4f)\n", d.kfs[0].bg[0], d.kfs[0].bg[1], d.kfs[0].bg[2], d.kfs[0].ba[0], d.kfs[0].ba[1],
                    d.kfs[0].ba[2], r.bg[0][0], r.bg[0][1], r.bg[0][2], r.ba[0][0], r.ba[0][1], r.ba[0][2]);
    }
  };

  // The full solve, from the dump.
  sfm::MapperOptions of = o;
  of.maxIterations = full;
  const sfm::MapperResult rf = sfm::runMapperPass(job0, log, of);
  describePass("full", job0, rf);
  if (rf.refused) return 1;
  {
    // Cross-visit observations and un-merges of the full solve.
    std::set<std::pair<int, int>> given;  // (dump point, kf) given by a merge
    std::set<int> mergedPts;
    if (!mergedPath.empty()) {
      std::ifstream f(mergedPath);
      std::string line;
      while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        int op, ip, kf, origin;
        if (is >> op >> ip >> kf >> origin) {
          mergedPts.insert(op);
          if (origin == 2) given.insert({op, kf});
        }
      }
    }
    std::map<int, double> trueSep;  // merged dump point -> true separation, mm
    if (!pairsPath.empty()) {
      std::ifstream f(pairsPath);
      std::string line;
      while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream is(line);
        int p1, p2, votes;
        double sep, tsep;
        if (is >> p1 >> p2 >> votes >> sep >> tsep) trueSep[p1] = tsep;
      }
    }
    // The flags as the pass sets them (MapperOptions::crossVisitGap), for the comparison.
    int givenFlagged = 0, flaggedNotGiven = 0;
    for (size_t j = 0; j < job0.obs.size(); j++) {
      std::vector<int> ks;
      for (const auto& ob : job0.obs[j]) ks.push_back(ob.first);
      std::sort(ks.begin(), ks.end());
      int end = ks[0];
      for (size_t i = 1; i < ks.size() && ks[i] - ks[i - 1] <= o.crossVisitGap; i++) end = ks[i];
      for (int k : ks) {
        const bool fl = k > end, gv = given.count({job0.pointId[j], k}) > 0;
        givenFlagged += fl && gv;
        flaggedNotGiven += fl && !gv;
      }
    }
    std::printf("cross-visit: %d observations flagged on %d points (kernel %s)", rf.crossVisitObs, rf.crossVisitPoints,
                kernel ? "Cauchy" : "off: Huber");
    if (!mergedPath.empty())
      std::printf("; merges gave %zu observations to %zu points: %d of them flagged, %d flagged observations not from a "
                  "merge",
                  given.size(), mergedPts.size(), givenFlagged, flaggedNotGiven);
    std::printf("\n");
    int falseMerges = 0, falseSplit = 0, trueSplit = 0, unknown = 0;
    for (const auto& kv : trueSep) falseMerges += kv.second > 10;
    for (const auto& sp : rf.splits) {
      const int m = job0.pointId[sp.point];
      const auto it = trueSep.find(m);
      if (it == trueSep.end() || it->second < 0) unknown++;
      else if (it->second > 10) falseSplit++;
      else trueSplit++;
    }
    std::printf("un-merge: %zu points split (flagged RMS > %.0f sigma)", rf.splits.size(), o.unmergeSigma);
    if (!pairsPath.empty())
      std::printf("; of the %zu merged pairs %d are false (true separation > 10 mm): split %d of them, and %d true merges; "
                  "%d split points not in the pairs",
                  trueSep.size(), falseMerges, falseSplit, trueSplit, unknown);
    std::printf("\n");
  }
  const Fit ff = centresFit(job0, rf.poses);

  // Capped passes, each from the previous result.
  sfm::MapperJob job = job0;
  int within = -1;
  for (int p = 1; p <= passes; p++) {
    sfm::MapperOptions oc = o;
    oc.maxIterations = iters;
    const sfm::MapperResult r = sfm::runMapperPass(job, log, oc);
    char what[32];
    std::snprintf(what, sizeof what, "pass %d", p);
    describePass(what, job, r);
    if (r.refused || !r.solved) break;
    const Fit f = centresFit(job0, r.poses);
    const bool costOk = r.finalCost <= rf.finalCost * 1.001;
    const bool scaleOk = std::abs(f.scale - ff.scale) * 100 <= 0.1;
    std::printf("  against the full solve: cost %+.3f%%, scale %+.3f points\n", 100 * (r.finalCost / rf.finalCost - 1),
                100 * (f.scale - ff.scale));
    if (within < 0 && costOk && scaleOk) within = p;
    for (size_t k = 0; k < job.kfs.size(); k++) {
      job.kfs[k].pose = r.poses[k];
      job.kfs[k].v = r.v[k];
      job.kfs[k].bg = r.bg[k];
      job.kfs[k].ba = r.ba[k];
    }
    job.X = r.X;
    job.gravity = r.gravity;
  }
  if (within > 0)
    std::printf("budget gate: within 0.1%% of the full solve's cost and 0.1 points of its scale after %d pass%s of %d "
                "iterations (gate: 5 or fewer) -> %s\n",
                within, within > 1 ? "es" : "", iters, within <= 5 ? "PASS" : "FAIL");
  else
    std::printf("budget gate: not within 0.1%% / 0.1 points of the full solve after %d passes of %d iterations -> FAIL\n",
                passes, iters);
  return 0;
}
