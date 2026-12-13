// sfm_host mapperpass: the S4a global mapper's pass (core/mapper.hpp) on a map dump, offline.
//
//   sfm_host mapperpass DUMP [--iters N] [--passes N] [--full N] [--force]
//                            [--no-kernel] [--merged FILE] [--pairs FILE] [--readout S] [--imu-noise K]
//                            [--truth-audit] [--truth-obs SIGMA] [--drop-points FILE] [--drop-random N SEED]
//                            [--drift RATE SEED] [--split-points FILE K]
//                            [--start-scale E] [--tight] [--label-col N] [--gauge A|B|C|D] [--euroc-ref DIR] [--drift-calib FILE] [--drift-cap CAP] [--drift-along SIGN] [--drift-model] [--drift-profile P0,..,P4] [--drift-profile-edge P0,..,P4 --profile-edge-labels FILE] [--no-remainder] [--truth-tracks F SEED] [--perturb SEED]
//                            [--true-points FILE] [--track-slopes CLASSFILE [--track-slopes-out FILE]] [--swap-worst F]
//                            [--inject-slopes SEED]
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
#include <functional>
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

#include <opencv2/calib3d.hpp>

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
  // --euroc-ref DIR (a EuRoC sequence folder): gravity against DIR/../openvins_gt/SEQ.csv, the
  // replay's reference and method (eval::evalMetric), with scale and rigid RMSE against the truth.
  std::string eurocDir;
  // --drift-calib FILE: before any --truth-obs replacement, the unlabelled (label 0) points' drift
  // against truth: per observation, its residual against the true projection (point triangulated
  // through the true poses) minus the track's first one; per-axis RMS by keyframe age, less the
  // two detections' noise (2 sigma^2, sigma from the first observations); and the --drift rate
  // (px per dump frame, per axis) that fits it by least squares.
  std::string calibPath;
  double driftCap = 1e30;
  // --drift-along SIGN: the drift points along (+1) or against (-1, a lag) the track's own image
  // motion (its first to last true projection) instead of a random direction (0, the default).
  double driftAlong = 0;
  // --drift-model (with --drift-calib, --truth-obs and --drift 0 SEED): S2e, the measured drift
  // injected: along each track's motion the measured mean along-motion curve, plus a random
  // direction at the measured remainder RMS per axis, both by frames since the first observation
  // (piecewise linear between the bins' mean frames, flat past the last).
  bool driftModel = false;
  std::vector<double> dmF, dmAlong, dmRem;
  // S2e revised: --drift-profile P0,..,P4 (px; keyframe ages 0, 1, 2-4, 5-9, 10+): each
  // observation offset by its age's value along its own local image motion (the true projections
  // of the track's neighbouring observations), replacing --drift-model's along curve;
  // --drift-profile-edge with --profile-edge-labels FILE: the edge profile for labelled tracks;
  // --no-remainder: the profile alone (no random part).
  std::vector<double> profOne, profEdge;
  std::string profEdgePath;
  bool noRemainder = false;
  // --perturb SEED: the start perturbed inside the basin (repeatability control): keyframes 1+
  // positions +-1 mm per axis, rotations by up to 0.05 deg about a random axis, velocities
  // +-1 cm/s per axis; points' depths from their first observing keyframe +-0.5%; uniform.
  unsigned perturbSeed = 0;
  // (ii), the tracker's acceptance measure. --true-points FILE: lines "<dump point index> x y z",
  // the point's true position (world of the truth poses); it replaces the point triangulated
  // through the true poses wherever given. --track-slopes CLASSFILE (realdata's 5-column labels;
  // the last column, the worst class over the life, groups the tracks: 0-1 one surface, 2-3
  // crease or small jump, 4+ narrow edge): per track, the residual against the true projection,
  // along and across the local image motion (towards the track's next observation; the last:
  // from the previous), fitted against frames since detection (OLS: intercept, slope px/frame,
  // slope SE), its RMS and length; the distribution by class and length; with
  // --track-slopes-out FILE the per-track table. --swap-worst F (with --truth-obs): only the
  // worst fraction F of the tracks by that RMS get true projections. --inject-slopes SEED (with
  // --truth-obs): each track gets an along-motion drift slope * frames since its first
  // observation, slope drawn from the measured one-surface tracks' slopes.
  std::string truePtsPath, slopesClassPath, slopesOutPath;
  double swapWorst = -1;
  unsigned injectSeed = 0;
  // --truth-tracks F SEED (with --truth-obs): only a random fraction F of the tracks (chosen per
  // dump point with SEED) get true projections; the others keep their real observations.
  double truthFrac = 1;
  unsigned truthFracSeed = 1;  // --drift-cap CAP: the drift stops growing at CAP px per axis RMS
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
    else if (a == "--euroc-ref" && i + 1 < argc) eurocDir = argv[++i];
    else if (a == "--drift-calib" && i + 1 < argc) calibPath = argv[++i];
    else if (a == "--drift-cap" && i + 1 < argc) driftCap = std::atof(argv[++i]);
    else if (a == "--drift-along" && i + 1 < argc) driftAlong = std::atof(argv[++i]);
    else if (a == "--drift-model") driftModel = true;
    else if ((a == "--drift-profile" || a == "--drift-profile-edge") && i + 1 < argc) {
      std::vector<double>& v = a == "--drift-profile" ? profOne : profEdge;
      v.clear();
      std::stringstream ps(argv[++i]);
      std::string c;
      while (std::getline(ps, c, ',')) v.push_back(std::atof(c.c_str()));
      if (v.size() != 5) {
        std::fprintf(stderr, "mapperpass: %s takes 5 comma-separated values (ages 0, 1, 2-4, 5-9, 10+)\n", a.c_str());
        return 2;
      }
    } else if (a == "--profile-edge-labels" && i + 1 < argc) profEdgePath = argv[++i];
    else if (a == "--no-remainder") noRemainder = true;
    else if (a == "--perturb" && i + 1 < argc) perturbSeed = (unsigned)std::atoi(argv[++i]);
    else if (a == "--true-points" && i + 1 < argc) truePtsPath = argv[++i];
    else if (a == "--track-slopes" && i + 1 < argc) slopesClassPath = argv[++i];
    else if (a == "--track-slopes-out" && i + 1 < argc) slopesOutPath = argv[++i];
    else if (a == "--swap-worst" && i + 1 < argc) swapWorst = std::atof(argv[++i]);
    else if (a == "--inject-slopes" && i + 1 < argc) injectSeed = (unsigned)std::atoi(argv[++i]);
    else if (a == "--truth-tracks" && i + 2 < argc) {
      truthFrac = std::atof(argv[++i]);
      truthFracSeed = (unsigned)std::atoi(argv[++i]);
    }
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

  std::vector<cv::Vec3d> refUp;  // per dump keyframe, camera axes (zero: no reference)
  if (!eurocDir.empty()) {
    std::string seq = eurocDir;
    while (!seq.empty() && seq.back() == '/') seq.pop_back();
    const size_t sl = seq.find_last_of('/');
    const std::string refPath = (sl == std::string::npos ? std::string(".") : seq.substr(0, sl)) + "/openvins_gt/" +
                                seq.substr(sl + 1) + ".csv";
    // First camera frame at t = 10 s (the replay's base), with the time column read exactly.
    long long base = 0;
    {
      std::ifstream f(seq + "/mav0/cam0/data.csv");
      std::string line;
      while (std::getline(f, line))
        if (!line.empty() && line[0] != '#') {
          base = std::atoll(line.c_str()) - 10000000000ll;
          break;
        }
    }
    cv::Matx33d R_BC;
    {
      std::ifstream f(seq + "/mav0/cam0/sensor.yaml");
      std::string all((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
      const size_t at = all.find("data:", all.find("T_BS"));
      std::string nums = all.substr(all.find('[', at) + 1);
      for (char& c : nums)
        if (c == ',' || c == ']' || c == '\n') c = ' ';
      std::stringstream ss(nums);
      double T[16];
      for (double& v : T) ss >> v;
      R_BC = cv::Matx33d(T[0], T[1], T[2], T[4], T[5], T[6], T[8], T[9], T[10]);
    }
    struct G {
      double t;
      cv::Vec4d q;  // w x y z, unit
    };
    auto rotOf = [](cv::Vec4d q) {
      q *= 1 / cv::norm(q);
      const double w = q[0], qx = q[1], qy = q[2], qz = q[3];
      return cv::Matx33d(1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - w * qz), 2 * (qx * qz + w * qy),
                         2 * (qx * qy + w * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - w * qx),
                         2 * (qx * qz - w * qy), 2 * (qy * qz + w * qx), 1 - 2 * (qx * qx + qy * qy));
    };
    std::vector<G> rg;
    std::ifstream f(refPath);
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::vector<std::string> c;
      std::stringstream ss(line);
      std::string x;
      while (std::getline(ss, x, ',')) c.push_back(x);
      if (c.size() < 8) continue;
      cv::Vec4d q(std::atof(c[4].c_str()), std::atof(c[5].c_str()), std::atof(c[6].c_str()), std::atof(c[7].c_str()));
      if (!(cv::norm(q) > 0)) continue;
      rg.push_back({(std::atoll(c[0].c_str()) - base) * 1e-9, q * (1 / cv::norm(q))});
    }
    int nr = 0;
    for (const auto& k : d.kfs) {
      cv::Vec3d u(0, 0, 0);
      auto it = std::upper_bound(rg.begin(), rg.end(), k.t, [](double a, const G& b) { return a < b.t; });
      if (it != rg.begin() && it != rg.end() && it->t - (it - 1)->t <= 0.2) {
        // Interpolated on SO(3) (normalised linear quaternion blend: the 20 Hz steps are small).
        const G& a = *(it - 1);
        const G& b = *it;
        const double w = (k.t - a.t) / (b.t - a.t);
        const cv::Vec4d qb = a.q.dot(b.q) < 0 ? -b.q : b.q;
        const cv::Matx33d R_WC = rotOf((1 - w) * a.q + w * qb) * R_BC;
        u = R_WC.t() * cv::Vec3d(0, 0, 1);
        nr++;
      }
      refUp.push_back(u);
    }
    std::printf("gravity reference %s: %zu rows, %d of %zu keyframes covered\n", refPath.c_str(), rg.size(), nr,
                d.kfs.size());
  }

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
  // The scanner's job carries Vio's gravity; the dump's window gravity is the nearest record of it.
  job0.gravity = cv::norm(d.windowGravity) > 1 ? d.windowGravity * (d.gravity / cv::norm(d.windowGravity))
                                               : cv::Vec3d(0, 0, -d.gravity);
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
  if (perturbSeed) {
    cv::RNG pr(perturbSeed * 104729u + 17u);
    for (size_t k = 1; k < job0.kfs.size(); k++) {
      auto& K = job0.kfs[k];
      cv::Vec3d ax(pr.gaussian(1), pr.gaussian(1), pr.gaussian(1));
      ax *= (pr.uniform(0.0, 0.05) * CV_PI / 180) / std::max(1e-12, cv::norm(ax));
      cv::Matx33d dR;
      cv::Rodrigues(ax, dR);
      const cv::Vec3d c = K.pose.center() + cv::Vec3d(pr.uniform(-1e-3, 1e-3), pr.uniform(-1e-3, 1e-3), pr.uniform(-1e-3, 1e-3));
      K.pose.R = dR * K.pose.R;
      K.pose.t = -(K.pose.R * c);
      K.v += cv::Vec3d(pr.uniform(-0.01, 0.01), pr.uniform(-0.01, 0.01), pr.uniform(-0.01, 0.01));
    }
    for (size_t j = 0; j < job0.X.size(); j++) {
      int k0 = 1 << 30;
      for (const auto& o : job0.obs[j]) k0 = std::min(k0, o.first);
      if (k0 >= (int)job0.kfs.size()) continue;
      const cv::Vec3d c = job0.kfs[k0].pose.center();
      job0.X[j] = c + (job0.X[j] - c) * (1 + pr.uniform(-0.005, 0.005));
    }
    std::printf("start perturbed (seed %u): keyframes 1+ by +-1 mm, <= 0.05 deg, +-1 cm/s; point depths +-0.5%%\n",
                perturbSeed);
  }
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
    if (!calibPath.empty() && !all) {
      std::fprintf(stderr, "mapperpass: --drift-calib needs a truth pose for every keyframe\n");
      return 1;
    }
    if (all && (truthAudit || truthObs >= 0 || !calibPath.empty() || !slopesClassPath.empty())) {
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
      std::vector<char> trueGeom(job0.X.size(), 0);
      if (!truePtsPath.empty()) {
        std::map<long, cv::Vec3d> tp;
        std::ifstream f(truePtsPath);
        std::string line;
        while (std::getline(f, line)) {
          if (line.empty() || line[0] == '#') continue;
          std::istringstream is(line);
          long idx;
          cv::Vec3d X;
          if (is >> idx >> X[0] >> X[1] >> X[2]) tp[idx] = X;
        }
        size_t n = 0;
        for (size_t j = 0; j < job0.X.size(); j++) {
          const auto it = tp.find(job0.pointId[j]);
          if (it == tp.end()) continue;
          Xt[j] = it->second;
          ok[j] = 1;
          trueGeom[j] = 1;
          n++;
        }
        std::printf("true points: %zu in %s, %zu of %zu job tracks use them\n", tp.size(), truePtsPath.c_str(), n,
                    job0.X.size());
      }
      // Per-track fits (ii).
      struct TrackFit {
        int j = -1, cls = -1, n = 0;
        double len = 0, rms = 0, a0 = 0, sa = 0, seA = 0, c0 = 0, sc = 0, seC = 0;
      };
      std::vector<TrackFit> fits;
      std::vector<double> rmsOf(job0.X.size(), -1);
      // Local motion direction at observation i of a track (sorted by keyframe), true projections.
      auto localMotion = [&](const std::vector<std::pair<int, cv::Point2f>>& ob, size_t i, const cv::Vec3d& X,
                             const cv::Point2d& uv, cv::Vec2d& m) {
        const size_t o = i + 1 < ob.size() ? i + 1 : i - 1;
        cv::Point2d po;
        if (!project(d.kfs[ob[o].first].truth, X, po)) return false;
        m = cv::Vec2d(po.x - uv.x, po.y - uv.y);
        if (o < i) m = -m;
        const double nm = cv::norm(m);
        if (nm < 1e-9) return false;
        m *= 1 / nm;
        return true;
      };
      if (!slopesClassPath.empty() || swapWorst >= 0 || injectSeed) {
        std::vector<int> cls(d.pts.size(), -1);
        if (!slopesClassPath.empty()) {
          std::ifstream f(slopesClassPath);
          std::string line;
          while (std::getline(f, line)) {
            std::istringstream is(line);
            long idx;
            std::vector<int> v;
            int x;
            if (!(is >> idx)) continue;
            while (is >> x) v.push_back(x);
            if (!v.empty() && idx >= 0 && idx < (long)cls.size()) cls[idx] = v.back();
          }
        }
        for (size_t j = 0; j < job0.X.size(); j++) {
          if (!ok[j] || (!truePtsPath.empty() && !trueGeom[j])) continue;
          std::vector<std::pair<int, cv::Point2f>> ob = job0.obs[j];
          std::sort(ob.begin(), ob.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
          if (ob.size() < 2) continue;
          std::vector<double> df, al, ac;
          double ss = 0;
          for (size_t i = 0; i < ob.size(); i++) {
            cv::Point2d uv;
            cv::Vec2d m;
            if (!project(d.kfs[ob[i].first].truth, Xt[j], uv) || !localMotion(ob, i, Xt[j], uv, m)) continue;
            const cv::Vec2d r(ob[i].second.x - uv.x, ob[i].second.y - uv.y);
            df.push_back(d.kfs[ob[i].first].frame - d.kfs[ob[0].first].frame);
            al.push_back(r.dot(m));
            ac.push_back(r[0] * -m[1] + r[1] * m[0]);
            ss += r.dot(r);
          }
          TrackFit t;
          t.j = (int)j;
          t.cls = cls[job0.pointId[j]];
          t.n = (int)df.size();
          if (t.n == 0) continue;
          t.len = df.back();
          t.rms = std::sqrt(ss / t.n);
          rmsOf[j] = t.rms;
          if (t.n >= 3) {
            double mx = 0;
            for (double x : df) mx += x;
            mx /= t.n;
            double sxx = 0;
            for (double x : df) sxx += (x - mx) * (x - mx);
            auto fit = [&](const std::vector<double>& y, double& a0, double& sl, double& se) {
              double my = 0, sxy = 0;
              for (double v : y) my += v;
              my /= t.n;
              for (int i = 0; i < t.n; i++) sxy += (df[i] - mx) * (y[i] - my);
              sl = sxx > 0 ? sxy / sxx : 0;
              a0 = my - sl * mx;
              double sr = 0;
              for (int i = 0; i < t.n; i++) sr += std::pow(y[i] - a0 - sl * df[i], 2);
              se = sxx > 0 ? std::sqrt(sr / (t.n - 2) / sxx) : 0;
            };
            if (sxx > 0) {
              fit(al, t.a0, t.sa, t.seA);
              fit(ac, t.c0, t.sc, t.seC);
              fits.push_back(t);
            }
          }
        }
        auto group = [](const TrackFit& t) { return t.cls < 0 ? -1 : t.cls <= 1 ? 0 : t.cls <= 3 ? 1 : 2; };
        const char* gname[] = {"one-surface", "crease/small jump", "narrow edge"};
        auto summary = [&](const char* name, const std::function<bool(const TrackFit&)>& in) {
          std::vector<double> A, C;
          int bA = 0, bC = 0;
          for (const auto& t : fits)
            if (in(t)) {
              A.push_back(t.sa);
              C.push_back(t.sc);
              bA += t.seA > 0 && std::abs(t.sa) > 3 * t.seA;
              bC += t.seC > 0 && std::abs(t.sc) > 3 * t.seC;
            }
          if (A.empty()) return;
          auto stats = [](std::vector<double> v, double* q) {
            double m = 0, s2 = 0;
            for (double x : v) m += x;
            m /= v.size();
            for (double x : v) s2 += (x - m) * (x - m);
            std::sort(v.begin(), v.end());
            const double qs[5] = {0.05, 0.25, 0.5, 0.75, 0.95};
            for (int k = 0; k < 5; k++) q[k] = v[std::min(v.size() - 1, (size_t)(qs[k] * (v.size() - 1) + 0.5))];
            q[5] = m;
            q[6] = v.size() > 1 ? std::sqrt(s2 / (v.size() - 1)) : 0;
          };
          double qa[7], qc[7];
          stats(A, qa);
          stats(C, qc);
          std::printf("  %-34s n %4zu | along mean %+.5f SD %.5f (SE of mean %.5f) q5/25/50/75/95 %+.4f %+.4f %+.4f %+.4f "
                      "%+.4f, beyond 3 SE %.0f%% | across mean %+.5f SD %.5f q5/50/95 %+.4f %+.4f %+.4f, beyond 3 SE %.0f%%\n",
                      name, A.size(), qa[5], qa[6], qa[6] / std::sqrt((double)A.size()), qa[0], qa[1], qa[2], qa[3], qa[4],
                      100.0 * bA / A.size(), qc[5], qc[6], qc[0], qc[2], qc[4], 100.0 * bC / C.size());
        };
        if (!slopesClassPath.empty()) {
          std::printf("track slopes (px per frame) against the %s point's projection, %zu tracks with 3+ observations:\n",
                      truePtsPath.empty() ? "TRIANGULATED (true poses)" : "TRUE", fits.size());
          summary("all", [](const TrackFit&) { return true; });
          for (int g = 0; g < 3; g++) {
            summary(gname[g], [&](const TrackFit& t) { return group(t) == g; });
            const double lb[4] = {0, 50, 150, 1e9};
            for (int l = 0; l < 3; l++) {
              char nm[64];
              std::snprintf(nm, sizeof nm, "  %s, %s frames", gname[g], l == 0 ? "< 50" : l == 1 ? "50-150" : "> 150");
              summary(nm, [&](const TrackFit& t) { return group(t) == g && t.len >= lb[l] && t.len < lb[l + 1]; });
            }
          }
          if (!slopesOutPath.empty()) {
            FILE* f = std::fopen(slopesOutPath.c_str(), "w");
            if (f) {
              std::fprintf(f, "# point class n frames rms along_intercept along_slope along_slope_se across_intercept "
                              "across_slope across_slope_se (px, px/frame; against the %s point)\n",
                           truePtsPath.empty() ? "triangulated" : "true");
              for (const auto& t : fits)
                std::fprintf(f, "%d %d %d %.0f %.4f %.4f %.6f %.6f %.4f %.6f %.6f\n", job0.pointId[t.j], t.cls, t.n, t.len,
                             t.rms, t.a0, t.sa, t.seA, t.c0, t.sc, t.seC);
              std::fclose(f);
              std::printf("  per-track table: %s\n", slopesOutPath.c_str());
            }
          }
        }
      }
      // --swap-worst: the selection of tracks to replace.
      std::vector<char> swapSel;
      if (swapWorst >= 0) {
        std::vector<std::pair<double, size_t>> r;
        for (size_t j = 0; j < job0.X.size(); j++)
          if (rmsOf[j] >= 0) r.push_back({rmsOf[j], j});
        std::sort(r.rbegin(), r.rend());
        swapSel.assign(job0.X.size(), 0);
        const size_t k = (size_t)std::llround(swapWorst * r.size());
        for (size_t i = 0; i < k && i < r.size(); i++) swapSel[r[i].second] = 1;
        std::printf("swap worst: %zu of %zu tracks (RMS from %.3f px down to %.3f px) get true projections\n", k, r.size(),
                    r.empty() ? 0.0 : r.front().first, k > 0 && k <= r.size() ? r[k - 1].first : 0.0);
      }
      std::vector<double> oneSurfSlopes;
      for (const auto& t : fits)
        if (t.cls >= 0 && t.cls <= 1) oneSurfSlopes.push_back(t.sa);
      if (!calibPath.empty()) {
        std::vector<char> lab(d.pts.size(), 0);
        readLabels(calibPath, lab);
        const int nb = 6;
        const char* ageName[nb] = {"0", "1", "2-4", "5-9", "10-19", "20+"};
        auto bin = [](int a) { return a == 0 ? 0 : a == 1 ? 1 : a <= 4 ? 2 : a <= 9 ? 3 : a <= 19 ? 4 : 5; };
        double s0 = 0, n0 = 0, dd[nb] = {}, df2[nb] = {}, nn[nb] = {};
        std::vector<std::pair<int, double>> obsDf;  // (age bin, frames since first) per observation
        size_t used = 0;
        for (size_t j = 0; j < job0.X.size(); j++) {
          if (!ok[j] || lab[job0.pointId[j]]) continue;
          std::vector<std::pair<int, cv::Point2f>> ob = job0.obs[j];
          std::sort(ob.begin(), ob.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
          cv::Point2d uv;
          if (ob.size() < 2 || !project(d.kfs[ob[0].first].truth, Xt[j], uv)) continue;
          const cv::Vec2d r0(ob[0].second.x - uv.x, ob[0].second.y - uv.y);
          s0 += r0.dot(r0);
          n0 += 2;
          used++;
          for (size_t i = 1; i < ob.size(); i++) {
            if (!project(d.kfs[ob[i].first].truth, Xt[j], uv)) continue;
            const cv::Vec2d r(ob[i].second.x - uv.x - r0[0], ob[i].second.y - uv.y - r0[1]);
            const int b = bin(ob[i].first - ob[0].first);
            const double df = d.kfs[ob[i].first].frame - d.kfs[ob[0].first].frame;
            dd[b] += r.dot(r);
            df2[b] += 2 * df * df;
            nn[b] += 2;
            obsDf.push_back({b, df});
          }
        }
        const double sig2 = s0 / std::max(1.0, n0);
        // Weighted least squares over ages 1+ of the per-axis mean square difference against
        // frames since the first observation: msd_b = a + rate^2 * rms(df)_b^2, a = the two
        // detections' noise (2 sigma_d^2, fitted, not taken from the first residuals, which carry
        // the triangulation through the drifting track).
        double S = 0, Sx = 0, Sy = 0, Sxx = 0, Sxy = 0, msd[nb] = {}, dfr[nb] = {};
        for (int b = 1; b < nb; b++) {
          if (nn[b] < 1) continue;
          msd[b] = dd[b] / nn[b];
          dfr[b] = std::sqrt(df2[b] / nn[b]);
          const double w = nn[b], x = dfr[b] * dfr[b], y = msd[b];
          S += w, Sx += w * x, Sy += w * y, Sxx += w * x * x, Sxy += w * x * y;
        }
        const double c = (S * Sxy - Sx * Sy) / std::max(1e-12, S * Sxx - Sx * Sx), a0 = (Sy - c * Sx) / std::max(1e-12, S);
        const double rate = std::sqrt(std::max(0.0, c));
        std::printf("drift calibration on %zu unlabelled points: first-observation residual %.3f px per axis; fit: "
                    "detection sigma %.3f px per axis, drift rate %.5f px per dump frame per axis\n  age: obs, frames since "
                    "first (RMS), RMS difference from the first observation per axis, fit",
                    used, std::sqrt(sig2), std::sqrt(std::max(0.0, a0 / 2)), rate);
        for (int b = 1; b < nb; b++)
          if (nn[b] >= 1)
            std::printf("; %s: %.0f, %.1f, %.3f, %.3f", ageName[b], nn[b] / 2, dfr[b], std::sqrt(msd[b]),
                        std::sqrt(std::max(0.0, a0 + c * dfr[b] * dfr[b])));
        std::printf("\n");
        // The capped drift --drift RATE SEED --drift-cap CAP injects: per axis min(RATE df, CAP)
        // RMS. Grid fit of (RATE, CAP) to the per-axis RMS difference by age (no detection noise).
        double best = 1e30, bR = 0, bC = 0;
        for (double R = 0.002; R <= 0.08; R += 0.0005)
          for (double C = 0.2; C <= 4.0; C += 0.02) {
            double m[nb] = {}, e = 0;
            for (const auto& q : obsDf) m[q.first] += std::pow(std::min(R * q.second, C), 2);
            for (int b = 1; b < nb; b++)
              if (nn[b] >= 1) e += nn[b] * std::pow(std::sqrt(m[b] / (nn[b] / 2)) - std::sqrt(msd[b]), 2);
            if (e < best) best = e, bR = R, bC = C;
          }
        double m[nb] = {};
        for (const auto& q : obsDf) m[q.first] += std::pow(std::min(bR * q.second, bC), 2);
        {
          // S2e: signed along-motion mean (motion = the track's first to last true projection),
          // across-motion mean, and the remainder RMS per axis after the along mean, by frames
          // since the first observation; SE clustered by point.
          const double edges[] = {0, 15, 30, 60, 120, 240, 1e9};
          const int nf = 6;
          std::vector<std::vector<double>> pa(nf), pc(nf);
          std::vector<std::vector<std::pair<double, cv::Vec2d>>> raw(nf);  // (df, d in (along, across))
          for (size_t j = 0; j < job0.X.size(); j++) {
            if (!ok[j] || lab[job0.pointId[j]]) continue;
            std::vector<std::pair<int, cv::Point2f>> ob = job0.obs[j];
            std::sort(ob.begin(), ob.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
            cv::Point2d u0, ua, ub;
            if (ob.size() < 2 || !project(d.kfs[ob[0].first].truth, Xt[j], u0) ||
                !project(d.kfs[ob.back().first].truth, Xt[j], ub))
              continue;
            cv::Vec2d m(ub.x - u0.x, ub.y - u0.y);
            if (cv::norm(m) < 1e-9) continue;
            m *= 1 / cv::norm(m);
            const cv::Vec2d r0(ob[0].second.x - u0.x, ob[0].second.y - u0.y);
            double sa[nf] = {}, sc[nf] = {};
            int cn[nf] = {};
            for (size_t i = 1; i < ob.size(); i++) {
              if (!project(d.kfs[ob[i].first].truth, Xt[j], ua)) continue;
              const cv::Vec2d r(ob[i].second.x - ua.x - r0[0], ob[i].second.y - ua.y - r0[1]);
              const double df = d.kfs[ob[i].first].frame - d.kfs[ob[0].first].frame;
              int b = 0;
              while (b + 1 < nf && df >= edges[b + 1]) b++;
              const double al = r.dot(m), ac = r[0] * -m[1] + r[1] * m[0];
              sa[b] += al, sc[b] += ac, cn[b]++;
              raw[b].push_back({df, cv::Vec2d(al, ac)});
            }
            for (int b = 0; b < nf; b++)
              if (cn[b]) pa[b].push_back(sa[b] / cn[b]), pc[b].push_back(sc[b] / cn[b]);
          }
          auto ms = [](const std::vector<double>& v, double& mean, double& se) {
            mean = 0;
            for (double x : v) mean += x;
            mean /= std::max<size_t>(1, v.size());
            double q = 0;
            for (double x : v) q += (x - mean) * (x - mean);
            se = v.size() > 1 ? std::sqrt(q / (v.size() - 1) / v.size()) : 0;
          };
          std::printf("  S2e by frames since the first observation: bin [obs, points, mean frames] along mean (SE), across "
                      "mean (SE), remainder RMS per axis\n");
          dmF.clear(), dmAlong.clear(), dmRem.clear();
          for (int b = 0; b < nf; b++) {
            if (raw[b].empty()) continue;
            double am, ase, cm, cse, mf = 0, ra = 0;
            ms(pa[b], am, ase);
            ms(pc[b], cm, cse);
            // Observation-weighted along mean for the model and the remainder (both axes).
            double aw = 0;
            for (const auto& q : raw[b]) mf += q.first, aw += q.second[0];
            mf /= raw[b].size();
            aw /= raw[b].size();
            for (const auto& q : raw[b]) ra += std::pow(q.second[0] - aw, 2) + std::pow(q.second[1], 2);
            const double rem = std::sqrt(ra / (2.0 * raw[b].size()));
            std::printf("    [%g, %g) [%zu, %zu, %.1f]: along %+.3f (%.3f, %+.1f SE), obs-weighted %+.3f; across %+.3f (%.3f, %+.1f SE); "
                        "remainder %.3f\n",
                        edges[b], edges[b + 1], raw[b].size(), pa[b].size(), mf, am, ase, ase > 0 ? am / ase : 0.0, aw, cm,
                        cse, cse > 0 ? cm / cse : 0.0, rem);
            dmF.push_back(mf), dmAlong.push_back(aw), dmRem.push_back(rem);
          }
        }
        std::printf("  capped fit: --drift %.4f SEED --drift-cap %.2f; per age", bR, bC);
        for (int b = 1; b < nb; b++)
          if (nn[b] >= 1) std::printf(" %s: %.3f (data %.3f)", ageName[b], std::sqrt(m[b] / (nn[b] / 2)), std::sqrt(msd[b]));
        std::printf("\n");
      }
      if (truthObs >= 0) {
        cv::RNG rng(4242);
        std::vector<char> profLab(d.pts.size(), 0);
        if (!profEdgePath.empty()) readLabels(profEdgePath, profLab);
        size_t replaced = 0, dropped = 0;
        double frames = 0;
        size_t tracks = 0;
        size_t keptReal = 0;
        cv::RNG slopeRng(injectSeed * 31337u + 5u);
        if (injectSeed && oneSurfSlopes.empty())
          std::fprintf(stderr, "mapperpass: --inject-slopes needs --track-slopes with one-surface tracks\n");
        for (size_t j = 0; j < job0.X.size(); j++) {
          if (!swapSel.empty() && !swapSel[j]) {
            keptReal++;
            continue;
          }
          if (truthFrac < 1) {
            cv::RNG sel(truthFracSeed * 7919u + (unsigned)job0.pointId[j] * 2654435761u);
            if (sel.uniform(0.0, 1.0) >= truthFrac) {
              keptReal++;
              continue;
            }
          }
          const double trackSlope =
              oneSurfSlopes.empty() ? 0.0 : oneSurfSlopes[(size_t)slopeRng.uniform(0, (int)oneSurfSlopes.size())];
          int f0 = 1 << 30, f1 = -1;
          for (const auto& o : job0.obs[j]) f0 = std::min(f0, d.kfs[o.first].frame), f1 = std::max(f1, d.kfs[o.first].frame);
          frames += f1 - f0 + 1;
          tracks++;
          // S2d: a per-track drift in a fixed random direction, growing linearly with frames
          // since the track's first observation (per-axis RMS rate driftRate px/frame).
          cv::RNG tr(driftSeed * 1000003u + (unsigned)job0.pointId[j]);
          const double ang = tr.uniform(0.0, 2 * CV_PI), mag = driftRate * std::sqrt(2.0);
          cv::Vec2d u(std::cos(ang), std::sin(ang));
          if (driftAlong != 0 && ok[j]) {
            int ka = 1 << 30, kb = -1;
            for (const auto& o : job0.obs[j]) ka = std::min(ka, o.first), kb = std::max(kb, o.first);
            cv::Point2d pa, pb;
            if (project(d.kfs[ka].truth, Xt[j], pa) && project(d.kfs[kb].truth, Xt[j], pb)) {
              const cv::Vec2d m(pb.x - pa.x, pb.y - pa.y);
              if (cv::norm(m) > 1e-9) u = m * (driftAlong / cv::norm(m));
            }
          }
          for (auto& o : job0.obs[j]) {
            cv::Point2d uv;
            if (!ok[j] || !project(d.kfs[o.first].truth, Xt[j], uv)) {
              dropped++;
              continue;
            }
            const double df = d.kfs[o.first].frame - f0;
            double dm = std::min(mag * df, driftCap * std::sqrt(2.0));
            cv::Vec2d add = dm * u;
            if (driftModel && !dmF.empty()) {
              // Interpolated measured curves (zero at df = 0).
              auto at = [&](const std::vector<double>& y) {
                if (df <= dmF[0]) return y[0] * df / std::max(1e-9, dmF[0]);
                for (size_t b = 1; b < dmF.size(); b++)
                  if (df <= dmF[b]) return y[b - 1] + (y[b] - y[b - 1]) * (df - dmF[b - 1]) / (dmF[b] - dmF[b - 1]);
                return y.back();
              };
              int ka = 1 << 30, kb = -1;
              for (const auto& q : job0.obs[j]) ka = std::min(ka, q.first), kb = std::max(kb, q.first);
              cv::Point2d pa, pb;
              cv::Vec2d m(0, 0);
              if (ok[j] && project(d.kfs[ka].truth, Xt[j], pa) && project(d.kfs[kb].truth, Xt[j], pb)) {
                m = cv::Vec2d(pb.x - pa.x, pb.y - pa.y);
                if (cv::norm(m) > 1e-9) m *= 1 / cv::norm(m);
              }
              const cv::Vec2d ur(std::cos(ang), std::sin(ang));
              add = (profOne.empty() ? at(dmAlong) * m : cv::Vec2d(0, 0)) +
                    (noRemainder ? 0.0 : at(dmRem)) * std::sqrt(2.0) * ur;
            }
            if (!profOne.empty() && ok[j]) {
              // Local motion: towards the track's next observation (the last: from the previous).
              int prevK = -1, nextK = 1 << 30, k0 = 1 << 30;
              for (const auto& q : job0.obs[j]) {
                k0 = std::min(k0, q.first);
                if (q.first < o.first) prevK = std::max(prevK, q.first);
                if (q.first > o.first) nextK = std::min(nextK, q.first);
              }
              const int other = nextK < (1 << 30) ? nextK : prevK;
              cv::Point2d po;
              if (other >= 0 && project(d.kfs[other].truth, Xt[j], po)) {
                cv::Vec2d m(po.x - uv.x, po.y - uv.y);
                if (other < o.first) m = -m;
                if (cv::norm(m) > 1e-9) {
                  m *= 1 / cv::norm(m);
                  const int age = o.first - k0, b = age == 0 ? 0 : age == 1 ? 1 : age <= 4 ? 2 : age <= 9 ? 3 : 4;
                  const std::vector<double>& pr = profLab[job0.pointId[j]] && !profEdge.empty() ? profEdge : profOne;
                  add += pr[b] * m;
                }
              }
            }
            if (injectSeed && !oneSurfSlopes.empty() && ok[j]) {
              std::vector<std::pair<int, cv::Point2f>> ob = job0.obs[j];
              std::sort(ob.begin(), ob.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
              size_t i = 0;
              while (i < ob.size() && ob[i].first != o.first) i++;
              cv::Vec2d m;
              if (ob.size() >= 2 && i < ob.size() && localMotion(ob, i, Xt[j], uv, m))
                add += trackSlope * df * m;
            }
            o.second = cv::Point2f((float)(uv.x + add[0] + rng.gaussian(truthObs)),
                                   (float)(uv.y + add[1] + rng.gaussian(truthObs)));
            replaced++;
          }
        }
        if (truthFrac < 1)
          std::printf("truth tracks: fraction %.2f (seed %u); %zu tracks keep their real observations\n", truthFrac,
                      truthFracSeed, keptReal);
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
    {
      const char* why[] = {"-", "cost tolerance", "stalled (no attempt decreased the cost)", "iteration cap"};
      std::printf("  convergence: stop %s; last relative decrease %.2e; at the last linearisation |gradient|max %.3e, "
                  "last step |dx|max %.3e\n",
                  why[std::max(0, std::min(3, r.solve.stopReason))], r.solve.lastGain, r.solve.gradInf, r.solve.stepInf);
    }
    // Against the dump's truth poses, when every keyframe has one: the camera centres' median
    // error after a similarity alignment (the suite's "cam" column), for the dump and the pass.
    // (Keyframes without a truth pose are left out.)
    int withTruth = 0;
    for (const auto& k : d.kfs) withTruth += k.hasTruth;
    if (withTruth >= 3) {
      double lastScaleErr = 0;
      auto camMed = [&](const std::vector<sfm::Pose>& ps) {
        std::vector<cv::Vec3d> e, t;
        for (size_t i = 0; i < ps.size(); i++) {
          if (!d.kfs[i].hasTruth) continue;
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
      if (!refUp.empty()) {
        auto metric = [&](const std::vector<sfm::Pose>& ps, const cv::Vec3d& gModel) {
          std::vector<cv::Vec3d> e, t, u;
          std::vector<sfm::Pose> P;
          for (size_t i = 0; i < ps.size() && i < refUp.size(); i++) {
            if (cv::norm(refUp[i]) < 0.5 || !d.kfs[i].hasTruth) continue;
            e.push_back(ps[i].center());
            t.push_back(d.kfs[i].truth.center());
            u.push_back(refUp[i]);
            P.push_back(ps[i]);
          }
          const eval::Similarity S = eval::align(e, t, true);
          std::vector<double> err;
          for (size_t i = 0; i < e.size(); i++) err.push_back(cv::norm(S.apply(e[i]) - t[i]));
          const eval::MetricEval me = eval::evalMetric(e, t, P, -gModel * (1 / cv::norm(gModel)), u);
          std::printf("%s scale error %+.2f%%, gravity error %.2f deg, rigid RMSE %.1f mm, similarity RMSE %.1f mm;",
                      "", me.scaleErrPct, me.gravDeg, me.ateRmseMm, 1000 * eval::rms(err));
        };
        std::printf("  metric (EuRoC; gravity against OpenVINS): dump");
        metric(dumpPoses, job0.gravity);
        std::printf(" pass");
        metric(r.poses, r.gravity);
        std::printf("\n");
      }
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
