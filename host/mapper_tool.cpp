// sfm_host mapperpass: the S4a global mapper's pass (core/mapper.hpp) on a map dump, offline.
//
//   sfm_host mapperpass DUMP [--iters N] [--passes N] [--full N] [--force]
//                            [--no-kernel] [--merged FILE] [--pairs FILE] [--readout S] [--imu-noise K]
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
  double imuScale = 1;  // --imu-noise K: the IMU's noise and bias walk densities times K (a diagnostic)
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
  for (size_t m = 0; m < d.pts.size(); m++) {
    std::vector<std::pair<int, cv::Point2f>> ob;
    for (size_t i = 0; i < d.pts[m].kf.size(); i++)
      if (d.pts[m].kf[i] >= 0 && d.pts[m].kf[i] <= job0.ks) ob.push_back({d.pts[m].kf[i], d.pts[m].px[i]});
    if (ob.size() < 2) continue;
    job0.pointId.push_back((int)m);
    job0.X.push_back(d.pts[m].X);
    job0.obs.push_back(ob);
  }
  sfm::MapperOptions o;  // the scanner's defaults: outlier 3 px, Huber 1.5 px, pixel sigma 1 (640 px)
  o.huberPx = d.huberPx * 640.0 / d.width;
  o.pixelSigma = d.pixelSigma * 640.0 / d.width;
  o.crossVisitKernel = kernel;
  o.readoutS = readout;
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
      auto camMed = [&](const std::vector<sfm::Pose>& ps) {
        std::vector<cv::Vec3d> e, t;
        for (size_t i = 0; i < ps.size(); i++) {
          e.push_back(ps[i].center());
          t.push_back(d.kfs[i].truth.center());
        }
        const eval::Similarity S = eval::align(e, t, true);
        std::vector<double> err;
        for (size_t i = 0; i < e.size(); i++) err.push_back(cv::norm(S.apply(e[i]) - t[i]));
        return 1000 * eval::pct(err, 0.5);
      };
      std::vector<sfm::Pose> dumpPoses;
      for (const auto& k : d.kfs) dumpPoses.push_back(k.pose);
      std::printf("  against truth: camera median after similarity: dump %.2f mm, pass %.2f mm\n", camMed(dumpPoses),
                  camMed(r.poses));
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
