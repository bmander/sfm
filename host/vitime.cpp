// sfm_vitime: the visual-inertial bundle adjustment run on a map dump (mapdump.hpp) as one
// problem, timed per phase (S0 of the streaming whole-scene design, part 3c).
//
//   sfm_vitime DUMP [--solver dense|sparse|both] [--iters N | --converge] [--prefix N]
//                   [--window W] [--links valid|all] [--link-td final|built] [--no-gravity]
//                   [--check] [--restart-check] [--write-tum PREFIX] [--rs SKEW_MS] [--lever X,Y,Z]
//                   [--lever-free] [--td-add MS] [--accel-scale S] [--focal-scale S] [--ba-prior X,Y,Z]
//                   [--residuals FILE]
// Perturbations for sensitivity tests: --td-add shifts the IMU links' time offset, --accel-scale
// multiplies the raw accelerometer samples, --focal-scale reinterprets the observations through
// fx, fy times S.
//
// Problem (default "full"): every keyframe of the dump (or the first N with --prefix), the first
// one's pose fixed (the gauge), gravity's direction estimated (--no-gravity: fixed at -z), all
// map points and observations, one IMU factor per keyframe link that was valid in the run,
// re-integrated from the dump's raw IMU at the final time offset (--link-td built: at the time
// offset each link was built with; --links all: every consecutive pair the samples cover).
// Velocities and biases start from the dump's states (keyframes without one: velocity from the
// neighbouring positions, biases from the nearest keyframe with a state). Settings (Huber,
// pixel sigma, noise densities) are the scanner's, from the dump.
// --window W instead builds the scanner's own local problem at the last keyframe (buildViBA in
// scanner.cpp): the newest W keyframes free, the one before joining with its pose fixed when
// linked, older ones (2W back) anchoring points, a bias prior on the first inertial keyframe.
//
// Solvers: dense is vi_ba.cpp's viBundleAdjust (n x n system, Eigen::LLT), sparse is
// vi_ba_sparse.cpp (block Schur complement, SimplicialLLT with AMD). Both are compiled here with
// SFM_VIBA_PROFILE, so the tool prints per-iteration times of each phase and the flop counts.
// --iters N runs the solver once with up to N iterations (its own stop rule: relative gain
// < 1e-5); --converge runs it until an iteration changes the cost by less than 1e-6 (relative),
// no step is accepted, or 50 iterations, calling it again when its own rule stops it earlier.
// --check runs both solvers from the same start, 1 and then 5 iterations, and prints the
// largest differences of the results (step equivalence). --restart-check compares the cost
// at the end of a call with the cost a fresh call computes on the same state, by term.
// --write-tum PREFIX writes the keyframe poses before and after as PREFIX_before.txt and
// PREFIX_after.txt (replay's trajectory.txt format), for `sfm_host measure --poses`.
// --rs SKEW_MS adds a rolling-shutter model to the sparse solver (vi_ba_sparse.hpp,
// ViRollingShutter): rows read top to bottom over SKEW_MS, the frame time at mid-readout; a
// negative value reads bottom to top. --rs 0 is exactly the plain solve.
//
// Times depend on the machine's load: the 1-minute load average is printed with them.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include <opencv2/calib3d.hpp>

#include "imu.hpp"
#include "mapdump.hpp"
#include "vi_ba.hpp"
#include "vi_ba_profile.hpp"
#include "vi_ba_sparse.hpp"

namespace {

struct Options {
  std::string solver = "sparse";
  int iters = 10;
  bool converge = false;
  int prefix = -1, window = -1;
  bool allLinks = false, builtTd = false, gravity = true, check = false, restartCheck = false;
  std::string tumPrefix;
  std::string residualsPath;  // --residuals FILE: every observation's reprojection residual after the solve
  bool rs = false;
  bool lever = false, leverFree = false, tdFree = false, focalFree = false;  // --lever-free --td-free --focal-free
  double tdAddMs = 0, accelScale = 1, focalScale = 1;  // --td-add, --accel-scale, --focal-scale
  bool baPrior = false;
  cv::Vec3d baValue = cv::Vec3d(0, 0, 0);  // --ba-prior X,Y,Z: every keyframe's ba held there (sigma 1e-4)
  cv::Vec3d leverArm = cv::Vec3d(0, 0, 0);  // --lever X,Y,Z: p_cam_imu (m) in place of the dump's
  double rsSkewMs = 0;  // --rs MS: rolling-shutter readout over the image rows (sparse solver)  // --write-tum: keyframe poses before/after, as replay's trajectory.txt
};

double load1() {
  double l[3] = {-1, -1, -1};
  getloadavg(l, 3);
  return l[0];
}

double angleDeg(const cv::Matx33d& R) {  // atan2 form: accurate for tiny angles too
  const cv::Vec3d v(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));
  return std::atan2(0.5 * cv::norm(v), 0.5 * (cv::trace(R) - 1)) * 180 / CV_PI;
}

// Similarity scale of `b` against `a` (least squares, Umeyama): how much b's spread is a's.
double simScale(const std::vector<cv::Vec3d>& a, const std::vector<cv::Vec3d>& b) {
  const int n = (int)a.size();
  cv::Vec3d ma(0, 0, 0), mb(0, 0, 0);
  for (int i = 0; i < n; i++) {
    ma += a[i];
    mb += b[i];
  }
  ma *= 1.0 / n;
  mb *= 1.0 / n;
  cv::Matx33d C = cv::Matx33d::zeros();
  double var = 0;
  for (int i = 0; i < n; i++) {
    C += (b[i] - mb) * (a[i] - ma).t();
    var += (a[i] - ma).dot(a[i] - ma);
  }
  cv::Mat w, u, vt;
  cv::SVD::compute(cv::Mat(C), w, u, vt);
  const double d = cv::determinant(cv::Mat(u)) * cv::determinant(cv::Mat(vt)) < 0 ? -1 : 1;
  return (w.at<double>(0) + w.at<double>(1) + d * w.at<double>(2)) / var;
}

// Umeyama alignment of `from` onto `to` (to ~ s R from + t), as eval::align does in sfm_host.
struct Sim {
  cv::Matx33d R = cv::Matx33d::eye();
  cv::Vec3d t = cv::Vec3d(0, 0, 0);
  double s = 1;
  cv::Vec3d apply(const cv::Vec3d& x) const { return s * (R * x) + t; }
};
Sim umeyama(const std::vector<cv::Vec3d>& from, const std::vector<cv::Vec3d>& to, bool withScale) {
  const int n = (int)from.size();
  cv::Vec3d mf(0, 0, 0), mt(0, 0, 0);
  for (int i = 0; i < n; i++) {
    mf += from[i];
    mt += to[i];
  }
  mf *= 1.0 / n;
  mt *= 1.0 / n;
  cv::Matx33d C = cv::Matx33d::zeros();
  double var = 0;
  for (int i = 0; i < n; i++) {
    C += (to[i] - mt) * (from[i] - mf).t();
    var += (from[i] - mf).dot(from[i] - mf);
  }
  cv::Mat w, u, vt;
  cv::SVD::compute(cv::Mat(C), w, u, vt);
  cv::Matx33d D = cv::Matx33d::eye();
  if (cv::determinant(cv::Mat(u)) * cv::determinant(cv::Mat(vt)) < 0) D(2, 2) = -1;
  Sim S;
  S.R = cv::Matx33d(cv::Mat(u)) * D * cv::Matx33d(cv::Mat(vt));
  S.s = withScale ? (w.at<double>(0) + w.at<double>(1) + D(2, 2) * w.at<double>(2)) / var : 1;
  S.t = mt - S.s * (S.R * mf);
  return S;
}

// Against the dump's ground truth, as sfm_host's replay reports it (eval::evalMetric): scale
// error from the similarity fit, rigid-only ATE, mean angle between each keyframe's map up (in
// camera axes) and the true up.
struct TruthEval {
  int n = 0;
  double scaleErrPct = 0, ateMm = 0, simMm = 0, gravDeg = -1;
};
TruthEval truthEval(const mapdump::Dump& d, const std::vector<int>& kfOf, const std::vector<sfm::Pose>& poses,
                    const cv::Vec3d& upModel) {
  TruthEval e;
  std::vector<cv::Vec3d> est, gt;
  std::vector<sfm::Pose> ep;
  std::vector<cv::Vec3d> upCam;
  for (size_t i = 0; i < poses.size(); i++) {
    const mapdump::Keyframe& k = d.kfs[kfOf[i]];
    if (!k.hasTruth) continue;
    est.push_back(poses[i].center());
    gt.push_back(k.truth.center());
    ep.push_back(poses[i]);
    upCam.push_back(k.truth.R * cv::Vec3d(0, 0, 1));
  }
  e.n = (int)est.size();
  if (e.n < 3) return e;
  const Sim S = umeyama(est, gt, true), Rg = umeyama(est, gt, false);
  e.scaleErrPct = 100 * (1 / S.s - 1);
  double a = 0, b = 0;
  for (int i = 0; i < e.n; i++) {
    a += std::pow(cv::norm(Rg.apply(est[i]) - gt[i]), 2);
    b += std::pow(cv::norm(S.apply(est[i]) - gt[i]), 2);
  }
  e.ateMm = 1000 * std::sqrt(a / e.n);
  e.simMm = 1000 * std::sqrt(b / e.n);
  if (cv::norm(upModel) > 0) {
    const cv::Vec3d u = upModel * (1 / cv::norm(upModel));
    double sum = 0;
    for (int i = 0; i < e.n; i++)
      sum += std::acos(std::max(-1.0, std::min(1.0, (ep[i].R * u).dot(upCam[i])))) * 180 / CV_PI;
    e.gravDeg = sum / e.n;
  }
  return e;
}

struct Built {
  sfm::ViBAProblem p;
  std::vector<int> kfOf;  // problem keyframe -> dump keyframe
  std::vector<int> ptOf;  // problem point -> dump point
  int links = 0, linksFailed = 0;
};

bool build(const mapdump::Dump& d, const Options& o, Built& B) {
  sfm::ViBAProblem& p = B.p;
  p = sfm::ViBAProblem();
  p.K = d.K;
  p.K.fx *= o.focalScale;  // the observations reinterpreted through a scaled K
  p.K.fy *= o.focalScale;
  p.imu.enabled = true;
  p.imu.R_cam_imu = d.R_cam_imu;
  p.imu.p_cam_imu = o.lever ? o.leverArm : d.p_cam_imu;
  p.imu.gyroNoise = d.gyroNoise;
  p.imu.accelNoise = d.accelNoise;
  p.imu.gyroBiasWalk = d.gyroBiasWalk;
  p.imu.accelBiasWalk = d.accelBiasWalk;
  p.imu.gravity = d.gravity;
  const double td = d.td + 1e-3 * o.tdAddMs;
  p.imu.timeOffset = td;
  p.gravity = cv::Vec3d(0, 0, -d.gravity);
  p.huber = d.huberPx;
  p.pixelSigma = d.pixelSigma;
  p.refineGravity = o.gravity;
  sfm::ImuBuffer buf;
  for (const auto& s : d.gyro) buf.addGyro(s.t, s.v);
  for (const auto& s : d.accel) buf.addAccel(s.t, s.v * o.accelScale);
  const int K = o.prefix > 0 ? std::min(o.prefix, (int)d.kfs.size()) : (int)d.kfs.size();
  std::vector<int> camOf(K, -1);
  // Nearest keyframe with a state, for the biases of those without one.
  auto nearestState = [&](int k) {
    for (int r = 0; r < K; r++) {
      if (k - r >= 0 && d.kfs[k - r].hasState) return k - r;
      if (k + r < K && d.kfs[k + r].hasState) return k + r;
    }
    return -1;
  };
  auto linkOk = [&](int k) { return k + 1 < K && (o.allLinks || d.kfs[k].link == 2); };
  int first = 0, w0 = 0, oldest = 0, a0 = 0;
  std::vector<char> seen(K, 1);
  std::vector<char> usePt(d.pts.size(), 1);
  if (o.window > 0) {
    // As buildViBA (scanner.cpp).
    w0 = std::max(0, K - o.window);
    oldest = w0 - 2 * o.window;
    a0 = w0 > 0 && d.kfs[w0 - 1].link == 2 && d.kfs[w0 - 1].hasState ? w0 - 1 : w0;
    std::fill(seen.begin(), seen.end(), 0);
    for (size_t i = 0; i < d.pts.size(); i++) {
      bool inWin = false;
      for (int k : d.pts[i].kf) inWin = inWin || (k >= w0 && k < K);
      usePt[i] = inWin;
      if (inWin)
        for (int k : d.pts[i].kf)
          if (k >= oldest && k < K) seen[k] = 1;
    }
    for (int k = std::max(0, oldest); k < a0; k++) {
      if (!seen[k]) continue;
      sfm::ViKeyframe f;
      f.t = d.kfs[k].t;
      f.pose = d.kfs[k].pose;
      f.poseFixed = f.speedBiasFixed = true;
      f.inertial = false;
      camOf[k] = (int)p.kfs.size();
      B.kfOf.push_back(k);
      p.kfs.push_back(f);
    }
    first = (int)p.kfs.size();
  }
  const int kStart = o.window > 0 ? a0 : 0;
  for (int k = kStart; k < K; k++) {
    const mapdump::Keyframe& r = d.kfs[k];
    sfm::ViKeyframe f;
    f.t = r.t;
    f.pose = r.pose;
    if (r.hasState) {
      f.v = r.v;
      f.bg = r.bg;
      f.ba = r.ba;
    } else {
      const int s = nearestState(k);
      if (s >= 0) {
        f.bg = d.kfs[s].bg;
        f.ba = d.kfs[s].ba;
      }
      const int a = std::max(0, k - 1), b = std::min(K - 1, k + 1);
      if (b > a && d.kfs[b].t > d.kfs[a].t)
        f.v = (d.kfs[b].pose.center() - d.kfs[a].pose.center()) * (1.0 / (d.kfs[b].t - d.kfs[a].t));
    }
    const bool linked = (k > kStart && linkOk(k - 1)) || linkOk(k);
    if (o.window > 0) {
      f.poseFixed = k < w0 || k == 0;
      f.speedBiasFixed = !r.hasState || !linked;
    } else {
      f.poseFixed = k == 0;
      f.speedBiasFixed = !linked;
    }
    camOf[k] = (int)p.kfs.size();
    B.kfOf.push_back(k);
    p.kfs.push_back(f);
  }
  p.preint.resize(p.kfs.size() - 1);
  for (int k = kStart; k + 1 < K; k++) {
    if (!linkOk(k)) continue;
    double t0 = d.kfs[k].t + td, t1 = d.kfs[k + 1].t + td;
    if (o.builtTd && d.kfs[k].link == 2) {
      t0 = d.kfs[k].linkT0;
      t1 = d.kfs[k].linkT1;
    }
    if (t1 - t0 > 2.5) continue;  // kMaxLinkS
    sfm::ImuPreintegration& pre = p.preint[camOf[k]];
    const sfm::ViKeyframe& f = p.kfs[camOf[k]];
    if (pre.integrate(buf.samples(t0, t1, 0.02), t0, t1, p.imu, f.bg, f.ba, 0.01, 0.05)) B.links++;
    else B.linksFailed++;
  }
  if (o.window > 0)
    p.priors.push_back(sfm::ViPrior::biases(first, p.kfs[first].bg, p.kfs[first].ba, 1e-3, 0.02));
  if (o.baPrior)
    for (int k = 0; k < (int)p.kfs.size(); k++) {
      if (p.kfs[k].speedBiasFixed || !p.kfs[k].inertial) continue;
      p.kfs[k].ba = o.baValue;
      p.priors.push_back(sfm::ViPrior::biases(k, p.kfs[k].bg, o.baValue, 1.0, 1e-4));
    }
  for (size_t i = 0; i < d.pts.size(); i++) {
    if (!usePt[i]) continue;
    const mapdump::Point& m = d.pts[i];
    int nObs = 0;
    for (int k : m.kf) nObs += k < K && (o.window > 0 ? k >= oldest : true) && camOf[k] >= 0;
    if (nObs < 2) continue;
    const int j = (int)p.pts.size();
    p.pts.push_back(m.X);
    B.ptOf.push_back((int)i);
    for (size_t q = 0; q < m.kf.size(); q++) {
      const int k = m.kf[q];
      if (k < K && (o.window > 0 ? k >= oldest : true) && camOf[k] >= 0)
        p.obs.push_back({camOf[k], j, cv::Point2d(m.px[q])});
    }
  }
  return !p.kfs.empty();
}

typedef sfm::ViBAResult (*Solver)(sfm::ViBAProblem&, int);

const sfm::ViRollingShutter* gRs = nullptr;  // --rs
sfm::ViLeverArm* gLever = nullptr;           // --lever-free
sfm::ViBAResult sparseSolve(sfm::ViBAProblem& p, int it) { return sfm::viBundleAdjustSparse(p, it, gRs, gLever); }

// --rs: each observation's time after its keyframe, (row / rows - 1/2) x skew (the frame time
// is mid-readout), and each keyframe's body angular rate, the mean gyro over +-10 ms of its
// time on the IMU clock less the keyframe's gyro bias.
sfm::ViRollingShutter rollingShutter(const mapdump::Dump& d, const Built& B, double skewS) {
  sfm::ViRollingShutter rs;
  for (const sfm::BAObs& ob : B.p.obs) rs.obsDt.push_back((ob.px.y / d.height - 0.5) * skewS);
  for (size_t i = 0; i < B.p.kfs.size(); i++) {
    const double t = d.kfs[B.kfOf[i]].t + d.td;
    cv::Vec3d w(0, 0, 0);
    int n = 0;
    for (const mapdump::Sample& g : d.gyro)
      if (std::abs(g.t - t) <= 0.01) {
        w += g.v;
        n++;
      }
    rs.omega.push_back(n ? w * (1.0 / n) - B.p.kfs[i].bg : cv::Vec3d(0, 0, 0));
  }
  return rs;
}

struct RunOut {
  sfm::ViBAProfile prof;
  sfm::ViBAResult last;
  double wallMs = 0, firstCost = 0;
  int iterations = 0;
  std::string stop;
  std::vector<sfm::ViBAResult> calls;  // --converge: each solver call
};

RunOut solve(Solver fn, sfm::ViBAProblem& p, const Options& o) {
  RunOut out;
  sfm::viBAProfile() = &out.prof;
  const auto t0 = std::chrono::steady_clock::now();
  if (!o.converge) {
    out.last = fn(p, o.iters);
    out.firstCost = out.last.initialCost;
    out.iterations = out.last.iterations;
    out.stop = out.iterations >= o.iters ? "iteration cap" : "solver's own stop (gain < 1e-5 or no step)";
  } else {
    // One call with the remaining iteration budget (damping carries over between iterations, as
    // in the scanner); if the solver stops by its own rule (gain < 1e-5) while the last relative
    // change is still >= 1e-6, call it again (damping restarts), up to 50 iterations in all.
    double prevCost = -1;
    int calls = 0;
    while (out.iterations < 50 && out.stop.empty()) {
      const size_t before = out.prof.it.size();
      out.last = fn(p, 50 - out.iterations);
      if (calls++ == 0) out.firstCost = out.last.initialCost;
      out.prof.schurProducts /= calls > 1 ? 2 : 1;  // set up again by each call: count one build
      if (prevCost < 0) prevCost = out.last.initialCost;
      out.iterations += out.last.iterations;
      out.calls.push_back(out.last);
      if (out.last.iterations == 0 || !(out.last.finalCost < out.last.initialCost)) {
        out.stop = "no step accepted";
        break;
      }
      for (size_t i = before; i < out.prof.it.size(); i++) {
        const double c = out.prof.it[i].cost;
        if (out.stop.empty() && (prevCost - c) / std::max(prevCost, 1e-12) < 1e-6) {
          char b[96];
          std::snprintf(b, sizeof b, "relative cost change < 1e-6 (first at iteration %zu)", i + 1);
          out.stop = b;
        }
        prevCost = c;
      }
    }
    if (out.stop.empty()) out.stop = "50 iterations";
    if (calls > 1) out.stop += ", " + std::to_string(calls) + " solver calls (damping restarted)";
  }
  out.wallMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  sfm::viBAProfile() = nullptr;
  return out;
}

void report(const char* name, const RunOut& r, const sfm::ViBAProblem& p, double loadBefore) {
  const sfm::ViBAProfile& f = r.prof;
  std::printf("\n[%s] n = %d unknowns in the reduced system, %zu keyframes, %zu points, %zu observations\n", name, f.n,
              p.kfs.size(), p.pts.size(), p.obs.size());
  std::printf("flops: Schur build %.3g (%.3g 6x3x6 block products at 216), factorisation %.3g%s\n", 216 * f.schurProducts,
              f.schurProducts, f.factorFlops,
              f.nnzL ? "" : " (dense n^3/3)");
  if (f.nnzL) std::printf("sparse: nnz(S lower) %ld, nnz(L) %ld (%.1f MB)\n", f.nnzS, f.nnzL, f.nnzL * 12 / 1e6);
  std::printf("cost %.6g -> %.6g (reproj %.6g imu %.6g bias %.6g prior %.6g), %d iterations, stop: %s\n", r.firstCost,
              r.last.finalCost, r.last.reprojCost, r.last.imuCost, r.last.biasCost, r.last.priorCost, r.iterations,
              r.stop.c_str());
  std::printf("times (ms; load average %.1f before, %.1f after): setup %.1f, final %.1f, wall %.0f\n", loadBefore, load1(),
              f.msSetup, f.msFinal, r.wallMs);
  std::printf("  it  attempts  linearize     schur    factor    update      cost   total   cost after\n");
  double prev = r.firstCost;
  bool mono = true;
  size_t call = 0, callEnd = r.calls.empty() ? f.it.size() : r.calls[0].iterations;
  for (size_t i = 0; i < f.it.size(); i++) {
    if (i == callEnd && call + 1 < r.calls.size()) {  // a new call starts from its own cost
      call++;
      callEnd += r.calls[call].iterations;
      prev = r.calls[call].initialCost;
      std::printf("  -- solver call %zu: starting cost %.8g (the previous call ended at %.8g)\n", call + 1, prev,
                  r.calls[call - 1].finalCost);
    }
    const sfm::ViBAProfileIter& q = f.it[i];
    std::printf("  %2zu  %8d %10.1f %9.1f %9.1f %9.1f %9.1f %7.0f   %.8g\n", i + 1, q.attempts, q.msLinearize, q.msSchur,
                q.msFactor, q.msUpdate, q.msCost, q.msLinearize + q.msSchur + q.msFactor + q.msUpdate + q.msCost, q.cost);
    mono = mono && q.cost <= prev;
    prev = q.cost;
  }
  std::printf("%s\n", mono ? "cost non-increasing in every iteration" : "cost INCREASED in some iteration");
}

// TUM lines as eval::writeTum writes them (time = the keyframe's frame time; camera-to-world).
bool writeTum(const std::string& path, const std::vector<double>& t, const std::vector<sfm::Pose>& P) {
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) return false;
  std::fprintf(f, "# time tx ty tz qx qy qz qw (camera-to-world)\n");
  for (size_t i = 0; i < P.size(); i++) {
    const cv::Matx33d Rwc = P[i].R.t();
    const cv::Vec3d C = P[i].center();
    cv::Vec3d r;
    cv::Rodrigues(cv::Mat(Rwc), r);
    const double th = cv::norm(r), s = th > 1e-12 ? std::sin(th / 2) / th : 0.5;
    std::fprintf(f, "%.9f %.6f %.6f %.6f %.9f %.9f %.9f %.9f\n", t[i], C[0], C[1], C[2], r[0] * s, r[1] * s, r[2] * s,
                 std::cos(th / 2));
  }
  std::fclose(f);
  return true;
}

void oracle(const mapdump::Dump& d, const Built& B, const sfm::ViBAProblem& after, const Options& o) {
  std::vector<cv::Vec3d> a, b;
  double rot = 0;
  for (size_t i = 0; i < after.kfs.size(); i++) {
    const int k = B.kfOf[i];
    a.push_back(d.kfs[k].pose.center());
    b.push_back(after.kfs[i].pose.center());
    rot = std::max(rot, angleDeg(after.kfs[i].pose.R * d.kfs[k].pose.R.t()));
  }
  double mv = 0;
  for (size_t i = 0; i < a.size(); i++) mv = std::max(mv, cv::norm(a[i] - b[i]));
  const cv::Vec3d g = after.gravity;
  const double tilt = std::acos(std::max(-1.0, std::min(1.0, -g[2] / cv::norm(g)))) * 180 / CV_PI;
  std::printf("oracle: keyframe centres after / before, similarity scale %.5f (%+.3f%%); gravity tilt from the map's -z "
              "%.3f deg; largest keyframe move %.3f, rotation %.3f deg\n",
              simScale(a, b), 100 * (simScale(a, b) - 1), tilt, mv, rot);
  std::printf("gravity after (%.6f %.6f %.6f) m/s^2 in the map\n", g[0], g[1], g[2]);
  // Against the truth, when the dump has it: before (the scanner's map, with the up its snapshot
  // reported, and with the problem's starting gravity, the map's -z) and after (up = -gravity).
  std::vector<sfm::Pose> pb, pa;
  for (size_t i = 0; i < after.kfs.size(); i++) {
    pb.push_back(d.kfs[B.kfOf[i]].pose);
    pa.push_back(after.kfs[i].pose);
  }
  const TruthEval e0 = truthEval(d, B.kfOf, pb, cv::norm(d.up) > 0 ? d.up : cv::Vec3d(0, 0, 1)), e0z = truthEval(d, B.kfOf, pb, cv::Vec3d(0, 0, 1)),
                  e1 = truthEval(d, B.kfOf, pa, -g);
  if (e0.n >= 3) {
    std::printf("truth (%d keyframes): before: scale error %+.2f%%, gravity error %.2f deg (snapshot up%s; %.2f deg with "
                "the map's +z), rigid ATE %.1f mm, similarity RMSE %.1f mm\n",
                e0.n, e0.scaleErrPct, e0.gravDeg, cv::norm(d.up) > 0 ? "" : " not in the dump: +z", e0z.gravDeg, e0.ateMm,
                e0.simMm);
    std::printf("truth: after:  scale error %+.2f%%, gravity error %.2f deg (up = -estimated gravity), rigid ATE %.1f mm, "
                "similarity RMSE %.1f mm\n",
                e1.scaleErrPct, e1.gravDeg, e1.ateMm, e1.simMm);
    // Gravity error per 30 s of keyframes, before and after.
    std::printf("truth: gravity error per 30 s (before -> after):");
    const double t0 = d.kfs[B.kfOf[0]].t;
    for (double a = 0;; a += 30) {
      std::vector<int> idx;
      std::vector<sfm::Pose> sb, sa;
      bool any = false;
      for (size_t i = 0; i < after.kfs.size(); i++) {
        const double t = d.kfs[B.kfOf[i]].t - t0;
        any = any || t >= a;
        if (t < a || t >= a + 30) continue;
        idx.push_back(B.kfOf[i]);
        sb.push_back(pb[i]);
        sa.push_back(pa[i]);
      }
      if (!any) break;
      if (idx.size() < 3) continue;
      const TruthEval gb = truthEval(d, idx, sb, cv::norm(d.up) > 0 ? d.up : cv::Vec3d(0, 0, 1)),
                      ga = truthEval(d, idx, sa, -g);
      std::printf(" [%.0f-%.0f s: %.2f -> %.2f deg]", a, a + 30, gb.gravDeg, ga.gravDeg);
    }
    std::printf("\n");
  }
  // Accelerometer and gyro bias, mean over the keyframes (IMU body axes of the run), before
  // (the dump's states, keyframes that had one) and after.
  cv::Vec3d ba0(0, 0, 0), ba1(0, 0, 0), bg0(0, 0, 0), bg1(0, 0, 0);
  int n0 = 0;
  for (size_t i = 0; i < after.kfs.size(); i++) {
    const mapdump::Keyframe& k = d.kfs[B.kfOf[i]];
    if (k.hasState) {
      ba0 += k.ba;
      bg0 += k.bg;
      n0++;
    }
    ba1 += after.kfs[i].ba;
    bg1 += after.kfs[i].bg;
  }
  const double n1 = (double)after.kfs.size();
  if (n0) {
    ba0 *= 1.0 / n0;
    bg0 *= 1.0 / n0;
  }
  std::printf("biases, mean over keyframes (body axes): ba before (%.4f %.4f %.4f) after (%.4f %.4f %.4f) m/s^2; "
              "bg before (%.5f %.5f %.5f) after (%.5f %.5f %.5f) rad/s\n",
              ba0[0], ba0[1], ba0[2], ba1[0] / n1, ba1[1] / n1, ba1[2] / n1, bg0[0], bg0[1], bg0[2], bg1[0] / n1,
              bg1[1] / n1, bg1[2] / n1);
  if (!o.residualsPath.empty()) {
    const std::vector<cv::Vec2d> r = sfm::viReprojResiduals(after, gRs);
    FILE* f = std::fopen(o.residualsPath.c_str(), "w");
    if (f) {
      std::fprintf(f, "# dump_point dump_kf frame u v ru rv (pixels, predicted - observed, after the solve)\n");
      for (size_t i = 0; i < after.obs.size(); i++) {
        const sfm::BAObs& ob = after.obs[i];
        const int k = B.kfOf[ob.cam];
        std::fprintf(f, "%d %d %d %.2f %.2f %.4f %.4f\n", B.ptOf[ob.pt], k, d.kfs[k].frame, ob.px.x, ob.px.y, r[i][0],
                     r[i][1]);
      }
      std::fclose(f);
    }
    std::printf("%s %s (%zu observation residuals)\n", f ? "wrote" : "could not write", o.residualsPath.c_str(),
                after.obs.size());
  }
  if (!o.tumPrefix.empty()) {
    std::vector<double> t;
    for (size_t i = 0; i < after.kfs.size(); i++) t.push_back(d.kfs[B.kfOf[i]].t);
    const bool ok = writeTum(o.tumPrefix + "_before.txt", t, pb) && writeTum(o.tumPrefix + "_after.txt", t, pa);
    std::printf("%s %s_before.txt and _after.txt (for sfm_host measure --poses ... --poses-metric)\n",
                ok ? "wrote" : "could not write", o.tumPrefix.c_str());
  }
}

}  // namespace

int main(int argc, char** argv) {
  Options o;
  std::string path;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    if (a == "--solver") o.solver = next();
    else if (a == "--iters") o.iters = std::atoi(next().c_str());
    else if (a == "--converge") o.converge = true;
    else if (a == "--prefix") o.prefix = std::atoi(next().c_str());
    else if (a == "--window") o.window = std::atoi(next().c_str());
    else if (a == "--links") o.allLinks = next() == "all";
    else if (a == "--link-td") o.builtTd = next() == "built";
    else if (a == "--no-gravity") o.gravity = false;
    else if (a == "--check") o.check = true;
    else if (a == "--restart-check") o.restartCheck = true;
    else if (a == "--write-tum") o.tumPrefix = next();
    else if (a == "--residuals") o.residualsPath = next();
    else if (a == "--lever") {
      o.lever = std::sscanf(next().c_str(), "%lf,%lf,%lf", &o.leverArm[0], &o.leverArm[1], &o.leverArm[2]) == 3;
    } else if (a == "--ba-prior") {
      o.baPrior = std::sscanf(next().c_str(), "%lf,%lf,%lf", &o.baValue[0], &o.baValue[1], &o.baValue[2]) == 3;
    } else if (a == "--td-add") {
      o.tdAddMs = std::atof(next().c_str());
    } else if (a == "--accel-scale") {
      o.accelScale = std::atof(next().c_str());
    } else if (a == "--focal-scale") {
      o.focalScale = std::atof(next().c_str());
    } else if (a == "--lever-free") {
      o.leverFree = true;
    } else if (a == "--td-free") {
      o.tdFree = true;
    } else if (a == "--focal-free") {
      o.focalFree = true;
    } else if (a == "--rs") {
      o.rs = true;
      o.rsSkewMs = std::atof(next().c_str());
    }
    else if (a[0] != '-' && path.empty()) path = a;
    else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }
  mapdump::Dump d;
  std::string err;
  if (path.empty() || !mapdump::load(path, d, &err)) {
    std::fprintf(stderr, "usage: sfm_vitime DUMP [options] (%s)\n", err.c_str());
    return 2;
  }
  if (!d.metric) std::printf("warning: the map is not metric; the IMU factors will fight its scale\n");
  Built B;
  if (!build(d, o, B)) {
    std::fprintf(stderr, "empty problem\n");
    return 2;
  }
  std::printf("%s: %s problem, %zu keyframes (%s), %zu points, %zu observations, %d IMU links (%d failed to "
              "integrate), td %.2f ms (%s), gravity %s\n",
              d.name.c_str(), o.window > 0 ? "window" : "full", B.p.kfs.size(),
              o.prefix > 0 ? ("first " + std::to_string(o.prefix)).c_str() : "all", B.p.pts.size(), B.p.obs.size(),
              B.links, B.linksFailed, 1e3 * d.td, o.builtTd ? "as each link was built" : "final", o.gravity ? "estimated" : "fixed");
  sfm::ViRollingShutter rsModel;
  if (o.rs) {
    if (o.solver != "sparse") {
      std::fprintf(stderr, "--rs needs --solver sparse\n");
      return 2;
    }
    rsModel = rollingShutter(d, B, o.rsSkewMs * 1e-3);
    gRs = &rsModel;
    double wmax = 0;
    for (const cv::Vec3d& w : rsModel.omega) wmax = std::max(wmax, cv::norm(w));
    std::printf("rolling shutter: readout %.3f ms over %d rows (observation shift %+.2f .. %+.2f ms), keyframe "
                "angular rate up to %.2f rad/s\n",
                o.rsSkewMs, d.height, -0.5 * o.rsSkewMs, 0.5 * o.rsSkewMs, wmax);
  }
  sfm::ViLeverArm leverModel;
  if (o.leverFree || o.tdFree || o.focalFree) {
    if (o.solver != "sparse") {
      std::fprintf(stderr, "--lever-free / --td-free / --focal-free need --solver sparse\n");
      return 2;
    }
    if (o.tdFree && !o.rs) {
      std::fprintf(stderr, "--td-free needs --rs (--rs 0 for a global shutter)\n");
      return 2;
    }
    gLever = &leverModel;
    leverModel.freeLever = o.leverFree;
    leverModel.freeTd = o.tdFree;
    leverModel.freeFocal = o.focalFree;
    if (o.leverFree)
      std::printf("lever arm free: prior mean (0, 0, 0), sigma (%.3f %.3f %.3f) m; starting at (%.4f %.4f %.4f)\n",
                  leverModel.priorSigma[0], leverModel.priorSigma[1], leverModel.priorSigma[2], B.p.imu.p_cam_imu[0],
                  B.p.imu.p_cam_imu[1], B.p.imu.p_cam_imu[2]);
    if (o.tdFree)
      std::printf("time offset free: prior 0 +- %.1f ms (observation times shifted against the keyframe states)\n",
                  1e3 * leverModel.tdPriorSigma);
    if (o.focalFree) std::printf("focal scale free: prior 1 +- %.3f\n", leverModel.focalPriorSigma);
  }
  if (o.check) {
    for (int its : {1, 5}) {
      sfm::ViBAProblem pd = B.p, ps = B.p;
      const sfm::ViBAResult rd = sfm::viBundleAdjust(pd, its), rs = sfm::viBundleAdjustSparse(ps, its);
      double dt = 0, dr = 0, dp = 0, dv = 0, scaleP = 0;
      for (size_t k = 0; k < pd.kfs.size(); k++) {
        dt = std::max(dt, cv::norm(pd.kfs[k].pose.t - ps.kfs[k].pose.t));
        dr = std::max(dr, angleDeg(pd.kfs[k].pose.R * ps.kfs[k].pose.R.t()));
        dv = std::max(dv, cv::norm(pd.kfs[k].v - ps.kfs[k].v));
        scaleP = std::max(scaleP, cv::norm(pd.kfs[k].pose.t - B.p.kfs[k].pose.t));
      }
      for (size_t j = 0; j < pd.pts.size(); j++) dp = std::max(dp, cv::norm(pd.pts[j] - ps.pts[j]));
      std::printf("check, %d iteration(s): dense cost %.10g -> %.10g (%d it), sparse %.10g -> %.10g (%d it); largest "
                  "difference: pose t %.3g, rotation %.3g deg, velocity %.3g, point %.3g (largest pose move %.3g); "
                  "gravity %.3g\n",
                  its, rd.initialCost, rd.finalCost, rd.iterations, rs.initialCost, rs.finalCost, rs.iterations, dt, dr, dv,
                  dp, scaleP, cv::norm(pd.gravity - ps.gravity));
    }
    return 0;
  }
  if (o.restartCheck) {
    // Why a second call can start above where the first ended: the first call's final cost by
    // term against a zero-iteration call's (the restart's starting cost) on the same state, then
    // again with the preintegrations re-integrated at the final biases beforehand (as the end of
    // a call does when the biases moved past its threshold).
    sfm::ViBAProblem p = B.p;
    const sfm::ViBAResult r1 = sfm::viBundleAdjustSparse(p, o.iters);
    const sfm::ViBAResult r0 = sfm::viBundleAdjustSparse(p, 0);
    auto row = [](const char* what, const sfm::ViBAResult& r) {
      std::printf("  %-44s total %.10g  reproj %.10g  imu %.10g  bias %.10g  prior %.10g\n", what, r.finalCost,
                  r.reprojCost, r.imuCost, r.biasCost, r.priorCost);
    };
    std::printf("restart check (%d iterations, %d preintegrations re-integrated at the end of the call):\n",
                r1.iterations, r1.repropagated);
    row("end of the call (its in-loop cost)", r1);
    row("same state, evaluated by a fresh call", r0);
    return 0;
  }
  for (const char* which : {"dense", "sparse"}) {
    if (o.solver != which && o.solver != "both") continue;
    sfm::ViBAProblem p = B.p;
    const double l0 = load1();
    const RunOut r = solve(std::string(which) == "dense" ? &sfm::viBundleAdjust : &sparseSolve, p, o);
    report(which, r, p, l0);
    if (gLever && gLever->freeLever)
      std::printf("lever arm estimate (%.4f %.4f %.4f) m, sigma (%.4f %.4f %.4f)\n", p.imu.p_cam_imu[0],
                  p.imu.p_cam_imu[1], p.imu.p_cam_imu[2], gLever->sigma[0], gLever->sigma[1], gLever->sigma[2]);
    if (gLever && gLever->freeTd)
      std::printf("time offset estimate %+.3f ms, sigma %.3f ms\n", 1e3 * gLever->td, 1e3 * gLever->tdSigma);
    if (gLever && gLever->freeFocal)
      std::printf("focal scale estimate %.5f, sigma %.5f (fx %.2f)\n", gLever->focalScale, gLever->focalSigma, p.K.fx);
    if (gLever && !gLever->cov.empty()) {
      const cv::Mat& C = gLever->cov;
      std::printf("calibration correlation (with gravity tilt; sigma in SI units):\n");
      for (int r = 0; r < C.rows; r++) {
        std::printf("  %-15s sd %.3e |", gLever->covNames[r].c_str(), std::sqrt(C.at<double>(r, r)));
        for (int c = 0; c < C.cols; c++)
          std::printf(" %+.2f", C.at<double>(r, c) / std::sqrt(C.at<double>(r, r) * C.at<double>(c, c)));
        std::printf("\n");
      }
    }
    if (o.window <= 0) oracle(d, B, p, o);
  }
  return 0;
}
