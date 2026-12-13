// Tests of the inertial library (imu.hpp, vi_factors.hpp, vi_init.hpp, vi_time_offset.hpp,
// vi_ba.hpp) on synthetic data. Prints one table row per check; exits non-zero if any fails.
//
// Ground truth: smooth random 6-DoF body trajectories with closed-form derivatives,
//    p(t) = p0 + v0 t + sum A .* sin(w t + phi),     R(t) = R0 Exp(theta(t)),
//    theta(t) = sum B .* sin(W t + psi),             w_body = Jr(theta) theta'
// (the right Jacobian gives the body rate of R0 Exp(theta(t)) exactly), sampled with the
// measurement model of scanner.hpp: w_meas = w_body + bg + n, a_meas = R^T (a - g) + ba + n.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

#include <time.h>

#include "imu.hpp"
#include "imu_math.hpp"
#include "vi_ba.hpp"
#include "vi_ba_sparse.hpp"
#include "vi_factors.hpp"
#include "vi_init.hpp"
#include "vi_time_offset.hpp"

using namespace sfm;
using imu_math::expSO3;
using imu_math::logSO3;
using imu_math::Mat3;
using imu_math::rightJ;
using imu_math::toCv;
using imu_math::toE;
using imu_math::Vec2;
using imu_math::Vec3;

namespace {

const double kDeg = 57.29577951308232;
const double kPi = 3.14159265358979323846;

// ---- Result table ---------------------------------------------------------------------------

int gFailures = 0;

void section(const char* name) { std::printf("\n%s\n", name); }

// Passes if value <= limit (or >= limit when atLeast).
void check(const std::string& name, double value, double limit, const char* unit,
           bool atLeast = false) {
  const bool ok = std::isfinite(value) && (atLeast ? value >= limit : value <= limit);
  if (!ok) gFailures++;
  std::printf("  %-58s %11.4g %-7s %s %-9.3g %s\n", name.c_str(), value, unit,
              atLeast ? ">=" : "<=", limit, ok ? "ok" : "FAIL");
}

void checkTrue(const std::string& name, bool v) {
  if (!v) gFailures++;
  std::printf("  %-58s %11s %-7s %-12s %s\n", name.c_str(), v ? "yes" : "no", "", "",
              v ? "ok" : "FAIL");
}

void report(const std::string& name, double value, const char* unit) {
  std::printf("  %-58s %11.4g %-7s %-12s %s\n", name.c_str(), value, unit, "", "(info)");
}

// ---- Trajectories ---------------------------------------------------------------------------

struct Traj {
  Mat3 R0 = Mat3::Identity();
  Vec3 p0 = Vec3::Zero(), v0 = Vec3::Zero();
  std::vector<Vec3> A, w, ph, B, W, ps;

  Vec3 pos(double t) const {
    Vec3 p = p0 + v0 * t;
    for (size_t m = 0; m < A.size(); m++)
      for (int a = 0; a < 3; a++) p[a] += A[m][a] * std::sin(w[m][a] * t + ph[m][a]);
    return p;
  }
  Vec3 vel(double t) const {
    Vec3 v = v0;
    for (size_t m = 0; m < A.size(); m++)
      for (int a = 0; a < 3; a++) v[a] += A[m][a] * w[m][a] * std::cos(w[m][a] * t + ph[m][a]);
    return v;
  }
  Vec3 acc(double t) const {
    Vec3 c = Vec3::Zero();
    for (size_t m = 0; m < A.size(); m++)
      for (int a = 0; a < 3; a++)
        c[a] -= A[m][a] * w[m][a] * w[m][a] * std::sin(w[m][a] * t + ph[m][a]);
    return c;
  }
  Vec3 theta(double t) const {
    Vec3 th = Vec3::Zero();
    for (size_t m = 0; m < B.size(); m++)
      for (int a = 0; a < 3; a++) th[a] += B[m][a] * std::sin(W[m][a] * t + ps[m][a]);
    return th;
  }
  Vec3 thetaDot(double t) const {
    Vec3 d = Vec3::Zero();
    for (size_t m = 0; m < B.size(); m++)
      for (int a = 0; a < 3; a++) d[a] += B[m][a] * W[m][a] * std::cos(W[m][a] * t + ps[m][a]);
    return d;
  }
  Mat3 rot(double t) const { return R0 * expSO3(theta(t)); }
  Vec3 omega(double t) const { return rightJ(theta(t)) * thetaDot(t); }
  Vec3 force(double t, const Vec3& g) const { return rot(t).transpose() * (acc(t) - g); }
  vi::NavState nav(double t) const {
    vi::NavState s;
    s.R = rot(t);
    s.p = pos(t);
    s.v = vel(t);
    return s;
  }
};

Traj randomTraj(std::mt19937& rng, double posAmp, double fLo, double fHi, double rotAmp,
                double rfLo, double rfHi, int terms = 3) {
  std::uniform_real_distribution<double> U(0, 1);
  Traj T;
  for (int m = 0; m < terms; m++) {
    Vec3 A, w, ph, B, W, ps;
    for (int a = 0; a < 3; a++) {
      A[a] = posAmp * (0.3 + 0.7 * U(rng)) / terms;
      w[a] = 2 * kPi * (fLo + (fHi - fLo) * U(rng));
      ph[a] = 2 * kPi * U(rng);
      B[a] = rotAmp * (0.3 + 0.7 * U(rng)) / terms;
      W[a] = 2 * kPi * (rfLo + (rfHi - rfLo) * U(rng));
      ps[a] = 2 * kPi * U(rng);
    }
    T.A.push_back(A);
    T.w.push_back(w);
    T.ph.push_back(ph);
    T.B.push_back(B);
    T.W.push_back(W);
    T.ps.push_back(ps);
  }
  return T;
}

const Vec3 kGravW(0, 0, -9.81);

Vec3 randn3(std::mt19937& rng) {
  std::normal_distribution<double> N(0, 1);
  return Vec3(N(rng), N(rng), N(rng));
}

// IMU samples on [t0, t1] (true time = IMU clock) at `rate`, with spacing jitter
// (fraction of the nominal period), constant biases and white noise of the given densities.
std::vector<ImuSample> makeImu(const Traj& T, double t0, double t1, double rate, double jitter,
                               const Vec3& bg, const Vec3& ba, double gn, double an,
                               std::mt19937& rng) {
  std::uniform_real_distribution<double> U(-1, 1);
  std::vector<ImuSample> out;
  const double dt = 1.0 / rate, sq = std::sqrt(rate);
  for (double t = t0; t <= t1; t += dt * (1 + jitter * U(rng))) {
    ImuSample s;
    s.t = t;
    s.gyro = toCv(Vec3(T.omega(t) + bg + gn * sq * randn3(rng)));
    s.accel = toCv(Vec3(T.force(t, kGravW) + ba + an * sq * randn3(rng)));
    out.push_back(s);
  }
  return out;
}

// Phone-like extrinsics: camera looks out of the back of the phone (-z device), rotated in the
// sensor, plus a small misalignment and a lever arm of a couple of centimetres.
ImuConfig makeConfig() {
  ImuConfig c;
  c.enabled = true;
  Mat3 R;
  R << 0, -1, 0, -1, 0, 0, 0, 0, -1;
  c.R_cam_imu = toCv(Mat3(expSO3(Vec3(0.01, -0.02, 0.015)) * R));
  c.p_cam_imu = cv::Vec3d(0.012, -0.031, 0.004);
  return c;
}

// The visual world is the first keyframe's camera frame: this maps the simulation's
// gravity-aligned frame W into it.
struct ToVisual {
  Mat3 R;
  Vec3 t;
  Vec3 point(const Vec3& X) const { return R * X + t; }
  vi::NavState nav(const vi::NavState& s) const {
    vi::NavState o = s;
    o.R = R * s.R;
    o.p = R * s.p + t;
    o.v = R * s.v;
    return o;
  }
};

ToVisual visualFrame(const Traj& T, double t0, const ImuConfig& cfg) {
  const Pose P = cameraPoseFromBody(toCv(T.rot(t0)), toCv(T.pos(t0)), cfg);
  return ToVisual{toE(P.R), toE(P.t)};
}

Pose camPose(const vi::NavState& s, const ImuConfig& cfg) {
  return cameraPoseFromBody(toCv(s.R), toCv(s.p), cfg);
}

// CPU time of this thread: unlike wall time, not inflated by other processes on a busy machine.
double threadCpuMs() {
  timespec ts;
  clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
  return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
}

double rotErrDeg(const Mat3& A, const Mat3& B) { return logSO3(A.transpose() * B).norm() * kDeg; }

double relErr(const Eigen::MatrixXd& A, const Eigen::MatrixXd& N) {
  return (A - N).norm() / std::max(N.norm(), 1e-12);
}

// Central differences of f over a 15-dim state perturbation.
Eigen::MatrixXd numJac(const std::function<Eigen::VectorXd(const vi::Vec15&)>& f, int rows,
                       double eps = 1e-6) {
  Eigen::MatrixXd J(rows, 15);
  for (int c = 0; c < 15; c++) {
    vi::Vec15 d = vi::Vec15::Zero();
    d[c] = eps;
    const Eigen::VectorXd fp = f(d);
    d[c] = -eps;
    J.col(c) = (fp - f(d)) / (2 * eps);
  }
  return J;
}

vi::Vec9 truthDelta(const vi::NavState& a, const vi::NavState& b, double dt, Mat3* dR) {
  *dR = a.R.transpose() * b.R;
  vi::Vec9 r;
  r.segment<3>(0) = Vec3::Zero();
  r.segment<3>(3) = a.R.transpose() * (b.v - a.v - kGravW * dt);
  r.segment<3>(6) = a.R.transpose() * (b.p - a.p - a.v * dt - 0.5 * dt * dt * kGravW);
  return r;
}

// Errors of a preintegration against the true deltas: rotation (deg), velocity (m/s),
// position (m).
void deltaErrors(const ImuPreintegration& P, const Traj& T, const cv::Vec3d& bg,
                 const cv::Vec3d& ba, double* er, double* ev, double* ep) {
  Mat3 dRt;
  const vi::Vec9 d = truthDelta(T.nav(P.t0()), T.nav(P.t1()), P.dt(), &dRt);
  *er = rotErrDeg(toE(P.deltaR(bg)), dRt);
  *ev = (toE(P.deltaV(bg, ba)) - d.segment<3>(3)).norm();
  *ep = (toE(P.deltaP(bg, ba)) - d.segment<3>(6)).norm();
}

// Checks a preintegration against the truth. Limit: a quarter of the phone-grade measurement
// noise sigma over the same interval (from its covariance), i.e. integration error well below
// what the noise does anyway.
void checkDeltas(const std::string& name, const ImuPreintegration& P, const Traj& T,
                 const cv::Vec3d& bg, const cv::Vec3d& ba) {
  double er, ev, ep;
  deltaErrors(P, T, bg, ba, &er, &ev, &ep);
  const Eigen::Matrix<double, 9, 9> C = toE(P.cov());
  check(name + ": rotation error", er, 0.25 * std::sqrt(C.block<3, 3>(0, 0).trace() / 3) * kDeg,
        "deg");
  check(name + ": velocity error", ev * 1e3,
        0.25 * std::sqrt(C.block<3, 3>(3, 3).trace() / 3) * 1e3, "mm/s");
  check(name + ": position error", ep * 1e3,
        0.25 * std::sqrt(C.block<3, 3>(6, 6).trace() / 3) * 1e3, "mm");
}

// ---- Preintegration -------------------------------------------------------------------------

void testPreintegration() {
  section("Preintegration vs ground truth (0.5 s, ends between samples, brisk motion: up to\n"
          "~9 m/s^2, ~3 rad/s; limit 1/4 of the phone-noise sigma over the interval)");
  std::mt19937 rng(1);
  const ImuConfig cfg = makeConfig();
  const Traj T = randomTraj(rng, 0.3, 0.3, 1.5, 0.6, 0.2, 1.2);
  const double t0 = 1.0013, t1 = 1.5021;
  const Vec3 bg(0.012, -0.008, 0.005), ba(0.08, -0.05, 0.11);
  double er, ev, ep;
  ImuPreintegration P;

  auto s0 = makeImu(T, 0.9, 1.6, 200, 0, Vec3::Zero(), Vec3::Zero(), 0, 0, rng);
  P.integrate(s0, t0, t1, cfg, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0));
  checkDeltas("200 Hz uniform, no bias", P, T, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0));

  auto s1 = makeImu(T, 0.9, 1.6, 200, 0, bg, ba, 0, 0, rng);
  P.integrate(s1, t0, t1, cfg, toCv(bg), toCv(ba));
  checkDeltas("200 Hz, with bias", P, T, toCv(bg), toCv(ba));

  auto s2 = makeImu(T, 0.9, 1.6, 200, 0.45, bg, ba, 0, 0, rng);
  P.integrate(s2, t0, t1, cfg, toCv(bg), toCv(ba));
  checkDeltas("irregular spacing (+-45%), bias", P, T, toCv(bg), toCv(ba));

  // Dropped samples: a 25 ms hole inside the interval is bridged by linear interpolation.
  std::vector<ImuSample> s3;
  for (const ImuSample& s : s2)
    if (s.t < 1.20 || s.t > 1.225) s3.push_back(s);
  P.integrate(s3, t0, t1, cfg, toCv(bg), toCv(ba));
  deltaErrors(P, T, toCv(bg), toCv(ba), &er, &ev, &ep);
  check("25 ms sample gap inside: position error", ep * 1e3, 0.5, "mm");

  // Phone-grade noise: error should match the propagated covariance.
  auto s4 = makeImu(T, 0.9, 1.6, 200, 0.2, bg, ba, cfg.gyroNoise, cfg.accelNoise, rng);
  P.integrate(s4, t0, t1, cfg, toCv(bg), toCv(ba));
  deltaErrors(P, T, toCv(bg), toCv(ba), &er, &ev, &ep);
  report("phone-grade noise: position error", ep * 1e3, "mm");
  report("  propagated position sigma (sqrt trace/3)",
         std::sqrt(toE(P.cov()).block<3, 3>(6, 6).trace() / 3) * 1e3, "mm");

  // Coverage checks.
  ImuPreintegration Q;
  checkTrue("rejects an interval the samples do not cover",
            !Q.integrate(s1, 0.5, 1.2, cfg, toCv(bg), toCv(ba)));
}

void testImuBuffer() {
  section("ImuBuffer: gyro 200 Hz and accel 100 Hz on separate clocks, paired and integrated");
  std::mt19937 rng(9);
  const ImuConfig cfg = makeConfig();
  const Traj T = randomTraj(rng, 0.15, 0.3, 1.0, 0.4, 0.15, 0.8);
  const Vec3 bg(0.003, 0.001, -0.002), ba(0.04, -0.02, 0.03);
  ImuBuffer buf;
  // Interleaved as they would arrive, accel lagging half a gyro period.
  for (int k = 0; k < 600; k++) {
    const double tg = 0.0013 + k / 200.0;
    buf.addGyro(tg, toCv(Vec3(T.omega(tg) + bg)));
    if (k % 2 == 0) {
      const double ta = 0.0041 + k / 200.0;
      buf.addAccel(ta, toCv(Vec3(T.force(ta, kGravW) + ba)));
    }
  }
  buf.addGyro(0.5, cv::Vec3d(0, 0, 0));  // out of order: must be dropped
  const double t0 = 1.0007, t1 = 1.5003;
  const std::vector<ImuSample> s = buf.samples(t0, t1);
  checkTrue("samples bracket the interval", !s.empty() && s.front().t <= t0 && s.back().t >= t1);
  ImuPreintegration P;
  checkTrue("integrates", P.integrate(s, t0, t1, cfg, toCv(bg), toCv(ba)));
  double er, ev, ep;
  deltaErrors(P, T, toCv(bg), toCv(ba), &er, &ev, &ep);
  const double sp = std::sqrt(toE(P.cov()).block<3, 3>(6, 6).trace() / 3);
  check("position error (accel interpolated from 100 Hz) / noise sigma", ep / sp, 0.5, "");
  check("rotation error", er, 2e-3, "deg");
  check("latestTime: newest gyro with accel available", std::fabs(buf.latestTime() - (0.0013 + 599 / 200.0)), 1e-9, "s");
  buf.dropBefore(1.0);
  const std::vector<ImuSample> s2 = buf.samples(t0, t1);
  checkTrue("dropBefore keeps what later intervals need", s2.size() == s.size() && s2.front().t <= t0);
}

void testPreintegrationCovariance() {
  section("Preintegration covariance vs Monte Carlo (400 runs, 0.4 s, noise only)");
  std::mt19937 rng(2);
  const ImuConfig cfg = makeConfig();
  const Traj T = randomTraj(rng, 0.2, 0.3, 1.2, 0.5, 0.2, 1.0);
  const double t0 = 2.0, t1 = 2.4;
  auto clean = makeImu(T, 1.95, 2.45, 200, 0, Vec3::Zero(), Vec3::Zero(), 0, 0, rng);
  ImuPreintegration ref;
  ref.integrate(clean, t0, t1, cfg, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0));
  const int runs = 400;
  Eigen::Matrix<double, 9, 9> C = Eigen::Matrix<double, 9, 9>::Zero();
  const double sq = std::sqrt(200.0);
  for (int r = 0; r < runs; r++) {
    std::vector<ImuSample> s = clean;
    for (ImuSample& x : s) {
      x.gyro += toCv(Vec3(cfg.gyroNoise * sq * randn3(rng)));
      x.accel += toCv(Vec3(cfg.accelNoise * sq * randn3(rng)));
    }
    ImuPreintegration P;
    P.integrate(s, t0, t1, cfg, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0));
    vi::Vec9 e;
    e.segment<3>(0) = logSO3(toE(ref.dR()).transpose() * toE(P.dR()));
    e.segment<3>(3) = toE(P.dV()) - toE(ref.dV());
    e.segment<3>(6) = toE(P.dP()) - toE(ref.dP());
    C += e * e.transpose() / runs;
  }
  const Eigen::Matrix<double, 9, 9> Cp = toE(ref.cov());
  const char* names[3] = {"rotation", "velocity", "position"};
  for (int b = 0; b < 3; b++) {
    const double ratio = C.block<3, 3>(3 * b, 3 * b).trace() / Cp.block<3, 3>(3 * b, 3 * b).trace();
    check(std::string("empirical / propagated variance, ") + names[b], std::fabs(ratio - 1), 0.2,
          "|r-1|");
  }
}

void testBiasJacobians() {
  section("Bias Jacobians; first-order bias correction (limit: 1/4 of the noise sigma)");
  std::mt19937 rng(3);
  const ImuConfig cfg = makeConfig();
  const Traj T = randomTraj(rng, 0.3, 0.3, 1.5, 0.6, 0.2, 1.2);
  auto s = makeImu(T, 0.0, 2.0, 200, 0.2, Vec3::Zero(), Vec3::Zero(), 0, 0, rng);
  ImuPreintegration P;
  const cv::Vec3d bg0(0.003, -0.002, 0.001), ba0(0.02, 0.01, -0.03);
  P.integrate(s, 0.5012, 0.8031, cfg, bg0, ba0);

  // Numeric derivatives of the re-integrated deltas.
  Eigen::Matrix<double, 9, 6> Jn, Ja;
  const double eps = 1e-6;
  for (int c = 0; c < 6; c++) {
    cv::Vec3d dg(0, 0, 0), da(0, 0, 0);
    (c < 3 ? dg : da)[c % 3] = eps;
    ImuPreintegration Pp = P, Pm = P;
    Pp.repropagate(bg0 + dg, ba0 + da);
    Pm.repropagate(bg0 - dg, ba0 - da);
    Jn.block<3, 1>(0, c) = logSO3(toE(Pm.dR()).transpose() * toE(Pp.dR())) / (2 * eps);
    Jn.block<3, 1>(3, c) = (toE(Pp.dV()) - toE(Pm.dV())) / (2 * eps);
    Jn.block<3, 1>(6, c) = (toE(Pp.dP()) - toE(Pm.dP())) / (2 * eps);
  }
  Ja.setZero();
  Ja.block<3, 3>(0, 0) = toE(P.JRg());
  Ja.block<3, 3>(3, 0) = toE(P.JVg());
  Ja.block<3, 3>(3, 3) = toE(P.JVa());
  Ja.block<3, 3>(6, 0) = toE(P.JPg());
  Ja.block<3, 3>(6, 3) = toE(P.JPa());
  check("bias Jacobians vs numeric re-integration (rel. error)", relErr(Ja, Jn), 1e-6, "");

  // First-order correction vs re-integration for bias changes at the repropagation thresholds.
  for (double len : {0.3, 1.0}) {
    ImuPreintegration L;
    L.integrate(s, 0.5012, 0.5012 + len, cfg, bg0, ba0);
    const cv::Vec3d dbg = toCv(Vec3(Vec3(1, -2, 1.5).normalized() * 0.01));
    const cv::Vec3d dba = toCv(Vec3(Vec3(-1, 1, 2).normalized() * 0.1));
    ImuPreintegration R = L;
    R.repropagate(bg0 + dbg, ba0 + dba);
    const double er = rotErrDeg(toE(L.deltaR(bg0 + dbg)), toE(R.dR()));
    const double ev = cv::norm(L.deltaV(bg0 + dbg, ba0 + dba) - R.dV());
    const double ep = cv::norm(L.deltaP(bg0 + dbg, ba0 + dba) - R.dP());
    const double ep0 = cv::norm(L.dP() - R.dP());
    // Limit: a quarter of the measurement-noise sigma over the same interval.
    const Eigen::Matrix<double, 9, 9> C = toE(L.cov());
    const double sr = std::sqrt(C.block<3, 3>(0, 0).trace() / 3) * kDeg;
    const double sv = std::sqrt(C.block<3, 3>(3, 3).trace() / 3);
    const double sp = std::sqrt(C.block<3, 3>(6, 6).trace() / 3);
    char buf[96];
    std::snprintf(buf, sizeof buf, "%.1f s, dbg 0.01 rad/s, dba 0.1 m/s^2: corrected rot err", len);
    check(buf, er, 0.25 * sr, "deg");
    std::snprintf(buf, sizeof buf, "%.1f s: corrected velocity error", len);
    check(buf, ev * 1e3, 0.25 * sv * 1e3, "mm/s");
    std::snprintf(buf, sizeof buf, "%.1f s: corrected position error", len);
    check(buf, ep * 1e3, 0.25 * sp * 1e3, "mm");
    std::snprintf(buf, sizeof buf, "%.1f s: position error without correction", len);
    report(buf, ep0 * 1e3, "mm");
  }
}

void testResidualJacobians() {
  section("Analytic vs numeric Jacobians");
  std::mt19937 rng(4);
  const ImuConfig cfg = makeConfig();
  const Traj T = randomTraj(rng, 0.3, 0.3, 1.5, 0.8, 0.2, 1.2);
  auto s = makeImu(T, 0.0, 2.0, 200, 0.2, Vec3::Zero(), Vec3::Zero(), 0, 0, rng);
  ImuPreintegration P;
  P.integrate(s, 0.7, 1.05, cfg, cv::Vec3d(0.001, 0, 0), cv::Vec3d(0, 0.01, 0));
  // States off the truth, biases off the linearisation point, so every term is exercised.
  vi::NavState si = T.nav(0.7), sj = T.nav(1.05);
  si.R = si.R * expSO3(Vec3(0.02, -0.01, 0.03));
  si.p += Vec3(0.01, 0.02, -0.01);
  si.v += Vec3(0.03, -0.02, 0.01);
  si.bg = Vec3(0.006, -0.004, 0.003);
  si.ba = Vec3(0.05, -0.08, 0.03);
  sj.R = sj.R * expSO3(Vec3(-0.01, 0.02, 0.01));
  sj.p += Vec3(-0.02, 0.01, 0.01);
  sj.v += Vec3(0.01, 0.01, -0.03);
  sj.bg = Vec3(0.002, 0.001, -0.002);
  sj.ba = Vec3(-0.02, 0.03, 0.01);
  const Vec3 g = toE(cv::Vec3d(0.3, -0.5, -9.79));

  vi::Vec9 r;
  vi::Mat9x15 Ji, Jj;
  vi::Mat9x3 Jg;
  vi::imuFactor(P, si, sj, g, &r, &Ji, &Jj, &Jg);
  auto fi = [&](const vi::Vec15& d) {
    vi::Vec9 o;
    vi::imuFactor(P, vi::retract(si, d), sj, g, &o, nullptr, nullptr, nullptr);
    return Eigen::VectorXd(o);
  };
  auto fj = [&](const vi::Vec15& d) {
    vi::Vec9 o;
    vi::imuFactor(P, si, vi::retract(sj, d), g, &o, nullptr, nullptr, nullptr);
    return Eigen::VectorXd(o);
  };
  check("IMU residual d/d(state i)", relErr(Ji, numJac(fi, 9)), 1e-6, "rel");
  check("IMU residual d/d(state j)", relErr(Jj, numJac(fj, 9)), 1e-6, "rel");
  Eigen::Matrix<double, 9, 3> Jgn;
  for (int c = 0; c < 3; c++) {
    Vec3 e = Vec3::Zero();
    e[c] = 1e-6;
    vi::Vec9 a, b;
    vi::imuFactor(P, si, sj, g + e, &a, nullptr, nullptr, nullptr);
    vi::imuFactor(P, si, sj, g - e, &b, nullptr, nullptr, nullptr);
    Jgn.col(c) = (a - b) / 2e-6;
  }
  check("IMU residual d/d(gravity)", relErr(Jg, Jgn), 1e-6, "rel");

  // Public cv wrapper agrees with the Eigen implementation.
  Matx9x15d cJi;
  const Vec9d cr = P.residual(vi::fromNav(si), vi::fromNav(sj), toCv(g), &cJi);
  double d = 0;
  for (int k = 0; k < 9; k++) d = std::max(d, std::fabs(cr[k] - r[k]));
  check("ImuPreintegration::residual == imuFactor", d + relErr(toE(cJi), Ji), 1e-12, "");

  // Gravity direction parametrisation.
  const Mat3 Rwg = imu_math::rotationFromDown(g);
  vi::Mat3x2 Jd, Jdn;
  vi::gravityFromRwg(Rwg, 9.81, &Jd);
  for (int c = 0; c < 2; c++) {
    Vec3 e = Vec3::Zero();
    e[c] = 1e-6;
    Jdn.col(c) = (vi::gravityFromRwg(Rwg * expSO3(e), 9.81, nullptr) -
                  vi::gravityFromRwg(Rwg * expSO3(-e), 9.81, nullptr)) / 2e-6;
  }
  check("gravity direction d g / d(d0, d1)", relErr(Jd, Jdn), 1e-6, "rel");
  check("rotationFromDown maps -z to g", (vi::gravityFromRwg(Rwg, g.norm(), nullptr) - g).norm(),
        1e-12, "m/s^2");

  // Reprojection through the body pose.
  Intrinsics K;
  K.fx = 500;
  K.fy = 510;
  K.cx = 320;
  K.cy = 240;
  const Mat3 R_cb = toE(cfg.R_cam_imu);
  const Vec3 p_cb = toE(cfg.p_cam_imu);
  const Pose cam = camPose(si, cfg);
  const Vec3 X = toE(cam.R.t() * (cv::Vec3d(0.1, -0.05, 0.8) - cam.t));
  const Vec2 px(300, 250);
  Vec2 rr;
  vi::Mat2x6 Jc;
  vi::Mat2x3 Jp;
  vi::reprojFactor(K, vi::bodyCamera(R_cb, p_cb, si.R, si.p), X, px, 1e-6, &rr, &Jc, &Jp);
  auto fr = [&](const vi::Vec15& d) {
    const vi::NavState s2 = vi::retract(si, d);
    Vec2 o;
    vi::reprojFactor(K, vi::bodyCamera(R_cb, p_cb, s2.R, s2.p), X, px, 1e-6, &o, nullptr, nullptr);
    return Eigen::VectorXd(o);
  };
  check("reprojection d/d(body pose)", relErr(Jc, numJac(fr, 2).leftCols<6>()), 1e-6, "rel");
  Eigen::Matrix<double, 2, 3> Jpn;
  for (int c = 0; c < 3; c++) {
    Vec3 e = Vec3::Zero();
    e[c] = 1e-6;
    Vec2 a, b;
    vi::reprojFactor(K, vi::bodyCamera(R_cb, p_cb, si.R, si.p), X + e, px, 1e-6, &a, nullptr, nullptr);
    vi::reprojFactor(K, vi::bodyCamera(R_cb, p_cb, si.R, si.p), X - e, px, 1e-6, &b, nullptr, nullptr);
    Jpn.col(c) = (a - b) / 2e-6;
  }
  check("reprojection d/d(point)", relErr(Jp, Jpn), 1e-6, "rel");
  cv::Point2d uv;
  project(K, cam, toCv(X), uv);
  check("reprojection via body == sfm::project via camera Pose",
        (rr - Vec2(uv.x - px.x(), uv.y - px.y())).norm(), 1e-9, "px");

  // Bias random walk and prior.
  auto fw = [&](const vi::Vec15& d) {
    return Eigen::VectorXd(vi::biasWalkFactor(vi::retract(si, d), sj));
  };
  Eigen::Matrix<double, 6, 15> Jw = Eigen::Matrix<double, 6, 15>::Zero();
  Jw.rightCols<6>() = -Eigen::Matrix<double, 6, 6>::Identity();
  check("bias random walk d/d(state i)", relErr(Jw, numJac(fw, 6)), 1e-6, "rel");
  vi::Mat15 Jpr;
  vi::priorFactor(sj, si, &Jpr);
  auto fp = [&](const vi::Vec15& d) {
    return Eigen::VectorXd(vi::priorFactor(sj, vi::retract(si, d), nullptr));
  };
  check("prior d/d(state)", relErr(Jpr, numJac(fp, 15)), 1e-6, "rel");

  // Camera pose <-> body conversions.
  cv::Matx33d Rb;
  cv::Vec3d pb;
  bodyFromCameraPose(cam, cfg, &Rb, &pb);
  check("bodyFromCameraPose(cameraPoseFromBody(x)) == x",
        rotErrDeg(toE(Rb), si.R) / kDeg + (toE(pb) - si.p).norm(), 1e-12, "");
}

void testPropagation() {
  section("State propagation");
  std::mt19937 rng(5);
  const ImuConfig cfg = makeConfig();
  const Traj T = randomTraj(rng, 0.3, 0.3, 1.5, 0.6, 0.2, 1.2);
  const Vec3 bg(0.004, -0.002, 0.003), ba(0.05, 0.02, -0.04);
  auto s = makeImu(T, 0.0, 3.0, 200, 0.3, bg, ba, 0, 0, rng);
  ImuState in = vi::fromNav(T.nav(1.0123), 1.0123);
  in.bg = toCv(bg);
  in.ba = toCv(ba);
  ImuState out;
  bool ok = propagate(in, s, 1.5234, cfg, toCv(kGravW), &out);
  const vi::NavState tr = T.nav(1.5234);
  checkTrue("propagate succeeds", ok);
  // Limits: a quarter of the propagated noise sigma (no initial uncertainty).
  Matx15d Z = Matx15d::zeros(), Cn;
  propagate(in, s, 1.5234, cfg, toCv(kGravW), &out, &Z, &Cn);
  auto nsig = [&](int i) { return std::sqrt((Cn(i, i) + Cn(i + 1, i + 1) + Cn(i + 2, i + 2)) / 3); };
  check("noise-free 0.51 s: position error", (toE(out.p) - tr.p).norm() * 1e3, 0.25 * nsig(3) * 1e3,
        "mm");
  check("noise-free 0.51 s: velocity error", (toE(out.v) - tr.v).norm() * 1e3,
        0.25 * nsig(6) * 1e3, "mm/s");
  check("noise-free 0.51 s: rotation error", rotErrDeg(toE(out.R), tr.R), 0.25 * nsig(0) * kDeg,
        "deg");
  const Pose pc = cameraPoseFromBody(out.R, out.p, cfg);
  const Pose tc = camPose(tr, cfg);
  check("predicted camera centre error", cv::norm(pc.center() - tc.center()) * 1e3,
        0.25 * nsig(3) * 1e3, "mm");

  // Coasting with noise and a wrong bias: error vs propagated sigma, 0.5 s.
  auto sn = makeImu(T, 0.0, 3.0, 200, 0.3, bg, ba, cfg.gyroNoise, cfg.accelNoise, rng);
  ImuState in2 = in;
  in2.ba += cv::Vec3d(0.02, -0.02, 0.01);
  Matx15d C0 = Matx15d::zeros(), C1;
  for (int a = 0; a < 3; a++) {
    C0(9 + a, 9 + a) = 1e-6;
    C0(12 + a, 12 + a) = 4e-4;
  }
  propagate(in2, sn, 1.5123, cfg, toCv(kGravW), &out, &C0, &C1);
  const double err = (toE(out.p) - T.pos(1.5123)).norm();
  const double sig = std::sqrt(C1(3, 3) + C1(4, 4) + C1(5, 5));
  report("coast 0.5 s, noise + 0.03 m/s^2 accel bias error: position err", err * 1e3, "mm");
  report("  propagated position sigma (sqrt trace)", sig * 1e3, "mm");
  check("  error / sigma", err / sig, 3.0, "");
}

// ---- Initialisation -------------------------------------------------------------------------

struct InitCase {
  double posAmp, fLo, fHi;
  Vec3 v0;
  double gyroNoise, accelNoise, visRot, visPos;
  Vec3 bg, ba;
  double scaleTrue = 3.7;
  int nKf = 10;
  double kfDt = 0.3;
  ViInitOptions opt = ViInitOptions();
  bool repeat = false;  // call viInitialize a second time on the re-integrated preintegrations
};

struct InitOutcome {
  ViInitResult r;
  double scaleErr, gravErrDeg, bgErr, baErr, velErr;
  double cpuMs;  // thread CPU time of the viInitialize call
  double cpuMs2 = 0, scale2 = 0, grav2 = 0;  // repeat call: time, scale, angle to first gravity
};

InitOutcome runInit(const InitCase& c, unsigned seed) {
  std::mt19937 rng(seed);
  ImuConfig cfg = makeConfig();
  Traj T = randomTraj(rng, c.posAmp, c.fLo, c.fHi, 0.4, 0.15, 0.8);
  T.v0 = c.v0;
  const double t0 = 0.5;
  const ToVisual V = visualFrame(T, t0, cfg);
  auto s = makeImu(T, 0.0, t0 + c.nKf * c.kfDt + 0.5, 200, 0.1, c.bg, c.ba, c.gyroNoise,
                   c.accelNoise, rng);
  std::vector<TimedPose> kfs;
  std::vector<ImuPreintegration> pre;
  std::normal_distribution<double> N(0, 1);
  for (int k = 0; k < c.nKf; k++) {
    const double t = t0 + k * c.kfDt + 0.01 * N(rng);
    vi::NavState sv = V.nav(T.nav(t));
    Pose P = camPose(sv, cfg);
    if (k > 0) {  // the first keyframe defines the world: exact by construction
      const Vec3 cc = toE(P.center()) + c.visPos * randn3(rng);
      P.R = toCv(Mat3(expSO3(c.visRot * randn3(rng)) * toE(P.R)));
      P.t = -(P.R * toCv(cc));
    }
    P.t *= 1.0 / c.scaleTrue;  // visual units
    kfs.push_back({t, P});
  }
  for (int k = 0; k + 1 < c.nKf; k++) {
    ImuPreintegration P;
    P.integrate(s, kfs[k].t, kfs[k + 1].t, cfg, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0));
    pre.push_back(P);
  }
  InitOutcome o;
  const double c0 = threadCpuMs();
  o.r = viInitialize(kfs, pre, cfg, c.opt);
  o.cpuMs = threadCpuMs() - c0;
  if (c.repeat) {
    // As the tracker's periodic refinement does: same keyframes, preintegrations now at the
    // estimated biases.
    const double c1 = threadCpuMs();
    const ViInitResult r2 = viInitialize(kfs, pre, cfg, c.opt);
    o.cpuMs2 = threadCpuMs() - c1;
    o.scale2 = r2.scale;
    o.grav2 = std::acos(std::min(1.0, toE(r2.gravity).normalized().dot(toE(o.r.gravity).normalized()))) * kDeg;
  }
  o.scaleErr = std::fabs(o.r.scale / c.scaleTrue - 1);
  const Vec3 gt = V.R * kGravW;
  o.gravErrDeg = std::acos(std::min(1.0, toE(o.r.gravity).normalized().dot(gt.normalized()))) * kDeg;
  o.bgErr = (toE(o.r.bg) - c.bg).norm();
  o.baErr = (toE(o.r.ba) - c.ba).norm();
  double ve = 0;
  for (int k = 0; k < c.nKf && k < (int)o.r.velocities.size(); k++)
    ve = std::max(ve, (toE(o.r.velocities[k]) - V.R * T.vel(kfs[k].t)).norm());
  o.velErr = ve;
  return o;
}

void testInit() {
  const ImuConfig cfg = makeConfig();
  section("Visual-inertial initialisation: noise-free, 10 keyframes over 2.7 s");
  InitCase good{0.25, 0.3, 1.0, Vec3(0.05, 0.02, 0), 0, 0, 0, 0,
                Vec3(0.012, -0.007, 0.009), Vec3::Zero()};
  InitOutcome o = runInit(good, 11);
  report("motion: RMS acceleration (gravity removed)", o.r.accelRms, "m/s^2");
  check("scale error", o.scaleErr * 100, 1.0, "%");
  check("gravity direction error", o.gravErrDeg, 0.5, "deg");
  check("gyro bias error", o.bgErr, 1e-4, "rad/s");
  check("velocity error (max over keyframes)", o.velErr, 0.01, "m/s");
  checkTrue("reported trusted", o.r.trusted);
  report("  scale sigma (from assumed visual noise)", o.r.scaleSigma * 100, "%");

  section("Initialisation: phone-grade IMU noise and biases, 1 mm / 0.1 deg visual noise");
  InitCase noisy = good;
  noisy.gyroNoise = cfg.gyroNoise;
  noisy.accelNoise = cfg.accelNoise;
  noisy.visRot = 0.1 / kDeg;
  noisy.visPos = 0.001;
  noisy.ba = Vec3(0.06, -0.04, 0.05);
  const int trials = 20;
  std::vector<double> se, ge, be, ae, ss;
  int trusted = 0, within2sigma = 0;
  for (int i = 0; i < trials; i++) {
    InitOutcome q = runInit(noisy, 100 + i);
    se.push_back(q.scaleErr * 100);
    ge.push_back(q.gravErrDeg);
    be.push_back(q.bgErr);
    ae.push_back(q.baErr);
    ss.push_back(q.r.scaleSigma * 100);
    trusted += q.r.trusted;
    within2sigma += q.scaleErr <= 2 * q.r.scaleSigma;
  }
  auto med = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  auto mx = [](const std::vector<double>& v) { return *std::max_element(v.begin(), v.end()); };
  report("trials (random trajectories)", trials, "");
  report("trusted", trusted, "");
  check("scale error, median", med(se), 2.0, "%");
  report("scale error, max", mx(se), "%");
  report("scale sigma reported, median", med(ss), "%");
  check("trials with scale error within 2 sigma", within2sigma, 0.85 * trials, "", true);
  check("gravity direction error, median", med(ge), 1.0, "deg");
  report("gravity direction error, max", mx(ge), "deg");
  check("gyro bias error, median", med(be), 2e-3, "rad/s");
  report("accel bias error, median (true |ba| 0.088, prior 0.3)", med(ae), "m/s^2");

  // Uncalibrated Android sensors: raw turn-on biases, larger than the priors' scale.
  for (double prior : {0.1, 0.3}) {  // 0.3 is the default
    char title[128];
    std::snprintf(title, sizeof title,
                  "Initialisation: uncalibrated-sensor biases (|bg| 0.054 rad/s, |ba| 0.27 m/s^2), "
                  "accel bias prior %.1f", prior);
    section(title);
    InitCase raw = noisy;
    raw.bg = Vec3(0.03, -0.04, 0.02);
    raw.ba = Vec3(0.15, -0.2, 0.1);
    raw.opt.accelBiasPriorSigma = prior;
    std::vector<double> rse, rge, rbe, rae;
    int rt = 0, rin = 0;
    for (int i = 0; i < trials; i++) {
      InitOutcome q = runInit(raw, 100 + i);
      rse.push_back(q.scaleErr * 100);
      rge.push_back(q.gravErrDeg);
      rbe.push_back(q.bgErr);
      rae.push_back(q.baErr);
      rt += q.r.trusted;
      rin += q.r.trusted && q.scaleErr <= 2 * q.r.scaleSigma;
    }
    report("trusted (of 20)", rt, "");
    check("scale error, median", med(rse), 2.0, "%");
    report("scale error, max", mx(rse), "%");
    check("trusted trials with scale error within 2 sigma", rin, 0.85 * rt, "", true);
    check("gravity direction error, median", med(rge), 1.0, "deg");
    report("gravity direction error, max", mx(rge), "deg");
    check("gyro bias error, median", med(rbe), 2e-3, "rad/s");
    report("accel bias error, median", med(rae), "m/s^2");
  }

  section("Initialisation: low excitation (near-constant velocity, ~0.03 m/s^2)");
  InitCase weak = noisy;
  weak.posAmp = 0.01;
  weak.fLo = 0.1;
  weak.fHi = 0.3;
  weak.v0 = Vec3(0.06, 0.03, 0.0);
  int weakTrusted = 0;
  double weakSigma = 1e9, weakAcc = 0, weakErr = 0;
  for (int i = 0; i < 10; i++) {
    InitOutcome q = runInit(weak, 300 + i);
    weakTrusted += q.r.trusted;
    weakSigma = std::min(weakSigma, q.r.scaleSigma);
    weakAcc = std::max(weakAcc, q.r.accelRms);
    weakErr = std::max(weakErr, q.scaleErr);
  }
  report("motion: RMS acceleration, max over trials", weakAcc, "m/s^2");
  report("scale error, max over trials", weakErr * 100, "%");
  report("scale sigma reported, min over trials", weakSigma * 100, "%");
  check("trials reported trusted (must be 0)", weakTrusted, 0, "");

  section("Initialisation vs excitation and window length (noisy as above; 20 trials per row)");
  std::printf("  %-9s %8s %10s %9s %12s %14s %16s\n", "amplitude", "window", "RMS accel",
              "trusted", "med. sigma", "med. scale err", "max err trusted");
  double worstTrusted = 0;
  const double rows[][2] = {{0.01, 10}, {0.02, 10}, {0.04, 10}, {0.08, 10}, {0.16, 10},
                            {0.02, 30}, {0.04, 30}, {0.08, 30}};
  for (const auto& row : rows) {
    const double amp = row[0];
    InitCase c = noisy;
    c.posAmp = amp;
    c.nKf = (int)row[1];
    std::vector<double> acc, sig, err;
    double maxTrusted = 0;
    int nt = 0;
    for (int i = 0; i < 20; i++) {
      InitOutcome q = runInit(c, 500 + i);
      acc.push_back(q.r.accelRms);
      sig.push_back(q.r.scaleSigma * 100);
      err.push_back(q.scaleErr * 100);
      if (q.r.trusted) {
        nt++;
        maxTrusted = std::max(maxTrusted, q.scaleErr * 100);
      }
    }
    worstTrusted = std::max(worstTrusted, maxTrusted);
    std::printf("  %6.2f m  %6.1f s %8.2f    %6d/20 %10.2f %%  %12.2f %%  %14.2f %%\n", amp,
                (c.nKf - 1) * c.kfDt, med(acc), nt, med(sig), med(err), maxTrusted);
  }
  check("worst scale error among results reported trusted", worstTrusted, 6.0, "%");

  section("viInitialize cost, 40 keyframes (12 s), noisy");
  {
    InitCase c = noisy;
    c.nKf = 40;
    c.repeat = true;
    std::vector<double> cpu, cpu2;
    double dScale = 0, dGrav = 0;
    ViInitResult last;
    for (int i = 0; i < 7; i++) {
      InitOutcome q = runInit(c, 700 + i);
      cpu.push_back(q.cpuMs);
      cpu2.push_back(q.cpuMs2);
      dScale = std::max(dScale, std::fabs(q.scale2 / q.r.scale - 1));
      dGrav = std::max(dGrav, q.grav2);
      if (i == 0) last = q.r;
    }
    std::sort(cpu.begin(), cpu.end());
    std::sort(cpu2.begin(), cpu2.end());
    std::printf("  full-precision result (seed 700): scale %.17g g %.17g %.17g %.17g\n", last.scale,
                last.gravity[0], last.gravity[1], last.gravity[2]);
    report("first call (preintegrated at zero bias): CPU time, fastest", cpu[0], "ms");
    check("first call: thread CPU time, median", cpu[3], 8.0, "ms");
    check("repeat call (already at the biases): CPU time, median", cpu2[3], 5.0, "ms");
    check("repeat call: relative scale change", dScale, 1e-6, "");
    check("repeat call: gravity direction change", dGrav, 1e-4, "deg");
  }
}

// ---- Time offset ----------------------------------------------------------------------------

void testTimeOffset() {
  section("Camera-IMU time offset (10 s at 30 Hz, phone-grade gyro, 0.05 deg visual noise)");
  std::mt19937 rng(21);
  const ImuConfig cfg = makeConfig();
  for (double td : {0.020, -0.007}) {
    Traj T = randomTraj(rng, 0.1, 0.2, 1.0, 0.5, 0.2, 1.5);
    const Vec3 bg(0.006, -0.004, 0.008);
    auto s = makeImu(T, 0.0, 11.0, 200, 0.1, bg, Vec3::Zero(), cfg.gyroNoise, cfg.accelNoise, rng);
    std::vector<TimedPose> frames;
    for (int k = 0; k < 300; k++) {
      const double tau = 0.5 + k / 30.0;  // true capture time = IMU clock
      Pose P = camPose(T.nav(tau), cfg);
      P.R = toCv(Mat3(expSO3(0.05 / kDeg * randn3(rng)) * toE(P.R)));
      frames.push_back({tau - td, P});  // camera clock: t_imu = t_cam + td
    }
    TimeOffsetResult r = estimateTimeOffset(frames, s, cfg.R_cam_imu);
    char buf[96];
    std::snprintf(buf, sizeof buf, "td = %+.0f ms: ok flag", td * 1e3);
    checkTrue(buf, r.ok);
    std::snprintf(buf, sizeof buf, "td = %+.0f ms: |estimate - truth|", td * 1e3);
    check(buf, std::fabs(r.td - td) * 1e3, 3.0, "ms");
    report("  reported sigma", r.sigma * 1e3, "ms");
    report("  gyro bias error", (toE(r.bg) - bg).norm(), "rad/s");
  }
  {
    // Android: prior td = exposure/2 + skew/2 (~19 ms), true value drifted with auto-exposure;
    // uncalibrated gyro with a raw 0.05 rad/s bias; 400 Hz.
    Traj T = randomTraj(rng, 0.1, 0.2, 1.0, 0.5, 0.2, 1.5);
    const Vec3 bg(0.03, -0.035, 0.02);
    const double td = 0.0245;
    auto s = makeImu(T, 0.0, 11.0, 400, 0.1, bg, Vec3::Zero(), cfg.gyroNoise, cfg.accelNoise, rng);
    std::vector<TimedPose> frames;
    for (int k = 0; k < 300; k++) {
      const double tau = 0.5 + k / 30.0;
      Pose P = camPose(T.nav(tau), cfg);
      P.R = toCv(Mat3(expSO3(0.05 / kDeg * randn3(rng)) * toE(P.R)));
      frames.push_back({tau - td, P});
    }
    TimeOffsetOptions o;
    o.center = 0.019;  // ImuConfig::timeOffset as the prior mean
    o.range = 0.05;
    TimeOffsetResult r = estimateTimeOffset(frames, s, cfg.R_cam_imu, o);
    checkTrue("prior 19 ms, true 24.5 ms, |bg| 0.05, 400 Hz: ok flag", r.ok);
    check("prior 19 ms, true 24.5 ms: |estimate - truth|", std::fabs(r.td - td) * 1e3, 3.0, "ms");
    report("  gyro bias error", (toE(r.bg) - bg).norm(), "rad/s");
  }
  {
    // Almost no rotation (0.3 deg wobble): td is not observable and must not be reported ok.
    Traj T = randomTraj(rng, 0.1, 0.2, 1.0, 0.005, 0.2, 1.0);
    auto s = makeImu(T, 0.0, 11.0, 200, 0.1, Vec3::Zero(), Vec3::Zero(), cfg.gyroNoise,
                     cfg.accelNoise, rng);
    std::vector<TimedPose> frames;
    for (int k = 0; k < 300; k++) {
      const double tau = 0.5 + k / 30.0;
      Pose P = camPose(T.nav(tau), cfg);
      P.R = toCv(Mat3(expSO3(0.05 / kDeg * randn3(rng)) * toE(P.R)));
      frames.push_back({tau - 0.02, P});
    }
    TimeOffsetResult r = estimateTimeOffset(frames, s, cfg.R_cam_imu);
    report("no rotation: reported sigma", r.sigma * 1e3, "ms");
    checkTrue("no rotation: not reported ok", !r.ok);
  }
}

// ---- Visual-inertial BA ---------------------------------------------------------------------

struct Scene {
  ImuConfig cfg;
  Intrinsics K;
  std::vector<double> t;
  std::vector<vi::NavState> truth;  // visual-world body states with the true biases
  std::vector<Vec3> pts;
  std::vector<BAObs> obs;
  std::vector<ImuPreintegration> pre;
  Vec3 g;
  Vec3 bg, ba;
};

Scene makeScene(unsigned seed, int nKf, int nPts, double pixNoise, double outliers) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<double> U(0, 1);
  std::normal_distribution<double> N(0, 1);
  Scene sc;
  sc.cfg = makeConfig();
  sc.K.fx = sc.K.fy = 500;
  sc.K.cx = 320;
  sc.K.cy = 240;
  // Hand-held scanning: camera ~0.8 m from an object, swaying +-10 cm, looking along +x of W.
  Traj T = randomTraj(rng, 0.15, 0.3, 1.0, 0.15, 0.2, 0.8);
  Mat3 Rwc0;
  Rwc0.col(0) = Vec3(0, -1, 0);
  Rwc0.col(1) = Vec3(0, 0, -1);
  Rwc0.col(2) = Vec3(1, 0, 0);
  T.R0 = Rwc0 * toE(sc.cfg.R_cam_imu);  // R_wb = R_wc * R_cb
  T.v0 = Vec3(0, 0.05, 0);
  sc.bg = Vec3(0.004, -0.003, 0.002);
  sc.ba = Vec3(0.05, -0.03, 0.04);
  const double t0 = 0.5, dt = 0.3;
  const ToVisual V = visualFrame(T, t0, sc.cfg);
  sc.g = V.R * kGravW;
  auto s = makeImu(T, 0.0, t0 + nKf * dt + 0.5, 200, 0.1, sc.bg, sc.ba, sc.cfg.gyroNoise,
                   sc.cfg.accelNoise, rng);
  for (int k = 0; k < nKf; k++) {
    sc.t.push_back(t0 + k * dt);
    vi::NavState x = V.nav(T.nav(sc.t[k]));
    x.bg = sc.bg;
    x.ba = sc.ba;
    sc.truth.push_back(x);
  }
  for (int k = 0; k + 1 < nKf; k++) {
    ImuPreintegration P;
    P.integrate(s, sc.t[k], sc.t[k + 1], sc.cfg, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0));
    sc.pre.push_back(P);
  }
  while ((int)sc.pts.size() < nPts) {
    const Vec3 Xw(0.8 + 0.5 * (U(rng) - 0.5), 0.6 * (U(rng) - 0.5), 0.45 * (U(rng) - 0.5));
    const Vec3 X = V.point(Xw);
    const int len = 4 + (int)(U(rng) * 6);
    const int first = (int)(U(rng) * (nKf - len + 1));
    std::vector<BAObs> o;
    for (int k = first; k < first + len && k < nKf; k++) {
      cv::Point2d uv;
      const Pose P = camPose(sc.truth[k], sc.cfg);
      if (!project(sc.K, P, toCv(X), uv) || uv.x < 0 || uv.y < 0 || uv.x > 639 || uv.y > 479)
        continue;
      uv.x += pixNoise * N(rng);
      uv.y += pixNoise * N(rng);
      if (U(rng) < outliers) {
        uv.x += 30 * (U(rng) - 0.5);
        uv.y += 30 * (U(rng) - 0.5);
      }
      o.push_back({k, (int)sc.pts.size(), uv});
    }
    if (o.size() < 2) continue;
    sc.obs.insert(sc.obs.end(), o.begin(), o.end());
    sc.pts.push_back(X);
  }
  return sc;
}

// nFixed oldest keyframes fully fixed. Their biases are set off the truth by a typical
// estimation error: in the tracker they hold earlier estimates, and through the (stiff) bias
// random walk they pin the window's biases.
ViBAProblem makeProblem(const Scene& sc, int nFixed) {
  ViBAProblem p;
  p.K = sc.K;
  p.imu = sc.cfg;
  p.preint = sc.pre;
  p.obs = sc.obs;
  p.gravity = toCv(sc.g);
  p.huber = 2.0;
  p.pixelSigma = 1.0;
  for (size_t k = 0; k < sc.truth.size(); k++) {
    ViKeyframe kf;
    kf.t = sc.t[k];
    kf.pose = camPose(sc.truth[k], sc.cfg);
    kf.v = toCv(sc.truth[k].v);
    kf.bg = toCv(sc.truth[k].bg);
    kf.ba = toCv(sc.truth[k].ba);
    kf.poseFixed = kf.speedBiasFixed = (int)k < nFixed;
    if (kf.speedBiasFixed) {
      kf.bg += cv::Vec3d(0.0005, -0.0003, 0.0004);
      kf.ba += cv::Vec3d(0.02, -0.015, 0.01);
    }
    p.kfs.push_back(kf);
  }
  for (const Vec3& X : sc.pts) p.pts.push_back(toCv(X));
  return p;
}

struct BAErrors {
  double pos, rot, vel, pts, bg, ba, grav;
};

BAErrors baErrors(const ViBAProblem& p, const Scene& sc) {
  BAErrors e{0, 0, 0, 0, 0, 0, 0};
  int n = 0;
  for (size_t k = 0; k < p.kfs.size(); k++) {
    if (p.kfs[k].poseFixed && p.kfs[k].speedBiasFixed) continue;
    const Pose tr = camPose(sc.truth[k], sc.cfg);
    e.pos += std::pow(cv::norm(p.kfs[k].pose.center() - tr.center()), 2);
    e.rot = std::max(e.rot, rotErrDeg(toE(p.kfs[k].pose.R), toE(tr.R)));
    e.vel += (toE(p.kfs[k].v) - sc.truth[k].v).squaredNorm();
    e.bg = std::max(e.bg, (toE(p.kfs[k].bg) - sc.bg).norm());
    e.ba = std::max(e.ba, (toE(p.kfs[k].ba) - sc.ba).norm());
    n++;
  }
  e.pos = std::sqrt(e.pos / n);
  e.vel = std::sqrt(e.vel / n);
  for (size_t j = 0; j < p.pts.size(); j++) e.pts += (toE(p.pts[j]) - sc.pts[j]).squaredNorm();
  e.pts = std::sqrt(e.pts / p.pts.size());
  e.grav = std::acos(std::min(1.0, toE(p.gravity).normalized().dot(sc.g.normalized()))) * kDeg;
  return e;
}

void perturb(ViBAProblem& p, std::mt19937& rng) {
  for (ViKeyframe& kf : p.kfs) {
    if (!kf.poseFixed) {
      const Vec3 c = toE(kf.pose.center()) + 0.03 * randn3(rng) / std::sqrt(3.0);
      kf.pose.R = toCv(Mat3(expSO3(1.0 / kDeg * randn3(rng) / std::sqrt(3.0)) * toE(kf.pose.R)));
      kf.pose.t = -(kf.pose.R * toCv(c));
    }
    if (!kf.speedBiasFixed) {
      kf.v += toCv(Vec3(0.1 * randn3(rng) / std::sqrt(3.0)));
      kf.bg = cv::Vec3d(0, 0, 0);
      kf.ba = cv::Vec3d(0, 0, 0);
    }
  }
  for (cv::Vec3d& X : p.pts) X += toCv(Vec3(0.02 * randn3(rng) / std::sqrt(3.0)));
}

double reprojRms(const ViBAProblem& p) {
  double s = 0;
  int n = 0;
  for (const BAObs& o : p.obs) {
    cv::Point2d uv;
    if (!project(p.K, p.kfs[o.cam].pose, p.pts[o.pt], uv)) continue;
    const double e2 = std::pow(uv.x - o.px.x, 2) + std::pow(uv.y - o.px.y, 2);
    if (e2 > 25) continue;  // outliers
    s += e2;
    n++;
  }
  return std::sqrt(s / std::max(n, 1));
}

void testViBA() {
  section("VI bundle adjustment: 10 keyframes (2 fixed), 1500 points, 0.7 px noise, 1% outliers");
  Scene sc = makeScene(31, 10, 1500, 0.7, 0.01);
  report("observations", sc.obs.size(), "");

  // Error floor: start at the truth.
  ViBAProblem p0 = makeProblem(sc, 2);
  viBundleAdjust(p0, 20);
  const BAErrors e0 = baErrors(p0, sc);

  ViBAProblem p = makeProblem(sc, 2);
  std::mt19937 rng(7);
  perturb(p, rng);
  const BAErrors ei = baErrors(p, sc);
  ViBAResult r = viBundleAdjust(p, 30);
  const BAErrors e = baErrors(p, sc);
  report("initial keyframe position RMSE", ei.pos * 1e3, "mm");
  report("iterations", r.iterations, "");
  // Convergence: same solution as when starting from the truth.
  double dc = 0, dr = 0;
  for (size_t k = 0; k < p.kfs.size(); k++) {
    dc = std::max(dc, cv::norm(p.kfs[k].pose.center() - p0.kfs[k].pose.center()));
    dr = std::max(dr, rotErrDeg(toE(p.kfs[k].pose.R), toE(p0.kfs[k].pose.R)));
  }
  check("vs solution from truth start: max keyframe centre diff", dc * 1e3, 0.1, "mm");
  check("vs solution from truth start: max keyframe rotation diff", dr, 0.005, "deg");
  // Accuracy (limited by noise and by the fixed keyframes' bias error).
  check("keyframe position RMSE vs truth", e.pos * 1e3, 3.0, "mm");
  check("keyframe rotation error vs truth, max", e.rot, 0.2, "deg");
  check("velocity RMSE vs truth", e.vel, 0.01, "m/s");
  // Points seen from a short baseline have centimetre depth uncertainty, so the absolute point
  // error is set by the data; compare with the optimum reached from the truth.
  report("point RMSE, optimum from the truth start", e0.pts * 1e3, "mm");
  check("point RMSE / optimum from truth start", e.pts / e0.pts, 1.2, "");
  check("gyro bias error (fixed keyframes' is 0.0007)", e.bg, 1e-3, "rad/s");
  report("accel bias error (fixed keyframes' is 0.027)", e.ba, "m/s^2");
  check("reprojection RMS (inliers)", reprojRms(p), 1.0, "px");
  check("converged to the same cost as the truth start (rel. diff)",
        std::fabs(r.finalCost - viBundleAdjust(p0, 1).finalCost) / r.finalCost, 1e-3, "");

  section("VI bundle adjustment: 10% scale error, gravity refined (only keyframe 0 pose fixed)");
  ViBAProblem q = makeProblem(sc, 0);
  q.kfs[0].poseFixed = true;
  q.refineGravity = true;
  q.gravity = toCv(Vec3(expSO3(Vec3(0.02, -0.015, 0)) * sc.g));  // ~1.4 deg off
  const double s0 = 1.1;
  for (size_t k = 0; k < q.kfs.size(); k++) {
    if (k > 0) q.kfs[k].pose.t *= s0;  // camera centres scaled about keyframe 0's (the origin)
    q.kfs[k].v *= s0;
    q.kfs[k].bg = q.kfs[k].ba = cv::Vec3d(0, 0, 0);
  }
  for (cv::Vec3d& X : q.pts) X *= s0;
  auto scaleOf = [&](const ViBAProblem& pr) {
    double num = 0, den = 0;
    for (size_t k = 1; k < pr.kfs.size(); k++) {
      const cv::Vec3d c = pr.kfs[k].pose.center(), ct = camPose(sc.truth[k], sc.cfg).center();
      num += c.dot(ct);
      den += ct.dot(ct);
    }
    return num / den;
  };
  report("initial scale", scaleOf(q), "");
  ViBAResult rq = viBundleAdjust(q, 30);
  const BAErrors eq = baErrors(q, sc);
  report("iterations", rq.iterations, "");
  check("final scale error", std::fabs(scaleOf(q) - 1) * 100, 1.0, "%");
  check("gravity direction error", eq.grav, 0.2, "deg");
  check("keyframe position RMSE", eq.pos * 1e3, 5.0, "mm");
  check("gyro bias error (from zero, no pinning; true |bg| 0.0054)", eq.bg, 1e-3, "rad/s");
  report("accel bias error (from zero; true |ba| 0.071)", eq.ba, "m/s^2");

  section("VI bundle adjustment timing (8 free keyframes, 5 iterations)");
  int its = 0;
  const int runs = 9;
  std::vector<double> wall, cpu;
  for (int i = 0; i < runs; i++) {
    ViBAProblem t = makeProblem(sc, 2);
    std::mt19937 r2(100 + i);
    perturb(t, r2);
    const auto a = std::chrono::steady_clock::now();
    const double c0 = threadCpuMs();
    ViBAResult rr = viBundleAdjust(t, 5);
    cpu.push_back(threadCpuMs() - c0);
    wall.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
    its += rr.iterations;
  }
  std::sort(wall.begin(), wall.end());
  std::sort(cpu.begin(), cpu.end());
  report("points", sc.pts.size(), "");
  report("observations", sc.obs.size(), "");
  report("iterations per run (mean)", (double)its / runs, "");
  report("wall time, median (machine load dependent)", wall[runs / 2], "ms");
  report("wall time, fastest", wall[0], "ms");
  report("thread CPU time, fastest", cpu[0], "ms");
  check("thread CPU time, median", cpu[runs / 2], 30.0, "ms");
}

void testViBASparse() {
  section("VI bundle adjustment, sparse reduced system (vi_ba_sparse) against the dense one: same steps");
  Scene sc = makeScene(31, 10, 1500, 0.7, 0.01);
  for (int variant = 0; variant < 2; variant++) {
    ViBAProblem a = makeProblem(sc, variant ? 0 : 2);
    if (variant) {
      a.kfs[0].poseFixed = true;
      a.refineGravity = true;
      a.gravity = toCv(Vec3(expSO3(Vec3(0.02, -0.015, 0)) * sc.g));
    }
    std::mt19937 rng(11);
    perturb(a, rng);
    for (int its : {1, 30}) {
      ViBAProblem d = a, q = a;
      const ViBAResult rd = viBundleAdjust(d, its), rq = viBundleAdjustSparse(q, its);
      double dc = 0, dr = 0, dp = 0;
      for (size_t k = 0; k < d.kfs.size(); k++) {
        dc = std::max(dc, cv::norm(d.kfs[k].pose.center() - q.kfs[k].pose.center()));
        dr = std::max(dr, rotErrDeg(toE(d.kfs[k].pose.R), toE(q.kfs[k].pose.R)));
      }
      for (size_t j = 0; j < d.pts.size(); j++) dp = std::max(dp, cv::norm(d.pts[j] - q.pts[j]));
      const std::string tag = std::string(variant ? "gravity refined, " : "2 fixed, ") + std::to_string(its) + " it: ";
      check(tag + "max keyframe centre diff", dc * 1e3, 1e-6, "mm");
      check(tag + "max keyframe rotation diff", dr, 1e-7, "deg");
      check(tag + "max point diff", dp * 1e3, 1e-5, "mm");
      check(tag + "final cost (rel. diff)", std::fabs(rd.finalCost - rq.finalCost) / rd.finalCost, 1e-10, "");
      checkTrue(tag + "same iterations", rd.iterations == rq.iterations);
    }
  }
}

}  // namespace

int main() {
  std::printf("Inertial library tests%s\n",
#ifdef NDEBUG
              ""
#else
              " (DEBUG build: timings are not representative)"
#endif
  );
  testPreintegration();
  testImuBuffer();
  testPreintegrationCovariance();
  testBiasJacobians();
  testResidualJacobians();
  testPropagation();
  testInit();
  testTimeOffset();
  testViBA();
  testViBASparse();
  std::printf("\n%s: %d check(s) failed\n", gFailures ? "FAILED" : "PASSED", gFailures);
  return gFailures ? 1 : 0;
}
