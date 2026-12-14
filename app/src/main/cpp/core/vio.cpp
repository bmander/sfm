#include "vio.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <opencv2/calib3d.hpp>

#include "imu_log.hpp"
#include "vi_init.hpp"
#include "vi_time_offset.hpp"

namespace sfm {
namespace {

// A keyframe link longer than this is not integrated: it almost always spans a tracking loss,
// and over seconds the first-order bias correction and the velocity it implies are poor. The
// keyframe after it starts a new inertial chain.
constexpr double kMaxLinkS = 2.5;
// A gap between samples longer than this breaks a link: the data is missing, not late (phones
// deliver at 100-400 Hz).
constexpr double kMaxGapS = Vio::kLinkMaxGapS;
// A link may hold the newest sample this long past its end (one or two sample periods), so the
// newest keyframe is usually linked at once instead of at the next frame: Vio::kLinkHoldS.
// A link whose samples have not arrived this long after its end is given up.
constexpr double kLinkWaitS = 1.0;
// Prediction may hold the newest sample this long past the data, for late delivery.
constexpr double kPredictHoldS = 0.06;
// Initialisation and refinement use at most this many keyframes (the newest ones).
constexpr int kMaxInitKfs = 40;
// Frames kept for the time offset estimate, and the span it uses.
constexpr double kFrameHistoryS = 8.0;
// Dead-reckoning error model, 1 sigma per axis: a tracked frame's position (PnP against the
// map), a freshly optimised keyframe velocity, and the specific force error (accelerometer bias
// plus gravity direction) that open-loop integration accumulates.
constexpr double kPosSigma = 0.003, kKfVelSigma = 0.02, kForceSigma = 0.04;
// Between keyframes the velocity is re-measured from two tracked frames this far apart and the
// IMU between them (visual velocity update). Without it a camera held still for 30 s makes no
// keyframes, the velocity integrates accelerometer error the whole time (0.1-0.3 m/s), and a
// tracking loss then coasts on it.
constexpr double kVelUpdateS = 0.5;

double msSince(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

double envOr(const char* name, double def) {
  const char* v = std::getenv(name);
  return v ? std::atof(v) : def;
}

// Rotation R with R * g = (0, 0, -|g|), the smallest one.
cv::Matx33d levelling(const cv::Vec3d& g) {
  const cv::Vec3d a = g * (1.0 / cv::norm(g)), b(0, 0, -1);
  cv::Vec3d axis = a.cross(b);
  const double s = cv::norm(axis), c = a.dot(b);
  if (s < 1e-12) return c > 0 ? cv::Matx33d::eye() : cv::Matx33d(1, 0, 0, 0, -1, 0, 0, 0, -1);
  axis *= std::atan2(s, c) / s;
  cv::Matx33d R;
  cv::Rodrigues(axis, R);
  return R;
}

double angleDeg(const cv::Vec3d& a, const cv::Vec3d& b) {
  const double c = a.dot(b) / std::max(1e-300, cv::norm(a) * cv::norm(b));
  return std::acos(std::min(1.0, std::max(-1.0, c))) * 180.0 / CV_PI;
}

}  // namespace

Vio::Vio(const ImuConfig& cfg) : cfg_(cfg) {
  td_ = cfg.timeOffset;
  st_.td = td_;
  g_ = gNav_ = cv::Vec3d(0, 0, -cfg.gravity);
  debug_ = std::getenv("SFM_VIO_DEBUG") != nullptr;
  // An all-zero lever arm means "not calibrated" (Android does not reference the lens pose to
  // the gyroscope): the alignment then fits it. On the Pixel the IMU sits about (2, 4.5, -2.5)
  // cm from the camera in camera axes, consistently over four recordings; held at zero, every
  // turn of the phone reads as a few centimetres of fake camera translation and the desk in
  // phone2/174437 came out 5-7% small, with it fitted 1.0-1.5%.
  leverUnknown_ = cv::norm(cfg.p_cam_imu) == 0;
}


Vio::~Vio() {
  {
    std::lock_guard<std::mutex> lk(jobMu_);
    stop_ = true;
  }
  jobCv_.notify_all();
  if (worker_.joinable()) worker_.join();
}

// ---- worker thread ---------------------------------------------------------------------------

void Vio::post(std::function<void()> job) {
  {
    std::lock_guard<std::mutex> lk(jobMu_);
    jobs_.push_back(std::move(job));
  }
  if (!worker_.joinable()) worker_ = std::thread(&Vio::workerLoop, this);
  jobCv_.notify_all();
}

void Vio::waitFor(const bool& done) {
  std::unique_lock<std::mutex> lk(jobMu_);
  jobCv_.wait(lk, [&] { return done; });
}

void Vio::workerLoop() {
  std::unique_lock<std::mutex> lk(jobMu_);
  for (;;) {
    jobCv_.wait(lk, [&] { return stop_ || !jobs_.empty(); });
    if (stop_) return;
    std::function<void()> job = std::move(jobs_.front());
    jobs_.pop_front();
    lk.unlock();
    job();  // sets its done flag under jobMu_
    lk.lock();
    jobCv_.notify_all();
  }
}

void Vio::addGyro(double t, const cv::Vec3d& w) {
  std::lock_guard<std::mutex> lk(mu_);
  buf_.addGyro(t, w);
}

void Vio::addAccel(double t, const cv::Vec3d& a) {
  std::lock_guard<std::mutex> lk(mu_);
  buf_.addAccel(t, a);
}

InertialState Vio::state() const {
  if (metric_) return InertialState::Metric;
  return any_ ? InertialState::Aligning : InertialState::Off;
}

std::vector<ImuSample> Vio::samples(double t0, double t1, double accelHold) const {
  std::lock_guard<std::mutex> lk(mu_);
  return buf_.samples(t0, t1, accelHold);
}

void Vio::service(double tFrame) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    any_ = any_ || !buf_.empty();
    // Keep 20 s: enough to re-integrate every link the refinement uses after a time offset
    // change.
    buf_.dropBefore(tFrame + td_ - 20.0);
  }
  completeLinks(tFrame);
  frameCount_++;
  if (tdRunning_ && frameCount_ >= tdCollectAt_) collectTimeOffset(tFrame);
  if (!tdRunning_) startTimeOffset(tFrame);
}

bool Vio::cameraRotation(double t0, double t1, cv::Matx33d* R) const {
  if (!(t1 > t0)) return false;
  const double a = t0 + td_, b = t1 + td_;
  ImuPreintegration p;
  const cv::Vec3d bg = gyroBias();
  // The accelerometer is not needed for a rotation: hold it freely.
  if (!p.integrate(samples(a, b, 1.0), a, b, cfg_, bg, cv::Vec3d(0, 0, 0), kPredictHoldS, 0.1))
    return false;
  const cv::Matx33d& Rcb = cfg_.R_cam_imu;
  *R = Rcb * p.dR().t() * Rcb.t();
  return true;
}

bool Vio::propagateTo(const ImuState& in, double t, double maxHold, ImuState* out) const {
  if (t < in.t - 1e-9) return false;
  if (t <= in.t) {
    *out = in;
    return true;
  }
  ImuPreintegration p;
  if (!p.integrate(samples(in.t, t, 0.02), in.t, t, cfg_, in.bg, in.ba, maxHold, 0.1))
    return false;
  const double dt = p.dt();
  ImuState o = in;
  o.t = t;
  o.R = in.R * p.dR();
  o.v = in.v + gNav_ * dt + in.R * p.dV();
  o.p = in.p + in.v * dt + 0.5 * dt * dt * gNav_ + in.R * p.dP();
  *out = o;
  return true;
}

// ---- navigation ------------------------------------------------------------------------------

void Vio::anchorAtKeyframe(int id, const Pose& P) {
  if (!metric_ || id < 0 || id >= (int)kf.size() || !kf[id].hasState || kf[id].t < 0) return;
  const Keyframe& k = kf[id];
  ImuState s;
  s.t = k.t + td_;
  bodyFromCameraPose(P, cfg_, &s.R, &s.p);
  s.v = k.v;
  s.bg = k.bg;
  s.ba = k.ba;
  anchor_ = s;
  haveAnchor_ = true;
  velFix_ = s;
  velVar_ = kKfVelSigma * kKfVelSigma;
}

double Vio::velocitySigma(double tImu) const {
  const double age = std::max(0.0, tImu - velFix_.t);
  return std::sqrt(velVar_ + (kForceSigma * age) * (kForceSigma * age));
}

void Vio::trackedFrame(double t, const Pose& P) {
  if (t < 0) return;
  if (frames_.empty() || t > frames_.back().t) frames_.push_back({t, P});
  while (!frames_.empty() && frames_.front().t < t - kFrameHistoryS) frames_.pop_front();
  if (!metric_ || !haveAnchor_) return;
  // Carry the velocity forward only on complete data, so a held sample's guess never gets
  // into the anchor (the next frame simply propagates further from the older one).
  ImuState x;
  if (!propagateTo(anchor_, t + td_, 0.005, &x)) {
    if (t + td_ - anchor_.t > kMaxLinkS) haveAnchor_ = false;  // data stopped: stale
    return;
  }
  bodyFromCameraPose(P, cfg_, &x.R, &x.p);
  // Visual velocity update: the positions of the last fix and of this frame, with the IMU
  // between them, give the velocity at this frame (the two-frame form of a preintegration
  // factor): v1 = (p1 - p0 - g T^2 / 2 - R0 dP) / T + g T + R0 dV. Its error is the two
  // positions' over T plus half the specific force error times T; fused with the carried
  // velocity by their variances, so right after a keyframe it barely moves it and after a long
  // stretch without one it takes over.
  const double T = x.t - velFix_.t;
  static const bool noUpd = std::getenv("SFM_VIO_NOVELUPD") != nullptr;  // EXPERIMENT
  if (!noUpd && T >= kVelUpdateS && T <= kMaxLinkS) {
    ImuPreintegration pi;
    if (pi.integrate(samples(velFix_.t, x.t, 0.02), velFix_.t, x.t, cfg_, x.bg, x.ba, 0.005, 0.1) &&
        std::abs(pi.dt() - T) < 1e-6) {
      const cv::Vec3d v1 = (x.p - velFix_.p - 0.5 * T * T * gNav_ - velFix_.R * pi.dP()) * (1 / T) + gNav_ * T +
                           velFix_.R * pi.dV();
      const double visVar = 2 * kPosSigma * kPosSigma / (T * T) + std::pow(0.5 * kForceSigma * T, 2);
      const double sv = velocitySigma(x.t), propVar = sv * sv;
      const double k = propVar / (propVar + visVar);
      if (debug_) std::printf("vio: velocity update after %.2f s: |dv| %.3f m/s (gain %.2f)\n", T, cv::norm(v1 - x.v), k);
      x.v += k * (v1 - x.v);
      velVar_ = propVar * visVar / (propVar + visVar);
      velFix_ = x;
    }
  } else if (T > kMaxLinkS) {
    // No update for this long (samples missing): measure from here next time, with the error
    // accumulated so far.
    velVar_ = std::pow(velocitySigma(x.t), 2);
    velFix_ = x;
  }
  anchor_ = x;
}

bool Vio::predict(double t, Pose* P, double* posSigma) const {
  if (!metric_ || !haveAnchor_) return false;
  ImuState x;
  if (!propagateTo(anchor_, t + td_, kPredictHoldS, &x)) return false;
  *P = cameraPoseFromBody(x.R, x.p, cfg_);
  if (posSigma) {
    // Dead reckoning error from the anchor: its position, velocity and the specific force error
    // (accelerometer bias plus gravity direction), integrated once and twice. The velocity's
    // error is what it has accumulated since its last fix (velocitySigma), so a stale velocity
    // makes the prediction, and coasting on it, uncertain.
    const double dt = t + td_ - anchor_.t;
    const double sp = kPosSigma, sv = velocitySigma(anchor_.t), sa = kForceSigma;
    *posSigma = std::sqrt(sp * sp + (sv * dt) * (sv * dt) + (0.5 * sa * dt * dt) * (0.5 * sa * dt * dt));
  }
  return true;
}

// ---- whole-map relocalisation ----------------------------------------------------------------

bool Vio::preintegrate(double t0, double t1, ImuPreintegration* p) const {
  if (!(t1 > t0)) return false;
  const double a = t0 + td_, b = t1 + td_;
  const cv::Vec3d ba = metric_ && haveAnchor_ ? anchor_.ba : !kf.empty() ? kf.back().ba : cv::Vec3d(0, 0, 0);
  return p->integrate(samples(a, b, 0.02), a, b, cfg_, gyroBias(), ba, kPredictHoldS, 0.1);
}

bool Vio::upInCamera(double t, double window, cv::Vec3d* up, double* forceErr) const {
  ImuPreintegration p;
  if (!preintegrate(t - window, t, &p)) return false;
  // dV = sum dR_k (a - ba) dt in the body frame at t - window: the mean specific force there,
  // carried into the body frame at t by dR^T.
  const cv::Vec3d f = p.dR().t() * (p.dV() * (1.0 / p.dt()));
  const double n = cv::norm(f);
  if (n < 1e-6) return false;
  *up = cfg_.R_cam_imu * (f * (1.0 / n));
  if (forceErr) *forceErr = std::abs(n - cv::norm(g_));
  return true;
}

bool Vio::reanchor(double t0, const Pose& P0, double t1, const Pose& P1) {
  if (!metric_ || kf.empty() || !(t1 > t0)) return false;
  ImuState x0;
  x0.t = t0 + td_;
  bodyFromCameraPose(P0, cfg_, &x0.R, &x0.p);
  x0.bg = kf.back().bg;
  x0.ba = kf.back().ba;
  ImuPreintegration pi;
  const double tb = t1 + td_;
  if (!pi.integrate(samples(x0.t, tb, 0.02), x0.t, tb, cfg_, x0.bg, x0.ba, kPredictHoldS, 0.1)) return false;
  const double T = pi.dt();
  ImuState x1 = x0;
  x1.t = tb;
  bodyFromCameraPose(P1, cfg_, &x1.R, &x1.p);
  x1.v = (x1.p - x0.p - 0.5 * T * T * gNav_ - x0.R * pi.dP()) * (1 / T) + gNav_ * T + x0.R * pi.dV();
  anchor_ = x1;
  haveAnchor_ = true;
  velFix_ = x1;
  velVar_ = 2 * kPosSigma * kPosSigma / (T * T) + std::pow(0.5 * kForceSigma * T, 2);
  if (debug_) std::printf("vio: re-anchored after relocalisation, v %.3f %.3f %.3f m/s from %.2f s\n", x1.v[0], x1.v[1], x1.v[2], T);
  return true;
}

// ---- keyframes -------------------------------------------------------------------------------

void Vio::addKeyframe(double t, const Pose& P) {
  Keyframe k;
  k.t = t;
  if (!kf.empty()) {
    Keyframe& prev = kf.back();
    const bool ok = prev.t >= 0 && t > prev.t && t - prev.t <= kMaxLinkS;
    prev.link = ok ? Keyframe::kPending : Keyframe::kBroken;
    k.bg = prev.bg;
    k.ba = prev.ba;
  } else {
    k.bg = bgEst_;
  }
  if (metric_) {
    k.hasState = true;
    ImuState x;
    if (t >= 0 && haveAnchor_ && propagateTo(anchor_, t + td_, kPredictHoldS, &x)) {
      k.v = x.v;
      k.vSeeded = true;
    } else if (!kf.empty() && kf.back().hasState) {
      k.v = kf.back().v;  // a guess; the keyframe's IMU factors (or a fixed state) settle it
    }
    (void)P;
  }
  kf.push_back(k);
  if (t >= 0) completeLinks(t);
}

void Vio::completeLinks(double tFrame) {
  const int n = (int)kf.size();
  double latest;
  {
    std::lock_guard<std::mutex> lk(mu_);
    latest = buf_.latestTime(0.0);  // accel must bracket it: no held accelerometer values
  }
  for (int k = std::max(0, n - 200); k + 1 < n; k++) {
    Keyframe& a = kf[k];
    if (a.link != Keyframe::kPending) continue;
    const double t0 = a.t + td_, t1 = kf[k + 1].t + td_;
    if (latest >= t1 - kLinkHoldS) {
      const bool ok = a.next.integrate(samples(t0, t1, 0.02), t0, t1, cfg_, a.bg, a.ba, kLinkHoldS, kMaxGapS);
      a.link = ok ? Keyframe::kValid : Keyframe::kBroken;
      if (debug_ && !ok) std::printf("vio: link %d-%d broken (gap or no data)\n", k, k + 1);
    } else if (tFrame - kf[k + 1].t > kLinkWaitS) {
      a.link = Keyframe::kBroken;
      if (debug_) std::printf("vio: link %d-%d broken (samples never arrived)\n", k, k + 1);
    }
  }
}

Vio::LinkCheck Vio::checkLinks(const ImuLog& log) const {
  LinkCheck c;
  auto maxAbs = [](const auto& A, const auto& B) {
    double m = 0;
    for (int i = 0; i < A.rows * A.cols; i++) m = std::max(m, std::abs(A.val[i] - B.val[i]));
    return m;
  };
  for (const Keyframe& k : kf) {
    if (k.link != Keyframe::kValid) continue;
    const ImuPreintegration& a = k.next;
    c.links++;
    ImuPreintegration b;
    if (!b.integrate(log.samples(a.t0(), a.t1(), 0.02), a.t0(), a.t1(), cfg_, a.linBg(), a.linBa(), kLinkHoldS, kMaxGapS)) {
      c.failed++;
      continue;
    }
    cv::Vec3d rv;
    cv::Rodrigues(cv::Matx33d(a.dR().t() * b.dR()), rv);
    const double rot = cv::norm(rv);
    const double vel = cv::norm(a.dV() - b.dV()), pos = cv::norm(a.dP() - b.dP());
    const double jac = std::max({maxAbs(a.JRg(), b.JRg()), maxAbs(a.JVg(), b.JVg()), maxAbs(a.JVa(), b.JVa()),
                                 maxAbs(a.JPg(), b.JPg()), maxAbs(a.JPa(), b.JPa())});
    const double cov = maxAbs(a.cov(), b.cov());
    const bool same = a.dR() == b.dR() && a.dV() == b.dV() && a.dP() == b.dP() && jac == 0 && cov == 0;
    if (same) {
      c.identical++;
    } else {
      // Where the samples first differ (both carry ends interpolated at t0 and t1).
      const std::vector<ImuSample>&S = a.storedSamples(), &F = b.storedSamples();
      size_t i = 0;
      while (i < S.size() && i < F.size() && S[i].t == F[i].t && S[i].gyro == F[i].gyro && S[i].accel == F[i].accel) i++;
      const double tDiff = i < S.size() ? S[i].t : (i < F.size() ? F[i].t : a.t1());
      const double span = a.t1() - tDiff;
      c.endSpan = std::max(c.endSpan, span);
      if (span <= kLinkHoldS + 0.011) c.newestEnd++;
      else c.interior++;
      if (std::getenv("SFM_IMULOG_CHECK")[0] == '2')
        std::printf("imulog link %d: [%.4f, %.4f] %zu/%zu samples, first difference at %.4f (%.1f ms before the end)\n",
                    (int)(&k - kf.data()), a.t0(), a.t1(), S.size(), F.size(), tDiff, 1e3 * span);
    }
    c.maxRotRad = std::max(c.maxRotRad, rot);
    c.maxVel = std::max(c.maxVel, vel);
    c.maxPos = std::max(c.maxPos, pos);
    c.maxJac = std::max(c.maxJac, jac);
    c.maxCov = std::max(c.maxCov, cov);
  }
  return c;
}

void Vio::relinearize(int a, int b) {
  for (int k = std::max(a, 0); k < b && k + 1 < (int)kf.size(); k++)
    if (kf[k].link == Keyframe::kValid && kf[k].next.needsRepropagation(kf[k].bg, kf[k].ba))
      kf[k].next.repropagate(kf[k].bg, kf[k].ba);
}

bool Vio::chain(int maxKfs, int minKfs, int* a, int* b) const {
  int hi = (int)kf.size() - 1;
  while (hi > 0 && kf[hi - 1].link == Keyframe::kPending) hi--;
  int lo = hi;
  while (lo > 0 && kf[lo - 1].link == Keyframe::kValid && hi - lo + 1 < maxKfs) lo--;
  *a = lo;
  *b = hi;
  return hi - lo + 1 >= minKfs;
}

// ---- time offset -----------------------------------------------------------------------------

// Answers are collected this many frames after the search starts (see the header).
constexpr int kTdCollectFrames = 10;

void Vio::startTimeOffset(double tFrame) {
  if (frames_.size() < 60 || frames_.back().t - frames_.front().t < 3.0) return;
  // Only on a tracked history that reaches the present. While Lost or Coasting no frame is
  // tracked: the search would rerun every 2-10 s on the same stale frames as their IMU samples
  // age out of the buffer, fitting a shrinking subset of old data (215133: 49 searches, all
  // rejected, in its last 97 s Lost). Nothing else in the inertial side learns while Lost: the
  // alignment, refinements and window adjustment (lever arm, biases, gravity, scale) run at
  // keyframes, the velocity update and the scanner's rotation predictors on tracked frames.
  if (tFrame - frames_.back().t > 0.5) return;
  // Every 2 s until two estimates agree, then every 10 s (auto-exposure drifts it a little).
  const double every = tdAgreed_ >= 2 ? 10.0 : 2.0;
  if (tFrame - lastTdRun_ < every) return;
  lastTdRun_ = tFrame;
  // The first search spans +-0.1 s around the configured offset over the last 4 s; once there
  // is an estimate, +-20 ms around it over the full history (the cost is grid size x frames).
  const bool first = !tdKnown_;
  std::vector<TimedPose> fr;
  for (const TimedPose& f : frames_)
    if (!first || f.t >= frames_.back().t - 4.0) fr.push_back(f);
  TimeOffsetOptions opt;
  opt.center = first ? cfg_.timeOffset : td_;
  opt.range = first ? 0.1 : 0.02;
  const std::vector<ImuSample> s =
      samples(fr.front().t + opt.center - opt.range - 0.05, fr.back().t + opt.center + opt.range + 0.05, 1.0);
  tdRunning_ = true;
  tdDone_ = false;
  tdCollectAt_ = frameCount_ + kTdCollectFrames;
  const cv::Matx33d Rci = cfg_.R_cam_imu;
  post([this, fr = std::move(fr), s, Rci, opt] {
    const auto c0 = std::chrono::steady_clock::now();
    const TimeOffsetResult r = sfm::estimateTimeOffset(fr, s, Rci, opt);
    const double ms = msSince(c0);
    std::lock_guard<std::mutex> lk(jobMu_);
    tdRes_ = r;
    tdMs_ = ms;
    tdDone_ = true;
  });
}

void Vio::collectTimeOffset(double tFrame) {
  waitFor(tdDone_);
  tdRunning_ = false;
  const TimeOffsetResult r = tdRes_;
  if (debug_)
    std::printf("vio: td estimate %s %.2f ms (sigma %.2f, %d pairs, rms %.4f rad), bg (%.4f %.4f %.4f) [%.1f ms]\n",
                r.ok ? "ok" : "rejected", 1e3 * r.td, 1e3 * r.sigma, r.pairs, r.rmsResidual, r.bg[0], r.bg[1],
                r.bg[2], tdMs_);
  if (!r.ok) return;
  st_.tdSigma = r.sigma;
  tdKnown_ = true;
  if (!metric_) bgEst_ = r.bg;
  tdAgreed_ = std::abs(r.td - td_) < 0.001 ? tdAgreed_ + 1 : 0;
  if (std::abs(r.td - td_) < 0.0005) return;
  td_ = r.td;
  st_.td = td_;
  // Every link is cut at the keyframes' times shifted by td: integrate them again, those whose
  // samples are still buffered (service() keeps 20 s). An older link re-queued would find its
  // samples gone and break, cutting the refinement's chain and the bundle adjustment's link to
  // the past for good over a sub-millisecond change; it keeps its integration instead.
  const double keepFrom = tFrame - 20.0 + kMaxLinkS;
  for (size_t k = 0; k + 1 < kf.size(); k++) {
    if (kf[k].t < keepFrom) continue;
    if (kf[k].link == Keyframe::kValid ||
        (kf[k].link == Keyframe::kBroken && kf[k].t >= 0 && kf[k + 1].t > kf[k].t && kf[k + 1].t - kf[k].t <= kMaxLinkS))
      kf[k].link = Keyframe::kPending;
  }
  completeLinks(tFrame);
}

// ---- initialisation and refinement -----------------------------------------------------------

namespace {

// Noise of a keyframe pose from this tracker (bundle-adjusted, sub-pixel KLT), for the
// initialiser's weights and uncertainty: the position error grows with the distance to the
// scene, so it is given per metre of median scene depth (0.22 mm at 0.75 m, about what the
// synthetic scenes show; the initialiser inflates its covariance when the fit says the noise
// is larger, as on noisier real footage).
ViInitOptions initOptions(double depthMetres) {
  ViInitOptions o;
  o.visualPosSigma = 3e-4 * std::max(depthMetres, 0.1);
  o.visualRotSigma = 5e-4;
  o.minKeyframes = 6;
  o.minDuration = 1.5;
  o.maxScaleSigma = 0.02;
  o.maxGravitySigmaDeg = 1.0;
  o.rotationsFromGyro = std::getenv("SFM_VIO_VISROT") == nullptr;  // diagnosis, see README
  return o;
}

// The acceptance thresholds, for the refinement (the depth only sets the noise model).
ViInitOptions initOptionsForRefine() { return initOptions(1.0); }

// Solves each half of the keyframes [0, n) (preintegrations as given, not yet repropagated).
// drift: the full window's scale drift (per second), which the halves' scales are expected to
// differ by between their middles.
SplitCheck splitCheck(const std::vector<TimedPose>& kp, const std::vector<ImuPreintegration>& pre,
                      const ImuConfig& cfg, const ViInitOptions& opt, double drift) {
  SplitCheck c;
  const int n = (int)kp.size(), m = n / 2;
  if (n < 12) return c;
  auto half = [&](int lo, int hi) {
    std::vector<TimedPose> k2(kp.begin() + lo, kp.begin() + hi + 1);
    std::vector<ImuPreintegration> p2(pre.begin() + lo, pre.begin() + hi);
    return viInitialize(k2, p2, cfg, opt);
  };
  const ViInitResult h1 = half(0, m), h2 = half(m, n - 1);
  if (!h1.solved || !h2.solved) return c;
  c.done = true;
  // Compared at the halves' middles, where each pins its scale best, after the change the full
  // window's drift accounts for between them.
  c.scaleApart = std::abs(std::log(h2.scaleMid / h1.scaleMid) - drift * (h2.timeMid - h1.timeMid));
  c.scaleSigma = std::hypot(h1.scaleSigma, h2.scaleSigma);
  c.gravityApartDeg = angleDeg(h1.gravity, h2.gravity);
  // Each half's gravity sigma is floored: its chi2-inflated model sigma (0.05-0.15 deg on
  // EuRoC V1_01) is no truer than the full window's, and holding the halves to 3 x 0.1 deg made
  // the time to Metric a lottery (12 s or 22 s on the same recording, from sub-millimetre
  // differences in the keyframe poses, as halves 0.4-1.3 deg apart were refused one keyframe
  // after another). The floor keeps it a test for the multi-degree disagreements it exists for.
  const double gFloor = 0.2;
  c.gravitySigmaDeg = std::hypot(std::max(h1.gravitySigmaDeg, gFloor), std::max(h2.gravitySigmaDeg, gFloor));
  return c;
}

}  // namespace

ViInitOptions Vio::options(double depthMetres) const {
  ViInitOptions o = initOptions(depthMetres);
  // Fitted freely (5 cm prior) until adopted at the initialisation, then refined about it.
  if (leverUnknown_) {
    o.leverArmSigma = 0.05 * (leverAdopted_ ? 0.4 : 1.0);
    o.leverArmSigmaAxial = 0.005;
  }
  static const bool links = std::getenv("SFM_VIO_LINKS") != nullptr;
  o.linkResiduals = debug_ && links;
  return o;
}

void Vio::noteResult(const ViInitResult& r, int a, int b, const SplitCheck& sc) {
  st_.attempted = true;
  st_.scaleSigmaSplit = sc.done ? 0.5 * sc.scaleApart : -1;
  st_.gravitySigmaSplitDeg = sc.done ? 0.5 * sc.gravityApartDeg : -1;
  st_.keyframes = b - a + 1;
  st_.span = r.duration;
  st_.scale = r.scale;
  st_.scaleSigma = r.solved ? r.scaleSigma : -1;
  st_.scaleSigmaMotion = r.solved ? r.scaleSigmaModel : -1;
  st_.gravitySigmaDeg = r.solved ? r.gravitySigmaDeg : -1;
  st_.chi2 = r.chi2PerDof;
  st_.accelRms = r.accelRms;
  st_.keyframeRotDeg = r.visualRotRmsDeg;
  st_.keyframeRelRotDeg = r.visualRelRotRmsDeg;
  st_.scaleDrift = r.solved ? r.scaleDrift : 0;
  if (r.solved) st_.gyroBias = r.bg;
}

void Vio::startSolve(const std::vector<Pose>& poses, double depth) {
  if (metric_) {
    startRefine(poses, depth);
  } else {
    startInit(poses, depth);
  }
}

bool Vio::finishSolve(Transform* T) {
  if (initRunning_) {
    waitFor(initDone_);
    initRunning_ = false;
    return acceptInit(T);
  }
  if (refRunning_) {
    waitFor(refDone_);
    refRunning_ = false;
    return useRefinement(T);
  }
  return false;
}

void Vio::startInit(const std::vector<Pose>& poses, double depth) {
  int a, b;
  if (!chain(kMaxInitKfs, 6, &a, &b) || kf[b].t - kf[a].t < 1.0) {
    char buf[128];
    // A link breaks when the IMU stream has a gap or a keyframe pair is too far apart in time.
    std::snprintf(buf, sizeof buf, "keyframes (%d linked by the IMU over %.1f s; needs 6 over 1 s, each within 2.5 s of the last)", b - a + 1,
                  b > a ? kf[b].t - kf[a].t : 0.0);
    st_.waiting = buf;
    return;
  }
  std::vector<TimedPose> kp;
  std::vector<ImuPreintegration> pre;
  for (int k = a; k <= b; k++) {
    kp.push_back({kf[k].t, poses[k]});
    if (k < b) pre.push_back(kf[k].next);
  }
  // The noise model needs the depth in metres, i.e. the scale being estimated: start from the
  // last estimate (or 1 m) and solve again if the answer is far from it.
  const double guess = prevScale_ > 0 ? prevScale_ * depth : 1.0;
  initRunning_ = true;
  initDone_ = false;
  initA_ = a;
  initB_ = b;
  initTd_ = td_;
  const ViInitOptions unit = options(1.0);  // visualPosSigma per metre of depth
  const ImuConfig cfg = cfg_;
  post([this, kp = std::move(kp), pre = std::move(pre), unit, cfg, guess, depth]() mutable {
    auto at = [&](double depthMetres) {
      ViInitOptions o = unit;
      o.visualPosSigma = unit.visualPosSigma * std::max(depthMetres, 0.1);
      return o;
    };
    const auto c0 = std::chrono::steady_clock::now();
    const std::vector<ImuPreintegration> pre0 = pre;
    ViInitResult r = viInitialize(kp, pre, cfg, at(guess));
    if (r.solved && std::abs(std::log(r.scale * depth / guess)) > 0.2) {
      pre = pre0;
      r = viInitialize(kp, pre, cfg, at(r.scale * depth));
    }
    // The split check acceptInit asks for when the fit is worse than its noise model, done here
    // whenever it might: acceptInit only knows at collection whether this attempt agrees with
    // the previous one.
    SplitCheck sc;
    if (r.solved && r.trusted && r.chi2PerDof > 2.0 && kp.size() >= 12)
      sc = splitCheck(kp, pre0, cfg, at(r.scale * depth), r.scaleDrift);
    const double ms = msSince(c0);
    std::lock_guard<std::mutex> lk(jobMu_);
    initRes_ = std::move(r);
    initPre_ = std::move(pre);
    initSplit_ = sc;
    initMs_ = ms;
    initDone_ = true;
  });
}

bool Vio::acceptInit(Transform* T) {
  const ViInitResult& r = initRes_;
  const SplitCheck& sc = initSplit_;
  const int a = initA_, b = initB_;
  if (r.solved) bgEst_ = r.bg;  // the gyro bias is reliable even when scale is not
  // Accept a trusted solution only if the previous attempt was trusted too and agrees with it:
  // a single lucky solve on the edge of observability is not enough to commit the map to it.
  const bool ok = r.solved && r.trusted;
  bool agree = ok && prevOk_ &&
               std::abs(std::log(r.scale / prevScale_)) <= std::max(0.03, 2.5 * std::max(r.scaleSigma, prevSigma_));
  // Split-half check, when the fit is worse than the noise model (chi2/dof > 2). The sigmas are
  // then inflated by chi2 on the assumption that the excess misfit is white; real misfit is not
  // (a stabilised or rolling-shutter stream, an IMU shaken by rotors), and the inflated sigma
  // can still be several times too small: EuRoC V1_01 was accepted with gravity "0.03 deg" that
  // was 2.2 deg off, and phone recordings with scale "1.8%" whose next windows moved it 10%.
  // The two halves of the chain are independent data: they must agree within their own sigmas
  // (3-sigma on scale and on gravity direction) before the map is committed. On data that fit
  // the model (synthetic) this costs nothing.
  std::string splitWhy;
  if (agree && r.chi2PerDof > 2.0) {
    char buf[160];
    if (b - a + 1 < 12) {
      std::snprintf(buf, sizeof buf, "12 keyframes to check the fit (chi2 %.0f)", r.chi2PerDof);
      splitWhy = buf;
    } else {
      if (debug_ && sc.done)
        std::printf("vio: split check kf %d-%d: halves' scales %.1f%% apart (sigma %.1f%%), gravity %.2f deg apart "
                    "(sigma %.2f)\n",
                    a, b, 100 * sc.scaleApart, 100 * sc.scaleSigma, sc.gravityApartDeg, sc.gravitySigmaDeg);
      if (!sc.done) {
        splitWhy = "a fit of each half of the keyframes (one did not solve)";
      } else if (sc.inconsistent()) {
        std::snprintf(buf, sizeof buf, "halves to agree (scale %.0f%% apart, sigma %.1f%%; gravity %.1f deg, sigma %.1f)",
                      100 * sc.scaleApart, 100 * sc.scaleSigma, sc.gravityApartDeg, sc.gravitySigmaDeg);
        splitWhy = buf;
      }
    }
    if (!splitWhy.empty()) agree = false;
  }
  if (debug_)
    std::printf("vio: init kf %d-%d (%.2f s): scale %.4f sigma %.2f%%, grav sigma %.2f deg, chi2 %.2f, accel rms %.2f, "
                "vis-gyro rot %.2f deg, drift %+.2f%%/s (%.2f), ba (%.3f %.3f %.3f) sigma %.3f: %s%s [%.1f ms]\n",
                a, b, r.duration, r.scale, 100 * r.scaleSigma, r.gravitySigmaDeg, r.chi2PerDof, r.accelRms,
                r.visualRotRmsDeg, 100 * r.scaleDrift, 100 * r.scaleDriftSigma, r.ba[0],
                r.ba[1], r.ba[2], r.accelBiasSigma, ok ? "trusted" : r.reason.c_str(),
                agree ? ", ACCEPTED" : !splitWhy.empty() ? (", waiting for " + splitWhy).c_str() : ok ? ", waiting for agreement" : "", initMs_);
  noteResult(r, a, b, agree && r.chi2PerDof > 2.0 ? sc : SplitCheck());
  if (!r.solved) st_.waiting = "solver: " + r.reason;
  else if (!ok) st_.waiting = r.reason;
  else if (!splitWhy.empty()) st_.waiting = splitWhy;
  else if (!agree) st_.waiting = "a second agreeing solution";
  else st_.waiting.clear();
  prevOk_ = ok;
  if (r.solved) {  // an unsolved attempt's scale is not an estimate (it seeds the next guess)
    prevScale_ = r.scale;
    prevSigma_ = r.scaleSigma;
  }
  if (!agree) return false;

  // Adopted only where the data, not the prior, determined it: each image-plane component's
  // sigma under 0.4 of the prior's. A lever arm shows only through rotation (a fake camera
  // translation of p x angle), so a window that barely turns leaves its sigma near the prior's
  // and the configured zero stands.
  const double leverPrior = options(1.0).leverArmSigma;
  if (leverUnknown_ && leverPrior > 0 && std::max(r.leverArmSigma[0], r.leverArmSigma[1]) < 0.4 * leverPrior) {
    cfg_.p_cam_imu = r.leverArm;
    leverAdopted_ = true;
    st_.leverArm = r.leverArm;
    st_.leverArmSigma = r.leverArmSigma;
    st_.leverArmFitted = true;
    if (debug_)
      std::printf("vio: lever arm adopted (%.3f %.3f %.3f) m, sigma (%.3f %.3f %.3f)\n", r.leverArm[0], r.leverArm[1],
                  r.leverArm[2], r.leverArmSigma[0], r.leverArmSigma[1], r.leverArmSigma[2]);
  }
  // Velocities are stored in map units: transform() scales them with everything else, so they
  // are put in the pre-transform units here.
  for (int k = 0; k < (int)kf.size(); k++) {
    Keyframe& f = kf[k];
    f.bg = r.bg;
    f.ba = r.ba;
    f.hasState = k >= a;
    f.vSeeded = false;
    if (k >= a && k <= b) {
      f.v = r.velocities[k - a] * (1.0 / r.scale);
      // Re-integrated at the estimated biases (unless a new time offset re-cut the links since).
      if (k < b && td_ == initTd_) f.next = initPre_[k - a];
    } else if (k > b) {
      f.v = r.velocities.back() * (1.0 / r.scale);
    }
  }
  g_ = gNav_ = r.gravity;
  T->s = r.scale;
  T->R = levelling(r.gravity);
  metric_ = true;
  contradictions_ = 0;
  claimB_ = b;
  st_.checkScale = 1;
  st_.checkSigma = -1;
  scaleSigma_ = r.scaleSigma;
  lastRefineKf_ = b;
  return true;
}

void Vio::startRefine(const std::vector<Pose>& poses, double depth) {
  int a, b;
  // Experiments: SFM_VIO_REFKFS sets the window (a short one measures the map's local scale
  // against the IMU along the run), SFM_VIO_REFDRY reports every refinement and applies none.
  static const int maxKfs = (int)envOr("SFM_VIO_REFKFS", kMaxInitKfs);
  if (!chain(maxKfs, 8, &a, &b) || b <= lastRefineKf_) return;
  // Every second keyframe while the span grows, then every fourth.
  if (b - lastRefineKf_ < (b - a + 1 >= maxKfs ? 4 : 2)) return;
  lastRefineKf_ = b;
  std::vector<TimedPose> kp;
  std::vector<ImuPreintegration> pre;
  for (int k = a; k <= b; k++) {
    kp.push_back({kf[k].t, poses[k]});
    if (k < b) pre.push_back(kf[k].next);
  }
  refRunning_ = true;
  refDone_ = false;
  refA_ = a;
  refB_ = b;
  const ViInitOptions opt = options(depth);
  const ImuConfig cfg = cfg_;  // the worker's copy (cfg_.p_cam_imu can change on this thread)
  post([this, kp = std::move(kp), pre = std::move(pre), opt, cfg]() mutable {
    const auto c0 = std::chrono::steady_clock::now();
    const std::vector<ImuPreintegration> pre0 = pre;
    const ViInitResult r = viInitialize(kp, pre, cfg, opt);
    const SplitCheck sc = splitCheck(kp, pre0, cfg, opt, r.solved ? r.scaleDrift : 0.0);
    const double ms = msSince(c0);
    std::lock_guard<std::mutex> lk(jobMu_);
    refRes_ = r;
    refSplit_ = sc;
    refMs_ = ms;
    refDone_ = true;
  });
}

bool Vio::useRefinement(Transform* T) {
  const ViInitResult& r = refRes_;
  const SplitCheck& sc = refSplit_;
  const int a = refA_, b = refB_;
  const double ms = refMs_;
  const double dg = r.solved ? angleDeg(r.gravity, g_) : 0;
  // Each refinement solves scale and gravity afresh over the newest keyframes, so it measures
  // the map as it is now (monocular scale and tilt drift). Its answer is a correction to
  // adopt only when it meets the initialisation's standard, is not a jump (after a trusted
  // initialisation the scale cannot be 10% off unless a tracking failure broke the span), and
  // is significant: more than 3 sigma, with sigma at least what the two halves of the span
  // support (SplitCheck). Adopting every refinement compounds their noise, since each moves
  // the whole map: on EuRoC V1_01, 63 corrections of under 1% each multiplied to 0.93 and left
  // the start of the map 6% small. Requiring each to beat the best sigma ever seen, as before,
  // froze scale and gravity for good after one lucky window instead.
  const ViInitOptions o = initOptionsForRefine();
  // Significance is judged against the larger of the scale's sigma at the window's middle (where
  // the correction is measured) and at its newest keyframe (where the map goes on from): a
  // drifting window's correction is not adopted unless it holds for the map's newest part too.
  const double sS = sc.honestScale(std::max(r.scaleSigma, r.scaleSigmaNewest)),
               sG = sc.honestGravityDeg(r.gravitySigmaDeg);
  // Scale and gravity are judged separately, each against its own sigma and jump limit: a
  // window whose scale is uncertain can still say where down is, and vice versa. The split
  // check is required for both: a short span (after a link break) gives a confident gravity
  // that is the accelerometer bias in disguise (2.7 degrees "at 0.17" on a 2 s phone span).
  std::string whyS, whyG;
  if (!r.solved) whyS = whyG = "not solved";
  else if (!sc.done) whyS = whyG = "too few keyframes to check it";
  if (whyS.empty()) {
    if (sS > o.maxScaleSigma) whyS = "scale uncertain";
    else if (std::abs(std::log(r.scale)) >= 0.1) whyS = "scale: a jump, not a correction";
    else if (std::abs(std::log(r.scale)) <= 3 * sS) whyS = "scale within its uncertainty";
  }
  if (whyG.empty()) {
    if (sG > o.maxGravitySigmaDeg) whyG = "gravity uncertain";
    else if (dg >= 3.0) whyG = "gravity: a jump, not a correction";
    else if (dg <= 3 * sG) whyG = "gravity within its uncertainty";
  }
  // A scale from a window whose gravity failed its tests is not adopted (scale and tilt trade
  // off through the accelerometer), and by default neither is a gravity from a window whose
  // scale failed its own. SFM_VIO_GRAVFREE=1 (experiment) adopts gravity on its own tests alone.
  // It did not improve the level: on EuRoC V1_01 at back-end delays 3/4/5 the gravity error was
  // 2.06/2.07/2.14 deg against 2.13/2.29/2.06 with the joint gate, the per-quarter live up error
  // the same to 0.1 deg, while the scale error went -1.8/-4.1/-4.4% against -2.5/-2.3/-2.2%
  // (ATE 86/111/108 against 98/96/81 mm); on phone2 it helped 173050's last quarter (1.06 against
  // 1.73 deg against the gravity sensor) and hurt 173213's (1.11 against 0.83).
  const bool hardS = !whyS.empty() && whyS != "scale within its uncertainty",
             hardG = !whyG.empty() && whyG != "gravity within its uncertainty";
  static const bool gravFree = std::getenv("SFM_VIO_GRAVFREE") != nullptr;
  if (hardG && whyS.empty()) whyS = "gravity failed its tests";
  if (!gravFree && hardS && whyG.empty()) whyG = "scale failed its tests";
  const bool fixScale = whyS.empty(), fixGravity = whyG.empty();
  std::string why = whyS == whyG ? whyS : whyS + ", " + whyG;
  if (fixScale) why = whyG;
  if (fixGravity) why = whyS;
  if (why == "scale within its uncertainty, gravity within its uncertainty") why = "within its uncertainty";
  noteResult(r, a, b, sc);
  if (r.solved) {
    st_.checkScale = r.scale;
    st_.checkSigma = sS;  // as the decision used it
  }
  st_.waiting = fixScale && fixGravity ? ""
                : fixScale             ? "scale used; " + why
                : fixGravity           ? "gravity used; " + why
                                       : "no correction: " + why;
  if (debug_ && leverUnknown_)
    std::printf("vio: refine kf %d-%d lever arm (%.3f %.3f %.3f) m sigma (%.3f %.3f %.3f)\n", a, b, r.leverArm[0],
                r.leverArm[1], r.leverArm[2], r.leverArmSigma[0], r.leverArmSigma[1], r.leverArmSigma[2]);
  if (debug_)
    std::printf("vio: refine kf %d-%d (%.2f s): scale %.4f sigma %.2f%% (halves %.2f%%), gravity moved %.2f deg "
                "(sigma %.2f, halves %.2f), chi2 %.2f: %s [%.1f ms]\n",
                a, b, r.duration, r.scale, 100 * r.scaleSigma, sc.done ? 50 * sc.scaleApart : -1.0, dg,
                r.gravitySigmaDeg, sc.done ? 0.5 * sc.gravityApartDeg : -1.0, r.chi2PerDof,
                fixScale && fixGravity ? "scale and gravity used"
                : fixScale             ? "scale used"
                : fixGravity           ? "gravity used"
                                       : why.c_str(),
                ms);
  // SFM_VIO_LINKS (with SFM_VIO_DEBUG): where the refinement's misfit sits, per keyframe pair:
  // chi2 of the rotation, velocity and position rows of its preintegration residual (3 dof each,
  // so about 3 when the pair fits its noise model).
  if (debug_ && r.solved && (int)r.linkChi2.size() == b - a) {
    cv::Vec3d sum(0, 0, 0);
    for (const cv::Vec3d& c : r.linkChi2) sum += c;
    std::printf("vio: refine kf %d-%d links (kf, t, dt, chi2 rot vel pos):", a, b);
    for (int k = a; k < b; k++) {
      const cv::Vec3d& c = r.linkChi2[k - a];
      std::printf(" %d %.2f %.2f %.1f %.1f %.1f;", k, kf[k].t, kf[k + 1].t - kf[k].t, c[0], c[1], c[2]);
    }
    std::printf(" mean %.1f %.1f %.1f\n", sum[0] / (b - a), sum[1] / (b - a), sum[2] / (b - a));
  }
  // A wrong Metric claim. The jump rule above never applies a 10% change, so a map committed at
  // the wrong scale could not be repaired by refinement. A solved refinement with its halves
  // checked that finds the scale 10% or more off, by over 5 sigma (sigma at least what the
  // halves support), on a window that still reaches back to the keyframes the claim was made on,
  // contradicts the claim; two in a row, the second with at least 4 keyframes the first did not
  // have and pointing the same way, withdraw it: back to Aligning, and the next alignment, under
  // the same acceptance rules as the first, re-scales the map. A window of later keyframes only
  // that disagrees is the map drifting there, not a wrong claim (phone2 173050 ends with x0.80
  // over its last 11 s while its early map measures within 1%): it stays a reported refinement
  // that is not applied.
  {
    const double ls = r.solved ? std::log(r.scale) : 0;
    const bool contradicts = r.solved && sc.done && a <= claimB_ && sG <= o.maxGravitySigmaDeg &&
                             std::abs(ls) >= 0.1 && std::abs(ls) > 5 * sS;
    if (!contradicts) {
      contradictions_ = 0;
    } else if (contradictions_ == 0 || ls * contradictLog_ <= 0) {
      contradictions_ = 1;
      contradictFirstB_ = b;
      contradictLog_ = ls;
      contradictApplied_ = mapperApplied_;
    } else if (b - contradictFirstB_ >= 4 && (!mapperOwns_ || mapperApplied_ - contradictApplied_ >= 2)) {
      char buf[160];
      std::snprintf(buf, sizeof buf, "Metric withdrawn: the IMU says the map's scale is x%.3f (sigma %.1f%%), twice",
                    r.scale, 100 * sS);
      if (debug_) std::printf("vio: %s\n", buf);
      metric_ = false;
      haveAnchor_ = false;
      prevOk_ = false;
      contradictions_ = 0;
      st_.withdrawals++;
      st_.withdrawnScale = r.scale;
      st_.waiting = "re-alignment (the Metric claim was withdrawn)";
      return false;
    }
  }
  if (cfg_.testScaleError != 1 && !testErrorUsed_ && b - a + 1 >= 20) {
    testErrorUsed_ = true;
    T->s = cfg_.testScaleError;
    T->R = cv::Matx33d::eye();
    if (debug_) std::printf("vio: test: map scaled by %.3f\n", T->s);
    return true;
  }
  static const bool dry = std::getenv("SFM_VIO_REFDRY") != nullptr;
  if (dry) return false;
  if (mapperOwns_) return false;  // S4a: a monitor while the global mapper owns the map
  if (fixScale || fixGravity) scaleSigma_ = fixScale ? sS : std::min(scaleSigma_, sS);
  if (!fixScale && !fixGravity) return false;
  if (!tightlyCoupled()) {
    // No inertial bundle adjustment keeps the keyframe states: take them from the refinement
    // (velocities in map units, as acceptInit stores them).
    for (int k = a; k <= b && k < (int)kf.size(); k++) {
      kf[k].v = r.velocities[k - a] * (1.0 / r.scale);  // r.scale metres per map unit, applied or not
      kf[k].bg = r.bg;
      kf[k].ba = r.ba;
      kf[k].hasState = true;
      kf[k].vSeeded = false;
    }
  }
  T->s = fixScale ? r.scale : 1.0;
  if (fixGravity) {
    g_ = gNav_ = r.gravity;
    T->R = levelling(r.gravity);
  } else {
    T->R = cv::Matx33d::eye();
  }
  return true;
}

void Vio::transform(const Transform& T) {
  const cv::Matx33d sR = T.R * T.s;
  for (Keyframe& f : kf) f.v = sR * f.v;
  g_ = T.R * g_;
  gNav_ = T.R * gNav_;
  anchor_.R = T.R * anchor_.R;
  anchor_.p = sR * anchor_.p;
  anchor_.v = sR * anchor_.v;
  velFix_.R = T.R * velFix_.R;
  velFix_.p = sR * velFix_.p;
  velFix_.v = sR * velFix_.v;
  velVar_ *= T.s * T.s;
  for (TimedPose& f : frames_) {
    f.pose.R = f.pose.R * T.R.t();
    f.pose.t *= T.s;
  }
}

void Vio::mapperApplied(double s, const cv::Matx33d& R, const cv::Vec3d& t, const cv::Vec3d& g) {
  mapperApplied_++;
  const cv::Matx33d sR = R * s;
  g_ = g;
  gNav_ = R * gNav_;
  anchor_.R = R * anchor_.R;
  anchor_.p = sR * anchor_.p + t;
  anchor_.v = sR * anchor_.v;
  velFix_.R = R * velFix_.R;
  velFix_.p = sR * velFix_.p + t;
  velFix_.v = sR * velFix_.v;
  velVar_ *= s * s;
  for (TimedPose& f : frames_) {
    f.pose.R = f.pose.R * R.t();
    f.pose.t = s * f.pose.t - f.pose.R * t;
  }
}

size_t Vio::memoryBytes() const {
  size_t n = kf.capacity() * sizeof(Keyframe) + frames_.size() * sizeof(TimedPose);
  for (const Keyframe& k : kf) n += k.next.storedSamples().capacity() * sizeof(ImuSample);
  std::lock_guard<std::mutex> lk(mu_);
  return n + buf_.sampleCount() * sizeof(std::pair<double, cv::Vec3d>);
}

}  // namespace sfm
