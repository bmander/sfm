#include "imu.hpp"

#include <algorithm>
#include <cmath>

#include "imu_math.hpp"
#include "vi_factors.hpp"

namespace sfm {

using imu_math::expSO3;
using imu_math::Mat3;
using imu_math::rightJ;
using imu_math::skew;
using imu_math::toCv;
using imu_math::toE;
using imu_math::Vec3;

// ---- ImuBuffer ------------------------------------------------------------------------------

namespace {
typedef std::deque<std::pair<double, cv::Vec3d>> Stream;

// First element with time >= t.
size_t lowerIndex(const Stream& s, double t) {
  return std::lower_bound(s.begin(), s.end(), t,
                          [](const std::pair<double, cv::Vec3d>& e, double v) {
                            return e.first < v;
                          }) -
         s.begin();
}
}  // namespace

void ImuBuffer::addGyro(double t, const cv::Vec3d& w) {
  if (!gyro_.empty() && t <= gyro_.back().first) return;
  gyro_.emplace_back(t, w);
}

void ImuBuffer::addAccel(double t, const cv::Vec3d& a) {
  if (!accel_.empty() && t <= accel_.back().first) return;
  accel_.emplace_back(t, a);
}

bool ImuBuffer::accelAt(double t, double maxHold, cv::Vec3d* a) const {
  if (accel_.empty()) return false;
  const size_t n = accel_.size(), i = lowerIndex(accel_, t);
  if (i < n && accel_[i].first == t) {
    *a = accel_[i].second;
    return true;
  }
  if (i > 0 && i < n) {
    const auto& p = accel_[i - 1];
    const auto& q = accel_[i];
    const double u = (t - p.first) / (q.first - p.first);
    *a = p.second * (1.0 - u) + q.second * u;
    return true;
  }
  if (i == 0 && accel_[0].first - t <= maxHold) {
    *a = accel_[0].second;
    return true;
  }
  if (i == n && t - accel_[n - 1].first <= maxHold) {
    *a = accel_[n - 1].second;
    return true;
  }
  return false;
}

std::vector<ImuSample> ImuBuffer::samples(double t0, double t1, double maxAccelHold) const {
  std::vector<ImuSample> out;
  if (gyro_.empty()) return out;
  size_t k = lowerIndex(gyro_, t0);
  if (k == gyro_.size() || (gyro_[k].first > t0 && k > 0)) k = k > 0 ? k - 1 : 0;
  for (; k < gyro_.size(); k++) {
    ImuSample s;
    s.t = gyro_[k].first;
    s.gyro = gyro_[k].second;
    if (accelAt(s.t, maxAccelHold, &s.accel)) out.push_back(s);
    if (gyro_[k].first >= t1) break;
  }
  return out;
}

double ImuBuffer::latestTime(double maxAccelHold) const {
  cv::Vec3d a;
  for (size_t k = gyro_.size(); k-- > 0;)
    if (accelAt(gyro_[k].first, maxAccelHold, &a)) return gyro_[k].first;
  return -1;
}

void ImuBuffer::dropBefore(double t) {
  while (gyro_.size() >= 2 && gyro_[1].first <= t) gyro_.pop_front();
  while (accel_.size() >= 2 && accel_[1].first <= t) accel_.pop_front();
}

// ---- Camera <-> body ------------------------------------------------------------------------

Pose cameraPoseFromBody(const cv::Matx33d& R_wb, const cv::Vec3d& p_wb, const ImuConfig& cfg) {
  Pose P;
  P.R = cfg.R_cam_imu * R_wb.t();
  P.t = cfg.p_cam_imu - P.R * p_wb;
  return P;
}

void bodyFromCameraPose(const Pose& T_cw, const ImuConfig& cfg, cv::Matx33d* R_wb,
                        cv::Vec3d* p_wb) {
  *R_wb = T_cw.R.t() * cfg.R_cam_imu;
  *p_wb = T_cw.R.t() * (cfg.p_cam_imu - T_cw.t);
}

// ---- ImuPreintegration ----------------------------------------------------------------------

bool ImuPreintegration::integrate(const std::vector<ImuSample>& samples, double t0, double t1,
                                  const ImuConfig& cfg, const cv::Vec3d& bg,
                                  const cv::Vec3d& ba, double maxHold, double maxGap) {
  valid_ = false;
  samples_.clear();
  t0_ = t0;
  t1_ = t1;
  gyroNoise_ = cfg.gyroNoise;
  accelNoise_ = cfg.accelNoise;
  bg_ = bg;
  ba_ = ba;
  const size_t n = samples.size();
  if (!(t1 >= t0) || n == 0) return false;

  auto at = [&](double t, ImuSample* o) {
    const size_t i =
        std::lower_bound(samples.begin(), samples.end(), t,
                         [](const ImuSample& s, double v) { return s.t < v; }) -
        samples.begin();
    if (i < n && samples[i].t == t) {
      *o = samples[i];
    } else if (i > 0 && i < n) {
      const ImuSample &a = samples[i - 1], &b = samples[i];
      const double u = (t - a.t) / (b.t - a.t);
      o->gyro = a.gyro * (1.0 - u) + b.gyro * u;
      o->accel = a.accel * (1.0 - u) + b.accel * u;
    } else if (i == 0 && samples[0].t - t <= maxHold) {
      *o = samples[0];
    } else if (i == n && t - samples[n - 1].t <= maxHold) {
      *o = samples[n - 1];
    } else {
      return false;
    }
    o->t = t;
    return true;
  };

  ImuSample s0, s1;
  if (!at(t0, &s0) || !at(t1, &s1)) return false;
  samples_.reserve(n + 2);
  samples_.push_back(s0);
  for (const ImuSample& s : samples)
    if (s.t > t0 && s.t < t1 && s.t > samples_.back().t + 1e-9) samples_.push_back(s);
  if (t1 > t0) {
    // An inner sample within 1 ns of t1 is replaced by the interpolated end.
    if (samples_.size() > 1 && samples_.back().t > t1 - 1e-9) samples_.pop_back();
    samples_.push_back(s1);
  }
  for (size_t k = 1; k < samples_.size(); k++)
    if (samples_[k].t - samples_[k - 1].t > maxGap) {
      samples_.clear();
      return false;
    }
  propagate();
  valid_ = true;
  return true;
}

void ImuPreintegration::repropagate(const cv::Vec3d& bg, const cv::Vec3d& ba) {
  bg_ = bg;
  ba_ = ba;
  if (valid_) propagate();
}

bool ImuPreintegration::needsRepropagation(const cv::Vec3d& bg, const cv::Vec3d& ba,
                                           double gyroTol, double accelTol) const {
  return cv::norm(bg - bg_) > gyroTol || cv::norm(ba - ba_) > accelTol;
}

// Integration over each sample interval [k, k+1], second order in dt:
//    w = (w_k + w_k+1)/2 - bg,  Rinc = Exp(w dt),  a0 = a_k - ba,  a1 = Rinc (a_k+1 - ba)
// (a0, a1: specific force at both ends, in the frame of sample k). Assuming it varies linearly
// over the interval:
//    dV += dR (a0 + a1)/2 dt,   dP += dV dt + dR (a0/3 + a1/6) dt^2,   dR = dR Rinc.
// (The position weights are exact for linear acceleration; the plain midpoint rule a dt^2/2
// leaves an error of jerk * dt^2 / 12 per unit time, ~0.1 mm over 0.5 s of brisk motion.)
// Bias Jacobians are the exact derivatives of these recursions (including the dependence of
// Rinc, and hence of a1, on bg); the covariance treats w and the mean specific force as the
// noisy inputs.
void ImuPreintegration::propagate() {
  Mat3 dR = Mat3::Identity();
  Vec3 dV = Vec3::Zero(), dP = Vec3::Zero();
  Mat3 JRg = Mat3::Zero(), JVg = Mat3::Zero(), JVa = Mat3::Zero(), JPg = Mat3::Zero(),
       JPa = Mat3::Zero();
  Eigen::Matrix<double, 9, 9> cov = Eigen::Matrix<double, 9, 9>::Zero();
  const Vec3 bg = toE(bg_), ba = toE(ba_);
  const double sg2 = gyroNoise_ * gyroNoise_, sa2 = accelNoise_ * accelNoise_;
  const Mat3 I = Mat3::Identity();

  for (size_t k = 0; k + 1 < samples_.size(); k++) {
    const double dt = samples_[k + 1].t - samples_[k].t;
    if (dt <= 0) continue;
    const Vec3 w = 0.5 * (toE(samples_[k].gyro) + toE(samples_[k + 1].gyro)) - bg;
    const Vec3 a0 = toE(samples_[k].accel) - ba, a1 = toE(samples_[k + 1].accel) - ba;
    const Vec3 phi = w * dt;
    const Mat3 Rinc = expSO3(phi), Jr = rightJ(phi);
    // a: mean specific force (velocity), c: position-weighted one; both in frame k.
    const Vec3 Ra1 = Rinc * a1;
    const Vec3 a = 0.5 * (a0 + Ra1), c = a0 / 3.0 + Ra1 / 6.0;
    const Mat3 dRa1_dbg = dt * Rinc * skew(a1) * Jr;  // d(Rinc a1)/dbg
    const Mat3 da_dbg = 0.5 * dRa1_dbg, dc_dbg = dRa1_dbg / 6.0;
    const Mat3 da_dba = -0.5 * (I + Rinc), dc_dba = -(I / 3.0 + Rinc / 6.0);
    const Mat3 M = dR * skew(a), Mc = dR * skew(c);
    const Vec3 dRa = dR * a, dRc = dR * c;
    const double dt2 = dt * dt;

    // Bias Jacobians, using the values before this step.
    const Mat3 dRa_dbg = -M * JRg + dR * da_dbg;
    const Mat3 dRc_dbg = -Mc * JRg + dR * dc_dbg;
    JPg += JVg * dt + dt2 * dRc_dbg;
    JPa += JVa * dt + dt2 * (dR * dc_dba);
    JVg += dt * dRa_dbg;
    JVa += dt * (dR * da_dba);
    JRg = Rinc.transpose() * JRg - Jr * dt;

    // Noise propagation over [phi, v, p]: cov <- A cov A^T + B Q B^T with
    //    A = [Rinc^T 0 0; -M dt I 0; -Mc dt^2 I*dt I],  B = [Jr dt 0; 0 dR dt; 0 dR dt^2/2],
    // done block-wise (A is block lower-triangular, dR dR^T = I): a third of the dense cost,
    // which matters because re-integration runs over every sample of every interval.
    {
      typedef Eigen::Matrix<double, 3, 9> Rows;
      const Mat3 Av = -M * dt, Ap = -dt2 * Mc;
      const Rows P0 = cov.topRows<3>(), P1 = cov.middleRows<3>(3), P2 = cov.bottomRows<3>();
      Eigen::Matrix<double, 9, 9> T;  // A * cov
      T.topRows<3>().noalias() = Rinc.transpose() * P0;
      T.middleRows<3>(3).noalias() = Av * P0 + P1;
      T.bottomRows<3>().noalias() = Ap * P0 + dt * P1 + P2;
      const Eigen::Matrix<double, 9, 3> T0 = T.leftCols<3>();
      cov.leftCols<3>().noalias() = T0 * Rinc;
      cov.middleCols<3>(3).noalias() = T0 * Av.transpose() + T.middleCols<3>(3);
      cov.rightCols<3>().noalias() = T0 * Ap.transpose() + dt * T.middleCols<3>(3) + T.rightCols<3>();
      const double qg = sg2 / dt, qa = sa2 / dt;
      cov.block<3, 3>(0, 0).noalias() += (qg * dt * dt) * (Jr * Jr.transpose());
      cov.block<3, 3>(3, 3) += I * (qa * dt * dt);
      cov.block<3, 3>(3, 6) += I * (qa * 0.5 * dt * dt2);
      cov.block<3, 3>(6, 3) += I * (qa * 0.5 * dt * dt2);
      cov.block<3, 3>(6, 6) += I * (qa * 0.25 * dt2 * dt2);
    }

    dP += dV * dt + dt2 * dRc;
    dV += dRa * dt;
    dR = dR * Rinc;
    if ((k & 31) == 31) dR = imu_math::normalizeRotation(dR);
  }
  dR_ = toCv(imu_math::normalizeRotation(dR));
  dV_ = toCv(dV);
  dP_ = toCv(dP);
  JRg_ = toCv(JRg);
  JVg_ = toCv(JVg);
  JVa_ = toCv(JVa);
  JPg_ = toCv(JPg);
  JPa_ = toCv(JPa);
  cov_ = toCv(Eigen::Matrix<double, 9, 9>(0.5 * (cov + cov.transpose())));
}

cv::Matx33d ImuPreintegration::deltaR(const cv::Vec3d& bg) const {
  return toCv(Mat3(toE(dR_) * expSO3(toE(JRg_) * toE(bg - bg_))));
}

cv::Vec3d ImuPreintegration::deltaV(const cv::Vec3d& bg, const cv::Vec3d& ba) const {
  return dV_ + JVg_ * (bg - bg_) + JVa_ * (ba - ba_);
}

cv::Vec3d ImuPreintegration::deltaP(const cv::Vec3d& bg, const cv::Vec3d& ba) const {
  return dP_ + JPg_ * (bg - bg_) + JPa_ * (ba - ba_);
}

Vec9d ImuPreintegration::residual(const ImuState& i, const ImuState& j, const cv::Vec3d& g,
                                  Matx9x15d* Ji, Matx9x15d* Jj, Matx93d* Jg) const {
  vi::Vec9 r;
  vi::Mat9x15 ji, jj;
  vi::Mat9x3 jg;
  vi::imuFactor(*this, vi::toNav(i), vi::toNav(j), toE(g), &r, Ji ? &ji : nullptr,
                Jj ? &jj : nullptr, Jg ? &jg : nullptr);
  if (Ji) *Ji = toCv(ji);
  if (Jj) *Jj = toCv(jj);
  if (Jg) *Jg = toCv(jg);
  Vec9d out;
  for (int k = 0; k < 9; k++) out[k] = r[k];
  return out;
}

// ---- State propagation ----------------------------------------------------------------------

bool propagate(const ImuState& in, const std::vector<ImuSample>& samples, double tEnd,
               const ImuConfig& cfg, const cv::Vec3d& gw, ImuState* out, const Matx15d* covIn,
               Matx15d* covOut) {
  ImuPreintegration pre;
  if (!pre.integrate(samples, in.t, tEnd, cfg, in.bg, in.ba)) return false;
  const double dt = pre.dt();
  const Mat3 Ri = toE(in.R), dR = toE(pre.dR());
  const Vec3 g = toE(gw), vi = toE(in.v), dV = toE(pre.dV()), dP = toE(pre.dP());
  ImuState o = in;
  o.t = tEnd;
  o.R = toCv(Mat3(imu_math::normalizeRotation(Ri * dR)));
  o.v = toCv(Vec3(vi + g * dt + Ri * dV));
  o.p = toCv(Vec3(toE(in.p) + vi * dt + 0.5 * dt * dt * g + Ri * dP));

  if (covIn && covOut) {
    // x_j as a function of x_i (15) and the preintegration noise [phi, v, p] (9).
    typedef Eigen::Matrix<double, 15, 15> M15;
    M15 F = M15::Identity();
    F.block<3, 3>(0, 0) = dR.transpose();
    F.block<3, 3>(0, 9) = toE(pre.JRg());
    F.block<3, 3>(3, 0) = -Ri * skew(dP);
    F.block<3, 3>(3, 6) = Mat3::Identity() * dt;
    F.block<3, 3>(3, 9) = Ri * toE(pre.JPg());
    F.block<3, 3>(3, 12) = Ri * toE(pre.JPa());
    F.block<3, 3>(6, 0) = -Ri * skew(dV);
    F.block<3, 3>(6, 9) = Ri * toE(pre.JVg());
    F.block<3, 3>(6, 12) = Ri * toE(pre.JVa());
    Eigen::Matrix<double, 15, 9> G = Eigen::Matrix<double, 15, 9>::Zero();
    G.block<3, 3>(0, 0) = Mat3::Identity();
    G.block<3, 3>(6, 3) = Ri;  // velocity noise -> v
    G.block<3, 3>(3, 6) = Ri;  // position noise -> p
    M15 C = F * toE(*covIn) * F.transpose() + G * toE(pre.cov()) * G.transpose();
    C.block<3, 3>(9, 9) += Mat3::Identity() * (cfg.gyroBiasWalk * cfg.gyroBiasWalk * dt);
    C.block<3, 3>(12, 12) += Mat3::Identity() * (cfg.accelBiasWalk * cfg.accelBiasWalk * dt);
    *covOut = toCv(M15(0.5 * (C + C.transpose())));
  }
  *out = o;
  return true;
}

}  // namespace sfm
