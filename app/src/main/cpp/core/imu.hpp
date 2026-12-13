// IMU measurement handling for visual-inertial odometry: sample buffering, on-manifold
// preintegration between keyframes (Forster et al., "On-Manifold Preintegration for Real-Time
// Visual-Inertial Odometry", T-RO 2017) and state propagation for per-frame prediction.
//
// Conventions are those of scanner.hpp (ImuConfig) without exception:
//  - Body = IMU frame. Gyro: w_meas = w_body + bg + n. Accel (specific force):
//        a_meas = R_wb^T * (a_world - g_world) + ba + n,   g_world points down, |g| = 9.81.
//  - World = whatever frame the camera poses are in. Before initialisation that is the visual
//    world (first keyframe's camera frame, arbitrary scale); after vi_init it is the same frame
//    with metric scale, and gravity is a vector g_world in it (not necessarily -z).
//  - R_cam_imu (R_cb) maps body vectors to camera vectors; p_cam_imu (p_cb) is the IMU origin in
//    camera coordinates. So X_cam = R_cb * X_body + p_cb.
//  - Camera poses are sfm::Pose, world-to-camera: X_cam = R_cw * X_world + t_cw.
//  - Body state: R_wb (body-to-world), p_wb (IMU origin in world), v_wb (IMU velocity in world).
//    Conversion (see cameraPoseFromBody / bodyFromCameraPose):
//        R_cw = R_cb * R_wb^T,        t_cw = p_cb - R_cw * p_wb
//        R_wb = R_cw^T * R_cb,        p_wb = R_cw^T * (p_cb - t_cw)
//  - Time offset td: t_imu = t_camera + td. A keyframe at camera time t sits at IMU time t + td,
//    so preintegrate between keyframes over [t_i + td, t_j + td].
//
// Error-state ordering used by every Jacobian and covariance here and in vi_ba.hpp (15 values):
//    [ dtheta (0-2), dp (3-5), dv (6-8), dbg (9-11), dba (12-14) ]
// with R_wb <- R_wb * Exp(dtheta) (perturbation on the right, in body axes), p <- p + dp and
// v <- v + dv in world axes, biases additive. Preintegration residuals and their 9x9 covariance
// are ordered [ rotation (0-2), velocity (3-5), position (6-8) ].
#pragma once

#include <deque>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "scanner.hpp"  // ImuConfig
#include "types.hpp"

namespace sfm {

typedef cv::Vec<double, 9> Vec9d;
typedef cv::Matx<double, 9, 9> Matx99d;
typedef cv::Matx<double, 9, 15> Matx9x15d;
typedef cv::Matx<double, 9, 3> Matx93d;
typedef cv::Matx<double, 15, 15> Matx15d;

// One paired gyro + accel measurement at time t (IMU clock, seconds).
struct ImuSample {
  double t = 0;
  cv::Vec3d gyro = cv::Vec3d(0, 0, 0);   // rad/s, body axes
  cv::Vec3d accel = cv::Vec3d(0, 0, 0);  // m/s^2 specific force, body axes
};

// A camera pose with its camera timestamp.
struct TimedPose {
  double t = 0;
  Pose pose;
};

// Collects the two Android sensor streams (which tick at different times and rates) and pairs
// them: each gyro sample gets the accelerometer linearly interpolated to its timestamp. Not
// thread-safe; Scanner::addGyro/addAccel may be called from any thread, so the caller guards
// it with a mutex (or feeds it from a queue on the tracking thread).
class ImuBuffer {
 public:
  // Samples must come in increasing time per sensor; a sample not newer than the previous one
  // of the same sensor is dropped.
  void addGyro(double t, const cv::Vec3d& w);
  void addAccel(double t, const cv::Vec3d& a);

  // Paired samples covering [t0, t1]: from the last gyro sample at or before t0 to the first at
  // or after t1, as far as they exist and can be paired. A gyro sample is paired when accel
  // samples bracket it, or when the nearest accel sample is within `maxAccelHold` seconds (then
  // that one is held). Returns what is available; ImuPreintegration::integrate decides whether
  // that covers the interval.
  std::vector<ImuSample> samples(double t0, double t1, double maxAccelHold = 0.02) const;

  // Time of the newest gyro sample that can be paired now (-1 if none).
  double latestTime(double maxAccelHold = 0.02) const;
  // Forget samples older than t (keeps one sample at or before t, for interpolation).
  void dropBefore(double t);
  bool empty() const { return gyro_.empty(); }
  size_t sampleCount() const { return gyro_.size() + accel_.size(); }

 private:
  bool accelAt(double t, double maxHold, cv::Vec3d* a) const;
  std::deque<std::pair<double, cv::Vec3d>> gyro_, accel_;
};

// Camera pose (world-to-camera) from a body state, and back. Exact inverses of each other.
Pose cameraPoseFromBody(const cv::Matx33d& R_wb, const cv::Vec3d& p_wb, const ImuConfig& cfg);
void bodyFromCameraPose(const Pose& T_cw, const ImuConfig& cfg, cv::Matx33d* R_wb,
                        cv::Vec3d* p_wb);

// Navigation state of the IMU body at time t (IMU clock).
struct ImuState {
  double t = 0;
  cv::Matx33d R = cv::Matx33d::eye();  // R_wb
  cv::Vec3d p = cv::Vec3d(0, 0, 0);    // p_wb, IMU origin in world
  cv::Vec3d v = cv::Vec3d(0, 0, 0);    // IMU velocity in world
  cv::Vec3d bg = cv::Vec3d(0, 0, 0);   // gyro bias, rad/s
  cv::Vec3d ba = cv::Vec3d(0, 0, 0);   // accel bias, m/s^2
};

// Preintegrated IMU measurements between two times t0 < t1 (normally two keyframes):
//    dR = prod Exp((w - bg) dt),  dv = sum dR_k (a - ba) dt,  dp = sum (dv_k dt + dR_k (a-ba) dt^2/2)
// computed with a second-order scheme (gyro averaged over each sample interval, specific force
// taken as linear over it in the rotating frame), so a smooth trajectory sampled at 200 Hz
// integrates to a few hundredths of a millimetre over a keyframe interval. They are independent of the start state, which is what
// makes them reusable while the optimiser moves the keyframes.
//
// Bias handling: the deltas are computed at a linearisation bias (bg0, ba0). For a nearby bias
// the corrected deltas are first order:
//    dR(bg) = dR * Exp(JRg (bg - bg0)),  dv(bg, ba) = dv + Jvg (bg - bg0) + Jva (ba - ba0),  same for p.
// The Jacobians are exact derivatives of the discrete integration. When the bias estimate moves
// far from (bg0, ba0) (needsRepropagation), call repropagate(): the samples are kept for that.
//
// Covariance: 9x9 over [rotation, velocity, position], from white measurement noise with the
// ImuConfig densities (discrete variance density^2 / dt per sample interval). Bias random walk
// is NOT included; vi_ba models it as a separate factor between consecutive keyframes' biases.
class ImuPreintegration {
 public:
  ImuPreintegration() = default;

  // Integrates `samples` (sorted by time; ImuBuffer::samples output) over [t0, t1], IMU clock.
  // The ends normally fall between samples: the measurement there is linearly interpolated.
  // Sample spacing may be irregular. If the samples stop short of an end by at most `maxHold`
  // seconds, the nearest sample is held; further than that, or a gap between samples longer
  // than `maxGap`, and integration fails (returns false, valid() false).
  bool integrate(const std::vector<ImuSample>& samples, double t0, double t1,
                 const ImuConfig& cfg, const cv::Vec3d& bg, const cv::Vec3d& ba,
                 double maxHold = 0.025, double maxGap = 0.1);

  // Re-integrates the stored samples about a new linearisation bias.
  void repropagate(const cv::Vec3d& bg, const cv::Vec3d& ba);
  // True if (bg, ba) is far enough from the linearisation bias that the first-order correction
  // should not be trusted (thresholds as in VINS-Mono; at 0.3 s intervals the first-order error
  // at these offsets is far below the noise, see the bias-correction test).
  bool needsRepropagation(const cv::Vec3d& bg, const cv::Vec3d& ba, double gyroTol = 0.01,
                          double accelTol = 0.1) const;

  bool valid() const { return valid_; }
  double t0() const { return t0_; }
  double t1() const { return t1_; }
  double dt() const { return t1_ - t0_; }
  const cv::Vec3d& linBg() const { return bg_; }
  const cv::Vec3d& linBa() const { return ba_; }
  const std::vector<ImuSample>& storedSamples() const { return samples_; }

  // Deltas at the linearisation bias, their bias Jacobians and covariance.
  const cv::Matx33d& dR() const { return dR_; }
  const cv::Vec3d& dV() const { return dV_; }
  const cv::Vec3d& dP() const { return dP_; }
  const cv::Matx33d& JRg() const { return JRg_; }
  const cv::Matx33d& JVg() const { return JVg_; }
  const cv::Matx33d& JVa() const { return JVa_; }
  const cv::Matx33d& JPg() const { return JPg_; }
  const cv::Matx33d& JPa() const { return JPa_; }
  const Matx99d& cov() const { return cov_; }

  // First-order bias-corrected deltas.
  cv::Matx33d deltaR(const cv::Vec3d& bg) const;
  cv::Vec3d deltaV(const cv::Vec3d& bg, const cv::Vec3d& ba) const;
  cv::Vec3d deltaP(const cv::Vec3d& bg, const cv::Vec3d& ba) const;

  // Residual between body states i (at t0, its biases are used) and j (at t1):
  //    r_R = Log(dR(bg_i)^T R_i^T R_j)
  //    r_v = R_i^T (v_j - v_i - g dt) - dv(bg_i, ba_i)
  //    r_p = R_i^T (p_j - p_i - v_i dt - g dt^2/2) - dp(bg_i, ba_i)
  // with analytic Jacobians w.r.t. the 15-dim error states of i and j and w.r.t. g (world).
  // The `t` members of the states are ignored. Weight with cov().inv().
  Vec9d residual(const ImuState& i, const ImuState& j, const cv::Vec3d& g,
                 Matx9x15d* Ji = nullptr, Matx9x15d* Jj = nullptr, Matx93d* Jg = nullptr) const;

 private:
  void propagate();

  std::vector<ImuSample> samples_;  // ends interpolated at t0_ and t1_
  double t0_ = 0, t1_ = 0;
  double gyroNoise_ = 0, accelNoise_ = 0;
  cv::Vec3d bg_ = cv::Vec3d(0, 0, 0), ba_ = cv::Vec3d(0, 0, 0);
  cv::Matx33d dR_ = cv::Matx33d::eye();
  cv::Vec3d dV_ = cv::Vec3d(0, 0, 0), dP_ = cv::Vec3d(0, 0, 0);
  cv::Matx33d JRg_ = cv::Matx33d::zeros(), JVg_ = cv::Matx33d::zeros(),
              JVa_ = cv::Matx33d::zeros(), JPg_ = cv::Matx33d::zeros(),
              JPa_ = cv::Matx33d::zeros();
  Matx99d cov_ = Matx99d::zeros();
  bool valid_ = false;
};

// Predicts the body state at tEnd (IMU clock, >= in.t) from `in` and the samples (sorted;
// ImuBuffer::samples(in.t, tEnd)), with the state's biases held constant and gravity g (world).
// Use it for the per-frame pose prediction (convert with cameraPoseFromBody; remember tEnd =
// t_camera + td) and for coasting through visual dropouts. If covIn is given, covOut receives
// the propagated 15x15 covariance (error-state ordering above): IMU noise plus bias random walk
// plus the input uncertainty mapped through. Phone IMUs double-integrate to a few cm of
// position error within ~1 s; coast for well under a second and use covOut to decide when to
// give up. Returns false if the samples do not cover [in.t, tEnd] (see integrate()).
bool propagate(const ImuState& in, const std::vector<ImuSample>& samples, double tEnd,
               const ImuConfig& cfg, const cv::Vec3d& g, ImuState* out,
               const Matx15d* covIn = nullptr, Matx15d* covOut = nullptr);

}  // namespace sfm
