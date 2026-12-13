// Visual-inertial initialisation: from a few seconds of up-to-scale visual keyframe poses and
// the IMU preintegrations between them, estimate the metric scale, gravity in the visual world
// frame, the keyframes' velocities and the IMU biases, and say whether the motion excited the
// problem enough for the answer to be trusted.
//
// Method (three stages):
//  1. Keyframe orientations and gyro bias: the gyro chain fitted to the visual orientations (one
//     alignment rotation plus the bias; see chainOrientations in vi_init.cpp for why the gyro and
//     not the images supplies the orientations), or with rotationsFromGyro off, the gyro bias
//     from the visual relative rotations versus the preintegrated ones (VINS-Mono / ORB-SLAM3).
//  2. Linear alignment (VINS-Mono, Qin et al. 2018): velocities, gravity vector and scale from
//     the preintegrated velocity/position deltas, one linear least-squares solve, accel bias 0.
//     Used only as the starting point of stage 3: it ignores |g| = 9.81 and the accel bias.
//  3. Inertial-only MAP estimation (ORB-SLAM3, Campos et al. 2021): with the visual poses held
//     fixed, Gauss-Newton/LM over log-scale, gravity direction (2 DoF, |g| fixed), velocities,
//     and one gyro and one accel bias with Gaussian priors, using the full preintegration
//     covariance. Then re-integration at the new biases and a second pass.
// Why MAP rather than VINS-Mono's linear + gravity refinement alone: it weights every residual
// by its covariance, enforces |g|, handles the accel bias through a prior instead of ignoring
// it, and its Hessian gives the posterior uncertainty of scale and gravity directly. That
// uncertainty is the excitation test: hand-held scanning often has little acceleration, scale
// is then nearly unobservable, and the right reaction is to keep waiting, not to accept a scale.
//
// Trust: the marginal standard deviations of log-scale and of the gravity direction, from the
// inverse Hessian. The model includes the IMU noise (ImuConfig) and a visual pose noise
// (options below); if the fit is worse than the model predicts (chi2/dof > 1) the covariance is
// inflated by chi2/dof, so the sigmas stay honest when the noise settings are optimistic.
//
// Accel bias: estimated, but with a weak prior (accelBiasPriorSigma). Over a few seconds of gentle
// hand-held motion it is strongly correlated with gravity direction and barely observable;
// accelBiasSigma tells whether the data moved it away from the prior (sigma well below the
// prior sigma) or not. Keep refining it in viBundleAdjust with the bias random walk.
//
// Integration (what the caller does with the result):
//  - keep collecting keyframes (with poses from the visual tracker) while Aligning; call this
//    every new keyframe once there are ~2 s of them; accept only when `trusted`;
//  - then: multiply every keyframe's t (Pose::t) and every map point by `scale`; set each
//    keyframe's v / bg / ba from the result; keep the preintegrations (re-integrated in place
//    with the estimated biases); the world frame stays the first keyframe's camera frame, with
//    gravity `gravity` in it (up = -gravity / |gravity|);
//  - run viBundleAdjust with refineGravity over the window. ORB-SLAM3 repeats the
//    initialisation (now as a full VI-BA) at ~5 s and ~15 s to firm up scale; doing the same
//    with viBundleAdjust over all keyframes is worthwhile.
#pragma once

#include <string>
#include <vector>

#include "imu.hpp"

namespace sfm {

struct ViInitOptions {
  double gyroBiasPriorSigma = 0.05;   // rad/s, prior about zero
  // m/s^2, prior about zero. Wide enough for the raw turn-on bias of Android's UNCALIBRATED
  // accelerometer (0.1-0.3 m/s^2): a tighter prior pushes the bias into the gravity direction
  // (tested: 0.1 gave gravity errors up to 1.15 deg with |ba| = 0.27, still reported trusted).
  double accelBiasPriorSigma = 0.3;
  // A monocular map's scale drifts while it waits for alignment (on a gentle 65 s phone scan,
  // phone2/173050, the alignment's scale fell 40% from start to end), so one scale for a
  // 10-20 s window leaves a misfit the noise model cannot explain (chi2 50-90) and the
  // alignment never trusts itself. With scaleDriftSigma > 0 the fit allows the scale of the
  // map's displacements to change linearly over the window, exp(log s + drift * t), t from
  // the window's middle, with this prior on drift (per second; 0.005 allows 5% over a 10 s
  // window at one sigma). Off by default: with 0.005 that scan aligns (Metric at 25 s, drift
  // -1.4%/s found) but the synthetic suite's scale errors move by up to 2.4 points
  // (gentle-td15 +1.5% -> +3.9%, failing its surface threshold), EuRoC V1_01's by 4 points,
  // and the tape-measured desk (phone2/174437) is unchanged (-5.1% against -5.0%). Vio reads
  // SFM_VIO_DRIFT to set it.
  double scaleDriftSigma = 0;
  // Prior sigma (m) on the IMU's position in the camera frame about the configured p_cam_imu,
  // for estimating it in the fit; 0: held at the configured value. A wrong lever arm turns
  // every rotation into a fake translation of the camera relative to the IMU (6 cm at 30
  // degrees is 3 cm), which biases the scale on hand-held scans that mostly turn.
  double leverArmSigma = 0;
  // The same along the camera's optical axis (z), when leverArmSigma > 0: a phone is under 1 cm
  // thick, so the IMU cannot be centimetres in front of or behind the lens. Free, that component
  // fitted -0.5 to -4.4 cm on the Pixel, absorbing what looks like translation along the view
  // direction tied to rotation (see Vio::options).
  double leverArmSigmaAxial = 0.005;
  double visualRotSigma = 0.002;      // rad, noise of each keyframe's visual orientation
  double visualPosSigma = 0.002;      // m (metric), noise of each keyframe's visual position
  int minKeyframes = 6;
  double minDuration = 1.5;           // s, first to last keyframe
  double maxScaleSigma = 0.02;        // relative (sigma of log-scale) for `trusted`
  double maxGravitySigmaDeg = 1.0;    // for `trusted`
  int maxIterations = 30;
  // Keyframe orientations from the gyro chain fitted to the visual ones (stage 1 in
  // vi_init.cpp), instead of the visual orientations themselves. Only position comes from
  // vision then; visualRotSigma matters only when this is off.
  bool rotationsFromGyro = true;
  // Fill ViInitResult::linkChi2 (diagnostics; a 9 x 9 solve per keyframe pair).
  bool linkResiduals = false;
};

struct ViInitResult {
  bool solved = false;   // an estimate was produced (finite, scale > 0)
  bool trusted = false;  // solved, enough keyframes/time, and sigmas below the thresholds
  std::string reason;    // why not trusted (empty if trusted)

  double scale = 1;      // metric = scale * visual (positions, Pose::t, points), at the window's middle
  cv::Vec3d gravity = cv::Vec3d(0, 0, 0);  // in the visual world frame, m/s^2, |g| = cfg.gravity
  cv::Vec3d bg = cv::Vec3d(0, 0, 0), ba = cv::Vec3d(0, 0, 0);
  std::vector<cv::Vec3d> velocities;       // per keyframe: IMU velocity in world, metric, m/s

  // Posterior 1-sigma uncertainties (after chi2 inflation).
  double scaleSigma = 0;       // of log-scale (~ relative scale error)
  double gravitySigmaDeg = 0;  // worst direction
  double gyroBiasSigma = 0;    // rad/s, worst axis
  double accelBiasSigma = 0;   // m/s^2, worst axis
  // The same before the chi2 inflation: what the motion alone would allow if the data fitted
  // the noise model. Large: too little excitation. Small while the inflated one is large: the
  // visual and inertial data disagree (chi2PerDof says by how much).
  double scaleSigmaModel = 0, gravitySigmaModelDeg = 0;
  // Scale drift found over the window (log scale per second), and the scale at the oldest
  // keyframe (scale is at the window's middle).
  double scaleDrift = 0, scaleDriftSigma = 0, scaleStart = 1;
  cv::Vec3d leverArm, leverArmSigma;  // the IMU's position in the camera frame (m), as fitted
  double scaleSigmaNewest = 0;  // sigma of the scale extrapolated to the newest keyframe
  double scaleMid = 1, timeMid = 0;  // the scale at the window's middle (sigma: scaleSigma), and when
  // Diagnostics.
  double chi2PerDof = 0;
  // Per keyframe pair (k, k+1) at the solution: chi2 of the preintegration residual's rotation,
  // velocity and position rows, each against its own block of the covariance (3 dof each).
  std::vector<cv::Vec3d> linkChi2;
  double accelRms = 0;     // RMS of the keyframe-interval mean acceleration (gravity removed), m/s^2
  double duration = 0;     // s
  double linearScale = 0;  // stage-2 scale, and |g| it found (should be near 9.81)
  double linearGravityNorm = 0;
  // RMS angle between the visual keyframe orientations and the fitted gyro chain (degrees; only
  // with rotationsFromGyro). A few hundredths with a good camera; a degree or more means the
  // images do not rotate with the body (stabilisation, rolling shutter, poor geometry).
  double visualRotRmsDeg = 0;
  // The same for the rotation between consecutive keyframes (does not grow with the span).
  double visualRelRotRmsDeg = 0;
};

// kfs: keyframes in time order with their camera timestamps and up-to-scale visual camera poses
// (world-to-camera, any world frame). preint[k]: preintegration from kfs[k] to kfs[k+1] (size
// kfs.size() - 1), over [t_k + td, t_k+1 + td] on the IMU clock. On return the preintegrations
// have been re-integrated at the estimated biases (whether or not the result is trusted).
ViInitResult viInitialize(const std::vector<TimedPose>& kfs,
                          std::vector<ImuPreintegration>& preint, const ImuConfig& cfg,
                          const ViInitOptions& opt = ViInitOptions());

}  // namespace sfm
