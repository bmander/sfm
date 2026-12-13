// Visual-inertial bundle adjustment over a sliding window of keyframes: the inertial sibling of
// bundleAdjust() in ba.hpp, with the same Levenberg-Marquardt + Schur-complement structure.
//
// Unknowns: per keyframe the pose, IMU velocity, gyro bias and accel bias (15 values, error
// state ordered as in imu.hpp); the 3D points; optionally the gravity direction (2 values,
// magnitude fixed). Factors:
//  - reprojection, Huber-robust, with pixel noise `pixelSigma`;
//  - IMU preintegration between consecutive keyframes, weighted by its covariance;
//  - bias random walk between consecutive keyframes (ImuConfig gyroBiasWalk / accelBiasWalk);
//  - optional priors on individual keyframe states.
//
// Fixed-lag smoothing without marginalisation (as ORB-SLAM3's local inertial BA): keyframes
// before the window are passed in with poseFixed and speedBiasFixed set, which anchors the
// window to the map. Marginalisation (VINS-Mono) keeps more information but its prior goes
// stale (the linearisation point is frozen) and has to be maintained alongside the tracker's
// keyframe culling; with ~3.5 degree keyframes and a static object scene the fixed keyframes
// constrain the window well and the simpler scheme is the safer integration.
//
// Gauge: the window must be anchored. Either some keyframe pose is fixed (usual: the oldest
// keyframes of the window are fixed), or a prior is given. With refineGravity, fixing one pose
// fixes all 6 degrees of freedom of the world frame and gravity's direction is estimated in it;
// without refineGravity the world's roll/pitch are already set by `gravity`.
//
// Internally the optimiser works on body (IMU) poses; poses go in and come out as camera poses
// (sfm::Pose, world-to-camera) converted with cameraPoseFromBody / bodyFromCameraPose (imu.hpp).
#pragma once

#include <vector>

#include "ba.hpp"  // BAObs
#include "imu.hpp"
#include "types.hpp"

namespace sfm {

struct ViKeyframe {
  double t = 0;                       // camera timestamp, informational
  Pose pose;                          // camera pose, world-to-camera; in/out
  cv::Vec3d v = cv::Vec3d(0, 0, 0);   // IMU velocity in world, m/s; in/out
  cv::Vec3d bg = cv::Vec3d(0, 0, 0);  // gyro bias, rad/s; in/out
  cv::Vec3d ba = cv::Vec3d(0, 0, 0);  // accel bias, m/s^2; in/out
  bool poseFixed = false;             // pose held constant
  bool speedBiasFixed = false;        // velocity and both biases held constant
  // false: a visual-only keyframe (typically an older one that only anchors points). No IMU or
  // bias random walk factor links it to its neighbours in the list, and its velocity and biases
  // are not estimated (as if speedBiasFixed). Put such keyframes before the inertial ones.
  bool inertial = true;
};

// Gaussian prior on one keyframe's state, on the body error state [dtheta, dp, dv, dbg, dba]
// (imu.hpp) about the given mean. `information` is the inverse covariance; zero rows/columns
// leave those components free. A bias-only prior (the common case: keeps poorly excited accel
// biases near their last estimate) is made with ViPrior::biases().
struct ViPrior {
  int kf = -1;
  Pose pose;  // camera pose (converted to the body pose internally)
  cv::Vec3d v = cv::Vec3d(0, 0, 0), bg = cv::Vec3d(0, 0, 0), ba = cv::Vec3d(0, 0, 0);
  Matx15d information = Matx15d::zeros();

  static ViPrior biases(int kf, const cv::Vec3d& bg, const cv::Vec3d& ba, double sigmaG,
                        double sigmaA);
};

struct ViBAProblem {
  Intrinsics K;
  ImuConfig imu;                    // extrinsics, noise densities, bias random walk
  std::vector<ViKeyframe> kfs;      // in time order
  // imu[k] preintegrates from kfs[k] to kfs[k+1] (size kfs.size() - 1). An invalid one (e.g.
  // across a sensor gap) drops that IMU factor; the bias random walk factor stays, over the
  // keyframes' time difference. Preintegrations whose linearisation bias is far from the
  // keyframe's current bias are re-integrated in place (before and after the solve), so keep
  // them with the keyframes between calls. A keyframe with no valid IMU factor on either side
  // has nothing constraining its velocity: set its speedBiasFixed or give it a prior.
  std::vector<ImuPreintegration> preint;
  std::vector<cv::Vec3d> pts;       // world points; in/out
  std::vector<BAObs> obs;           // as in BAProblem; obs.cam indexes kfs
  cv::Vec3d gravity = cv::Vec3d(0, 0, -9.81);  // in world, in/out (magnitude kept)
  bool refineGravity = false;
  std::vector<ViPrior> priors;
  double huber = 2.0;       // pixels
  double pixelSigma = 1.0;  // reprojection noise, pixels; sets the vision/IMU balance
  // viBundleAdjustSparse only (S4a): per observation, 1 = Cauchy kernel of the same width
  // instead of Huber (a cross-visit observation, which may be a false merge). Empty: none.
  std::vector<char> obsCauchy;
};

struct ViBAResult {
  double initialCost = 0, finalCost = 0;
  double reprojCost = 0, imuCost = 0, biasCost = 0, priorCost = 0;  // final, by factor type
  int iterations = 0;
  int repropagated = 0;  // preintegrations re-integrated because the bias moved
  // Convergence state (sparse solver; diagnostics): why it stopped (1: relative decrease under
  // the stop gain, 2: no attempt decreased the cost, 3: the iteration cap), the last relative
  // decrease, and at the last linearisation the largest gradient entry (states and points) and the
  // largest entry of the last accepted step.
  int stopReason = 0;
  double lastGain = 0, gradInf = 0, stepInf = 0;
};

// Optimises p.kfs (where not fixed), p.pts and, with refineGravity, p.gravity in place.
// Costs are 0.5 * squared whitened residuals (Huber for reprojection), summed.
ViBAResult viBundleAdjust(ViBAProblem& p, int maxIterations);

}  // namespace sfm
