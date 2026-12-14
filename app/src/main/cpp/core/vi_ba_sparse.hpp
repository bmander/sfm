// viBundleAdjust (vi_ba.hpp) with a sparse reduced camera system: the same factors, Huber
// weighting, Levenberg-Marquardt damping and acceptance, step for step, but the camera-side
// system is kept as blocks (6 x 6 pose-pose blocks from the Schur complement of the points, the
// inertial blocks between neighbours); the velocities and biases are eliminated sparsely and the
// poses factorised densely (ChainDenseLLT; Eigen, MPL2, so EIGEN_MPL2_ONLY holds). vi_ba.cpp's dense n x n system is fine for the
// sliding window (n ~ 140) and impossible for a whole map (n = 15 per keyframe: 15,000 at 1000
// keyframes is 1.8 GB per matrix and ~1e12 flops per factorisation).
//
// Used by S4a's global mapper (mapper.hpp, off by default: Config::mapper); the window bundle
// adjustment keeps vi_ba.cpp.
#pragma once

#include <string>
#include <vector>

#include "vi_ba.hpp"

namespace sfm {

// Optional rolling-shutter model (host diagnostics only): observation i was taken obsDt[i]
// seconds after its keyframe's time (row-dependent readout), when the body was at
// R Exp(omega[k] dt), p + v dt (omega: body angular rate, rad/s, from the gyro; v: the
// keyframe's velocity state). Costs are exact; the Jacobians are those at the shifted pose and
// leave out d/dv (the readout shift is milliseconds), so the steps are approximate near it.
struct ViRollingShutter {
  std::vector<double> obsDt;      // per p.obs
  std::vector<cv::Vec3d> omega;   // per p.kfs
};

// Optional free calibration unknowns (host diagnostics only), one set for the whole problem,
// each with a Gaussian prior, solved jointly as a border block of the reduced system:
//  - lever arm (freeLever): p.imu.p_cam_imu (camera axes, metres); on return it holds the estimate;
//  - time offset (freeTd): a shift of every observation's time against the keyframe states
//    (seconds; the body moves by R Exp(omega dt), p + v dt, as in the rolling-shutter model, which
//    must then be given, if only for omega); the estimate is returned in `td`;
//  - focal scale (freeFocal): fx, fy times s; on return p.K holds the scaled focal lengths and
//    `focalScale` the factor.
// `td` and `focalScale` are also inputs: a later call on the same problem (whose p.K then already
// carries focalScale) resumes from them; the priors stay at td 0 and focal scale 1.
// After the last iteration the system is linearised at the solution and factorised undamped:
// `sigma` / `tdSigma` / `focalSigma` are marginal standard deviations, and `cov` the joint
// covariance of [the free unknowns in the order lever, td, focal; gravity's two tilt angles]
// (in the units the pixel sigma implies).
struct ViLeverArm {
  bool freeLever = true, freeTd = false, freeFocal = false;
  cv::Vec3d priorMean = cv::Vec3d(0, 0, 0), priorSigma = cv::Vec3d(0.05, 0.05, 0.005);
  double tdPriorSigma = 0.02, focalPriorSigma = 0.02;  // td prior mean 0 (no shift), focal 1
  cv::Vec3d sigma = cv::Vec3d(-1, -1, -1);              // out
  double td = 0, focalScale = 1;                        // in / out
  double tdSigma = -1, focalSigma = -1;                 // out
  cv::Mat cov;                                          // out, CV_64F
  std::vector<std::string> covNames;                    // out, one per row of cov
};

// The relative cost decrease below which the solve stops (1e-5). A host diagnostic
// (mapperpass --tight) lowers it to find the true minimum; nothing in the app changes it.
double& viBASparseStopGain();
ViBAResult viBundleAdjustSparse(ViBAProblem& p, int maxIterations, const ViRollingShutter* rs = nullptr,
                                ViLeverArm* lever = nullptr);

// Reprojection residual (predicted minus observed, pixels) of every observation of p at its
// current state, through the rolling-shutter model when given; NaN where the point is behind
// the camera. For diagnostics (sfm_vitime --residuals).
std::vector<cv::Vec2d> viReprojResiduals(const ViBAProblem& p, const ViRollingShutter* rs = nullptr);

}  // namespace sfm
