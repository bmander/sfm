// viBundleAdjust (vi_ba.hpp) with a sparse reduced camera system: the same factors, Huber
// weighting, Levenberg-Marquardt damping and acceptance, step for step, but the camera-side
// system is kept as blocks (6 x 6 pose-pose blocks from the Schur complement of the points, the
// inertial blocks between neighbours) and factorised with Eigen's SimplicialLLT under an AMD
// ordering (MPL2, so EIGEN_MPL2_ONLY holds). vi_ba.cpp's dense n x n system is fine for the
// sliding window (n ~ 140) and impossible for a whole map (n = 15 per keyframe: 15,000 at 1000
// keyframes is 1.8 GB per matrix and ~1e12 flops per factorisation).
//
// Not used by the scanner yet (S0 of the streaming whole-scene design measures it; S4a's mapper
// is to adopt it). The app's build does not compile it.
#pragma once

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

// Optional free lever arm (host diagnostics only): p.imu.p_cam_imu becomes one more unknown,
// a 3-vector for the whole problem with a Gaussian prior (camera axes, metres); on return
// p.imu.p_cam_imu holds the estimate and `sigma` its marginal standard deviations (from the
// last, slightly damped, factorisation; in the units the pixel sigma implies).
struct ViLeverArm {
  cv::Vec3d priorMean = cv::Vec3d(0, 0, 0), priorSigma = cv::Vec3d(0.05, 0.05, 0.005);
  cv::Vec3d sigma = cv::Vec3d(-1, -1, -1);  // out
};

ViBAResult viBundleAdjustSparse(ViBAProblem& p, int maxIterations, const ViRollingShutter* rs = nullptr,
                                ViLeverArm* lever = nullptr);

// Reprojection residual (predicted minus observed, pixels) of every observation of p at its
// current state, through the rolling-shutter model when given; NaN where the point is behind
// the camera. For diagnostics (sfm_vitime --residuals).
std::vector<cv::Vec2d> viReprojResiduals(const ViBAProblem& p, const ViRollingShutter* rs = nullptr);

}  // namespace sfm
