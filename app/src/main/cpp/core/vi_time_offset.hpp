// Camera-IMU time offset: td in t_imu = t_camera + td (scanner.hpp), estimated by aligning the
// visual rotation between frames with the integrated gyro.
//
// For a candidate td, the gyro is integrated over [t_k + td, t_k+g + td] for frame pairs
// (k, k+g) and compared with the visual relative rotation R_cb^T R_ck R_ck+g^T R_cb; a constant
// gyro bias is solved in closed form (Gauss-Newton) for each td, so bias and offset do not bias
// each other. The cost is minimised over td by a grid search and a golden-section refinement.
// Only rotations are used: no scale, no gravity, no map, so it works while the VIO is still
// Aligning and from PnP poses of ordinary frames.
//
// Why a separate estimator rather than a td state in viBundleAdjust: on Android the camera and
// IMU timestamps share a clock and td is a near-constant latency (exposure midpoint, readout,
// HAL pipeline; typically 0-30 ms, set per device and per camera mode). It is observable only
// when the rotation rate changes, and in a keyframe-only optimiser it is weakly constrained
// (VINS-Mono estimates it through per-feature image velocities, which the tracker would have to
// supply for every observation). Estimating it here from every frame of the first seconds,
// then re-running it now and then (it is cheap: a few ms for 10 s of 30 Hz frames) and
// re-integrating with the new value is simpler and at least as accurate. The integrator then
// uses td when cutting IMU intervals: keyframe/frame at camera time t <-> IMU time t + td.
//
// Rolling shutter is not modelled: rows are exposed at different times, so td comes out as the
// offset of the image centre row, which is what the per-frame pose refers to anyway.
#pragma once

#include <vector>

#include "imu.hpp"

namespace sfm {

struct TimeOffsetOptions {
  // Search td in [center - range, center + range]. Pass ImuConfig::timeOffset: on Android it
  // is set to exposure/2 + rolling-shutter skew/2 (frame timestamps are the start of exposure of
  // the first row), so the estimate is the middle row's mid-exposure. Auto-exposure moves the
  // true value by a few ms during a scan: re-run every few seconds.
  double center = 0;
  double range = 0.1;    // s
  double step = 0.002;   // s, coarse grid spacing before refinement
  int frameGap = 3;      // compare frame k with frame k + frameGap (more rotation per pair)
  double huber = 0.01;   // rad, robust threshold on the rotation residual (tracking glitches)
  double maxSigma = 0.002;  // s; `ok` requires the estimate's sigma below this
};

struct TimeOffsetResult {
  bool ok = false;        // minimum inside the range, enough pairs, sigma <= maxSigma
  double td = 0;          // s
  double sigma = 0;       // s, 1-sigma from the curvature of the cost
  cv::Vec3d bg = cv::Vec3d(0, 0, 0);  // gyro bias solved with td, rad/s
  double rmsResidual = 0; // rad, per frame pair at td
  int pairs = 0;
};

// frames: camera timestamps (camera clock) and visual camera poses (only rotations are used)
// of consecutive frames, in time order; a few seconds with some rotation (several degrees,
// changing direction) are needed. samples: gyro (accel unused) covering the frames' times
// shifted by any td in the search range.
TimeOffsetResult estimateTimeOffset(const std::vector<TimedPose>& frames,
                                    const std::vector<ImuSample>& samples,
                                    const cv::Matx33d& R_cam_imu,
                                    const TimeOffsetOptions& opt = TimeOffsetOptions());

}  // namespace sfm
