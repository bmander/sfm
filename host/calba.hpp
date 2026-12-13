// Visual-only self-calibration: a bundle adjustment of a finished scan's sparse map (keyframe
// poses, points and their keyframe observations, Scanner::mapObservations) with the focal
// length free, optionally a radial term too, and the principal point held. It uses no IMU, so
// it is an independent check of the intrinsics against the visual-inertial evidence (lever arm,
// refinement chi2), which can be biased: a longer focal length shrinks every visual motion.
//
// Model: x = X/Z, y = Y/Z, r2 = x^2 + y^2, u = s fx0 x (1 + k1 r2) + cx, v = s fy0 y (1 + k1 r2) + cy,
// with s (focal scale against the given K) and k1 shared by every keyframe. Gauge: the first
// keyframe is fixed and the distance from it to the last keyframe is held (the map's scale is
// arbitrary to vision). Huber loss; the sigmas are from the Gauss-Newton covariance with the
// residual variance estimated from the fit, so they are formal: compare the split halves.
#pragma once

#include <string>
#include <vector>

#include "scanner.hpp"

namespace calba {

struct Result {
  bool ok = false;
  double scale = 1, scaleSigma = 0;  // focal scale against the K given
  double k1 = 0, k1Sigma = 0;
  double rms0 = 0, rms = 0;  // RMS reprojection error before and after, pixels (inliers)
  int cams = 0, points = 0, obs = 0, iterations = 0;
};

// keyframes: keyframePoses() order; first/last: the keyframe range to use (inclusive).
Result selfCalibrate(const sfm::Intrinsics& K0, const std::vector<sfm::Pose>& keyframes,
                     const std::vector<sfm::Scanner::MapObservation>& map, bool freeK1, int first, int last);

// The whole map, then each half of the keyframes, with s only and with s and k1; printed.
void report(const sfm::Intrinsics& K0, const sfm::Scanner& scanner, const std::string& label);

}  // namespace calba
