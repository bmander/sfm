// Bundle adjustment: Levenberg-Marquardt over camera poses and 3D points, Huber loss, with the
// points eliminated by a Schur complement so the linear solve is only 6 x (free cameras) wide.
#pragma once

#include <vector>

#include "types.hpp"

namespace sfm {

struct BAObs {
  int cam;
  int pt;
  cv::Point2d px;
};

struct BAProblem {
  Intrinsics K;
  std::vector<Pose> cams;
  std::vector<char> camFixed;  // 1 = pose is held constant
  std::vector<cv::Vec3d> pts;
  std::vector<BAObs> obs;
  double huber = 2.0;  // pixels
};

struct BAResult {
  double initialCost = 0, finalCost = 0;
  int iterations = 0;
};

// Optimises p.cams (where not fixed) and p.pts in place.
BAResult bundleAdjust(BAProblem& p, int maxIterations);

}  // namespace sfm
