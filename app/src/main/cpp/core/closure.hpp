// Stop-time loop closure. Inputs are in the final mapper's metric world. No changes to the
// scanner until the independent image tracks and the original map both pass their checks.
#pragma once

#include "mapper.hpp"

namespace sfm {

struct ClosureView {
  TimedPose camera;
  const std::vector<uchar>* jpeg = nullptr;  // straightened keyframe, at K's resolution
};

struct ClosureResult {
  int windows = 0, pairs = 0, tracks = 0, held = 0;
  double before = 0, after = 0;  // median held-out reprojection errors in tracker pixels
  std::vector<Sim3> delta;       // one per keyframe, empty on refusal
};

// frames: vision poses at video rate, in time order. imu: paired raw samples on the IMU clock.
ClosureResult solveClosure(const Intrinsics& K, const std::vector<ClosureView>& views,
                           const std::vector<TimedPose>& frames, const std::vector<ImuSample>& imu,
                           const cv::Matx33d& Rcb, double td);

}  // namespace sfm
