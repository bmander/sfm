// Two-view dense stereo between posed keyframes.
#pragma once

#include <opencv2/core.hpp>

#include "types.hpp"

namespace sfm {

// Rectifies keyframe `i` against keyframe `j` (any relative orientation, as long as the baseline
// is mostly sideways), runs semi-global matching and returns a half-resolution grid of 3D points
// in camera-i coordinates: CV_32FC3, one cell per 2x2 pixels of image i, z == 0 where unknown.
//
// zNear / zFar bound the scene depth in camera i and set the disparity search range.
bool stereoDepth(const Intrinsics& K, const Pose& Pi, const Pose& Pj, const cv::Mat& grayI,
                 const cv::Mat& grayJ, double zNear, double zFar, int maxDisparities,
                 cv::Mat& xyzHalf);

}  // namespace sfm
