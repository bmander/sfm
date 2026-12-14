// Control points: map points kept as long-lived landmarks, projected into every frame and looked
// for where they should be (the guided search of MonoSLAM, PTAM and ORB-SLAM's "track local map").
// A corner tracker alone forgets a point the moment it leaves the image, so a second look at a
// place makes a second copy of it; a control point is found again and the copy is never made.
//
// This file holds the image side, free of the scanner's state: the patch a control point is
// recognised by, its warp to the current view, and the search. The scanner (scanner.cpp, "control
// points") holds the map side: which points to look for, what the matches say about the pose, and
// how they re-enter tracking.
#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "types.hpp"

namespace sfm {

// One view of a control point: the image around it at a keyframe.
struct ControlView {
  int kf = -1;
  cv::Point2f px;  // the observation; the patch's centre pixel is its rounding
  cv::Mat patch;   // kControlPatch square, CV_8U
};
constexpr int kControlPatch = 49;  // covers a 22 px template (level 1) under a 1.5x zoom-out and any roll

// Empty when the patch would leave the image or holds too little texture to be found again.
cv::Mat controlPatch(const cv::Mat& gray, const cv::Point2f& px);

// The affine map from pixel offsets around the point in the reference view to offsets around it in
// the current one, for a surface facing the reference camera (as PTAM and SVO assume). False when
// the point is behind a camera.
bool controlWarp(const Intrinsics& K, const Pose& ref, const Pose& cur, const cv::Vec3d& X, const cv::Point2f& refPx,
                 cv::Matx22d* A);

// The same view from a reduced image of its keyframe (levels[l - 1] is 1 / 2^l of full size), for
// looking from further away than the point was seen: the patch then covers 2^l times as much, and
// A (from controlWarp) is scaled to match. Keeps `v` and `A` when full size is the right level.
ControlView controlCoarse(const ControlView& v, const std::vector<cv::Mat>& levels, cv::Matx22d* A);

struct ControlMatch {
  bool found = false;
  cv::Point2f px;      // sub-pixel position in the current image
  float score = -1;    // normalised cross-correlation there, at full resolution
  // Why not: 0 found, 1 the template is flat or leaves the stored patch, 2 nothing correlates,
  // 3 two places correlate about equally (repeated texture), 4 the sub-pixel step did not settle,
  // 5 not a corner: it correlates about as well 3 px away in some direction.
  int why = 1;
};

// Looks for `v` within `radius` pixels of `at`: normalised cross-correlation of the warped patch at
// full resolution, or for a radius over 10 px first at half resolution (gray1, half of gray0),
// then sub-pixel alignment with gain and offset free.
ControlMatch findControl(const ControlView& v, const cv::Matx22d& A, const cv::Mat& gray0, const cv::Mat& gray1,
                         const cv::Point2f& at, double radius);

// Camera pose from 3D-2D matches, from a starting pose: iteratively reweighted least squares on
// the reprojection error (Tukey's weight, scale from the residuals, at least `pixelSigma`).
// Returns the number of matches within `inlierPx` of the result; `inlier` (optional) marks them.
// With `up` (a world direction) the camera may only turn about it: its tilt stays as it is.
int refinePose(const Intrinsics& K, const std::vector<cv::Vec3d>& X, const std::vector<cv::Point2f>& px, double pixelSigma,
               double inlierPx, Pose* P, std::vector<char>* inlier = nullptr, const cv::Vec3d* up = nullptr);

}  // namespace sfm
