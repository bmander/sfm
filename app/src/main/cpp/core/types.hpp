// Shared geometry types for the SfM core. Platform independent: OpenCV only.
#pragma once

#include <opencv2/core.hpp>

namespace sfm {

// Pinhole camera, no distortion. Pixel centres sit on integer coordinates.
struct Intrinsics {
  double fx = 0, fy = 0, cx = 0, cy = 0;
  cv::Matx33d K() const { return cv::Matx33d(fx, 0, cx, 0, fy, cy, 0, 0, 1); }
};

// World-to-camera transform: Xc = R * Xw + t. Camera axes are x right, y down, z forward in the
// sensor image.
struct Pose {
  cv::Matx33d R = cv::Matx33d::eye();
  cv::Vec3d t = cv::Vec3d(0, 0, 0);
  cv::Vec3d center() const { return -(R.t() * t); }
  cv::Vec3d apply(const cv::Vec3d& X) const { return R * X + t; }
};

inline bool project(const Intrinsics& K, const Pose& P, const cv::Vec3d& X, cv::Point2d& uv,
                    double* depth = nullptr) {
  cv::Vec3d c = P.apply(X);
  if (depth) *depth = c[2];
  if (c[2] < 1e-9) return false;
  uv.x = K.fx * c[0] / c[2] + K.cx;
  uv.y = K.fy * c[1] / c[2] + K.cy;
  return true;
}

}  // namespace sfm
