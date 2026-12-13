// Evaluation helpers shared by the synthetic runs and the dataset replays.
#pragma once

#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "imusim.hpp"
#include "scanner.hpp"

namespace eval {

struct Similarity {
  double s = 1;
  cv::Matx33d R = cv::Matx33d::eye();
  cv::Vec3d t = cv::Vec3d(0, 0, 0);
  cv::Vec3d apply(const cv::Vec3d& x) const { return s * (R * x) + t; }
};

// Least-squares transform taking `from` onto `to` (Umeyama); rigid (s = 1) unless `withScale`.
Similarity align(const std::vector<cv::Vec3d>& from, const std::vector<cv::Vec3d>& to, bool withScale);

double pct(std::vector<double> v, double q);
double rms(const std::vector<double>& v);

// The live camera pose, read back from the frustum the scanner draws in Snapshot::lines. The
// contract has no per-frame pose output; this is the only way to see the pose between keyframes.
bool livePose(const sfm::Snapshot& snap, sfm::Pose& pose);

// Rotation between consecutive keyframes from the gyro against the visual estimate: checks the
// extrinsic rotation and the time offset of a dataset without any ground truth.
struct RotCheck {
  int pairs = 0;
  cv::Vec3d gyroBias = cv::Vec3d(0, 0, 0);  // fitted constant gyro bias, rad/s (removed below)
  double rawMedianDeg = 0;             // before removing it
  double medianDeg = 0, p90Deg = 0;    // with the given R_cam_imu and td
  double meanRotDeg = 0;               // typical rotation between the keyframes compared
  double bestTd = 0, bestTdDeg = 0;    // the td that fits best, and the median error there
  double extrinsicDeg = -1;            // R_cam_imu fitted from the rotations vs the given one
  bool extrinsicWeak = true;           // too little rotation about a second axis to fit it
};
RotCheck gyroVsVisual(const std::vector<std::pair<double, sfm::Pose>>& kfs,
                      const std::vector<synth::ImuSample>& gyro, const cv::Matx33d& R_cam_imu, double td);

// Gravity-up direction error (degrees) between the scanner's model "up" seen from each keyframe
// and the true up in that camera's axes: needs no alignment.
double upErrorDeg(const cv::Vec3d& upModel, const std::vector<sfm::Pose>& est, const std::vector<cv::Vec3d>& upCam);

// Metric evaluation of keyframes (centres `est` against `gt`): scale error from the similarity
// fit, trajectory error after a rigid fit (no scale), and the gravity direction error.
struct MetricEval {
  double scaleErrPct = 0;      // estimated / true - 1
  double ateRmseMm = 0, ateMaxMm = 0;
  double gravDeg = -1;
  Similarity rigid;            // model to world, s = 1
};
MetricEval evalMetric(const std::vector<cv::Vec3d>& est, const std::vector<cv::Vec3d>& gt,
                      const std::vector<sfm::Pose>& estPoses, const cv::Vec3d& upModel,
                      const std::vector<cv::Vec3d>& upCam);

// Splats the cloud (mapped through S) as seen from `pose`.
cv::Mat splat(const std::vector<sfm::Vertex>& pts, const Similarity& S, const sfm::Intrinsics& K,
              cv::Size size, const sfm::Pose& pose);

// Orthographic top and side views of the cloud and keyframe path, for data without ground truth:
// writes PREFIX_top.png and PREFIX_side.png.
void orthoViews(const sfm::Snapshot& snap, const std::vector<cv::Vec3d>& path, const std::string& prefix);

// TUM format: time tx ty tz qx qy qz qw, camera-to-world.
bool writeTum(const std::string& path, const std::vector<std::pair<double, sfm::Pose>>& poses);

}  // namespace eval
