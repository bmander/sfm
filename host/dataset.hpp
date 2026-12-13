// Recorded sequences (phone datasets and EuRoC), shared by `replay`, `euroc` and `vicheck`.
// The formats are described at the top of replay.cpp.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "imusim.hpp"
#include "scanner.hpp"

struct Sequence {
  std::string name;
  sfm::Intrinsics K;
  cv::Size size;
  std::vector<double> frameT;  // seconds, camera clock
  std::vector<std::string> files;
  std::function<cv::Mat(int)> load;  // BGR, undistorted, sensor orientation
  synth::ImuStream imu;              // stamps in seconds, IMU clock
  std::vector<synth::ImuSample> gravity;  // optional reference (TYPE_GRAVITY, device axes)
  cv::Matx33d R_cam_imu = cv::Matx33d::eye();
  cv::Vec3d p_cam_imu = cv::Vec3d(0, 0, 0);
  double td = 0;
  // Lens focus (phone recordings): locked focus distance (1/m) and focal length (mm); 0 unknown.
  double focusDiopters = 0, focalLengthMm = 0;
  sfm::ImuConfig noise;  // densities, if the dataset states them
  // Ground truth (EuRoC): world-to-camera pose per frame, world z up.
  std::vector<sfm::Pose> truth;
  std::vector<char> hasTruth;
};

// Both print what they find (and why they fail). `q` must outlive q.load.
bool loadPhone(const std::string& dir, Sequence& q);
bool loadEuroc(std::string dir, bool rawAxes, Sequence& q);
