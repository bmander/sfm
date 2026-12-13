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
  std::function<cv::Mat(int)> load;  // BGR, sensor orientation; distorted by `distortion` if set
  // Lens distortion of the frames about K (OpenCV k1 k2 p1 p2 k3), all zero for pinhole frames.
  // Phone recordings with frame_geometry raw carry it as distortion_opencv; the scanner then
  // undistorts each frame at input (Config::distortion).
  double distortion[5] = {0, 0, 0, 0, 0};
  std::string frameGeometry;  // calib.txt frame_geometry: corrected, raw, unknown, or empty
  std::string intrinsicsSource;  // where K came from (printed; see loadPhone)
  synth::ImuStream imu;              // stamps in seconds, IMU clock
  std::vector<synth::ImuSample> gravity;  // optional reference (TYPE_GRAVITY, device axes)
  cv::Matx33d R_cam_imu = cv::Matx33d::eye();
  cv::Vec3d p_cam_imu = cv::Vec3d(0, 0, 0);
  double td = 0;
  // Lens focus (phone recordings): locked focus distance (1/m) and focal length (mm); 0 unknown.
  double focusDiopters = 0, focalLengthMm = 0;
  double readoutS = 0;  // rolling-shutter skew (frame_meta.csv rolling_shutter_skew_ns, median); 0: global / unknown
  sfm::ImuConfig noise;  // densities, if the dataset states them
  // Ground truth (EuRoC): world-to-camera pose per frame, world z up.
  std::vector<sfm::Pose> truth;
  std::vector<char> hasTruth;
  // Gravity and accelerometer-bias reference (EuRoC): the up direction in camera axes per frame
  // (zero where there is none) and the mean accelerometer bias in body (phone) axes, from a
  // recomputed ground truth (.deps/datasets/openvins_gt/SEQUENCE.csv, OpenVINS's vicon2gt; it
  // replaces EuRoC's own orientation and b_a for these two scores, positions stay EuRoC's).
  std::string refName;
  std::vector<cv::Vec3d> refUpCam;
  cv::Vec3d refBa = cv::Vec3d(0, 0, 0), truthBa = cv::Vec3d(0, 0, 0);  // reference / EuRoC's own
  bool hasRefBa = false, hasTruthBa = false;
};

// Both print what they find (and why they fail). `q` must outlive q.load.
bool loadPhone(const std::string& dir, Sequence& q);
bool loadEuroc(std::string dir, bool rawAxes, Sequence& q);
