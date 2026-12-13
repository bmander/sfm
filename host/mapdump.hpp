// Host map dump (S0 of the streaming whole-scene design): the scanner's final map with
// everything needed to rebuild a full visual-inertial bundle adjustment over it offline, plus
// the raw IMU the run was fed.
//
// Written by the replay, euroc and synthetic runs when SFM_DUMPMAP=PATH is set (a "{name}" in
// PATH is replaced by the scenario's name); read by `sfm_host mapstats` and `sfm_vitime`.
//
// Text format, one record per line:
//   sfm-mapdump 1
//   name NAME...
//   camera W H fx fy cx cy
//   imu R_cam_imu(9, row-major) p_cam_imu(3) gyroNoise accelNoise gyroBiasWalk accelBiasWalk gravity
//                                    (p_cam_imu: the lever arm the scanner adopted, if it fitted one)
//   ba huberPx pixelSigma            the scanner's settings at this image size
//   td TD                            final time offset (t_imu = t_cam + td)
//   metric 0|1
//   window_gravity gx gy gz          the VI-BA window's last gravity (zero until Metric)
//   counts sparse_shown dense        the final snapshot's sparse (shown) and dense counts
//   up x y z                         the snapshot's up direction in the map (optional; what the
//                                    harness's gravity error is measured against)
//   kf i frame t R(9) t(3) v(3) bg(3) ba(3) hasState link linkT0 linkT1
//                                    pose world-to-camera; link 0 none, 1 pending, 2 valid,
//                                    3 broken, its span on the IMU clock when valid
//   truth i R(9) t(3)                optional, the true world-to-camera pose of keyframe i
//   pt x y z n (kf u v) x n          map points with 2+ observations (Scanner::mapObservations)
//   g t x y z                        gyro samples, scanner clock (rad/s, body axes)
//   a t x y z                        accel samples (m/s^2)
//   end
#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "types.hpp"

namespace mapdump {

struct Keyframe {
  int frame = -1;
  double t = -1;
  sfm::Pose pose;
  cv::Vec3d v = cv::Vec3d(0, 0, 0), bg = cv::Vec3d(0, 0, 0), ba = cv::Vec3d(0, 0, 0);
  bool hasState = false;
  int link = 0;  // 0 none, 1 pending, 2 valid, 3 broken
  double linkT0 = 0, linkT1 = 0;
  bool hasTruth = false;
  sfm::Pose truth;
};

struct Point {
  cv::Vec3d X;
  std::vector<int> kf;
  std::vector<cv::Point2f> px;
};

struct Sample {
  double t;
  cv::Vec3d v;
};

struct Dump {
  std::string name;
  int width = 0, height = 0;
  sfm::Intrinsics K;
  cv::Matx33d R_cam_imu = cv::Matx33d::eye();
  cv::Vec3d p_cam_imu = cv::Vec3d(0, 0, 0);
  double gyroNoise = 0, accelNoise = 0, gyroBiasWalk = 0, accelBiasWalk = 0, gravity = 9.81;
  double huberPx = 1.5, pixelSigma = 1.0;
  double td = 0;
  bool metric = false;
  cv::Vec3d windowGravity = cv::Vec3d(0, 0, 0);
  int sparseShown = -1, dense = -1;
  cv::Vec3d up = cv::Vec3d(0, 0, 0);  // zero: not recorded
  // S4a global mapper ("mapper" line, written only when it was on): passes, applied, refused,
  // rejected, the hold (unassociated revisit pairs of the last pass, 0: not held), epoch.
  bool mapperOn = false;
  int mapperPasses = 0, mapperApplied = 0, mapperRefused = 0, mapperRejected = 0, mapperHold = 0;
  long long mapEpoch = 0;
  std::vector<Keyframe> kfs;
  std::vector<Point> pts;
  std::vector<Sample> gyro, accel;
  bool legacy = false;  // read from the design study's format: no IMU, no states
};

bool load(const std::string& path, Dump& d, std::string* err = nullptr);
// The design study's dump ("x y z n (kf u v)*" per point) with its keyframe trajectory (TUM,
// camera-to-world, one row per keyframe in order).
bool loadLegacy(const std::string& mapPath, const std::string& trajPath, Dump& d, std::string* err = nullptr);
bool save(const std::string& path, const Dump& d);

}  // namespace mapdump
