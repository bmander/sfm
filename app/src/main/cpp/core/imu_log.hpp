// The whole raw IMU record of a scan (S4a's global mapper; design brief s4a1 and amendment 2).
// Vio's own buffer forgets samples after about 20 s; the mapper re-preintegrates every link
// between consecutive keyframes, at the current time offset and biases, over the whole scan, so
// it keeps its own append-only copy. Pairing (a gyro sample with the accelerometer interpolated
// to its time) is ImuBuffer's, so a link integrated here over the same span, at the same
// biases and with the same hold and gap limits as Vio's matches Vio's link.
//
// Thread-safe: addGyro/addAccel from the sensor threads, reads from the tracking and mapper
// threads. About 32 bytes per raw sample (13 KB/s at 200 Hz gyro + 200 Hz accel).
#pragma once

#include <mutex>
#include <vector>

#include <opencv2/core.hpp>

#include "imu.hpp"

namespace sfm {

class ImuLog {
 public:
  void addGyro(double t, const cv::Vec3d& w);
  void addAccel(double t, const cv::Vec3d& a);

  // ImuBuffer::samples over the whole record.
  std::vector<ImuSample> samples(double t0, double t1, double maxAccelHold = 0.02) const;

  // The link between two keyframes at camera times tc0 < tc1, preintegrated at time offset td
  // (t_imu = t_cam + td) and linearisation biases (bg, ba): false (and *out invalid) if the
  // record does not cover the span within maxHold at its ends or has a gap over maxGap in it.
  bool link(double tc0, double tc1, double td, const cv::Vec3d& bg, const cv::Vec3d& ba, const ImuConfig& cfg,
            ImuPreintegration* out, double maxHold = 0.01, double maxGap = 0.05) const;

  size_t sampleCount() const;
  size_t memoryBytes() const;

 private:
  mutable std::mutex mu_;
  ImuBuffer buf_;  // never trimmed
};

}  // namespace sfm
