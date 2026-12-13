#include "imu_log.hpp"

namespace sfm {

void ImuLog::addGyro(double t, const cv::Vec3d& w) {
  std::lock_guard<std::mutex> lk(mu_);
  buf_.addGyro(t, w);
}

void ImuLog::addAccel(double t, const cv::Vec3d& a) {
  std::lock_guard<std::mutex> lk(mu_);
  buf_.addAccel(t, a);
}

std::vector<ImuSample> ImuLog::samples(double t0, double t1, double maxAccelHold) const {
  std::lock_guard<std::mutex> lk(mu_);
  return buf_.samples(t0, t1, maxAccelHold);
}

bool ImuLog::link(double tc0, double tc1, double td, const cv::Vec3d& bg, const cv::Vec3d& ba, const ImuConfig& cfg,
                  ImuPreintegration* out, double maxHold, double maxGap) const {
  const double t0 = tc0 + td, t1 = tc1 + td;
  return out->integrate(samples(t0, t1, 0.02), t0, t1, cfg, bg, ba, maxHold, maxGap);
}

size_t ImuLog::sampleCount() const {
  std::lock_guard<std::mutex> lk(mu_);
  return buf_.sampleCount();
}

size_t ImuLog::memoryBytes() const {
  return sampleCount() * sizeof(std::pair<double, cv::Vec3d>);
}

}  // namespace sfm
