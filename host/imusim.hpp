// Gyroscope and accelerometer synthesis from a Trajectory, exactly per the measurement model in
// scanner.hpp, a strapdown integrator for the self-check, and the delivery of samples to the
// scanner in arrival order.
#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "trajectory.hpp"

namespace sfm {
class Scanner;
}

namespace synth {

struct ImuSample {
  double t;  // seconds, IMU clock
  cv::Vec3d v;
};

struct ImuNoise {
  double gyroNoise = 0, accelNoise = 0;          // white noise density, rad/s/sqrt(Hz), m/s^2/sqrt(Hz)
  double gyroBiasWalk = 0, accelBiasWalk = 0;    // bias random walk, rad/s^2/sqrt(Hz), m/s^3/sqrt(Hz)
  double gyroBias = 0, accelBias = 0;            // per-axis standard deviation of the initial bias
  static ImuNoise none() { return ImuNoise(); }
  // The densities are ImuConfig's defaults; biases are what is left after Android's calibration.
  static ImuNoise phone() { return {1.7e-4, 2.0e-3, 2.0e-5, 3.0e-4, 2.0e-3, 0.05}; }
  static ImuNoise poor() { return {5.0e-4, 6.0e-3, 6.0e-5, 1.0e-3, 8.0e-3, 0.15}; }
};
bool parseNoise(const std::string& s, ImuNoise& n);

struct ImuSimParams {
  double gyroRate = 200, accelRate = 200;  // Hz, on the IMU clock
  double gyroPhase = 0, accelPhase = 0;    // seconds after the start that each sensor first ticks
  double timeOffset = 0;                   // td: t_imu = t_camera + td
  double gravity = 9.81;
  ImuNoise noise;
  unsigned seed = 1;
};

struct ImuStream {
  std::vector<ImuSample> gyro, accel;
  std::vector<cv::Vec3d> gyroBias, accelBias;  // the true bias in each sample
};

// The measurement model of scanner.hpp without noise or bias: a_meas = R_wb^T (a_world - g_world),
// g_world = (0, 0, -gravity); w_meas = w_body.
cv::Vec3d specificForce(const BodyState& b, double gravity);

// Samples covering camera times [t0, t1] (trajectory time; the IMU stamps are t + td).
ImuStream simulateImu(const Trajectory& tr, const Rig& rig, const ImuSimParams& p, double t0,
                      double t1);

// Strapdown integration (quaternion RK4, inputs interpolated with cubic Lagrange) from a known
// state at camera time t0 to camera time t, written from the measurement model alone. `biasG` and
// `biasA` are subtracted from the samples. Returns false if the samples do not cover the span.
struct NavState {
  cv::Matx33d R_wb;
  cv::Vec3d p, v;
};
bool integrateImu(const ImuStream& s, double td, double gravity, const cv::Vec3d& biasG,
                  const cv::Vec3d& biasA, double t0, const NavState& x0, const std::vector<double>& times,
                  std::vector<NavState>& out);

// Interpolated sample of one stream at IMU time t (cubic Lagrange on the four nearest samples).
bool interpolate(const std::vector<ImuSample>& s, double t, cv::Vec3d& v);

// Hands IMU samples to the scanner in the order they would arrive on a phone. Without jitter a
// sample arrives at the instant it measures; with jitter, samples come in bursts of 1-6, a few
// milliseconds late, with an occasional 40-80 ms stall, and each frame arrives 10 ms after its
// exposure. Per-sensor order is always kept.
class ImuFeeder {
 public:
  ImuFeeder(const ImuStream& s, double td, bool jitter, unsigned seed);
  // Delivers everything that has arrived by camera time t (the frame's own arrival is added).
  void deliverUntil(double tFrame, sfm::Scanner& sc);
  int late() const { return late_; }  // samples that arrived after a frame they precede
  int delivered() const { return (int)next_; }

 private:
  struct Event {
    double arrive, measured;  // camera clock
    bool gyro;
    ImuSample s;
  };
  std::vector<Event> ev_;
  size_t next_ = 0;
  bool jitter_;
  int late_ = 0;
  std::vector<double> frames_;
};

}  // namespace synth
