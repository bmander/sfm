// Continuous-time hand-held camera motion and the rigid camera-IMU mount of a phone.
//
// World axes: z up, gravity (0, 0, -g), the scene's floor at z = 0 with the object at the origin.
// Every trajectory is a smooth function of time (C3 or better everywhere, analytic between
// a few blend points), so the IMU can be synthesised from its exact derivatives.
#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "types.hpp"

namespace synth {

enum class Profile {
  Legacy,       // the original frame-indexed orbit, as a function of time (no hand excitation)
  Gentle,       // slow 150-degree orbit at about 0.75 m
  Energetic,    // fast 220-degree orbit, 0.45-0.75 m, varying height and speed, more roll
  Walk,         // walking 300 degrees round at about 1.15 m, step bob, four quick wrist turns
  RotateFirst,  // two seconds of panning on the spot (nearly pure rotation), then the orbit
  StillStart,   // held still for 1.5 s, then eases into the gentle orbit
};
const char* profileName(Profile p);
bool parseProfile(const std::string& s, Profile& p);
double defaultExcitation(Profile p);

struct MotionParams {
  Profile profile = Profile::Gentle;
  // RMS translational acceleration (m/s^2) of the hand motion added on top of the profile's path:
  // sway and tremor from 0.25 to 2.6 Hz, plus angular sway that grows with it. Negative: the
  // profile's default. Scale is only observable through acceleration, so this is the knob.
  double excitation = -1;
  bool portrait = true;   // phone upright: image x points down (Android back camera, 90 degrees)
  double duration = 10;   // seconds; the motion is defined, and smooth, outside [0, duration] too
  double sweepDeg = -1;   // how far round the object the path goes; negative: the profile's own
  unsigned seed = 1;      // phases of the hand motion
  // A pause (holdAt >= 0): from holdAt the whole motion, hand tremor included, eases to a
  // standstill over 1 s, stays frozen until holdAt + holdFor, then eases back over 1 s and goes
  // on where it stopped. duration counts the pause: the path itself takes duration - holdFor.
  double holdAt = -1, holdFor = 0;
};

class Trajectory {
 public:
  explicit Trajectory(const MotionParams& p);
  // Camera at time t (seconds from the start of the recording): R_wc takes camera axes to world
  // axes, C is the optical centre.
  void camera(double t, cv::Matx33d& R_wc, cv::Vec3d& C) const;
  sfm::Pose pose(double t) const;  // world-to-camera, as the scanner reports it
  const MotionParams& params() const { return p_; }
  double excitation() const { return exc_; }

 private:
  struct Wave {
    double amp, freq, phase;
  };
  MotionParams p_;
  double exc_;
  std::vector<Wave> hand_[3], sway_[3];
  cv::Vec3d handAt(double s) const;
  cv::Vec3d swayAt(double s) const;
};

// Rigid camera-IMU mount, in the conventions of scanner.hpp: v_cam = R_cam_imu * v_body, and
// p_cam_imu is the IMU origin in camera coordinates.
struct Rig {
  cv::Matx33d R_cam_imu;
  cv::Vec3d p_cam_imu;
  // Android back camera with sensor orientation 90 (image x along device -y, image y along
  // device -x, optical axis along device -z), IMU about 5 cm below and 2 cm beside the lens.
  static Rig androidBack();
};

// State of the IMU ("body") frame at time t, from exact derivatives of the trajectory.
struct BodyState {
  cv::Matx33d R_wb;  // body axes to world axes
  cv::Vec3d p, v, a;  // origin position, velocity, acceleration in world axes
  cv::Vec3d w;        // angular velocity in body axes
};
void bodyPose(const Trajectory& tr, const Rig& rig, double t, cv::Matx33d& R_wb, cv::Vec3d& p);
BodyState bodyState(const Trajectory& tr, const Rig& rig, double t);

// Small helpers shared by the harness.
cv::Matx33d expSO3(const cv::Vec3d& w);
cv::Vec3d logSO3(const cv::Matx33d& R);
double angleDeg(const cv::Matx33d& R);  // rotation angle of R
cv::Matx33d orthonormalize(const cv::Matx33d& M);

}  // namespace synth
