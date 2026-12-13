// One synthetic run: render (or load cached) frames along a Trajectory, synthesise the IMU, feed
// the scanner as a phone would, and measure the result against the truth.
#pragma once

#include <string>
#include <vector>

#include "eval.hpp"
#include "imusim.hpp"
#include "scanner.hpp"
#include "synth.hpp"
#include "trajectory.hpp"

namespace scenario {

struct Spec {
  std::string name = "run";
  synth::MotionParams motion;
  int width = 640;
  double fps = 30;
  bool dense = true;
  int blackA = -1, blackB = -1;  // frames [A, B) are blanked
  // Inertial input.
  bool imu = true;
  synth::ImuNoise noise = synth::ImuNoise::phone();
  std::string noiseName = "phone";
  double gyroRate = 200, accelRate = 200;
  double accelPhase = 0;          // accel ticks this long after the gyro
  bool jitter = false;            // bursty, late delivery
  double td = 0;                  // true offset, t_imu = t_cam + td
  double tdGuess = 0;             // what Config::imu.timeOffset is told
  double perturbDeg = 0, perturbMm = 0;  // error in the extrinsics given to the scanner
  double scaleError = 1;          // ImuConfig::testScaleError: a wrong Metric claim, planted
  // Lens distortion (OpenCV k1 k2 p1 p2 k3): the frames are distorted after rendering and the
  // scanner is told (Config::distortion), as for a phone recording with frame_geometry raw.
  double distortion[5] = {0, 0, 0, 0, 0};
  int feedUp = -1;                // FrameInput::up from the truth: 1 yes, 0 no, -1 only without IMU
  unsigned imuSeed = 1;
  // Samples measured in [imuGapA, imuGapB) (trajectory seconds) or before imuDelay are never
  // delivered, gyro and accel alike.
  double imuGapA = -1, imuGapB = -1, imuDelay = -1e9;
  synth::Rig rig = synth::Rig::androidBack();
  int frames() const { return (int)std::lround(motion.duration * fps); }
};

struct Result {
  std::string name;
  bool started = false;  // at least three keyframes
  int frames = 0, keyframes = 0, sparse = 0, dense = 0, lostFrames = 0;
  double msPerFrame = 0, worstMs = 0, wallS = 0;
  int kfFrames = 0;                      // frames that added a keyframe
  double kfMs = 0, kfWorstMs = 0;        // their mean and worst processFrame time
  double plainMs = 0, plainWorstMs = 0;  // the other frames'
  int framePoseMismatch = 0;             // framePose().frame differed from the frame just fed
  int coastingFrames = 0;                // State::Coasting, whole run
  // Visual: after the best similarity alignment of the keyframe centres.
  double simScale = 1;  // true units per model unit
  double camMedMm = -1, camMaxMm = -1, upSimDeg = -1;
  double sparseMedMm = -1, sparseP90Mm = -1, sparseRelMed = -1, sparseRelP90 = -1, sparseFar = -1;
  double denseMedMm = -1, denseP90Mm = -1, denseRelMed = -1, denseRelP90 = -1, denseFar = -1;
  std::vector<double> coverage;  // per box face: top then 4 sides, per box
  // Inertial.
  sfm::InertialState finalInertial = sfm::InertialState::Off;
  bool snapMetric = false;  // Snapshot::metric at the end: everything below is in metres
  int firstAligning = -1, firstMetric = -1, metricDrops = 0;
  double metricTime = -1;  // seconds from the first frame to the first Metric
  double scaleErrPct = 0, gravDeg = -1, ateRmseMm = -1, ateMaxMm = -1;
  double surfSparseMedMm = -1, surfDenseMedMm = -1, surfDenseP90Mm = -1;
  // Blackout.
  bool blackout = false;
  int blackFrames = 0, coastFrames = 0, lostInBlackout = 0, reacqFrames = -1;
  // Error of the camera's displacement across the blackout, from framePose() at the frame before
  // it to its last frame, compared in the orientation of the frame before (so a rescale of the
  // map elsewhere in the run does not enter). Metres when that pose is metric, else scaled by
  // the run's similarity fit.
  double driftMm = -1;
  // Delivery and consistency.
  int lateSamples = 0;
  eval::RotCheck rot;  // gyro vs visual keyframe rotations
  cv::Vec3d trueGyroBias = cv::Vec3d(0, 0, 0);  // mid-run, for comparison with rot.gyroBias
};

struct Options {
  std::string cacheDir;  // frame cache; empty renders in memory
  std::string outDir;    // cloud.ply, renders, trajectories; empty writes nothing
  std::string dumpDir;   // frames as %05d.jpg (for the app's replay)
  std::string recordDir; // the run as a phone-format dataset (see replay.cpp), with truth.txt
  bool rawFrames = false; // skip the JPEG round trip (exactly the old harness's pixels; no cache)
  bool verbose = true;
};

const synth::Scene& scene();
sfm::Intrinsics intrinsics(int width);
// Renders the scenario's frames into the cache unless they are there already.
void ensureFrames(const Spec& s, const std::string& cacheDir, bool verbose);
Result run(const Spec& s, const Options& o);
const char* stateName(sfm::State s);
// The full multi-line report of one run.
void print(const Spec& s, const Result& r);

}  // namespace scenario
