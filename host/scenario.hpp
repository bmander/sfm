// One synthetic run: render (or load cached) frames along a Trajectory, synthesise the IMU, feed
// the scanner as a phone would, and measure the result against the truth.
#pragma once

#include <functional>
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
  // Scene: 0 the desk scene (synth::makeScene), else a synth::RoomVariant.
  int scene = 0;
  // Added to every accelerometer sample and to the true bias (a drift injector), m/s^2, body.
  cv::Vec3d accelBiasExtra = cv::Vec3d(0, 0, 0);
  int frames() const { return (int)std::lround(motion.duration * fps); }
};

// Room-scale metrics (scenes other than 0 only; design part 7).
struct RoomResult {
  bool have = false;
  eval::RpeStats rpe10, rpe30;
  // Keyframe pairs more than 20 s apart that see the same true surface (half of the smaller
  // one's 10 cm surface cells in common): relative-pose error.
  eval::PairErr revisit;
  int revisitPairs = 0;
  // Pose-gated revisit keyframes on the true path (> 20 s, 0.5 m, 30 deg) and the
  // re-observation rate over them (eval::Reobs::subsetRate).
  int revisitKfs = 0, revisitStretches = 0;
  eval::Reobs reobs;
  double surfaceM2 = 0;      // true surface seen by the keyframes (10 cm cells x 0.01 m^2)
  double sparsePerM2 = -1;   // sparse points within 3 cm of the true surface per m^2 of it
  double densePerVoxel = -1; // dense points per occupied 1 cm voxel (metric or similarity units)
  // Scale error and up error per 10 s of video, from framePose against the truth.
  std::vector<double> winT, winScalePct, winUpDeg;
  // Lost -> Tracking transitions (relocalisation). Pose error of the frame's pose against the
  // truth, in the alignment of the keyframes made before the blank leg (or before the loss):
  // similarity before Metric, rigid once Metric. inView: share of the true view (10 cm surface
  // cells) that keyframes before the blank leg saw.
  struct Reloc {
    int frame = -1;
    double cm = -1, deg = -1, inView = -1;
    bool falseReloc = false;  // more than 10 cm off
  };
  std::vector<Reloc> relocs;
  bool blank = false;
  double blankA = -1, blankB = -1;  // seconds
  int firstLost = -1;               // first Lost frame
  bool reacquired = false;          // a relocalisation after the blank leg began
  int reacqAfterBlank = 0;          // frames from the blank leg's end to it
  int falseRelocs = 0;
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
  cv::Vec3d trueAccelBias = cv::Vec3d(0, 0, 0);  // mid-run (printed only with an injected bias)
  RoomResult room;
};

struct Options {
  std::string cacheDir;  // frame cache; empty renders in memory
  std::string outDir;    // cloud.ply, renders, trajectories; empty writes nothing
  std::string dumpDir;   // frames as %05d.jpg (for the app's replay)
  std::string recordDir; // the run as a phone-format dataset (see replay.cpp), with truth.txt
  bool rawFrames = false; // skip the JPEG round trip (exactly the old harness's pixels; no cache)
  bool verbose = true;
  // Called after finish() and waitIdle(), before anything is measured (selfcheck's dense chunk
  // checks). It may change the scanner's map: the Result then describes the changed map.
  std::function<void(sfm::Scanner&)> atEnd;
  // Called after each frame's processFrame (selfcheck's loss-guard transform check).
  std::function<void(sfm::Scanner&, int frame)> afterFrame;
};

const synth::Scene& scene();
const synth::Scene& sceneFor(int id);  // 0: scene(); else synth::makeRoomScene(id, 7)
sfm::Intrinsics intrinsics(int width);
// Renders the scenario's frames into the cache unless they are there already.
void ensureFrames(const Spec& s, const std::string& cacheDir, bool verbose);
Result run(const Spec& s, const Options& o);
const char* stateName(sfm::State s);
// The full multi-line report of one run.
void print(const Spec& s, const Result& r);
// The room-scale part of it (print() calls it for room scenes).
void printRoom(const Spec& s, const Result& r);

}  // namespace scenario
