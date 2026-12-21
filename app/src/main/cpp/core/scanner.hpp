// Live monocular structure from motion, optionally visual-inertial.
//
// Feed video frames in order with processFrame(). The scanner tracks corners with optical flow,
// bootstraps a map from two views, then for every frame solves the camera pose from the map and,
// at keyframes, triangulates new points and bundle-adjusts a sliding window. A background thread
// densifies each keyframe with two-view stereo. A snapshot of the model so far (points + camera
// path) is published continuously for display.
//
// With an IMU (Config::imu.enabled and addGyro/addAccel), the gyro predicts every frame's
// rotation from the start, and once enough motion has been seen the map is converted to metres
// (InertialState::Metric). Units and coordinates:
//  - Before Metric the map's coordinates are those of the first keyframe's camera, with an
//    arbitrary scale (the distance between the first two keyframes is 1).
//  - At the switch to Metric every coordinate the scanner holds is transformed once by a
//    similarity X' = s R X: s makes it metres and R makes gravity point along -z (z up). From
//    then on every coordinate the scanner exposes (snapshots, keyframePoses(), framePose(),
//    savePly()) is in metres in that gravity-aligned frame.
//  - While Metric, the scale and gravity keep being refined as evidence accumulates; when they
//    change, the whole map (keyframes, sparse and dense points, the live pose) is transformed
//    again by a small similarity of the same kind, so it stays consistent with itself.
//    Geometry already handed out (an older Snapshot, an earlier framePose()) is not changed:
//    re-read it. Snapshot::pointsVersion changes whenever the sparse points do, and
//    Snapshot::mapEpoch with every such transform. Dense points are never rewritten by a
//    transform: they stay in their keyframe's coordinates and only the chunk's model matrix
//    changes (see DenseChunk).
#pragma once

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "types.hpp"

namespace sfm {

struct Vertex {  // 16 bytes, uploaded to GL as is
  float x, y, z;
  uint8_t r, g, b, a;
};

struct MeshVertex {  // 32 bytes, uploaded to GL as is
  float x, y, z;
  uint8_t r, g, b, a;
  float u, v, w;  // its image in photo `photo` of the snapshot is at (u/w, v/w), 0 to 1 across
  float photo;    // -1 none
};

// One keyframe's dense points, in that keyframe's camera coordinates as they were when its stereo
// was merged; a (Vertex::a) is the support: how many later keyframes' stereo agreed, at least 1
// here. A keyframe's points can still change while it is one of the two newest dense
// keyframes (later stereo adds support); after that its vector is frozen, shared by every
// snapshot from then on and never rewritten, not even by a transform of the map: only `model`
// follows the keyframe's pose and scale. The viewer uploads a chunk when `version` changes and
// otherwise only updates its matrix.
struct DenseChunk {
  int keyframe = -1;      // index into keyframePoses()
  uint64_t version = 0;   // changes when (and only when) the vertices do
  // World from chunk coordinates, column-major (OpenGL): camera-to-world of the keyframe with
  // the scale applied to the map since the chunk was merged (dscale) folded in, so
  // world = model * (x, y, z, 1). In float: within about 1e-6 of the exact world point.
  float model[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
  std::shared_ptr<const std::vector<Vertex>> v;
  // The same transform in double: world = pose^-1 (dscale * x), as worldPoints() and savePly()
  // compute it.
  Pose pose;         // the keyframe's world-to-camera pose
  double dscale = 1; // f_k / f0_k: the keyframe's scale now over its scale when merged
  uint64_t epoch = 0;  // the mapEpoch `pose` and `dscale` belong to (always the snapshot's)
};

struct Snapshot {
  uint64_t version = 0;        // changes with every publish
  uint64_t pointsVersion = 0;  // changes only when `points` does
  // Sparse map points, world coordinates. Shared between snapshots until it changes.
  std::shared_ptr<const std::vector<Vertex>> points;
  // Dense points, one chunk per keyframe that has any, in keyframe order. worldPoints() gives
  // sparse and dense together in world coordinates, as savePly() writes them.
  std::vector<DenseChunk> dense;
  uint64_t posesVersion = 0;  // changes when any chunk's model does
  // The surface so far: opaque triangles between confident control points (mesh.hpp), three
  // vertices each, world coordinates. Shared until it changes.
  std::shared_ptr<const std::vector<MeshVertex>> mesh;
  uint64_t meshVersion = 0;
  // The keyframe images that texture it, by place (MeshVertex::photo); a free place has keyframe -1.
  struct Photo {
    int keyframe = -1;
    std::shared_ptr<const std::vector<uchar>> jpeg;
  };
  std::vector<Photo> photos;
  uint64_t mapEpoch = 0;      // counts the transforms of the whole map (see the top of this file), S4a mapper passes included
  std::vector<Vertex> lines;   // segment list: camera path and the current camera frustum
  int numSparse = 0, numDense = 0, numKeyframes = 0;
  float center[3] = {0, 0, 0};  // robust centre of the model
  float radius = 1;             // robust extent around the centre
  float up[3] = {-1, 0, 0};     // gravity-up in model coordinates
  float pointSpacing = 0;       // typical distance between neighbouring dense points
  // Coordinates are metres, z is up and `up` comes from the estimated gravity (see the top of
  // this file). Before that, `up` is the FrameInput::up of the bootstrap frame, if given.
  bool metric = false;
};

// Sparse points, then every dense chunk's points in world coordinates (a = 255), in that order:
// exactly the cloud savePly() writes. Copies everything; for evaluation and export.
std::vector<Vertex> worldPoints(const Snapshot& snap);

// Initializing: no map yet. Tracking: the camera pose comes from the map. Coasting (only with
// an IMU, once Metric): the map is not tracked in the current frame (blur, blocked view) and
// the pose is dead-reckoned from the IMU for up to a second or two while the scanner tries to
// find the map again. Lost: no usable pose; the scanner waits to recognise the last keyframe's
// view. Finished: finish() was called.
enum class State : int { Initializing = 0, Tracking = 1, Lost = 2, Finished = 3, Coasting = 4 };

// ---- Inertial input (visual-inertial odometry) -------------------------------------------
//
// Conventions, shared by the core, the host harness and the Android side:
//  - Times are seconds on one clock for camera frames and IMU samples (on Android: the
//    elapsedRealtime clock, i.e. SensorEvent.timestamp and the image sensor timestamp, / 1e9).
//  - The IMU ("body") frame is the phone's sensor frame: Android device axes, x right, y up,
//    z out of the screen, for a phone held upright in portrait.
//  - Gyroscope samples are angular velocity of the body, in body axes, rad/s:
//        w_meas = w_body + gyro_bias + noise
//  - Accelerometer samples are specific force in body axes, m/s^2 (a phone at rest, flat on a
//    table with the screen up, reads about (0, 0, +9.81)):
//        a_meas = R_world_body^T * (a_world - g_world) + accel_bias + noise
//    where g_world is the gravity vector (pointing down, |g| = ImuConfig::gravity).
//  - Camera axes are x right, y down, z forward in the sensor image (see types.hpp).
//    R_cam_imu takes a vector in body axes into camera axes: v_cam = R_cam_imu * v_body.
//    p_cam_imu is the IMU origin expressed in camera coordinates, metres. All zero means not
//    calibrated: the inertial alignment then estimates it (InertialStatus::leverArm).
struct ImuConfig {
  bool enabled = false;  // false: purely visual, exactly as without an IMU
  cv::Matx33d R_cam_imu = cv::Matx33d::eye();
  cv::Vec3d p_cam_imu = cv::Vec3d(0, 0, 0);
  double timeOffset = 0;       // initial guess of td, where t_imu = t_camera + td, seconds
  double gyroNoise = 1.7e-4;   // rad/s/sqrt(Hz)
  double accelNoise = 2.0e-3;  // m/s^2/sqrt(Hz)
  double gyroBiasWalk = 2.0e-5;   // rad/s^2/sqrt(Hz)
  double accelBiasWalk = 3.0e-4;  // m/s^3/sqrt(Hz)
  double gravity = 9.81;
  // Tests only: once Metric with 20 keyframes or more (more than the inertial bundle adjustment's
  // window, which would otherwise absorb it), the whole map is scaled by this, as a wrong
  // Metric claim would leave it, to check that the claim is withdrawn and repaired (see Metric
  // below). Leave at 1.
  double testScaleError = 1;
};

// Off: no IMU (disabled, or no samples yet). Aligning: IMU arriving, the gyro already aids
// tracking, the map is still visual-only with arbitrary scale. Metric: scale, gravity, velocity
// and biases are estimated; the model is in metres (see the top of this file). Metric is
// withdrawn (back to Aligning, then re-aligned on recent data) only when the IMU contradicts the
// map's scale beyond any correction: two well-determined refinements in a row, on different
// data, both finding the scale off by 10% or more and by over 5 sigma. It does not happen on
// any recording or scenario we have except the test that plants a wrong scale.
enum class InertialState : int { Off = 0, Aligning = 1, Metric = 2 };

struct Status {
  State state = State::Initializing;
  int keyframes = 0, sparsePoints = 0, densePoints = 0;
  int tracks = 0, mapped = 0;  // features followed in the current frame, and those with 3D points
  int denseQueue = 0;          // keyframes still waiting for dense stereo
  InertialState inertial = InertialState::Off;
};

// What the inertial side is doing and waiting for, for a log line (Scanner::inertialSummary,
// once a second or so): enough to tell from a log why a scan does not become metric.
struct InertialStatus {
  InertialState state = InertialState::Off;
  // The last alignment attempt (Aligning, at each keyframe) or scale/gravity refinement (Metric).
  bool attempted = false;
  int keyframes = 0;            // keyframes in the linked chain it used
  double span = 0;              // seconds that chain covers
  double scale = 0;             // Aligning: metres per map unit found. Metric: the correction found
  double scaleSigma = -1;       // relative 1-sigma, as tested for acceptance (< 2%)
  double scaleSigmaMotion = -1; // the same if the data fitted the noise model: the motion's limit
  double gravitySigmaDeg = -1;  // as tested (< 1 degree)
  // What the two halves of the chain, solved separately, say the sigmas are (half their
  // disagreement); < 0 when not checked. Much larger than the above: the noise model is wrong
  // and the claimed sigmas are not to be believed.
  double scaleSigmaSplit = -1, gravitySigmaSplitDeg = -1;
  double chi2 = 0;              // misfit per degree of freedom; about 1 when the noise model holds
  double scaleDrift = 0;        // the map's scale drift over the chain, per second (0.01 = 1%/s)
  double accelRms = 0;          // m/s^2, acceleration over the chain (gravity removed): excitation
  double keyframeRotDeg = -1;   // RMS keyframe orientation, image against the fitted gyro chain
  double keyframeRelRotDeg = -1;  // the same for the rotation between consecutive keyframes
  // What acceptance (Aligning) or the last refinement (Metric) is waiting for or why it was
  // ignored; empty when nothing is wrong.
  std::string waiting;
  // Every tracked frame: how well the gyro predicts the image's rotation from frame to frame
  // (running mean error, degrees per frame; a few hundredths for a camera that turns with the
  // body, tenths for a stabilised stream), and which predictor the tracker uses for its search
  // windows (0 gyro, 1 gyro corrected by the image's last deviation, 2 image's last rotation).
  double frameRotDeg = -1;
  double frameRotAltDeg[2] = {-1, -1};  // the same for predictors 1 and 2
  int predictor = 0;
  double td = 0;                // time offset in use, s (t_imu = t_camera + td)
  double tdSigma = -1;          // sigma of its last estimate, s; < 0: not estimated yet
  cv::Vec3d gyroBias = cv::Vec3d(0, 0, 0);  // rad/s, current estimate
  // The lever arm fitted at initialisation when ImuConfig::p_cam_imu was all zero (m).
  bool leverArmFitted = false;
  cv::Vec3d leverArm = cv::Vec3d(0, 0, 0), leverArmSigma = cv::Vec3d(0, 0, 0);
  // Metric claims withdrawn so far (see InertialState), and the scale correction the IMU asked
  // for the last time.
  int withdrawals = 0;
  double withdrawnScale = 0;
  // The latest solved refinement since the current Metric claim: the scale correction it found
  // (1 = the map's scale agrees with the IMU) and its sigma as the decision used it (at least
  // what the window's halves support); checkSigma < 0 until there is one. Shown on the status
  // line whether or not it was used.
  double checkScale = 1, checkSigma = -1;
  // Gravity in map coordinates (m/s^2) as the inertial bundle adjustment's window last
  // estimated it; the map's own is (0, 0, -g). Zero until Metric.
  cv::Vec3d windowGravity = cv::Vec3d(0, 0, 0);
  // S4a global mapper (Config::mapper; all zero when off): passes posted, applied, refused by the
  // revisit detector, rejected by the result gate; `mapperHold` > 0 while the last pass was held
  // by that many unassociated revisit pairs; the map's epoch (applied passes).
  bool loopClosed = false;  // accepted stop-time trajectory correction
  bool mapperOn = false;
  double mapperMs = 0;  // the last pass's solve
  int mapperPasses = 0, mapperApplied = 0, mapperRefused = 0, mapperRejected = 0, mapperHold = 0;
  uint64_t mapEpoch = 0;
  std::string mapperReason;  // why the last rejected pass was
};
// One line, e.g. "inertial Aligning: waiting for motion (scale sigma 7.2%, motion alone 6.9%) |
// 22 kf 8.6 s accel 0.12 m/s2 chi2 1.4 grav 0.28 deg | image-gyro 0.04 deg/kf 0.02 deg/frame
// pred gyro | td +20.3 ms (0.4)".
std::string describe(const InertialStatus& s);

// Pixel-valued settings are for a 640-pixel-wide image and scale with the frame width.
struct Config {
  int maxTracks = 1000;
  double minFeatureDistance = 10;
  int kltWindow = 21;
  int kltLevels = 3;
  double fbThreshold = 1.0;          // forward-backward flow agreement
  double initParallaxPx = 32;        // median flow before the two-view bootstrap is tried
  int minInitTracks = 150;
  int minInitPoints = 60;
  double minTriangulationDeg = 2.0;
  double minDisplayParallaxDeg = 6.0;  // sparse points are shown once their views span this
  double kfParallaxDeg = 3.5;        // median parallax of mapped features that triggers a keyframe
  double kfFlowPx = 40;              // ... or this much median image motion
  int minKfGap = 2;
  double pnpReprojPx = 2.5;
  double baHuberPx = 1.5;
  double outlierPx = 3.0;
  int baWindow = 8;
  int baIterations = 6;
  bool dense = true;
  // Each keyframe's dense result is merged into the map a fixed number of frames after the
  // keyframe. true: wait for it there if it is not ready (reproducible clouds; the host harness).
  // false (the app): merge it at the first frame it is ready, never stalling the camera.
  bool denseWait = false;
  int maxDisparities = 192;
  double denseDepthTolerance = 0.025;  // relative depth agreement between two keyframes' stereo
  // Lens focus at capture, for the record (logged; the scanner does not use them). The
  // intrinsics given to the Scanner must already be the ones at this focus: the Pixel's per-frame
  // LENS_INTRINSIC_CALIBRATION, which is 5% longer at 1.75 dpt than its static one.
  double focusDiopters = 0;  // locked focus distance, 1/m; 0: unknown
  double focalLengthMm = 0;  // the lens's focal length, mm; 0: unknown
  // Lens distortion of the frames given to processFrame, OpenCV order (k1 k2 p1 p2 k3), in the
  // normalised coordinates of the intrinsics given to the Scanner. All zero (the default): the
  // frames are already pinhole (e.g. the camera's own distortion correction is on). Otherwise
  // every frame is undistorted at input (cv::remap with maps made once) onto a pinhole image
  // with the same intrinsics; the parts of it no sensor pixel reaches are black and kept out of
  // feature detection. Everything the scanner outputs (poses, points, keyframe colours, dense
  // depth) then refers to that pinhole image, not to the frames as given.
  double distortion[5] = {0, 0, 0, 0, 0};
  // Whole-map relocalisation (with an IMU, once Metric, while Lost) runs on a worker thread. true:
  // its answer is collected a fixed number of frames after the query, waiting if need be, so a
  // replay is reproducible (host). false: collected at the first frame after it is ready; the
  // tracking thread never waits (app).
  bool relocWait = true;
  // Rolling-shutter readout: seconds from the first row to the last (the frame's timestamp is at
  // mid-readout); 0: global shutter or unknown. With an IMU every frame is straightened at input:
  // resampled, with the gyro's rotation over the readout, to what a camera exposing every row at
  // mid-readout would have seen (Impl::straighten). Everything after that, and everything the
  // scanner outputs, refers to the straightened image; `overlay` points are mapped back to the
  // frame as given. Only the rotation is taken out: 1 rad/s over the Pixel's 15.5 ms is 7 px from
  // the first row to the last, translation at scanning speed and distance well under one.
  double readoutS = 0;
  // Control points (control.hpp): map points seen from several keyframes are kept as landmarks,
  // projected into every tracked frame and looked for there. Show: only that, with what was found
  // reported (Scanner::controlMarks). Use: what is found also re-enters tracking as the old
  // point, so a second look at a place extends the map there instead of copying it.
  enum class Control : int { Off = 0, Show = 1, Use = 2 };
  Control control = Control::Use;
  bool controlOnly = false;  // Snapshot::points lists only the control points
  ImuConfig imu;
  // S4a's global mapper (design briefs s4a1-3; work in progress, OFF by default; with it off
  // nothing in the scanner changes).
  struct Mapper {
    bool enabled = false;
    // false: a pass runs although places were revisited without sharing map points (revisit.hpp).
    // With control points most visits share them, and passes that ignored the check brought
    // V1_01 from 51-122 mm to 32 (2 runs; the keyframes' positions, rigid alignment).
    bool revisitGate = true;
  } mapper;
};

struct FrameInput {
  cv::Mat gray;                         // CV_8UC1, full resolution; copied if kept
  std::function<cv::Mat()> colorHalf;   // CV_8UC3 BGR at half resolution; called on keyframes only
  // Gravity-up in camera coordinates, zero if unknown (on Android: from the gravity sensor). Only
  // orients the display until the scanner is Metric; then the estimated gravity replaces it. It
  // is never used as a measurement.
  cv::Vec3d up = cv::Vec3d(0, 0, 0);
  // Seconds, on the same clock as the IMU samples, before the time offset is applied (the
  // frame's time on the IMU clock is timestamp + td, see ImuConfig). Must be >= 0 for the IMU
  // to be used with this frame; frames without one are tracked visually only.
  double timestamp = -1;
};

// A control point expected in the last frame (Config::control), pixels of the frame as given.
struct ControlMark {
  // Tracked: followed from the previous frame. Found: looked for at its projection and found.
  // Missed: looked for and not found (hidden, or the camera is not where the map says).
  // Unchecked: in view by the map but not looked for in this frame.
  // Candidate: a followed corner that is not a control point and that the surface (Snapshot::mesh)
  // does not explain, so far. Control points behind the surface are not listed unless found.
  enum Kind : int { Tracked = 0, Found = 1, Missed = 2, Unchecked = 3, Candidate = 4 };
  Kind kind = Missed;
  cv::Point2f at;     // where the map and the camera pose put it
  cv::Point2f found;  // where it is (Tracked and Found)
  float confidence = 0;  // 0 to 1: how well its 3D position is known (to 8% of its distance: 0, to 0.1%: 1)
};
// What the control points say about the last frame's pose.
struct ControlStatus {
  int expected = 0;   // in view, by the map
  int searched = 0, found = 0;  // of those not already followed, over the last second
  double offsetPx = -1;  // median distance between projection and position of those found; -1 none
  int rejoined = 0;   // points picked up again so far (Control::Use)
  int merged = 0;     // copies merged into the control point they duplicated
  int corrections = 0;  // drift corrections of the recent trajectory
  int meshBuilds = 0, meshCorners = 0;  // rebuilds of the surface so far; corners of the last
  double meshMs = 0;    // and the time it took, on its own thread
};

// Where FramePose::pose came from.
enum class PoseSource : int { None = 0, Vision = 1, Inertial = 2 };

// The camera pose estimate for the most recent frame: cheap to read after every processFrame().
struct FramePose {
  int frame = -1;         // index of the frame among those processFrame() accepted, from 0
  double timestamp = -1;  // its FrameInput::timestamp
  // Vision: solved from the map (State::Tracking). Inertial: propagated from the last tracked
  // frame with the IMU (State::Coasting). None: no pose (`pose` is the last one there was).
  PoseSource source = PoseSource::None;
  Pose pose;              // world-to-camera, in the map's coordinates as they were at that frame
  bool metric = false;    // `pose` is in metres (InertialState::Metric)
  uint64_t mapEpoch = 0;  // Snapshot::mapEpoch of the map `pose` is in
};

struct BundleFrame;
struct ClosureResult;

class Scanner {
 public:
  Scanner(const Intrinsics& K, cv::Size size, const Config& cfg = Config());
  ~Scanner();
  Scanner(const Scanner&) = delete;
  Scanner& operator=(const Scanner&) = delete;

  // Call from one thread, in frame order. `overlay`, if given, receives the tracked features as
  // (x, y, kind) triples, kind 1 for features that have a 3D point.
  void processFrame(const FrameInput& in, std::vector<float>* overlay = nullptr);

  // Inertial samples, in time order per sensor, from any thread. The two sensors may tick at
  // different times and rates; the scanner pairs them. Ideally samples arrive before the frame
  // they precede is processed, but a frame waits for nothing: what has not arrived is predicted
  // over (briefly) or used at a later frame. A stretch with no samples is never bridged.
  void addGyro(double t, const cv::Vec3d& w);
  void addAccel(double t, const cv::Vec3d& a);

  // No more frames. Waits for a frame in progress (callable from another thread) and stores the
  // newest keyframe's bundle adjustment and inertial solve, which run in the background for a
  // few frames after each keyframe (tens of ms at most). Dense reconstruction of queued
  // keyframes carries on in the background.
  void finish();
  // Blocks until the background work is done and the snapshot is up to date.
  void waitIdle();

  // Optional, after finish(), on the bundle thread. Uses the original frame log.
  // Returns with the corrected snapshot published, or an empty delta and no change.
  ClosureResult correctTrajectory(const std::vector<BundleFrame>& frames);

  Status status() const;
  // The pose of the last processed frame. Any thread.
  FramePose framePose() const;
  std::shared_ptr<const Snapshot> snapshot() const;
  // The control points of the last processed frame. Call from processFrame's thread.
  const std::vector<ControlMark>& controlMarks() const;
  ControlStatus controlStatus() const;
  // The opaque triangles in view in the last frame, three corners each, pixels of the frame.
  const std::vector<cv::Point2f>& meshInView() const;
  // The latest snapshot's worldPoints(), binary PLY (xyz float, rgb uchar).
  bool savePly(const std::string& path) const;
  // TEST ONLY (host selfcheck): never call from the app. Transforms the whole map by
  // X' = s R X, as a refinement of the inertial alignment does, so the selfcheck can check what
  // a transform does to snapshots. Needs an IMU; call after finish() and waitIdle(). Returns once
  // the new snapshot is published.
  void testTransform(double s, const cv::Matx33d& R);
  // selfcheck (S2.5): while tracking is lost, judges a candidate pose (this frame's pose turned by
  // 3 deg and moved 5 cm) with the loss guard, applies testTransform's transform, and judges the
  // same candidate moved with the map. False when there is no loss in progress.
  struct GuardProbe {
    double lossS = -1;
    double rotDeg[2] = {-1, -1}, rotSigDeg[2] = {-1, -1}, posCm[2] = {-1, -1}, posSigCm[2] = {-1, -1};
    double sbg[2] = {-1, -1};  // the loss's bias measurement, from the history before and after
  };
  bool testGuardAcrossTransform(double s, const cv::Matx33d& R, GuardProbe* out);
  // TEST ONLY (host selfcheck): applies a global mapper result that is the map up to the
  // keyframe before the newest moved by X' = s R X + t, through the mapper's own apply (as
  // applyMapperResult and the scanner do it, without a solve or the result gate). `inFlight`:
  // map transforms X' = s R X (as testTransform) made after the job is copied and before the
  // apply, as a refinement made while a pass runs. Needs an IMU; call after finish() and
  // waitIdle().
  bool testMapperApply(double s, const cv::Matx33d& R, const cv::Vec3d& t,
                       const std::vector<std::pair<double, cv::Matx33d>>& inFlight = {});
  // One line on what the map snapshots cost a viewer so far (bytes to upload, map lock hold,
  // vertices copied under it); memoryReport() has it too.
  std::string viewerFeedSummary() const;

  // The inertial side's state and what it is waiting for (Off without an IMU). Any thread.
  InertialStatus inertialStatus() const;
  std::string inertialSummary() const { return describe(inertialStatus()); }

  // (frame index, pose) of every keyframe, for evaluation.
  std::vector<std::pair<int, Pose>> keyframePoses() const;
  // The newest keyframe's (frame index, pose), as keyframePoses().back() without the copy; false
  // before the first.
  bool newestKeyframe(int* frame, Pose* pose, double* scale = nullptr) const;
  // The sparse map with its keyframe observations, for offline evaluation (e.g. a bundle
  // adjustment with the intrinsics free): points not marked bad, each with (keyframe index into
  // keyframePoses(), pixel) pairs.
  struct MapObservation {
    int id = -1;  // the point's index in the map, as frameTracks() gives it
    cv::Vec3d X;
    cv::Vec3b bgr;
    std::vector<std::pair<int, cv::Point2f>> obs;
  };
  std::vector<MapObservation> mapObservations() const;
  // The current frame's features that have a map point: (point id, position). Positions are in the
  // frame as the scanner used it: undistorted, and straightened for the rolling shutter
  // (Config::readoutS) to the frame's timestamp. Call between processFrame() calls, on their thread.
  std::vector<std::pair<int, cv::Point2f>> frameTracks() const;
  // Up (against gravity) in map coordinates; meaningful once InertialState::Metric.
  cv::Vec3d up() const;
  // Where the scanner's heap goes, one line per holder (bytes, and per keyframe / per dense
  // point), for profiling long scans. Any thread; takes the map lock.
  std::string memoryReport() const;

  // The inertial state of every keyframe (indexed as keyframePoses()), for offline evaluation
  // (host map dumps); empty without an IMU. Read-only. Call from the thread that calls
  // processFrame(), or after finish().
  struct KeyframeState {
    double t = -1;  // camera timestamp
    double mapScale = 1;  // cumulative map scale at this keyframe
    cv::Vec3d v = cv::Vec3d(0, 0, 0), bg = cv::Vec3d(0, 0, 0), ba = cv::Vec3d(0, 0, 0);
    bool hasState = false;  // v, bg, ba are estimates (Metric only)
    int link = 0;           // to the next keyframe: 0 none, 1 pending, 2 valid, 3 broken
    double linkT0 = 0, linkT1 = 0;  // a valid link's span on the IMU clock (t + td when it was built)
  };
  std::vector<KeyframeState> keyframeStates() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> d;
};

}  // namespace sfm
