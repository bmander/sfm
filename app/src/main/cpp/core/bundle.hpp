// A capture bundle (tools/bundle/README.md): what a scan saw and solved, in one metric frame with
// z up, for measuring from afterwards: a pose with its uncertainty for every recorded frame, the
// map's points with their covariances and observations, the flat areas, a dense cloud and a draft
// surface.
//
// The scanner gives the pieces as it runs (a BundleFrame after each frame) and at its end (a
// BundleEnd, after finish() and waitIdle()); writeBundle() turns them into the bundle's files:
//  - the world is turned so that z is up (gravity) and moved so that the first keyframe is at 0;
//  - every frame's pose is fitted again to the final map through the features it tracked, starting
//    from its pose relative to the keyframe it followed (motion-only bundle adjustment, Huber);
//  - each point's covariance comes from its keyframe observations with the keyframes fixed, at the
//    pixel noise the residuals show, scaled by how far the points of flat areas actually scatter
//    about their planes against what the covariances claim (accuracy.json: calibration).
// The recording's own files (capture/), README.md and tools/ are the caller's to add.
#pragma once

#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

#include "scanner.hpp"

namespace sfm {

// One processed frame, as the scanner had it right after processFrame().
struct BundleFrame {
  int frame = -1;      // the scanner's frame index (FramePose::frame; keyframePoses() uses it)
  double t = -1;       // its FrameInput::timestamp
  int recorded = -1;   // its index among the recorded frames; -1: found by t
  PoseSource source = PoseSource::None;
  Pose pose;           // at its own time, in the map as it was then
  int refKf = -1;      // the newest keyframe's frame index then
  Pose refPose;        // that keyframe's pose then
  double refScale = 1;  // and its cumulative map scale
  Pose follow(const Pose& now, double scale) const {
    const cv::Matx33d R = pose.R * refPose.R.t();
    return {R * now.R, R * now.t + scale * (pose.t - R * refPose.t)};
  }
  std::vector<std::pair<int, cv::Point2f>> tracks;  // (map point, straightened pixel)
};
// Call on the thread that feeds frames, right after processFrame().
BundleFrame bundleFrame(const Scanner& s);

// The scanner's final state.
struct BundleEnd {
  std::vector<std::pair<int, Pose>> kfs;
  std::vector<Scanner::KeyframeState> kfStates;
  std::vector<Scanner::MapObservation> pts;
  cv::Vec3d up = cv::Vec3d(0, 0, 0);
  InertialStatus inertial;
  bool metric = false;
  std::vector<Vertex> dense;
  std::vector<MeshVertex> mesh;
};
// After finish() and waitIdle().
BundleEnd bundleEnd(const Scanner& s);

struct BundleGyro {
  double t;      // on the IMU clock: a frame at FrameInput::timestamp t is at t + td on it
  cv::Vec3d v;   // rad/s, IMU axes
};

// The recording's video (video.mp4 and video.csv, see DatasetRecorder.kt): the recorded frames at a
// whole multiple of the tracker's size.
struct BundleVideo {
  std::string file;          // relative to the bundle (capture/video.mp4); empty: no video
  cv::Size size;             // its frames' size
  int frames = 0;            // video frames
  std::vector<int> frameOf;  // per recorded frame (frames.csv order): its video frame, or -1
};

struct BundleInput {
  std::string recording;  // the recording's name (bundle.json)
  Intrinsics K;
  cv::Size size;
  double readoutS = 0;
  cv::Matx33d R_cam_imu = cv::Matx33d::eye();
  double td = 0;                     // Config::imu.timeOffset
  std::vector<double> frameT;        // every recorded frame's timestamp, as FrameInput::timestamp
  std::vector<std::string> images;   // and its image, relative to the bundle (capture/frames/...)
  std::vector<BundleGyro> gyro;      // sorted by t
  std::vector<BundleFrame> frames;   // what the scanner gave, in any order
  BundleEnd end;
  bool dense = true;                 // write dense.ply
  // With a video at s times the tracker's size, the bundle's pixels are the video's: the camera,
  // the observations and the pixel errors are scaled to it, and frames.csv gives each frame's
  // video_frame instead of its image.
  BundleVideo video;
};

struct BundleSummary {
  int frames = 0, vision = 0, inertialOnly = 0, refined = 0;
  size_t points = 0, planes = 0, densePoints = 0, keyframes = 0;
  double pixelSigma = 0, calibration = 1, scaleSigma = 0, framePosSigmaMm = 0;
  size_t calibrationPoints = 0;
  bool metric = false;
  std::vector<std::pair<double, double>> untracked;  // stretches without a vision pose, s
  std::string text() const;                           // two or three lines for a log
};

// Writes the bundle's files into dir (which must exist). progress(fraction, stage) is called from
// this thread as it goes. False, with *err, when it cannot write.
bool writeBundle(const BundleInput& in, const std::string& dir, const std::function<void(double, const char*)>& progress,
                 BundleSummary* summary, std::string* err);

// The recorded frames a recording lists in frames.csv (#index,timestamp_ns,file): timestamps in
// seconds (ns * 1e-9, as the app hands the scanner), images as capture/<file>.
bool readRecordedFrames(const std::string& recording, std::vector<double>* frameT, std::vector<std::string>* images);

// The recording's video, if it has video.mp4 and video.csv ("#video W H", then index,timestamp_ns),
// with each recorded frame matched to the video frame of the same timestamp (to 0.1 ms).
bool readRecordedVideo(const std::string& recording, BundleVideo* video);

}  // namespace sfm
