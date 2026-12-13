// Whole-map relocalisation (design stage S2.5): finding the camera again in any part of the map
// after tracking has been lost, not only near the last keyframes (Scanner's own relocalisation).
//
// Database: at each keyframe, ORB descriptors at its mapped corners (the map's own GFTT corners,
// so a query frame's corners, found the same way, coincide with them) with their map point ids,
// and an 80x60 grey thumbnail. About 36 bytes per mapped corner plus 4.8 kB per keyframe.
//
// Query (one frame): corners on the frame and on a half-size copy, ORB at both; keyframes ranked by
// thumbnail correlation (both brought upright with gravity) and the best few, with their temporal
// neighbours, matched by Hamming distance with a ratio test across distinct map points, one
// match per point; P3P RANSAC on the 2D-3D matches, a robust pose refinement, and single-attempt
// checks (inlier count and ratio, spread over the image, gravity, plausible position and depth).
// Then a projection search over the candidate keyframes' points adds matches for tracking, and
// its found share per image quadrant among the points those keyframes predict in view refuses a
// twin (negative evidence, S2.5 review M1). The caller confirms a pose over consecutive attempts
// against the IMU (see Scanner) and then tracks it on probation.
//
// Threading: one worker thread, FIFO, owns the database. Keyframes and queries are posted from
// the tracking thread with their own copies (or reference-counted, never-written cv::Mat headers)
// of everything they read; a query is collected by the tracking thread. Because jobs run in
// order, a query sees exactly the keyframes posted before it, so a replay that collects at fixed
// frames is reproducible.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "scanner.hpp"
#include "types.hpp"

namespace sfm {

// The map as a query reads it: copied on the tracking thread when the query is posted (once per
// Lost episode: the map does not change while Lost).
struct RelocMap {
  std::vector<cv::Vec3d> X;  // by map point id
  std::vector<char> bad;
  std::vector<Pose> kfPose;  // by keyframe id
  // Keyframe observations of each point: obs[obsStart[id] .. obsStart[id + 1]).
  struct Ob {
    int kf;
    float x, y;
  };
  std::vector<uint32_t> obsStart;
  std::vector<Ob> obs;
  std::vector<double> kfTime;
  cv::Vec3d up = cv::Vec3d(0, 0, 1);  // world up (the map is gravity-aligned: Metric)
};

struct RelocQuery {
  int frame = -1;
  double t = -1;
  cv::Mat gray;                  // the frame (never written after posting)
  cv::Vec3d upCam;               // up in camera coordinates from the IMU (unit)
  std::shared_ptr<const RelocMap> map;
  double excludeAfter = 1e300;   // ignore keyframes newer than this (shadow mode)
};

// SFM_RELOC_NO_NEG (diagnosis): the negative-evidence check (global) and the inlier-coverage check
// (local) are skipped.
bool noNegativeEvidence();

// Negative evidence (S2.5 review M1a). The whole-map relocalisation judges its guided search with
// it; the scanner's own re-acquisition judges its inliers' coverage of the recent targets with it
// (Scanner::localInlierCoverage, which finds almost nothing beyond the inliers). Per image quadrant, n points
// the map predicts in view at the candidate pose and f of them found. A twin repeats only part of
// the view: where it differs, far fewer are found than elsewhere. Each quadrant with at least
// kNegMinPredicted predicted points is tested against the found rate of the other such quadrants
// (binomial lower tail, log10 P(found <= f)); one where that rate expects fewer than
// kNegMinExpected found gives no verdict. With no verdict at all the check is unavailable (and
// passes). The candidate is refused when the worst quadrant's log10 P is under kNegMaxLog10P.
// Found rates on real recordings are 2-15%, on synthetic ones 30-60%, so a fixed share cannot
// serve both; the binomial compares each quadrant with the view's own rate. Points are clustered,
// not independent, so the tail is overstated: the threshold is an empirical cut, not a p-value.
struct NegVerdict {
  bool available = false;
  int verdicts = 0;   // quadrants that gave one
  int quad = -1;      // the worst
  double log10P = 0;  // its lower tail (0 when unavailable)
};
constexpr int kNegMinPredicted = 15;
constexpr double kNegMinExpected = 5, kNegMaxLog10P = -30;
NegVerdict negativeEvidence(const int n[4], const int f[4]);
std::string describe(const NegVerdict& v);

struct RelocResult {
  bool done = false;
  bool pass = false;             // all single-attempt checks passed
  std::string why;               // first failed check, or "pass"
  int frame = -1;
  double t = -1;
  Pose P;                        // world-to-camera, refined on the pre-search inliers
  // Matches for tracking (pre-search inliers plus the projection search, at the refined pose):
  // map point id and pixel in the query frame.
  std::vector<int> ids;
  std::vector<cv::Point2f> px;
  // Diagnostics.
  int corners = 0, candidates = 0, matches = 0, ransacInliers = 0, inliers = 0, guided = 0;
  double inlierRatio = 0, hullPct = 0, gravityDeg = -1, searchMoveCm = -1, searchMoveDeg = -1;
  int quadrants = 0;
  bool plausible = false;
  std::vector<int> topKfs;       // candidate keyframes by descriptor votes (best first)
  std::vector<int> topVotes;     // and their votes
  std::vector<int> voteKfs;      // keyframes holding the most inliers (best first, up to 3)
  std::vector<int> voteKfDesc;   // ... their descriptor votes
  std::vector<double> voteKfT;   // ... their times
  // Negative evidence (S2.5 review M1a), per image quadrant: map points of the keyframes holding
  // the most inliers predicted visible at the pose, and how many of them the search found.
  bool searched = false;         // the projection search ran (every solution with enough inliers)
  int negN[4] = {0, 0, 0, 0}, negFound[4] = {0, 0, 0, 0};
  int negQuads = 0;              // quadrants with at least kNegMinPredicted predicted points
  int negNx[4] = {0, 0, 0, 0}, negFoundX[4] = {0, 0, 0, 0};  // the same without the pre-search inliers
  double negMinX = -1;
  NegVerdict neg, negX;          // the negative-evidence verdict, and the same without the inliers
  std::string thumbTop;          // diagnosis: database size and the best thumbnail scores
  double negMin = -1;            // the smallest found share over those quadrants (-1: none)
  double ms = 0;
};

class GlobalReloc {
 public:
  // `valid`: pixels of the frame that hold image (undistorted frames), empty for all.
  GlobalReloc(const Intrinsics& K, cv::Size size, const Config& cfg, const cv::Mat& valid);
  ~GlobalReloc();
  GlobalReloc(const GlobalReloc&) = delete;
  GlobalReloc& operator=(const GlobalReloc&) = delete;

  // A new keyframe: its image (a header of a buffer nobody writes), the pixels of its mapped
  // corners and their point ids. Runs on the worker.
  void addKeyframe(int kf, double t, const cv::Mat& gray, std::vector<cv::Point2f> px, std::vector<int> ids);

  // Posts a query (at most one in flight).
  void post(RelocQuery q);
  bool busy() const;    // a query is posted and not yet taken
  bool ready() const;   // ... and done
  // Takes the posted query's result, waiting for it.
  RelocResult take();

  // Frees what queries build (the descriptor index, the upright thumbnails): after a Lost episode.
  void releaseIndex();

  // Diagnosis (S2.5 review M4): solves each keyframe with time in [b0, b1] from its own stored
  // descriptors and observed pixels against the keyframes with time in [a0, a1] only, and prints
  // that pose against the keyframe's own, plus the overlapping keyframe pairs between the two sets
  // and their shared points. Waits for the worker.
  void crossVisit(std::shared_ptr<const RelocMap> map, double a0, double a1, double b0, double b1);

  // Bytes held by the database (waits for the worker to be idle). Diagnostics.
  size_t bytes();
  int keyframes();

  // Single-attempt thresholds, shared with the caller's log lines.
  static constexpr int kMinInliers = 30;
  static constexpr double kMinInlierRatio = 0.5;
  static constexpr int kMinQuadrants = 3;
  static constexpr double kMinHullPct = 10;
  static constexpr double kMaxGravityDeg = 3;
  static constexpr double kMaxSearchMoveCm = 2, kMaxSearchMoveDeg = 1;


 private:
  struct Kf {
    int id = -1;
    double t = -1;
    cv::Mat thumb;  // 80x60 CV_8U
    cv::Mat desc;   // n x 32 CV_8U
    std::vector<int> ids;
  };
  struct Match {
    int q, id, d;  // query descriptor, map point, Hamming distance
  };
  int solve(const RelocMap& map, const cv::Mat& qdesc, const std::vector<cv::Point2f>& qpx, const std::vector<int>& cand,
            std::vector<Match>* m, std::vector<int>* pre, Pose* P, int* ransacInliers) const;
  void runQuery(const RelocQuery& q, RelocResult* r);
  void runCrossVisit(const RelocMap& map, double a0, double a1, double b0, double b1);
  void buildIndex(int nkf);
  bool sameCorner(const RelocMap& map, int a, int b) const;
  void postJob(std::function<void()> job);
  void loop();
  void waitIdle();

  Intrinsics K_;
  cv::Size size_;
  Config cfg_;
  double s_ = 1;
  cv::Mat valid_;

  // Worker-owned.
  std::vector<Kf> db_;
  // Upright, normalised thumbnails for the current map copy (cached across a Lost episode).
  const RelocMap* thumbFor_ = nullptr;
  std::shared_ptr<const RelocMap> thumbMapHold_;
  std::vector<std::vector<float>> thumbs_;
  // Descriptor vote index over db_[0, idxKfs_): per table, entries (global descriptor rows) sorted by
  // a 16-bit chunk, with bucket starts.
  int idxKfs_ = -1;
  std::vector<uint32_t> idxBase_;  // first global row of each keyframe
  std::vector<int> idxKf_;         // keyframe (db index) of each global row
  std::vector<std::vector<uint32_t>> idxStart_, idxEntries_;

  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> jobs_;
  bool running_ = false, stop_ = false;
  bool posted_ = false, done_ = false;
  RelocResult result_;
  std::thread t_;
};

class Vio;

// The tracking thread's side of whole-map relocalisation: when to post a query, the confirmation
// of a pose over consecutive attempts against the IMU, probation, and the log. The scanner calls
// step() once per frame after its own state machine, installs an accepted pose (it owns tracks and
// state), then reports each probation frame.
//
// Timing (fixed frame offsets, so a replay is reproducible when `wait` is set; in the app a query
// not done at its collection frame is collected at the first frame after it is, never waited for):
//  - while Lost and Metric, a query every kEvery frames, every kEveryConfirm while an attempt
//    that passed every single-attempt check waits for its confirmation;
//  - collected kCollect frames after it was posted;
//  - accepted when kConfirm consecutive attempts pass and agree with the IMU's motion between
//    them (rotation within 2 deg pair by pair; the third position, predicted from the first two
//    and the accelerometer, within 5 cm);
//  - then kProbation frames of tracking, each with a pose, >= kProbationMapped mapped tracks and
//    a PnP inlier ratio >= kProbationRatio, before keyframes and the IMU anchor resume.
// Shadow mode (SFM_RELOC_SHADOW, diagnosis): while Tracking and Metric, a query every
// kShadowEvery frames against the keyframes older than kShadowAgeS, compared with the tracked
// pose and never acted on; counts are printed by the destructor.
// Dead reckoning across a loss of tracking (S2.5 review M1b), shared by the scanner's own
// re-acquisition and the whole-map relocalisation: a candidate pose must agree with where the IMU
// says the camera is.
//  - Position: while the loss is under kPosWindowS, within kPosSigmas of Vio::predict (Metric
//    only; with no prediction while Metric the candidate is refused).
//  - Rotation: the camera's attitude at the last tracked frame carried forward frame by frame by
//    the gyro alone (Vio::cameraRotation at the current bias estimate). Its sigma:
//      s^2 = s0^2 + (s_bg dt)^2 + n_g^2 dt + w_g^2 dt^3 / 3 + (k_sf theta)^2,
//    s0 = kRot0Deg (the tracked attitude), s_bg the bias residual, n_g and w_g the gyro noise and
//    bias random walk (ImuConfig), theta the rotation turned since the loss (sum of the per-frame
//    gyro angles) and k_sf = kScaleFactor, a gyro scale-factor error of 0.5% (datasheet class for
//    a factory-trimmed MEMS gyro; the phone's own is not measured). s_bg is measured when the
//    loss begins, two ways: the angle between the tracked rotation and the gyro's over
//    [t0 - kBiasSpanS, t0] ("A") and over [t0 - kBiasSpanS - 1, t0 - 1] ("B", leaving out the
//    last second, when tracking may already be failing), per second (floor kBiasFloor); with
//    under kBiasMinSpanS of tracked history, or before the bias is first estimated, the VI
//    initialisation's prior on the bias (ViInitOptions::gyroBiasPriorSigma, 0.05 rad/s). The gate
//    uses one (SFM_RELOC_SBG=B selects B; A by default) and reports both. While 3 sigma is under
//    kRotMaxDeg the candidate's rotation must be within max(kRotMinDeg, kRotSigmas sigma). A gyro
//    gap (no rotation for kGapS) ends the carried attitude for the episode; the rotation check is
//    then unavailable, not failed.
class LossGuard {
 public:
  static constexpr double kPosWindowS = 3, kPosSigmas = 3;
  static constexpr double kRot0Deg = 0.2, kRotMaxDeg = 60, kRotMinDeg = 5, kRotSigmas = 3, kScaleFactor = 0.005;
  static constexpr double kEarlyRefS = 1;
  static constexpr double kBiasSpanS = 10, kBiasMinSpanS = 2, kBiasFloor = 0.0005, kGapS = 0.5;

  LossGuard(Vio* vio, double gyroNoise, double gyroBiasWalk) : vio_(vio), gn_(gyroNoise), gw_(gyroBiasWalk) {}

  // Once per frame after the state machine: a tracked frame becomes the reference, any other
  // carries the attitude forward to t.
  // healthy: tracked by the probation criterion (RelocDriver::kProbationMapped mapped tracks, PnP
  // inlier ratio kProbationRatio); diagnosis of the reference attitude only.
  void endFrame(double t, bool tracking, const Pose& pose, bool healthy = true);

  struct Verdict {
    bool ok = true;
    const char* why = "";  // "position vs dead reckoning", "rotation vs gyro", "no prediction"
    double lossS = -1;
    double posCm = -1, posSigCm = -1;     // < 0: the position check did not run
    double rotDeg = -1, rotSigDeg = -1;   // < 0: the rotation check did not run
    double rotSigAltDeg = -1;             // sigma with the other s_bg measurement
    double rotEarlyDeg = -1;              // diagnosis: the rotation against R0early_
    double rotHealthyDeg = -1, healthyAgeS = -1;  // diagnosis: against the last healthy frame's attitude
    double turnedDeg = 0;                 // gyro rotation since the loss
    const char* rotState = "";            // why it did not: "horizon", "gyro gap", "no gyro", ...
  };
  // Judges a candidate camera pose at camera time t (this frame or an earlier one of the loss).
  Verdict check(double t, const Pose& P);
  // selfcheck: s_bg as measured at this loss's start, measured again now from the stored history.
  double remeasureBias() const {
    double span = 0;
    return measureBias(t0_ - kBiasSpanS, t0_, &span);
  }
  std::string describe(const Verdict& v) const;

  bool inLoss() const { return inLoss_; }

  // The scanner moved its world frame (X' = s R X, Scanner's transformMap): the stored attitudes
  // follow, or a measurement spanning the change would include its rotation.
  void transformWorld(const cv::Matx33d& R);

 private:
  struct Carried {
    double t;
    cv::Matx33d R;
    double turned;  // radians turned since the loss
  };
  bool attitudeAt(double t, Carried* c, const char** why);
  double sigmaDeg(double dt, double turned, double sbg) const;
  double measureBias(double ta, double tb, double* span) const;
  void beginLoss(double t);

  Vio* vio_;
  double gn_, gw_;
  bool haveRef_ = false, inLoss_ = false, valid_ = false, useB_ = false;
  double t0_ = -1, sbgA_ = 0, sbgB_ = 0;
  cv::Matx33d R0_;
  cv::Matx33d R0early_;      // diagnosis: the attitude at t0 from the tracked frame ~kEarlyRefS before it
  bool haveEarly_ = false;
  cv::Matx33d Rhealthy_, R0healthy_;  // diagnosis: the last healthy frame's attitude, and it carried to t0
  double tHealthy_ = -1, healthyAgeS_ = -1;
  bool haveHealthy0_ = false;
  std::deque<std::pair<double, cv::Matx33d>> hist_;  // tracked frames, last ~kBiasSpanS + 3 s
  std::vector<Carried> prop_;                         // the loss so far: carried attitude per frame
  bool off_ = false;  // SFM_RELOC_NO_DR
};

class RelocDriver {
 public:
  static constexpr int kEvery = 6, kEveryConfirm = 3, kCollect = 3, kConfirm = 3;
  static constexpr int kProbation = 15, kProbationMapped = 100;
  static constexpr double kProbationRatio = 0.7;
  static constexpr double kMaxRotDeg = 2, kMaxPosM = 0.05;
  static constexpr double kUpWindowS = 1.0, kMaxForceErr = 0.3;
  static constexpr int kShadowEvery = 30;
  static constexpr double kShadowAgeS = 20;

  RelocDriver(const Intrinsics& K, cv::Size size, const Config& cfg, const cv::Mat& valid, Vio* vio);
  ~RelocDriver();

  // The scanner's dead-reckoning guard (it updates it every frame); attempts must pass it.
  void setGuard(LossGuard* g) { guard_ = g; }

  // The scanner moved its world frame (X' = s R X). What this driver keeps in world coordinates
  // follows (probation's start pose, the path's last centre); map snapshots and chains of passes
  // from before it are dropped, and an answer to a query posted before it is discarded.
  // A mapper apply passes its live correction's translation too (X' = s R X + t).
  void transformWorld(double s, const cv::Matx33d& R, const cv::Vec3d& t = cv::Vec3d(0, 0, 0));

  void addKeyframe(int kf, double t, const cv::Mat& gray, std::vector<cv::Point2f> px, std::vector<int> ids) {
    q_.addKeyframe(kf, t, gray, std::move(px), std::move(ids));
  }

  struct Frame {
    int idx = -1;
    double t = -1;
    State state = State::Initializing;
    bool metric = false;
    bool canPost = false;    // the map is settled (no back end pending)
    Pose pose;               // this frame's pose when Tracking
    cv::Vec3d up = cv::Vec3d(0, 0, 0);  // FrameInput::up (logged only)
  };
  struct Accept {
    int frame = -1;
    double t = -1;
    Pose P;                            // at the query frame
    std::vector<int> ids;              // matched map points and their pixels in the query frame
    std::vector<cv::Point2f> px;
    std::vector<cv::Mat> pyr;          // the query frame's pyramid
    std::vector<int> kfs;              // keyframes holding the most inliers
  };
  // makeMap: a copy of the map (called on the tracking thread when a query needs one).
  bool step(const Frame& f, const cv::Mat& gray, const std::vector<cv::Mat>& pyr,
            const std::function<std::shared_ptr<RelocMap>()>& makeMap, Accept* out);
  // The scanner could not solve the frame from an accepted attempt.
  void installFailed(int frame, size_t followed, size_t inliers);
  void startProbation(int frame, double t, const Pose& P, size_t tracks);
  bool inProbation() const { return probation_ > 0; }
  // A window bundle adjustment after a whole-map relocalisation (SFM_RELOC_DEBUG).
  void logWindow(int kf, int cams, int anchors, int obs) const {
    if (debug_) std::printf("greloc window at kf %d: %d keyframes (%d old anchors), %d observations\n", kf, cams, anchors, obs);
  }
  // One tracked (or failed) frame on probation: -1 failed (back to Lost), 0 continue, 1 passed.
  int probationFrame(int frame, bool tracked, int mapped, int pnpN, int pnpInliers, double t, const Pose& P);

 private:
  struct Attempt {
    int frame;
    double t;
    Pose P;
  };
  // Motion between consecutive attempts against the IMU. *why: the failed test.
  bool agrees(const std::vector<Attempt>& c, std::string* why, double* rotDeg, double* posCm) const;
  void handle(const RelocResult& r, const Frame& f, Accept* out, bool* accepted);  // a Lost-mode answer
  void handleShadow(const RelocResult& r, const Frame& f);

  GlobalReloc q_;
  Vio* vio_;
  bool wait_ = true, debug_ = false, shadow_ = false;
  // In flight.
  bool shadowQuery_ = false;
  int collectAt_ = 0;
  std::vector<cv::Mat> qPyr_;
  Pose qTracked_;  // shadow: the tracked pose of the query frame
  bool qRevisit_ = false;
  cv::Vec3d qUp_ = cv::Vec3d(0, 0, 1);  // the query map's world up
  cv::Vec3d qUpSensor_ = cv::Vec3d(0, 0, 0);
  double qUpSensorDeg_ = -1;
  std::shared_ptr<RelocMap> episodeMap_;
  // Lost mode: the episode's first frame (-1: not Lost), the next post, the run of passes.
  int lostStart_ = -1, lostNext_ = 0;
  std::vector<Attempt> chain_;
  // Shadow mode's own schedule and run.
  int shNext_ = 0;
  std::vector<Attempt> shChain_;
  // The last Tracking frame's time (the dead-reckoning gate), and the tracked path since the last
  // acceptance (diagnosis).
  LossGuard* guard_ = nullptr;
  double lastAcceptT_ = -1, pathSinceAccept_ = 0;
  int lastAcceptFrame_ = -1;
  cv::Vec3d lastC_;
  bool haveLastC_ = false, xvDone_ = false;
  // Shadow passes, for the jump / smooth split of the wrong ones (in the destructor).
  struct ShadowPass {
    int frame;
    double t;
    cv::Vec3d dC;
    double yaw, tilt, cm, deg;
    int cls;
    bool confirmed;
  };
  std::vector<ShadowPass> shPasses_;
  // Probation.
  uint64_t epoch_ = 0, postEpoch_ = 0;  // transformWorld count; its value when the query in flight was posted
  int nStale_ = 0;
  int probation_ = 0;
  double probT0_ = -1;
  Pose probP0_;
  int probFrame0_ = -1;
  // Shadow counts: single-attempt passes and confirmed poses, correct / wrong / in between.
  int shAttempts_ = 0, shPass_[3] = {0, 0, 0}, shConfirmed_[3] = {0, 0, 0}, shRevisit_ = 0, shRevisitPass_ = 0,
      shRevisitConfirmed_ = 0;
  double shMs_ = 0;
  int shMsN_ = 0;
  int shSearched_ = 0;
  // Lost-mode counts.
  int nAttempts_ = 0, nPass_ = 0, nAccepted_ = 0, nProbationFailed_ = 0, nProbationPassed_ = 0;
  int nSearched_ = 0, nNegative_ = 0, nDrPos_ = 0, nDrRot_ = 0, nDrNone_ = 0;
  double msSum_ = 0, msMax_ = 0;
};

}  // namespace sfm
