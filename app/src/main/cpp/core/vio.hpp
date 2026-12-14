// The inertial half of the tracker: the IMU sample buffer, the camera-IMU time offset, the
// per-keyframe inertial state and preintegrations, visual-inertial initialisation and scale
// refinement, and pose propagation for prediction and coasting. It knows nothing of map points:
// the scanner builds the visual-inertial bundle adjustment from its map and the states here, and
// applies the similarity transforms this class asks for to the whole map.
//
// Life cycle (InertialState):
//  - Off: no samples yet (or IMU disabled; then the scanner never creates a Vio).
//  - Aligning: samples arriving. The map is visual-only with arbitrary scale. The gyro already
//    predicts each frame's rotation. At every keyframe the inertial-only initialiser (vi_init)
//    runs over the keyframes so far, and the first solution whose scale and gravity are well
//    determined is accepted (acceptInit in vio.cpp).
//  - Metric: the map has been scaled to metres and rotated so that gravity is -z. The scale and
//    gravity are refined by re-running the initialiser over a growing set of keyframes; when
//    that moves them the scanner rescales and re-levels everything again.
//
// Threading: addGyro/addAccel from any thread (guarded by a mutex); everything else on the
// tracking thread. The time offset search, the alignment and the refinement take 5-45 ms each,
// too long for a frame, and nothing needs their answers at once: they run on a worker thread
// owned by this class, on copies of their inputs. The tracking thread collects each answer at a
// fixed later point (a time offset kTdCollectFrames frames after it was started, an alignment or
// refinement when the scanner collects its keyframe's bundle adjustment, a few frames on) and
// waits only if it is not done by then. That keeps runs reproducible; in real time the work
// finishes long before, so no frame waits.
#pragma once

#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "imu.hpp"
#include "scanner.hpp"
#include "types.hpp"
#include "vi_init.hpp"
#include "vi_time_offset.hpp"

namespace sfm {

// The alignment solved again on each half of its keyframes (sharing the middle one): two
// independent estimates whose disagreement says how far the full solution can be trusted,
// whatever the noise model claims (the chi2-inflated sigmas assume the excess misfit is white;
// on real footage it is not, and they were 10-50 times too small on EuRoC V1_01's gravity).
struct SplitCheck {
  bool done = false;    // solved on both halves
  double scaleApart = 0, scaleSigma = 0;    // |log ratio| of the halves' scales, and its sigma
  double gravityApartDeg = 0, gravitySigmaDeg = 0;
  // Sigmas for the full solution that the halves support: each half's error is about
  // apart/sqrt(2), the full window's about half of apart.
  double honestScale(double modelSigma) const { return done ? std::max(modelSigma, 0.5 * scaleApart) : modelSigma; }
  double honestGravityDeg(double modelSigma) const {
    return done ? std::max(modelSigma, 0.5 * gravityApartDeg) : modelSigma;
  }
  // The halves disagree beyond their own 3 sigma.
  bool inconsistent() const { return done && (scaleApart > 3 * scaleSigma || gravityApartDeg > 3 * gravitySigmaDeg); }
};

class ImuLog;  // imu_log.hpp

class Vio {
 public:
  // Inertial record of one keyframe (indexed like the scanner's keyframes).
  struct Keyframe {
    double t = -1;                       // camera timestamp; < 0: unknown
    cv::Vec3d v = cv::Vec3d(0, 0, 0);    // IMU velocity in world, m/s (Metric only)
    cv::Vec3d bg = cv::Vec3d(0, 0, 0), ba = cv::Vec3d(0, 0, 0);
    bool hasState = false;               // v, bg, ba are estimates (Metric only)
    bool vSeeded = false;                // v came from propagation, not from an optimisation
    // Preintegration from this keyframe to the next one.
    enum Link { kNone, kPending, kValid, kBroken };
    Link link = kNone;
    ImuPreintegration next;
  };

  // A similarity the scanner must apply to every world coordinate: X' = s * R * X.
  struct Transform {
    double s = 1;
    cv::Matx33d R = cv::Matx33d::eye();
  };

  explicit Vio(const ImuConfig& cfg);
  ~Vio();
  Vio(const Vio&) = delete;
  Vio& operator=(const Vio&) = delete;

  void addGyro(double t, const cv::Vec3d& w);
  void addAccel(double t, const cv::Vec3d& a);

  // ---- tracking thread ----
  InertialState state() const;
  bool metric() const { return metric_; }
  double td() const { return td_; }
  const cv::Vec3d& gravity() const { return g_; }
  // The gravity the latest visual-inertial bundle adjustment estimated with the keyframe states
  // it stored (see gNav_).
  void setNavigationGravity(const cv::Vec3d& g) { gNav_ = g * (cv::norm(g_) / cv::norm(g)); }
  cv::Vec3d navigationGravity() const { return gNav_; }
  const ImuConfig& config() const { return cfg_; }

  // Once per frame with a valid timestamp: completes keyframe preintegrations whose samples
  // have arrived, re-estimates the time offset now and then, forgets old samples.
  void service(double tFrame);

  // Camera rotation from camera time t0 to t1 from the gyro alone: R = R_cw(t1) * R_cw(t0)^T.
  bool cameraRotation(double t0, double t1, cv::Matx33d* R) const;

  // ---- navigation (Metric) ----
  // Re-anchors propagation at keyframe `id` (after an optimisation) with its camera pose.
  void anchorAtKeyframe(int id, const Pose& P);
  // A visually tracked frame (camera time t): recorded for the time offset estimate and, once
  // Metric, made the anchor, with the velocity carried over by propagating the previous anchor.
  void trackedFrame(double t, const Pose& P);
  void dropAnchor() { haveAnchor_ = false; }
  bool haveAnchor() const { return haveAnchor_; }
  double anchorTime() const { return anchor_.t - td_; }  // camera clock
  // Camera pose at camera time t by propagating the anchor. posSigma (optional): 1-sigma
  // position uncertainty of the prediction, metres.
  bool predict(double t, Pose* P, double* posSigma = nullptr) const;

  // ---- whole-map relocalisation (reloc.hpp) ----
  // IMU deltas between camera times t0 < t1 at the current bias estimates.
  bool preintegrate(double t0, double t1, ImuPreintegration* p) const;
  // Up (against gravity) in camera coordinates at camera time t: the specific force over the
  // preceding `window` seconds, each sample carried into the frame at t by the gyro, accelerometer
  // bias removed, averaged. *forceErr: how far the mean force's magnitude is from g (m/s^2), large
  // when the hand accelerated on average over the window.
  bool upInCamera(double t, double window, cv::Vec3d* up, double* forceErr) const;
  // After a relocalisation, restarts propagation from two tracked frames (camera times t0 < t1,
  // map coordinates): the velocity at t1 from their positions and the IMU between them (as the
  // visual velocity update does), biases from the newest keyframe. Metric only.
  bool reanchor(double t0, const Pose& P0, double t1, const Pose& P1);

  // ---- keyframes ----
  std::vector<Keyframe> kf;
  // Limits a keyframe link is integrated with (completeLinks): the newest sample may be held
  // this long past an end, and no gap between samples may be longer.
  static constexpr double kLinkHoldS = 0.01, kLinkMaxGapS = 0.05;
  // S4a's ImuLog against the links here: every valid link integrated again from `log` over its
  // own span at its own linearisation biases. `identical`: bitwise equal in every delta,
  // Jacobian and covariance entry; the max* are the largest absolute differences otherwise.
  // Each valid link integrated again from the log over its own interval at its own
  // linearisation biases. A link Vio completed before the samples after its end had arrived
  // holds the newest sample at its end (kLinkHoldS) where the log interpolates: those differ in
  // the samples within kLinkHoldS + one sample of the end only (`newestEnd`); `interior`:
  // a sample further from the end differs (a fault). `endSpan`: the largest distance from the
  // end of a first differing sample.
  struct LinkCheck {
    int links = 0, identical = 0, failed = 0, newestEnd = 0, interior = 0;
    double maxRotRad = 0, maxVel = 0, maxPos = 0, maxJac = 0, maxCov = 0, endSpan = 0;
  };
  LinkCheck checkLinks(const ImuLog& log) const;
  // A new keyframe (id == kf.size()) at camera time t; links it to the previous one.
  // `P` is its camera pose: once Metric it seeds the velocity and biases by propagation.
  void addKeyframe(double t, const Pose& P);
  bool linkValid(int k) const { return k >= 0 && k + 1 < (int)kf.size() && kf[k].link == Keyframe::kValid; }
  // Re-integrates the links among keyframes [a, b] whose linearisation bias drifted.
  void relinearize(int a, int b);

  // ---- initialisation and refinement ----
  // At a keyframe (poses in current map coordinates, indexed by keyframe id; `depth`: median
  // scene depth in map units): starts, on the worker thread, the alignment over the keyframes so
  // far (Aligning) or a refinement of scale and gravity over the newest ones (Metric, every
  // second or fourth keyframe). The keyframe just added is not in it: its link is still pending.
  void startSolve(const std::vector<Pose>& poses, double depth);
  // Collects what startSolve started, waiting for it if need be; call before the next keyframe
  // is added. True if the map is to be transformed by *T: into metric, gravity-down coordinates
  // when the alignment is accepted (the keyframe states are then set), or a small rescale and
  // re-levelling from a refinement.
  bool finishSolve(Transform* T);
  // Applies a map transform to the states held here (velocities, gravity, anchor).
  void transform(const Transform& T);

  // ---- S4a global mapper (mapper.hpp) ----
  // A pass was applied: world coordinates moved by X' = s R X + t after its newest keyframe (the
  // anchor, the velocity fix and the tracked frames move with it; keyframe states are set by
  // the scanner), and the map's gravity is now g.
  void mapperApplied(double s, const cv::Matx33d& R, const cv::Vec3d& t, const cv::Vec3d& g);
  // Who owns scale and gravity (reviewer R8): the mapper from an applied pass, Vio again from a
  // refused one (rejected at the gate, a disagreeing confirmation pair, or the revisit detector).
  void setMapperOwns(bool owns) { mapperOwns_ = owns; }
  bool mapperOwns() const { return mapperOwns_; }
  // Refinements that currently contradict the Metric claim (0 or 1; see useRefinement).
  int contradictions() const { return contradictions_; }
  // The log scale ratio of the open contradiction (the first refinement that raised it).
  double contradictionLog() const { return contradictLog_; }

  // Whether the images rotate with the body closely enough for the visual-inertial bundle
  // adjustment, which ties every keyframe's camera orientation to the gyro at ~0.01 degree. A
  // stabilised stream's keyframe-to-keyframe rotations are 1-2 degrees off the gyro's (the
  // alignment measures it, InertialStatus::keyframeRelRotDeg); forcing them onto it moves
  // every observation by several pixels, the window's points are rejected as outliers and
  // tracking is lost. Then the map stays visual (plain bundle adjustment) and only scale and
  // gravity come from the IMU, through the alignment and its refinements, which take
  // orientation from the gyro. (EuRoC 0.03 degree, the Pixel unstabilised 0.05-0.2.)
  bool tightlyCoupled() const { return st_.keyframeRelRotDeg < kMaxTightRotDeg; }
  static constexpr double kMaxTightRotDeg = 0.5;
  // Alignment / refinement part of the status line (scanner.hpp); the scanner adds the rest.
  const InertialStatus& status() const { return st_; }
  // Sigma of the current log-scale (Metric), for diagnostics.
  double scaleSigma() const { return scaleSigma_; }
  bool debug() const { return debug_; }
  // Heap bytes held here (keyframe records with their preintegrated samples, the IMU buffer,
  // the tracked frames kept for the time offset), for memory accounting.
  size_t memoryBytes() const;
  // Gyro bias used for prediction (the estimate while Aligning, the anchor's once Metric).
  cv::Vec3d gyroBias() const { return metric_ && haveAnchor_ ? anchor_.bg : bgEst_; }

 private:
  std::vector<ImuSample> samples(double t0, double t1, double accelHold) const;
  // Body state at IMU time t from `in` (holding the last sample up to maxHold past the data).
  bool propagateTo(const ImuState& in, double t, double maxHold, ImuState* out) const;
  void completeLinks(double tFrame);
  void startTimeOffset(double tFrame);
  void collectTimeOffset(double tFrame);
  void startInit(const std::vector<Pose>& poses, double depth);
  void startRefine(const std::vector<Pose>& poses, double depth);
  bool acceptInit(Transform* T);
  bool useRefinement(Transform* T);
  // Worker thread (created on first use).
  void post(std::function<void()> job);
  void waitFor(const bool& done);
  void workerLoop();
  // Longest run of valid links ending at the newest keyframe whose link is decided: keyframe
  // ids [*a, *b]. False if fewer than minKfs.
  bool chain(int maxKfs, int minKfs, int* a, int* b) const;

  // Fills the solver part of st_ from an initialisation or refinement result.
  void noteResult(const ViInitResult& r, int a, int b, const SplitCheck& sc = SplitCheck());

  // initOptions plus the lever-arm prior when the configured lever arm is unknown (zero).
  ViInitOptions options(double depthMetres) const;
  bool leverUnknown_ = false, leverAdopted_ = false;

  ImuConfig cfg_;
  InertialStatus st_;
  mutable std::mutex mu_;  // guards buf_
  ImuBuffer buf_;
  bool any_ = false;       // a sample has arrived (tracking thread's view)

  double td_ = 0;
  cv::Vec3d bgEst_ = cv::Vec3d(0, 0, 0);  // gyro bias for prediction while Aligning
  bool metric_ = false;
  cv::Vec3d g_ = cv::Vec3d(0, 0, -9.81);  // the map's gravity (levelled to -z by every transform)
  // Gravity for propagation (prediction, coasting, new keyframes' velocities). The window
  // bundle adjustment re-estimates gravity with the velocities it stores, 0.5-0.9 deg (up to
  // 2.8) from the map's on phone2 and EuRoC; propagating those velocities with the map's
  // gravity instead adds 9.81 m/s2 x sin(0.9 deg) = 0.15 m/s2 of phantom acceleration, 0.3 m
  // over a 2 s coast. The map's level stays with the alignment and its refinements (the
  // scanner's contract: z up), which judge their evidence over 40 keyframes, not 9.
  cv::Vec3d gNav_ = cv::Vec3d(0, 0, -9.81);
  double scaleSigma_ = 1;
  int lastRefineKf_ = -1;
  // Refinements that contradict the Metric claim (see useRefinement): how many in a row, the
  // newest keyframe of the first, and its log scale.
  int contradictions_ = 0, contradictFirstB_ = -1;
  int claimB_ = -1;  // newest keyframe of the alignment that made the Metric claim
  // S4a (reviewer R8): the global mapper owns the map's scale and gravity from an applied pass
  // until a pass is refused (the scanner's setOwner). While it does, a refinement only monitors:
  // it neither transforms the map nor withdraws the Metric claim (a contradiction stays counted
  // and withdraws once the mapper has applied two further passes, or at the first refinement after
  // ownership returns; the scanner returns it at once for a contradiction beyond the mapper's
  // scale bound). While Vio owns, refinement and withdrawal are the mapper-off code path.
  bool mapperOwns_ = false;
  int mapperApplied_ = 0, contradictApplied_ = 0;  // applied passes so far; and when the contradiction was raised
  double contradictLog_ = 0;
  bool testErrorUsed_ = false;  // ImuConfig::testScaleError applied

  // Previous initialisation attempt (consistency test).
  bool prevOk_ = false;
  double prevScale_ = 0, prevSigma_ = 0;

  // Navigation anchor: body state at a time on the IMU clock.
  bool haveAnchor_ = false;
  ImuState anchor_;
  // The anchor's velocity is not observed by a frame's pose: trackedFrame carries it forward by
  // integrating the accelerometer. Its last fix (a keyframe's optimised state, or a visual
  // velocity update) was at velFix_.t (IMU clock) with variance velVar_ (m2/s2 per axis); open
  // loop since then its error grows by the specific force error times the time since. velFix_
  // keeps the body pose of that fix for the next visual update (same map coordinates: it is
  // reset at every keyframe anchor and moved by transform()).
  ImuState velFix_;
  double velVar_ = 1;
  double velocitySigma(double tImu) const;

  // Tracked frames (camera time, pose) for the time offset estimate.
  std::deque<TimedPose> frames_;
  double lastTdRun_ = -1e9;
  bool tdKnown_ = false;
  int tdAgreed_ = 0;
  bool debug_ = false;
  int frameCount_ = 0;  // service() calls

  std::mutex jobMu_;  // guards the job queue and the *Done_ flags and results below
  std::condition_variable jobCv_;
  std::deque<std::function<void()>> jobs_;
  bool stop_ = false;
  std::thread worker_;
  // Time offset search in flight.
  bool tdRunning_ = false, tdDone_ = false;
  int tdCollectAt_ = 0;
  TimeOffsetResult tdRes_;
  double tdMs_ = 0;
  // Alignment in flight, over keyframes [initA_, initB_], started at time offset initTd_.
  bool initRunning_ = false, initDone_ = false;
  int initA_ = 0, initB_ = 0;
  double initTd_ = 0;
  ViInitResult initRes_;
  std::vector<ImuPreintegration> initPre_;
  SplitCheck initSplit_;
  double initMs_ = 0;
  // Refinement in flight, over keyframes [refA_, refB_].
  bool refRunning_ = false, refDone_ = false;
  int refA_ = 0, refB_ = 0;
  ViInitResult refRes_;
  SplitCheck refSplit_;
  double refMs_ = 0;
};

}  // namespace sfm
