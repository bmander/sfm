#include "scanner.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <thread>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include "ba.hpp"
#include "bundle.hpp"
#include "closure.hpp"
#include "control.hpp"
#include "mesh.hpp"
#include "dense.hpp"
#include "imu_log.hpp"
#include "mapper.hpp"
#include "reloc.hpp"  // S2.5

#include <random>
#include "vi_ba.hpp"
#include "vio.hpp"

namespace sfm {
namespace {

struct Obs {
  int kf;
  cv::Point2f px;
};

struct MapPoint {
  cv::Vec3d X;
  cv::Vec3b bgr;
  std::vector<Obs> obs;  // in keyframe order
  bool bad = false;
};

// A corner followed from frame to frame. Until it has a map point it collects its keyframe
// observations in `obs`, waiting for enough parallax to triangulate.
struct Track {
  cv::Point2f px;    // position in the current frame
  cv::Point2f kfPx;  // position in the last keyframe (or the bootstrap reference frame)
  int mp = -1;
  int kf = -1;       // the keyframe that last observed its map point through this track
  std::vector<Obs> obs;
};

// One background thread running jobs in order, created on first use.
class Worker {
 public:
  ~Worker() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    if (t_.joinable()) t_.join();
  }
  void post(std::function<void()> job) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      jobs_.push_back(std::move(job));
    }
    if (!t_.joinable()) t_ = std::thread([this] { loop(); });
    cv_.notify_all();
  }
  // Blocks until every job posted so far has run.
  void wait() {
    std::unique_lock<std::mutex> lk(mu_);
    cv_.wait(lk, [&] { return jobs_.empty() && !busy_; });
  }

 private:
  void loop() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
      cv_.wait(lk, [&] { return stop_ || !jobs_.empty(); });
      if (stop_) return;
      std::function<void()> job = std::move(jobs_.front());
      jobs_.pop_front();
      busy_ = true;
      lk.unlock();
      job();
      lk.lock();
      busy_ = false;
      cv_.notify_all();
    }
  }
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::function<void()>> jobs_;
  bool busy_ = false, stop_ = false;
  std::thread t_;
};

struct Keyframe {
  int id = 0, frameIdx = 0;
  Pose pose;
  cv::Mat gray, colorHalf;  // released once dense stereo no longer needs them
  std::vector<int> mps;     // map points observed here (may include bad ones)
  // Dense stereo result. zgrid/idx are half-resolution maps of this keyframe's raw depth and of
  // the entry in `open` each cell produced; they are dropped once two newer keyframes have used
  // them for cross-checking (the keyframe leaves denseRecent).
  //  - open: the points while the keyframe is in denseRecent, in its camera coordinates as they
  //    were at the merge, support in Vertex::a. Later keyframes' stereo raises the support.
  //  - frozen: on leaving denseRecent the points without support are dropped and the rest are
  //    frozen here, shared with every snapshot and never written again (see DenseChunk).
  // Neither is rescaled when the map is: f is the keyframe's cumulative scale (1 at creation,
  // multiplied by every transformMap's s), f0 its value at the merge, so a stored point x is at
  // f / f0 * x in the keyframe's camera now. zgrid alone is rescaled in place: it is compared
  // with later keyframes' depths in integrateDense, in current units, and is never handed out.
  cv::Mat zgrid, idx;
  std::vector<Vertex> open;
  std::shared_ptr<const std::vector<Vertex>> frozen;
  uint64_t denseVersion = 0;  // changes with the points (0: none yet)
  double f = 1, f0 = 1;
  bool hasDense() const { return frozen || !open.empty(); }
};

template <class T>
T percentile(std::vector<T>& v, double q) {
  size_t k = std::min(v.size() - 1, (size_t)(q * (v.size() - 1) + 0.5));
  std::nth_element(v.begin(), v.begin() + k, v.end());
  return v[k];
}

inline cv::Vec3d row3(const cv::Matx33d& R) { return cv::Vec3d(R(2, 0), R(2, 1), R(2, 2)); }

// Half-resolution cell of a full-resolution pixel coordinate (cell k covers pixels 2k, 2k+1).
// Rotation angle of R, radians.
inline double rotAngle(const cv::Matx33d& R) {
  return std::acos(std::min(1.0, std::max(-1.0, 0.5 * (R(0, 0) + R(1, 1) + R(2, 2) - 1))));
}

inline int halfCell(double px) { return (int)std::floor(px * 0.5 + 0.25); }

cv::Vec3b colorAt(const cv::Mat& colorHalf, cv::Point2f px) {
  int x = std::min(std::max(halfCell(px.x), 0), colorHalf.cols - 1);
  int y = std::min(std::max(halfCell(px.y), 0), colorHalf.rows - 1);
  return colorHalf.at<cv::Vec3b>(y, x);
}

// Midpoint triangulation of one correspondence. Fails on low parallax, on points behind either
// camera and on reprojection error above maxReproj pixels.
bool triangulate(const Intrinsics& K, const Pose& Pa, const Pose& Pb, cv::Point2f pa,
                 cv::Point2f pb, double cosMinAngle, double maxReproj, cv::Vec3d& X) {
  cv::Vec3d da = Pa.R.t() * cv::Vec3d((pa.x - K.cx) / K.fx, (pa.y - K.cy) / K.fy, 1.0);
  cv::Vec3d db = Pb.R.t() * cv::Vec3d((pb.x - K.cx) / K.fx, (pb.y - K.cy) / K.fy, 1.0);
  da *= 1.0 / cv::norm(da);
  db *= 1.0 / cv::norm(db);
  double b = da.dot(db);
  if (b > cosMinAngle) return false;
  cv::Vec3d Ca = Pa.center(), Cb = Pb.center(), w = Ca - Cb;
  double dd = da.dot(w), e = db.dot(w), denom = 1.0 - b * b;
  double sa = (b * e - dd) / denom, sb = (e - b * dd) / denom;
  if (sa <= 0 || sb <= 0) return false;
  X = 0.5 * (Ca + sa * da + Cb + sb * db);
  cv::Point2d ua, ub;
  if (!project(K, Pa, X, ua) || !project(K, Pb, X, ub)) return false;
  return cv::norm(ua - cv::Point2d(pa)) < maxReproj && cv::norm(ub - cv::Point2d(pb)) < maxReproj;
}

inline Vertex vertex(const cv::Vec3d& X, uint8_t r, uint8_t g, uint8_t b) {
  return Vertex{(float)X[0], (float)X[1], (float)X[2], r, g, b, 255};
}

// ---- inertial tuning (only used with an IMU) ----
// Reprojection noise for the visual-inertial bundle adjustment, pixels at 640 wide: sets how
// much the IMU factors may pull the keyframes away from the image evidence.
constexpr double kViPixelSigma = 1.0;
// Bias prior on the first keyframe of the window, about its last estimate: how fast the
// window's biases may move away from the past (rad/s, m/s^2).
constexpr double kGyroBiasPrior = 1e-3, kAccelBiasPrior = 0.02;

// Coasting gives up after this long or when the dead-reckoned position is this uncertain.
constexpr double kMaxCoastS = 2.0, kMaxCoastSigma = 0.15;

}  // namespace

struct Scanner::Impl {
  Intrinsics K;
  cv::Size size;
  Config cfg;
  double s = 1;  // pixel-threshold scale
  cv::Matx33d Kmat;
  cv::Size kltWin;
  double cosMinTri = 1;

  // ---- tracking thread only ----
  State state = State::Initializing;
  int frameIdx = -1;
  std::vector<cv::Mat> prevPyr;
  std::vector<Track> tracks;
  Pose curPose;
  cv::Mat refGray, refColor;  // bootstrap reference frame
  cv::Vec3d refUp = cv::Vec3d(0, 0, 0);
  int refFrame = -1, refTrackCount = 0, lastInitTry = -100;
  int framesSinceKf = 0, mappedAtKf = 0;
  // Relocalisation targets: the last few keyframes' images and mapped corners, newest last. More
  // than one, because the last keyframe is often the worst view to come back to: one taken
  // while the lens was being covered (dark, flat), or in the blur that ended tracking.
  struct RelocTarget {
    std::vector<cv::Mat> pyr;
    std::vector<cv::Point2f> pts;
    std::vector<int> mps;
    cv::Mat small;  // 160x120 float, for the global shift
    double mean = 0;  // mean grey level
    Pose pose;        // the keyframe's pose when taken (S2.5: its depth range)
  };
  std::deque<RelocTarget> reloc;
  static constexpr size_t kRelocTargets = 8;
  int relocTry = 0;
  double prevMean = -1;  // previous frame's mean grey level
  cv::Vec3d lastKfCenter = cv::Vec3d(0, 0, 0);
  cv::Mat hann;
  std::vector<int> ptStamp;
  int stamp = 0;

  // ---- inertial, tracking thread only; null without an IMU (see vio.hpp) ----
  std::unique_ptr<Vio> vio;
  // S2.5 whole-map relocalisation (reloc.hpp); null without an IMU or with SFM_NO_GLOBAL_RELOC.
  // After vio: destroyed first.
  std::unique_ptr<RelocDriver> greloc;
  std::unique_ptr<LossGuard> guard;  // dead reckoning across a loss, for both relocalisations (S2.5)
  int pnpN = 0, pnpInliers = 0;  // the last estimatePose's mapped tracks and RANSAC inliers
  // Set by the first whole-map relocalisation: from then on the window's bundle adjustment also
  // takes every older observation of its points, from keyframes held fixed, so a window that
  // re-observes an old part of the map is held by it (otherwise nothing fixes its gauge).
  bool relocAnchors = false;
  // S4a: the scan's whole raw IMU record (imu_log.hpp), kept only with the mapper on (or for
  // the host's SFM_IMULOG_CHECK, which compares it with Vio's links at finish()).
  std::unique_ptr<ImuLog> imuLog;
  double frameT = -1, prevFrameT = -1;  // timestamps of this frame and the previous one
  double refT = -1;                     // and of the bootstrap reference frame
  double coastFrom = -1;                // when the pose being coasted on was last seen
  // This frame's motion according to the IMU.
  struct Prediction {
    bool rot = false;      // R: camera rotation since the previous frame, from the gyro
    cv::Matx33d R = cv::Matx33d::eye();
    // The rotation the image is expected to make (see RotPredictors): R itself with a camera
    // that turns with the body, something else when the stream is stabilised. Used for the KLT
    // and PnP starting points only, never as a measurement.
    cv::Matx33d Rimg = cv::Matx33d::eye();
    cv::Matx33d cand[3];   // the candidates (RotPredictors), for scoring once the pose is known
    bool candOk[3] = {false, false, false};
    bool pose = false;     // P: predicted camera pose
    bool inertial = false; // P was propagated from a metric state (position included); else
                           // it is the previous pose turned by R
    Pose P;
    double sigma = 0;      // position uncertainty of an inertial P, metres
  } pred;
  // Which predictor of the image's frame-to-frame rotation to trust for the KLT starting points.
  // A camera rigidly attached to the IMU turns exactly with the gyro. A stabilised phone stream
  // does not: its orientation is a smoothed copy of the body's (host `vicheck` measures it), so
  // during a quick pan the image lags the gyro by degrees, and KLT started where the gyro says
  // converges on the wrong slat of a periodic texture (blinds) and passes the forward-backward
  // check with the same offset; mapped points then dwindle and tracking is lost (seen on real
  // recordings where visual-only tracking never fails). The candidates, scored every tracked
  // frame against the rotation the pose solver then finds (running mean of the angle error):
  //   0: the gyro rotation;
  //   1: the gyro plus the previous frame's image-minus-gyro rotation (a stabiliser's correction
  //      changes smoothly, so its last rate is a good guess of the next);
  //   2: the previous frame's image rotation (constant angular velocity, no gyro).
  // The gyro is used unless another candidate is clearly better.
  struct RotPredictors {
    bool havePrev = false;                 // the previous frame pair was tracked, with a gyro rotation
    cv::Matx33d prevVis, prevGyro;         // that pair's image and gyro rotations
    double err[3] = {0, 0, 0};             // running mean angle error, radians
    int n = 0;                             // frames scored
    int use = 0;
  } rp;
  Pose prevPose;          // the previous frame's pose, when it was tracked
  bool prevTracked = false;

  // ---- the map: guarded by mapMu. The tracking thread is the only writer (keyframe poses and
  // lists, map points, and the dense fields, which it fills from the dense worker's results), so
  // it reads without the lock and takes it to write; other threads take it to read.
  mutable std::mutex mapMu;
  std::deque<Keyframe> kfs;
  std::vector<MapPoint> pts;
  cv::Vec3d up = cv::Vec3d(-1, 0, 0);
  std::deque<int> denseRecent;  // keyframes that still hold zgrid/idx
  int imagesReleased = 0;
  // Per keyframe: the product of every rescale of its dense result since the keyframe was made,
  // times scaleTotal then (a dense job records its keyframe's when it reads the poses, and its
  // result is scaled by the ratio when it is stored). Without the mapper every entry equals
  // scaleTotal; a mapper pass rescales keyframes individually.
  std::vector<double> denseF;
  double scaleTotal = 1;   // product of every rescale so far (dense results computed before
                           // one are scaled to match)
  uint64_t mapEpoch = 0;       // transformMap count
  uint64_t denseVersions = 0;  // last Keyframe::denseVersion handed out
  bool metricMap = false;  // coordinates are metres, z up

  mutable std::mutex liveMu;
  Pose livePose;
  bool haveLive = false;
  FramePose lastFrame;
  InertialStatus istat;  // guarded by liveMu

  // ---- status ----
  std::atomic<int> aState{0}, aTracks{0}, aMapped{0}, aKfs{0}, aSparse{0}, aDense{0}, aInertial{0};
  std::atomic<bool> finished{false}, quit{false};

  // ---- dense worker (see enqueueDense) ----
  struct DenseJob {
    int id = -1, collectAt = 0;
    // Inputs, copied on the tracking thread when the job is made.
    int partner = -1;
    Pose Pi, Pj;
    cv::Mat gi, gj;
    double zNear = 0, zFar = 0, scaleThen = 1;
    // Output, written by the worker; `done` under qMu.
    bool done = false, ok = false;
    cv::Mat xyz;
  };
  std::mutex qMu;
  std::condition_variable qCv;
  std::deque<std::shared_ptr<DenseJob>> queue;      // for the worker, oldest first
  std::deque<std::shared_ptr<DenseJob>> denseJobs;  // tracking thread: made, not yet collected
  std::atomic<int> densePending{0};                 // denseJobs.size(), for status()
  bool denseBusy = false;
  std::thread denseThread;

  // ---- publisher ----
  mutable std::mutex pubMu;
  std::condition_variable pubCv;
  bool mapDirty = false, liveDirty = false, building = false;
  std::shared_ptr<const Snapshot> current;
  uint64_t version = 0;
  std::thread pubThread;
  // What the map snapshots cost, for memoryReport(): the map lock's hold in buildSnapshot, the
  // vertices copied under it, and the bytes a viewer that took every snapshot would upload (new
  // or changed chunks, plus the sparse points when they changed).
  struct FeedBuild {
    double holdMs = 0;
    size_t copied = 0, bytes = 0, sparseBytes = 0;
    bool epochChanged = false;
  };
  struct Feed {
    size_t builds = 0, bytes = 0, sparseBytes = 0, copiedMax = 0, epochBuilds = 0, epochDenseBytes = 0,
           epochDenseMax = 0;
    std::vector<float> holdMs;
    void add(const FeedBuild& b) {
      builds++;
      bytes += b.bytes;
      sparseBytes += b.sparseBytes;
      copiedMax = std::max(copiedMax, b.copied);
      if (b.epochChanged) {
        epochBuilds++;
        epochDenseBytes += b.bytes - b.sparseBytes;
        epochDenseMax = std::max(epochDenseMax, b.bytes - b.sparseBytes);
      }
      holdMs.push_back((float)b.holdMs);
    }
  };
  mutable std::mutex feedMu;
  Feed feed;

  // ---- keyframe back end (tracking thread; see startBackend) ----
  // A keyframe's bundle adjustment in flight: its problem (built from the map on the tracking
  // thread), solved in place on `backWorker`, and what is needed to store the answer.
  struct Backend {
    bool pending = false;
    int kf = -1;          // the keyframe it was started at (the newest until it is collected)
    int collectAt = 0;    // frameIdx at which to collect it, if no keyframe comes first
    bool inertial = false, solve = false, first = false;
    BAProblem p;          // visual
    ViBAProblem vp;       // visual-inertial
    ViBAResult vres;
    int a0 = 0, n = 0, w0 = 0, oldest = 0;
    double td = 0;
    std::vector<char> linkWasValid;  // visual-inertial: per keyframe k, link k valid when started
    std::vector<int> ids, kfOf, camOf;
    double ms = 0;
  } be;
  Worker backWorker;  // after `be`, which its job writes: destroyed (joined) first

  // ---- S4a global mapper (mapper.hpp; Config::mapper, off by default) ----
  // A pass is posted at a keyframe insertion (tracking thread) on a copy of the map up to
  // keyframe ks, solved on mapWorker, and collected at a later insertion: on the host (denseWait,
  // the reproducible mode) at the kMapperCollectAfter-th insertion after posting, waiting for it
  // if need be; in the app at the first insertion after it is done, never waiting.
  struct MapperRun {
    bool enabled = false;
    bool running = false;
    std::atomic<bool> done{false};
    int lastKs = -1;           // ks of the last pass posted
    int insertionsSince = 0;   // keyframe insertions since it was posted
    MapperJob job;
    MapperResult res;
    MapperOptions opt;
    int passes = 0, refused = 0, rejected = 0, applied = 0, unmerged = 0;
    double ms = 0;             // the last pass's solve
    int lastHold = 0;          // unassociated revisit pairs that held the last pass (0: not held)
    int claim = 0;             // Vio's withdrawals when the running pass was posted (its claim)
    std::vector<Vio::Transform> since;  // map transforms (transformMap) while the pass ran
    int discarded = 0;         // passes not judged: ran across a withdrawal, or a gross contradiction open
    MapperGatePrev lastApplied;  // the outlier guard's reference (gate condition 5)
    std::vector<std::string> reasons;  // of rejected passes
    double maxLiveT = 0, maxLiveR = 0;  // invariant (2): largest live-pose move against the newest keyframe
    // Fuzz (host, SFM_MAPPER_FUZZ=seed; brief s4a3): collection after a random 1-10 keyframe
    // insertions, also at random frames before or after the back end's collection, and a
    // quarter of the passes skipped. Deterministic for a seed.
    bool fuzz = false;
    std::mt19937 rng;
    int collectAfter = 5, skipped = 0, fuzzCollects = 0;
    bool relocSinceApply = false;  // a relocalisation since the last applied pass (wide gate)
    // Condition 3's confirmation: a passed result with a scale change over 3%, waiting for the
    // next pass to agree within 1%.
    bool pending = false;
    double pendingScale = 1;
    int confirmations = 0, disagreements = 0, awaiting = 0;
    bool ownerMapper = false;  // see setOwner
    int switches = 0;
  } mapr;
  Worker mapWorker;  // after `mapr`, which its job writes: destroyed (joined) first
  static constexpr int kMapperMinNewKfs = 10, kMapperCollectAfter = 5;
  // ---- control points (control.hpp; Config::control). Tracking thread only. ----
  struct ControlPoint {
    std::vector<ControlView> views;  // at most kControlViews, from different directions
    int lastSeen = -1;               // frame it was last followed or found in
    int nextTry = 0, fails = 0;      // not looked for before this frame; misses in a row
    float error = 1;                 // standard deviation of its position over the distance it was first seen at (updateConfidence)
    float info = 0;                  // and the information behind it, per squared pixel: the best so far
    bool flat = false;               // merged into the surface around it, which is flat: no corner of it
    int merges = 0;                  // so often so far
    enum { Open, On, Off } surface = Open;  // against the surface, at the last keyframe that saw it: not covered or unsure
    int copy = -1, copyN = 0;        // another point's track was found at the same place, so often in a row
  };
  std::vector<ControlPoint> ctl;     // per map point (pts), grown as needed
  Config::Control ctlMode = Config::Control::Off;
  std::vector<ControlMark> marks;    // this frame's
  ControlStatus cstat;
  std::deque<std::array<int, 3>> ctlRecent;  // (frame, searched, found), the last second
  std::vector<cv::Vec3d> ctlX;       // this frame's found points and positions, with their ids
  std::vector<cv::Point2f> ctlPx;
  std::vector<int> ctlId;
  int ctlWideAt = -1000;             // frame of the last wide search
  int ctlDriftN = 0;                 // frames in a row that agreed on a drift (driftFrom)
  Pose ctlDrift;                     // the last one's corrected pose relative to the tracked one
  std::unique_ptr<Mesh> mesh;        // written by the tracking thread under mapMu
  // A rebuild of the surface in flight, on a copy of what it needs.
  struct MeshJob {
    bool pending = false;
    int at = 0;                // frame it was started at
    std::atomic<bool> done{false};
    Mesh::Input in;
    Mesh::Output out;
    std::vector<std::array<int, 2>> renamed;  // points merged since: (from, to)
    double scale = 1;                         // and the map's change of coordinates since
    cv::Matx33d turn;
  } mjob;
  Worker meshWorker;                 // after `mjob`, which its job writes: destroyed (joined) first
  std::vector<std::shared_ptr<std::vector<uchar>>> kfPhoto;  // every keyframe's colour image, JPEG; filled on meshWorker
  std::vector<std::vector<cv::Mat>> kfLevels;  // every keyframe's image at 1/2, 1/4 and 1/8 size
  std::vector<cv::Point2f> meshPx;   // this frame's triangles in view
  int ctlHeld = 0;                   // keyframes put off while a drift is being confirmed
  static constexpr int kControlViews = 4, kControlMinObs = 3;
  static constexpr double kControlApart = 21;  // pixels between control points (640 wide)

  // Held by processFrame, and by finish() to collect the last back end: the app calls finish()
  // from its UI thread while frames may still be in processFrame on the camera's.
  std::mutex trackMu;

  Impl(const Intrinsics& K_, cv::Size size_, const Config& cfg_) : K(K_), size(size_), cfg(cfg_) {
    s = size.width / 640.0;
    if (cfg.distortion[0] != 0 || cfg.distortion[1] != 0 || cfg.distortion[2] != 0 || cfg.distortion[3] != 0 ||
        cfg.distortion[4] != 0)
      makeUndistortMaps();
    Kmat = K.K();
    int w = std::max(9, (int)std::lround(cfg.kltWindow * s)) | 1;
    kltWin = cv::Size(w, w);
    cosMinTri = std::cos(cfg.minTriangulationDeg * CV_PI / 180.0);
    cv::createHanningWindow(hann, cv::Size(160, 120), CV_32F);
    auto empty = std::make_shared<Snapshot>();
    empty->points = std::make_shared<std::vector<Vertex>>();
    current = empty;
    if (cfg.imu.enabled) vio.reset(new Vio(cfg.imu));
    ctlMode = cfg.control;
    mesh.reset(new Mesh(K, size));
    if (const char* e = std::getenv("SFM_CONTROL")) ctlMode = (Config::Control)std::atoi(e);  // host: 0 off, 1 show, 2 use
    if (vio) guard.reset(new LossGuard(vio.get(), cfg.imu.gyroNoise, cfg.imu.gyroBiasWalk));  // S2.5
    if (vio && !std::getenv("SFM_NO_GLOBAL_RELOC")) {
      greloc.reset(new RelocDriver(K, size, cfg, undistValid, vio.get()));  // S2.5
      greloc->setGuard(guard.get());
    }
    // SFM_MAPPER=1 (host) turns the mapper on as Config::mapper.enabled does.
    mapr.enabled = vio && (cfg.mapper.enabled || std::getenv("SFM_MAPPER") != nullptr);
    if (mapr.enabled && std::getenv("SFM_MAPPER_FUZZ")) {
      mapr.fuzz = true;
      mapr.rng.seed((unsigned)std::strtoul(std::getenv("SFM_MAPPER_FUZZ"), nullptr, 10));
    }
    if (vio && (mapr.enabled || std::getenv("SFM_IMULOG_CHECK"))) imuLog.reset(new ImuLog());
    pubThread = std::thread([this] { publishLoop(); });
    if (cfg.dense) denseThread = std::thread([this] { denseLoop(); });
  }

  ~Impl() {
    quit = true;
    {
      std::lock_guard<std::mutex> lk(qMu);
    }
    {
      std::lock_guard<std::mutex> lk(pubMu);
    }
    qCv.notify_all();
    pubCv.notify_all();
    if (denseThread.joinable()) denseThread.join();
    if (pubThread.joinable()) pubThread.join();
    mapWorker.wait();  // finishMapper's jobs use all of the scanner
  }

  // ------------------------------------------------------------------ front end

  // Frames with lens distortion (Config::distortion): maps onto the pinhole image with the same
  // intrinsics, for the full frame and the half-size colour, and the mask of the pinhole image's
  // pixels that a sensor pixel reaches (shrunk by the detection border).
  cv::Mat undistMap[2], undistMapHalf[2], undistValid;
  void makeUndistortMaps() {
    const cv::Mat D(1, 5, CV_64F, const_cast<double*>(cfg.distortion));
    const cv::Matx33d Kf(K.fx, 0, K.cx, 0, K.fy, K.cy, 0, 0, 1);
    cv::initUndistortRectifyMap(Kf, D, cv::noArray(), Kf, size, CV_16SC2, undistMap[0], undistMap[1]);
    // Half size: pixel centres at (u + 0.5) / 2 - 0.5.
    const cv::Matx33d Kh(K.fx / 2, 0, (K.cx + 0.5) / 2 - 0.5, 0, K.fy / 2, (K.cy + 0.5) / 2 - 0.5, 0, 0, 1);
    cv::initUndistortRectifyMap(Kh, D, cv::noArray(), Kh, cv::Size(size.width / 2, size.height / 2), CV_16SC2,
                                undistMapHalf[0], undistMapHalf[1]);
    cv::Mat ones(size, CV_8U, cv::Scalar(255));
    cv::remap(ones, undistValid, undistMap[0], undistMap[1], cv::INTER_NEAREST, cv::BORDER_CONSTANT, 0);
    const int bd = (int)std::lround(12 * s);
    cv::erode(undistValid, undistValid, cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2 * bd + 1, 2 * bd + 1)));
  }
  cv::Mat undistort(const cv::Mat& img, bool half) const {
    cv::Mat out;
    const cv::Mat* m = half ? undistMapHalf : undistMap;
    cv::remap(img, out, m[0], m[1], cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar::all(0));
    return out;
  }

  // ---- rolling shutter (Config::readoutS) ----
  // This frame's map from straightened to captured pixels (CV_32FC2), empty when the frame is used
  // as captured (global shutter, no IMU, or the camera hardly turned during the readout).
  cv::Mat rsMap, rsBuf;  // rsMap is this frame's (rsBuf's data) or empty
  int rsFrames = 0;         // frames straightened
  double rsMaxPx = 0;        // the largest shift applied
  // Row v of the image is read (v / h - 0.5) readoutS after mid-readout, with the camera turned
  // by then: the pixel a straightened pixel comes from is its ray, turned by the gyro from
  // mid-readout to the time of the row it lands on.
  void makeRsMap() {
    static const bool off = std::getenv("SFM_NO_STRAIGHTEN") != nullptr;
    rsMap.release();
    if (off || !vio || cfg.readoutS <= 0 || frameT < 0) return;
    constexpr int N = 8;  // rotations on 2N+1 rows, linear in between
    cv::Vec3d th[2 * N + 1];
    for (int k = 0; k <= 2 * N; k++) {
      const double dt = (0.5 * k / N - 0.5) * cfg.readoutS;
      th[k] = cv::Vec3d(0, 0, 0);
      if (k == N) continue;
      cv::Matx33d R;
      if (!vio->cameraRotation(std::min(frameT, frameT + dt), std::max(frameT, frameT + dt), &R)) return;
      cv::Vec3d r;
      cv::Rodrigues(R, r);
      th[k] = dt > 0 ? r : -r;
    }
    // Solved on a grid (every 32 px across, every 2nd row down) and interpolated between. The
    // shift has kinks down the image (the rotation is linear between the 2N + 1 rows), so the
    // rows' interpolation errs in proportion to their step: at most 0.03 px at 2 rows, measured
    // over a whole scan (0.12 px at 8), against 0.5 px of tracking noise; every row costs 1.5 ms
    // a frame, every 2nd 0.9 ms.
    const int W = size.width, H = size.height, step = 32, nc = (W - 1) / step + 2, rstep = 2;
    const int nr = (H - 1 + rstep - 1) / rstep + 1;  // grid rows; the last is row H - 1
    auto gridY = [&](int r) { return std::min(H - 1, r * rstep); };
    std::vector<cv::Point2f> G((size_t)nr * nc), g(nc);
    double maxD = 0;
    for (int r = 0; r < nr; r++) {
      const int y = gridY(r);
      const double Y = (y - K.cy) / K.fy;
      for (int c = 0; c < nc; c++) {
        const double x = c * step, X = (x - K.cx) / K.fx;
        double u = x, v = y;
        for (int it = 0; it < 3; it++) {
          const double q = std::min(2.0 * N, std::max(0.0, v / H * 2 * N));
          const int k = std::min(2 * N - 1, (int)q);
          const cv::Vec3d w = th[k] + (q - k) * (th[k + 1] - th[k]);
          // R X for a rotation of a few hundredths of a radian, to second order.
          const cv::Vec3d rv(X, Y, 1), a = w.cross(rv), p = rv + a + 0.5 * w.cross(a);
          u = K.fx * p[0] / p[2] + K.cx;
          v = K.fy * p[1] / p[2] + K.cy;
        }
        G[(size_t)r * nc + c] = cv::Point2f((float)u, (float)v);
        if (x < W) maxD = std::max(maxD, std::hypot(u - x, v - y));
      }
    }
    if (maxD < 0.1) return;  // not worth a resampling
    rsBuf.create(size, CV_32FC2);  // kept between frames: no 2.4 MB allocation each frame
    for (int y = 0; y < H; y++) {
      const int r = std::min(nr - 2, y / rstep), y0 = gridY(r), y1 = gridY(r + 1);
      const float t = (float)(y - y0) / (float)(y1 - y0);
      for (int c = 0; c < nc; c++) g[c] = G[(size_t)r * nc + c] * (1 - t) + G[(size_t)(r + 1) * nc + c] * t;
      cv::Point2f* o = rsBuf.ptr<cv::Point2f>(y);
      for (int c = 0; c + 1 < nc; c++) {
        const cv::Point2f a = g[c], d = (g[c + 1] - g[c]) * (1.f / step);
        for (int x = c * step, e = std::min(W, x + step), j = 0; x < e; x++, j++) o[x] = a + d * (float)j;
      }
    }
    rsFrames++;
    rsMaxPx = std::max(rsMaxPx, maxD);
    rsMap = rsBuf;
  }
  cv::Mat straighten(const cv::Mat& img, bool half) const {
    cv::Mat out;
    if (!half) {
      cv::remap(img, out, rsMap, cv::noArray(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
      return out;
    }
    cv::Mat m;
    cv::resize(rsMap, m, cv::Size(size.width / 2, size.height / 2), 0, 0, cv::INTER_AREA);
    m = (m + cv::Scalar(0.5, 0.5)) * 0.5 - cv::Scalar(0.5, 0.5);
    cv::remap(img, out, m, cv::noArray(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
    return out;
  }
  // A straightened pixel's place in the frame as captured, for drawing on it.
  cv::Point2f captured(const cv::Point2f& p) const {
    if (rsMap.empty()) return p;
    const int x = std::min(size.width - 1, std::max(0, (int)std::lround(p.x)));
    const int y = std::min(size.height - 1, std::max(0, (int)std::lround(p.y)));
    return p + rsMap.at<cv::Point2f>(y, x) - cv::Point2f((float)x, (float)y);
  }

  cv::Mat makeColor(const FrameInput& in, const cv::Mat& gray) {
    cv::Mat c;
    if (in.colorHalf) c = in.colorHalf();
    if (!undistMap[0].empty() && c.type() == CV_8UC3 && c.cols == size.width / 2 && c.rows == size.height / 2)
      c = undistort(c, true);
    if (!rsMap.empty() && c.type() == CV_8UC3 && c.cols == size.width / 2 && c.rows == size.height / 2)
      c = straighten(c, true);
    if (c.empty() || c.type() != CV_8UC3 || c.cols != size.width / 2 || c.rows != size.height / 2) {
      cv::Mat g;
      cv::resize(gray, g, cv::Size(size.width / 2, size.height / 2), 0, 0, cv::INTER_AREA);
      cv::cvtColor(g, c, cv::COLOR_GRAY2BGR);
    }
    return c;
  }

  // Adds corners in the parts of the image no track covers. kfId >= 0 records the detection as
  // the new tracks' first keyframe observation.
  void detect(const cv::Mat& gray, int kfId) {
    int need = cfg.maxTracks - (int)tracks.size();
    if (need < 20) return;
    const int bd = (int)std::lround(12 * s);
    cv::Mat mask(size, CV_8U, cv::Scalar(0));
    mask(cv::Rect(bd, bd, size.width - 2 * bd, size.height - 2 * bd)).setTo(255);
    if (!undistValid.empty()) mask &= undistValid;
    const double minDist = cfg.minFeatureDistance * s;
    for (const Track& t : tracks) cv::circle(mask, t.px, (int)std::lround(minDist), 0, -1);
    std::vector<cv::Point2f> corners;
    cv::goodFeaturesToTrack(gray, corners, need, 0.005, minDist, mask, 3);
    for (const cv::Point2f& p : corners) {
      Track t;
      t.px = t.kfPx = p;
      if (kfId >= 0) t.obs.push_back({kfId, p});
      tracks.push_back(std::move(t));
    }
  }

  bool inside(const cv::Point2f& p) const {
    const float bd = (float)(6 * s);
    if (!(p.x >= bd && p.y >= bd && p.x < size.width - bd && p.y < size.height - bd)) return false;
    // Undistorted frames: not in (or next to) the part no sensor pixel reaches. The valid mask is
    // shrunk by 12 px; this test allows 6 px of that back.
    if (!undistValid.empty()) {
      const int x = (int)p.x, y = (int)p.y, h = (int)std::lround(6 * s);
      return undistValid.at<uchar>(std::max(0, y - h), std::max(0, x - h)) ||
             undistValid.at<uchar>(std::min(size.height - 1, y + h), std::min(size.width - 1, x + h)) ||
             undistValid.at<uchar>(std::max(0, y - h), std::min(size.width - 1, x + h)) ||
             undistValid.at<uchar>(std::min(size.height - 1, y + h), std::max(0, x - h));
    }
    return true;
  }

  // Follows every track from the previous frame into this one; drops the ones that fail the
  // forward-backward check. With an IMU prediction each search starts where the corner is
  // expected to be, which is what keeps quick wrist turns trackable.
  //
  // If that start loses most of the tracks, or most of the mapped ones, in one frame, the
  // failed ones are searched again from simpler starts: the pixel turned by the rotation alone
  // (when the first start projected map points through a predicted metric pose), then where
  // the corner was (the visual-only search). Each track keeps the first search that passes.
  // A prediction can be wrong in ways the search cannot recover from: on a stabilised stream
  // the image does not turn as the gyro says, and over periodic texture (blinds, tiles) a start
  // a few pixels off converges on the neighbouring stripe; a predicted position that is off
  // (EuRoC V1_01 at 88 s: 287 mapped corners, 16 followed) loses the mapped corners while the
  // unmapped ones, started from the rotation, survive. PnP's RANSAC rejects any wrong matches.
  void trackKLT(const std::vector<cv::Mat>& pyr) {
    if (tracks.empty() || prevPyr.empty()) return;
    const size_t n = tracks.size();
    std::vector<cv::Point2f> p0(n), p1(n);
    for (size_t i = 0; i < n; i++) p0[i] = tracks[i].px;
    std::vector<char> good(n, 0);
    const cv::TermCriteria crit(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01);
    const double fb = cfg.fbThreshold * s;
    // Searches the tracks not yet followed, from the given starts (none: from where they were).
    auto search = [&](const std::vector<cv::Point2f>* start) {
      std::vector<size_t> idx;
      for (size_t i = 0; i < n; i++)
        if (!good[i]) idx.push_back(i);
      if (idx.empty()) return;
      const size_t m = idx.size();
      std::vector<cv::Point2f> a(m), g(m), q, back;
      for (size_t j = 0; j < m; j++) {
        a[j] = p0[idx[j]];
        g[j] = start ? (*start)[idx[j]] : a[j];
      }
      std::vector<uchar> st, st2;
      std::vector<float> err;
      q = g;
      cv::calcOpticalFlowPyrLK(prevPyr, pyr, a, q, st, err, kltWin, cfg.kltLevels, crit,
                               cv::OPTFLOW_USE_INITIAL_FLOW);
      back.resize(m);
      for (size_t j = 0; j < m; j++) back[j] = a[j] + (q[j] - g[j]);
      cv::calcOpticalFlowPyrLK(pyr, prevPyr, q, back, st2, err, kltWin, cfg.kltLevels, crit,
                               cv::OPTFLOW_USE_INITIAL_FLOW);
      for (size_t j = 0; j < m; j++)
        if (st[j] && st2[j] && cv::norm(back[j] - a[j]) <= fb && inside(q[j])) {
          good[idx[j]] = 1;
          p1[idx[j]] = q[j];
        }
    };
    auto mostlyFailed = [&] {
      size_t all = 0, ok = 0, mapped = 0, okMapped = 0;
      for (size_t i = 0; i < n; i++) {
        all++;
        ok += good[i];
        if (tracks[i].mp >= 0) {
          mapped++;
          okMapped += good[i];
        }
      }
      return (all >= 50 && ok < all / 2) || (mapped >= 30 && okMapped < mapped / 2);
    };
    if (pred.rot || pred.inertial) {
      const std::vector<cv::Point2f> guess = predictedPositions(true);
      search(&guess);
      if (mostlyFailed()) {
        if (pred.inertial && pred.rot) {
          const std::vector<cv::Point2f> rot = predictedPositions(false);
          search(&rot);
        }
        search(nullptr);
      }
    } else {
      search(nullptr);
    }
    size_t k = 0;
    for (size_t i = 0; i < n; i++) {
      if (!good[i]) continue;
      tracks[i].px = p1[i];
      if (k != i) tracks[k] = std::move(tracks[i]);
      k++;
    }
    tracks.resize(k);
  }

  // Where each track should be in this frame: its map point projected into the predicted pose
  // when that pose has a metric position, else its pixel turned by the gyro rotation (the
  // rotation's homography K R K^-1, exact for distant points and good for near ones over a frame).
  // useMap false: the rotation alone, for every track.
  std::vector<cv::Point2f> predictedPositions(bool useMap) const {
    std::vector<cv::Point2f> out(tracks.size());
    const float lo = (float)(-0.25 * size.width), hi = (float)(1.25 * size.width);
    for (size_t i = 0; i < tracks.size(); i++) {
      const Track& t = tracks[i];
      out[i] = t.px;
      cv::Point2d uv;
      if (useMap && pred.inertial && t.mp >= 0 && !pts[t.mp].bad && project(K, pred.P, pts[t.mp].X, uv) &&
          uv.x > lo && uv.x < hi && uv.y > lo && uv.y < hi) {
        out[i] = cv::Point2f((float)uv.x, (float)uv.y);
      } else if (pred.rot) {
        const cv::Vec3d y = pred.Rimg * cv::Vec3d((t.px.x - K.cx) / K.fx, (t.px.y - K.cy) / K.fy, 1.0);
        if (y[2] > 0.1) out[i] = cv::Point2f((float)(K.fx * y[0] / y[2] + K.cx), (float)(K.fy * y[1] / y[2] + K.cy));
      }
    }
    return out;
  }

  double medianFlowSinceKf(bool mappedOnly) const {
    std::vector<float> d;
    d.reserve(tracks.size());
    for (const Track& t : tracks)
      if (!mappedOnly || t.mp >= 0) d.push_back((float)cv::norm(t.px - t.kfPx));
    if (d.empty()) return 0;
    return percentile(d, 0.5);
  }

  // ------------------------------------------------------------------ bootstrap

  void setReference(const FrameInput& in, const cv::Mat& gray) {
    tracks.clear();
    detect(gray, -1);
    refGray = gray;
    refColor = makeColor(in, gray);
    refUp = in.up;
    refT = frameT;
    refFrame = frameIdx;
    refTrackCount = (int)tracks.size();
    lastInitTry = frameIdx;
  }

  void initStep(const FrameInput& in, const cv::Mat& gray, const std::vector<cv::Mat>& pyr) {
    const int n = (int)tracks.size();
    if (n < std::max(cfg.minInitTracks, (int)(0.4 * refTrackCount)) || frameIdx - refFrame > 150) {
      setReference(in, gray);
      return;
    }
    if (medianFlowSinceKf(false) < cfg.initParallaxPx * s) return;
    if (frameIdx - lastInitTry < 3) return;
    lastInitTry = frameIdx;
    tryInitialize(in, gray, pyr);
  }

  bool tryInitialize(const FrameInput& in, const cv::Mat& gray, const std::vector<cv::Mat>& pyr) {
    const int n = (int)tracks.size();
    std::vector<cv::Point2f> p0(n), p1(n);
    for (int i = 0; i < n; i++) {
      p0[i] = tracks[i].kfPx;
      p1[i] = tracks[i].px;
    }
    const cv::Mat Kcv(Kmat);
    cv::Mat mask;
    cv::Mat E = cv::findEssentialMat(p0, p1, Kcv, cv::RANSAC, 0.999, 1.0 * s, 1000, mask);
    if (E.cols != 3 || E.rows < 3) return false;
    if (E.rows > 3) E = E.rowRange(0, 3).clone();
    if (cv::countNonZero(mask) < cfg.minInitPoints) return false;
    cv::Mat R, t;
    if (cv::recoverPose(E, p0, p1, Kcv, R, t, mask) < cfg.minInitPoints) return false;
    R.convertTo(R, CV_64F);
    t.convertTo(t, CV_64F);

    BAProblem p;
    p.K = K;
    p.huber = cfg.baHuberPx * s;
    p.cams.resize(2);
    p.cams[1].R = cv::Matx33d(R.ptr<double>());
    p.cams[1].t = cv::Vec3d(t.ptr<double>());
    p.camFixed = {1, 0};
    std::vector<int> owner;
    const double maxErr = cfg.outlierPx * s;
    for (int i = 0; i < n; i++) {
      if (!mask.at<uchar>(i)) continue;
      cv::Vec3d X;
      if (!triangulate(K, p.cams[0], p.cams[1], p0[i], p1[i], cosMinTri, maxErr, X)) continue;
      int j = (int)p.pts.size();
      p.pts.push_back(X);
      p.obs.push_back({0, j, cv::Point2d(p0[i])});
      p.obs.push_back({1, j, cv::Point2d(p1[i])});
      owner.push_back(i);
    }
    if ((int)p.pts.size() < cfg.minInitPoints) return false;
    bundleAdjust(p, 15);
    if (std::getenv("SFM_TRACK_DEBUG")) {
      // Diagnosis: the two-view rotation against the gyro's, and the parallax left once the
      // gyro rotation is taken out of the flow.
      cv::Matx33d Rg;
      const bool g = vio && vio->cameraRotation(refT, frameT, &Rg);
      std::vector<float> raw, derot;
      for (int i = 0; i < n; i++) {
        raw.push_back((float)cv::norm(p1[i] - p0[i]));
        if (!g) continue;
        const cv::Vec3d r = Rg * cv::Vec3d((p0[i].x - K.cx) / K.fx, (p0[i].y - K.cy) / K.fy, 1.0);
        const cv::Point2f q((float)(K.fx * r[0] / r[2] + K.cx), (float)(K.fy * r[1] / r[2] + K.cy));
        derot.push_back((float)cv::norm(p1[i] - q));
      }
      std::printf("bootstrap frames %d-%d: two-view rotation %.2f deg, gyro %.2f deg, apart %.2f deg; median flow %.1f px, "
                  "without the gyro rotation %.1f px; %zu points\n",
                  refFrame, frameIdx, rotAngle(p.cams[1].R) * 180 / CV_PI, g ? rotAngle(Rg) * 180 / CV_PI : -1.0,
                  g ? rotAngle(Rg.t() * p.cams[1].R) * 180 / CV_PI : -1.0, percentile(raw, 0.5),
                  derot.empty() ? -1.0 : percentile(derot, 0.5), p.pts.size());
    }

    std::vector<char> keep(p.pts.size(), 0);
    int good = 0;
    for (size_t j = 0; j < p.pts.size(); j++) {
      cv::Point2d u0, u1;
      if (!project(K, p.cams[0], p.pts[j], u0) || !project(K, p.cams[1], p.pts[j], u1)) continue;
      const int i = owner[j];
      if (cv::norm(u0 - cv::Point2d(p0[i])) > maxErr || cv::norm(u1 - cv::Point2d(p1[i])) > maxErr)
        continue;
      keep[j] = 1;
      good++;
    }
    if (good < cfg.minInitPoints) return false;

    cv::Mat color = makeColor(in, gray);
    {
      std::lock_guard<std::mutex> lk(mapMu);
      kfs.emplace_back();
      kfs.emplace_back();
      denseF.assign(2, scaleTotal);
      Keyframe& k0 = kfs[0];
      Keyframe& k1 = kfs[1];
      k0.id = 0;
      k0.frameIdx = refFrame;
      k0.gray = refGray;
      k0.colorHalf = refColor;
      k1.id = 1;
      k1.frameIdx = frameIdx;
      k1.pose = p.cams[1];
      k1.gray = gray;
      k1.colorHalf = color;
      for (Track& tr : tracks) tr.obs.assign(1, Obs{1, tr.px});
      for (size_t j = 0; j < p.pts.size(); j++) {
        if (!keep[j]) continue;
        Track& tr = tracks[owner[j]];
        MapPoint mp;
        mp.X = p.pts[j];
        mp.bgr = colorAt(color, tr.px);
        mp.obs = {Obs{0, tr.kfPx}, Obs{1, tr.px}};
        const int id = (int)pts.size();
        pts.push_back(std::move(mp));
        k0.mps.push_back(id);
        k1.mps.push_back(id);
        tr.mp = id;
        tr.obs.clear();
      }
      for (Track& tr : tracks) tr.kfPx = tr.px;
      if (cv::norm(refUp) > 0.5) up = refUp * (1.0 / cv::norm(refUp));
    }
    curPose = p.cams[1];
    state = State::Tracking;
    if (vio) {
      vio->addKeyframe(refT, Pose());
      vio->addKeyframe(frameT, curPose);
    }
    refGray.release();
    refColor.release();
    detect(gray, 1);
    rememberKeyframe(gray, pyr);
    if (greloc) greloc->addKeyframe(1, frameT, gray, reloc.back().pts, reloc.back().mps);  // S2.5
    markDirty(true);
    enqueueDense(1);
    return true;
  }

  // ------------------------------------------------------------------ per-frame pose

  // Camera pose from the tracks that have map points. Drops the tracks that disagree.
  bool estimatePose() {
    std::vector<cv::Point3f> obj;
    std::vector<cv::Point2f> img;
    std::vector<int> who;
    for (size_t i = 0; i < tracks.size(); i++) {
      const Track& t = tracks[i];
      if (t.mp < 0 || pts[t.mp].bad) continue;
      const cv::Vec3d& X = pts[t.mp].X;
      obj.emplace_back((float)X[0], (float)X[1], (float)X[2]);
      img.push_back(t.px);
      who.push_back((int)i);
    }
    const int n = (int)obj.size();
    if (n < 12) return false;
    const Pose& guess = pred.pose ? pred.P : curPose;
    // Relocalising (Lost or Coasting), the last pose can be far off (2 s of dead reckoning, or
    // wherever tracking stopped), and RANSAC's iterative solves started from it can settle on
    // a wrong minimum: phone2/173318 followed 636 corners after the blackout and still failed
    // every frame to the end. There the minimal solves start from nothing.
    const bool useGuess = state == State::Tracking || state == State::Initializing;
    cv::Mat rvec, tvec(guess.t);
    cv::Rodrigues(cv::Mat(guess.R), rvec);
    tvec = tvec.clone();
    std::vector<int> inl;
    const double thr = cfg.pnpReprojPx * s;
    bool ok = false;
    try {
      ok = cv::solvePnPRansac(obj, img, cv::Mat(Kmat), cv::noArray(), rvec, tvec, useGuess, 100,
                              (float)thr, 0.99, inl, useGuess ? cv::SOLVEPNP_ITERATIVE : cv::SOLVEPNP_EPNP);
      if (ok && !useGuess && (int)inl.size() >= 6) {
        // Refine on the inliers (EPnP's own answer is not least-squares in the image).
        std::vector<cv::Point3f> o2;
        std::vector<cv::Point2f> i2;
        for (int k : inl) {
          o2.push_back(obj[k]);
          i2.push_back(img[k]);
        }
        cv::solvePnP(o2, i2, cv::Mat(Kmat), cv::noArray(), rvec, tvec, true, cv::SOLVEPNP_ITERATIVE);
      }
    } catch (const cv::Exception&) {
      ok = false;
    }
    pnpN = n;  // S2.5 (probation)
    pnpInliers = ok ? (int)inl.size() : 0;
    static const bool dbg = std::getenv("SFM_TRACK_DEBUG") != nullptr;
    if (!ok || (int)inl.size() < std::max(12, (int)(0.3 * n))) {
      if (dbg && state == State::Tracking) {
        int near = 0;  // how many the guess itself already explains
        for (int k = 0; k < n; k++) {
          cv::Point2d uv;
          near += project(K, guess, pts[tracks[who[k]].mp].X, uv) && cv::norm(uv - cv::Point2d(img[k])) < 4 * thr;
        }
        std::printf("pose failed frame %d: %d mapped, ransac %s, %zu inliers, %d within %.0f px of the guess\n", frameIdx,
                    n, ok ? "ok" : "failed", inl.size(), near, 4 * thr);
      }
      return false;
    }
    cv::Mat R;
    cv::Rodrigues(rvec, R);
    Pose P;
    P.R = cv::Matx33d(R.ptr<double>());
    P.t = cv::Vec3d(tvec.ptr<double>());

    std::vector<char> dead(tracks.size(), 0);
    int alive = 0;
    for (int k = 0; k < n; k++) {
      cv::Point2d uv;
      const Track& t = tracks[who[k]];
      if (!project(K, P, pts[t.mp].X, uv) || cv::norm(uv - cv::Point2d(t.px)) > 2 * thr)
        dead[who[k]] = 1;
      else
        alive++;
    }
    if (alive < 12) return false;
    size_t k = 0;
    for (size_t i = 0; i < tracks.size(); i++) {
      if (dead[i]) continue;
      if (k != i) tracks[k] = std::move(tracks[i]);
      k++;
    }
    tracks.resize(k);
    curPose = P;
    return true;
  }

  void setLive() {
    {
      std::lock_guard<std::mutex> lk(liveMu);
      livePose = curPose;
      haveLive = true;
    }
    markDirty(false);
  }

  // The current frame's pose came from the map.
  void onTracked() {
    setLive();
    if (vio) vio->trackedFrame(frameT, curPose);
  }

  int mappedCount() const {
    int m = 0;
    for (const Track& t : tracks) m += t.mp >= 0;
    return m;
  }

  // Median angle, over the mapped tracks, between the rays from the last keyframe's camera and
  // from the current camera to the map point: how much new depth information this view adds.
  double medianParallaxSinceKf() const {
    const cv::Vec3d C = curPose.center();
    std::vector<float> a;
    a.reserve(tracks.size());
    for (const Track& t : tracks) {
      if (t.mp < 0) continue;
      const cv::Vec3d u = pts[t.mp].X - lastKfCenter, v = pts[t.mp].X - C;
      const double c = u.dot(v) / std::max(1e-12, cv::norm(u) * cv::norm(v));
      a.push_back((float)std::acos(std::min(1.0, std::max(-1.0, c))));
    }
    if (a.empty()) return 0;
    return percentile(a, 0.5) * 180.0 / CV_PI;
  }

  // A keyframe is due when the camera has moved enough to add parallax, when the image has
  // shifted enough that new corners are needed, or when many mapped features have been lost.
  bool wantKeyframe() {
    if (++framesSinceKf < cfg.minKfGap) return false;
    if (medianParallaxSinceKf() > cfg.kfParallaxDeg) return true;
    const double flow = medianFlowSinceKf(true), need = cfg.kfFlowPx * s;
    if (flow > need) return true;
    return mappedCount() < 0.6 * mappedAtKf && flow > 0.2 * need;
  }

  // ------------------------------------------------------------------ mapping

  // Must hold mapMu. Turns an unmapped track into a map point if its first and latest keyframe
  // observations have enough parallax.
  void triangulateTrack(Track& tr, Keyframe& kf) {
    const Obs a = tr.obs.front(), b = tr.obs.back();
    const double maxErr = cfg.outlierPx * s;
    cv::Vec3d X;
    if (!triangulate(K, kfs[a.kf].pose, kf.pose, a.px, b.px, cosMinTri, maxErr, X)) return;
    MapPoint mp;
    mp.X = X;
    mp.bgr = colorAt(kf.colorHalf, b.px);
    const int id = (int)pts.size();
    for (const Obs& o : tr.obs) {
      cv::Point2d uv;
      if (!project(K, kfs[o.kf].pose, X, uv) || cv::norm(uv - cv::Point2d(o.px)) > maxErr) continue;
      mp.obs.push_back(o);
      kfs[o.kf].mps.push_back(id);
    }
    pts.push_back(std::move(mp));
    tr.mp = id;
    std::vector<Obs>().swap(tr.obs);
  }

  // The map points seen by keyframes w0 and later: the bundle adjustment window's points.
  std::vector<int> windowPoints(int w0) {
    if (ptStamp.size() < pts.size()) ptStamp.resize(pts.size() + 1024, 0);
    stamp++;
    std::vector<int> ids;
    for (int k = w0; k < (int)kfs.size(); k++)
      for (int id : kfs[k].mps)
        if (!pts[id].bad && ptStamp[id] != stamp) {
          ptStamp[id] = stamp;
          ids.push_back(id);
        }
    return ids;
  }

  // Must hold mapMu. Stores the window's adjusted points (the keyframe poses already stored) and
  // removes observations, from keyframe `oldest` on, that still do not fit.
  void storeWindowPoints(const std::vector<int>& ids, const std::vector<cv::Vec3d>& X, int oldest) {
    const double maxErr = cfg.outlierPx * s;
    static const bool dbg = std::getenv("SFM_TRACK_DEBUG") != nullptr;
    int nowBad = 0;
    for (size_t j = 0; j < ids.size(); j++) {
      MapPoint& mp = pts[ids[j]];
      mp.X = X[j];
      nowBad -= mp.bad;
      size_t k = 0;
      for (size_t i = 0; i < mp.obs.size(); i++) {
        const Obs& o = mp.obs[i];
        cv::Point2d uv;
        if (o.kf >= oldest &&
            (!project(K, kfs[o.kf].pose, mp.X, uv) || cv::norm(uv - cv::Point2d(o.px)) > maxErr))
          continue;
        mp.obs[k++] = o;
      }
      mp.obs.resize(k);
      if (k < 2) mp.bad = true;
      nowBad += mp.bad;
    }
    if (dbg) std::printf("ba store frame %d: %zu points, %d dropped as outliers\n", frameIdx, ids.size(), nowBad);
  }

  // ------------------------------------------------------------------ keyframe back end
  //
  // At a keyframe the window's bundle adjustment (visual, or visual-inertial once Metric) and
  // the inertial alignment or refinement (vio.hpp) used to run on the tracking thread: 25-45 ms
  // of a 33 ms frame at p50-p99 on phone2 (up to 100 ms under load), so every keyframe frame
  // overran. Now the problem is built from the map here (a copy; the tracking thread is the only
  // writer of the map, so nothing changes under it) and solved on backWorker, the alignment or
  // refinement on the Vio's worker, while tracking carries on against the unrefined map. The
  // answer is collected kBackendFrames frames later, or before the next keyframe if that comes
  // first, and waited for only if not done by then: a fixed point, so a replay is reproducible.
  // Nothing moves the map in between (only a collection does), so the answer applies as is.
  // SFM_BACKEND_FRAMES overrides the delay for diagnosis (0: collected at once, as before).
  static constexpr int kBackendFrames = 4;

  // S2.5: once relocAnchors is set, the (at most 16) keyframes older than `oldest` that observe the
  // most of the window's points; the window's bundle adjustment holds them fixed.
  std::vector<char> relocAnchorKfs(const std::vector<int>& ids, int oldest) const {
    std::vector<char> ok(kfs.size(), 0);
    if (!relocAnchors) return ok;
    std::vector<int> cnt(kfs.size(), 0);
    for (int id : ids)
      for (const Obs& o : pts[id].obs)
        if (o.kf < oldest) cnt[o.kf]++;
    std::vector<int> order;
    for (int k = 0; k < oldest && k < (int)kfs.size(); k++)
      if (cnt[k] > 0) order.push_back(k);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return cnt[a] > cnt[b]; });
    for (size_t i = 0; i < order.size() && i < 16; i++) ok[order[i]] = 1;
    return ok;
  }

  // Fills be.p with the bundle adjustment of the last cfg.baWindow keyframes and the points they
  // see; older keyframes that see those points hold the gauge. False if there is nothing to do.
  bool buildBA() {
    const int n = (int)kfs.size();
    be.w0 = std::max(0, n - cfg.baWindow);
    be.oldest = be.w0 - 2 * cfg.baWindow;
    be.ids = windowPoints(be.w0);
    if (be.ids.empty()) return false;
    BAProblem& p = be.p;
    p = BAProblem();
    p.K = K;
    p.huber = cfg.baHuberPx * s;
    std::vector<int> camOf(n, -1);
    be.kfOf.clear();
    auto cam = [&](int kf) {
      if (camOf[kf] < 0) {
        camOf[kf] = (int)p.cams.size();
        p.cams.push_back(kfs[kf].pose);
        p.camFixed.push_back(kf < be.w0 || kf == 0);
        be.kfOf.push_back(kf);
      }
      return camOf[kf];
    };
    const std::vector<char> anchor = relocAnchorKfs(be.ids, be.oldest);  // S2.5
    for (size_t j = 0; j < be.ids.size(); j++) {
      const MapPoint& mp = pts[be.ids[j]];
      p.pts.push_back(mp.X);
      for (const Obs& o : mp.obs)
        if (o.kf >= be.oldest || anchor[o.kf]) p.obs.push_back({cam(o.kf), (int)j, cv::Point2d(o.px)});
    }
    if (relocAnchors && greloc) greloc->logWindow(be.kf, (int)p.cams.size(), (int)std::count(anchor.begin(), anchor.end(), 1), (int)p.obs.size());
    return true;
  }

  // Stores a solved be.p: the window's keyframe poses and points; then removes observations
  // that still do not fit.
  void applyBA() {
    const BAProblem& p = be.p;
    if (std::getenv("SFM_VIO_DEBUG"))
      std::printf("vio: ba kf %d-%d: %zu obs [%.1f ms]\n", be.w0, be.kf, p.obs.size(), be.ms);
    std::lock_guard<std::mutex> lk(mapMu);
    for (size_t c = 0; c < p.cams.size(); c++)
      if (!p.camFixed[c]) kfs[be.kfOf[c]].pose = p.cams[c];
    storeWindowPoints(be.ids, p.pts, be.oldest);
  }

  // ------------------------------------------------------------------ inertial (vio.hpp)

  // buildBA once the map is metric: the same window, points and anchoring keyframes, plus the
  // IMU between the window's keyframes (vi_ba.hpp). Each window keyframe also has a velocity
  // and biases. The keyframe just before the window joins with its pose fixed when an IMU
  // factor links it to the window: velocity and biases then continue from the past through
  // that factor and a bias prior, rather than being pinned by the stiff bias random walk to a
  // fully fixed keyframe. Older keyframes only anchor points.
  bool buildViBA() {
    Vio& V = *vio;
    const int n = be.n = (int)kfs.size();
    // The window is cfg.baWindow keyframes. On phone2 173050, where the map's scale drifts to
    // x0.85 against the IMU late in the run, widening it to 3.5 s did not reduce that drift
    // (local-scale misfit 3.9 sigma against 3.7 with 8 keyframes), nor did 16 keyframes (3.6).
    const int w0 = be.w0 = std::max(0, n - cfg.baWindow);
    const int oldest = be.oldest = w0 - 2 * cfg.baWindow;
    be.ids = windowPoints(w0);
    if (be.ids.empty()) return false;
    const std::vector<int>& ids = be.ids;
    const int a0 = be.a0 = w0 > 0 && V.linkValid(w0 - 1) && V.kf[w0 - 1].hasState ? w0 - 1 : w0;
    std::vector<char> seen(n, 0);
    const std::vector<char> anchor = relocAnchorKfs(ids, oldest);  // S2.5
    for (int id : ids)
      for (const Obs& o : pts[id].obs)
        if (o.kf >= oldest || anchor[o.kf]) seen[o.kf] = 1;

    ViBAProblem& p = be.vp;
    p = ViBAProblem();
    p.K = K;
    p.imu = V.config();
    p.gravity = V.gravity();
    p.huber = cfg.baHuberPx * s;
    p.pixelSigma = kViPixelSigma * s;
    p.refineGravity = true;
    std::vector<int>& camOf = be.camOf;
    camOf.assign(n, -1);
    be.kfOf.clear();
    for (int k = relocAnchors ? 0 : std::max(0, oldest); k < a0; k++) {  // S2.5
      if (!seen[k]) continue;
      ViKeyframe f;
      f.t = V.kf[k].t;
      f.pose = kfs[k].pose;
      f.poseFixed = f.speedBiasFixed = true;
      f.inertial = false;
      camOf[k] = (int)p.kfs.size();
      be.kfOf.push_back(k);
      p.kfs.push_back(f);
    }
    const int first = (int)p.kfs.size();
    for (int k = a0; k < n; k++) {
      const Vio::Keyframe& r = V.kf[k];
      ViKeyframe f;
      f.t = r.t;
      f.pose = kfs[k].pose;
      f.v = r.v;
      f.bg = r.bg;
      f.ba = r.ba;
      f.poseFixed = k < w0 || k == 0;
      // Nothing constrains the velocity of a keyframe with no IMU factor on either side.
      const bool linked = (k > a0 && V.linkValid(k - 1)) || (k + 1 < n && V.linkValid(k));
      f.speedBiasFixed = !r.hasState || !linked;
      camOf[k] = (int)p.kfs.size();
      be.kfOf.push_back(k);
      p.kfs.push_back(f);
    }
    p.preint.resize(p.kfs.size() - 1);
    be.linkWasValid.assign(n, 0);
    for (int k = a0; k + 1 < n; k++)
      if (V.linkValid(k)) {
        p.preint[camOf[k]] = V.kf[k].next;
        be.linkWasValid[k] = 1;
      }
    be.td = V.td();
    p.priors.push_back(ViPrior::biases(first, V.kf[a0].bg, V.kf[a0].ba, kGyroBiasPrior, kAccelBiasPrior));
    const int nAnchor = (int)std::count(anchor.begin(), anchor.end(), 1);  // S2.5
    for (size_t j = 0; j < ids.size(); j++) {
      const MapPoint& mp = pts[ids[j]];
      p.pts.push_back(mp.X);
      for (const Obs& o : mp.obs)
        if (camOf[o.kf] >= 0 && (o.kf >= oldest || anchor[o.kf])) p.obs.push_back({camOf[o.kf], (int)j, cv::Point2d(o.px)});
    }
    if (relocAnchors && greloc) greloc->logWindow(n - 1, (int)p.kfs.size(), nAnchor, (int)p.obs.size());  // S2.5
    return true;
  }

  // Stores a solved be.vp: keyframe states and preintegrations (those of links that were valid
  // when it started, unless a new time offset has re-cut the links since), poses and points.
  void applyViBA() {
    Vio& V = *vio;
    const ViBAProblem& p = be.vp;
    const ViBAResult& res = be.vres;
    if (V.debug())
      std::printf("vio: vi-ba kf %d-%d: %zu obs, cost %.1f -> %.1f (reproj %.1f imu %.1f bias %.1f prior %.2f), %d it, "
                  "gravity %.3f deg from the map's [%.1f ms]\n",
                  be.a0, be.n - 1, p.obs.size(), res.initialCost, res.finalCost, res.reprojCost, res.imuCost, res.biasCost,
                  res.priorCost, res.iterations,
                  std::acos(std::min(1.0, p.gravity.dot(V.gravity()) / (cv::norm(p.gravity) * cv::norm(V.gravity())))) * 180 / CV_PI,
                  be.ms);
    static const bool noNavG = std::getenv("SFM_VIO_NONAVG") != nullptr;  // A/B switch for diagnosis
    if (p.refineGravity && !noNavG) V.setNavigationGravity(p.gravity);
    const bool sameTd = V.td() == be.td;
    for (int k = be.a0; k < be.n; k++) {
      const ViKeyframe& f = p.kfs[be.camOf[k]];
      Vio::Keyframe& r = V.kf[k];
      if (!f.speedBiasFixed) {
        r.v = f.v;
        r.bg = f.bg;
        r.ba = f.ba;
        r.vSeeded = false;
      }
      if (k + 1 < be.n && be.linkWasValid[k] && sameTd && V.linkValid(k)) r.next = p.preint[be.camOf[k]];
    }
    std::lock_guard<std::mutex> lk(mapMu);
    for (size_t c = 0; c < p.kfs.size(); c++)
      if (!p.kfs[c].poseFixed) kfs[be.kfOf[c]].pose = p.kfs[c].pose;
    storeWindowPoints(be.ids, p.pts, be.oldest);
  }

  // Starts the newest keyframe's back end: its bundle adjustment and, with `solve`, the inertial
  // alignment or refinement. `first`: the keyframe's first back end (dense work follows it).
  void startBackend(bool solve, bool first) {
    be.pending = true;
    be.kf = (int)kfs.size() - 1;
    static const int frames = std::getenv("SFM_BACKEND_FRAMES") ? std::atoi(std::getenv("SFM_BACKEND_FRAMES")) : kBackendFrames;
    be.collectAt = frameIdx + frames;
    be.solve = solve && vio;
    be.first = first;
    be.inertial = vio && vio->metric() && vio->tightlyCoupled();
    const bool ba = be.inertial ? buildViBA() : buildBA();
    if (ba) {
      const bool inertial = be.inertial;
      const int iters = cfg.baIterations;
      backWorker.post([this, inertial, iters] {
        const auto c0 = std::chrono::steady_clock::now();
        if (inertial) be.vres = viBundleAdjust(be.vp, iters);
        else bundleAdjust(be.p, iters);
        be.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
      });
    } else {
      be.ids.clear();
    }
    if (be.solve) {
      std::vector<Pose> poses(kfs.size());
      for (size_t k = 0; k < kfs.size(); k++) poses[k] = kfs[k].pose;
      std::vector<double> zs;
      for (int m : kfs.back().mps)
        if (!pts[m].bad) zs.push_back(kfs.back().pose.apply(pts[m].X)[2]);
      vio->startSolve(poses, zs.empty() ? 1.0 : percentile(zs, 0.5));
    }
  }

  // Collects the back end started at keyframe be.kf (still the newest): stores the bundle
  // adjustment, drops the tracks it rejected, applies the alignment or refinement's transform,
  // and re-anchors the IMU propagation at the keyframe.
  void finishBackend() {
    if (!be.pending) return;
    const auto c0 = std::chrono::steady_clock::now();
    backWorker.wait();
    const double waitMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
    be.pending = false;
    const int id = be.kf;
    const Pose before = kfs[id].pose;
    if (!be.ids.empty()) be.inertial ? applyViBA() : applyBA();
    // The camera has moved on from the keyframe: carry its pose by the keyframe's correction.
    const Pose& after = kfs[id].pose;
    auto carry = [&](Pose& P) {
      const cv::Matx33d Rrel = P.R * before.R.t();
      const cv::Vec3d trel = P.t - Rrel * before.t;
      P.R = Rrel * after.R;
      P.t = Rrel * after.t + trel;
    };
    carry(curPose);
    carry(prevPose);
    lastKfCenter = after.center();
    tracks.erase(std::remove_if(tracks.begin(), tracks.end(),
                                [&](const Track& t) {
                                  if (t.mp < 0) return false;
                                  const MapPoint& mp = pts[t.mp];
                                  return mp.bad || mp.obs.empty() || (t.kf == id && mp.obs.back().kf != id);
                                }),
                 tracks.end());
    bool viBA = false;
    if (be.solve) {
      Vio& V = *vio;
      const bool wasMetric = V.metric();
      Vio::Transform T;
      const bool claimed = V.finishSolve(&T);
      if (wasMetric && !V.metric() && mapr.enabled) mapperClaimWithdrawn();
      // A contradiction beyond the mapper's scale bound is one it can never legally correct: a
      // refusal at once (reviewer (d)); Vio withdraws and re-aligns as with the mapper off.
      if (mapr.enabled && mapr.ownerMapper && grossContradiction()) setOwner(false, "gross contradiction");
      if (claimed) {
        transformMap(T);
        if (V.debug())
          std::printf("vio: map transform at kf %d frame %d (t %.3f): %s, s %.5f, rotation %.3f deg, scaleTotal %.5f\n", id,
                      frameIdx, frameT, wasMetric ? "refinement" : "alignment", T.s,
                      std::acos(std::max(-1.0, std::min(1.0, (cv::trace(T.R) - 1) / 2))) * 180 / CV_PI, scaleTotal);
        // Just Metric: the window's first visual-inertial adjustment (another back end).
        viBA = !wasMetric && V.tightlyCoupled();
      }
    }
    if (vio && vio->metric()) vio->anchorAtKeyframe(id, kfs[id].pose);
    if (vio && vio->debug())
      std::printf("backend kf %d: collected at frame %d, waited %.1f ms\n", id, frameIdx, waitMs);
    if (be.first) enqueueDense(id);
    markDirty(true);
    if (viBA) startBackend(false, false);
  }

  // Applies X' = s R X to every world coordinate the scanner holds (see scanner.hpp): keyframe
  // poses and scales (dense points are keyframe-relative, so only Keyframe::f changes), map
  // points, the depth grids, the live pose and the IMU states. A dense result being computed
  // meanwhile is scaled when it is stored (scaleTotal).
  void transformMap(const Vio::Transform& T) {
    const cv::Matx33d Rt = T.R.t();
    auto move = [&](Pose& P) {
      P.R = P.R * Rt;
      P.t *= T.s;
    };
    vio->transform(T);
    const cv::Vec3d g = vio->gravity();
    {
      std::lock_guard<std::mutex> lk(mapMu);
      for (Keyframe& kf : kfs) {
        move(kf.pose);
        kf.f *= T.s;  // dense points themselves are left alone (see Keyframe)
        if (!kf.zgrid.empty()) kf.zgrid *= T.s;
      }
      for (MapPoint& mp : pts) mp.X = T.s * (T.R * mp.X);
      mesh->transform(T.s, T.R);
      mjob.scale *= T.s;
      mjob.turn = T.R * mjob.turn;
      scaleTotal *= T.s;
      for (double& f : denseF) f *= T.s;
      mapEpoch++;
      if (mapr.running) mapr.since.push_back(T);  // the pass's job and result follow at collection
      metricMap = true;
      up = -g * (1.0 / cv::norm(g));
      // Within mapMu (lock order mapMu, then liveMu, as in buildSnapshot): a snapshot never
      // draws the live camera in the other coordinates from the map's.
      std::lock_guard<std::mutex> lk2(liveMu);
      move(livePose);
    }
    move(curPose);
    move(pred.P);
    // S2.5: world-frame state of the relocalisations follows (see the audit in reloc.hpp).
    if (guard) guard->transformWorld(T.R);
    if (greloc) greloc->transformWorld(T.s, T.R);
    for (RelocTarget& r : reloc) move(r.pose);
    lastKfCenter = T.s * (T.R * lastKfCenter);
    markDirty(true);
  }

  // At the start of a frame: completes what the IMU samples now allow and predicts this frame's
  // motion. Before Metric only the rotation is known (the previous pose turned by the gyro);
  // once Metric the whole pose is propagated from the last tracked frame.
  void predictFrame() {
    pred = Prediction();
    if (!vio || frameT < 0) return;
    vio->service(frameT);
    if (prevFrameT >= 0 && vio->cameraRotation(prevFrameT, frameT, &pred.R)) pred.rot = true;
    pred.Rimg = pred.R;
    if (pred.rot) {
      pred.cand[0] = pred.R;
      pred.candOk[0] = true;
      if (rp.havePrev) {
        pred.cand[1] = rp.prevVis * rp.prevGyro.t() * pred.R;
        pred.cand[2] = rp.prevVis;
        pred.candOk[1] = pred.candOk[2] = true;
        if (rp.use) pred.Rimg = pred.cand[rp.use];
      }
    }
    if (vio->predict(frameT, &pred.P, &pred.sigma)) {
      pred.pose = pred.inertial = true;
      if (rp.use && pred.rot && state == State::Tracking) {
        // Keep the propagated centre, turn the camera as the image is expected to turn.
        const cv::Vec3d C = pred.P.center();
        pred.P.R = pred.Rimg * curPose.R;
        pred.P.t = -(pred.P.R * C);
      }
    } else if (pred.rot && state == State::Tracking) {
      pred.pose = true;
      pred.P.R = pred.Rimg * curPose.R;
      pred.P.t = -(pred.P.R * curPose.center());
    }
  }

  // After a frame's pose is solved (or not): scores the rotation predictors against the image's
  // actual rotation since the previous frame and picks the one to use next (RotPredictors).
  void scorePredictors(bool tracked) {
    if (!tracked || !prevTracked || !pred.rot) {
      rp.havePrev = false;
      return;
    }
    const cv::Matx33d Rv = curPose.R * prevPose.R.t();
    const double a = rp.n < 20 ? 1.0 / (rp.n + 1) : 0.05;
    for (int c = 0; c < 3; c++) {
      if (!pred.candOk[c]) continue;
      rp.err[c] += a * (rotAngle(pred.cand[c].t() * Rv) - rp.err[c]);
    }
    if (pred.candOk[1]) rp.n++;
    rp.prevVis = Rv;
    rp.prevGyro = pred.R;
    rp.havePrev = true;
    int best = 0;
    for (int c = 1; c < 3; c++)
      if (rp.n >= 15 && rp.err[c] < 0.7 * rp.err[0] && rp.err[c] < rp.err[best]) best = c;
    rp.use = best;
  }

  // Tracking just failed: coast on the IMU if the map is metric and the prediction is good.
  bool startCoasting() {
    if (!pred.inertial || pred.sigma > kMaxCoastSigma) return false;
    coastFrom = vio->anchorTime();
    curPose = pred.P;
    setLive();
    return true;
  }

  // One frame of coasting: keep following the IMU or give up.
  void coast() {
    if (pred.inertial && pred.sigma <= kMaxCoastSigma && frameT - coastFrom <= kMaxCoastS) {
      curPose = pred.P;
      setLive();
    } else {
      state = State::Lost;
    }
  }

  void rememberKeyframe(const cv::Mat& gray, const std::vector<cv::Mat>& pyr) {
    RelocTarget r;
    r.pyr = pyr;
    for (const Track& t : tracks)
      if (t.mp >= 0) {
        r.pts.push_back(t.px);
        r.mps.push_back(t.mp);
      }
    mappedAtKf = (int)r.pts.size();
    lastKfCenter = curPose.center();
    framesSinceKf = 0;
    cv::Mat small;
    cv::resize(gray, small, cv::Size(160, 120), 0, 0, cv::INTER_AREA);
    small.convertTo(r.small, CV_32F);
    r.mean = cv::mean(gray)[0];
    r.pose = curPose;
    // Keyframes taken while tracking was failing (a few dozen mapped corners) are poor targets:
    // one replaces the newest target if that is weak too, so a stretch of them cannot push the
    // good views out (EuRoC V1_01 at 88 s: a fast turn, then four such keyframes, and the
    // scanner never found the map again in the remaining 55 s).
    const size_t kWeak = 60;
    if (r.pts.size() < kWeak && !reloc.empty() && reloc.back().pts.size() < kWeak) reloc.pop_back();
    reloc.push_back(std::move(r));
    while (reloc.size() > kRelocTargets) reloc.pop_front();
  }

  void insertKeyframe(const FrameInput& in, const cv::Mat& gray, const std::vector<cv::Mat>& pyr) {
    while (be.pending) finishBackend();
    if (mapr.running) {
      mapr.insertionsSince++;
      if (mapr.fuzz ? mapr.insertionsSince >= mapr.collectAfter
                    : cfg.denseWait ? mapr.insertionsSince >= kMapperCollectAfter : mapr.done.load())
        collectMapper();
    }
    cv::Mat color = makeColor(in, gray);
    int id;
    {
      std::lock_guard<std::mutex> lk(mapMu);
      kfs.emplace_back();
      Keyframe& kf = kfs.back();
      id = kf.id = (int)kfs.size() - 1;
      kf.frameIdx = frameIdx;
      denseF.push_back(scaleTotal);
      kf.pose = curPose;
      kf.colorHalf = color;
      if (cfg.dense) kf.gray = gray;
      for (Track& tr : tracks) {
        if (tr.mp >= 0) {
          pts[tr.mp].obs.push_back({id, tr.px});
          kf.mps.push_back(tr.mp);
        } else {
          tr.obs.push_back({id, tr.px});
          if (tr.obs.size() >= 2) triangulateTrack(tr, kf);
        }
        tr.kf = id;
        tr.kfPx = tr.px;
      }
      if (!cfg.dense) kf.colorHalf.release();
    }
    if (vio) vio->addKeyframe(frameT, curPose);
    startBackend(true, true);
    while (be.pending && frameIdx >= be.collectAt) finishBackend();  // SFM_BACKEND_FRAMES=0
    // Drop tracks whose point was rejected, and corners that never gained parallax.
    tracks.erase(std::remove_if(tracks.begin(), tracks.end(),
                                [&](const Track& t) {
                                  if (t.mp < 0) return t.obs.size() > 12;
                                  const MapPoint& mp = pts[t.mp];
                                  return mp.bad || mp.obs.empty() || mp.obs.back().kf != id;
                                }),
                 tracks.end());
    detect(gray, id);
    rememberKeyframe(gray, pyr);
    if (ctlMode != Config::Control::Off) {
      updateConfidence(id);
      addControlViews(id, gray);
      kfLevels.resize(id + 1);
      std::vector<cv::Mat>& lv = kfLevels[id];
      lv.resize(3);
      lv[0] = pyr[2].clone();  // the pyramid holds derivatives in between
      cv::pyrDown(lv[0], lv[1]);
      cv::pyrDown(lv[1], lv[2]);
      storePhoto(id, gray, color);
      startMesh();
    }
    if (greloc) greloc->addKeyframe(id, frameT, gray, reloc.back().pts, reloc.back().mps);  // S2.5
    setLive();
    markDirty(true);
    if (mapr.enabled && !mapr.running && vio && vio->metric() && id - 1 - mapr.lastKs >= kMapperMinNewKfs) {
      if (mapr.fuzz && mapr.rng() % 4 == 0) {  // fuzz: a skipped pass
        mapr.lastKs = id - 1;
        mapr.skipped++;
      } else {
        postMapper(id - 1);
      }
    }
  }

  // ------------------------------------------------------------------ control points

  // At a keyframe: chooses the control points among the mapped corners seen at kControlMinObs
  // keyframes (as SVO promotes its candidates), and keeps the image around them, one view per
  // direction they are seen from. They are few: one a place, kControlApart pixels apart, the best
  // known first. A chosen one keeps its place, unless it keeps being missed while the others are
  // found, or is not confident yet and a much better known corner turns up beside it. The surface
  // between them explains most other corners: those that lie on it, within what is known of them,
  // add nothing. One that is confidently off it corrects the shape, and is chosen at half the distance.
  void addControlViews(int id, const cv::Mat& gray) {
    if (ctl.size() < pts.size()) ctl.resize(pts.size() + 1024);
    const cv::Vec3d C = kfs[id].pose.center();
    const double cs = kControlApart * s;
    const int nx = (int)(size.width / cs) + 1, ny = (int)(size.height / cs) + 1;
    std::vector<std::vector<int>> cell(nx * ny);
    for (size_t p = 0; p < pts.size(); p++) {
      cv::Point2d uv;
      if (!ctl[p].views.empty() && !pts[p].bad && project(K, kfs[id].pose, pts[p].X, uv) && inside(uv))
        cell[(int)(uv.y / cs) * nx + (int)(uv.x / cs)].push_back((int)p);
    }
    const bool onTrack = cstat.found > 0.5 * cstat.searched;
    const Mesh::Depth front = mesh->depth(kfs[id].pose, position());
    for (const Track& t : tracks) {
      if (t.mp < 0 || pts[t.mp].bad) continue;
      ControlPoint& c = ctl[t.mp];
      const double z = kfs[id].pose.apply(pts[t.mp].X)[2], zf = front.at(t.px), off = std::abs(z - zf) / z, e = c.error * firstDistance(pts[t.mp]) / z;
      c.surface = zf <= 0 || confidence(c.error) <= 0.1f ? ControlPoint::Open
                  : off < std::max(0.015, 2.5 * e) ? ControlPoint::On
                  : confidence(c.error) >= 0.5f          ? ControlPoint::Off
                                                         : ControlPoint::Open;
      if (c.flat && (zf <= 0 || off > std::max(0.025, 3.0 * e))) c.flat = false;  // the surface needs it after all
    }
    std::vector<int> beside;
    auto taken = [&](const Track& t) {
      const double apart = ctl[t.mp].surface == ControlPoint::Off ? 0.5 * cs : cs;
      const double z = kfs[id].pose.apply(pts[t.mp].X)[2], e = ctl[t.mp].error;
      const int cx = (int)(t.px.x / cs), cy = (int)(t.px.y / cs);
      beside.clear();
      for (int y = std::max(0, cy - 1); y <= std::min(ny - 1, cy + 1); y++)
        for (int x = std::max(0, cx - 1); x <= std::min(nx - 1, cx + 1); x++)
          for (int p : cell[y * nx + x]) {
            cv::Point2d uv;
            double zp;
            if (p == t.mp || ctl[p].views.empty() || !project(K, kfs[id].pose, pts[p].X, uv, &zp)) continue;
            // Clearly nearer or further: another surface, with control points of its own.
            if (cv::norm(uv - cv::Point2d(t.px)) > apart || std::abs(zp - z) > std::max(0.1, 2.0 * (e + ctl[p].error)) * z) continue;
            const bool gone = onTrack && ctl[p].fails >= 5;
            if (!gone && (confidence(ctl[p].error) >= 0.5f || e > 0.5 * ctl[p].error)) return true;
            beside.push_back(p);
          }
      for (int p : beside) std::vector<ControlView>().swap(ctl[p].views);
      return false;
    };
    std::vector<const Track*> order;
    for (const Track& t : tracks)
      if (t.mp >= 0 && !pts[t.mp].bad && (int)pts[t.mp].obs.size() >= kControlMinObs) order.push_back(&t);
    std::stable_sort(order.begin(), order.end(), [&](const Track* a, const Track* b) { return ctl[a->mp].error < ctl[b->mp].error; });
    for (const Track* tp : order) {
      const Track& t = *tp;
      ControlPoint& c = ctl[t.mp];
      if (c.views.empty() && (c.error > 0.12f || c.surface == ControlPoint::On || taken(t))) continue;
      const cv::Vec3d a = pts[t.mp].X - C;
      bool have = false;
      for (const ControlView& v : c.views) {
        const cv::Vec3d b = pts[t.mp].X - kfs[v.kf].pose.center();
        const double na = cv::norm(a), nb = cv::norm(b);
        have |= a.dot(b) > 0.94 * na * nb && na < 1.5 * nb && nb < 1.5 * na;  // within 20 degrees
      }
      if (have) continue;
      ControlView v;
      v.kf = id;
      v.px = t.px;
      v.patch = controlPatch(gray, t.px);
      if (v.patch.empty()) continue;
      if ((int)c.views.size() >= kControlViews) c.views.erase(c.views.begin() + 1);  // keeps the first
      if (c.views.empty()) cell[(int)(t.px.y / cs) * nx + (int)(t.px.x / cs)].push_back(t.mp);
      c.views.push_back(std::move(v));
    }
  }

  // How well the positions of the points seen at this keyframe are known: the covariance of each
  // given its views' poses. Its largest axis, nearly always the depth, over the distance it was
  // first seen at is the error; not the distance now, so that walking up to a point does not make
  // it less certain. Calibrated on recordings, by where a point's earlier and its later sightings
  // put it: sightings within kErrorShared keyframes share their errors (the patch slips, the poses
  // are off together), so all of them count as one measurement of kErrorNoise times the residuals'
  // size. More of the same adds nothing; other directions and later visits do. The residuals are
  // the point's own, with the typical one (residual) in for kErrorPrior of them, and no
  // single sighting counts for much: one slip does not spoil a well known point. What was once
  // known stays known when a poor view joins the others; it fades slowly (kErrorKeep), since it
  // may have been worked out at a wrong position.
  static constexpr int kErrorShared = 20, kErrorPrior = 10, kErrorObs = 64;
  static constexpr double kErrorNoise = 0.7;
  static constexpr float kErrorKeep = 0.98f;
  double residual = 0.6;  // pixels
  void updateConfidence(int id) {
    if (ctl.size() < pts.size()) ctl.resize(pts.size() + 1024);
    std::vector<int> kf;
    std::vector<cv::Matx33d> info;
    std::vector<double> sizes, off2, sorted;
    for (const Track& t : tracks) {
      if (t.mp < 0 || pts[t.mp].bad) continue;
      const MapPoint& mp = pts[t.mp];
      kf.clear();
      info.clear();
      off2.clear();
      const size_t step = 1 + mp.obs.size() / kErrorObs;
      for (size_t i = 0; i < mp.obs.size(); i += step) {
        const Pose& P = kfs[mp.obs[i].kf].pose;
        const cv::Vec3d c = P.R * mp.X + P.t;
        if (c[2] <= 0) continue;
        const double iz = 1 / c[2];
        const cv::Matx23d J = cv::Matx23d(K.fx * iz, 0, -K.fx * c[0] * iz * iz, 0, K.fy * iz, -K.fy * c[1] * iz * iz) * P.R;
        kf.push_back(mp.obs[i].kf);
        info.push_back(J.t() * J);
        const double du = K.fx * c[0] * iz + K.cx - mp.obs[i].px.x, dv = K.fy * c[1] * iz + K.cy - mp.obs[i].px.y;
        off2.push_back(du * du + dv * dv);
      }
      const int n = (int)kf.size();
      if (n < 2) continue;
      cv::Matx33d H = cv::Matx33d::zeros();
      for (int i = 0, a = 0, b = 0; i < n; i++) {  // [a, b): the sightings that share errors with i
        while (kf[i] - kf[a] > kErrorShared) a++;
        while (b < n && kf[b] - kf[i] <= kErrorShared) b++;
        H += info[i] * (1.0 / (b - a));
      }
      cv::Vec3d w;
      cv::Matx33d V;
      if (cv::eigen(H, w, V), !(w[2] > 0)) continue;
      sorted = off2;
      std::nth_element(sorted.begin(), sorted.begin() + n / 2, sorted.end());
      const double most = 5 * std::max(residual * residual, sorted[n / 2] / 1.386);  // 1.386: the median for a variance of 1
      double e2 = 0;
      for (double o : off2) e2 += std::min(o, most);
      const int free = 2 * n - 3;
      if (n >= 5) sizes.push_back(e2 / free);
      const double noise2 = kErrorNoise * kErrorNoise * (kErrorPrior * residual * residual + e2) / (kErrorPrior + free);
      const double d = firstDistance(mp);
      float& best = ctl[t.mp].info;
      best = std::max((float)(w[2] * d * d), kErrorKeep * best);
      ctl[t.mp].error = (float)std::sqrt(noise2 / best);
    }
    if (sizes.size() >= 20) {
      std::nth_element(sizes.begin(), sizes.begin() + sizes.size() / 2, sizes.end());
      residual += 0.2 * (std::max(0.2 * s, 1.2 * std::sqrt(sizes[sizes.size() / 2])) - residual);
    }
  }
  double firstDistance(const MapPoint& mp) const { return cv::norm(mp.X - kfs[mp.obs.front().kf].pose.center()); }
  // The same for display, over a wider range: 8% and worse: 0, 0.1% and better: 1.
  static float shownConfidence(float error) {
    return std::min(1.f, std::max(0.f, std::log(0.08f / std::max(1e-6f, error)) / std::log(0.08f / 0.001f)));
  }
  static float confidence(float error) {  // 0.3% and better: 1, 5% and worse: 0, logarithmic between
    return std::min(1.f, std::max(0.f, std::log(0.05f / std::max(1e-6f, error)) / std::log(0.05f / 0.003f)));
  }

  Mesh::Position position() const {
    return [this](int id, cv::Vec3d* X) {
      *X = pts[id].X + mesh->shift(id);
      return !pts[id].bad;
    };
  }

  // Keeps the keyframe's image for texturing the surface: full resolution brightness with the half
  // resolution colour. A rebuild started later on the same worker finds it there.
  void storePhoto(int id, const cv::Mat& gray, const cv::Mat& colorHalf) {
    const auto to = std::make_shared<std::vector<uchar>>();
    {
      std::lock_guard<std::mutex> lk(mapMu);  // buildSnapshot reads the list
      kfPhoto.resize(id + 1);
      if (!colorHalf.empty()) kfPhoto[id] = to;
    }
    if (colorHalf.empty()) return;
    const cv::Mat y = gray, c = colorHalf;
    meshWorker.post([to, y, c] {
      cv::Mat img, part[3];
      cv::cvtColor(c, img, cv::COLOR_BGR2YCrCb);
      cv::resize(img, img, y.size(), 0, 0, cv::INTER_LINEAR);
      cv::split(img, part);
      part[0] = y;
      cv::merge(part, 3, img);
      cv::cvtColor(img, img, cv::COLOR_YCrCb2BGR);
      cv::imencode(".jpg", img, *to, {cv::IMWRITE_JPEG_QUALITY, 80});
    });
  }

  // At a keyframe: starts a rebuild of the surface from the whole map, unless one is running
  // (mesh.hpp). Corners are the confident control points; the other points known at all well carve.
  void startMesh() {
    if (mjob.pending) return;
    Mesh::Input& in = mjob.in;
    in.K = K;
    in.size = size;
    in.before = mesh->triangles();
    in.beforeView = mesh->views();
    in.photos = mesh->photos();
    in.planes = mesh->planes();
    in.points.clear();
    std::vector<char> corner(pts.size(), 0);
    for (const Mesh::Tri& t : in.before)
      for (int id : t) corner[id] = 1;
    in.views.clear();
    for (size_t k = 0; k < kfs.size(); k++)
      in.views.push_back({kfs[k].pose, k < kfLevels.size() && !kfLevels[k].empty() ? kfLevels[k][0] : cv::Mat()});
    for (size_t p = 0; p < pts.size() && p < ctl.size(); p++) {
      const MapPoint& mp = pts[p];
      const float c = confidence(ctl[p].error);
      if (mp.bad || (int)mp.obs.size() < kControlMinObs || c <= 0.05f) continue;
      Mesh::Point q;
      q.id = (int)p;
      q.X = mp.X;
      q.sigma = std::max(0.001, (double)ctl[p].error) * firstDistance(mp);
      q.corner = c >= (corner[p] ? 0.35f : 0.5f) && !ctl[p].views.empty() && !ctl[p].flat;  // one of the sheet so far stays longer
      q.weight = c;
      const int n = (int)mp.obs.size();
      q.n = std::min(n, Mesh::kViews);
      for (int i = 0; i < q.n; i++) q.view[i] = mp.obs[q.n == n ? i : i * (n - 1) / (q.n - 1)].kf;
      in.points.push_back(q);
    }
    mjob.pending = true;
    mjob.done = false;
    mjob.at = frameIdx;
    mjob.renamed.clear();
    mjob.scale = 1;
    mjob.turn = cv::Matx33d::eye();
    meshWorker.post([this] {
      mjob.out = Mesh::build(mjob.in);
      mjob.done = true;
    });
  }

  // Takes over a finished rebuild. SFM_MESH_FRAMES (host replays, for repeatable results): exactly
  // so many frames after its start.
  void collectMesh() {
    static const int frames = std::getenv("SFM_MESH_FRAMES") ? std::atoi(std::getenv("SFM_MESH_FRAMES")) : 0;
    if (!mjob.pending || (frames ? frameIdx < mjob.at + frames : !mjob.done)) return;
    if (frames) meshWorker.wait();
    mjob.pending = false;
    const Mesh::Output& o = mjob.out;
    cstat.meshCorners = o.corners;
    cstat.meshMs = o.ms;
    cstat.meshBuilds++;
    static const bool dbg = std::getenv("SFM_CONTROL_DEBUG") != nullptr;
    if (dbg)
      std::printf("control points: frame %d, %d in all and %d merged into the surface, %d expected in view\n", frameIdx,
                  (int)std::count_if(ctl.begin(), ctl.end(), [](const ControlPoint& c) { return !c.views.empty() && !c.flat; }),
                  (int)std::count_if(ctl.begin(), ctl.end(), [](const ControlPoint& c) { return c.flat; }), cstat.expected);
    if (dbg)
      std::printf("mesh faces: %d; no view %d, too long %d, different %d, unclear %d; kept %d, connected %zu\n", o.faces, o.noView,
                  o.tooLong, o.different, o.unclear, o.kept, o.tris.size());
    if (dbg)
      std::printf("mesh planes: %zu holding %zu points, %.0f ms\n", o.planes.size(), o.shift.size(), o.msPlanes);
    if (dbg)
      std::printf("mesh: frame %d, %zu points, %d corners, %d cells, %d rays, %zu triangles; cells %.0f rays %.0f cut %.0f photos %.0f all %.0f ms\n",
                  mjob.at, mjob.in.points.size(), o.corners, o.cells, o.rays, o.tris.size(), o.msCells, o.msRays, o.msCut, o.msPhotos, o.ms);
    const Mesh::Depth was = dbg ? mesh->depth(curPose, position()) : Mesh::Depth();
    {
      std::lock_guard<std::mutex> lk(mapMu);
      mesh->set(std::move(mjob.out.tris), std::move(mjob.out.view), std::move(mjob.out.photos));
      mesh->setPlanes(std::move(mjob.out.planes), std::move(mjob.out.shift));
      mesh->transform(mjob.scale, mjob.turn);
      for (const auto& r : mjob.renamed) mesh->rename(r[0], r[1]);
      for (int id : mjob.out.flat)
        if (!pts[id].bad && ctl[id].merges < 3) {
          ctl[id].flat = true;
          ctl[id].merges++;
        }
    }
    if (dbg) {
      const Mesh::Depth is = mesh->depth(curPose, position());
      const int a = cv::countNonZero(was.tri >= 0), b = cv::countNonZero(is.tri >= 0), gone = cv::countNonZero((was.tri >= 0) & (is.tri < 0));
      std::printf("mesh swap: frame %d, covered %d -> %d of %d, uncovered %d\n", frameIdx, a, b, (int)is.tri.total(), gone);
    }
    markDirty(true);
  }

  // The stored view closest to how the point is seen from P; null when none is within 45 degrees,
  // where a flat patch no longer stands for the surface, or P is nearer than half its distance or
  // further than 10 times. From further away a reduced image of the keyframe is compared
  // (controlCoarse): what was scanned close up is recognised after stepping back.
  const ControlView* controlView(int id, const Pose& P) const {
    const ControlView* best = nullptr;
    double bestC = 0;
    const cv::Vec3d a = pts[id].X - P.center();
    const double na = cv::norm(a);
    for (const ControlView& v : ctl[id].views) {
      const cv::Vec3d b = pts[id].X - kfs[v.kf].pose.center();
      const double nb = cv::norm(b), c = a.dot(b) / std::max(1e-12, na * nb);
      const double fit = c - 0.05 * std::abs(std::log2(na / nb));  // among the directions that do, the nearer scale
      if (c > 0.7 && fit > bestC && na < 10 * nb && nb < 2 * na) {
        bestC = fit;
        best = &v;
      }
    }
    return best;
  }

  struct ControlCandidate {
    int id;
    cv::Point2f at;
    const ControlView* view;
  };

  // Looks for the candidates within `radius` of their projections; fills ctlX, ctlPx, ctlId.
  void searchControls(const std::vector<ControlCandidate>& cand, const std::vector<cv::Mat>& pyr, double radius) {
    searchControls(cand, pyr, radius, curPose);
  }
  void searchControls(const std::vector<ControlCandidate>& cand, const std::vector<cv::Mat>& pyr, double radius, const Pose& from) {
    ctlX.clear();
    ctlPx.clear();
    ctlId.clear();
    std::vector<ControlMatch> r(cand.size());
    cv::parallel_for_(cv::Range(0, (int)cand.size()), [&](const cv::Range& range) {
      for (int i = range.start; i < range.end; i++) {
        cv::Matx22d A;
        const ControlView& v = *cand[i].view;
        if (controlWarp(K, kfs[v.kf].pose, from, pts[cand[i].id].X, v.px, &A))
          r[i] = findControl(v.kf < (int)kfLevels.size() ? controlCoarse(v, kfLevels[v.kf], &A) : v, A, pyr[0], pyr[2], cand[i].at, radius);  // the pyramid holds derivatives in between
      }
    });
    for (size_t i = 0; i < cand.size(); i++)
      if (r[i].found && inside(r[i].px)) {
        ctlX.push_back(pts[cand[i].id].X);
        ctlPx.push_back(r[i].px);
        ctlId.push_back(cand[i].id);
      }
  }

  // The camera pose the old points found in this frame agree on, when it differs from the tracked
  // one: the recent trajectory has drifted from the part of the map they belong to.
  bool driftFrom(Pose* P) {
    std::vector<cv::Vec3d> X;
    std::vector<cv::Point2f> px;
    for (size_t i = 0; i < ctlId.size(); i++)
      if (frameIdx - ctl[ctlId[i]].lastSeen > 60) {
        X.push_back(ctlX[i]);
        px.push_back(ctlPx[i]);
      }
    *P = curPose;
    if (X.size() < 20) return false;
    std::vector<char> in;
    const int n = refinePose(K, X, px, 0.5 * s, 2 * s, P, &in, metricMap ? &up : nullptr);
    if (n < 20 || n < 0.5 * X.size()) return false;
    int quad[4] = {0, 0, 0, 0};
    std::vector<float> off;
    for (size_t i = 0; i < X.size(); i++) {
      if (!in[i]) continue;
      quad[(px[i].x > size.width / 2) + 2 * (px[i].y > size.height / 2)]++;
      cv::Point2d uv;
      if (project(K, curPose, X[i], uv)) off.push_back((float)cv::norm(uv - cv::Point2d(px[i])));
    }
    int quads = 0;
    for (int q : quad) quads += q >= 3;
    // Smaller offsets are left to rejoinControls and the bundle adjustment: against ground truth
    // (V1_01) corrections of those were as often wrong as right.
    return quads >= 3 && percentile(off, 0.5) > 4 * s;
  }

  // The old points in view are not where the pose puts them: looks for the best known of them much
  // further away, lets the matches vote for one camera pose, and looks again from that pose within a
  // few pixels. Only when most of them are then there (chance finds a few per cent) is the recent
  // trajectory moved. Leaves the matches of the second look in ctlX, ctlPx, ctlId.
  bool recoverDrift(const std::vector<ControlCandidate>& old, const std::vector<cv::Mat>& pyr) {
    const int nx = 8, ny = 6, perCell = 5;
    std::vector<std::vector<int>> cell(nx * ny);
    for (size_t i = 0; i < old.size(); i++)
      cell[std::min(ny - 1, (int)(old[i].at.y * ny / size.height)) * nx + std::min(nx - 1, (int)(old[i].at.x * nx / size.width))]
          .push_back((int)i);
    std::vector<ControlCandidate> cand;
    for (std::vector<int>& q : cell) {
      const size_t k = std::min<size_t>(perCell, q.size());
      std::partial_sort(q.begin(), q.begin() + k, q.end(), [&](int a, int b) { return ctl[old[a].id].error < ctl[old[b].id].error; });
      for (size_t i = 0; i < k; i++) cand.push_back(old[q[i]]);
    }
    const std::vector<cv::Vec3d> x0 = ctlX;
    const std::vector<cv::Point2f> p0 = ctlPx;
    const std::vector<int> i0 = ctlId;
    auto fail = [&] {
      ctlX = x0;
      ctlPx = p0;
      ctlId = i0;
      return false;
    };
    if (cand.size() < 30) return false;
    searchControls(cand, pyr, 60 * s);
    const size_t nWide = ctlId.size();
    static const bool dbg = std::getenv("SFM_CONTROL_DEBUG") != nullptr;
    cv::Vec3d rv;
    cv::Rodrigues(curPose.R, rv);
    cv::Mat r(rv), t(curPose.t);
    r = r.clone();
    t = t.clone();
    std::vector<int> in;
    if (nWide >= 10)
      cv::solvePnPRansac(std::vector<cv::Point3d>(ctlX.begin(), ctlX.end()), ctlPx, cv::Mat(K.K()), cv::noArray(), r, t, false, 500,
                         (float)(4 * s), 0.999, in, cv::SOLVEPNP_AP3P);
    Pose P;
    size_t nAgain = 0, searched = 0;
    int agree = 0, agree6 = 0;
    double turn = 0, tilt = 0, off = 0;
    if (in.size() >= 8) {
      cv::Rodrigues(r, P.R);
      P.t = cv::Vec3d(t.at<double>(0), t.at<double>(1), t.at<double>(2));
      turn = rotAngle(P.R * curPose.R.t()) * 180 / CV_PI;
      if (turn < 15) {
        if (metricMap) {
          // The accelerometer holds the tilt: only the heading and the position may differ. Found
          // from the matches that voted, starting from the tracked pose turned as far as they ask.
          cv::Vec3d w;
          cv::Rodrigues(cv::Matx33d(P.R.t() * curPose.R), w);
          tilt = cv::norm(w - up * up.dot(w)) * 180 / CV_PI;
          const cv::Vec3d C = P.center();
          cv::Matx33d Ry;
          cv::Rodrigues(up * up.dot(w), Ry);
          P.R = curPose.R * Ry.t();
          P.t = -(P.R * C);
          std::vector<cv::Vec3d> X;
          std::vector<cv::Point2f> px;
          for (int i : in) {
            X.push_back(ctlX[i]);
            px.push_back(ctlPx[i]);
          }
          refinePose(K, X, px, 2 * s, 4 * s, &P, nullptr, &up);
        }
        std::vector<ControlCandidate> again;
        for (const ControlCandidate& c : cand) {
          cv::Point2d uv;
          const ControlView* v = controlView(c.id, P);
          if (v && project(K, P, pts[c.id].X, uv) && inside(uv)) again.push_back({c.id, cv::Point2f((float)uv.x, (float)uv.y), v});
        }
        searched = again.size();
        searchControls(again, pyr, 6 * s, P);
        nAgain = ctlId.size();
        std::vector<char> ok;
        Pose Q = P;
        agree6 = refinePose(K, ctlX, ctlPx, 0.5 * s, 2.5 * s, &Q);
        agree = refinePose(K, ctlX, ctlPx, 0.5 * s, 2.5 * s, &P, &ok, metricMap ? &up : nullptr);
        std::vector<float> o;
        for (size_t i = 0; i < ok.size(); i++) {
          cv::Point2d uv;
          if (ok[i] && project(K, curPose, ctlX[i], uv)) o.push_back((float)cv::norm(uv - cv::Point2d(ctlPx[i])));
        }
        off = o.empty() ? 0 : percentile(o, 0.5);
      }
    }
    const bool good = agree >= 20 && nAgain >= 0.35 * searched && agree >= 0.6 * nAgain;
    if (dbg)
      std::printf("control wide: frame %d t %.2f: %zu old points, %zu looked for, %zu found, %zu agree (%.2f deg away, tilt %.2f); from there %zu of "
                  "%zu found, %d agree (%d with the tilt free), %.1f px off now%s\n",
                  frameIdx, frameT, old.size(), cand.size(), nWide, in.size(), turn, tilt, nAgain, searched, agree, agree6, off,
                  good ? ": moved" : "");
    if (!good || (off > 2 * s && !correctDrift(P))) return fail();
    for (const ControlCandidate& c : old) {
      ctl[c.id].fails = 0;
      ctl[c.id].nextTry = 0;
    }
    return true;
  }

  // Moves the recent trajectory back onto the old map: the camera goes to P, the keyframes since
  // the old points were last seen follow in proportion to the path travelled since (the linear
  // answer of a pose graph whose only loop constraint is P), and each point follows the keyframe it
  // was made at. Once metric only the heading and the position are corrected: the accelerometer
  // holds the other two angles. Dense points are stored relative to their keyframes and follow.
  bool correctDrift(const Pose& P) {
    while (be.pending) finishBackend();
    if (mapr.running) return false;
    const int n = (int)kfs.size();
    std::vector<int> last;
    for (int id : ctlId)
      if (frameIdx - ctl[id].lastSeen > 60 && !pts[id].obs.empty()) last.push_back(pts[id].obs.back().kf);
    if (last.size() < 12) return false;
    const int k0 = std::min(percentile(last, 0.8), n - 4);
    if (k0 < 0) return false;
    cv::Vec3d w;
    cv::Rodrigues(cv::Matx33d(P.R.t() * curPose.R), w);
    if (metricMap) w = up * up.dot(w);
    const cv::Vec3d C = curPose.center(), d = P.center() - C;
    std::vector<double> a(n, 0);
    for (int k = k0 + 1; k < n; k++) a[k] = a[k - 1] + cv::norm(kfs[k].pose.center() - kfs[k - 1].pose.center());
    const double total = a[n - 1] + cv::norm(C - kfs[n - 1].pose.center());
    if (!(total > 0)) return false;
    for (double& x : a) x /= total;
    std::vector<cv::Matx33d> R(n);
    std::vector<cv::Vec3d> Ck(n);
    for (int k = 0; k < n; k++) {
      cv::Rodrigues(a[k] * w, R[k]);
      Ck[k] = kfs[k].pose.center();
    }
    cv::Matx33d Rl;
    cv::Rodrigues(w, Rl);
    const cv::Vec3d tl = C + d - Rl * C;  // the live camera's world correction, X' = Rl X + tl
    auto live = [&](Pose& Q) {
      Q.R = Q.R * Rl.t();
      Q.t = Q.t - Q.R * tl;
    };
    {
      std::lock_guard<std::mutex> lk(mapMu);
      for (int k = k0 + 1; k < n; k++) {
        Pose& Q = kfs[k].pose;
        Q.R = Q.R * R[k].t();
        Q.t = -(Q.R * (Ck[k] + a[k] * d));
      }
      for (MapPoint& mp : pts) {
        if (mp.obs.empty() || mp.obs.front().kf <= k0) continue;
        const int k = mp.obs.front().kf;
        mp.X = R[k] * (mp.X - Ck[k]) + Ck[k] + a[k] * d;
      }
      mapEpoch++;
      std::lock_guard<std::mutex> lk2(liveMu);
      live(livePose);
    }
    live(curPose);
    live(prevPose);
    live(pred.P);
    for (RelocTarget& r : reloc) live(r.pose);
    lastKfCenter = kfs[n - 1].pose.center();
    if (vio) {
      for (int k = k0 + 1; k < n && k < (int)vio->kf.size(); k++) vio->kf[k].v = R[k] * vio->kf[k].v;
      vio->mapperApplied(1, Rl, tl, vio->gravity());
    }
    if (guard) guard->transformWorld(Rl);
    if (greloc) greloc->transformWorld(1, Rl, tl);
    cstat.corrections++;
    markDirty(true);
    if (std::getenv("SFM_CONTROL_DEBUG")) {
      // For a check against ground truth: keyframe k0, and the camera before and after.
      const Pose& A = kfs[k0].pose;
      const cv::Vec3d a0 = A.R * C + A.t, a1 = A.R * (C + d) + A.t;
      const cv::Matx33d r1 = curPose.R * A.R.t(), r0 = r1 * (A.R * Rl * A.R.t());
      std::printf("control correction: f0 %d f1 %d before %.5f %.5f %.5f after %.5f %.5f %.5f Rbefore", kfs[k0].frameIdx, frameIdx, a0[0], a0[1],
                  a0[2], a1[0], a1[1], a1[2]);
      for (int i = 0; i < 9; i++) std::printf(" %.6f", r0.val[i]);
      std::printf(" Rafter");
      for (int i = 0; i < 9; i++) std::printf(" %.6f", r1.val[i]);
      std::printf("\n");
    }
    std::printf("control: frame %d (t %.2f): recent trajectory moved back onto the old map, %.2f deg and %.1f (1/1000 unit), over "
                "keyframes %d-%d\n",
                frameIdx, frameT, cv::norm(w) * 180 / CV_PI, 1000 * cv::norm(d), k0 + 1, n - 1);
    return true;
  }

  // Point `copy` is the same corner as `id`, mapped a second time: its observations become the
  // older point's (those that fit it) and it is dropped.
  void mergeInto(int id, int copy) {
    std::lock_guard<std::mutex> lk(mapMu);
    MapPoint &p = pts[id], &q = pts[copy];
    for (const Obs& o : q.obs) {
      bool have = false;
      for (const Obs& e : p.obs) have |= e.kf == o.kf;
      cv::Point2d uv;
      if (have || !project(K, kfs[o.kf].pose, p.X, uv) || cv::norm(uv - cv::Point2d(o.px)) > 2 * cfg.outlierPx * s) continue;
      p.obs.push_back(o);
      kfs[o.kf].mps.push_back(id);
    }
    std::sort(p.obs.begin(), p.obs.end(), [](const Obs& a, const Obs& b) { return a.kf < b.kf; });
    q.bad = true;
    mesh->rename(copy, id);
    if (mjob.pending) mjob.renamed.push_back({copy, id});
    for (Track& t : tracks)
      if (t.mp == copy) {
        t.mp = id;
        if (p.obs.empty() || p.obs.back().kf != t.kf) t.kf = -1;
      }
    for (RelocTarget& r : reloc)
      for (int& m : r.mps)
        if (m == copy) m = id;
    std::vector<ControlView>().swap(ctl[copy].views);
    cstat.merged++;
  }

  // The control points found where the pose puts them re-enter tracking under their old identity:
  // from here on the pose, the next keyframes and the bundle adjustment see the old point.
  void rejoinControls() {
    const double maxOff = cfg.pnpReprojPx * s;
    const int cs = 16, nx = size.width / cs + 1, ny = size.height / cs + 1;
    std::vector<std::vector<int>> cell(nx * ny);
    for (size_t i = 0; i < tracks.size(); i++)
      cell[std::min(ny - 1, std::max(0, (int)tracks[i].px.y / cs)) * nx + std::min(nx - 1, std::max(0, (int)tracks[i].px.x / cs))]
          .push_back((int)i);
    std::vector<std::pair<int, int>> merge;
    bool old = false;
    for (size_t i = 0; i < ctlId.size(); i++) {
      const int id = ctlId[i];
      ControlPoint& c = ctl[id];
      cv::Point2d uv;
      const cv::Point2f q = ctlPx[i];
      if (!project(K, curPose, pts[id].X, uv) || cv::norm(uv - cv::Point2d(q)) > maxOff) continue;
      int near = -1;
      double bd = 5 * s;
      const int cx = (int)q.x / cs, cy = (int)q.y / cs;
      for (int y = std::max(0, cy - 1); y <= std::min(ny - 1, cy + 1); y++)
        for (int x = std::max(0, cx - 1); x <= std::min(nx - 1, cx + 1); x++)
          for (int t : cell[y * nx + x])
            if (cv::norm(tracks[t].px - q) < bd) {
              bd = cv::norm(tracks[t].px - q);
              near = t;
            }
      if (near >= 0 && tracks[near].mp >= 0 && tracks[near].mp != id) {
        // Followed already as another point. The same corner (not a neighbour) when they stay
        // together: then the older point takes it over.
        const int other = tracks[near].mp;
        if (bd > 1.5 * s) continue;
        c.copyN = c.copy == other ? c.copyN + 1 : 1;
        c.copy = other;
        if (c.copyN >= 3) merge.push_back({std::min(id, other), std::max(id, other)});
        continue;
      }
      if (near >= 0 && bd > 1.5 * s) continue;  // a different corner next to it
      old |= !pts[id].obs.empty() && pts[id].obs.back().kf < (int)kfs.size() - cfg.baWindow;
      if (near >= 0) {
        tracks[near].mp = id;
        tracks[near].kf = -1;
        tracks[near].px = q;
        std::vector<Obs>().swap(tracks[near].obs);
      } else {
        Track t;
        t.px = q;
        cv::Point2d k;
        t.kfPx = project(K, kfs.back().pose, pts[id].X, k) ? cv::Point2f((float)k.x, (float)k.y) : q;
        t.mp = id;
        tracks.push_back(std::move(t));
      }
      c.lastSeen = frameIdx;
      cstat.rejoined++;
    }
    for (const auto& m : merge)
      if (!pts[m.first].bad && !pts[m.second].bad) {
        mergeInto(m.first, m.second);
        old |= true;
      }
    // Two tracks may now follow one point (both its copies were tracked): keep the first.
    if (!merge.empty()) {
      std::vector<char> seen(pts.size(), 0);
      tracks.erase(std::remove_if(tracks.begin(), tracks.end(),
                                  [&](const Track& t) { return t.mp >= 0 && (seen[t.mp] || !(seen[t.mp] = 1)); }),
                   tracks.end());
    }
    // From now on the window's bundle adjustment holds the old keyframes that see its points
    // fixed, which is what ties the new keyframes to the old map (see relocAnchors).
    if (old) relocAnchors = true;
  }

  // The triangles that are the front surface somewhere in this frame, for drawing.
  void meshInView(const Mesh::Depth& front) {
    meshPx.clear();
    std::vector<char> in(mesh->triangles().size(), 0);
    for (int t : front.tri)
      if (t >= 0) in[t] = 1;
    for (size_t t = 0; t < in.size(); t++) {
      if (!in[t]) continue;
      for (int id : mesh->triangles()[t]) {
        cv::Point2d uv;
        project(K, curPose, pts[id].X + mesh->shift(id), uv);
        meshPx.push_back(captured(cv::Point2f((float)uv.x, (float)uv.y)));
      }
    }
  }

  // Every tracked frame, after its pose: the control points the map says are in view are either
  // being followed or looked for where the pose puts them.
  void controlStep(const std::vector<cv::Mat>& pyr) {
    if (ctl.size() < pts.size()) ctl.resize(pts.size() + 1024);
    std::vector<int> followed(pts.size(), -1);
    for (size_t i = 0; i < tracks.size(); i++)
      if (tracks[i].mp >= 0) {
        followed[tracks[i].mp] = (int)i;
        ctl[tracks[i].mp].lastSeen = frameIdx;
      }
    const double bd = 12 * s;
    collectMesh();
    const Mesh::Depth front = mesh->depth(curPose, position());
    meshInView(front);
    std::vector<ControlCandidate> due, old;
    auto mark = [&](int id, ControlMark::Kind kind, const cv::Point2f& at, const cv::Point2f& found) {
      if (ctl[id].flat) return;  // part of the surface now
      marks.push_back({kind, captured(at), captured(found), shownConfidence(ctl[id].error)});
    };
    int expected = 0, away = 0;
    std::vector<char> behind(pts.size(), 0);
    for (size_t id = 0; id < pts.size(); id++) {
      ControlPoint& c = ctl[id];
      if (pts[id].bad) continue;
      if (c.views.empty()) {  // a candidate: shown while the surface does not explain it
        if (followed[id] >= 0 && c.surface != ControlPoint::On && c.error < 0.2f) {
          const cv::Point2f& p = tracks[followed[id]].px;
          mark((int)id, ControlMark::Candidate, p, p);
        }
        continue;
      }
      cv::Point2d uv;
      if (!project(K, curPose, pts[id].X, uv) || uv.x < bd || uv.y < bd || uv.x >= size.width - bd || uv.y >= size.height - bd)
        continue;
      const cv::Point2f at((float)uv.x, (float)uv.y);
      if (followed[id] >= 0) {
        expected++;
        mark((int)id, ControlMark::Tracked, at, tracks[followed[id]].px);
        continue;
      }
      // Behind the surface: not shown unless it is found. It is looked for like any other: the
      // surface may be wrong, or have drifted in front of an older part of the map.
      const float zf = front.at(at);
      const bool hidden = zf > 0 && (curPose.R * pts[id].X + curPose.t)[2] > 1.04 * zf;
      behind[id] = hidden;
      // One whose position is hardly known yet is only followed: it says little about the pose.
      const ControlView* v = confidence(c.error) > 0.1f ? controlView((int)id, curPose) : nullptr;
      if (v && frameIdx - c.lastSeen > 60) old.push_back({(int)id, at, v});
      if (!v) {
        if (!hidden) mark((int)id, ControlMark::Unchecked, at, at);
        continue;
      }
      expected++;
      if (frameIdx < c.nextTry) {
        if (!hidden) mark((int)id, c.fails ? ControlMark::Missed : ControlMark::Unchecked, at, at);
        continue;
      }
      away += frameIdx - c.lastSeen > 60;
      due.push_back({(int)id, at, v});
    }
    cstat.expected = expected;
    // Spread over the image: a few per cell, those never missed first, then the longest waiting.
    const int nx = 8, ny = 6, perCell = 4;
    std::vector<std::vector<int>> cell(nx * ny);
    for (size_t i = 0; i < due.size(); i++)
      cell[std::min(ny - 1, (int)(due[i].at.y * ny / size.height)) * nx + std::min(nx - 1, (int)(due[i].at.x * nx / size.width))]
          .push_back((int)i);
    std::vector<ControlCandidate> pick;
    for (std::vector<int>& q : cell) {
      const size_t k = std::min<size_t>(perCell, q.size());
      std::partial_sort(q.begin(), q.begin() + k, q.end(), [&](int a, int b) {
        const ControlPoint &p = ctl[due[a].id], &r = ctl[due[b].id];
        return p.fails != r.fails ? p.fails < r.fails : p.nextTry != r.nextTry ? p.nextTry < r.nextTry : due[a].id < due[b].id;
      });
      for (size_t i = 0; i < k; i++) pick.push_back(due[q[i]]);
      for (size_t i = k; i < q.size(); i++)
        if (!behind[due[q[i]].id]) mark(due[q[i]].id, ControlMark::Unchecked, due[q[i]].at, due[q[i]].at);
    }
    searchControls(pick, pyr, 8 * s);
    size_t found = ctlId.size();
    const bool wide = false;
    // Few of them are there: the pose may have drifted from the old part of the map by more than
    // that search reaches. Now and then, look further (PTAM's coarse stage).
    const bool lostTouch = pick.size() >= 20 && found < 0.3 * pick.size() && away >= 20;
    std::vector<float> off;
    {
      size_t j = 0;
      for (const ControlCandidate& c : pick) {
        ControlPoint& p = ctl[c.id];
        const bool ok = j < ctlId.size() && ctlId[j] == c.id;
        if (ok || !behind[c.id]) mark(c.id, ok ? ControlMark::Found : ControlMark::Missed, c.at, ok ? ctlPx[j] : c.at);
        if (ok) {
          off.push_back((float)cv::norm(ctlPx[j] - c.at));
          j++;
          p.fails = 0;
          p.nextTry = frameIdx + 1;
        } else {
          p.fails++;
          p.nextTry = frameIdx + std::min(30, 2 << std::min(4, p.fails));
        }
      }
    }
    ctlRecent.push_back({frameIdx, (int)pick.size(), (int)found});
    while (ctlRecent.front()[0] <= frameIdx - 30) ctlRecent.pop_front();
    cstat.searched = cstat.found = 0;
    for (const auto& r : ctlRecent) {
      cstat.searched += r[1];
      cstat.found += r[2];
    }
    cstat.offsetPx = off.empty() ? -1 : percentile(off, 0.5);
    static const bool dbg = std::getenv("SFM_CONTROL_DEBUG") != nullptr;
    if (dbg && !pick.empty()) {
      int farN = 0, farFound = 0;
      size_t j = 0;
      for (const ControlCandidate& c : pick) {
        const bool ok = j < ctlId.size() && ctlId[j] == c.id;
        j += ok;
        const cv::Vec3d X = pts[c.id].X;
        const bool f = cv::norm(X - curPose.center()) > 2 * cv::norm(X - kfs[c.view->kf].pose.center());
        farN += f;
        farFound += f && ok;
      }
      std::printf("control far %d t %.2f: %d of %d found from over twice as far as they were seen\n", frameIdx, frameT, farFound, farN);
    }
    if (dbg && !pick.empty()) {
      // The chance level: the same search 30 px away from where each point should be.
      const std::vector<cv::Vec3d> x0 = ctlX;
      const std::vector<cv::Point2f> p0 = ctlPx;
      const std::vector<int> i0 = ctlId;
      std::vector<ControlCandidate> null;
      for (ControlCandidate c : pick) {
        c.at.x += (c.at.x < size.width / 2 ? 30 : -30) * (float)s;
        null.push_back(c);
      }
      searchControls(null, pyr, 8 * s);
      const size_t chance = ctlId.size();
      ctlX = x0;
      ctlPx = p0;
      ctlId = i0;
      // Is what was found consistent with one camera pose, and how far is that from the tracked one?
      Pose P = curPose;
      const int in = refinePose(K, ctlX, ctlPx, 0.5 * s, 2 * s, &P);
      std::printf("control frame %d t %.3f: %d expected, %zu due (%d away over 2 s), searched %zu%s, found %zu, median offset %.2f px, %zu by chance; "
                  "own pose: %d agree, %.3f deg and %.1f (1/1000 unit) from the tracked one\n",
                  frameIdx, frameT, expected, due.size(), away, pick.size(), wide ? " wide" : "", found, cstat.offsetPx, chance, in,
                  rotAngle(P.R * curPose.R.t()) * 180 / CV_PI, 1000 * cv::norm(P.center() - curPose.center()));
    }
    if (ctlMode != Config::Control::Use) return;
    if (lostTouch && frameIdx - ctlWideAt >= 6) {
      ctlWideAt = frameIdx;
      if (recoverDrift(old, pyr)) {
        ctlDriftN = 0;
        rejoinControls();
        return;
      }
    }
    if (ctlId.empty()) return;
    // A drift is corrected once three frames in a row find about the same one.
    Pose P;
    if (driftFrom(&P)) {
      Pose rel;  // P = rel * curPose
      rel.R = P.R * curPose.R.t();
      rel.t = P.t - rel.R * curPose.t;
      const bool same = ctlDriftN > 0 && rotAngle(rel.R * ctlDrift.R.t()) < 0.5 * std::max(2e-3, rotAngle(rel.R)) &&
                        cv::norm(rel.t - ctlDrift.t) < 0.5 * cv::norm(rel.t);
      ctlDriftN = same ? ctlDriftN + 1 : 1;
      ctlDrift = rel;
      if (ctlDriftN >= 3 && correctDrift(P)) ctlDriftN = 0;
    } else {
      ctlDriftN = 0;
    }
    rejoinControls();
  }

  // ------------------------------------------------------------------ global mapper (S4a)

  // Condition 3's scale bound: max(3%, 3 sigma_claim), sigma_claim = sqrt(sigma_model^2 + 2%^2)
  // (the 2% is S3.5's sigma_vis floor).
  double mapperScaleBound() const {
    const double sm = vio->scaleSigma() > 0 && vio->scaleSigma() < 1 ? vio->scaleSigma() : 0.0;
    return std::max(0.03, 3 * std::sqrt(sm * sm + 0.02 * 0.02));
  }

  // An open contradiction beyond the mapper's scale bound (reviewer (d)): ownership is Vio's, and
  // a pass that completes meanwhile is discarded.
  bool grossContradiction() const {
    return vio->metric() && vio->contradictions() > 0 && std::abs(vio->contradictionLog()) > mapperScaleBound();
  }

  // Vio withdrew its Metric claim (reviewer R8, 5): a pending first-of-pair is discarded and so is
  // a pass running now (collectMapper); passes resume once Vio claims Metric again and are judged
  // against that claim.
  void mapperClaimWithdrawn() {
    mapr.pending = false;
    std::printf("mapper: Metric withdrawn at kf %zu (frame %d): pending pass discarded, passes wait for a new claim\n",
                kfs.size() - 1, frameIdx);
    setOwner(false, "Metric withdrawn");
  }

  // Copies keyframes 0..ks and every point with 2+ observations among them, and starts a pass.
  // ks is the keyframe before the newest: the newest one's own back end is still in flight.
  void postMapper(int ks) {
    copyJob(ks);
    mapr.opt.revisitGate = cfg.mapper.revisitGate;
    mapr.opt.outlierPx = cfg.outlierPx;
    mapr.opt.huberPx = cfg.baHuberPx;
    mapr.opt.pixelSigma = kViPixelSigma;
    mapr.opt.readoutS = std::getenv("SFM_NO_STRAIGHTEN") ? cfg.readoutS : 0;  // else straightened at input
    mapr.opt.firstBiasSigmaG = kGyroBiasPrior;
    mapr.opt.firstBiasSigmaA = kAccelBiasPrior;
    mapr.opt.fixFirstState = std::getenv("SFM_MAPPER_GAUGE_A") != nullptr;  // the pre-ruling gauge, for comparison
    mapr.claim = vio->status().withdrawals;
    mapr.since.clear();
    mapr.lastKs = ks;
    mapr.insertionsSince = 0;
    if (mapr.fuzz) mapr.collectAfter = 1 + (int)(mapr.rng() % 10);
    mapr.running = true;
    mapr.done = false;
    mapr.passes++;
    mapWorker.post([this] {
      mapr.res = runMapperPass(mapr.job, *imuLog, mapr.opt);
      mapr.done = true;
    });
  }

  // The mapper's job: keyframes 0..ks and the points with 2+ observations among them.
  void copyJob(int ks) {
    const Vio& V = *vio;
    MapperJob& j = mapr.job;
    j = MapperJob();
    j.ks = ks;
    j.mapEpoch = mapEpoch;
    j.td = V.td();
    j.K = K;
    j.size = size;
    j.imu = V.config();
    j.gravity = V.gravity();
    j.kfs.resize(ks + 1);
    for (int k = 0; k <= ks; k++) {
      MapperJob::Kf& f = j.kfs[k];
      const Vio::Keyframe& r = V.kf[k];
      f.t = r.t;
      f.pose = kfs[k].pose;
      f.v = r.v;
      f.bg = r.bg;
      f.ba = r.ba;
      f.hasState = r.hasState;
    }
    std::vector<std::pair<int, cv::Point2f>> ob;
    for (size_t m = 0; m < pts.size(); m++) {
      const MapPoint& mp = pts[m];
      if (mp.bad) continue;
      ob.clear();
      for (const Obs& o : mp.obs)
        if (o.kf <= ks) ob.push_back({o.kf, o.px});
      if (ob.size() < 2) continue;
      j.pointId.push_back((int)m);
      j.X.push_back(mp.X);
      j.obs.push_back(ob);
    }
  }

  void fuzzCollect() {
    mapr.fuzzCollects++;
    collectMapper();
  }

  // The mapper's counts for InertialStatus (caller holds liveMu).
  void mapperStatus(InertialStatus* s) const {
    if (!mapr.enabled) return;
    s->mapperOn = true;
    s->mapperMs = mapr.ms;
    s->mapperPasses = mapr.passes;
    s->mapperApplied = mapr.applied;
    s->mapperRefused = mapr.refused;
    s->mapperRejected = mapr.rejected;
    if (!mapr.reasons.empty()) s->mapperReason = mapr.reasons.back();
    s->mapperHold = mapr.lastHold;
    s->mapEpoch = mapEpoch;
  }

  // Collects the pass in flight (waiting for it), puts it through the result gate (s4a3) and
  // applies it if it passes; a refused or rejected pass changes nothing and the next one starts
  // from the map as it is.
  void collectMapper(bool wait = true) {
    if (!mapr.running) return;
    if (wait) mapWorker.wait();
    mapr.running = false;
    mapr.ms = mapr.res.ms;
    const MapperJob& j = mapr.job;
    const MapperResult& r = mapr.res;
    static const bool dbg = std::getenv("SFM_MAPPER_DEBUG") != nullptr;
    const bool say = dbg || (vio && vio->debug());
    size_t nobs = 0;
    for (const auto& o : j.obs) nobs += o.size();
    if (say)
      std::printf("mapper: pass %d at kf %d (collected at kf %zu, frame %d): %zu kf, %zu points, %zu obs; revisit %d "
                  "unassociated / %d associated -> %s",
                  mapr.passes, j.ks, kfs.size() - 1, frameIdx, j.kfs.size(), j.X.size(), nobs, r.revisit.unassociated,
                  r.revisit.associated, r.refused ? "REFUSED" : (r.revisit.refuse ? "forced (SFM_S4A_FORCE)" : "eligible"));
    if (vio->status().withdrawals != mapr.claim || !vio->metric()) {
      mapr.discarded++;
      if (say) std::printf(" -> DISCARDED: posted under a Metric claim since withdrawn [%.0f ms]\n", r.ms);
      return;
    }
    if (grossContradiction()) {
      mapr.discarded++;
      if (say) std::printf(" -> discarded: gross contradiction open [%.0f ms]\n", r.ms);
      return;
    }
    if (r.refused) {
      mapr.refused++;
      mapr.lastHold = r.revisit.unassociated;
      mapr.pending = false;
      if (say) std::printf(" [%.0f ms]\n", r.ms);
      setOwner(false, "pass refused by the revisit detector");
      return;
    }
    mapr.lastHold = 0;
    // Under an open contradiction the bound is the ordinary one (reviewer (d)): a gross change
    // is rejected, which returns ownership to Vio.
    MapperGate g = gateMapperResult(j, r, mapr.relocSinceApply, mapperScaleBound(), &mapr.lastApplied);
    // A change over 3% needs the next pass (more keyframes, same map) to agree within 1%.
    std::string confirm;
    bool disagree = false;
    if (g.pass && g.needsConfirm) {
      char buf[160];
      if (mapr.pending && std::abs(g.scale - mapr.pendingScale) <= 0.01) {
        mapr.confirmations++;
        mapr.pending = false;
        std::snprintf(buf, sizeof buf, " (confirms the pending %+.2f%%)", 100 * (mapr.pendingScale - 1));
        confirm = buf;
      } else {
        disagree = mapr.pending;
        if (disagree) mapr.disagreements++;
        std::snprintf(buf, sizeof buf, "scale change %+.2f%% over 3%%: held for confirmation%s", 100 * (g.scale - 1),
                      mapr.pending ? " (disagrees with the pending one; replaces it)" : "");
        mapr.pending = true;
        mapr.pendingScale = g.scale;
        mapr.awaiting++;
        g.pass = false;
        g.reason = buf;
      }
    } else if (g.pass) {
      mapr.pending = false;
    }
    if (say && std::getenv("SFM_MAPPER_TILT"))
      std::printf(" [tilt vector: vertical -> (%+.4f, %+.4f) deg in x, y]", g.tiltAxis[0] * 180 / CV_PI,
                  g.tiltAxis[1] * 180 / CV_PI);
    if (say)
      std::printf("; links %d (%d dropped); cost %.1f -> %.1f in %d it; inliers %.2f%% -> %.2f%%; centres: scale %+.3f%%, "
                  "tilt %.3f deg, worst neighbour move %.1f mm (limit %.1f) / %.3f deg; %zu outlier obs (limit %.0f) [%.0f ms] -> %s%s\n",
                  r.links, r.linksDropped, r.initialCost, r.finalCost, r.iterations, 100 * r.inlierBefore,
                  100 * r.inlierAfter, 100 * (g.scale - 1), g.tiltDeg, 1e3 * g.worstMoveM, 1e3 * g.worstMoveLimitM,
                  g.worstTurnDeg, r.outliers.size(), g.outlierLimit, r.ms, g.pass ? "applied" : mapr.pending && g.needsConfirm ? "PENDING: " : "REJECTED: ",
                  g.pass ? confirm.c_str() : g.reason.c_str());
    if (say && g.mended) std::printf("mapper: %d keyframes turned over 0.5 deg against their neighbours, towards the gyro\n", g.mended);
    if (!g.pass) {
      if (!(g.needsConfirm && mapr.pending)) {
        mapr.rejected++;
        mapr.pending = false;
        mapr.reasons.push_back("kf " + std::to_string(j.ks) + ": " + g.reason);
        setOwner(false, "pass rejected at the gate");
      } else if (disagree) {
        setOwner(false, "confirmation pair disagrees");
      }  // a first-of-pair waiting for confirmation does not switch
      return;
    }
    applyMapper(say);
    mapr.lastApplied.valid = true;
    mapr.lastApplied.outliers = r.outliers.size();
    mapr.lastApplied.obs = g.obs;
    mapr.lastApplied.inlierAfter = r.inlierAfter;
    setOwner(true, "pass applied");
  }

  // After the last frame, in the app: applies the pass in flight when it is done and then one last
  // pass over every keyframe, all on mapWorker, so that finish() does not wait for the seconds they
  // take. trackMu is held only to copy and to apply.
  void finishMapper(bool last = false) {
    mapWorker.post([this, last] {
      std::lock_guard<std::mutex> lk(trackMu);
      if (quit) return;
      collectMapper(false);
      if (!last && vio && vio->metric() && (int)kfs.size() - 1 > mapr.lastKs) {
        postMapper((int)kfs.size() - 1);
        finishMapper(true);
      }
      std::lock_guard<std::mutex> lk2(liveMu);
      mapperStatus(&istat);
      lastFrame.mapEpoch = mapEpoch;
    });
  }

  // Who corrects the map's scale and gravity (reviewer R8): Vio's refinements until a pass is
  // applied, the mapper from then on, Vio again from any refusal (the revisit detector, the gate,
  // a disagreeing confirmation pair) or a withdrawal. Every switch is logged with its cause and
  // the scale and gravity of the moment (mapper on only).
  void setOwner(bool mapper, const char* why) {
    if (mapr.ownerMapper == mapper) return;
    mapr.ownerMapper = mapper;
    mapr.switches++;
    vio->setMapperOwns(mapper);
    const cv::Vec3d g = vio->gravity();
    const double tilt = std::acos(std::max(-1.0, std::min(1.0, -g[2] / cv::norm(g)))) * 180 / CV_PI;
    const InertialStatus st = vio->status();
    std::printf("mapper: owner -> %s at kf %zu (frame %d): %s; map scale total %.5f, last IMU check x%.4f (sigma %.2f%%), "
                "claim sigma %.2f%%, gravity %.3f deg from -z\n",
                mapper ? "mapper" : "Vio", kfs.size() - 1, frameIdx, why, scaleTotal, st.checkScale, 100 * st.checkSigma,
                100 * vio->scaleSigma(), tilt);
  }

  // Applies a gated pass (mapper.hpp, applyMapperResult) to the map, the inertial states, the
  // dense results and the live pose.
  void applyMapper(bool say) {
    // The window bundle adjustment's job holds poses from before the apply: collected first.
    // (The scanner collects at keyframe insertion, after it; the fuzz collects anywhere.)
    while (be.pending) finishBackend();
    // The map was transformed while the pass ran (a refinement by Vio, or the test scale error):
    // the job and the result move with it, with the operations transformMap used, so that the
    // job's copies of untouched keyframes and points stay bitwise equal to the map's.
    for (const Vio::Transform& T : mapr.since) {
      const cv::Matx33d Rt = T.R.t(), sR = T.R * T.s;
      auto move = [&](Pose& P) {
        P.R = P.R * Rt;
        P.t *= T.s;
      };
      for (MapperJob::Kf& k : mapr.job.kfs) {
        move(k.pose);
        k.v = sR * k.v;
      }
      for (cv::Vec3d& X : mapr.job.X) X = T.s * (T.R * X);
      mapr.job.gravity = T.R * mapr.job.gravity;
      for (Pose& P : mapr.res.poses) move(P);
      for (cv::Vec3d& v : mapr.res.v) v = sR * v;
      for (cv::Vec3d& X : mapr.res.X) X = T.s * (T.R * X);
      mapr.res.gravity = T.R * mapr.res.gravity;
    }
    if (say && !mapr.since.empty())
      std::printf("mapper: %zu map transform(s) while the pass ran: job and result moved with the map\n", mapr.since.size());
    mapr.since.clear();
    Vio& V = *vio;
    const MapperJob& j = mapr.job;
    const MapperResult& r = mapr.res;
    const int n = (int)kfs.size();
    MapperMap m;
    m.poses.resize(n);
    m.v.resize(n);
    m.bg.resize(n);
    m.ba.resize(n);
    for (int k = 0; k < n; k++) {
      m.poses[k] = kfs[k].pose;
      m.v[k] = V.kf[k].v;
      m.bg[k] = V.kf[k].bg;
      m.ba[k] = V.kf[k].ba;
    }
    m.X.resize(pts.size());
    m.refKf.assign(pts.size(), -1);
    for (size_t p = 0; p < pts.size(); p++) {
      m.X[p] = pts[p].X;
      for (const Obs& o : pts[p].obs)
        if (o.kf <= j.ks) m.refKf[p] = std::max(m.refKf[p], o.kf);
    }
    // Invariant (2): the live pose relative to the newest keyframe, before.
    const Pose& kn = kfs[n - 1].pose;
    const cv::Matx33d relR0 = curPose.R * kn.R.t();
    const cv::Vec3d relT0 = curPose.t - relR0 * kn.t;
    const MapperApplied a = applyMapperResult(j, r, &m);
    const Sim3& D = a.deltaKs;
    int removed = 0, nowBad = 0;
    {
      std::lock_guard<std::mutex> lk(mapMu);
      for (int k = 0; k < n; k++) {
        kfs[k].pose = m.poses[k];
        // Dense points stay as merged (in the keyframe's coordinates): the keyframe's scale f
        // carries the change into its chunk's model matrix, as transformMap does.
        const double f = a.denseScale[k];
        if (f != 1.0) {
          kfs[k].f *= f;
          if (!kfs[k].zgrid.empty()) kfs[k].zgrid *= f;
          denseF[k] *= f;
        }
      }
      for (size_t p = 0; p < pts.size(); p++) pts[p].X = m.X[p];
      // Observations the pass found to be outliers.
      for (const auto& o : r.outliers) {
        MapPoint& mp = pts[j.pointId[o.first]];
        const size_t before = mp.obs.size();
        mp.obs.erase(std::remove_if(mp.obs.begin(), mp.obs.end(), [&](const Obs& q) { return q.kf == o.second; }),
                     mp.obs.end());
        removed += (int)(before - mp.obs.size());
        if (mp.obs.size() < 2 && !mp.bad) {
          mp.bad = true;
          nowBad++;
        }
      }
      // Un-merges: the flagged observations of a point that did not fit leave it for a new one.
      for (const MapperResult::Split& sp : r.splits) {
        if (sp.kfs.empty()) continue;
        const int pid = j.pointId[sp.point];
        const int nid = (int)pts.size();
        pts.emplace_back();
        MapPoint &mp = pts[pid], &np = pts[nid];
        np.X = mp.X;
        np.bgr = mp.bgr;
        size_t keep = 0;
        for (size_t i = 0; i < mp.obs.size(); i++) {
          const Obs o = mp.obs[i];
          if (std::find(sp.kfs.begin(), sp.kfs.end(), o.kf) != sp.kfs.end()) {
            np.obs.push_back(o);
            for (int& q : kfs[o.kf].mps)
              if (q == pid) q = nid;
          } else {
            mp.obs[keep++] = o;
          }
        }
        mp.obs.resize(keep);
        // Live tracks follow the newer visit.
        const int newest = np.obs.empty() ? -1 : np.obs.back().kf;
        for (Track& t : tracks)
          if (t.mp == pid && t.kf >= newest) t.mp = nid;
        mapr.unmerged++;
      }
      if (ctl.size() < pts.size()) ctl.resize(pts.size() + 1024);
      mapEpoch++;  // the map's transform count (Snapshot::mapEpoch), once per applied pass
      mapr.relocSinceApply = false;
      metricMap = true;
      up = -r.gravity * (1.0 / cv::norm(r.gravity));
      std::lock_guard<std::mutex> lk2(liveMu);
      livePose = D.apply(livePose);
    }
    for (int k = 0; k < n; k++) {
      V.kf[k].v = m.v[k];
      V.kf[k].bg = m.bg[k];
      V.kf[k].ba = m.ba[k];
    }
    V.relinearize(0, n - 1);
    mapr.applied++;
    V.mapperApplied(D.s, D.R, D.t, r.gravity);
    curPose = D.apply(curPose);
    prevPose = D.apply(prevPose);
    pred.P = D.apply(pred.P);
    lastKfCenter = D.apply(lastKfCenter);
    // S2.5: the relocalisations' world-frame state takes the live correction D, as for a
    // transform: the loss guard's attitudes turn by D.R (a history of the live track, so only its
    // frame changes); the whole-map relocalisation drops its snapshots, chains and an answer in
    // flight and moves its probation pose; the targets' poses (used for their depth range) move by D.
    if (!D.identity) {
      if (guard) guard->transformWorld(D.R);
      if (greloc) greloc->transformWorld(D.s, D.R, D.t);
      for (RelocTarget& rt : reloc) rt.pose = D.apply(rt.pose);
    } else if (greloc) {
      greloc->transformWorld(1, cv::Matx33d::eye());  // older keyframes moved: snapshots are stale
    }
    const Pose& kn1 = kfs[n - 1].pose;
    const cv::Matx33d relR1 = curPose.R * kn1.R.t();
    const cv::Vec3d relT1 = curPose.t - relR1 * kn1.t;
    cv::Vec3d rv;
    cv::Rodrigues(cv::Matx33d(relR1 * relR0.t()), rv);
    const double dT = cv::norm(relT1 - D.s * relT0), dR = cv::norm(rv);
    mapr.maxLiveT = std::max(mapr.maxLiveT, dT);
    mapr.maxLiveR = std::max(mapr.maxLiveR, dR);
    markDirty(true);
    if (say)
      std::printf("mapper: applied pass at kf %d (epoch %llu): keyframes %d mapper / %d delta / %d kept / %d after; points "
                  "%d mapper / %d delta / %d kept / %d moved; %d cross-visit obs on %d points, %zu un-merged; %d outlier "
                  "obs removed (%d points now bad); live pose "
                  "relative to the newest keyframe moved %.2g / %.2g rad beyond Delta_ks's scale\n",
                  j.ks, (unsigned long long)mapEpoch, a.kfMapper, a.kfDelta, a.kfKept, a.kfAfter, a.ptMapper,
                  a.ptDelta, a.ptKept, a.ptMoved, r.crossVisitObs, r.crossVisitPoints, r.splits.size(), removed, nowBad,
                  dT, dR);
  }

  // ------------------------------------------------------------------ relocalisation

  // After tracking is lost: tries to find a recent keyframe's map points in the current frame.
  // Works once the camera looks at roughly what that keyframe saw. Each frame tries the newest
  // keyframe and one older one in turn (RelocTarget). While coasting, the search starts where
  // the IMU pose projects the points; otherwise (or if that fails) from the global image shift
  // since the keyframe.
  void relocalize(const std::vector<cv::Mat>& pyr, const cv::Mat& gray) {
    // S2.5 diagnosis: SFM_NO_LOCAL_RELOC turns this re-acquisition off, so the twin scenes test the
    // whole-map relocalisation alone.
    static const bool off = std::getenv("SFM_NO_LOCAL_RELOC") != nullptr;
    if (reloc.empty() || off) return;
    cv::Mat small, smallF;
    cv::resize(gray, small, cv::Size(160, 120), 0, 0, cv::INTER_AREA);
    small.convertTo(smallF, CV_32F);
    const int nt = (int)reloc.size();
    const int older = nt > 1 ? nt - 2 - (relocTry++ % (nt - 1)) : -1;
    for (int ti : {nt - 1, older}) {
      if (ti < 0) continue;
      const RelocTarget& T = reloc[ti];
      const size_t n = T.pts.size();
      if (n < 20) continue;
      const double cur = cv::mean(gray)[0];
      std::vector<cv::Mat> gp;  // this frame at the target's exposure, if that differs
      if (T.mean > 1 && cur > 1 && std::abs(std::log(T.mean / cur)) > 0.05) {
        cv::Mat g2;
        gray.convertTo(g2, CV_8U, T.mean / cur);
        cv::buildOpticalFlowPyramid(g2, gp, kltWin, cfg.kltLevels, true);
      }
      const std::vector<cv::Mat>& P = gp.empty() ? pyr : gp;
      if (pred.inertial) {
        std::vector<cv::Point2f> guess(T.pts);
        for (size_t i = 0; i < n; i++) {
          cv::Point2d uv;
          if (project(K, pred.P, pts[T.mps[i]].X, uv)) guess[i] = cv::Point2f((float)uv.x, (float)uv.y);
        }
        if (relocalizeFrom(T, P, guess)) return;
      }
      double response = 0;
      cv::Point2d sh = cv::phaseCorrelate(T.small, smallF, hann, &response);
      cv::Point2f shift(0, 0);
      if (response > 0.08)
        shift = cv::Point2f((float)(sh.x * size.width / 160.0), (float)(sh.y * size.height / 120.0));
      std::vector<cv::Point2f> guess(n);
      for (size_t i = 0; i < n; i++) guess[i] = T.pts[i] + shift;
      if (relocalizeFrom(T, P, guess)) return;
    }
  }

  // Tracks a keyframe's corners into this frame from the guessed positions and solves the pose
  // from their points.
  bool relocalizeFrom(const RelocTarget& T, const std::vector<cv::Mat>& pyr, std::vector<cv::Point2f> cur) {
    const size_t n = T.pts.size();
    std::vector<cv::Point2f> back(T.pts);
    std::vector<uchar> st, st2;
    std::vector<float> err;
    const cv::TermCriteria crit(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01);
    cv::calcOpticalFlowPyrLK(T.pyr, pyr, T.pts, cur, st, err, kltWin, cfg.kltLevels, crit,
                             cv::OPTFLOW_USE_INITIAL_FLOW);
    cv::calcOpticalFlowPyrLK(pyr, T.pyr, cur, back, st2, err, kltWin, cfg.kltLevels, crit,
                             cv::OPTFLOW_USE_INITIAL_FLOW);
    tracks.clear();
    const double fb = cfg.fbThreshold * s;
    for (size_t i = 0; i < n; i++) {
      if (!st[i] || !st2[i] || cv::norm(back[i] - T.pts[i]) > fb || !inside(cur[i])) continue;
      if (pts[T.mps[i]].bad) continue;
      Track t;
      t.px = cur[i];
      t.kfPx = T.pts[i];
      t.mp = T.mps[i];
      tracks.push_back(std::move(t));
    }
    static const bool dbg = std::getenv("SFM_RELOC_DEBUG") != nullptr;
    const size_t klt = tracks.size();
    const Pose before = curPose;
    const bool posed = klt >= 30 && estimatePose();
    if (dbg)
      std::printf("reloc frame %d: target of %zu corners, %zu followed, pose %s (%zu inliers)\n", frameIdx, n, klt,
                  posed ? "ok" : "failed", tracks.size());
    if (!posed || tracks.size() < 25) {
      tracks.clear();
      return false;
    }
    // S2.5 review M1: the same acceptance as the whole-map relocalisation before tracking resumes.
    // SFM_LOCAL_RELOC_UNCHECKED (diagnosis) logs the checks but accepts as before.
    static const bool unchecked = std::getenv("SFM_LOCAL_RELOC_UNCHECKED") != nullptr;
    std::string why;
    const auto c0 = std::chrono::steady_clock::now();
    const std::string neg = localInlierCoverage(pyr, &T, &why);
    const double negMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
    std::string dr;
    if (why.empty() && guard) {
      const LossGuard::Verdict v = guard->check(frameT, curPose);
      dr = "; " + guard->describe(v);
      if (!v.ok) why = v.why;
    }
    std::fprintf(stderr, "local reloc frame %d (t %.3f): %zu followed, %zu inliers; %s [%.1f ms]%s; %s%s\n", frameIdx, frameT,
                 klt, tracks.size(), neg.c_str(), negMs, dr.c_str(), why.empty() ? "accepted" : "rejected: ", why.c_str());
    if (!why.empty() && !unchecked) {
      tracks.clear();
      curPose = before;
      return false;
    }
    state = State::Tracking;
    framesSinceKf = 0;
    mapr.relocSinceApply = true;  // the mapper's result gate is wide until the next applied pass
    onTracked();
    return true;
  }

  // S2.5 review M1a for the local path: an inlier-coverage test, not independent negative
  // evidence. The points of every recent target keyframe (RelocTarget, each point once, newest
  // target first) that should be in view at the solved pose (in front, inside the searched part of
  // the image, depth within that target's own range) are predicted; the pose's inliers count as
  // found, and the rest are searched for by KLT from their target, started at their projections
  // (found when it converges within 4 s px of that, both ways). That search finds almost none of
  // them, on twins and on genuine re-acquisitions alike, so the counts are in effect the inliers'
  // coverage of what the recent targets saw; a quadrant the inliers leave empty while the others
  // are full is refused by negativeEvidence's test. The independent defences on this path are the
  // LossGuard's rotation and position gates. Sets *why to "inlier coverage" when it refuses;
  // returns the counts and verdicts, with and without the inliers. With SFM_RELOC_DEBUG it also
  // searches the inliers themselves from the targets that hold them (a control for the search)
  // and logs why the others were not found.
  std::string localInlierCoverage(const std::vector<cv::Mat>& pyr, const RelocTarget* solvedFrom, std::string* why) {
    static const bool dbg = std::getenv("SFM_RELOC_DEBUG") != nullptr;
    std::vector<char> inl(pts.size(), 0), seen(pts.size(), 0);
    for (const Track& t : tracks)
      if (t.mp >= 0) inl[t.mp] = 1;
    int nq[4] = {0, 0, 0, 0}, fq[4] = {0, 0, 0, 0}, nx[4] = {0, 0, 0, 0}, fx[4] = {0, 0, 0, 0};
    // Diagnosis: [0] inliers (control), [1] others from the solved target, [2] others from other targets.
    int dN[3] = {0, 0, 0}, dF[3] = {0, 0, 0}, dSt[3] = {0, 0, 0}, dFb[3] = {0, 0, 0}, dFar[3] = {0, 0, 0};
    std::vector<double> farPx;
    const double bd = 12 * s, fb = cfg.fbThreshold * s;
    const cv::TermCriteria crit(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01);
    int searched = 0;
    for (int ti = (int)reloc.size() - 1; ti >= 0; ti--) {
      const RelocTarget& T = reloc[ti];
      std::vector<double> z;
      for (int mp : T.mps)
        if (!pts[mp].bad) {
          const double zz = T.pose.apply(pts[mp].X)[2];
          if (zz > 0) z.push_back(zz);
        }
      if (z.size() < 10) continue;
      std::sort(z.begin(), z.end());
      const double zlo = 0.8 * z[z.size() / 20], zhi = 1.25 * z[z.size() - 1 - z.size() / 20];
      std::vector<cv::Point2f> from, to;
      std::vector<int> qd, kind;
      for (size_t i = 0; i < T.mps.size(); i++) {
        const int mp = T.mps[i];
        if (pts[mp].bad || seen[mp]) continue;
        const cv::Vec3d Xc = curPose.apply(pts[mp].X);
        if (Xc[2] < zlo || Xc[2] > zhi) continue;
        cv::Point2d uv;
        if (!project(K, curPose, pts[mp].X, uv) || uv.x < bd || uv.y < bd || uv.x >= size.width - bd ||
            uv.y >= size.height - bd)
          continue;
        if (!undistValid.empty() && !undistValid.at<uchar>((int)uv.y, (int)uv.x)) continue;
        seen[mp] = 1;
        const int q = (uv.x >= 0.5 * size.width) + 2 * (uv.y >= 0.5 * size.height);
        nq[q]++;
        if (inl[mp]) {
          fq[q]++;
          if (!dbg) continue;
        }
        from.push_back(T.pts[i]);
        to.push_back(cv::Point2f((float)uv.x, (float)uv.y));
        qd.push_back(q);
        kind.push_back(inl[mp] ? 0 : &T == solvedFrom ? 1 : 2);
      }
      if (from.empty()) continue;
      std::vector<cv::Point2f> cur(to), back(from);
      std::vector<uchar> st, st2;
      std::vector<float> err;
      cv::calcOpticalFlowPyrLK(T.pyr, pyr, from, cur, st, err, kltWin, cfg.kltLevels, crit, cv::OPTFLOW_USE_INITIAL_FLOW);
      cv::calcOpticalFlowPyrLK(pyr, T.pyr, cur, back, st2, err, kltWin, cfg.kltLevels, crit, cv::OPTFLOW_USE_INITIAL_FLOW);
      for (size_t i = 0; i < from.size(); i++) {
        const bool ok = st[i] && st2[i], fbOk = ok && cv::norm(back[i] - from[i]) <= fb;
        const double d = cv::norm(cur[i] - to[i]);
        const bool f = fbOk && d <= 4 * s;
        const int k = kind[i];
        dN[k]++;
        dF[k] += f;
        dSt[k] += !ok;
        dFb[k] += ok && !fbOk;
        dFar[k] += fbOk && !f;
        if (k == 2 && fbOk && !f) farPx.push_back(d);
        if (k == 0) continue;
        searched++;
        fq[qd[i]] += f;
        nx[qd[i]]++;
        fx[qd[i]] += f;
      }
    }
    const NegVerdict v = negativeEvidence(nq, fq), vx = negativeEvidence(nx, fx);
    if (v.available && v.log10P < kNegMaxLog10P && !noNegativeEvidence()) *why = "inlier coverage";
    if (dbg) {
      std::sort(farPx.begin(), farPx.end());
      std::fprintf(stderr,
                   "local coverage detail frame %d: searched/found (KLT failed, fb failed, converged > 4 s px) for inliers "
                   "%d/%d (%d %d %d), solved target's others %d/%d (%d %d %d), other targets' others %d/%d (%d %d %d, "
                   "median miss %.1f px)\n",
                   frameIdx, dN[0], dF[0], dSt[0], dFb[0], dFar[0], dN[1], dF[1], dSt[1], dFb[1], dFar[1], dN[2], dF[2],
                   dSt[2], dFb[2], dFar[2], farPx.empty() ? -1.0 : farPx[farPx.size() / 2]);
    }
    char b[360];
    std::snprintf(b, sizeof b,
                  "inlier coverage over %zu targets, %d searched; found %d/%d %d/%d %d/%d %d/%d (%s), without inliers %d/%d "
                  "%d/%d %d/%d %d/%d (%s)",
                  reloc.size(), searched, fq[0], nq[0], fq[1], nq[1], fq[2], nq[2], fq[3], nq[3], describe(v).c_str(), fx[0],
                  nx[0], fx[1], nx[1], fx[2], nx[2], fx[3], nx[3], describe(vx).c_str());
    return b;
  }

  // S2.5: whole-map relocalisation (reloc.hpp), once per frame after the state machine. Posts and
  // collects queries; installs a confirmed pose the way relocalizeFrom does, on probation.
  void globalReloc(const FrameInput& in, const cv::Mat& gray, const std::vector<cv::Mat>& pyr) {
    RelocDriver::Frame f;
    f.idx = frameIdx;
    f.t = frameT;
    f.state = state;
    f.metric = vio->metric();
    f.canPost = !be.pending;
    f.pose = curPose;
    f.up = in.up;
    auto makeMap = [&] {
      auto m = std::make_shared<RelocMap>();
      m->up = up;  // the map's world up (S2.5 review M2)
      m->X.resize(pts.size());
      m->bad.resize(pts.size());
      for (size_t i = 0; i < pts.size(); i++) {
        m->X[i] = pts[i].X;
        m->bad[i] = pts[i].bad;
      }
      m->obsStart.assign(pts.size() + 1, 0);
      for (size_t i = 0; i < pts.size(); i++) m->obsStart[i + 1] = m->obsStart[i] + (uint32_t)pts[i].obs.size();
      m->obs.reserve(m->obsStart.back());
      for (const MapPoint& mp : pts)
        for (const Obs& o : mp.obs) m->obs.push_back({o.kf, o.px.x, o.px.y});
      for (size_t k = 0; k < kfs.size(); k++) {
        m->kfPose.push_back(kfs[k].pose);
        m->kfTime.push_back(k < vio->kf.size() ? vio->kf[k].t : -1);
      }
      return m;
    };
    RelocDriver::Accept a;
    if (!greloc->step(f, gray, pyr, makeMap, &a)) return;
    // Follow the matches from the query frame into this one, starting where the query pose turned
    // by the gyro puts their points.
    Pose guess = a.P;
    cv::Matx33d R;
    if (frameT > a.t && vio->cameraRotation(a.t, frameT, &R)) {
      const cv::Vec3d C = guess.center();
      guess.R = R * guess.R;
      guess.t = -(guess.R * C);
    }
    const size_t n = a.ids.size();
    std::vector<cv::Point2f> cur(a.px), back(a.px);
    for (size_t i = 0; i < n; i++) {
      cv::Point2d uv;
      if (project(K, guess, pts[a.ids[i]].X, uv)) cur[i] = cv::Point2f((float)uv.x, (float)uv.y);
    }
    std::vector<uchar> st, st2;
    std::vector<float> err;
    const cv::TermCriteria crit(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 30, 0.01);
    if (n > 0) {
      cv::calcOpticalFlowPyrLK(a.pyr, pyr, a.px, cur, st, err, kltWin, cfg.kltLevels, crit, cv::OPTFLOW_USE_INITIAL_FLOW);
      cv::calcOpticalFlowPyrLK(pyr, a.pyr, cur, back, st2, err, kltWin, cfg.kltLevels, crit, cv::OPTFLOW_USE_INITIAL_FLOW);
    }
    tracks.clear();
    for (size_t i = 0; i < n; i++) {
      if (!st[i] || !st2[i] || cv::norm(back[i] - a.px[i]) > cfg.fbThreshold * s || !inside(cur[i])) continue;
      if (pts[a.ids[i]].bad) continue;
      Track t;
      t.px = t.kfPx = cur[i];
      t.mp = a.ids[i];
      tracks.push_back(std::move(t));
    }
    const size_t followed = tracks.size();
    const bool posed = followed >= 30 && estimatePose();  // still Lost: minimal solves from nothing
    if (!posed || tracks.size() < 25) {
      greloc->installFailed(frameIdx, followed, posed ? tracks.size() : 0);
      tracks.clear();
      return;
    }
    state = State::Tracking;
    framesSinceKf = 0;
    vio->dropAnchor();  // stale; re-anchored when probation passes
    setLive();
    relocAnchors = true;
    greloc->startProbation(frameIdx, frameT, curPose, tracks.size());
  }

  // ------------------------------------------------------------------ dense worker

  // Dense stereo of keyframe `id`, in the back end's pattern so that a replay gives the same
  // cloud every time. The job's inputs (the two poses and images, the depth range, the partner)
  // are taken here on the tracking thread, at a fixed point in the frame sequence; the worker
  // only computes the stereo; the result is merged into the map (integrateDense, against the
  // poses and the previous dense keyframes as they are then) by the tracking thread kDenseFrames
  // frames later, in order. Before, the worker read the poses and merged whenever it got to the
  // job, relative to back-end collections that move them: two runs of one binary on V1_01 gave
  // 1,172,680 and 1,188,861 dense points. With Config::denseWait (the host harness) a result not
  // ready by then is waited for; the app takes it at the first frame after it is ready instead,
  // never stalling the camera.
  static constexpr int kDenseFrames = 6;

  void enqueueDense(int id) {
    if (!cfg.dense) return;
    auto job = std::make_shared<DenseJob>();
    job->id = id;
    job->collectAt = frameIdx + kDenseFrames;
    {
      std::lock_guard<std::mutex> lk(mapMu);
      job->scaleThen = denseF[id];
      const Keyframe& kf = kfs[id];
      std::vector<double> zs;
      for (int m : kf.mps) {
        if (pts[m].bad) continue;
        double z = kf.pose.apply(pts[m].X)[2];
        if (z > 0) zs.push_back(z);
      }
      if (zs.size() >= 30 && !kf.gray.empty()) {
        job->zNear = 0.75 * percentile(zs, 0.02);
        job->zFar = 1.4 * percentile(zs, 0.98);
        job->partner = pickPartner(id, percentile(zs, 0.5));
      }
      if (job->partner >= 0) {
        job->Pi = kf.pose;
        job->Pj = kfs[job->partner].pose;
        job->gi = kf.gray;
        job->gj = kfs[job->partner].gray;
      }
    }
    denseJobs.push_back(job);
    densePending = (int)denseJobs.size();
    {
      std::lock_guard<std::mutex> lk(qMu);
      if (job->partner < 0) job->done = true;  // nothing to compute; still collected in order
      else queue.push_back(job);
    }
    qCv.notify_all();
  }

  void denseLoop() {
    for (;;) {
      std::shared_ptr<DenseJob> job;
      {
        std::unique_lock<std::mutex> lk(qMu);
        qCv.wait(lk, [&] { return quit.load() || !queue.empty(); });
        if (quit) return;
        job = queue.front();
        queue.pop_front();
        denseBusy = true;
      }
      cv::Mat xyz;
      const bool ok = stereoDepth(K, job->Pi, job->Pj, job->gi, job->gj, job->zNear, job->zFar, cfg.maxDisparities, xyz);
      {
        std::lock_guard<std::mutex> lk(qMu);
        job->ok = ok;
        job->xyz = xyz;
        job->done = true;
        denseBusy = false;
      }
      qCv.notify_all();
      // No more frames to collect at: the worker merges what is ready itself.
      if (finished) {
        std::lock_guard<std::mutex> lk(trackMu);
        collectDense(true);
      }
    }
  }

  // Merges dense results, oldest first: those due at this frame (waiting for them with
  // Config::denseWait), or after finish() every one that is ready. Under trackMu (the tracking
  // thread's, or after finish() whoever drains).
  void collectDense(bool afterFinish) {
    bool any = false;
    while (!denseJobs.empty()) {
      const std::shared_ptr<DenseJob> job = denseJobs.front();
      if (!afterFinish && frameIdx < job->collectAt) break;
      {
        std::unique_lock<std::mutex> lk(qMu);
        if (!job->done) {
          if (afterFinish || !cfg.denseWait) break;
          qCv.wait(lk, [&] { return job->done; });
        }
      }
      denseJobs.pop_front();
      {
        std::lock_guard<std::mutex> lk(mapMu);
        if (job->ok) {
          cv::Mat xyz = job->xyz;
          const double f = denseF[job->id];
          if (f != job->scaleThen) xyz *= f / job->scaleThen;  // rescaled meanwhile
          integrateDense(job->id, xyz);
        }
        // Keyframes far enough behind are never paired again.
        for (; imagesReleased < job->id - 8; imagesReleased++) {
          kfs[imagesReleased].gray.release();
          kfs[imagesReleased].colorHalf.release();
        }
      }
      any = true;
    }
    // densePending drops only after the merge is in the map and the map is marked dirty: waitIdle
    // reads densePending == 0 with the map clean as "nothing left to publish". Lowered at the
    // pop, as it was, waitIdle could return between the pop and integrateDense, and the
    // scenarios' snapshot then lacked the last dense keyframe in some runs (suite dense columns
    // of gentle-land and gentle-wrong differing by 0.1 mm between two runs of one binary).
    if (any) markDirty(true);
    densePending = (int)denseJobs.size();
  }

  // Must hold mapMu. Picks an earlier keyframe to pair with: sideways baseline, similar viewing
  // direction, and a disparity near 8% of the image width at the scene's median depth.
  int pickPartner(int id, double zMed) const {
    const Keyframe& kf = kfs[id];
    const cv::Vec3d Ci = kf.pose.center(), zi = row3(kf.pose.R);
    const double f = 0.5 * (K.fx + K.fy), W = size.width, target = 0.08 * W;
    int best = -1;
    double bestScore = 1e18;
    for (int c = id - 1; c >= std::max(0, id - 8); c--) {
      const Keyframe& o = kfs[c];
      if (o.gray.empty()) continue;
      const cv::Vec3d b = o.pose.center() - Ci, zj = row3(o.pose.R);
      const double B = cv::norm(b);
      if (B < 1e-9) continue;
      if (std::max(std::abs(b.dot(zi)), std::abs(b.dot(zj))) > 0.7 * B) continue;
      if (zi.dot(zj) < 0.866) continue;
      const double d = f * B / zMed;
      if (d < 0.025 * W || d > 0.2 * W) continue;
      const double score = std::abs(d - target);
      if (score < bestScore) {
        bestScore = score;
        best = c;
      }
    }
    return best;
  }

  // Must hold mapMu. Cross-checks keyframe id's raw stereo against the two previous dense
  // keyframes and adds what is new:
  //  - a cell whose depth matches an earlier keyframe is the same surface seen again. The earlier
  //    point gains support, and the cell is dropped as a duplicate, unless this view samples the
  //    surface at least three times as finely (closer, or more head-on), in which case it is
  //    added, already confirmed;
  //  - a cell that matches nothing is added unconfirmed and shows up once a later keyframe
  //    agrees with it.
  void integrateDense(int id, const cv::Mat& xyz) {
    Keyframe& kf = kfs[id];
    const int gw = xyz.cols, gh = xyz.rows;
    kf.zgrid = cv::Mat(gh, gw, CV_32F, cv::Scalar(0));
    kf.idx = cv::Mat(gh, gw, CV_32S, cv::Scalar(-1));
    struct Rel {
      Keyframe* kf;
      cv::Matx33d R;
      cv::Vec3d t;
      std::vector<int> target;  // per cell of this keyframe: matching cell in kf, or -1
      std::vector<int> hits;    // per cell of kf: how many of this keyframe's cells match it
      bool supported = false;   // some support of kf's points was raised
    };
    std::vector<Rel> rel;
    for (int r : denseRecent) {
      Keyframe& o = kfs[r];
      Rel e;
      e.kf = &o;
      e.R = o.pose.R * kf.pose.R.t();
      e.t = o.pose.t - e.R * kf.pose.t;
      e.target.assign((size_t)gw * gh, -1);
      e.hits.assign((size_t)gw * gh, 0);
      rel.push_back(std::move(e));
    }
    const double tol = cfg.denseDepthTolerance;
    for (int y = 0; y < gh; y++) {
      const cv::Vec3f* row = xyz.ptr<cv::Vec3f>(y);
      for (int x = 0; x < gw; x++) {
        if (row[x][2] <= 0) continue;
        kf.zgrid.at<float>(y, x) = row[x][2];
        const cv::Vec3d Xc(row[x][0], row[x][1], row[x][2]);
        for (Rel& e : rel) {
          const cv::Vec3d Xo = e.R * Xc + e.t;
          if (Xo[2] <= 0) continue;
          const int ox = halfCell(K.fx * Xo[0] / Xo[2] + K.cx);
          const int oy = halfCell(K.fy * Xo[1] / Xo[2] + K.cy);
          if (ox < 0 || oy < 0 || ox >= gw || oy >= gh) continue;
          const float zo = e.kf->zgrid.at<float>(oy, ox);
          if (zo <= 0 || std::abs(zo - Xo[2]) > tol * Xo[2]) continue;
          e.target[(size_t)y * gw + x] = oy * gw + ox;
          e.hits[(size_t)oy * gw + ox]++;
        }
      }
    }
    for (int y = 0; y < gh; y++) {
      const cv::Vec3f* row = xyz.ptr<cv::Vec3f>(y);
      for (int x = 0; x < gw; x++) {
        if (row[x][2] <= 0) continue;
        bool seen = false, finer = true;
        for (Rel& e : rel) {
          const int tgt = e.target[(size_t)y * gw + x];
          if (tgt < 0) continue;
          seen = true;
          if (e.hits[tgt] < 3) finer = false;
          const int k = e.kf->idx.at<int>(tgt / gw, tgt % gw);
          if (k >= 0 && e.kf->open[k].a < 255) {
            e.kf->open[k].a++;
            e.supported = true;
          }
        }
        if (seen && !finer) continue;
        const cv::Vec3b c = kf.colorHalf.at<cv::Vec3b>(y, x);
        kf.idx.at<int>(y, x) = (int)kf.open.size();
        kf.open.push_back({row[x][0], row[x][1], row[x][2], c[2], c[1], c[0], (uint8_t)(seen ? 1 : 0)});
      }
    }
    // xyz is in the map's current units (see collectDense), so it is merged at the current scale.
    kf.f0 = kf.f;
    kf.denseVersion = ++denseVersions;
    for (const Rel& e : rel)
      if (e.supported) e.kf->denseVersion = ++denseVersions;
    denseRecent.push_back(id);
    while (denseRecent.size() > 2) {
      Keyframe& old = kfs[denseRecent.front()];
      denseRecent.pop_front();
      old.zgrid.release();
      old.idx.release();
      old.open.erase(std::remove_if(old.open.begin(), old.open.end(), [](const Vertex& v) { return v.a == 0; }),
                     old.open.end());
      // The same points a snapshot shows of an open chunk (support > 0, in order), so the
      // version stays: a viewer holding them uploads nothing.
      old.open.shrink_to_fit();
      if (!old.open.empty()) old.frozen = std::make_shared<const std::vector<Vertex>>(std::move(old.open));
      old.open = std::vector<Vertex>();
    }
  }

  // ------------------------------------------------------------------ publisher

  void markDirty(bool map) {
    {
      std::lock_guard<std::mutex> lk(pubMu);
      if (map) mapDirty = true;
      liveDirty = true;
    }
    pubCv.notify_all();
  }

  void publishLoop() {
    std::unique_lock<std::mutex> lk(pubMu);
    for (;;) {
      pubCv.wait(lk, [&] { return quit.load() || mapDirty || liveDirty; });
      if (quit) return;
      const bool map = mapDirty;
      mapDirty = liveDirty = false;
      building = true;
      std::shared_ptr<const Snapshot> prev = current;
      lk.unlock();
      std::shared_ptr<Snapshot> snap = buildSnapshot(*prev, map);
      lk.lock();
      snap->version = ++version;
      current = snap;
      building = false;
      pubCv.wait_for(lk, std::chrono::milliseconds(70), [&] { return quit.load(); });
      if (quit) return;
    }
  }

  // Read under mapMu, so the live pose is in the same coordinates as the map it is drawn in.
  void readLive(Pose* live, bool* have) const {
    std::lock_guard<std::mutex> lk(liveMu);
    *live = livePose;
    *have = haveLive;
  }

  std::shared_ptr<Snapshot> buildSnapshot(const Snapshot& prev, bool map) {
    auto snap = std::make_shared<Snapshot>(prev);
    snap->lines.clear();
    std::vector<cv::Vec3d> centers;
    Pose live;
    bool have = false;
    if (map) {
      auto out = std::make_shared<std::vector<Vertex>>();
      auto surface = std::make_shared<std::vector<MeshVertex>>();
      std::vector<float> xs, ys, zs;
      std::vector<DenseChunk> dense;
      FeedBuild fb;
      {
        std::lock_guard<std::mutex> lk(mapMu);
        const auto tLocked = std::chrono::steady_clock::now();
        const size_t minObs = kfs.size() >= 4 ? 3 : 2;
        out->reserve(pts.size());
        const double cosMin = std::cos(cfg.minDisplayParallaxDeg * CV_PI / 180.0);
        for (size_t p = 0; p < pts.size(); p++) {
          const MapPoint& mp = pts[p];
          if (mp.bad || mp.obs.size() < minObs) continue;
          if (cfg.controlOnly && (p >= ctl.size() || ctl[p].views.empty() || ctl[p].flat)) continue;
          // Show a point once its first and latest views are far enough apart to pin its depth.
          const cv::Vec3d u = mp.X - kfs[mp.obs.front().kf].pose.center();
          const cv::Vec3d v = mp.X - kfs[mp.obs.back().kf].pose.center();
          if (kfs.size() >= 4 && u.dot(v) > cosMin * cv::norm(u) * cv::norm(v)) continue;
          out->push_back(vertex(mp.X, mp.bgr[2], mp.bgr[1], mp.bgr[0]));
        }
        snap->numSparse = (int)out->size();
        const std::vector<int>& photos = mesh->photos();
        snap->photos.assign(photos.size(), {});
        for (size_t i = 0; i < photos.size(); i++)
          if (photos[i] >= 0) snap->photos[i] = {photos[i], kfPhoto[photos[i]]};
        for (size_t i = 0; i < mesh->triangles().size(); i++) {
          const Mesh::Tri& t = mesh->triangles()[i];
          if (pts[t[0]].bad || pts[t[1]].bad || pts[t[2]].bad) continue;
          const int k = i < mesh->views().size() ? mesh->views()[i] : -1;
          const auto place = k < 0 ? photos.end() : std::find(photos.begin(), photos.end(), k);
          for (int id : t) {
            const cv::Vec3d X = pts[id].X + mesh->shift(id);
            MeshVertex v{(float)X[0], (float)X[1], (float)X[2], pts[id].bgr[2], pts[id].bgr[1], pts[id].bgr[0], 255, 0, 0, 1, -1};
            if (place != photos.end() && kfPhoto[k]) {
              const cv::Vec3d c = kfs[k].pose.R * X + kfs[k].pose.t;
              v.u = (float)((K.fx * c[0] + (K.cx + 0.5) * c[2]) / size.width);
              v.v = (float)((K.fy * c[1] + (K.cy + 0.5) * c[2]) / size.height);
              v.w = (float)c[2];
              v.photo = (float)(place - photos.begin());
            }
            surface->push_back(v);
          }
        }
        // Dense: the chunk list. Frozen chunks are shared as they are; an open chunk's visible
        // points (support > 0) are copied, unless the previous snapshot already holds them.
        // Matrices are made after the lock is released.
        size_t pi = 0;  // walks prev.dense, also in keyframe order
        for (size_t k = 0; k < kfs.size(); k++) {
          const Keyframe& kf = kfs[k];
          centers.push_back(kf.pose.center());
          if (!kf.hasDense()) continue;
          DenseChunk c;
          c.keyframe = (int)k;
          c.version = kf.denseVersion;
          c.pose = kf.pose;
          c.dscale = kf.f / kf.f0;
          c.epoch = mapEpoch;
          while (pi < prev.dense.size() && prev.dense[pi].keyframe < (int)k) pi++;
          const bool same = pi < prev.dense.size() && prev.dense[pi].keyframe == (int)k && prev.dense[pi].version == c.version;
          if (kf.frozen) {
            c.v = kf.frozen;
          } else if (same) {
            c.v = prev.dense[pi].v;
          } else {
            auto v = std::make_shared<std::vector<Vertex>>();
            size_t n = 0;
            for (const Vertex& p : kf.open) n += p.a != 0;
            v->reserve(n);
            for (const Vertex& p : kf.open)
              if (p.a) v->push_back(p);
            fb.copied += n;
            c.v = std::move(v);
          }
          dense.push_back(std::move(c));
        }
        snap->numKeyframes = (int)kfs.size();
        for (int a = 0; a < 3; a++) snap->up[a] = (float)up[a];
        snap->metric = metricMap;
        snap->mapEpoch = mapEpoch;
        readLive(&live, &have);
        fb.holdMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tLocked).count();
      }
      // Sparse: unchanged points keep the previous vector and version (no upload for a viewer).
      if (prev.points && prev.points->size() == out->size() &&
          std::memcmp(prev.points->data(), out->data(), out->size() * sizeof(Vertex)) == 0) {
        out = std::const_pointer_cast<std::vector<Vertex>>(prev.points);
      } else {
        snap->pointsVersion = prev.pointsVersion + 1;
        fb.bytes += out->size() * sizeof(Vertex);
        fb.sparseBytes = out->size() * sizeof(Vertex);
      }
      if (!prev.mesh || prev.mesh->size() != surface->size() ||
          std::memcmp(prev.mesh->data(), surface->data(), surface->size() * sizeof(MeshVertex)) != 0) {
        snap->mesh = surface;
        snap->meshVersion = prev.meshVersion + 1;
      }
      int nd = 0;
      bool moved = false;
      size_t pi = 0;
      for (DenseChunk& c : dense) {
        const cv::Matx33d Rt = c.pose.R.t();
        const cv::Vec3d C = c.pose.center();
        for (int j = 0; j < 3; j++) {
          for (int i = 0; i < 3; i++) c.model[4 * j + i] = (float)(c.dscale * Rt(i, j));
          c.model[4 * j + 3] = 0;
          c.model[12 + j] = (float)C[j];
        }
        c.model[15] = 1;
        nd += (int)c.v->size();
        while (pi < prev.dense.size() && prev.dense[pi].keyframe < c.keyframe) pi++;
        const DenseChunk* old = pi < prev.dense.size() && prev.dense[pi].keyframe == c.keyframe ? &prev.dense[pi] : nullptr;
        if (old && std::memcmp(old->model, c.model, sizeof c.model) != 0) moved = true;
        if (!old || old->version != c.version) fb.bytes += c.v->size() * sizeof(Vertex);
      }
      snap->dense = std::move(dense);
      snap->numDense = nd;
      if (moved) snap->posesVersion = prev.posesVersion + 1;
      fb.epochChanged = snap->mapEpoch != prev.mapEpoch;
      {
        std::lock_guard<std::mutex> lk(feedMu);
        feed.add(fb);
      }
      // Robust centre and extent from the sparse points.
      const int ns = snap->numSparse;
      if (ns >= 10) {
        xs.resize(ns);
        ys.resize(ns);
        zs.resize(ns);
        for (int i = 0; i < ns; i++) {
          xs[i] = (*out)[i].x;
          ys[i] = (*out)[i].y;
          zs[i] = (*out)[i].z;
        }
        const float cx = percentile(xs, 0.5), cy = percentile(ys, 0.5), cz = percentile(zs, 0.5);
        for (int i = 0; i < ns; i++) {
          const Vertex& v = (*out)[i];
          xs[i] = std::sqrt((v.x - cx) * (v.x - cx) + (v.y - cy) * (v.y - cy) +
                            (v.z - cz) * (v.z - cz));
        }
        snap->center[0] = cx;
        snap->center[1] = cy;
        snap->center[2] = cz;
        snap->radius = std::max(1e-6f, percentile(xs, 0.85));
      }
      // Dense points are one per 2x2 pixels, so at the working distance they sit this far apart.
      if (!centers.empty()) {
        const cv::Vec3d c(snap->center[0], snap->center[1], snap->center[2]);
        snap->pointSpacing = (float)(2.0 * cv::norm(centers.back() - c) / K.fx);
      }
      snap->points = out;
      aSparse = snap->numSparse;
      aDense = snap->numDense;
    } else {
      std::lock_guard<std::mutex> lk(mapMu);
      for (const Keyframe& kf : kfs) centers.push_back(kf.pose.center());
      readLive(&live, &have);
    }

    // Camera path, then the frustum of the camera right now.
    for (size_t i = 1; i < centers.size(); i++) {
      snap->lines.push_back(vertex(centers[i - 1], 255, 190, 40));
      snap->lines.push_back(vertex(centers[i], 255, 190, 40));
    }
    if (have) {
      const double L = 0.15 * snap->radius;
      const double hx = 0.5 * size.width / K.fx * L, hy = 0.5 * size.height / K.fy * L;
      const cv::Matx33d Rt = live.R.t();
      const cv::Vec3d C = live.center();
      const cv::Vec3d c[4] = {Rt * cv::Vec3d(-hx, -hy, L) + C, Rt * cv::Vec3d(hx, -hy, L) + C,
                              Rt * cv::Vec3d(hx, hy, L) + C, Rt * cv::Vec3d(-hx, hy, L) + C};
      for (int i = 0; i < 4; i++) {
        snap->lines.push_back(vertex(C, 90, 220, 255));
        snap->lines.push_back(vertex(c[i], 90, 220, 255));
        snap->lines.push_back(vertex(c[i], 90, 220, 255));
        snap->lines.push_back(vertex(c[(i + 1) % 4], 90, 220, 255));
      }
    }
    return snap;
  }
};

// ---------------------------------------------------------------------- public API

Scanner::Scanner(const Intrinsics& K, cv::Size size, const Config& cfg)
    : d(new Impl(K, size, cfg)) {}

Scanner::~Scanner() = default;

void Scanner::processFrame(const FrameInput& in, std::vector<float>* overlay) {
  Impl& m = *d;
  if (overlay) overlay->clear();
  m.marks.clear();
  m.meshPx.clear();
  if (m.finished || in.gray.empty() || in.gray.size() != m.size) return;
  std::lock_guard<std::mutex> trackLock(m.trackMu);
  if (m.finished) return;
  m.frameIdx++;
  m.prevFrameT = m.frameT;
  m.frameT = in.timestamp >= 0 ? in.timestamp : -1;
  cv::Mat gray = m.undistMap[0].empty() ? in.gray.clone() : m.undistort(in.gray, false);
  m.makeRsMap();
  if (!m.rsMap.empty()) gray = m.straighten(gray, false);
  std::vector<cv::Mat> pyr;
  cv::buildOpticalFlowPyramid(gray, pyr, m.kltWin, m.cfg.kltLevels, true);
  // An exposure jump between frames (auto-exposure; EuRoC V1_01 at 88 s, mean grey 108 to 85
  // in one frame) breaks KLT's constant-brightness assumption: 307 mapped corners became 20
  // and tracking was lost. The search then runs on a copy of the frame brought to the previous
  // frame's mean level; the stored pyramid (next frame's reference) stays as captured.
  const double mean = cv::mean(gray)[0];
  std::vector<cv::Mat> gainPyr;
  if (m.prevMean > 1 && mean > 1 && std::abs(std::log(m.prevMean / mean)) > 0.05) {
    cv::Mat g2;
    gray.convertTo(g2, CV_8U, m.prevMean / mean);
    cv::buildOpticalFlowPyramid(g2, gainPyr, m.kltWin, m.cfg.kltLevels, true);
  }
  m.prevMean = mean;
  const std::vector<cv::Mat>& kltPyr = gainPyr.empty() ? pyr : gainPyr;
  // Fuzz: the mapper collected at a random frame, before or after the back end's collection.
  const unsigned fuzzDraw = m.mapr.fuzz && m.mapr.running ? (unsigned)(m.mapr.rng() % 16) : 99u;
  if (fuzzDraw == 0) m.fuzzCollect();
  if (m.be.pending && m.frameIdx >= m.be.collectAt) m.finishBackend();
  if (fuzzDraw == 1) m.fuzzCollect();
  m.collectDense(false);
  m.predictFrame();

  switch (m.state) {
    case State::Initializing:
      if (m.refGray.empty()) {
        m.setReference(in, gray);
      } else {
        m.trackKLT(kltPyr);
        m.initStep(in, gray, pyr);
      }
      break;
    case State::Tracking: {
      m.trackKLT(kltPyr);
      const bool tracked = m.estimatePose();
      if (m.vio) m.scorePredictors(tracked);
      if (m.greloc && m.greloc->inProbation()) {  // S2.5: no coasting, keyframes or IMU anchor yet
        const int v = m.greloc->probationFrame(m.frameIdx, tracked, m.mappedCount(), m.pnpN, m.pnpInliers, m.frameT, m.curPose);
        if (v < 0) {
          m.tracks.clear();
          m.state = State::Lost;
        } else if (v == 0) {
          m.setLive();
        } else {
          m.onTracked();
        }
        break;
      }
      if (!tracked) {
        m.tracks.clear();
        m.state = m.startCoasting() ? State::Coasting : State::Lost;
        m.relocalize(pyr, gray);
      } else {
        m.onTracked();
        if (m.ctlMode != Config::Control::Off) m.controlStep(pyr);
        // No new geometry from a pose the old map contradicts, until that is settled (a third of a
        // second at most: the tracks need keyframes to live on).
        if (m.ctlDriftN == 0) m.ctlHeld = 0;
        if (m.wantKeyframe() && (m.ctlDriftN == 0 || m.ctlHeld++ >= 10)) m.insertKeyframe(in, gray, pyr);
      }
      break;
    }
    case State::Coasting:
      m.coast();
      m.relocalize(pyr, gray);
      break;
    case State::Lost:
      m.relocalize(pyr, gray);
      break;
    case State::Finished:
      break;
  }
  if (m.guard) {  // S2.5
    const bool healthy = m.mappedCount() >= RelocDriver::kProbationMapped && m.pnpN > 0 &&
                         m.pnpInliers >= RelocDriver::kProbationRatio * m.pnpN;
    m.guard->endFrame(m.frameT, m.state == State::Tracking, m.curPose, healthy);
  }
  if (m.greloc) m.globalReloc(in, gray, pyr);  // S2.5
  m.prevPyr = std::move(pyr);
  m.prevTracked = m.state == State::Tracking;
  m.prevPose = m.curPose;

  {
    std::lock_guard<std::mutex> lk(m.liveMu);
    FramePose& f = m.lastFrame;
    f.frame = m.frameIdx;
    f.timestamp = in.timestamp;
    f.source = m.state == State::Tracking && m.haveLive ? PoseSource::Vision
               : m.state == State::Coasting           ? PoseSource::Inertial
                                                      : PoseSource::None;
    if (m.haveLive) f.pose = m.livePose;
    f.metric = m.vio && m.vio->metric();
    f.mapEpoch = m.mapEpoch;
    if (m.vio) {
      m.istat = m.vio->status();
      m.istat.state = m.vio->state();
      m.istat.frameRotDeg = m.rp.n > 0 ? m.rp.err[0] * 180 / CV_PI : -1;
      m.istat.predictor = m.rp.use;
      for (int c = 0; c < 2; c++) m.istat.frameRotAltDeg[c] = m.rp.n > 0 ? m.rp.err[c + 1] * 180 / CV_PI : -1;
      m.istat.td = m.vio->td();
      m.istat.gyroBias = m.vio->gyroBias();
      m.istat.windowGravity = m.vio->metric() ? m.vio->navigationGravity() : cv::Vec3d(0, 0, 0);
      m.mapperStatus(&m.istat);
    }
  }
  m.aInertial = m.vio ? (int)m.vio->state() : 0;
  m.aState = (int)m.state;
  m.aTracks = (int)m.tracks.size();
  m.aMapped = m.mappedCount();
  m.aKfs = (int)m.kfs.size();
  if (overlay) {
    overlay->reserve(m.tracks.size() * 3);
    for (const Track& t : m.tracks) {
      const cv::Point2f q = m.captured(t.px);
      overlay->push_back(q.x);
      overlay->push_back(q.y);
      overlay->push_back(t.mp >= 0 ? 1.f : 0.f);
    }
  }
}

void Scanner::addGyro(double t, const cv::Vec3d& w) {
  if (d->vio) d->vio->addGyro(t, w);
  if (d->imuLog) d->imuLog->addGyro(t, w);
}

void Scanner::addAccel(double t, const cv::Vec3d& a) {
  if (d->vio) d->vio->addAccel(t, a);
  if (d->imuLog) d->imuLog->addAccel(t, a);
}

void Scanner::finish() {
  {
    std::lock_guard<std::mutex> lk(d->trackMu);
    while (d->be.pending) d->finishBackend();
    // The global mapper: the pass in flight, then one last pass over every keyframe.
    if (d->mapr.enabled && !d->cfg.denseWait) {
      d->finishMapper();
    } else if (d->mapr.enabled) {
      d->collectMapper();
      if (d->vio && d->vio->metric() && (int)d->kfs.size() - 1 > d->mapr.lastKs) {
        d->postMapper((int)d->kfs.size() - 1);
        d->collectMapper();
      }
      std::lock_guard<std::mutex> lk2(d->liveMu);
      d->mapperStatus(&d->istat);
      d->lastFrame.mapEpoch = d->mapEpoch;
      if (d->vio && std::getenv("SFM_MAPPER_DEBUG"))
        std::printf("mapper: %d passes, %d applied, %d rejected, %d refused; live pose against the newest keyframe moved "
                    "at most %.2g / %.2g rad by an apply; %d un-merged points; fuzz: %d skipped, %d collected at random frames; "
                    "rolling-shutter readout %.2f ms; scale changes over 3%%: %d held, %d confirmed, %d disagreements; "
                    "%d owner switches; %d discarded (withdrawal or gross contradiction)\n",
                    d->mapr.passes, d->mapr.applied, d->mapr.rejected, d->mapr.refused, d->mapr.maxLiveT, d->mapr.maxLiveR,
                    d->mapr.unmerged, d->mapr.skipped, d->mapr.fuzzCollects, 1e3 * d->cfg.readoutS,
                    d->mapr.awaiting, d->mapr.confirmations, d->mapr.disagreements, d->mapr.switches, d->mapr.discarded);
    }
    // From here the dense worker merges each result as it is ready (denseLoop); this takes those
    // already done.
    d->finished = true;
    d->collectDense(true);
    if (d->imuLog && d->vio && std::getenv("SFM_IMULOG_CHECK")) {
      const Vio::LinkCheck c = d->vio->checkLinks(*d->imuLog);
      std::printf("imulog check: %d valid links, %d bitwise identical, %d differing at the newest end only, %d in the "
                  "interior, %d failed to integrate from the log; first difference at most %.1f ms before a link's end; "
                  "largest differences: rotation %.3g rad, dv %.3g m/s, dp %.3g m, Jacobian %.3g, covariance %.3g; log %zu "
                  "samples, %.1f MB\n",
                  c.links, c.identical, c.newestEnd, c.interior, c.failed, 1e3 * c.endSpan, c.maxRotRad, c.maxVel,
                  c.maxPos, c.maxJac, c.maxCov, d->imuLog->sampleCount(), d->imuLog->memoryBytes() / 1e6);
    }
  }
  d->aState = (int)State::Finished;
}

void Scanner::waitIdle() {
  Impl& m = *d;
  m.mapWorker.wait();  // after finish(): the last passes (finishMapper)
  for (;;) {
    bool busy;
    {
      std::lock_guard<std::mutex> lk(m.qMu);
      busy = !m.queue.empty() || m.denseBusy || m.densePending > 0;
    }
    if (!busy) {
      std::lock_guard<std::mutex> lk(m.pubMu);
      busy = m.mapDirty || m.liveDirty || m.building;
    }
    if (!busy) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
}

ClosureResult Scanner::correctTrajectory(const std::vector<BundleFrame>& frames) {
  Impl& m = *d;
  if (!m.finished || !m.imuLog || !m.vio) return {};
  waitIdle();
  m.meshWorker.wait();  // storePhoto writes the JPEGs here
  std::lock_guard<std::mutex> track(m.trackMu);
  if (m.istat.loopClosed || !m.vio->metric() || m.kfs.size() < 4 || m.kfs.size() != m.vio->kf.size()) return {};

  std::vector<ClosureView> views;
  std::map<int, int> index;
  for (int i = 0; i < (int)m.kfs.size(); ++i) {
    const auto& k = m.kfs[i];
    index[k.frameIdx] = i;
    views.push_back({{m.vio->kf[i].t, k.pose}, i < (int)m.kfPhoto.size() ? m.kfPhoto[i].get() : nullptr});
  }
  // The mapper and inertial alignment may have moved and rescaled the map since the
  // frame was logged. Compare accelerations only after carrying it into the final map.
  std::vector<TimedPose> vision;
  for (const auto& f : frames) {
    auto it = index.find(f.refKf);
    if (f.source != PoseSource::Vision || it == index.end()) continue;
    const int k = it->second;
    vision.push_back({f.t, f.follow(m.kfs[k].pose, m.denseF[k] / f.refScale)});
  }
  const double td = m.vio->td();
  const auto samples = m.imuLog->samples(views.front().camera.t + td, views.back().camera.t + td);
  ClosureResult r;
  try {
    r = solveClosure(m.K, views, vision, samples, m.cfg.imu.R_cam_imu, td);
  } catch (const std::exception&) {  // cv::Exception, std::bad_alloc, ...
    return {};  // the optional photo pass must not prevent saving the original scan
  }
  if (r.delta.empty()) return r;

  // Carry each point with its middle observation. Refuse the entire solution if this
  // loses too many previously good projections (e.g. an already connected long track).
  std::vector<Pose> poses;
  for (size_t i = 0; i < views.size(); ++i) poses.push_back(r.delta[i].apply(views[i].camera.pose));
  size_t good = 0, lost = 0;
  auto anchor = [](const MapPoint& p) { return p.obs[p.obs.size() / 2].kf; };
  for (const auto& p : m.pts) {
    if (p.bad || p.obs.size() < 2) continue;
    const auto X = r.delta[anchor(p)].apply(p.X);
    for (const auto& o : p.obs) {
      cv::Point2d a, b;
      if (!project(m.K, m.kfs[o.kf].pose, p.X, a) || cv::norm(a - cv::Point2d(o.px)) > 2) continue;
      ++good;
      if (!project(m.K, poses[o.kf], X, b) || cv::norm(b - cv::Point2d(o.px)) > 3) ++lost;
    }
  }
  if (!good || lost > .02 * good) {
    r.delta.clear();
    return r;
  }

  // Refit landmarks to the corrected cameras. Batches bound the Schur workspace on
  // the phone. A weakly constrained point must not pull a mesh vertex far in depth.
  BAProblem fit;
  fit.K = m.K;
  fit.cams = poses;
  fit.camFixed.assign(poses.size(), 1);
  std::vector<cv::Vec3d> positions(m.pts.size());
  try {  // nothing is changed until the refit is done
  for (size_t first = 0; first < m.pts.size(); first += 512) {
    fit.pts.clear();
    fit.obs.clear();
    const size_t end = std::min(m.pts.size(), first + 512);
    for (size_t i = first; i < end; ++i) {
      const auto& p = m.pts[i];
      positions[i] = p.obs.empty() ? p.X : r.delta[anchor(p)].apply(p.X);
      fit.pts.push_back(positions[i]);
      if (!p.bad && p.obs.size() >= 2)
        for (const auto& o : p.obs) fit.obs.push_back({o.kf, int(i - first), o.px});
    }
    bundleAdjust(fit, 4);
    for (size_t i = first; i < end; ++i) {
      if (m.pts[i].obs.empty()) continue;
      const double range = cv::norm(positions[i] - poses[anchor(m.pts[i])].center());
      if (cv::norm(fit.pts[i - first] - positions[i]) < .05 * range) positions[i] = fit.pts[i - first];
    }
  }
  } catch (const std::exception&) {
    return {};
  }
  {
    std::lock_guard<std::mutex> map(m.mapMu);
    for (size_t i = 0; i < views.size(); ++i) {
      m.kfs[i].pose = poses[i];
      m.kfs[i].f *= r.delta[i].s;
      m.denseF[i] *= r.delta[i].s;
      m.vio->kf[i].v = r.delta[i].turn(m.vio->kf[i].v);
    }
    for (size_t i = 0; i < m.pts.size(); ++i) {
      auto& p = m.pts[i];
      if (p.obs.empty()) continue;
      const auto& d = r.delta[anchor(p)];
      p.X = positions[i];
      m.mesh->transformShift((int)i, d.s, d.R);
    }
    std::lock_guard<std::mutex> live(m.liveMu);
    m.livePose = r.delta.back().apply(m.livePose);
    m.lastFrame.pose = m.livePose;
    m.istat.loopClosed = true;
    m.lastFrame.mapEpoch = m.istat.mapEpoch = ++m.mapEpoch;
  }
  m.markDirty(true);
  waitIdle();  // bundleEnd and the viewer need the new mesh and dense chunk matrices
  return r;
}

Status Scanner::status() const {
  Impl& m = *d;
  Status st;
  st.state = (State)m.aState.load();
  st.keyframes = m.aKfs;
  st.sparsePoints = m.aSparse;
  st.densePoints = m.aDense;
  st.tracks = m.aTracks;
  st.mapped = m.aMapped;
  st.inertial = (InertialState)m.aInertial.load();
  st.denseQueue = m.densePending;
  return st;
}

const std::vector<ControlMark>& Scanner::controlMarks() const { return d->marks; }
ControlStatus Scanner::controlStatus() const { return d->cstat; }
const std::vector<cv::Point2f>& Scanner::meshInView() const { return d->meshPx; }

InertialStatus Scanner::inertialStatus() const {
  std::lock_guard<std::mutex> lk(d->liveMu);
  return d->istat;
}

namespace {
// printf into a growing string; checked like printf, which the NDK's -Werror=format-security
// insists on for every non-literal format.
#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 2, 3)))
#endif
void appendf(std::string& out, const char* fmt, ...) {
  char buf[256];
  va_list ap;
  va_start(ap, fmt);
  const int n = std::vsnprintf(buf, sizeof buf, fmt, ap);
  va_end(ap);
  if (n > 0) out.append(buf, std::min(n, (int)sizeof buf - 1));
}
}  // namespace

std::string describe(const InertialStatus& s) {
  if (s.state == InertialState::Off) return "inertial off";
  std::string out;
#define add(...) appendf(out, __VA_ARGS__)
  const bool metric = s.state == InertialState::Metric;
  add("inertial %s", metric ? (s.keyframeRelRotDeg >= Vio::kMaxTightRotDeg ? "Metric (loose: visual BA, images do not turn with the gyro)" : "Metric") : "Aligning");
  if (!s.waiting.empty()) add("%s%s", metric ? ": " : ": waiting for ", s.waiting.c_str());
  // Always, once Metric: what the latest refinement says of the map's scale (checkScale,
  // checkSigma), and the withdrawals so far.
  if (metric) {
    if (s.checkSigma >= 0)
      add(" | IMU check x%.3f +- %.1f%%", s.checkScale, 100 * s.checkSigma);
    else
      add("%s", " | IMU check: none yet");
    add(", %d withdrawn", s.withdrawals);
  }
  if (s.attempted) {
    add(" | %d kf %.1f s, accel %.2f m/s2", s.keyframes, s.span, s.accelRms);
    if (s.scaleSigma >= 0) {
      add(", scale %s%.4g sigma %.1f%% (motion alone %.1f%%, chi2 %.1f), gravity sigma %.2f deg",
          metric ? "x" : "", s.scale, 100 * s.scaleSigma, 100 * s.scaleSigmaMotion, s.chi2, s.gravitySigmaDeg);
      if (std::abs(s.scaleDrift) > 1e-5) add(", map scale drift %+.2f%%/s", 100 * s.scaleDrift);
      if (s.scaleSigmaSplit >= 0)
        add(" (halves say %.1f%%, %.2f deg)", 100 * s.scaleSigmaSplit, s.gravitySigmaSplitDeg);
    }
  }
  add("%s", " | image vs gyro:");
  if (s.keyframeRelRotDeg >= 0) add(" %.2f deg kf-to-kf, %.2f over the chain;", s.keyframeRelRotDeg, s.keyframeRotDeg);
  if (s.frameRotDeg >= 0) add(" %.2f deg/frame (alternatives %.2f %.2f)", s.frameRotDeg, s.frameRotAltDeg[0], s.frameRotAltDeg[1]);
  static const char* pred[] = {"gyro", "gyro+image drift", "image only"};
  add(" pred %s | td %+.1f ms", pred[std::max(0, std::min(2, s.predictor))], 1e3 * s.td);
  if (s.tdSigma >= 0) add(" (sigma %.1f)", 1e3 * s.tdSigma);
  else add("%s", " (not estimated yet)");
  add(" bg %.4f %.4f %.4f", s.gyroBias[0], s.gyroBias[1], s.gyroBias[2]);
  if (s.withdrawals)
    add(" | Metric withdrawn %d time%s (last: the IMU said x%.3f)", s.withdrawals, s.withdrawals > 1 ? "s" : "",
        s.withdrawnScale);
  if (s.mapperOn) {
    add(" | mapper: %d passes, %d applied (epoch %llu), %d rejected, %d refused, last solve %.1f s", s.mapperPasses, s.mapperApplied,
        (unsigned long long)s.mapEpoch, s.mapperRejected, s.mapperRefused, 1e-3 * s.mapperMs);
    if (!s.mapperReason.empty()) add(", last rejected: %s", s.mapperReason.c_str());
    if (s.mapperHold > 0) add(", HELD by %d unassociated revisit pairs", s.mapperHold);
  }
  if (s.leverArmFitted)
    add(" | lever arm fitted (%.1f %.1f %.1f) cm, sigma (%.1f %.1f %.1f)", 100 * s.leverArm[0], 100 * s.leverArm[1],
        100 * s.leverArm[2], 100 * s.leverArmSigma[0], 100 * s.leverArmSigma[1], 100 * s.leverArmSigma[2]);
#undef add
  return out;
}

FramePose Scanner::framePose() const {
  std::lock_guard<std::mutex> lk(d->liveMu);
  return d->lastFrame;
}

std::shared_ptr<const Snapshot> Scanner::snapshot() const {
  std::lock_guard<std::mutex> lk(d->pubMu);
  return d->current;
}

std::vector<Vertex> worldPoints(const Snapshot& snap) {
  std::vector<Vertex> out;
  out.reserve((snap.points ? snap.points->size() : 0) + (size_t)snap.numDense);
  if (snap.points) out = *snap.points;
  for (const DenseChunk& c : snap.dense) {
    // The stored point scaled to the map's current units, then into the world, all in double.
    const cv::Matx33d Rt = c.pose.R.t();
    const cv::Vec3d C = c.pose.center();
    for (const Vertex& p : *c.v) out.push_back(vertex(Rt * (c.dscale * cv::Vec3d(p.x, p.y, p.z)) + C, p.r, p.g, p.b));
  }
  return out;
}

bool Scanner::savePly(const std::string& path) const {
  std::shared_ptr<const Snapshot> snap = snapshot();
  std::ofstream f(path, std::ios::binary);
  if (!f) return false;
  std::vector<Vertex> v = worldPoints(*snap);
  // Without dense points: the surface's triangles, after the points.
  const size_t points = v.size();
  if (snap->dense.empty() && snap->mesh)
    for (const MeshVertex& m : *snap->mesh) v.push_back({m.x, m.y, m.z, m.r, m.g, m.b, 255});
  const size_t faces = (v.size() - points) / 3;
  f << "ply\nformat binary_little_endian 1.0\nelement vertex " << v.size()
    << "\nproperty float x\nproperty float y\nproperty float z\n"
       "property uchar red\nproperty uchar green\nproperty uchar blue\n";
  if (faces) f << "element face " << faces << "\nproperty list uchar int vertex_indices\n";
  f << "end_header\n";
  std::vector<char> buf(v.size() * 15);
  char* o = buf.data();
  for (const Vertex& p : v) {
    std::memcpy(o, &p.x, 12);
    o[12] = (char)p.r;
    o[13] = (char)p.g;
    o[14] = (char)p.b;
    o += 15;
  }
  f.write(buf.data(), (std::streamsize)buf.size());
  for (size_t t = 0; t < faces; t++) {
    const int32_t i = (int32_t)(points + 3 * t), id[3] = {i, i + 1, i + 2};
    f.put(3);
    f.write((const char*)id, sizeof id);
  }
  return (bool)f;
}

void Scanner::testTransform(double s, const cv::Matx33d& R) {
  if (!d->vio) return;
  {
    std::lock_guard<std::mutex> lk(d->trackMu);
    Vio::Transform T;
    T.s = s;
    T.R = R;
    d->transformMap(T);
  }
  waitIdle();
}

bool Scanner::testGuardAcrossTransform(double s, const cv::Matx33d& R, GuardProbe* out) {
  if (!d->vio || !d->guard) return false;
  {
    std::lock_guard<std::mutex> lk(d->trackMu);
    if (!d->guard->inLoss() || d->frameT < 0) return false;
    const double a = 3 * CV_PI / 180;
    Pose P = d->curPose;
    P.R = cv::Matx33d(1, 0, 0, 0, std::cos(a), -std::sin(a), 0, std::sin(a), std::cos(a)) * P.R;
    P.t += cv::Vec3d(0.05, 0, 0);
    auto judge = [&](int i) {
      const LossGuard::Verdict v = d->guard->check(d->frameT, P);
      out->lossS = v.lossS;
      out->rotDeg[i] = v.rotDeg;
      out->rotSigDeg[i] = v.rotSigDeg;
      out->posCm[i] = v.posCm;
      out->posSigCm[i] = v.posSigCm;
      out->sbg[i] = d->guard->remeasureBias();
    };
    judge(0);
    Vio::Transform T;
    T.s = s;
    T.R = R;
    d->transformMap(T);
    P.R = P.R * R.t();
    P.t *= s;
    judge(1);
  }
  waitIdle();
  return true;
}

bool Scanner::testMapperApply(double s, const cv::Matx33d& R, const cv::Vec3d& t,
                              const std::vector<std::pair<double, cv::Matx33d>>& inFlight) {
  if (!d->vio || d->kfs.size() < 3) return false;
  {
    std::lock_guard<std::mutex> lk(d->trackMu);
    Impl& m = *d;
    m.collectMapper();
    m.copyJob((int)m.kfs.size() - 2);
    Sim3 S;
    S.identity = false;
    S.s = s;
    S.R = R;
    S.t = t;
    MapperResult& r = m.mapr.res;
    r = MapperResult();
    r.solved = true;
    for (const MapperJob::Kf& f : m.mapr.job.kfs) {
      r.poses.push_back(S.apply(f.pose));
      r.v.push_back(S.turn(f.v));
      r.bg.push_back(f.bg);
      r.ba.push_back(f.ba);
    }
    for (const cv::Vec3d& X : m.mapr.job.X) r.X.push_back(S.apply(X));
    r.gravity = R * m.vio->gravity();
    // The pass "runs" while the map is transformed (transformMap records them, as it does for a
    // pass on the worker).
    m.mapr.since.clear();
    m.mapr.running = true;
    for (const auto& T : inFlight) {
      Vio::Transform VT;
      VT.s = T.first;
      VT.R = T.second;
      m.transformMap(VT);
    }
    m.mapr.running = false;
    m.applyMapper(false);
  }
  waitIdle();
  return true;
}

std::vector<Scanner::MapObservation> Scanner::mapObservations() const {
  std::lock_guard<std::mutex> lk(d->mapMu);
  std::vector<MapObservation> out;
  for (const MapPoint& mp : d->pts) {
    if (mp.bad || mp.obs.size() < 2) continue;
    MapObservation m;
    m.id = (int)(&mp - d->pts.data());
    m.X = mp.X;
    m.bgr = mp.bgr;
    for (const Obs& o : mp.obs) m.obs.emplace_back(o.kf, o.px);
    out.push_back(std::move(m));
  }
  return out;
}

std::vector<std::pair<int, cv::Point2f>> Scanner::frameTracks() const {
  std::vector<std::pair<int, cv::Point2f>> out;
  for (const Track& t : d->tracks)
    if (t.mp >= 0) out.emplace_back(t.mp, t.px);
  return out;
}

cv::Vec3d Scanner::up() const {
  std::lock_guard<std::mutex> lk(d->mapMu);
  return d->up;
}

std::string Scanner::viewerFeedSummary() const {
  std::lock_guard<std::mutex> lk(d->feedMu);
  const Impl::Feed& f = d->feed;
  std::vector<float> h = f.holdMs;
  const double p50 = h.empty() ? 0.0 : percentile(h, 0.5), p90 = h.empty() ? 0.0 : percentile(h, 0.9);
  const double hmax = h.empty() ? 0.0 : *std::max_element(h.begin(), h.end());
  const size_t nk = std::max<size_t>(1, (size_t)d->aKfs.load());
  char buf[400];
  std::snprintf(buf, sizeof buf,
                "viewer feed: %zu map snapshots, %.1f MB to upload in all (%.1f MB of it sparse), %.2f MB/kf over %zu kf; "
                "%zu after a map transform, dense %.3f MB mean %.3f MB max; map lock in buildSnapshot %.2f ms p50 %.2f p90 "
                "%.2f max, at most %zu dense vertices copied under it\n",
                f.builds, f.bytes / 1048576.0, f.sparseBytes / 1048576.0, f.bytes / 1048576.0 / nk, nk, f.epochBuilds,
                f.epochBuilds ? f.epochDenseBytes / 1048576.0 / f.epochBuilds : 0.0, f.epochDenseMax / 1048576.0, p50, p90,
                hmax, f.copiedMax);
  return buf;
}

std::string Scanner::memoryReport() const {
  auto mat = [](const cv::Mat& m) -> size_t { return m.empty() ? 0 : m.total() * m.elemSize(); };
  auto pyr = [&](const std::vector<cv::Mat>& v) {
    size_t n = 0;
    for (const cv::Mat& m : v) n += mat(m);  // a shared border-padded buffer counts once per level
    return n;
  };
  size_t kfImg = 0, kfColor = 0, kfGrid = 0, kfDense = 0, kfMps = 0, kfHeld = 0, nDense = 0;
  size_t ptsB = 0, obsB = 0, tracksB = 0, relocB = 0, snapB = 0, vioB = 0;
  {
    std::lock_guard<std::mutex> lk(d->mapMu);
    for (const Keyframe& kf : d->kfs) {
      kfImg += mat(kf.gray);
      kfColor += mat(kf.colorHalf);
      kfGrid += mat(kf.zgrid) + mat(kf.idx);
      kfDense += kf.open.capacity() * sizeof(Vertex) + (kf.frozen ? kf.frozen->capacity() * sizeof(Vertex) : 0);
      nDense += kf.open.size() + (kf.frozen ? kf.frozen->size() : 0);
      kfMps += kf.mps.capacity() * sizeof(int);
      kfHeld += !kf.gray.empty() || !kf.colorHalf.empty();
    }
    ptsB = d->pts.capacity() * sizeof(MapPoint);
    for (const MapPoint& mp : d->pts) obsB += mp.obs.capacity() * sizeof(Obs);
    for (const Track& t : d->tracks) tracksB += sizeof(Track) + t.obs.capacity() * sizeof(Obs);
    for (const auto& r : d->reloc)
      relocB += pyr(r.pyr) + mat(r.small) + r.pts.capacity() * sizeof(cv::Point2f) + r.mps.capacity() * sizeof(int);
    relocB += pyr(d->prevPyr) + mat(d->refGray) + mat(d->refColor);
    if (d->vio) vioB = d->vio->memoryBytes();
  }
  if (const auto sn = snapshot()) {
    snapB = (sn->points ? sn->points->capacity() * sizeof(Vertex) : 0) + sn->lines.capacity() * sizeof(Vertex) +
            sn->dense.capacity() * sizeof(DenseChunk);
    // Its own copies of open chunks; frozen ones are the map's (counted above).
    std::lock_guard<std::mutex> lk(d->mapMu);
    for (const DenseChunk& c : sn->dense)
      if (c.keyframe >= (int)d->kfs.size() || c.v != d->kfs[c.keyframe].frozen) snapB += c.v->capacity() * sizeof(Vertex);
  }
  const size_t nk = std::max<size_t>(1, d->kfs.size());
  std::string out;
  char buf[320];
  auto line = [&](const char* what, size_t b, bool perPoint) {
    std::snprintf(buf, sizeof buf, "  %-34s %8.1f MB  %8.1f kB/kf%s", what, b / 1048576.0, b / 1024.0 / nk, perPoint ? "" : "\n");
    out += buf;
    if (perPoint) {
      std::snprintf(buf, sizeof buf, "  %5.1f B/dense point\n", nDense ? (double)b / nDense : 0.0);
      out += buf;
    }
  };
  std::snprintf(buf, sizeof buf, "scanner heap, %zu keyframes (%zu still holding images), %zu dense points:\n", d->kfs.size(), kfHeld, nDense);
  out += buf;
  line("keyframe grey images", kfImg, false);
  line("keyframe half-size colour", kfColor, false);
  line("keyframe depth/index grids", kfGrid, false);
  line("keyframe dense points", kfDense, true);
  line("keyframe map-point lists", kfMps, false);
  line("map points + observations", ptsB + obsB, false);
  line("tracks", tracksB, false);
  line("pyramids, reloc targets, reference", relocB, false);
  line("published snapshot (points, lines)", snapB, true);
  line("inertial (records, samples, buffer)", vioB, false);
  line("total accounted", kfImg + kfColor + kfGrid + kfDense + kfMps + ptsB + obsB + tracksB + relocB + snapB + vioB, true);
  out += viewerFeedSummary();
  return out;
}

bool Scanner::newestKeyframe(int* frame, Pose* pose, double* scale) const {
  std::lock_guard<std::mutex> lk(d->mapMu);
  if (d->kfs.empty()) return false;
  *frame = d->kfs.back().frameIdx;
  *pose = d->kfs.back().pose;
  if (scale) *scale = d->denseF.back();
  return true;
}

std::vector<std::pair<int, Pose>> Scanner::keyframePoses() const {
  std::lock_guard<std::mutex> lk(d->mapMu);
  std::vector<std::pair<int, Pose>> out;
  for (const Keyframe& kf : d->kfs) out.emplace_back(kf.frameIdx, kf.pose);
  return out;
}

std::vector<Scanner::KeyframeState> Scanner::keyframeStates() const {
  std::vector<KeyframeState> out;
  if (!d->vio) return out;
  for (const Vio::Keyframe& r : d->vio->kf) {
    KeyframeState k;
    k.t = r.t;
    k.mapScale = d->denseF[out.size()];
    k.v = r.v;
    k.bg = r.bg;
    k.ba = r.ba;
    k.hasState = r.hasState;
    k.link = (int)r.link;
    if (r.link == Vio::Keyframe::kValid) {
      k.linkT0 = r.next.t0();
      k.linkT1 = r.next.t1();
    }
    out.push_back(k);
  }
  return out;
}

}  // namespace sfm
