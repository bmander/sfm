#include "scenario.hpp"

#include "calba.hpp"
#include "mapdump_scan.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace scenario {
namespace {

constexpr double kClock = 100.0;  // the recording starts 100 s into the shared clock

uint64_t fnv1a(const std::string& s) {
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
  return h;
}

// Everything that changes the rendered pixels. Bump the version when synth.cpp or the
// trajectories change.
std::string cacheKey(const Spec& s) {
  char b[256];
  std::snprintf(b, sizeof b, "frames-v1 scene7 %s exc=%.4f portrait=%d dur=%.4f sweep=%.3f seed=%u w=%d fps=%.4f q95",
                synth::profileName(s.motion.profile), synth::Trajectory(s.motion).excitation(),
                (int)s.motion.portrait, s.motion.duration, s.motion.sweepDeg, s.motion.seed, s.width, s.fps);
  std::string k = b;
  if (s.scene != 0) {  // only then, so other keys stay as they were
    std::snprintf(b, sizeof b, " room%d", s.scene);
    k += b;
  }
  if (s.motion.holdAt >= 0 && s.motion.holdFor > 0) {  // only then, so other keys stay as they were
    std::snprintf(b, sizeof b, " hold=%.3f+%.3f", s.motion.holdAt, s.motion.holdFor);
    k += b;
  }
  return k;
}

std::string cacheDirFor(const Spec& s, const std::string& root) {
  char b[64];
  std::snprintf(b, sizeof b, "%s-%c-x%.2f-%08llx", synth::profileName(s.motion.profile),
                s.motion.portrait ? 'p' : 'l', synth::Trajectory(s.motion).excitation(),
                (unsigned long long)(fnv1a(cacheKey(s)) & 0xffffffffull));
  return root + "/" + b;
}

// Frames go through JPEG (as on a phone) whether or not they are cached, so a cached and an
// uncached run see the same pixels.
std::vector<uchar> renderJpeg(const Spec& s, const synth::Trajectory& tr, int k) {
  const sfm::Intrinsics K = intrinsics(s.width);
  const cv::Mat bgr = synth::render(sceneFor(s.scene), K, cv::Size(s.width, s.width * 3 / 4), tr.pose(k / s.fps), 1000 + k);
  std::vector<uchar> buf;
  cv::imencode(".jpg", bgr, buf, {cv::IMWRITE_JPEG_QUALITY, 95});
  return buf;
}

std::string frameFile(const std::string& dir, int k) {
  char b[32];
  std::snprintf(b, sizeof b, "/%06d.jpg", k);
  return dir + b;
}

bool readFile(const std::string& path, std::string& out) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return false;
  out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  return true;
}

void writeImu(const std::string& path, const std::vector<synth::ImuSample>& v) {
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) return;
  std::fprintf(f, "#timestamp_ns,x,y,z\n");
  for (const synth::ImuSample& s : v)
    std::fprintf(f, "%lld,%.9g,%.9g,%.9g\n", (long long)std::llround(s.t * 1e9), s.v[0], s.v[1], s.v[2]);
  std::fclose(f);
}


// ---- Room scenes ---------------------------------------------------------------------------

struct RelocAt {
  int frame;
  sfm::FramePose fp;
  std::vector<std::pair<int, sfm::Pose>> kfs;
  int lostFrom;
};

uint64_t cellKey(const cv::Vec3d& X, double cell) {
  const int64_t a = (int64_t)std::floor(X[0] / cell), b = (int64_t)std::floor(X[1] / cell),
                c = (int64_t)std::floor(X[2] / cell);
  return ((uint64_t)(a & 0x1fffff) << 42) | ((uint64_t)(b & 0x1fffff) << 21) | (uint64_t)(c & 0x1fffff);
}

// The 10 cm surface cells a true pose sees: rays on a 24 x 18 grid over the image, sorted.
// Cells on untextured faces (the plain panels) are left out: nothing there can be mapped.
std::vector<uint64_t> seenCells(const synth::Scene& sc, const sfm::Intrinsics& K, cv::Size size, const sfm::Pose& P) {
  std::vector<uint64_t> v;
  const cv::Matx33d Rt = P.R.t();
  const cv::Vec3d C = P.center();
  const int gx = 24, gy = 18;
  for (int iy = 0; iy < gy; iy++)
    for (int ix = 0; ix < gx; ix++) {
      const double px = (ix + 0.5) * size.width / gx, py = (iy + 0.5) * size.height / gy;
      const cv::Vec3d dir = Rt * cv::Vec3d((px - K.cx) / K.fx, (py - K.cy) / K.fy, 1);
      int face = -1;
      const double t = sc.raycast(C, dir, &face);
      if (t > 0 && !sc.faces[face].plain) v.push_back(cellKey(C + t * dir, 0.1));
    }
  std::sort(v.begin(), v.end());
  v.erase(std::unique(v.begin(), v.end()), v.end());
  return v;
}

size_t common(const std::vector<uint64_t>& a, const std::vector<uint64_t>& b) {
  size_t n = 0;
  for (size_t i = 0, j = 0; i < a.size() && j < b.size();) {
    if (a[i] < b[j]) i++;
    else if (b[j] < a[i]) j++;
    else {
      n++;
      i++;
      j++;
    }
  }
  return n;
}

// Room-scale metrics (design part 7) and the relocalisation report.
void roomMetrics(const Spec& s, Result& r, const synth::Scene& sc, const sfm::Intrinsics& K,
                 const std::vector<sfm::Pose>& truth, const std::vector<sfm::FramePose>& fp,
                 const std::vector<std::pair<int, sfm::Pose>>& kfs, const sfm::Snapshot& snap,
                 const eval::Similarity& A, const std::vector<std::vector<int>>& pointKfs,
                 const std::vector<RelocAt>& relocAt, const std::string& outDir, const std::vector<sfm::State>& states,
                 const std::vector<int>& mapped) {
  RoomResult& m = r.room;
  m.have = true;
  const cv::Size size(s.width, s.width * 3 / 4);
  const int n = (int)kfs.size(), nf = (int)truth.size();
  std::vector<double> kt(n);
  std::vector<sfm::Pose> est(n), gt(n);
  for (int i = 0; i < n; i++) {
    kt[i] = kfs[i].first / s.fps;
    est[i] = kfs[i].second;
    gt[i] = truth[kfs[i].first];
  }
  const double scale = A.s;  // 1 once Metric (rigid), else the similarity's
  m.rpe10 = eval::rpe(kt, est, gt, scale, 10);
  m.rpe30 = eval::rpe(kt, est, gt, scale, 30);
  std::vector<std::vector<uint64_t>> cells(n);
  std::vector<uint64_t> all;
  for (int i = 0; i < n; i++) {
    cells[i] = seenCells(sc, K, size, gt[i]);
    all.insert(all.end(), cells[i].begin(), cells[i].end());
  }
  std::sort(all.begin(), all.end());
  all.erase(std::unique(all.begin(), all.end()), all.end());
  m.surfaceM2 = 0.01 * all.size();
  std::vector<std::pair<int, int>> pairs;
  for (int i = 0; i < n; i++)
    for (int j = i + 1; j < n; j++)
      if (kt[j] - kt[i] > 20 && !cells[i].empty() && !cells[j].empty() &&
          2 * common(cells[i], cells[j]) >= std::min(cells[i].size(), cells[j].size()))
        pairs.push_back({i, j});
  m.revisitPairs = (int)pairs.size();
  m.revisit = eval::pairError(pairs, est, gt, scale);
  const std::vector<char> rev = eval::revisitKeyframes(kt, gt, 20, 0.5, 30, &m.revisitStretches);
  m.revisitKfs = (int)std::count(rev.begin(), rev.end(), 1);
  m.reobs = eval::reobservation(kt, pointKfs, 20, &rev);
  {
    int near = 0;
    std::vector<cv::Vec3d> dense;
    const std::vector<sfm::Vertex> cloud = sfm::worldPoints(snap);
    for (int i = 0; i < (int)cloud.size(); i++) {
      const sfm::Vertex& v = cloud[i];
      const cv::Vec3d X = A.apply(cv::Vec3d(v.x, v.y, v.z));
      if (i < snap.numSparse) near += sc.distance(X) < 0.03;
      else dense.push_back(X);
    }
    if (m.surfaceM2 > 0) m.sparsePerM2 = near / m.surfaceM2;
    m.densePerVoxel = eval::pointsPerVoxel(dense, 0.01);
  }
  // Scale and up error per 10 s, over frames with a metric visual pose.
  for (int w = 0; w * 10 * s.fps < nf; w++) {
    std::vector<cv::Vec3d> e, g;
    double up = 0;
    for (int k = (int)(w * 10 * s.fps); k < std::min(nf, (int)((w + 1) * 10 * s.fps)); k++) {
      if (fp[k].source != sfm::PoseSource::Vision || !fp[k].metric) continue;
      e.push_back(fp[k].pose.center());
      g.push_back(truth[k].center());
      const cv::Vec3d a = fp[k].pose.R * cv::Vec3d(0, 0, 1), b = truth[k].R * cv::Vec3d(0, 0, 1);
      up += std::acos(std::max(-1.0, std::min(1.0, a.dot(b)))) * 180 / CV_PI;
    }
    if (e.size() < 30) continue;
    double spread = 0;
    for (const cv::Vec3d& x : g) spread = std::max(spread, cv::norm(x - g[0]));
    m.winT.push_back(w * 10.0);
    m.winScalePct.push_back(spread > 0.2 ? 100 * (1 / eval::align(e, g, true).s - 1) : NAN);
    m.winUpDeg.push_back(up / e.size());
  }
  // Relocalisation.
  m.blank = synth::blankLeg(s.motion.profile, &m.blankA, &m.blankB);
  std::vector<uint64_t> pre;  // cells the keyframes before the blank leg saw
  if (m.blank) {
    for (int i = 0; i < n; i++)
      if (kt[i] < m.blankA) pre.insert(pre.end(), cells[i].begin(), cells[i].end());
    std::sort(pre.begin(), pre.end());
    pre.erase(std::unique(pre.begin(), pre.end()), pre.end());
  }
  auto inView = [&](int k) {
    if (pre.empty()) return -1.0;
    const std::vector<uint64_t> c = seenCells(sc, K, size, truth[k]);
    return c.empty() ? 0.0 : (double)common(c, pre) / c.size();
  };
  for (const RelocAt& e : relocAt) {
    RoomResult::Reloc q;
    q.frame = e.frame;
    const int before = m.blank ? (int)std::lround(m.blankA * s.fps) : e.lostFrom;
    std::vector<cv::Vec3d> ec, gc;
    for (const auto& kf : e.kfs)
      if (kf.first < before) {
        ec.push_back(kf.second.center());
        gc.push_back(truth[kf.first].center());
      }
    if (ec.size() >= 3) {
      const eval::Similarity Sa = eval::align(ec, gc, !e.fp.metric);
      q.cm = 100 * cv::norm(Sa.apply(e.fp.pose.center()) - truth[e.frame].center());
      q.deg = synth::angleDeg(truth[e.frame].R * (Sa.R * e.fp.pose.R.t()));
      q.falseReloc = q.cm > 10;
    }
    q.inView = inView(e.frame);
    m.falseRelocs += q.falseReloc;
    if (m.blank && !m.reacquired && e.frame >= (int)std::lround(m.blankA * s.fps)) {
      m.reacquired = true;
      m.reacqAfterBlank = e.frame - (int)std::lround(m.blankB * s.fps);
    }
    m.relocs.push_back(q);
  }
  if (!outDir.empty()) {
    std::system(("mkdir -p '" + outDir + "'").c_str());
    FILE* f = std::fopen((outDir + "/room_frames.csv").c_str(), "w");
    if (f) {
      std::fprintf(f, "# frame,t,state,mapped,source,metric,in_view\n# in_view: share of the true view's 10 cm surface "
                      "cells seen by keyframes before the blank leg (-1: no blank leg); t = trajectory_true.txt time - %.0f\n",
                   kClock);
      for (int k = 0; k < nf; k++)
        std::fprintf(f, "%d,%.4f,%s,%d,%d,%d,%.3f\n", k, k / s.fps, stateName(states[k]), mapped[k], (int)fp[k].source,
                     (int)fp[k].metric, m.blank && k >= (int)(m.blankA * s.fps) ? inView(k) : -1.0);
      std::fclose(f);
    }
  }
}

}  // namespace

const char* stateName(sfm::State s) {
  switch (s) {
    case sfm::State::Initializing: return "Initializing";
    case sfm::State::Tracking: return "Tracking";
    case sfm::State::Lost: return "Lost";
    case sfm::State::Finished: return "Finished";
    case sfm::State::Coasting: return "Coasting";
  }
  return "?";
}

const synth::Scene& scene() {
  static const synth::Scene s = synth::makeScene(7);
  return s;
}

const synth::Scene& sceneFor(int id) {
  if (id == 0) return scene();
  static const synth::Scene room = synth::makeRoomScene(synth::kRoom, 7);
  static const synth::Scene blank = synth::makeRoomScene(synth::kRoomBlank, 7);
  static const synth::Scene trap = synth::makeRoomScene(synth::kRoomTrap, 7);
  static const synth::Scene twin = synth::makeRoomScene(synth::kRoomTwin, 7);
  return id == synth::kRoomBlank ? blank : id == synth::kRoomTrap ? trap : id == synth::kRoomTwin ? twin : room;
}

sfm::Intrinsics intrinsics(int width) {
  sfm::Intrinsics K;
  K.fx = K.fy = 0.675 * width;  // about 73 degrees across, like a phone's main camera
  K.cx = (width - 1) * 0.5;
  K.cy = (width * 3 / 4 - 1) * 0.5;
  return K;
}

void ensureFrames(const Spec& s, const std::string& cacheDir, bool verbose) {
  const std::string dir = cacheDirFor(s, cacheDir), key = cacheKey(s);
  std::string have;
  if (readFile(dir + "/ok", have) && have == key) return;
  std::system(("mkdir -p '" + dir + "'").c_str());
  const synth::Trajectory tr(s.motion);
  const auto t0 = std::chrono::steady_clock::now();
  for (int k = 0; k < s.frames(); k++) {
    const std::vector<uchar> buf = renderJpeg(s, tr, k);
    std::ofstream(frameFile(dir, k), std::ios::binary).write((const char*)buf.data(), (std::streamsize)buf.size());
  }
  std::ofstream(dir + "/ok", std::ios::binary) << key;
  if (verbose)
    std::printf("rendered %d frames into %s (%.0f s)\n", s.frames(), dir.c_str(),
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

Result run(const Spec& s, const Options& o) {
  const auto wall0 = std::chrono::steady_clock::now();
  Result r;
  r.name = s.name;
  const synth::Trajectory tr(s.motion);
  const int n = s.frames();
  r.frames = n;
  const cv::Size size(s.width, s.width * 3 / 4);
  const sfm::Intrinsics K = intrinsics(s.width);
  const synth::Scene& sc = sceneFor(s.scene);
  std::string cache;
  if (!o.cacheDir.empty() && !o.rawFrames) {
    ensureFrames(s, o.cacheDir, o.verbose);
    cache = cacheDirFor(s, o.cacheDir);
  }

  // IMU, on the shared clock.
  synth::ImuStream imu;
  synth::ImuSimParams ip;
  ip.gyroRate = s.gyroRate;
  ip.accelRate = s.accelRate;
  ip.accelPhase = s.accelPhase;
  ip.timeOffset = s.td;
  ip.noise = s.noise;
  ip.seed = s.imuSeed;
  if (s.imu) {
    imu = synth::simulateImu(tr, s.rig, ip, -1.0, s.motion.duration + 0.5);
    // Missing stretches: drop samples by the instant they measure (trajectory time).
    auto dropped = [&](double tImu) {
      const double m = tImu - s.td;
      return m < s.imuDelay || (m >= s.imuGapA && m < s.imuGapB);
    };
    for (int sensor = 0; sensor < 2; sensor++) {
      auto& v = sensor ? imu.accel : imu.gyro;
      auto& b = sensor ? imu.accelBias : imu.gyroBias;
      size_t j = 0;
      for (size_t i = 0; i < v.size(); i++)
        if (!dropped(v[i].t)) {
          v[j] = v[i];
          b[j++] = b[i];
        }
      v.resize(j);
      b.resize(j);
    }
    if (s.accelBiasExtra != cv::Vec3d(0, 0, 0)) {
      for (synth::ImuSample& x : imu.accel) x.v += s.accelBiasExtra;
      for (cv::Vec3d& b : imu.accelBias) b += s.accelBiasExtra;
    }
    for (auto* v : {&imu.gyro, &imu.accel})
      for (synth::ImuSample& x : *v) x.t += kClock;
  }

  sfm::Config cfg;
  cfg.dense = s.dense;
  cfg.denseWait = true;  // reproducible clouds (see Config::denseWait)
  cfg.imu.enabled = s.imu;
  {
    // Extrinsics as given to the scanner: the truth, optionally off by a fixed small rotation
    // and offset in a seeded direction.
    cv::RNG rng(0xe7000000u + s.imuSeed);
    cv::Vec3d ax(rng.gaussian(1), rng.gaussian(1), rng.gaussian(1)), dp(rng.gaussian(1), rng.gaussian(1), rng.gaussian(1));
    ax *= s.perturbDeg * CV_PI / 180 / cv::norm(ax);
    dp *= s.perturbMm * 1e-3 / cv::norm(dp);
    cfg.imu.R_cam_imu = synth::expSO3(ax) * s.rig.R_cam_imu;
    cfg.imu.p_cam_imu = s.rig.p_cam_imu + dp;
  }
  cfg.imu.timeOffset = s.tdGuess;
  cfg.imu.testScaleError = s.scaleError;
  for (int i = 0; i < 5; i++) cfg.distortion[i] = s.distortion[i];
  if (s.noise.gyroNoise > 0) {
    cfg.imu.gyroNoise = s.noise.gyroNoise;
    cfg.imu.accelNoise = s.noise.accelNoise;
    cfg.imu.gyroBiasWalk = s.noise.gyroBiasWalk;
    cfg.imu.accelBiasWalk = s.noise.accelBiasWalk;
  }
  cfg.imu.gravity = ip.gravity;
  const bool feedUp = s.feedUp < 0 ? !s.imu : s.feedUp > 0;

  if (!o.dumpDir.empty()) std::system(("mkdir -p '" + o.dumpDir + "'").c_str());
  FILE* framesCsv = nullptr;
  if (!o.recordDir.empty()) {
    std::system(("mkdir -p '" + o.recordDir + "/frames'").c_str());
    FILE* f = std::fopen((o.recordDir + "/calib.txt").c_str(), "w");
    if (f) {
      std::fprintf(f, "width %d\nheight %d\nfx %.6f\nfy %.6f\ncx %.6f\ncy %.6f\nR_cam_imu", size.width, size.height,
                   K.fx, K.fy, K.cx, K.cy);
      for (int i = 0; i < 9; i++) std::fprintf(f, " %.9g", cfg.imu.R_cam_imu.val[i]);
      std::fprintf(f, "\np_cam_imu %.9g %.9g %.9g\nsensor_orientation 90\ntime_offset %.6f\ndevice synthetic %s\n",
                   cfg.imu.p_cam_imu[0], cfg.imu.p_cam_imu[1], cfg.imu.p_cam_imu[2], s.tdGuess, s.name.c_str());
      std::fclose(f);
    }
    framesCsv = std::fopen((o.recordDir + "/frames.csv").c_str(), "w");
    if (framesCsv) std::fprintf(framesCsv, "#index,timestamp_ns,file\n");
    writeImu(o.recordDir + "/gyro.csv", imu.gyro);
    writeImu(o.recordDir + "/accel.csv", imu.accel);
    std::vector<synth::ImuSample> grav;
    for (const synth::ImuSample& a : imu.accel) {
      cv::Matx33d R;
      cv::Vec3d p;
      synth::bodyPose(tr, s.rig, a.t - kClock - s.td, R, p);
      grav.push_back({a.t, R.t() * cv::Vec3d(0, 0, ip.gravity)});
    }
    writeImu(o.recordDir + "/gravity.csv", grav);
  }

  // Test hook for the harness itself: SFM_HARNESS_PRETEND_METRIC=1 treats the visual-only result
  // as Metric from frame 60, to exercise the inertial evaluation and thresholds (which then fail
  // on scale, as they should).
  const bool pretendMetric = std::getenv("SFM_HARNESS_PRETEND_METRIC") != nullptr;
  // SFM_FOCAL_SCALE=S: the scanner is told fx and fy times S (the frames are rendered with the
  // true K), a control for focal-length diagnostics.
  sfm::Intrinsics Kscan = K;
  if (const char* e = std::getenv("SFM_FOCAL_SCALE")) {
    const double fs = std::atof(e);
    if (fs > 0.5 && fs < 2) {
      Kscan.fx *= fs;
      Kscan.fy *= fs;
    }
  }
  sfm::Scanner scanner(Kscan, size, cfg);
  synth::ImuFeeder feeder(imu, s.td, s.jitter, s.imuSeed);
  std::vector<sfm::Pose> truth(n);
  std::vector<sfm::FramePose> fps(n);
  std::vector<sfm::State> states(n);
  std::vector<int> mapped(n);
  bool wasMetric = false;
  double trackMs = 0;
  int prevKfs = 0;
  r.blackout = s.blackA >= 0 && s.blackB > s.blackA;
  // Room scenes: every Lost -> Tracking transition (30 or more mapped), with the keyframes as
  // they were at that frame, for the relocalisation report (roomMetrics).
  std::vector<RelocAt> relocAt;
  int lostFrom = -1;
  for (int k = 0; k < n; k++) {
    const double t = k / s.fps, stamp = kClock + t;
    truth[k] = tr.pose(t);
    cv::Mat bgr;
    if (o.rawFrames) {
      bgr = synth::render(sc, K, size, truth[k], 1000 + k);
    } else if (!cache.empty()) {
      bgr = cv::imread(frameFile(cache, k), cv::IMREAD_COLOR);
    } else {
      bgr = cv::imdecode(renderJpeg(s, tr, k), cv::IMREAD_COLOR);
    }
    if (bgr.empty()) {
      std::fprintf(stderr, "%s: frame %d missing\n", s.name.c_str(), k);
      break;
    }
    if (s.distortion[0] != 0 || s.distortion[1] != 0 || s.distortion[2] != 0 || s.distortion[3] != 0 ||
        s.distortion[4] != 0)
      bgr = synth::distort(bgr, K, s.distortion);
    if (k >= s.blackA && k < s.blackB) bgr.setTo(cv::Scalar(20, 20, 20));
    if (!o.dumpDir.empty()) {
      char name[32];
      std::snprintf(name, sizeof name, "/%05d.jpg", k);
      cv::imwrite(o.dumpDir + name, bgr, {cv::IMWRITE_JPEG_QUALITY, 92});
    }
    if (framesCsv) {
      cv::imwrite(frameFile(o.recordDir + "/frames", k), bgr, {cv::IMWRITE_JPEG_QUALITY, 95});
      std::fprintf(framesCsv, "%d,%lld,frames/%06d.jpg\n", k, (long long)std::llround(stamp * 1e9), k);
    }
    if (s.imu) feeder.deliverUntil(stamp, scanner);
    sfm::FrameInput in;
    cv::cvtColor(bgr, in.gray, cv::COLOR_BGR2GRAY);
    in.colorHalf = [&bgr, size] {
      cv::Mat h;
      cv::resize(bgr, h, cv::Size(size.width / 2, size.height / 2), 0, 0, cv::INTER_AREA);
      return h;
    };
    if (feedUp) in.up = truth[k].R * cv::Vec3d(0, 0, 1);  // gravity-up in camera axes
    in.timestamp = stamp;
    const auto t0 = std::chrono::steady_clock::now();
    scanner.processFrame(in);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    trackMs += ms;
    r.worstMs = std::max(r.worstMs, ms);
    if (o.afterFrame) o.afterFrame(scanner, k);
    fps[k] = scanner.framePose();
    if (fps[k].frame != k) r.framePoseMismatch++;
    sfm::Status st = scanner.status();
    if (st.keyframes > prevKfs) {
      r.kfFrames++;
      r.kfMs += ms;
      r.kfWorstMs = std::max(r.kfWorstMs, ms);
    } else {
      r.plainMs += ms;
      r.plainWorstMs = std::max(r.plainWorstMs, ms);
    }
    prevKfs = st.keyframes;
    if (st.state == sfm::State::Coasting) r.coastingFrames++;
    if (pretendMetric && s.imu && k >= 60) st.inertial = sfm::InertialState::Metric;
    states[k] = st.state;
    mapped[k] = st.mapped;
    if (st.state == sfm::State::Lost) r.lostFrames++;
    if (s.scene != 0) {
      if (st.state == sfm::State::Lost) {
        if (lostFrom < 0) lostFrom = k;
        if (r.room.firstLost < 0) r.room.firstLost = k;
      } else if (lostFrom >= 0 && st.state == sfm::State::Tracking && st.mapped >= 30) {
        relocAt.push_back({k, fps[k], scanner.keyframePoses(), lostFrom});
        lostFrom = -1;
      }
    }
    if (st.inertial == sfm::InertialState::Aligning && r.firstAligning < 0) r.firstAligning = k;
    if (st.inertial == sfm::InertialState::Metric) {
      if (r.firstMetric < 0) {
        r.firstMetric = k;
        r.metricTime = t;
      }
      wasMetric = true;
    } else if (wasMetric) {
      r.metricDrops++;
      wasMetric = false;
    }
    r.finalInertial = st.inertial;
    if (o.verbose && (k % 30 == 0 || k == n - 1))
      std::printf("frame %4d  %-12s inertial %d  kf %3d  tracks %4d  mapped %4d  denseQ %d\n", k,
                  stateName(st.state), (int)st.inertial, st.keyframes, st.tracks, st.mapped, st.denseQueue);
  }
  if (framesCsv) std::fclose(framesCsv);
  r.lateSamples = feeder.late();
  scanner.finish();
  scanner.waitIdle();
  if (o.atEnd) o.atEnd(scanner);
  r.msPerFrame = trackMs / n;
  if (r.kfFrames) r.kfMs /= r.kfFrames;
  if (n > r.kfFrames) r.plainMs /= n - r.kfFrames;

  const auto kfs = scanner.keyframePoses();
  const auto snap = scanner.snapshot();
  const std::vector<sfm::Vertex> cloud = sfm::worldPoints(*snap);
  r.keyframes = (int)kfs.size();
  // SFM_DUMPMAP=PATH ("{name}" -> the scenario's name): the final map for mapstats / sfm_vitime.
  mapdump::dumpIfAsked(s.name, [&] {
    return mapdump::fromScanner(scanner, cfg, Kscan, size, s.name, imu.gyro, imu.accel, [&](int j, sfm::Pose* P) {
      if (j < 0 || j >= n) return false;
      *P = truth[j];
      return true;
    });
  });
  if (std::getenv("SFM_CALBA")) {
    calba::report(Kscan, scanner, s.name + " (true fx " + std::to_string(K.fx) + ")");
    // The tracked observations against the truth: each map point is triangulated from its
    // observations with the true poses and K, and the residuals (observed - true projection) are
    // regressed on the radius (a radial scale error of the observations) and on the true image
    // motion from the previous frame (observations lagging or leading in time).
    double srr = 0, sr2 = 0, sff = 0, sfr = 0, sres = 0, sdd = 0, sdr = 0;
    std::vector<sfm::Scanner::MapObservation> truthMap;
    int m = 0;
    for (const auto& mp : scanner.mapObservations()) {
      if (mp.obs.size() < 3) continue;
      cv::Mat A((int)mp.obs.size() * 2, 4, CV_64F);
      for (size_t i = 0; i < mp.obs.size(); i++) {
        const sfm::Pose& P = truth[kfs[mp.obs[i].first].first];
        const double x = (mp.obs[i].second.x - K.cx) / K.fx, y = (mp.obs[i].second.y - K.cy) / K.fy;
        for (int c = 0; c < 3; c++) {
          A.at<double>(2 * i, c) = x * P.R(2, c) - P.R(0, c);
          A.at<double>(2 * i + 1, c) = y * P.R(2, c) - P.R(1, c);
        }
        A.at<double>(2 * i, 3) = x * P.t[2] - P.t[0];
        A.at<double>(2 * i + 1, 3) = y * P.t[2] - P.t[1];
      }
      cv::Mat w, u, vt;
      cv::SVD::compute(A, w, u, vt);
      if (std::abs(vt.at<double>(3, 3)) < 1e-12) continue;
      const cv::Vec3d X(vt.at<double>(3, 0) / vt.at<double>(3, 3), vt.at<double>(3, 1) / vt.at<double>(3, 3),
                        vt.at<double>(3, 2) / vt.at<double>(3, 3));
      auto proj = [&](const sfm::Pose& P, cv::Point2d* q) {
        const cv::Vec3d c = P.R * X + P.t;
        if (c[2] <= 1e-6) return false;
        *q = cv::Point2d(K.fx * c[0] / c[2] + K.cx, K.fy * c[1] / c[2] + K.cy);
        return true;
      };
      truthMap.push_back(mp);
      truthMap.back().X = X;
      cv::Point2d qFirst, resFirst;
      bool haveFirst = false;
      for (const auto& o : mp.obs) {
        const int f = kfs[o.first].first;
        cv::Point2d qa;
        if (!proj(truth[f], &qa)) continue;
        const cv::Point2d ra = cv::Point2d(o.second) - qa;
        if (!haveFirst) {
          qFirst = qa;
          resFirst = ra;
          haveFirst = true;
        } else {
          const cv::Point2d dd = qa - qFirst, dr = ra - resFirst;
          sdd += dd.dot(dd);
          sdr += dd.dot(dr);
        }
      }
      for (const auto& o : mp.obs) {
        const int f = kfs[o.first].first;
        cv::Point2d q, q0;
        if (!proj(truth[f], &q) || f == 0 || !proj(truth[f - 1], &q0)) continue;
        const cv::Point2d res = cv::Point2d(o.second) - q, rv = q - cv::Point2d(K.cx, K.cy), fl = q - q0;
        if (std::hypot(res.x, res.y) > 5) continue;
        srr += res.dot(rv);
        sr2 += rv.dot(rv);
        sfr += res.dot(fl);
        sff += fl.dot(fl);
        sres += res.dot(res);
        m++;
      }
    }
    if (m > 100)
      std::printf("tracked observations against the truth (%d): RMS %.2f px; radial scale of the observations "
                  "%+.3f%%; residual along the true frame-to-frame motion %+.3f of a frame; tracked displacement "
                  "since the point's first keyframe %+.3f%% of the true one\n",
                  m, std::sqrt(sres / m), 100 * srr / sr2, sfr / sff, 100 * sdr / sdd);
    // The same fit started from the true poses and the points triangulated with them: whether
    // the observations themselves prefer another focal length, or the start did.
    std::vector<sfm::Pose> kfTruth;
    for (const auto& kf : kfs) kfTruth.push_back(truth[kf.first]);
    const calba::Result q = calba::selfCalibrate(K, kfTruth, truthMap, false, 0, (int)kfs.size() - 1);
    if (q.ok)
      std::printf("self-calibration started from the truth: s %.4f +- %.4f (RMS %.2f -> %.2f px, %d it)\n", q.scale,
                  q.scaleSigma, q.rms0, q.rms, q.iterations);
  }
  r.sparse = snap->numSparse;
  r.dense = snap->numDense;
  r.snapMetric = snap->metric || (pretendMetric && s.imu);
  if (!o.recordDir.empty()) {
    std::vector<std::pair<double, sfm::Pose>> tp;
    for (int k = 0; k < n; k++) tp.emplace_back(kClock + k / s.fps, truth[k]);
    eval::writeTum(o.recordDir + "/truth.txt", tp);
  }
  if (kfs.size() < 3) {
    r.wallS = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    return r;
  }
  r.started = true;

  std::vector<cv::Vec3d> est, gt, upCam;
  std::vector<sfm::Pose> estPoses;
  std::vector<std::pair<double, sfm::Pose>> kfTimed;
  for (const auto& kf : kfs) {
    est.push_back(kf.second.center());
    gt.push_back(truth[kf.first].center());
    estPoses.push_back(kf.second);
    upCam.push_back(truth[kf.first].R * cv::Vec3d(0, 0, 1));
    kfTimed.emplace_back(kClock + kf.first / s.fps, kf.second);
  }
  const eval::Similarity S = eval::align(est, gt, true);
  r.simScale = S.s;
  std::vector<double> perr;
  for (size_t i = 0; i < est.size(); i++) perr.push_back(cv::norm(S.apply(est[i]) - gt[i]));
  r.camMedMm = 1000 * eval::pct(perr, 0.5);
  r.camMaxMm = 1000 * eval::pct(perr, 1.0);
  const cv::Vec3d upEst(snap->up[0], snap->up[1], snap->up[2]);
  r.upSimDeg = std::acos(std::min(1.0, (S.R * upEst).dot(cv::Vec3d(0, 0, 1)) / cv::norm(upEst))) * 180 / CV_PI;

  // Points against the scene surfaces. Error is also given relative to the point's range from
  // the nearest keyframe camera, since triangulation error grows with distance.
  auto surface = [&](const eval::Similarity& A, int a, int b, double& med, double& p90, double* relMed,
                     double* relP90, double* far) {
    std::vector<double> d, rel;
    for (int i = a; i < b; i++) {
      const sfm::Vertex& v = cloud[i];
      const cv::Vec3d X = A.apply(cv::Vec3d(v.x, v.y, v.z));
      double range = 1e18;
      for (const cv::Vec3d& c : gt) range = std::min(range, cv::norm(X - c));
      d.push_back(sc.distance(X));
      rel.push_back(d.back() / range);
    }
    med = 1000 * eval::pct(d, 0.5);
    p90 = 1000 * eval::pct(d, 0.9);
    if (relMed) {
      int nf = 0;
      for (double x : rel) nf += x > 0.03;
      *relMed = 100 * eval::pct(rel, 0.5);
      *relP90 = 100 * eval::pct(rel, 0.9);
      *far = d.empty() ? 0.0 : 100.0 * nf / d.size();
    }
  };
  const int ns = snap->numSparse, nall = (int)cloud.size();
  surface(S, 0, ns, r.sparseMedMm, r.sparseP90Mm, &r.sparseRelMed, &r.sparseRelP90, &r.sparseFar);
  surface(S, ns, nall, r.denseMedMm, r.denseP90Mm, &r.denseRelMed, &r.denseRelP90, &r.denseFar);

  // How much of each box face the dense cloud covers: the share of 1 cm cells that hold a point
  // lying within 1 cm of the face.
  for (size_t fi = 1; s.scene == 0 && fi < sc.faces.size(); fi++) {
    const synth::Face& f = sc.faces[fi];
    const double lu = cv::norm(f.eu), lv = cv::norm(f.ev);
    const cv::Vec3d u = f.eu * (1 / lu), v = f.ev * (1 / lv), nrm = u.cross(v);
    const int gu = std::max(1, (int)(lu / 0.01)), gv = std::max(1, (int)(lv / 0.01));
    std::vector<char> hit(gu * gv, 0);
    for (int i = ns; i < nall; i++) {
      const sfm::Vertex& p = cloud[i];
      const cv::Vec3d q = S.apply(cv::Vec3d(p.x, p.y, p.z)) - f.origin;
      if (std::abs(q.dot(nrm)) > 0.01) continue;
      const int a = (int)std::floor(q.dot(u) / 0.01), b = (int)std::floor(q.dot(v) / 0.01);
      if (a >= 0 && b >= 0 && a < gu && b < gv) hit[b * gu + a] = 1;
    }
    int c = 0;
    for (char h : hit) c += h;
    r.coverage.push_back(100.0 * c / hit.size());
  }

  // Metric: no scale freedom any more.
  eval::Similarity A = S;
  if (r.snapMetric) {
    const eval::MetricEval me = eval::evalMetric(est, gt, estPoses, upEst, upCam);
    A = me.rigid;
    r.scaleErrPct = me.scaleErrPct;
    r.ateRmseMm = me.ateRmseMm;
    r.ateMaxMm = me.ateMaxMm;
    r.gravDeg = me.gravDeg;
    double dummy;
    surface(A, 0, ns, r.surfSparseMedMm, dummy, nullptr, nullptr, nullptr);
    surface(A, ns, nall, r.surfDenseMedMm, r.surfDenseP90Mm, nullptr, nullptr, nullptr);
  }

  if (s.scene != 0) {
    std::vector<std::vector<int>> pointKfs;
    for (const auto& mp : scanner.mapObservations()) {
      pointKfs.emplace_back();
      for (const auto& ob : mp.obs) pointKfs.back().push_back(ob.first);
    }
    roomMetrics(s, r, sc, K, truth, fps, kfs, *snap, A, pointKfs, relocAt, o.outDir, states, mapped);
  }

  // Blackout: does the live pose keep moving (coast), how far it drifts, and when tracking of
  // the map resumes.
  if (r.blackout) {
    const int a = std::max(1, s.blackA), b = std::min(n, s.blackB);
    r.blackFrames = b - a;
    for (int k = a; k < b; k++) {
      if (states[k] == sfm::State::Lost) r.lostInBlackout++;
      if (fps[k].source == sfm::PoseSource::Inertial) r.coastFrames++;
    }
    const sfm::FramePose &f0 = fps[a - 1], &f1 = fps[b - 1];
    if (r.coastFrames > 0 && f0.source != sfm::PoseSource::None && f1.source != sfm::PoseSource::None) {
      // Estimated displacement, taken into world axes through the frame before's own orientation.
      const cv::Matx33d R = truth[a - 1].R.t() * f0.pose.R;
      const double sc = f0.metric ? 1.0 : S.s;
      const cv::Vec3d dEst = sc * (R * (f1.pose.center() - f0.pose.center()));
      const cv::Vec3d dTrue = truth[b - 1].center() - truth[a - 1].center();
      r.driftMm = 1000 * cv::norm(dEst - dTrue);
    }
    for (int k = b; k < n; k++)
      if (states[k] == sfm::State::Tracking && mapped[k] >= 30) {
        r.reacqFrames = k - b;
        break;
      }
  }

  if (s.imu) {
    r.rot = eval::gyroVsVisual(kfTimed, imu.gyro, cfg.imu.R_cam_imu, cfg.imu.timeOffset);
    r.trueGyroBias = imu.gyroBias[imu.gyroBias.size() / 2];
    if (!imu.accelBias.empty()) r.trueAccelBias = imu.accelBias[imu.accelBias.size() / 2];
  }

  if (!o.outDir.empty()) {
    std::system(("mkdir -p '" + o.outDir + "'").c_str());
    scanner.savePly(o.outDir + "/cloud.ply");
    eval::writeTum(o.outDir + "/trajectory_est.txt", kfTimed);
    std::vector<std::pair<double, sfm::Pose>> tp;
    for (int k = 0; k < n; k++) tp.emplace_back(kClock + k / s.fps, truth[k]);
    eval::writeTum(o.outDir + "/trajectory_true.txt", tp);
    // Two looks at the cloud next to the true scene: from the middle of the path, and from above.
    const cv::Size big(960, 720);
    sfm::Intrinsics Kb = K;
    const double scl = 960.0 / size.width;
    Kb.fx *= scl;
    Kb.fy *= scl;
    Kb.cx = 479.5;
    Kb.cy = 359.5;
    sfm::Pose top;
    top.R = cv::Matx33d(1, 0, 0, 0, -1, 0, 0, 0, -1);
    top.t = -(top.R * cv::Vec3d(0, 0, 1.3));
    if (s.scene != 0) {  // from just under the ceiling, wide enough for the whole room
      top.t = -(top.R * cv::Vec3d(0, 0, 2.45));
      Kb.fx *= 0.35;
      Kb.fy *= 0.35;
    }
    synth::MotionParams mp = s.motion;
    mp.portrait = false;
    const sfm::Pose mid = synth::Trajectory(mp).pose(0.5 * s.motion.duration);
    int vi = 0;
    for (const sfm::Pose& view : {mid, top}) {
      cv::Mat va = eval::splat(cloud, A, Kb, big, view);
      cv::Mat vb = synth::render(sc, Kb, big, view, 1);
      cv::Mat both;
      cv::hconcat(va, vb, both);
      cv::imwrite(o.outDir + (vi++ == 0 ? "/view_side.png" : "/view_top.png"), both);
    }
  }
  r.wallS = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
  return r;
}

void print(const Spec& s, const Result& r) {
  std::printf("\n[%s] profile %s, excitation %.2f m/s^2, %s, %d frames at %.0f fps, imu %s",
              s.name.c_str(), synth::profileName(s.motion.profile), synth::Trajectory(s.motion).excitation(),
              s.motion.portrait ? "portrait" : "landscape", s.frames(), s.fps,
              s.imu ? s.noiseName.c_str() : "off");
  if (s.imu && (s.td != 0 || s.tdGuess != 0)) std::printf(", td %.1f ms (told %.1f)", 1e3 * s.td, 1e3 * s.tdGuess);
  if (s.imu && s.jitter) std::printf(", jittered delivery");
  if (s.imu && s.imuGapB > s.imuGapA) std::printf(", no IMU %.2f-%.2f s", s.imuGapA, s.imuGapB);
  if (s.imu && s.imuDelay > -1e8) std::printf(", no IMU before %.2f s", s.imuDelay);
  if (s.imu && s.accelRate != s.gyroRate) std::printf(", accel %.1f Hz", s.accelRate);
  if (s.perturbDeg > 0 || s.perturbMm > 0) std::printf(", extrinsics off by %.2f deg %.1f mm", s.perturbDeg, s.perturbMm);
  std::printf("\nkeyframes %d, sparse %d, dense %d, lost frames %d\n", r.keyframes, r.sparse, r.dense, r.lostFrames);
  std::printf("tracking: mean %.1f ms/frame, worst %.1f ms; keyframe frames (%d) mean %.1f, worst %.1f; others mean "
              "%.1f, worst %.1f; run %.1f s\n",
              r.msPerFrame, r.worstMs, r.kfFrames, r.kfMs, r.kfWorstMs, r.plainMs, r.plainWorstMs, r.wallS);
  if (r.framePoseMismatch)
    std::printf("WARNING: framePose().frame differed from the frame just processed %d times\n", r.framePoseMismatch);
  if (r.coastingFrames) std::printf("Coasting in %d frames\n", r.coastingFrames);
  if (!r.started) {
    std::printf("FAIL: reconstruction did not start\n");
    return;
  }
  std::printf("-- visual, after similarity alignment (scale %.4g true units per model unit)\n", r.simScale);
  std::printf("camera position error: median %.1f mm, max %.1f mm\n", r.camMedMm, r.camMaxMm);
  if (s.feedUp > 0 || (s.feedUp < 0 && !s.imu)) std::printf("up vector error: %.1f deg\n", r.upSimDeg);
  std::printf("sparse points: %d, distance to surface median %.1f mm, p90 %.1f mm; relative to range median "
              "%.2f%%, p90 %.2f%%, over 3%%: %.1f%%\n",
              r.sparse, r.sparseMedMm, r.sparseP90Mm, r.sparseRelMed, r.sparseRelP90, r.sparseFar);
  std::printf("dense  points: %d, distance to surface median %.1f mm, p90 %.1f mm; relative to range median "
              "%.2f%%, p90 %.2f%%, over 3%%: %.1f%%\n",
              r.dense, r.denseMedMm, r.denseP90Mm, r.denseRelMed, r.denseRelP90, r.denseFar);
  for (size_t i = 0; i < r.coverage.size(); i++) {
    if (i % 5 == 0) std::printf("%sbox %zu coverage, top then sides:", i ? "\n" : "", i / 5);
    std::printf(" %.0f%%", r.coverage[i]);
  }
  std::printf("\n");
  if (s.imu) {
    const char* names[] = {"Off", "Aligning", "Metric"};
    std::printf("-- inertial: state %s at the end, snapshot %s", names[(int)r.finalInertial],
                r.snapMetric ? "metric" : "not metric");
    if (r.firstAligning >= 0) std::printf("; Aligning from frame %d", r.firstAligning);
    if (r.firstMetric >= 0) std::printf("; Metric from frame %d (%.2f s)", r.firstMetric, r.metricTime);
    if (r.metricDrops) std::printf("; left Metric %d times", r.metricDrops);
    std::printf("\n");
    if (r.snapMetric) {
      std::printf("scale error %+.2f%%, gravity error %.2f deg\n", r.scaleErrPct, r.gravDeg);
      std::printf("rigid alignment only: trajectory RMSE %.1f mm, max %.1f mm; surface error sparse median "
                  "%.1f mm, dense median %.1f mm, p90 %.1f mm\n",
                  r.ateRmseMm, r.ateMaxMm, r.surfSparseMedMm, r.surfDenseMedMm, r.surfDenseP90Mm);
    }
    std::printf("gyro vs visual keyframe rotation: %d pairs of ~%.1f deg, median error %.3f deg; fitted gyro bias "
                "(%.4f %.4f %.4f) rad/s, then %.3f deg, p90 %.3f; best td %+.1f ms (%.3f deg)",
                r.rot.pairs, r.rot.meanRotDeg, r.rot.rawMedianDeg, r.rot.gyroBias[0], r.rot.gyroBias[1],
                r.rot.gyroBias[2], r.rot.medianDeg, r.rot.p90Deg, 1e3 * r.rot.bestTd, r.rot.bestTdDeg);
    if (r.rot.extrinsicDeg >= 0)
      std::printf("; fitted R_cam_imu %.2f deg from given%s", r.rot.extrinsicDeg, r.rot.extrinsicWeak ? " (weak)" : "");
    std::printf("\n  (true gyro bias mid-run (%.4f %.4f %.4f) rad/s)", r.trueGyroBias[0], r.trueGyroBias[1],
                r.trueGyroBias[2]);
    if (s.accelBiasExtra != cv::Vec3d(0, 0, 0))  // only then, so other runs print as before
      std::printf("\n  (true accel bias mid-run (%.4f %.4f %.4f) m/s^2, of which injected (%.3f %.3f %.3f))",
                  r.trueAccelBias[0], r.trueAccelBias[1], r.trueAccelBias[2], s.accelBiasExtra[0], s.accelBiasExtra[1],
                  s.accelBiasExtra[2]);
    std::printf("\nlate IMU samples (arrived after the frame they precede): %d\n", r.lateSamples);
  }
  if (s.scene != 0) printRoom(s, r);
  if (r.blackout) {
    std::printf("-- blackout frames %d-%d: Lost for %d of %d frames, inertial (coasting) pose in %d", s.blackA, s.blackB - 1,
                r.lostInBlackout, r.blackFrames, r.coastFrames);
    if (r.driftMm >= 0) std::printf(", drift across it %.1f mm%s", r.driftMm, r.snapMetric ? "" : " (similarity-scaled)");
    if (r.reacqFrames >= 0) std::printf(", tracking the map again %d frames after", r.reacqFrames);
    else std::printf(", never tracked the map again");
    std::printf("\n");
  }
}

}  // namespace scenario

namespace scenario {

void printRoom(const Spec& s, const Result& r) {
  const RoomResult& m = r.room;
  if (!m.have) return;
  std::printf("-- room (scene %d): RPE 10 s %.2f%% (p90 %.2f), %.2f deg; 30 s %.2f%% (p90 %.2f), %.2f deg\n", s.scene,
              m.rpe10.meanPct, m.rpe10.p90Pct, m.rpe10.meanDeg, m.rpe30.meanPct, m.rpe30.p90Pct, m.rpe30.meanDeg);
  std::printf("revisit consistency: %d keyframe pairs > 20 s apart on the same surface, relative pose error median "
              "%.1f cm %.2f deg, p90 %.1f cm %.2f deg\n",
              m.revisitPairs, m.revisit.medCm, m.revisit.medDeg, m.revisit.p90Cm, m.revisit.p90Deg);
  std::printf("re-observation: %.1f%% of %ld mapped observations on points older than 20 s; in the %d revisit "
              "keyframes (%d stretches; true path, > 20 s, 0.5 m, 30 deg) %.1f%%; point span p50 %d p90 %d p99 %d max "
              "%d kf (%.1f s)\n",
              100 * m.reobs.rate, m.reobs.obs, m.revisitKfs, m.revisitStretches, 100 * std::max(0.0, m.reobs.subsetRate),
              m.reobs.spanP50, m.reobs.spanP90, m.reobs.spanP99, m.reobs.maxSpanKf, m.reobs.maxSpanS);
  std::printf("duplicates: %.0f sparse points per m^2 of true surface seen (%.1f m^2); %.2f dense points per occupied "
              "1 cm voxel\n",
              m.sparsePerM2, m.surfaceM2, m.densePerVoxel);
  if (!m.winT.empty()) {
    std::printf("per 10 s (metric visual poses): scale error %%, up error deg:");
    for (size_t i = 0; i < m.winT.size(); i++) std::printf(" [%.0f s %+.2f %.2f]", m.winT[i], m.winScalePct[i], m.winUpDeg[i]);
    std::printf("\n");
  }
  if (m.blank) std::printf("blank leg %.0f-%.0f s (frames %d-%d)", m.blankA, m.blankB, (int)(m.blankA * s.fps), (int)(m.blankB * s.fps));
  else std::printf("no blank leg");
  std::printf("; first Lost frame %d; relocalisations %zu, false (> 10 cm) %d", m.firstLost, m.relocs.size(),
              m.falseRelocs);
  if (m.blank) {
    if (m.reacquired) std::printf("; re-acquired %d frames after the blank leg", m.reacqAfterBlank);
    else std::printf("; never re-acquired after the blank leg");
  }
  std::printf("\n");
  for (const RoomResult::Reloc& q : m.relocs)
    std::printf("  reloc at frame %d (%.2f s): pose error %.1f cm %.2f deg, mapped share of the view %.2f%s\n", q.frame,
                q.frame / s.fps, q.cm, q.deg, q.inView, q.falseReloc ? "  FALSE-RELOC" : "");
}

}  // namespace scenario
