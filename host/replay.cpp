// Replays of real data through the scanner.
//
//   sfm_host replay DIR [--out OUT] [--no-imu] [--feed-up] [--td S] [--no-dense] [--start S] [--duration S]
//     A dataset recorded on a phone (DatasetRecorder.kt; the format is below). There is no ground
//     truth: it writes the cloud, the keyframe trajectory and top/side views, and prints the
//     self-consistency checks that need none (timing, gyro vs visual rotation, gravity).
//
//   sfm_host euroc DIR [--out OUT] [--no-imu] [--feed-up] [--raw-axes] [--no-dense] [--start S] [--duration S]
//     A EuRoC MAV sequence in ASL format (DIR is the folder holding mav0/), cam0 undistorted, scored
//     against state_groundtruth_estimate0. EuRoC's IMU axes are not a phone's: by default the
//     samples are rotated into a virtual phone body mounted on cam0 like an Android back camera
//     (so R_cam_imu is the Android one, the lever arm is EuRoC's); --raw-axes feeds EuRoC's own
//     axes with R_cam_imu from T_BS instead. The measurement model is the same either way.
//
// Phone dataset format:
//   calib.txt     "key value..." lines: width, height, fx, fy, cx, cy, R_cam_imu (9, row-major),
//                 p_cam_imu (3, metres), sensor_orientation (degrees), optional time_offset (s),
//                 optional timestamp_source (realtime | unknown: anything but realtime means the
//                 frame and IMU clocks are not comparable, so the replay runs visual only),
//                 optional device (rest of the line)
//   frames.csv    "#index,timestamp_ns,file", one line per frame (gaps allowed)
//   frames/NNNNNN.jpg   colour JPEG, sensor orientation
//   gyro.csv      timestamp_ns,x,y,z   rad/s, Android device axes
//   accel.csv     timestamp_ns,x,y,z   m/s^2
//   gravity.csv   timestamp_ns,x,y,z   optional, Android TYPE_GRAVITY, used only as a reference
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <deque>
#include <future>
#include <thread>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "eval.hpp"
#include "imusim.hpp"
#include "scanner.hpp"
#include "scenario.hpp"
#include "trajectory.hpp"
#include "calba.hpp"
#include "dataset.hpp"
#include "replay_hooks.hpp"
#include "mapdump_scan.hpp"

#ifdef __APPLE__
#include <mach/mach.h>
#include <malloc/malloc.h>
#endif

namespace {

using synth::ImuSample;



struct ReplayOptions {
  std::string out;
  bool imu = true, feedUp = false, dense = true;
  double start = 0, duration = 1e9;
  bool tdSet = false;
  double td = 0;
};

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string x; std::getline(ss, x, sep);) out.push_back(x);
  return out;
}

std::string trim(const std::string& s) {
  const size_t a = s.find_first_not_of(" \t\r\n"), b = s.find_last_not_of(" \t\r\n");
  return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

// "timestamp_ns,x,y,z[,...]" rows; returns false if the file is missing.
bool readCsv(const std::string& path, std::vector<std::vector<std::string>>& rows) {
  std::ifstream f(path);
  if (!f) return false;
  for (std::string line; std::getline(f, line);) {
    line = trim(line);
    if (line.empty() || line[0] == '#') continue;
    rows.push_back(split(line, ','));
  }
  return true;
}

// Sensor samples, sorted, exact duplicates dropped; `base` (ns) is subtracted.
std::vector<ImuSample> readSamples(const std::string& path, long long base, int col0, int* disorder) {
  std::vector<std::vector<std::string>> rows;
  std::vector<ImuSample> v;
  if (!readCsv(path, rows)) return v;
  for (const auto& r : rows) {
    if ((int)r.size() < col0 + 3) continue;
    const long long ns = std::atoll(r[0].c_str());
    v.push_back({(ns - base) * 1e-9, cv::Vec3d(std::atof(r[col0].c_str()), std::atof(r[col0 + 1].c_str()),
                                               std::atof(r[col0 + 2].c_str()))});
  }
  int bad = 0;
  for (size_t i = 1; i < v.size(); i++) bad += v[i].t <= v[i - 1].t;
  if (disorder) *disorder = bad;
  std::stable_sort(v.begin(), v.end(), [](const ImuSample& a, const ImuSample& b) { return a.t < b.t; });
  v.erase(std::unique(v.begin(), v.end(), [](const ImuSample& a, const ImuSample& b) { return a.t == b.t; }), v.end());
  return v;
}

double medianDt(const std::vector<double>& t) {
  std::vector<double> d;
  for (size_t i = 1; i < t.size(); i++) d.push_back(t[i] - t[i - 1]);
  return eval::pct(d, 0.5);
}

void timingReport(const char* what, const std::vector<double>& t, double t0, double t1) {
  if (t.size() < 2) {
    std::printf("  %-8s missing\n", what);
    return;
  }
  const double md = medianDt(t);
  int gaps = 0;
  double worst = 0;
  for (size_t i = 1; i < t.size(); i++) {
    const double d = t[i] - t[i - 1];
    gaps += d > 1.5 * md;
    worst = std::max(worst, d);
  }
  std::printf("  %-8s %6zu samples, %.1f Hz, %d gaps over 1.5x (worst %.1f ms), covers %+.3f s .. %+.3f s of the "
              "frames\n",
              what, t.size(), 1 / md, gaps, 1e3 * worst, t.front() - t0, t.back() - t1);
}

std::vector<double> times(const std::vector<ImuSample>& v) {
  std::vector<double> t;
  for (const ImuSample& s : v) t.push_back(s.t);
  return t;
}

// Runs the scanner over a sequence and reports.
int runSequence(Sequence& q, const ReplayOptions& o) {
  // Window.
  std::vector<int> idx;
  for (size_t k = 0; k < q.frameT.size(); k++) {
    const double rel = q.frameT[k] - q.frameT.front();
    if (rel >= o.start && rel <= o.start + o.duration) idx.push_back((int)k);
  }
  if (idx.size() < 10) {
    std::fprintf(stderr, "only %zu frames in the window\n", idx.size());
    return 1;
  }
  if (o.tdSet) q.td = o.td;
  // SFM_FOCAL_SCALE=S multiplies the fx and fy the scanner is given (diagnosis of the focal
  // length; the frames are unchanged).
  if (const char* e = std::getenv("SFM_FOCAL_SCALE")) {
    const double fs = std::atof(e);
    if (fs > 0.5 && fs < 2) {
      q.K.fx *= fs;
      q.K.fy *= fs;
      std::printf("focal length scaled by %.4f (SFM_FOCAL_SCALE)\n", fs);
    }
  }
  // SFM_PP_SHIFT=D or DX,DY moves the principal point the scanner is given by that many pixels
  // (D: both cx and cy), for intrinsics-sensitivity ensembles; the frames are unchanged.
  if (const char* e = std::getenv("SFM_PP_SHIFT")) {
    double dx = 0, dy = 0;
    const int n = std::sscanf(e, "%lf,%lf", &dx, &dy);
    if (n == 1) dy = dx;
    if (n >= 1 && std::abs(dx) < 50 && std::abs(dy) < 50) {
      q.K.cx += dx;
      q.K.cy += dy;
      std::printf("principal point moved by (%+.3f, %+.3f) px (SFM_PP_SHIFT)\n", dx, dy);
    }
  }
  const double t0 = q.frameT[idx.front()], t1 = q.frameT[idx.back()];
  std::printf("%s: %zu frames, %.1f s, %dx%d, fx %.1f fy %.1f cx %.1f cy %.1f\n", q.name.c_str(), idx.size(), t1 - t0,
              q.size.width, q.size.height, q.K.fx, q.K.fy, q.K.cx, q.K.cy);
  std::printf("R_cam_imu");
  for (int i = 0; i < 9; i++) std::printf(" %.4f", q.R_cam_imu.val[i]);
  std::printf(", p_cam_imu %.4f %.4f %.4f m, td %.2f ms\ntiming:\n", q.p_cam_imu[0], q.p_cam_imu[1], q.p_cam_imu[2],
              1e3 * q.td);
  {
    std::vector<double> ft;
    for (int k : idx) ft.push_back(q.frameT[k]);
    timingReport("frames", ft, t0, t1);
  }
  timingReport("gyro", times(q.imu.gyro), t0 + q.td, t1 + q.td);
  timingReport("accel", times(q.imu.accel), t0 + q.td, t1 + q.td);
  if (!q.gravity.empty()) timingReport("gravity", times(q.gravity), t0 + q.td, t1 + q.td);
  {
    // Accelerometer magnitude over the first half second: about g if the phone starts still.
    double sum = 0, sum2 = 0;
    int n = 0;
    for (const ImuSample& a : q.imu.accel)
      if (a.t >= t0 + q.td && a.t < t0 + q.td + 0.5) {
        sum += cv::norm(a.v);
        sum2 += a.v.dot(a.v);
        n++;
      }
    if (n > 2)
      std::printf("  accel |a| over the first 0.5 s: mean %.3f m/s^2, sd %.3f\n", sum / n,
                  std::sqrt(std::max(0.0, sum2 / n - (sum / n) * (sum / n))));
  }

  sfm::Config cfg;
  cfg.dense = o.dense;
  cfg.denseWait = true;  // reproducible clouds (see Config::denseWait)
  if (std::getenv("SFM_REPLAY_AS_APP")) {  // the whole-map solver as the app runs it, never waited for
    cfg.denseWait = false;
    cfg.mapper.enabled = true;
    cfg.mapper.revisitGate = false;
  }
  // Tracker settings, for timing and accuracy experiments: SFM_KLT_WINDOW, SFM_KLT_LEVELS,
  // SFM_MAX_TRACKS (Config's kltWindow, kltLevels, maxTracks).
  if (const char* e = std::getenv("SFM_KLT_WINDOW")) cfg.kltWindow = std::atoi(e);
  if (const char* e = std::getenv("SFM_KLT_LEVELS")) cfg.kltLevels = std::atoi(e);
  if (const char* e = std::getenv("SFM_MAX_TRACKS")) cfg.maxTracks = std::atoi(e);
  cfg.imu = q.noise;
  cfg.imu.enabled = o.imu && !q.imu.gyro.empty() && !q.imu.accel.empty();
  cfg.imu.R_cam_imu = q.R_cam_imu;
  cfg.imu.p_cam_imu = q.p_cam_imu;
  cfg.imu.timeOffset = q.td;
  for (int i = 0; i < 5; i++) cfg.distortion[i] = q.distortion[i];
  cfg.focusDiopters = q.focusDiopters;
  cfg.focalLengthMm = q.focalLengthMm;
  cfg.readoutS = q.readoutS;
  sfm::Scanner scanner(q.K, q.size, cfg);
  synth::ImuFeeder feeder(q.imu, q.td, false, 1);

  auto gravityUp = [&](double tCam, cv::Vec3d& up) {
    cv::Vec3d g;
    if (q.gravity.size() < 4 || !synth::interpolate(q.gravity, tCam + q.td, g)) return false;
    up = q.R_cam_imu * (g * (1 / cv::norm(g)));
    return true;
  };

  const auto wall0 = std::chrono::steady_clock::now();
  int lost = 0, firstMetric = -1, firstKf = -1;
  double trackMs = 0;
  // Per-frame processFrame times (keyframe frames apart): what the tracking thread costs a
  // frame, the number that must stay under a frame period. SFM_REPLAY_REALTIME=1 feeds the
  // frames at their recorded times (as the camera does) instead of as fast as possible, so that
  // work left to background threads gets the time it would have on the device.
  std::vector<double> frameMs, kfFrameMs;
  static const bool realtime = std::getenv("SFM_REPLAY_REALTIME") != nullptr;
  // SFM_REPLAY_BLACKOUT="A B [A B ...]": frames A to B-1 (counted from the first replayed one)
  // are fed black, as if the lens were covered, and with ground truth the IMU coast across each
  // is scored: the camera displacement from the last tracked frame to the last coasted one, in
  // that frame's camera axes (no alignment needed), against the truth's.
  std::vector<std::pair<int, int>> blackouts;
  if (const char* e = std::getenv("SFM_REPLAY_BLACKOUT")) {
    std::stringstream es(e);
    int a, b;
    while (es >> a >> b) blackouts.push_back({a, b});
  }
  auto blackAt = [&](int j) {
    for (const auto& w : blackouts)
      if (j >= w.first && j < w.second) return true;
    return false;
  };
  struct Coast {
    bool have0 = false, have1 = false;
    sfm::FramePose p0, p1;
    int k0 = -1, k1 = -1, frames = 0;
  } coast;
  std::map<int, int> frameOf;  // scanner frame index -> dataset frame
  std::map<int, std::pair<cv::Vec3d, bool>> liveAt;  // scanner frame index -> live centre, metric
  // Per 30 s of video: cost, states and map size (long recordings: does anything grow?).
  struct Segment {
    double t0 = -1;
    std::vector<double> ms, kfMs;
    int tracking = 0, coasting = 0, lost = 0, metric = 0, tracks = 0;
  } seg;
  // The process's physical footprint (what the OS charges it, as Activity Monitor's "Memory"):
  // dirty and compressed pages. The resident size also counts pages of freed large blocks that
  // macOS malloc has marked reusable but the kernel has not yet taken back (1 GB of 2.1 on
  // 215133 at 180 s), so it is not a measure of what the scanner holds.
  auto footprintMb = []() -> double {
#ifdef __APPLE__
    task_vm_info_data_t info;
    mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &n) == KERN_SUCCESS)
      return info.phys_footprint / 1048576.0;
#endif
    return -1;
  };
  auto residentMb = []() -> double {
#ifdef __APPLE__
    mach_task_basic_info info;
    mach_msg_type_number_t n = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t)&info, &n) == KERN_SUCCESS)
      return info.resident_size / 1048576.0;
#endif
    return -1;
  };
  // SFM_REPLAY_DIAG=N (host diagnostic): the live level error of every Metric frame, the
  // keyframe poses as they stand when keyframe N exists (evaluated at the end on keyframes 0..N,
  // aligned on those alone, beside the final map on the same keyframes), and a bootstrap
  // standard error over keyframes of the per-quarter figures. With SFM_DIAG_DUMP=PATH, also a
  // map dump at that moment.
  const int diagKf = std::getenv("SFM_REPLAY_DIAG") ? std::atoi(std::getenv("SFM_REPLAY_DIAG")) : -1;
  std::vector<std::pair<int, sfm::Pose>> diagPoses;
  cv::Vec3d diagUp(0, 0, 1);
  double levelErr[4][3] = {};
  int levelN[4] = {};
  // Frames are decoded (and turned grey) ahead, on other threads: decoding is a fifth of what
  // the loop costs, and the loaders read nothing but their file.
  struct Decoded {
    cv::Mat bgr, gray;
  };
  std::deque<std::future<Decoded>> ahead;
  size_t queued = 0;
  auto queueUpTo = [&](size_t n) {
    for (; queued < std::min(n, idx.size()); queued++)
      ahead.push_back(std::async(std::launch::async, [&q, k = idx[queued]] {
        Decoded d;
        d.bgr = q.load(k);
        if (!d.bgr.empty()) cv::cvtColor(d.bgr, d.gray, cv::COLOR_BGR2GRAY);
        return d;
      }));
  };
  double readWaitS = 0;
  // SFM_REPLAY_AHEAD: how many frames to decode ahead (default 8; 1 decodes each in turn).
  const size_t aheadN = std::getenv("SFM_REPLAY_AHEAD") ? std::max(1, std::atoi(std::getenv("SFM_REPLAY_AHEAD"))) : 8;
  for (size_t j = 0; j < idx.size(); j++) {
    const int k = idx[j];
    queueUpTo(j + aheadN);
    const auto r0 = std::chrono::steady_clock::now();
    Decoded dec = ahead.front().get();
    ahead.pop_front();
    readWaitS += std::chrono::duration<double>(std::chrono::steady_clock::now() - r0).count();
    cv::Mat bgr = dec.bgr;
    if (bgr.empty() || bgr.size() != q.size) {
      std::fprintf(stderr, "frame %d (%s): unreadable or %dx%d, expected %dx%d\n", k, q.files[k].c_str(), bgr.cols,
                   bgr.rows, q.size.width, q.size.height);
      return 1;
    }
    frameOf[(int)j] = k;
    if (cfg.imu.enabled) feeder.deliverUntil(q.frameT[k], scanner);
    sfm::FrameInput in;
    in.gray = dec.gray;
    const bool black = blackAt((int)j);
    if (black) {
      in.gray.setTo(0);
      bgr.setTo(cv::Scalar(0, 0, 0));
    }
    const cv::Size size = q.size;
    in.colorHalf = [&bgr, size] {
      cv::Mat h;
      cv::resize(bgr, h, cv::Size(size.width / 2, size.height / 2), 0, 0, cv::INTER_AREA);
      return h;
    };
    if (o.feedUp) {
      if (!q.hasTruth.empty() && q.hasTruth[k]) in.up = q.truth[k].R * cv::Vec3d(0, 0, 1);
      else gravityUp(q.frameT[k], in.up);
    }
    in.timestamp = q.frameT[k];
    if (realtime) std::this_thread::sleep_until(wall0 + std::chrono::duration<double>(q.frameT[k] - q.frameT[idx[0]]));
    const int kfBefore = scanner.status().keyframes;
    const auto a = std::chrono::steady_clock::now();
    scanner.processFrame(in);
    // SFM_DRAW=DIR[,STEP]: every STEP-th frame with its control points as the app draws them.
    if (const char* e = std::getenv("SFM_DRAW")) {
      const std::string arg = e;
      const size_t comma = arg.find(',');
      static int drawn = 0;
      if (drawn++ % (comma == std::string::npos ? 100 : std::max(1, std::atoi(arg.c_str() + comma + 1))) == 0) {
        cv::Mat img;
        cv::cvtColor(in.gray, img, cv::COLOR_GRAY2BGR);
        cv::resize(img, img, cv::Size(), 2, 2);
        const std::vector<cv::Point2f>& tri = scanner.meshInView();
        cv::Mat fill = img.clone();
        for (size_t i = 0; i + 2 < tri.size(); i += 3) {
          const cv::Point q[3] = {tri[i] * 2, tri[i + 1] * 2, tri[i + 2] * 2};
          cv::fillConvexPoly(fill, q, 3, cv::Scalar(230, 150, 60), cv::LINE_AA);
        }
        cv::addWeighted(img, 0.7, fill, 0.3, 0, img);
        for (size_t i = 0; i + 2 < tri.size(); i += 3)
          for (int e = 0; e < 3; e++) cv::line(img, tri[i + e] * 2, tri[i + (e + 1) % 3] * 2, cv::Scalar(255, 200, 120), 1, cv::LINE_AA);
        // Confidence: large and thin to small and thick, red over yellow and green to cyan. Faint:
        // not recognised. A white line from where the map puts it when that is off.
        const cv::Mat under = img.clone();
        for (int pass = 0; pass < 2; pass++) {
          for (const sfm::ControlMark& k : scanner.controlMarks()) {
            const bool seen = k.kind != sfm::ControlMark::Missed && k.kind != sfm::ControlMark::Unchecked;
            if (seen != (pass == 1)) continue;
            cv::Mat c(1, 1, CV_8UC3, cv::Scalar(95 * k.confidence, 215, 255));
            cv::cvtColor(c, c, cv::COLOR_HSV2BGR);
            const cv::Scalar color(c.at<cv::Vec3b>(0, 0));
            if (k.kind == sfm::ControlMark::Candidate) {
              cv::circle(img, k.found * 2, 2, color, cv::FILLED, cv::LINE_AA);
              continue;
            }
            if (seen && cv::norm(k.found - k.at) > 2.5) cv::line(img, k.at * 2, k.found * 2, cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
            cv::circle(img, k.found * 2, cvRound(12 - 8 * k.confidence), color, k.confidence > 0.75 ? 3 : k.confidence > 0.4 ? 2 : 1, cv::LINE_AA);
          }
          if (pass == 0) cv::addWeighted(under, 0.6, img, 0.4, 0, img);
        }
        cv::imwrite(cv::format("%s/draw%05d.jpg", arg.substr(0, comma).c_str(), drawn - 1), img);
      }
    }
    {
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
      (scanner.status().keyframes != kfBefore ? kfFrameMs : frameMs).push_back(ms);
      (scanner.status().keyframes != kfBefore ? seg.kfMs : seg.ms).push_back(ms);
    }
    if (replayHooks().afterFrame) replayHooks().afterFrame((int)j, k, scanner);  // measure.cpp
    trackMs += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    if (!blackouts.empty()) {
      const sfm::FramePose fp = scanner.framePose();
      if (!black) {
        if (coast.have0 && coast.have1 && !q.hasTruth.empty() && q.hasTruth[coast.k0] && q.hasTruth[coast.k1]) {
          const sfm::Pose &T0 = q.truth[coast.k0], &T1 = q.truth[coast.k1];
          const cv::Vec3d dTrue = T0.R * (T1.center() - T0.center());
          const cv::Vec3d dEst = coast.p0.pose.R * (coast.p1.pose.center() - coast.p0.pose.center());
          std::printf("blackout coast: %d frames (%.2f s) on the IMU; displacement %.3f m, truth %.3f m, error %.3f m "
                      "(est %.3f %.3f %.3f, truth %.3f %.3f %.3f, camera axes)\n",
                      coast.frames, q.frameT[coast.k1] - q.frameT[coast.k0], cv::norm(dEst), cv::norm(dTrue),
                      cv::norm(dEst - dTrue), dEst[0], dEst[1], dEst[2], dTrue[0], dTrue[1], dTrue[2]);
        } else if (coast.have0) {
          std::printf("blackout coast: none (%s)\n", coast.have1 ? "no ground truth" : "no inertial pose");
        }
        coast = Coast();
        if (fp.source == sfm::PoseSource::Vision && fp.metric) {
          coast.p0 = fp;
          coast.k0 = k;
        }
      } else {
        if (!coast.have0 && coast.k0 >= 0) coast.have0 = true;
        if (coast.have0 && fp.source == sfm::PoseSource::Inertial) {
          coast.p1 = fp;
          coast.k1 = k;
          coast.have1 = true;
          coast.frames++;
        }
      }
    }
    // The pose this frame was given at its own time, for the scale-over-time table below.
    {
      const sfm::FramePose fp = scanner.framePose();
      if (fp.source == sfm::PoseSource::Vision) liveAt[fp.frame] = {fp.pose.center(), fp.metric};
    }
    // Live level: the true up (ground truth, else the phone's gravity sensor) against the map's
    // up (+z) and against the window's gravity, both through this frame's pose, per quarter.
    {
      const sfm::FramePose fp = scanner.framePose();
      cv::Vec3d upTrue(0, 0, 0);
      if (!q.hasTruth.empty()) {
        if (!q.refUpCam.empty()) upTrue = q.refUpCam[k];  // the gravity reference, where there is one
        else if (q.hasTruth[k]) upTrue = q.truth[k].R * cv::Vec3d(0, 0, 1);
      } else {
        gravityUp(q.frameT[k], upTrue);
      }
      if (fp.metric && fp.source == sfm::PoseSource::Vision && cv::norm(upTrue) > 0.5) {
        const cv::Vec3d gw = scanner.inertialStatus().windowGravity;
        if (cv::norm(gw) > 1) {
          auto ang = [](cv::Vec3d a, cv::Vec3d b) {
            return std::acos(std::max(-1.0, std::min(1.0, a.dot(b) / (cv::norm(a) * cv::norm(b))))) * 180 / CV_PI;
          };
          const int qq = std::min(3, (int)(4 * j / idx.size()));
          levelErr[qq][0] += ang(fp.pose.R * cv::Vec3d(0, 0, 1), upTrue);
          levelErr[qq][1] += ang(fp.pose.R * (-gw), upTrue);
          levelErr[qq][2] += ang(cv::Vec3d(0, 0, 1), -gw);
          levelN[qq]++;
          if (diagKf >= 0)
            std::printf("diag: live level frame %zu kf %d: %.3f deg\n", j, scanner.status().keyframes - 1,
                        ang(fp.pose.R * cv::Vec3d(0, 0, 1), upTrue));
        }
      }
    }
    const sfm::Status st = scanner.status();
    if (diagKf >= 0 && diagPoses.empty() && st.keyframes > diagKf) {
      diagPoses = scanner.keyframePoses();
      const auto sn = scanner.snapshot();
      diagUp = cv::Vec3d(sn->up[0], sn->up[1], sn->up[2]);
      std::printf("diag: keyframe poses captured at frame %zu (%d keyframes, metric %d)\n", j, st.keyframes, (int)sn->metric);
      // SFM_DIAG_DUMP=PATH: the map as it stands then, as a map dump (mapperpass).
      if (const char* dp = std::getenv("SFM_DIAG_DUMP")) {
        const mapdump::Dump dd =
            mapdump::fromScanner(scanner, cfg, q.K, q.size, q.name, q.imu.gyro, q.imu.accel, [&](int jj, sfm::Pose* P) {
              const auto it = frameOf.find(jj);
              if (it == frameOf.end() || q.hasTruth.empty() || !q.hasTruth[it->second]) return false;
              *P = q.truth[it->second];
              return true;
            });
        std::printf("diag: map dump %s: %s\n", dp, mapdump::save(dp, dd) ? "written" : "NOT written");
      }
    }
    {
      if (seg.t0 < 0) seg.t0 = q.frameT[k];
      seg.tracking += st.state == sfm::State::Tracking;
      seg.coasting += st.state == sfm::State::Coasting;
      seg.lost += st.state == sfm::State::Lost;
      seg.metric += st.inertial == sfm::InertialState::Metric;
      seg.tracks += st.tracks;
      if (q.frameT[k] - seg.t0 >= 30 || j + 1 == idx.size()) {
        const int nf = (int)(seg.ms.size() + seg.kfMs.size());
        auto mean = [](const std::vector<double>& v) {
          double a = 0;
          for (double x : v) a += x;
          return v.empty() ? 0.0 : a / v.size();
        };
        std::vector<double> all = seg.ms;
        all.insert(all.end(), seg.kfMs.begin(), seg.kfMs.end());
        std::sort(all.begin(), all.end());
        const auto sn = scanner.snapshot();
        std::printf("segment t %6.1f-%6.1f: %d frames, ms mean %.1f p95 %.1f (keyframe frames %zu, mean %.1f max %.1f); "
                    "tracking %d coasting %d lost %d, Metric %d; tracks/frame %.0f; total kf %d, mapped %d, sparse %d, "
                    "dense %d; footprint %.0f MB (resident %.0f)\n",
                    seg.t0 - t0, q.frameT[k] - t0, nf, mean(all), all.empty() ? 0.0 : all[(size_t)(0.95 * (all.size() - 1))],
                    seg.kfMs.size(), mean(seg.kfMs), seg.kfMs.empty() ? 0.0 : *std::max_element(seg.kfMs.begin(), seg.kfMs.end()),
                    seg.tracking, seg.coasting, seg.lost, seg.metric, nf ? (double)seg.tracks / nf : 0.0, st.keyframes,
                    st.mapped, sn ? sn->numSparse : -1, sn ? sn->numDense : -1, footprintMb(), residentMb());
        if (std::getenv("SFM_REPLAY_MEMORY")) {
#ifdef __APPLE__
          malloc_statistics_t ms;
          malloc_zone_statistics(nullptr, &ms);
          std::printf("malloc: in use %.0f MB, held by the allocator %.0f MB\n", ms.size_in_use / 1048576.0,
                      ms.size_allocated / 1048576.0);
#endif
          std::printf("%s", scanner.memoryReport().c_str());
        }
        seg = Segment();
      }
    }
    lost += st.state == sfm::State::Lost;
    if (firstKf < 0 && st.keyframes >= 2) firstKf = (int)j;
    if (firstMetric < 0 && st.inertial == sfm::InertialState::Metric) firstMetric = (int)j;
    static const int every = std::getenv("SFM_REPLAY_EVERY") ? std::max(1, std::atoi(std::getenv("SFM_REPLAY_EVERY"))) : 100;
    // The inertial status line, once a second of video (what the phone's log prints).
    static double lastLine = -1e9;
    if (cfg.imu.enabled && (q.frameT[k] - lastLine >= 1.0 || j + 1 == idx.size())) {
      lastLine = q.frameT[k];
      std::printf("  t %6.2f %s\n", q.frameT[k] - t0, scanner.inertialSummary().c_str());
    }
    if (j % every == 0 || j + 1 == idx.size())
      std::printf("frame %5zu  t %7.2f  %-12s inertial %d  kf %3d  tracks %4d  mapped %4d\n", j,
                  q.frameT[k] - t0, scenario::stateName(st.state), (int)st.inertial, st.keyframes, st.tracks, st.mapped);
  }
  const auto fedAt = std::chrono::steady_clock::now();
  scanner.finish();
  scanner.waitIdle();
  {
    const auto now = std::chrono::steady_clock::now();
    std::printf("replay timing: frames fed in %.1f s (processFrame %.1f s, waiting for decoded frames %.1f s), "
                "finish and drain %.1f s\n",
                std::chrono::duration<double>(fedAt - wall0).count(), trackMs / 1e3, readWaitS,
                std::chrono::duration<double>(now - fedAt).count());
  }
  const auto snap = scanner.snapshot();
  const auto kfs = scanner.keyframePoses();
  // Map scale over time without picks: each keyframe's centre as the live pose put it at its own
  // frame (in the map as it was then) against its centre in the final map, over runs of 10
  // keyframes. The ratio of their spreads about their means is how much bigger the final map is
  // than the map was at that time, there; multiplied by the final map's scale against a tape it
  // gives that time's scale against the tape. Printed once Metric (live poses in metres).
  if (std::getenv("SFM_REPLAY_SCALETIME") && snap->metric) {
    std::printf("map scale over time (final map / live map at the time, 10-keyframe runs, step 5):\n");
    for (size_t a = 0; a + 10 <= kfs.size(); a += 5) {
      std::vector<cv::Vec3d> L, F;
      for (size_t b = a; b < a + 10; b++) {
        const auto it = liveAt.find(kfs[b].first);
        if (it == liveAt.end() || !it->second.second) continue;
        L.push_back(it->second.first);
        F.push_back(kfs[b].second.center());
      }
      if (L.size() < 6) continue;
      cv::Vec3d lm(0, 0, 0), fm(0, 0, 0);
      for (size_t i = 0; i < L.size(); i++) lm += L[i], fm += F[i];
      lm *= 1.0 / L.size();
      fm *= 1.0 / F.size();
      double sl = 0, sf = 0;
      for (size_t i = 0; i < L.size(); i++) sl += cv::norm(L[i] - lm, cv::NORM_L2SQR), sf += cv::norm(F[i] - fm, cv::NORM_L2SQR);
      std::printf("  kf %3zu-%3zu  t %6.2f-%6.2f  spread %.3f m  final/live %.4f\n", a, a + 9,
                  q.frameT[frameOf[kfs[a].first]] - t0, q.frameT[frameOf[kfs[a + 9].first]] - t0, std::sqrt(sf / F.size()),
                  sl > 0 ? std::sqrt(sf / sl) : 0.0);
    }
  }
  // SFM_DUMPMAP=PATH: the final map, keyframe states and raw IMU for mapstats / sfm_vitime.
  mapdump::dumpIfAsked(q.name, [&] {
    return mapdump::fromScanner(scanner, cfg, q.K, q.size, q.name, q.imu.gyro, q.imu.accel, [&](int j, sfm::Pose* P) {
      const auto it = frameOf.find(j);
      if (it == frameOf.end() || q.hasTruth.empty() || !q.hasTruth[it->second]) return false;
      *P = q.truth[it->second];
      return true;
    });
  });
  if (levelN[0] + levelN[1] + levelN[2] + levelN[3] > 0) {
    std::printf("live level by quarter of the frames, mean deg (up error of the map's level | of the window's gravity | "
                "between them), true up from %s:", q.hasTruth.empty()          ? "the gravity sensor"
                : !q.refUpCam.empty() ? "the gravity reference"
                                      : "ground truth");
    for (int qq = 0; qq < 4; qq++)
      if (levelN[qq])
        std::printf(" [%.2f | %.2f | %.2f]", levelErr[qq][0] / levelN[qq], levelErr[qq][1] / levelN[qq],
                    levelErr[qq][2] / levelN[qq]);
    std::printf("\n");
  }
  // Tracks against scene depth: map points binned by their depth in the first keyframe that
  // observes them (metres once Metric), with how many keyframes observe them; and keyframes
  // binned by the median depth of the points they observe, with how many they observe.
  {
    const auto mo = scanner.mapObservations();
    const double edges[6] = {0, 0.5, 1, 2, 4, 1e9};
    int np[5] = {}, nk[5] = {};
    double obs[5] = {}, pts[5] = {};
    std::vector<std::vector<double>> kfDepth(kfs.size());
    for (const auto& m : mo) {
      bool first = true;
      for (const auto& o : m.obs) {
        if (o.first < 0 || o.first >= (int)kfs.size()) continue;
        const sfm::Pose& P = kfs[o.first].second;
        const double z = (P.R * m.X + P.t)[2];
        if (z <= 0) continue;
        kfDepth[o.first].push_back(z);
        if (first) {
          for (int b = 0; b < 5; b++)
            if (z >= edges[b] && z < edges[b + 1]) {
              np[b]++;
              obs[b] += m.obs.size();
            }
          first = false;
        }
      }
    }
    for (auto& d : kfDepth) {
      if (d.empty()) continue;
      std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
      const double z = d[d.size() / 2];
      for (int b = 0; b < 5; b++)
        if (z >= edges[b] && z < edges[b + 1]) {
          nk[b]++;
          pts[b] += d.size();
        }
    }
    std::printf("tracks against depth (%s): bins <0.5 / 0.5-1 / 1-2 / 2-4 / >4:\n  points (first-seen depth)",
                snap->metric ? "metres" : "map units");
    for (int b = 0; b < 5; b++) std::printf(" %d", np[b]);
    std::printf(", keyframes observing each, mean");
    for (int b = 0; b < 5; b++) std::printf(" %.1f", np[b] ? obs[b] / np[b] : 0.0);
    std::printf("\n  keyframes (median depth)");
    for (int b = 0; b < 5; b++) std::printf(" %d", nk[b]);
    std::printf(", map points observed per keyframe, mean");
    for (int b = 0; b < 5; b++) std::printf(" %.0f", nk[b] ? pts[b] / nk[b] : 0.0);
    std::printf("\n");
  }
  // SFM_REPLAY_REVISIT=1: places seen twice. Keyframe pairs at least 20 s apart whose cameras
  // the map puts within 0.5 m and 25 deg of each other; for each, ORB matches between the two
  // images give the relative rotation and the epipolar geometry independently of the map, and
  // the map's relative pose is scored against them: rotation difference, angle between the
  // translation directions, and the matches' epipolar distance under the map's pose (pixels; a
  // consistent map leaves about the matching noise). A map that drifted between the passes lands
  // the second visit away from the first: large values here.
  if (std::getenv("SFM_REPLAY_REVISIT") && kfs.size() > 2) {
    struct Pair { int a, b; double d; };
    std::vector<Pair> pairs;
    for (size_t a = 0; a < kfs.size(); a++) {
      int best = -1;
      double bd = 1e9;
      const double ta = q.frameT[frameOf[kfs[a].first]];
      for (size_t b = a + 1; b < kfs.size(); b++) {
        if (q.frameT[frameOf[kfs[b].first]] - ta < 20) continue;
        const sfm::Pose &A = kfs[a].second, &B = kfs[b].second;
        const double d = cv::norm(A.center() - B.center());
        const cv::Vec3d za(A.R(2, 0), A.R(2, 1), A.R(2, 2)), zb(B.R(2, 0), B.R(2, 1), B.R(2, 2));
        const double ang = std::acos(std::max(-1.0, std::min(1.0, za.dot(zb)))) * 180 / CV_PI;
        if (d < 0.5 && ang < 25 && d < bd) {  // metres once Metric
          bd = d;
          best = (int)b;
        }
      }
      if (best >= 0) pairs.push_back({(int)a, best, bd});
    }
    // Spread over the run: at most one pair per 10 keyframes of A.
    std::vector<Pair> pick;
    for (const Pair& p : pairs)
      if (pick.empty() || p.a - pick.back().a >= 10) pick.push_back(p);
    std::printf("revisits: %zu keyframe pairs >= 20 s apart within 0.5 m and 25 deg (%zu examined)\n", pairs.size(),
                pick.size());
    const cv::Matx33d Km(q.K.fx, 0, q.K.cx, 0, q.K.fy, q.K.cy, 0, 0, 1);
    const cv::Mat D(1, 5, CV_64F, q.distortion);
    const bool undist = q.distortion[0] != 0 || q.distortion[1] != 0 || q.distortion[4] != 0;
    auto gray = [&](int kf) {
      cv::Mat g, u;
      cv::cvtColor(q.load(frameOf[kfs[kf].first]), g, cv::COLOR_BGR2GRAY);
      if (!undist) return g;
      cv::undistort(g, u, Km, D, Km);
      return u;
    };
    cv::Ptr<cv::ORB> orb = cv::ORB::create(2000);
    cv::BFMatcher bf(cv::NORM_HAMMING);
    for (const Pair& p : pick) {
      const cv::Mat ga = gray(p.a), gb = gray(p.b);
      std::vector<cv::KeyPoint> ka, kb;
      cv::Mat da, db;
      orb->detectAndCompute(ga, cv::noArray(), ka, da);
      orb->detectAndCompute(gb, cv::noArray(), kb, db);
      if (da.empty() || db.empty()) continue;
      std::vector<std::vector<cv::DMatch>> mm;
      bf.knnMatch(da, db, mm, 2);
      std::vector<cv::Point2f> pa, pb;
      for (const auto& m : mm)
        if (m.size() == 2 && m[0].distance < 0.75 * m[1].distance) {
          pa.push_back(ka[m[0].queryIdx].pt);
          pb.push_back(kb[m[0].trainIdx].pt);
        }
      const double ta = q.frameT[frameOf[kfs[p.a].first]] - t0, tb = q.frameT[frameOf[kfs[p.b].first]] - t0;
      if (pa.size() < 30) {
        std::printf("  kf %d (t %.0f) - kf %d (t %.0f), %.2f apart: %zu matches, too few\n", p.a, ta, p.b, tb, p.d,
                    pa.size());
        continue;
      }
      cv::Mat inl;
      const cv::Mat E = cv::findEssentialMat(pa, pb, Km, cv::RANSAC, 0.999, 1.0, inl);
      if (E.empty() || E.rows != 3) continue;
      cv::Mat Rm, tm;
      const int ninl = cv::recoverPose(E, pa, pb, Km, Rm, tm, inl);
      // Map's relative pose, A's camera to B's: x_b = R x_a + t.
      const sfm::Pose &A = kfs[p.a].second, &B = kfs[p.b].second;
      const cv::Matx33d Rab = B.R * A.R.t();
      const cv::Vec3d tab = B.t - Rab * A.t;
      const cv::Matx33d Ri(Rm);
      const cv::Matx33d dR = Ri.t() * Rab;
      const double rotDeg = std::acos(std::max(-1.0, std::min(1.0, (cv::trace(dR) - 1) / 2))) * 180 / CV_PI;
      const cv::Vec3d ti(tm);
      const double tDeg = cv::norm(tab) > 1e-9
                              ? std::acos(std::max(-1.0, std::min(1.0, ti.dot(tab) / cv::norm(tab)))) * 180 / CV_PI
                              : -1;
      // Epipolar distance of the inliers under the map's pose.
      const cv::Matx33d tx(0, -tab[2], tab[1], tab[2], 0, -tab[0], -tab[1], tab[0], 0);
      const cv::Matx33d F = Km.inv().t() * (tx * Rab) * Km.inv();
      std::vector<double> ed;
      for (size_t i = 0; i < pa.size(); i++) {
        if (!inl.at<uchar>((int)i)) continue;
        const cv::Vec3d xa(pa[i].x, pa[i].y, 1), xb(pb[i].x, pb[i].y, 1);
        const cv::Vec3d l = F * xa;
        ed.push_back(std::abs(xb.dot(l)) / std::hypot(l[0], l[1]));
      }
      std::sort(ed.begin(), ed.end());
      std::printf("  kf %d (t %.0f) - kf %d (t %.0f), cameras %.2f %s apart: %d inliers of %zu; map vs images: "
                  "rotation %.2f deg, translation direction %.1f deg, epipolar distance median %.1f px, p90 %.1f\n",
                  p.a, ta, p.b, tb, p.d, snap->metric ? "m" : "units", ninl, pa.size(), rotDeg, tDeg,
                  ed.empty() ? -1.0 : ed[ed.size() / 2], ed.empty() ? -1.0 : ed[(size_t)(0.9 * (ed.size() - 1))]);
    }
  }
  if (replayHooks().atEnd) replayHooks().atEnd(scanner, frameOf);  // measure.cpp
  // SFM_CALBA=1: visual-only self-calibration of the focal length (and k1) on the final map.
  if (std::getenv("SFM_CALBA")) calba::report(q.K, scanner, q.name);
  // SFM_REPLAY_PLANECHECK="A B x0,y0,x1,y1 [A B box ...]": a pick-free rigidity test between
  // keyframes A and B (indices among the keyframes). The map's own sparse points seen inside the
  // box in A fix a plane; the homography that plane induces between A and B (from the final
  // map's poses) warps A's image onto B's, and local image shifts that remain, measured by phase
  // correlation in patches, are where the map's geometry disagrees with the images: a map that
  // drifted in scale or position between the two views leaves shifts of many pixels, a
  // consistent one under a pixel or two.
  if (const char* e = std::getenv("SFM_REPLAY_PLANECHECK")) {
    std::stringstream es(e);
    int ka, kb;
    std::string box;
    while (es >> ka >> kb >> box) {
      double b[4];
      if (std::sscanf(box.c_str(), "%lf,%lf,%lf,%lf", &b[0], &b[1], &b[2], &b[3]) != 4) break;
      if (ka < 0 || kb < 0 || ka >= (int)kfs.size() || kb >= (int)kfs.size()) continue;
      const sfm::Pose &PA = kfs[ka].second, &PB = kfs[kb].second;
      const int fa = frameOf.at(kfs[ka].first), fb = frameOf.at(kfs[kb].first);
      const cv::Matx33d Km = q.K.K();
      std::vector<cv::Vec3d> sel;  // in A's camera frame
      for (int i = 0; i < snap->numSparse; i++) {
        const sfm::Vertex& v = (*snap->points)[i];
        const cv::Vec3d Xc = PA.apply(cv::Vec3d(v.x, v.y, v.z));
        if (Xc[2] <= 0.01) continue;
        const double u = q.K.fx * Xc[0] / Xc[2] + q.K.cx, w = q.K.fy * Xc[1] / Xc[2] + q.K.cy;
        if (u >= b[0] && u <= b[2] && w >= b[1] && w <= b[3]) sel.push_back(Xc);
      }
      if (sel.size() < 20) {
        std::printf("planecheck kf %d-%d: only %zu points in the box\n", ka, kb, sel.size());
        continue;
      }
      // Plane n.X = d in A's frame: least squares, then twice more on the 70% nearest.
      cv::Vec3d n, m;
      double d = 0, spread = 0;
      std::vector<cv::Vec3d> S = sel;
      for (int it = 0; it < 3; it++) {
        cv::Mat M((int)S.size(), 3, CV_64F);
        for (size_t i = 0; i < S.size(); i++)
          for (int a = 0; a < 3; a++) M.at<double>((int)i, a) = S[i][a];
        cv::PCA pca(M, cv::Mat(), cv::PCA::DATA_AS_ROW);
        m = cv::Vec3d(pca.mean.at<double>(0), pca.mean.at<double>(1), pca.mean.at<double>(2));
        n = cv::Vec3d(pca.eigenvectors.at<double>(2, 0), pca.eigenvectors.at<double>(2, 1), pca.eigenvectors.at<double>(2, 2));
        d = n.dot(m);
        std::vector<double> r;
        for (const auto& X : S) r.push_back(std::abs(n.dot(X) - d));
        std::vector<double> rs = r;
        std::sort(rs.begin(), rs.end());
        spread = rs[rs.size() / 2];
        const double cut = rs[(size_t)(0.7 * (rs.size() - 1))];
        std::vector<cv::Vec3d> S2;
        for (size_t i = 0; i < S.size(); i++)
          if (r[i] <= cut) S2.push_back(S[i]);
        if (S2.size() >= 20) S = S2;
      }
      // x_B = R x_A + t for points of the plane: H = K (R + t n^T / d) K^-1.
      const cv::Matx33d R = PB.R * PA.R.t();
      const cv::Vec3d t = PB.t - R * PA.t;
      const cv::Matx33d H = Km * (R + cv::Matx33d(t[0] * n[0], t[0] * n[1], t[0] * n[2], t[1] * n[0], t[1] * n[1],
                                                  t[1] * n[2], t[2] * n[0], t[2] * n[1], t[2] * n[2]) *
                                          (1.0 / d)) *
                            Km.inv();
      cv::Mat ga, gb, wa;
      cv::cvtColor(q.load(fa), ga, cv::COLOR_BGR2GRAY);
      cv::cvtColor(q.load(fb), gb, cv::COLOR_BGR2GRAY);
      cv::warpPerspective(ga, wa, cv::Mat(H), gb.size());
      // The box's corners in B, then patches on a grid inside them.
      std::vector<cv::Point2f> c4 = {{(float)b[0], (float)b[1]}, {(float)b[2], (float)b[1]}, {(float)b[2], (float)b[3]},
                                     {(float)b[0], (float)b[3]}}, cb;
      cv::perspectiveTransform(c4, cb, cv::Mat(H));
      const cv::Rect rb = cv::boundingRect(cb) & cv::Rect(0, 0, gb.cols, gb.rows);
      const int P = 48;
      std::vector<double> sh;
      std::string grid;
      for (int y = rb.y; y + P <= rb.y + rb.height; y += P)
        for (int x = rb.x; x + P <= rb.x + rb.width; x += P) {
          if (cv::pointPolygonTest(cb, cv::Point2f(x + P / 2.f, y + P / 2.f), false) < 0) continue;
          cv::Mat pa, pb;
          wa(cv::Rect(x, y, P, P)).convertTo(pa, CV_32F);
          gb(cv::Rect(x, y, P, P)).convertTo(pb, CV_32F);
          if (cv::countNonZero(pa) < P * P * 0.9) continue;  // off A's image
          double resp = 0;
          const cv::Point2d s = cv::phaseCorrelate(pa, pb, cv::noArray(), &resp);
          if (resp < 0.1) continue;
          sh.push_back(std::hypot(s.x, s.y));
          char buf[48];
          std::snprintf(buf, sizeof buf, " (%d,%d):%+.1f,%+.1f", x + P / 2, y + P / 2, s.x, s.y);
          grid += buf;
        }
      // Top-down view of the plane at 1 mm per pixel around the box's centre, from A's image
      // (metric maps only): what the map says the plane looks like at true size, for checking an
      // object of known size on it without picking points. SFM_REPLAY_PLANEVIEW=PREFIX writes
      // PREFIX_kfA.png. (173318's mat measured this way, corner apex to apex in kf 2, 13 and 21:
      // 202-207 x 162-172 mm against about 213 x 175 for the taped 219 x 181 with its rounded
      // corners; 173213's kf 22: 212 mm on the long edge.)
      if (std::getenv("SFM_REPLAY_PLANEVIEW") && snap->metric) {
        const cv::Vec3d nz = n * (n[2] < 0 ? 1.0 : -1.0);  // towards the camera
        cv::Vec3d ex = cv::Vec3d(1, 0, 0) - nz * nz[0];
        ex *= 1.0 / cv::norm(ex);
        const cv::Vec3d ey = nz.cross(ex);
        const double uc = 0.5 * (b[0] + b[2]), vc = 0.5 * (b[1] + b[3]);
        cv::Vec3d ray((uc - q.K.cx) / q.K.fx, (vc - q.K.cy) / q.K.fy, 1.0);
        const cv::Vec3d C0 = ray * (d / n.dot(ray));
        const int Wpx = 400;
        cv::Mat mapx(Wpx, Wpx, CV_32F), mapy(Wpx, Wpx, CV_32F), top;
        for (int r = 0; r < Wpx; r++)
          for (int c = 0; c < Wpx; c++) {
            const cv::Vec3d X = C0 + ex * ((c - Wpx / 2) * 0.001) + ey * ((r - Wpx / 2) * 0.001);
            mapx.at<float>(r, c) = (float)(q.K.fx * X[0] / X[2] + q.K.cx);
            mapy.at<float>(r, c) = (float)(q.K.fy * X[1] / X[2] + q.K.cy);
          }
        cv::remap(q.load(fa), top, mapx, mapy, cv::INTER_LINEAR);
        {
          // The darkest large blob (a black mat on a wooden desk): its minimum-area rectangle, in
          // millimetres of the map.
          cv::Mat g, bw;
          cv::cvtColor(top, g, cv::COLOR_BGR2GRAY);
          cv::Mat valid = g > 0;
          cv::threshold(g, bw, 0, 255, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
          bw &= valid;
          cv::morphologyEx(bw, bw, cv::MORPH_CLOSE, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(25, 25)));
          std::vector<std::vector<cv::Point>> cs;
          cv::findContours(bw, cs, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
          size_t best = 0;
          for (size_t i = 1; i < cs.size(); i++)
            if (cv::contourArea(cs[i]) > cv::contourArea(cs[best])) best = i;
          if (!cs.empty()) {
            const cv::RotatedRect rr = cv::minAreaRect(cs[best]);
            std::printf("planeview kf %d: darkest blob %.0f x %.0f mm (area %.0f cm2, rectangle fill %.2f)\n", ka,
                        std::max(rr.size.width, rr.size.height), std::min(rr.size.width, rr.size.height),
                        cv::contourArea(cs[best]) / 100, cv::contourArea(cs[best]) / std::max(1.f, rr.size.area()));
            cv::Point2f v[4];
            rr.points(v);
            for (int i = 0; i < 4; i++) cv::line(top, v[i], v[(i + 1) % 4], cv::Scalar(255, 0, 255), 1);
          }
        }
        for (int g = 0; g <= Wpx; g += 50) {  // 5 cm grid
          cv::line(top, cv::Point(g, 0), cv::Point(g, Wpx), cv::Scalar(0, 255, 255), 1);
          cv::line(top, cv::Point(0, g), cv::Point(Wpx, g), cv::Scalar(0, 255, 255), 1);
        }
        const std::string path = std::string(std::getenv("SFM_REPLAY_PLANEVIEW")) + "_kf" + std::to_string(ka) + ".png";
        cv::imwrite(path, top);
        std::printf("planeview: %s (1 mm per pixel, 5 cm grid)\n", path.c_str());
      }
      std::sort(sh.begin(), sh.end());
      const double depthB = (R * m + t)[2];
      std::printf("planecheck kf %d (frame %d) -> kf %d (frame %d): plane from %zu points (median off-plane %.1f mm), "
                  "depth %.3f in B; %zu patches, residual shift median %.1f px, p90 %.1f px (%.1f mm at that depth)\n  %s\n",
                  ka, fa, kb, fb, sel.size(), 1000 * spread, depthB, sh.size(), sh.empty() ? -1.0 : sh[sh.size() / 2],
                  sh.empty() ? -1.0 : sh[(size_t)(0.9 * (sh.size() - 1))],
                  sh.empty() ? -1.0 : 1000 * sh[sh.size() / 2] * depthB / q.K.fx, grid.c_str());
    }
  }
  std::printf("\nkeyframes %zu, sparse %d, dense %d, lost frames %d of %zu; tracking %.1f ms/frame, run %.0f s\n",
              kfs.size(), snap->numSparse, snap->numDense, lost, idx.size(), trackMs / idx.size(),
              std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count());
  std::printf("%s", scanner.viewerFeedSummary().c_str());
  auto pct = [](std::vector<double> v, const char* what) {
    if (v.empty()) return;
    std::sort(v.begin(), v.end());
    auto at = [&](double q) { return v[std::min(v.size() - 1, (size_t)(q * v.size()))]; };
    std::printf("  %s: %zu, ms p50 %.1f p90 %.1f p99 %.1f max %.1f\n", what, v.size(), at(0.5), at(0.9), at(0.99), v.back());
  };
  std::printf("processFrame times%s:\n", realtime ? " (fed in real time)" : "");
  pct(frameMs, "other frames");
  pct(kfFrameMs, "keyframe frames");
  if (firstKf >= 0) std::printf("map started at frame %d (%.2f s)\n", firstKf, q.frameT[idx[firstKf]] - t0);
  if (cfg.imu.enabled) {
    const sfm::Status st = scanner.status();
    const char* names[] = {"Off", "Aligning", "Metric"};
    std::printf("inertial: %s at the end, snapshot %s", names[(int)st.inertial], snap->metric ? "metric" : "not metric");
    if (firstMetric >= 0) std::printf(", Metric from frame %d (%.2f s)", firstMetric, q.frameT[idx[firstMetric]] - t0);
    std::printf("\n");
  }
  if (kfs.size() < 3) {
    std::printf("FAIL: reconstruction did not start\n");
    return 1;
  }
  std::vector<std::pair<double, sfm::Pose>> kfTimed;
  std::vector<cv::Vec3d> centers;
  for (const auto& kf : kfs) {
    kfTimed.emplace_back(q.frameT[frameOf[kf.first]], kf.second);
    centers.push_back(kf.second.center());
  }

  // Self-consistency without ground truth.
  std::printf("-- self-consistency\n");
  if (!q.imu.gyro.empty()) {
    const eval::RotCheck rc = eval::gyroVsVisual(kfTimed, q.imu.gyro, q.R_cam_imu, q.td);
    std::printf("gyro vs visual rotation between keyframes: %d pairs of ~%.1f deg; median error %.3f deg, with the "
                "fitted gyro bias (%.4f %.4f %.4f) rad/s removed %.3f deg (p90 %.3f)\n",
                rc.pairs, rc.meanRotDeg, rc.rawMedianDeg, rc.gyroBias[0], rc.gyroBias[1], rc.gyroBias[2], rc.medianDeg,
                rc.p90Deg);
    std::printf("  time offset that fits best: %+.1f ms (median %.3f deg) vs the %+.1f ms given\n", 1e3 * rc.bestTd,
                rc.bestTdDeg, 1e3 * q.td);
    if (rc.extrinsicDeg >= 0)
      std::printf("  R_cam_imu fitted from the rotations is %.2f deg from the given one%s\n", rc.extrinsicDeg,
                  rc.extrinsicWeak ? " (weak: little rotation about a second axis)" : "");
  }
  const cv::Vec3d upModel(snap->up[0], snap->up[1], snap->up[2]);
  if (!q.gravity.empty() && (snap->metric || o.feedUp)) {
    std::vector<sfm::Pose> ps;
    std::vector<cv::Vec3d> ups;
    for (const auto& kt : kfTimed) {
      cv::Vec3d up;
      if (!gravityUp(kt.first, up)) continue;
      ps.push_back(kt.second);
      ups.push_back(up);
    }
    std::printf("model up vs gravity.csv seen from each keyframe: mean %.2f deg over %zu keyframes\n",
                eval::upErrorDeg(upModel, ps, ups), ps.size());
  }
  {
    std::vector<double> d;
    const cv::Vec3d c(snap->center[0], snap->center[1], snap->center[2]);
    double path = 0;
    for (size_t i = 0; i < centers.size(); i++) {
      d.push_back(cv::norm(centers[i] - c));
      if (i) path += cv::norm(centers[i] - centers[i - 1]);
    }
    std::printf("camera to model centre: median %.3f, keyframe path length %.3f %s\n", eval::pct(d, 0.5), path,
                snap->metric ? "m (a hand-held scan is usually 0.3-2 m away)" : "units (arbitrary scale)");
  }

  // Against ground truth, when there is some.
  if (!q.hasTruth.empty()) {
    std::vector<cv::Vec3d> est, gt, upCam, upCamOrig;
    std::vector<sfm::Pose> estPoses;
    bool refUp = !q.refUpCam.empty();
    for (const auto& kf : kfs) {
      const int k = frameOf[kf.first];
      if (!q.hasTruth[k]) continue;
      est.push_back(kf.second.center());
      gt.push_back(q.truth[k].center());
      estPoses.push_back(kf.second);
      upCamOrig.push_back(q.truth[k].R * cv::Vec3d(0, 0, 1));
      refUp = refUp && cv::norm(q.refUpCam[k]) > 0;
      upCam.push_back(refUp ? q.refUpCam[k] : upCamOrig.back());
    }
    if (!refUp) upCam = upCamOrig;  // the reference does not cover every keyframe: EuRoC's own
    std::printf("-- against ground truth (%zu keyframes with truth)\n", est.size());
    if (est.size() >= 3) {
      const eval::Similarity S = eval::align(est, gt, true);
      std::vector<double> e;
      for (size_t i = 0; i < est.size(); i++) e.push_back(cv::norm(S.apply(est[i]) - gt[i]));
      double extent = 0;
      for (const cv::Vec3d& g : gt) extent = std::max(extent, cv::norm(g - gt.front()));
      std::printf("after similarity alignment (scale %.4g m per model unit): trajectory RMSE %.1f mm, median %.1f, "
                  "max %.1f (path spans %.2f m)\n",
                  S.s, 1000 * eval::rms(e), 1000 * eval::pct(e, 0.5), 1000 * eval::pct(e, 1.0), extent);
      if (snap->metric) {
        const eval::MetricEval me = eval::evalMetric(est, gt, estPoses, upModel, upCam);
        std::printf("metric: scale error %+.2f%%, gravity error %.2f deg, rigid-only trajectory RMSE %.1f mm, max %.1f\n",
                    me.scaleErrPct, me.gravDeg, me.ateRmseMm, me.ateMaxMm);
        if (refUp)
          std::printf("  gravity error is against %s (EuRoC's own orientation gives %.2f deg); scale and ATE against "
                      "EuRoC's positions\n",
                      q.refName.c_str(), eval::evalMetric(est, gt, estPoses, upModel, upCamOrig).gravDeg);
        if (q.hasRefBa || q.hasTruthBa) {
          const std::vector<sfm::Scanner::KeyframeState> st = scanner.keyframeStates();
          int last = -1, n = 0;
          cv::Vec3d mean(0, 0, 0);
          for (int i = 0; i < (int)st.size(); i++)
            if (st[i].hasState) {
              last = i;
              mean += st[i].ba;
              n++;
            }
          if (last >= 0) {
            const cv::Vec3d ba = st[last].ba, ref = q.hasRefBa ? q.refBa : q.truthBa;
            mean *= 1.0 / n;
            std::printf("accelerometer bias (body axes), reference %s (%.3f %.3f %.3f) m/s^2: mean over %d keyframes "
                        "(%.3f %.3f %.3f), error (%+.3f %+.3f %+.3f); last keyframe (%.3f %.3f %.3f), error (%+.3f %+.3f "
                        "%+.3f)",
                        q.hasRefBa ? "(recomputed)" : "(EuRoC)", ref[0], ref[1], ref[2], n, mean[0], mean[1], mean[2],
                        mean[0] - ref[0], mean[1] - ref[1], mean[2] - ref[2], ba[0], ba[1], ba[2], ba[0] - ref[0],
                        ba[1] - ref[1], ba[2] - ref[2]);
            if (q.hasRefBa && q.hasTruthBa)
              std::printf("; EuRoC's own b_a (%.3f %.3f %.3f)", q.truthBa[0], q.truthBa[1], q.truthBa[2]);
            std::printf("\n");
          }
        }
        // The same per quarter of the keyframes: an error that grows along the path is drift of
        // the map, one that is there from the start came from the alignment.
        std::printf("  by quarter of the keyframes (scale error from each quarter's own similarity fit, gravity error):");
        const size_t nq = est.size() / 4;
        for (size_t qa = 0; nq >= 3 && qa < 4; qa++) {
          const size_t a = qa * nq, b = qa == 3 ? est.size() : a + nq;
          const std::vector<cv::Vec3d> e1(est.begin() + a, est.begin() + b), g1(gt.begin() + a, gt.begin() + b),
              u1(upCam.begin() + a, upCam.begin() + b);
          const std::vector<sfm::Pose> p1(estPoses.begin() + a, estPoses.begin() + b);
          const eval::MetricEval mq = eval::evalMetric(e1, g1, p1, upModel, u1);
          std::printf(" [%+.1f%% %.2f deg]", mq.scaleErrPct, mq.gravDeg);
        }
        std::printf("\n");
        if (diagKf >= 0) {
          // Truth-matched lists for a set of keyframe poses, keyframes 0..last only.
          auto matched = [&](const std::vector<std::pair<int, sfm::Pose>>& ps, int last, std::vector<cv::Vec3d>& E,
                             std::vector<cv::Vec3d>& G, std::vector<sfm::Pose>& P, std::vector<cv::Vec3d>& U) {
            for (int i = 0; i < (int)ps.size() && i <= last; i++) {
              const int k = frameOf[ps[i].first];
              if (!q.hasTruth[k]) continue;
              E.push_back(ps[i].second.center());
              G.push_back(q.truth[k].center());
              P.push_back(ps[i].second);
              U.push_back(refUp ? q.refUpCam[k] : q.truth[k].R * cv::Vec3d(0, 0, 1));
            }
          };
          if (!diagPoses.empty()) {
            std::vector<cv::Vec3d> E, G, U, E2, G2, U2;
            std::vector<sfm::Pose> P, P2;
            matched(diagPoses, diagKf, E, G, P, U);
            matched(kfs, diagKf, E2, G2, P2, U2);
            const eval::MetricEval a = eval::evalMetric(E, G, P, diagUp, U), b = eval::evalMetric(E2, G2, P2, upModel, U2);
            std::printf("diag: keyframes 0-%d (%zu with truth), aligned on those alone: map at kf %d: scale error %+.2f%%, "
                        "gravity error %.2f deg, rigid RMSE %.1f mm; final map: %+.2f%%, %.2f deg, %.1f mm\n",
                        diagKf, E.size(), diagKf, a.scaleErrPct, a.gravDeg, a.ateRmseMm, b.scaleErrPct, b.gravDeg, b.ateRmseMm);
          }
          // Bootstrap over keyframes (200 resamples with replacement, within each quarter).
          cv::RNG rng(12345);
          std::printf("diag: bootstrap SE over keyframes (200 resamples): whole");
          for (int qa = -1; qa < 4; qa++) {
            const size_t nq4 = est.size() / 4;
            const size_t a = qa < 0 ? 0 : qa * nq4, b = qa < 0 || qa == 3 ? est.size() : a + nq4;
            if (b - a < 3) continue;
            std::vector<double> sc, gr;
            for (int r = 0; r < 200; r++) {
              std::vector<cv::Vec3d> e1, g1, u1;
              std::vector<sfm::Pose> p1;
              for (size_t i = a; i < b; i++) {
                const size_t m = a + (size_t)rng.uniform(0, (int)(b - a));
                e1.push_back(est[m]);
                g1.push_back(gt[m]);
                u1.push_back(upCam[m]);
                p1.push_back(estPoses[m]);
              }
              const eval::MetricEval mq = eval::evalMetric(e1, g1, p1, upModel, u1);
              sc.push_back(mq.scaleErrPct);
              gr.push_back(mq.gravDeg);
            }
            auto sd = [](const std::vector<double>& v) {
              double m = 0, s2 = 0;
              for (double x : v) m += x;
              m /= v.size();
              for (double x : v) s2 += (x - m) * (x - m);
              return std::sqrt(s2 / (v.size() - 1));
            };
            std::printf("%s [scale %.2f pts, gravity %.3f deg]", qa < 0 ? "" : qa == 0 ? "; quarters" : "", sd(sc), sd(gr));
          }
          std::printf("\n");
        }
      }
    }
  }

  if (!o.out.empty()) {
    std::system(("mkdir -p '" + o.out + "'").c_str());
    scanner.savePly(o.out + "/cloud.ply");
    if (const auto snap = scanner.snapshot(); snap->mesh) {  // the opaque triangles: x y z r g b per corner
      FILE* f = std::fopen((o.out + "/mesh.txt").c_str(), "w");
      for (const sfm::MeshVertex& v : *snap->mesh)
        std::fprintf(f, "%.5f %.5f %.5f %d %d %d %.6f %.6f %.6f %.0f\n", v.x, v.y, v.z, v.r, v.g, v.b, v.u, v.v, v.w, v.photo);
      for (size_t i = 0; i < snap->photos.size(); i++)  // the images (u/w, v/w) refer to, by the last column
        if (snap->photos[i].jpeg)
          if (FILE* p = std::fopen((o.out + cv::format("/photo%02zu.jpg", i)).c_str(), "wb")) {
            std::fwrite(snap->photos[i].jpeg->data(), 1, snap->photos[i].jpeg->size(), p);
            std::fclose(p);
          }
      std::fclose(f);
      std::printf("surface: %zu opaque triangles\n", snap->mesh->size() / 3);
    }
    eval::writeTum(o.out + "/trajectory.txt", kfTimed);
    eval::orthoViews(*snap, centers, o.out + "/view");
    std::printf("wrote %s/cloud.ply, trajectory.txt (TUM, keyframes), view_top.png, view_side.png\n", o.out.c_str());
  }
  return 0;
}

bool parseCommon(int argc, char** argv, int i, ReplayOptions& o, bool* rawAxes) {
  for (; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&] { return i + 1 < argc ? argv[++i] : (char*)""; };
    if (a == "--out") o.out = next();
    else if (a == "--no-imu") o.imu = false;
    else if (a == "--feed-up") o.feedUp = true;
    else if (a == "--no-dense") o.dense = false;
    else if (a == "--start") o.start = std::atof(next());
    else if (a == "--duration") o.duration = std::atof(next());
    else if (a == "--td") {
      o.tdSet = true;
      o.td = std::atof(next());
    } else if (a == "--raw-axes" && rawAxes) *rawAxes = true;
    else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return false;
    }
  }
  return true;
}

// Numbers inside the [...] following `key:` in a EuRoC sensor.yaml.
std::vector<double> yamlList(const std::string& text, const std::string& key) {
  std::vector<double> v;
  size_t p = text.find(key + ":");
  if (p == std::string::npos) return v;
  if (key == "T_BS") p = text.find("data:", p);
  const size_t a = text.find('[', p), b = text.find(']', a);
  if (a == std::string::npos || b == std::string::npos) return v;
  for (const std::string& x : split(text.substr(a + 1, b - a - 1), ',')) {
    const std::string t = trim(x);
    if (!t.empty()) v.push_back(std::atof(t.c_str()));
  }
  return v;
}

double yamlScalar(const std::string& text, const std::string& key, double def) {
  const size_t p = text.find(key + ":");
  return p == std::string::npos ? def : std::atof(text.c_str() + p + key.size() + 1);
}

std::string slurp(const std::string& path) {
  std::ifstream f(path);
  return std::string(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

}  // namespace

bool loadPhone(const std::string& dir, Sequence& q) {
  q.name = dir;
  // calib.txt
  std::ifstream cf(dir + "/calib.txt");
  if (!cf) {
    std::fprintf(stderr, "%s/calib.txt missing\n", dir.c_str());
    return false;
  }
  std::map<std::string, std::vector<double>> cal;
  std::string device, tsSource, intrinsicsSourceKey;
  for (std::string line; std::getline(cf, line);) {
    std::stringstream ls(trim(line));
    std::string key;
    if (!(ls >> key) || key[0] == '#') continue;
    if (key == "timestamp_source") {
      ls >> tsSource;
      continue;
    }
    if (key == "frame_geometry" || key == "distortion_correction_mode" || key == "intrinsics_source") {
      std::string v;
      ls >> v;
      if (key == "frame_geometry") q.frameGeometry = v;
      if (key == "intrinsics_source") intrinsicsSourceKey = v;
      std::printf("calib.txt: %s %s\n", key.c_str(), v.c_str());
      continue;
    }
    if (key == "device") {
      std::getline(ls, device);
      device = trim(device);
      continue;
    }
    for (double x; ls >> x;) cal[key].push_back(x);
  }
  for (const char* k : {"width", "height", "fx", "fy", "cx", "cy"})
    if (cal[k].size() != 1) {
      std::fprintf(stderr, "calib.txt: '%s' missing or malformed\n", k);
      return false;
    }
  q.size = cv::Size((int)cal["width"][0], (int)cal["height"][0]);
  q.K.fx = cal["fx"][0];
  q.K.fy = cal["fy"][0];
  q.K.cx = cal["cx"][0];
  q.K.cy = cal["cy"][0];
  // Intrinsics, in order of preference:
  //  1. calib.txt written from the per-frame calibration (intrinsics_source per_frame_calibration):
  //     used as written, with its distortion_opencv for raw frames.
  //  2. frame_meta.csv's per-frame LENS_INTRINSIC_CALIBRATION / LENS_DISTORTION columns: the
  //     median over the first 5 frames with the lens at rest (as the app does), mapped to the stream.
  //  3. phone2 recordings, which predate those columns: fx extrapolated from the static value with
  //     the focus slope the phone reports (below), labelled as such.
  //  4. camera_info.txt's static calibration (the Pixel's is not the one that applies at our
  //     focus distances: per-frame fx is 5% longer at 1.75 dpt), else calib.txt as written.
  // SFM_NOMINAL_INTRINSICS=1 keeps calib.txt's values. Calibrations are in pre-correction
  // active-array pixels; the stream is that array scaled to the frame width and cropped centrally
  // to the frame's aspect.
  std::ifstream ci(dir + "/camera_info.txt");
  std::map<std::string, std::vector<double>> info;
  for (std::string line; ci && std::getline(ci, line);) {
    std::stringstream ls(trim(line));
    std::string key;
    if (!(ls >> key) || key[0] == '#') continue;
    for (double x; ls >> x;) info[key].push_back(x);
  }
  if (!info["focal_lengths_mm"].empty()) q.focalLengthMm = info["focal_lengths_mm"][0];
  const std::vector<double> pre = info["pre_correction_active_array"], lic = info["lens_intrinsic_calibration"];
  auto toStream = [&](double fx, double fy, double cx, double cy) {
    const double W = pre[2] - pre[0], H = pre[3] - pre[1];
    const double sc = q.size.width / W;
    const double cropY = 0.5 * (H - q.size.height / sc);  // rows cut off at the top
    sfm::Intrinsics K;
    K.fx = fx * sc;
    K.fy = fy * sc;
    // Android's calibration coordinates have their origin at the top-left corner of the array
    // (pixel (x, y)'s centre is at x + 0.5, y + 0.5: LENS_INTRINSIC_CALIBRATION's documentation),
    // ours at the centre of the top-left pixel: scale corner to corner, then subtract 0.5. The app
    // maps them the same way (MainActivity), so replay and live scans get identical K.
    K.cx = (cx - pre[0]) * sc - 0.5;
    K.cy = (cy - pre[1] - cropY) * sc - 0.5;
    return K;
  };
  // frame_meta.csv: focus distance, lens state and (newer recordings) the per-frame calibration.
  std::vector<double> focusAll, skewAll;
  std::vector<std::vector<double>> perFrame[2];  // [0] lens moving, [1] at rest: fx fy cx cy k1 k2 k3 p1 p2
  {
    std::ifstream fm(dir + "/frame_meta.csv");
    std::string line;
    std::map<std::string, int> col;
    if (fm && std::getline(fm, line)) {
      std::stringstream hs(line);
      std::string h;
      for (int c = 0; std::getline(hs, h, ','); c++) {
        h = trim(h);
        if (!h.empty() && h[0] == '#') h = h.substr(1);
        col[h] = c;
      }
    }
    const char* names[9] = {"lens_intrinsic_fx", "lens_intrinsic_fy", "lens_intrinsic_cx", "lens_intrinsic_cy",
                            "lens_distortion_k1", "lens_distortion_k2", "lens_distortion_k3", "lens_distortion_p1",
                            "lens_distortion_p2"};
    const bool haveCal = col.count(names[0]) && col.count(names[8]);
    while (fm && std::getline(fm, line)) {
      std::vector<std::string> v;
      std::stringstream ls(line);
      for (std::string x; std::getline(ls, x, ',');) v.push_back(trim(x));
      auto num = [&](const char* name, double* out) {
        const auto it = col.find(name);
        if (it == col.end() || it->second >= (int)v.size() || v[it->second].empty()) return false;
        *out = std::atof(v[it->second].c_str());
        return true;
      };
      double x;
      if (num("focus_distance_diopters", &x)) focusAll.push_back(x);
      if (num("rolling_shutter_skew_ns", &x) && x > 0) skewAll.push_back(x * 1e-9);
      if (!haveCal) continue;
      std::vector<double> r(9);
      bool ok = true;
      for (int i = 0; i < 9 && ok; i++) ok = num(names[i], &r[i]);
      if (!ok || r[0] <= 0) continue;
      double state = 1;
      num("lens_state", &state);
      perFrame[state == 0 ? 1 : 0].push_back(r);
    }
  }
  auto median = [](std::vector<double> v) {
    std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
    return v[v.size() / 2];
  };
  bool distortionSet = false;
  const std::string dirName = [&] {
    std::string b = dir;
    while (!b.empty() && b.back() == '/') b.pop_back();
    return b.substr(b.find_last_of('/') + 1);
  }();
  // Extrapolated per-frame fx for the phone2 recordings (full-resolution pixels): the static
  // 2812.74 times 1.046 / 1.057 / 1.060 / 1.056, from the per-frame fx the Pixel reports against
  // focus (2949.5-3321.1 px over 1.58-10.83 dpt, +40.5 px/dpt) at each recording's locked focus,
  // with the per-frame principal point (it barely moves with focus). The visual-only
  // self-calibration (SFM_CALBA) measured 1.048 / - / 1.062 / 1.060 on these recordings.
  static const std::map<std::string, double> extrapolatedFx = {
      {"174437", 2812.7427 * 1.046}, {"173050", 2812.7427 * 1.057}, {"173213", 2812.7427 * 1.060},
      {"173318", 2812.7427 * 1.056}};
  const sfm::Intrinsics Kcalib = q.K;
  if (std::getenv("SFM_NOMINAL_INTRINSICS")) {
    q.intrinsicsSource = "calib.txt (SFM_NOMINAL_INTRINSICS)";
  } else if (intrinsicsSourceKey == "per_frame_calibration") {
    q.intrinsicsSource = "calib.txt (per-frame calibration)";
  } else if (pre.size() == 4 && (!perFrame[1].empty() || !perFrame[0].empty())) {
    // As the app does at scan start: the element-wise median of the first 5 results with the
    // lens at rest (the per-capture fx drifts about 0.04% over a locked scan).
    std::vector<std::vector<double>> rows = perFrame[1].empty() ? perFrame[0] : perFrame[1];
    if (rows.size() > 5) rows.resize(5);
    std::vector<double> m(9);
    for (int i = 0; i < 9; i++) {
      std::vector<double> c;
      for (const auto& r : rows) c.push_back(r[i]);
      m[i] = median(c);
    }
    q.K = toStream(m[0], m[1], m[2], m[3]);
    char buf[160];
    std::snprintf(buf, sizeof buf, "frame_meta per-frame calibration (median of the first %zu frames%s)",
                  rows.size(), perFrame[1].empty() ? ", lens never at rest" : " with the lens at rest");
    q.intrinsicsSource = buf;
    if (q.frameGeometry == "raw") {
      // Android's order is k1 k2 k3 p1 p2; OpenCV's k1 k2 p1 p2 k3.
      const double d[5] = {m[4], m[5], m[7], m[8], m[6]};
      for (int i = 0; i < 5; i++) q.distortion[i] = d[i];
      distortionSet = true;
    }
  } else if (pre.size() == 4 && extrapolatedFx.count(dirName) && q.frameGeometry != "raw") {
    const double fx = extrapolatedFx.at(dirName);
    q.K = toStream(fx, fx, 2022.1, 1531.0);
    q.intrinsicsSource = "EXTRAPOLATED from the phone's per-frame focus slope (phone2, no per-frame columns)";
  } else if (lic.size() >= 4 && pre.size() == 4 && q.frameGeometry != "raw") {
    q.K = toStream(lic[0], lic[1], lic[2], lic[3]);
    q.intrinsicsSource = "camera_info static calibration";
  } else {
    q.intrinsicsSource = "calib.txt";
  }
  std::printf("intrinsics: fx %.2f fy %.2f cx %.2f cy %.2f from %s (calib.txt had %.2f %.2f %.2f %.2f)\n", q.K.fx,
              q.K.fy, q.K.cx, q.K.cy, q.intrinsicsSource.c_str(), Kcalib.fx, Kcalib.fy, Kcalib.cx, Kcalib.cy);
  // Focus: calib.txt's focus_distance_diopters and focal_length_mm (newer recordings), else the
  // median of frame_meta.csv's per-frame focus_distance_diopters.
  if (!cal["focal_length_mm"].empty()) q.focalLengthMm = cal["focal_length_mm"][0];
  if (!cal["focus_distance_diopters"].empty()) q.focusDiopters = cal["focus_distance_diopters"][0];
  else if (!focusAll.empty()) q.focusDiopters = median(focusAll);
  if (!skewAll.empty()) q.readoutS = median(skewAll);
  if (q.focusDiopters > 0 && q.focalLengthMm > 0)
    std::printf("lens focus %.2f dpt, focal length %.2f mm\n", q.focusDiopters, q.focalLengthMm);
  if (q.frameGeometry == "raw") {
    if (!distortionSet && cal["distortion_opencv"].size() == 5) {
      for (int i = 0; i < 5; i++) q.distortion[i] = cal["distortion_opencv"][i];
      distortionSet = true;
      if (intrinsicsSourceKey != "per_frame_calibration")
        std::printf("WARNING: raw frames undistorted with calib.txt's static distortion_opencv (no per-frame "
                    "calibration in this recording)\n");
    }
    if (distortionSet)
      std::printf("raw frames: undistorted at input, k1 %.5f k2 %.5f p1 %.5f p2 %.5f k3 %.5f (OpenCV order)\n",
                  q.distortion[0], q.distortion[1], q.distortion[2], q.distortion[3], q.distortion[4]);
    else
      std::printf("raw frames without a distortion model: used as they are\n");
  }
  if (cal["R_cam_imu"].size() == 9) q.R_cam_imu = cv::Matx33d(cal["R_cam_imu"].data());
  else std::printf("calib.txt: no R_cam_imu, using identity\n");
  if (cal["p_cam_imu"].size() == 3) q.p_cam_imu = cv::Vec3d(cal["p_cam_imu"].data());
  // SFM_P_CAM_IMU="x y z": the IMU's position in the camera frame (m), replacing calib.txt's
  // (the app writes 0 because Android does not reference the lens pose to the gyroscope).
  if (const char* e = std::getenv("SFM_P_CAM_IMU")) {
    std::stringstream es(e);
    cv::Vec3d v;
    if (es >> v[0] >> v[1] >> v[2]) {
      q.p_cam_imu = v;
      std::printf("p_cam_imu from SFM_P_CAM_IMU: %.3f %.3f %.3f m\n", v[0], v[1], v[2]);
    }
  }
  if (cal["time_offset"].size() == 1) q.td = cal["time_offset"][0];
  {
    const double det = cv::determinant(q.R_cam_imu), orth = cv::norm(q.R_cam_imu * q.R_cam_imu.t() - cv::Matx33d::eye());
    if (std::abs(det - 1) > 1e-3 || orth > 1e-3)
      std::printf("WARNING: R_cam_imu is not a rotation (det %.4f, |R R^T - I| %.2g)\n", det, orth);
  }
  std::printf("device %s, sensor orientation %.0f\n", device.empty() ? "?" : device.c_str(),
              cal["sensor_orientation"].empty() ? -1.0 : cal["sensor_orientation"][0]);
  // frames.csv
  std::vector<std::vector<std::string>> rows;
  if (!readCsv(dir + "/frames.csv", rows) || rows.empty()) {
    std::fprintf(stderr, "%s/frames.csv missing or empty\n", dir.c_str());
    return false;
  }
  const long long base = std::atoll(rows.front()[1].c_str()) - 10000000000ll;  // first frame at t = 10 s
  for (const auto& r : rows) {
    if (r.size() < 3) continue;
    q.frameT.push_back((std::atoll(r[1].c_str()) - base) * 1e-9);
    q.files.push_back(dir + "/" + trim(r[2]));
  }
  int disorder = 0;
  for (size_t i = 1; i < q.frameT.size(); i++) disorder += q.frameT[i] <= q.frameT[i - 1];
  if (disorder) std::printf("WARNING: %d frame timestamps out of order\n", disorder);
  // The images must be in sensor orientation; if they are a uniformly scaled copy, scale K.
  {
    const cv::Mat first = cv::imread(q.files.front(), cv::IMREAD_COLOR);
    if (first.empty()) {
      std::fprintf(stderr, "cannot read %s\n", q.files.front().c_str());
      return false;
    }
    if (first.size() != q.size) {
      if (first.cols == q.size.height && first.rows == q.size.width) {
        std::fprintf(stderr, "frames are %dx%d, calib says %dx%d: rotated? frames must be in sensor orientation\n",
                     first.cols, first.rows, q.size.width, q.size.height);
        return false;
      }
      const double s = (double)first.cols / q.size.width;
      std::printf("frames are %dx%d, calib %dx%d: scaling the intrinsics by %.4f\n", first.cols, first.rows,
                  q.size.width, q.size.height, s);
      q.K.fx *= s;
      q.K.fy *= s;
      q.K.cx = (q.K.cx + 0.5) * s - 0.5;
      q.K.cy = (q.K.cy + 0.5) * s - 0.5;
      q.size = first.size();
    }
  }
  q.load = [&q](int k) { return cv::imread(q.files[k], cv::IMREAD_COLOR); };
  int dg = 0, da = 0;
  q.imu.gyro = readSamples(dir + "/gyro.csv", base, 1, &dg);
  q.imu.accel = readSamples(dir + "/accel.csv", base, 1, &da);
  q.gravity = readSamples(dir + "/gravity.csv", base, 1, nullptr);
  // SFM_GYRO_SCALE="sx sy sz": multiplies the gyro's device axes (diagnosis of a scale factor
  // error, which looks like a lever arm along the view direction to the alignment).
  if (const char* e = std::getenv("SFM_GYRO_SCALE")) {
    std::stringstream es(e);
    double g[3];
    if (es >> g[0] >> g[1] >> g[2]) {
      for (auto& smp : q.imu.gyro)
        for (int a = 0; a < 3; a++) smp.v[a] *= g[a];
      std::printf("gyro scaled by %.4f %.4f %.4f (SFM_GYRO_SCALE)\n", g[0], g[1], g[2]);
    }
  }
  if (dg || da) std::printf("WARNING: IMU timestamps out of order or repeated: gyro %d, accel %d (sorted)\n", dg, da);
  if (q.imu.gyro.empty() || q.imu.accel.empty()) std::printf("no gyro.csv/accel.csv: visual only\n");
  if (!tsSource.empty() && tsSource != "realtime") {
    std::printf("timestamp_source %s: frame and IMU clocks not comparable, running visual only\n", tsSource.c_str());
    q.imu = synth::ImuStream();
    q.gravity.clear();
  }
  // Older recordings have no timestamp_source: there, IMU times that do not overlap the frames
  // give a mismatched clock away (offsets under 5 s get through).
  if (!q.imu.gyro.empty() && !q.imu.accel.empty()) {
    const double f0 = q.frameT.front(), f1 = q.frameT.back();
    for (const auto* v : {&q.imu.gyro, &q.imu.accel})
      if (v->back().t < f0 - 5 || v->front().t > f1 + 5) {
        std::printf("WARNING: IMU times (%.1f .. %.1f s) do not overlap the frames (%.1f .. %.1f s): the clocks are "
                    "not comparable, running visual only\n",
                    v->front().t, v->back().t, f0, f1);
        q.imu = synth::ImuStream();
        q.gravity.clear();
        break;
      }
  }
  // truth.txt (written by `sfm_host --record`): camera-to-world per frame in TUM format, z up.
  std::ifstream tf(dir + "/truth.txt");
  if (tf) {
    q.truth.resize(q.frameT.size());
    q.hasTruth.assign(q.frameT.size(), 0);
    int nt = 0;
    for (std::string line; std::getline(tf, line);) {
      double t, x, y, z, qx, qy, qz, qw;
      if (line.empty() || line[0] == '#' ||
          std::sscanf(line.c_str(), "%lf %lf %lf %lf %lf %lf %lf %lf", &t, &x, &y, &z, &qx, &qy, &qz, &qw) != 8)
        continue;
      const double tt = (std::llround(t * 1e9) - base) * 1e-9;
      auto it = std::lower_bound(q.frameT.begin(), q.frameT.end(), tt - 1e-4);
      if (it == q.frameT.end() || std::abs(*it - tt) > 1e-4) continue;
      const double sv = std::sqrt(qx * qx + qy * qy + qz * qz), th = 2 * std::atan2(sv, qw);
      const cv::Matx33d Rwc = sv > 1e-12 ? synth::expSO3(cv::Vec3d(qx, qy, qz) * (th / sv)) : cv::Matx33d::eye();
      const size_t k = it - q.frameT.begin();
      q.truth[k].R = Rwc.t();
      q.truth[k].t = -(q.truth[k].R * cv::Vec3d(x, y, z));
      q.hasTruth[k] = 1;
      nt++;
    }
    std::printf("truth.txt: ground truth for %d of %zu frames (synthetic recording)\n", nt, q.frameT.size());
  }
  return true;
}

int runReplay(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: sfm_host replay DIR [--out OUT] [--no-imu] [--feed-up] [--td S] [--no-dense] "
                         "[--start S] [--duration S]\n");
    return 2;
  }
  const std::string dir = argv[2];
  ReplayOptions o;
  o.out = "replay-out";
  if (!parseCommon(argc, argv, 3, o, nullptr)) return 2;
  Sequence q;
  if (!loadPhone(dir, q)) return 1;
  return runSequence(q, o);
}

bool loadEuroc(std::string dir, bool rawAxes, Sequence& q) {
  if (slurp(dir + "/mav0/cam0/sensor.yaml").empty() && !slurp(dir + "/cam0/sensor.yaml").empty())
    dir = dir.substr(0, dir.find_last_of('/'));  // given mav0 itself
  const std::string mav = dir + "/mav0";
  const std::string camY = slurp(mav + "/cam0/sensor.yaml"), imuY = slurp(mav + "/imu0/sensor.yaml");
  const std::vector<double> Tbc = yamlList(camY, "T_BS"), Tbi = yamlList(imuY, "T_BS");
  const std::vector<double> intr = yamlList(camY, "intrinsics"), dist = yamlList(camY, "distortion_coefficients"),
                            res = yamlList(camY, "resolution");
  if (Tbc.size() != 16 || intr.size() != 4 || dist.size() != 4 || res.size() != 2) {
    std::fprintf(stderr, "%s/cam0/sensor.yaml: T_BS, intrinsics, distortion_coefficients or resolution missing\n",
                 mav.c_str());
    return false;
  }
  q.name = dir;
  q.size = cv::Size((int)res[0], (int)res[1]);
  q.K.fx = intr[0];
  q.K.fy = intr[1];
  q.K.cx = intr[2];
  q.K.cy = intr[3];
  // Body = IMU (imu0's T_BS is the identity in every sequence; anything else is folded in).
  cv::Matx44d T_BC(Tbc.data()), T_BI = Tbi.size() == 16 ? cv::Matx44d(Tbi.data()) : cv::Matx44d::eye();
  const cv::Matx44d T_IC = T_BI.inv() * T_BC;  // camera to IMU
  const cv::Matx33d R_IC = T_IC.get_minor<3, 3>(0, 0);
  const cv::Vec3d t_IC(T_IC(0, 3), T_IC(1, 3), T_IC(2, 3));
  const cv::Matx33d R_cam_imu_euroc = R_IC.t();
  q.p_cam_imu = -(R_IC.t() * t_IC);  // IMU origin in camera coordinates
  // Phone body: v_phone = R_pe v_euroc, chosen so that R_cam_imu is the Android back camera's.
  const cv::Matx33d R_android = synth::Rig::androidBack().R_cam_imu;
  const cv::Matx33d R_pe = rawAxes ? cv::Matx33d::eye() : R_android.t() * R_cam_imu_euroc;
  q.R_cam_imu = rawAxes ? R_cam_imu_euroc : R_android;
  q.noise.gyroNoise = yamlScalar(imuY, "gyroscope_noise_density", q.noise.gyroNoise);
  q.noise.gyroBiasWalk = yamlScalar(imuY, "gyroscope_random_walk", q.noise.gyroBiasWalk);
  q.noise.accelNoise = yamlScalar(imuY, "accelerometer_noise_density", q.noise.accelNoise);
  q.noise.accelBiasWalk = yamlScalar(imuY, "accelerometer_random_walk", q.noise.accelBiasWalk);
  std::printf("EuRoC: IMU axes %s; R_cam_imu (EuRoC axes) from T_BS is %.2f deg from the Android back camera's\n",
              rawAxes ? "as recorded" : "rotated into a phone body", synth::angleDeg(R_cam_imu_euroc * R_android.t()));

  std::vector<std::vector<std::string>> rows;
  if (!readCsv(mav + "/cam0/data.csv", rows) || rows.empty()) {
    std::fprintf(stderr, "%s/cam0/data.csv missing\n", mav.c_str());
    return false;
  }
  const long long base = std::atoll(rows.front()[0].c_str()) - 10000000000ll;
  for (const auto& r : rows) {
    if (r.size() < 2) continue;
    q.frameT.push_back((std::atoll(r[0].c_str()) - base) * 1e-9);
    q.files.push_back(mav + "/cam0/data/" + trim(r[1]));
  }
  // Undistortion (radial-tangential) onto the same pinhole.
  cv::Mat map1, map2;
  cv::initUndistortRectifyMap(cv::Mat(q.K.K()), cv::Mat(dist), cv::Mat(), cv::Mat(q.K.K()), q.size, CV_32FC1, map1,
                              map2);
  q.load = [&q, map1, map2](int k) {
    cv::Mat g = cv::imread(q.files[k], cv::IMREAD_GRAYSCALE), u, bgr;
    if (g.empty()) return g;
    cv::remap(g, u, map1, map2, cv::INTER_LINEAR);
    cv::cvtColor(u, bgr, cv::COLOR_GRAY2BGR);
    return bgr;
  };
  // IMU: one file, gyro then accel columns.
  rows.clear();
  readCsv(mav + "/imu0/data.csv", rows);
  for (const auto& r : rows) {
    if (r.size() < 7) continue;
    const double t = (std::atoll(r[0].c_str()) - base) * 1e-9;
    if (t < 0) continue;
    const cv::Vec3d w(std::atof(r[1].c_str()), std::atof(r[2].c_str()), std::atof(r[3].c_str()));
    const cv::Vec3d a(std::atof(r[4].c_str()), std::atof(r[5].c_str()), std::atof(r[6].c_str()));
    q.imu.gyro.push_back({t, R_pe * w});
    q.imu.accel.push_back({t, R_pe * a});
  }
  // Ground truth: T_WB (body = IMU), interpolated to the frame times; camera T_WC = T_WB T_BC.
  rows.clear();
  readCsv(mav + "/state_groundtruth_estimate0/data.csv", rows);
  struct G {
    double t;
    cv::Vec3d p;
    cv::Matx33d R;
  };
  std::vector<G> gt;
  for (const auto& r : rows) {
    if (r.size() < 8) continue;
    const double qw = std::atof(r[4].c_str()), qx = std::atof(r[5].c_str()), qy = std::atof(r[6].c_str()),
                 qz = std::atof(r[7].c_str());
    const double n = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    const double w = qw / n, x = qx / n, y = qy / n, z = qz / n;
    const cv::Matx33d R(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z),
                        1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x),
                        1 - 2 * (x * x + y * y));
    gt.push_back({(std::atoll(r[0].c_str()) - base) * 1e-9,
                  cv::Vec3d(std::atof(r[1].c_str()), std::atof(r[2].c_str()), std::atof(r[3].c_str())), R});
  }
  q.truth.resize(q.frameT.size());
  q.hasTruth.assign(q.frameT.size(), 0);
  const cv::Matx33d R_BC = T_BC.get_minor<3, 3>(0, 0);
  const cv::Vec3d t_BC(T_BC(0, 3), T_BC(1, 3), T_BC(2, 3));
  for (size_t k = 0; k < q.frameT.size() && gt.size() > 1; k++) {
    const double t = q.frameT[k];
    auto it = std::upper_bound(gt.begin(), gt.end(), t, [](double a, const G& b) { return a < b.t; });
    if (it == gt.begin() || it == gt.end()) continue;
    const G& a = *(it - 1);
    const G& b = *it;
    if (b.t - a.t > 0.05) continue;
    const double u = (t - a.t) / (b.t - a.t);
    const cv::Matx33d R_WB = a.R * synth::expSO3(u * synth::logSO3(a.R.t() * b.R));
    const cv::Vec3d p_WB = (1 - u) * a.p + u * b.p;
    const cv::Matx33d R_WC = R_WB * R_BC;
    const cv::Vec3d C = p_WB + R_WB * t_BC;
    q.truth[k].R = R_WC.t();
    q.truth[k].t = -(q.truth[k].R * C);
    q.hasTruth[k] = 1;
  }
  int nt = 0;
  for (char h : q.hasTruth) nt += h;
  std::printf("ground truth for %d of %zu frames\n", nt, q.frameT.size());
  {
    cv::Vec3d m(0, 0, 0);
    int n = 0;
    for (const auto& r : rows)
      if (r.size() >= 17) {
        m += cv::Vec3d(std::atof(r[14].c_str()), std::atof(r[15].c_str()), std::atof(r[16].c_str()));
        n++;
      }
    if (n > 0) {
      q.truthBa = R_pe * (m * (1.0 / n));
      q.hasTruthBa = true;
    }
  }
  // The gravity / accelerometer-bias reference: DATASETS/openvins_gt/SEQUENCE.csv beside the
  // sequence's folder, same columns as state_groundtruth_estimate0 (20 Hz).
  {
    std::string seq = dir;
    while (!seq.empty() && seq.back() == '/') seq.pop_back();
    const size_t sl = seq.find_last_of('/');
    const std::string parent = sl == std::string::npos ? "." : seq.substr(0, sl);
    const std::string path = parent + "/openvins_gt/" + seq.substr(sl + 1) + ".csv";
    std::vector<std::vector<std::string>> ref;
    if (readCsv(path, ref)) {
      std::vector<G> rg;
      cv::Vec3d m(0, 0, 0);
      int n = 0;
      for (const auto& r : ref) {
        if (r.size() < 17) continue;
        const double qw = std::atof(r[4].c_str()), qx = std::atof(r[5].c_str()), qy = std::atof(r[6].c_str()),
                     qz = std::atof(r[7].c_str());
        const double nn = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        if (!(nn > 0)) continue;
        const double w = qw / nn, x = qx / nn, y = qy / nn, z = qz / nn;
        const cv::Matx33d R(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y), 2 * (x * y + w * z),
                            1 - 2 * (x * x + z * z), 2 * (y * z - w * x), 2 * (x * z - w * y), 2 * (y * z + w * x),
                            1 - 2 * (x * x + y * y));
        rg.push_back({(std::atoll(r[0].c_str()) - base) * 1e-9, cv::Vec3d(0, 0, 0), R});
        m += cv::Vec3d(std::atof(r[14].c_str()), std::atof(r[15].c_str()), std::atof(r[16].c_str()));
        n++;
      }
      q.refUpCam.assign(q.frameT.size(), cv::Vec3d(0, 0, 0));
      int nr = 0;
      for (size_t k = 0; k < q.frameT.size() && rg.size() > 1; k++) {
        const double t = q.frameT[k];
        auto it = std::upper_bound(rg.begin(), rg.end(), t, [](double a, const G& b) { return a < b.t; });
        if (it == rg.begin() || it == rg.end()) continue;
        const G& a = *(it - 1);
        const G& b = *it;
        if (b.t - a.t > 0.2) continue;
        const double u = (t - a.t) / (b.t - a.t);
        const cv::Matx33d R_WC = a.R * synth::expSO3(u * synth::logSO3(a.R.t() * b.R)) * R_BC;
        q.refUpCam[k] = R_WC.t() * cv::Vec3d(0, 0, 1);
        nr++;
      }
      if (n > 0) {
        q.refBa = R_pe * (m * (1.0 / n));
        q.hasRefBa = true;
      }
      q.refName = path;
      std::printf("gravity and accelerometer-bias reference: %s, orientation for %d of %zu frames\n", path.c_str(), nr,
                  q.frameT.size());
    }
  }
  return true;
}

int runEuroc(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: sfm_host euroc DIR [--out OUT] [--no-imu] [--feed-up] [--raw-axes] [--no-dense] "
                         "[--start S] [--duration S]\n");
    return 2;
  }
  ReplayOptions o;
  o.out = "euroc-out";
  bool rawAxes = false;
  if (!parseCommon(argc, argv, 3, o, &rawAxes)) return 2;
  Sequence q;
  if (!loadEuroc(argv[2], rawAxes, q)) return 1;
  return runSequence(q, o);
}
