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
#include <thread>
#include <vector>

#include <opencv2/calib3d.hpp>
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
  cfg.imu = q.noise;
  cfg.imu.enabled = o.imu && !q.imu.gyro.empty() && !q.imu.accel.empty();
  cfg.imu.R_cam_imu = q.R_cam_imu;
  cfg.imu.p_cam_imu = q.p_cam_imu;
  cfg.imu.timeOffset = q.td;
  cfg.focusDiopters = q.focusDiopters;
  cfg.focalLengthMm = q.focalLengthMm;
  cfg.focusCorrection = std::getenv("SFM_FOCUS_CORRECTION") != nullptr;  // Config::focusCorrection, default off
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
  double levelErr[4][3] = {};
  int levelN[4] = {};
  for (size_t j = 0; j < idx.size(); j++) {
    const int k = idx[j];
    cv::Mat bgr = q.load(k);
    if (bgr.empty() || bgr.size() != q.size) {
      std::fprintf(stderr, "frame %d (%s): unreadable or %dx%d, expected %dx%d\n", k, q.files[k].c_str(), bgr.cols,
                   bgr.rows, q.size.width, q.size.height);
      return 1;
    }
    frameOf[(int)j] = k;
    if (cfg.imu.enabled) feeder.deliverUntil(q.frameT[k], scanner);
    sfm::FrameInput in;
    cv::cvtColor(bgr, in.gray, cv::COLOR_BGR2GRAY);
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
    {
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
      (scanner.status().keyframes != kfBefore ? kfFrameMs : frameMs).push_back(ms);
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
    // Live level: the true up (ground truth, else the phone's gravity sensor) against the map's
    // up (+z) and against the window's gravity, both through this frame's pose, per quarter.
    {
      const sfm::FramePose fp = scanner.framePose();
      cv::Vec3d upTrue(0, 0, 0);
      if (!q.hasTruth.empty()) {
        if (q.hasTruth[k]) upTrue = q.truth[k].R * cv::Vec3d(0, 0, 1);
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
        }
      }
    }
    const sfm::Status st = scanner.status();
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
  scanner.finish();
  scanner.waitIdle();
  const auto snap = scanner.snapshot();
  const auto kfs = scanner.keyframePoses();
  if (levelN[0] + levelN[1] + levelN[2] + levelN[3] > 0) {
    std::printf("live level by quarter of the frames, mean deg (up error of the map's level | of the window's gravity | "
                "between them), true up from %s:", q.hasTruth.empty() ? "the gravity sensor" : "ground truth");
    for (int qq = 0; qq < 4; qq++)
      if (levelN[qq])
        std::printf(" [%.2f | %.2f | %.2f]", levelErr[qq][0] / levelN[qq], levelErr[qq][1] / levelN[qq],
                    levelErr[qq][2] / levelN[qq]);
    std::printf("\n");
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
    std::vector<cv::Vec3d> est, gt, upCam;
    std::vector<sfm::Pose> estPoses;
    for (const auto& kf : kfs) {
      const int k = frameOf[kf.first];
      if (!q.hasTruth[k]) continue;
      est.push_back(kf.second.center());
      gt.push_back(q.truth[k].center());
      estPoses.push_back(kf.second);
      upCam.push_back(q.truth[k].R * cv::Vec3d(0, 0, 1));
    }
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
      }
    }
  }

  if (!o.out.empty()) {
    std::system(("mkdir -p '" + o.out + "'").c_str());
    scanner.savePly(o.out + "/cloud.ply");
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
  std::string device, tsSource;
  for (std::string line; std::getline(cf, line);) {
    std::stringstream ls(trim(line));
    std::string key;
    if (!(ls >> key) || key[0] == '#') continue;
    if (key == "timestamp_source") {
      ls >> tsSource;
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
  // camera_info.txt (newer recordings): the lens's factory intrinsics, in pre-correction
  // active-array pixels. The stream is that array scaled to the frame width and cropped
  // centrally to the frame's aspect; the camera's distortion correction makes it pinhole. The
  // app's own focal length (from the focal length in mm and the sensor size) was 2.2% long on
  // the Pixel's main lens. SFM_NOMINAL_INTRINSICS=1 keeps calib.txt's values.
  {
    std::ifstream ci(dir + "/camera_info.txt");
    std::map<std::string, std::vector<double>> info;
    for (std::string line; ci && std::getline(ci, line);) {
      std::stringstream ls(trim(line));
      std::string key;
      if (!(ls >> key) || key[0] == '#') continue;
      for (double x; ls >> x;) info[key].push_back(x);
    }
    const auto& lic = info["lens_intrinsic_calibration"];
    const auto& pre = info["pre_correction_active_array"];
    if (lic.size() >= 4 && pre.size() == 4 && !std::getenv("SFM_NOMINAL_INTRINSICS")) {
      const double W = pre[2] - pre[0], H = pre[3] - pre[1];
      const double sc = q.size.width / W;
      const double cropY = 0.5 * (H - q.size.height / sc);  // rows cut off at the top
      sfm::Intrinsics K = q.K;
      K.fx = lic[0] * sc;
      K.fy = lic[1] * sc;
      K.cx = (lic[2] - pre[0] + 0.5) * sc - 0.5;
      K.cy = (lic[3] - pre[1] - cropY + 0.5) * sc - 0.5;
      std::printf("camera_info.txt: factory intrinsics fx %.1f fy %.1f cx %.1f cy %.1f (calib.txt had %.1f %.1f %.1f %.1f)\n",
                  K.fx, K.fy, K.cx, K.cy, q.K.fx, q.K.fy, q.K.cx, q.K.cy);
      q.K = K;
    }
    if (!info["focal_lengths_mm"].empty()) q.focalLengthMm = info["focal_lengths_mm"][0];
  }
  // Focus: calib.txt's focus_distance_diopters and focal_length_mm (newer recordings), else the
  // median of frame_meta.csv's per-frame focus_distance_diopters.
  if (!cal["focal_length_mm"].empty()) q.focalLengthMm = cal["focal_length_mm"][0];
  if (!cal["focus_distance_diopters"].empty()) {
    q.focusDiopters = cal["focus_distance_diopters"][0];
  } else {
    std::ifstream fm(dir + "/frame_meta.csv");
    std::string line;
    int col = -1;
    std::vector<double> d;
    if (fm && std::getline(fm, line)) {
      std::stringstream hs(line);
      std::string h;
      for (int c = 0; std::getline(hs, h, ','); c++)
        if (trim(h) == "focus_distance_diopters") col = c;
    }
    while (col >= 0 && std::getline(fm, line)) {
      std::stringstream ls(line);
      std::string v;
      for (int c = 0; std::getline(ls, v, ','); c++)
        if (c == col && !v.empty()) d.push_back(std::atof(v.c_str()));
    }
    if (!d.empty()) {
      std::nth_element(d.begin(), d.begin() + d.size() / 2, d.end());
      q.focusDiopters = d[d.size() / 2];
    }
  }
  if (q.focusDiopters > 0 && q.focalLengthMm > 0)
    std::printf("lens focus %.2f dpt, focal length %.2f mm: thin-lens magnification %+.2f%% over infinity focus\n",
                q.focusDiopters, q.focalLengthMm, 100 * (1 / (1 - 1e-3 * q.focalLengthMm * q.focusDiopters) - 1));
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
