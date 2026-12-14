// IMU synthesis self-check: the conventions of scanner.hpp on hand-built cases, then noise-free
// samples integrated from the true initial state must reproduce every trajectory, converging as
// the rate goes up, and deliberately wrong conventions must not. Ends with how far phone-grade
// dead reckoning drifts, which is what a visual blackout costs.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <algorithm>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include "dense.hpp"
#include "eval.hpp"
#include "imusim.hpp"
#include "mapper.hpp"
#include "revisit.hpp"
#include "scenario.hpp"
#include "trajectory.hpp"

namespace {

using synth::BodyState;
using synth::Profile;

int failures = 0;

void check(bool ok, const char* what) {
  std::printf("  %-4s %s\n", ok ? "ok" : "FAIL", what);
  if (!ok) failures++;
}

bool near(const cv::Vec3d& a, const cv::Vec3d& b, double tol) { return cv::norm(a - b) < tol; }

struct Err {
  double posMm = 0, rotDeg = 0;
  bool ok = false;
};

// Integrates noise-free (or noisy) samples from the true state at camera time `from` and
// compares camera poses at the frame times up to `to`.
Err replay(const synth::Trajectory& tr, const synth::Rig& rig, const synth::ImuStream& s, double tdUsed,
           double gravityUsed, double from, double to, double fps, const cv::Vec3d& bg = cv::Vec3d(0, 0, 0),
           const cv::Vec3d& ba = cv::Vec3d(0, 0, 0), const cv::Vec3d& dTheta = cv::Vec3d(0, 0, 0),
           const cv::Vec3d& dV = cv::Vec3d(0, 0, 0)) {
  const BodyState b0 = synth::bodyState(tr, rig, from);
  synth::NavState x0{synth::expSO3(dTheta) * b0.R_wb, b0.p, b0.v + dV};
  std::vector<double> times;
  for (double t = from + 1 / fps; t <= to + 1e-9; t += 1 / fps) times.push_back(t);
  std::vector<synth::NavState> out;
  Err e;
  e.ok = synth::integrateImu(s, tdUsed, gravityUsed, bg, ba, from, x0, times, out);
  if (!e.ok) return e;
  for (size_t i = 0; i < times.size(); i++) {
    // Camera from body: R_wc = R_wb R_cam_imu^T, C = p - R_wc p_cam_imu.
    const cv::Matx33d Rwc = out[i].R_wb * rig.R_cam_imu.t();
    const cv::Vec3d C = out[i].p - Rwc * rig.p_cam_imu;
    cv::Matx33d RwcT;
    cv::Vec3d CT;
    tr.camera(times[i], RwcT, CT);
    e.posMm = std::max(e.posMm, 1000 * cv::norm(C - CT));
    e.rotDeg = std::max(e.rotDeg, synth::angleDeg(Rwc.t() * RwcT));
  }
  return e;
}

}  // namespace

int selfCheck(int argc, char** argv) {
  double duration = 10;
  for (int i = 2; i < argc; i++) {
    const std::string a = argv[i];
    if (a == "--duration" && i + 1 < argc) duration = std::atof(argv[++i]);
  }
  const double g = 9.81;
  const synth::Rig rig = synth::Rig::androidBack();
  std::printf("IMU self-check\n\n1. Conventions (scanner.hpp)\n");
  {
    // Flat on a table, screen up, at rest: device axes = world axes.
    BodyState b{cv::Matx33d::eye(), {0, 0, 0}, {0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    check(near(synth::specificForce(b, g), {0, 0, g}, 1e-12), "flat, screen up, at rest: accel reads (0, 0, +9.81)");
    // Upright in portrait facing the user: device y = world up, device z = world -y (towards a
    // user standing on the -y side), x = y cross z.
    b.R_wb = cv::Matx33d(1, 0, 0, 0, 0, -1, 0, 1, 0);
    check(near(synth::specificForce(b, g), {0, g, 0}, 1e-12), "upright in portrait: accel reads (0, +9.81, 0)");
    // Free fall reads zero.
    b.a = cv::Vec3d(0, 0, -g);
    check(near(synth::specificForce(b, g), {0, 0, 0}, 1e-12), "free fall: accel reads 0");
    // The back camera of a phone lying flat looks down and its image x runs along device -y.
    const cv::Matx33d Rwc_down(0, -1, 0, -1, 0, 0, 0, 0, -1);
    check(cv::norm(Rwc_down * rig.R_cam_imu - cv::Matx33d::eye()) < 1e-12,
          "R_cam_imu: flat phone's back camera looks down (camera z = -device z, x = -device y)");
    // A flat phone turning counter-clockwise seen from above: gyro z positive.
    synth::MotionParams mp;
    mp.profile = Profile::Gentle;
    const synth::Trajectory tr(mp);
    const BodyState s = synth::bodyState(tr, rig, 5.0);
    cv::Matx33d Rwc;
    cv::Vec3d C;
    tr.camera(5.0, Rwc, C);
    check((Rwc * cv::Vec3d(1, 0, 0))[2] < -0.8, "portrait trajectory: image x points down");
    const cv::Vec3d f = synth::specificForce(s, g);
    check(f[1] > 8 && std::abs(f[0]) < 2.5, "portrait trajectory: accel mostly along device +y");
    // Orbit turns counter-clockwise about world +z; the phone is upright, so device +y = up.
    const cv::Vec3d wWorld = s.R_wb * s.w;
    check(wWorld[2] > 0.1, "counter-clockwise orbit seen from above: angular velocity about world +z is positive");
    // Angular velocity is in body axes: w_body = log(R(t)^T R(t+h)) / h.
    const double h = 1e-4;
    cv::Matx33d R1, R2;
    cv::Vec3d p1, p2;
    synth::bodyPose(tr, rig, 5.0 - h, R1, p1);
    synth::bodyPose(tr, rig, 5.0 + h, R2, p2);
    check(near(synth::logSO3(R1.t() * R2) * (1 / (2 * h)), s.w, 1e-5), "gyro is body-frame angular velocity");
    synth::MotionParams ml = mp;
    ml.portrait = false;
    const synth::Trajectory trl(ml);
    const cv::Vec3d fl = synth::specificForce(synth::bodyState(trl, rig, 5.0), g);
    check(fl[0] > 8, "landscape trajectory (phone top to the left): accel mostly along device +x");
  }

  std::printf("\n2. Profiles: motion statistics (%.0f s, from 200 Hz samples)\n", duration);
  std::printf("  %-10s %5s %13s %10s %10s %10s %9s\n", "profile", "exc", "distance m", "acc rms", "acc peak",
              "gyro peak", "path m");
  const Profile profiles[] = {Profile::Legacy, Profile::Gentle, Profile::Energetic, Profile::Walk,
                              Profile::RotateFirst, Profile::StillStart};
  for (Profile p : profiles) {
    synth::MotionParams mp;
    mp.profile = p;
    mp.duration = duration;
    const synth::Trajectory tr(mp);
    double dmin = 1e9, dmax = 0, a2 = 0, amax = 0, wmax = 0, path = 0;
    cv::Vec3d prev;
    int n = 0;
    for (double t = 0; t <= duration; t += 0.005, n++) {
      const BodyState b = synth::bodyState(tr, rig, t);
      cv::Matx33d Rwc;
      cv::Vec3d C;
      tr.camera(t, Rwc, C);
      const double d = cv::norm(C - cv::Vec3d(0, 0, 0.1));
      dmin = std::min(dmin, d);
      dmax = std::max(dmax, d);
      a2 += b.a.dot(b.a);
      amax = std::max(amax, cv::norm(b.a));
      wmax = std::max(wmax, cv::norm(b.w));
      if (n) path += cv::norm(C - prev);
      prev = C;
    }
    std::printf("  %-10s %5.2f %6.2f-%-6.2f %10.2f %10.2f %10.2f %9.2f   (m/s^2, rad/s)\n", synth::profileName(p),
                tr.excitation(), dmin, dmax, std::sqrt(a2 / n), amax, wmax, path);
  }

  std::printf("\n3. Noise-free samples integrated from the true state reproduce the camera path\n");
  std::printf("  (quaternion RK4 on cubic-interpolated samples; worst camera error over %.0f s)\n", duration);
  struct Case {
    const char* name;
    Profile p;
    bool portrait;
    double rate, accelRate, accelPhase, td;
  };
  const Case cases[] = {
      {"gentle 200 Hz", Profile::Gentle, true, 200, 200, 0, 0},
      {"gentle 1000 Hz", Profile::Gentle, true, 1000, 1000, 0, 0},
      {"gentle landscape", Profile::Gentle, false, 200, 200, 0, 0},
      {"energetic", Profile::Energetic, true, 200, 200, 0, 0},
      {"energetic 1000 Hz", Profile::Energetic, true, 1000, 1000, 0, 0},
      {"walk (wrist turns)", Profile::Walk, true, 200, 200, 0, 0},
      {"walk 1000 Hz", Profile::Walk, true, 1000, 1000, 0, 0},
      {"rotfirst", Profile::RotateFirst, true, 200, 200, 0, 0},
      {"still", Profile::StillStart, true, 200, 200, 0, 0},
      {"legacy", Profile::Legacy, true, 200, 200, 0, 0},
      {"gentle, accel 197 Hz +1.7 ms, td 15 ms", Profile::Gentle, true, 200, 197, 0.0017, 0.015},
  };
  double err200[8] = {0}, err1000[8] = {0};
  for (const Case& c : cases) {
    synth::MotionParams mp;
    mp.profile = c.p;
    mp.portrait = c.portrait;
    mp.duration = duration;
    const synth::Trajectory tr(mp);
    synth::ImuSimParams ip;
    ip.gyroRate = c.rate;
    ip.accelRate = c.accelRate;
    ip.accelPhase = c.accelPhase;
    ip.timeOffset = c.td;
    const synth::ImuStream s = synth::simulateImu(tr, rig, ip, -0.5, duration + 0.5);
    const Err e = replay(tr, rig, s, c.td, g, 0, duration, 30);
    std::printf("  %-40s position %8.4f mm, rotation %8.5f deg  %s\n", c.name, e.posMm, e.rotDeg,
                e.ok && e.posMm < 1 && e.rotDeg < 0.01 ? "ok" : "FAIL");
    if (!(e.ok && e.posMm < 1 && e.rotDeg < 0.01)) failures++;
    const int k = (int)c.p;
    if (c.rate == 1000) err1000[k] = e.posMm;
    else if (err200[k] == 0) err200[k] = e.posMm;
  }
  for (Profile p : {Profile::Gentle, Profile::Energetic, Profile::Walk}) {
    const int k = (int)p;
    char what[96];
    std::snprintf(what, sizeof what, "%s: 1000 Hz error %.2g mm < 200 Hz error %.2g mm (converges)",
                  synth::profileName(p), err1000[k], err200[k]);
    check(err1000[k] < err200[k], what);
  }

  std::printf("\n4. The check has teeth: wrong conventions must fail it (gentle, 200 Hz)\n");
  {
    synth::MotionParams mp;
    mp.duration = duration;
    const synth::Trajectory tr(mp);
    synth::ImuSimParams ip;
    ip.timeOffset = 0.015;
    const synth::ImuStream s = synth::simulateImu(tr, rig, ip, -0.5, duration + 0.5);
    struct Bad {
      const char* name;
      double td, grav;
      synth::Rig rig;
    };
    synth::Rig noLever = rig, flipped = rig;
    noLever.p_cam_imu = cv::Vec3d(0, 0, 0);
    flipped.R_cam_imu = cv::Matx33d(0, 1, 0, 1, 0, 0, 0, 0, -1);  // a 180-degree slip about z
    const Bad bad[] = {{"gravity sign flipped", 0.015, -g, rig},
                       {"time offset ignored (15 ms)", 0, g, rig},
                       {"R_cam_imu off by 180 deg about the optical axis", 0.015, g, flipped}};
    for (const Bad& b : bad) {
      synth::ImuStream s2 = s;
      const Err e = replay(tr, b.rig, s2, b.td, b.grav, 0, duration, 30);
      std::printf("  %-48s position %10.1f mm, rotation %7.3f deg  %s\n", b.name, e.posMm, e.rotDeg,
                  e.posMm > 10 || e.rotDeg > 0.1 ? "ok (detected)" : "FAIL (not detected)");
      if (!(e.posMm > 10 || e.rotDeg > 0.1)) failures++;
    }
    // The lever arm only matters through rotation: leaving it out makes a smaller but visible error.
    const Err e = replay(tr, noLever, s, 0.015, g, 0, duration, 30);
    std::printf("  %-48s position %10.1f mm, rotation %7.3f deg  %s\n", "lever arm ignored", e.posMm, e.rotDeg,
                e.posMm > 1 ? "ok (detected)" : "FAIL (not detected)");
    if (!(e.posMm > 1)) failures++;
  }

  std::printf("\n5. Dead reckoning with phone-grade noise (what a blackout costs; gentle and walk,\n"
              "   mean of 16 starts, from the true state unless noted)\n");
  std::printf("  %-76s %9s %9s\n", "", "after 1 s", "after 2 s");
  struct Dr {
    const char* name;
    bool knownBias;
    double dBa, dBg, dThDeg, dV;
  };
  const Dr drs[] = {{"biases known, white noise and bias walk only", true, 0, 0, 0, 0},
                    {"biases unknown (0.05 m/s^2, 2 mrad/s per axis)", false, 0, 0, 0, 0},
                    {"biases known to 0.02 m/s^2 / 0.5 mrad/s, tilt 0.3 deg, v 2 cm/s", true, 0.02, 5e-4, 0.3, 0.02}};
  for (Profile p : {Profile::Gentle, Profile::Walk}) {
    synth::MotionParams mp;
    mp.profile = p;
    mp.duration = duration;
    const synth::Trajectory tr(mp);
    for (const Dr& d : drs) {
      double sum1 = 0, sum2 = 0;
      int n = 0;
      for (int seed = 1; seed <= 16; seed++) {
        synth::ImuSimParams ip;
        ip.noise = synth::ImuNoise::phone();
        ip.seed = seed;
        const double from = 1.0 + 0.45 * seed;
        const synth::ImuStream s = synth::simulateImu(tr, rig, ip, from - 0.2, from + 2.2);
        cv::RNG rng(seed);
        auto dir = [&](double mag) {
          cv::Vec3d v(rng.gaussian(1), rng.gaussian(1), rng.gaussian(1));
          return v * (mag / cv::norm(v));
        };
        const size_t i0 = 40;  // the sample near `from`
        cv::Vec3d bg = d.knownBias ? s.gyroBias[i0] + dir(d.dBg) : cv::Vec3d(0, 0, 0);
        cv::Vec3d ba = d.knownBias ? s.accelBias[i0] + dir(d.dBa) : cv::Vec3d(0, 0, 0);
        const cv::Vec3d dth = dir(d.dThDeg * CV_PI / 180), dv = dir(d.dV);
        const Err e1 = replay(tr, rig, s, 0, g, from, from + 1.0, 30, bg, ba, dth, dv);
        const Err e2 = replay(tr, rig, s, 0, g, from, from + 2.0, 30, bg, ba, dth, dv);
        if (!e1.ok || !e2.ok) continue;
        sum1 += e1.posMm;
        sum2 += e2.posMm;
        n++;
      }
      char label[128];
      std::snprintf(label, sizeof label, "%s: %s", synth::profileName(p), d.name);
      std::printf("  %-76s %6.1f mm %6.1f mm\n", label, sum1 / std::max(1, n), sum2 / std::max(1, n));
    }
  }

  std::printf("\n6. The metric evaluation, on a fake metric result with known errors\n");
  {
    // Keyframes of the gentle orbit, expressed in a model frame that is rotated, shifted and
    // 3% too large, with "up" tilted 2 degrees from the truth.
    synth::MotionParams mp;
    mp.duration = duration;
    const synth::Trajectory tr(mp);
    const double eps = 0.03;
    const cv::Matx33d R0 = synth::expSO3(cv::Vec3d(0.3, -1.2, 0.5));
    const cv::Vec3d t0(0.4, -0.2, 1.0);
    std::vector<cv::Vec3d> est, gt, upCam;
    std::vector<sfm::Pose> estPoses;
    for (int i = 0; i < 40; i++) {
      const sfm::Pose T = tr.pose(i * duration / 40);
      const cv::Vec3d Cm = (1 + eps) * (R0.t() * (T.center() - t0));
      sfm::Pose E;
      E.R = T.R * R0;
      E.t = -(E.R * Cm);
      est.push_back(E.center());
      gt.push_back(T.center());
      estPoses.push_back(E);
      upCam.push_back(T.R * cv::Vec3d(0, 0, 1));
    }
    const cv::Vec3d upModel = R0.t() * (synth::expSO3(cv::Vec3d(2 * CV_PI / 180, 0, 0)) * cv::Vec3d(0, 0, 1));
    const eval::MetricEval me = eval::evalMetric(est, gt, estPoses, upModel, upCam);
    // With the right scale the rigid fit is exact.
    std::vector<cv::Vec3d> estTrue;
    for (const cv::Vec3d& c : est) estTrue.push_back(c * (1 / (1 + eps)));
    const eval::MetricEval exact = eval::evalMetric(estTrue, gt, estPoses, R0.t() * cv::Vec3d(0, 0, 1), upCam);
    char what[160];
    std::snprintf(what, sizeof what, "scale error %+.3f%% for a model 3%% too large", me.scaleErrPct);
    check(std::abs(me.scaleErrPct - 3) < 1e-6, what);
    std::snprintf(what, sizeof what, "gravity error %.3f deg for up tilted 2 deg", me.gravDeg);
    check(std::abs(me.gravDeg - 2) < 1e-6, what);
    std::snprintf(what, sizeof what, "rigid-only trajectory error %.1f mm with the 3%% scale error, %.6f mm without",
                  me.ateRmseMm, exact.ateRmseMm);
    check(me.ateRmseMm > 5 && exact.ateRmseMm < 1e-6 && exact.gravDeg < 1e-6, what);
    // The live pose read back from the frustum the scanner draws (same layout as scanner.cpp).
    sfm::Snapshot snap;
    snap.radius = 0.7f;
    const sfm::Pose live = estPoses[17];
    const double fx = 432, w = 640, h = 480, L = 0.15 * snap.radius;
    const double hx = 0.5 * w / fx * L, hy = 0.5 * h / fx * L;
    const cv::Matx33d Rt = live.R.t();
    const cv::Vec3d C = live.center();
    const cv::Vec3d c[4] = {Rt * cv::Vec3d(-hx, -hy, L) + C, Rt * cv::Vec3d(hx, -hy, L) + C,
                            Rt * cv::Vec3d(hx, hy, L) + C, Rt * cv::Vec3d(-hx, hy, L) + C};
    auto vtx = [](const cv::Vec3d& p, uint8_t r, uint8_t g, uint8_t b) {
      return sfm::Vertex{(float)p[0], (float)p[1], (float)p[2], r, g, b, 255};
    };
    for (int i = 1; i < 5; i++) {
      snap.lines.push_back(vtx(est[i - 1], 255, 190, 40));
      snap.lines.push_back(vtx(est[i], 255, 190, 40));
    }
    for (int i = 0; i < 4; i++) {
      snap.lines.push_back(vtx(C, 90, 220, 255));
      snap.lines.push_back(vtx(c[i], 90, 220, 255));
      snap.lines.push_back(vtx(c[i], 90, 220, 255));
      snap.lines.push_back(vtx(c[(i + 1) % 4], 90, 220, 255));
    }
    sfm::Pose back;
    const bool ok = eval::livePose(snap, back);
    std::snprintf(what, sizeof what, "live pose from the snapshot frustum: %.3f mm, %.4f deg off",
                  1000 * cv::norm(back.center() - live.center()), synth::angleDeg(back.R * live.R.t()));
    check(ok && cv::norm(back.center() - live.center()) < 1e-5 && synth::angleDeg(back.R * live.R.t()) < 1e-3, what);
  }

  // Dense stereo's disparity range against the rectified canvas. A pair whose depth range asks
  // for disparities past the canvas edge (a near outlier in the keyframe's depths) made OpenCV's
  // 3-way SGBM size its buffers from a negative width and throw (EuRoC V1_01, back-end delay 6).
  std::printf("\n7. Dense stereo range\n");
  {
    const int W = 640, H = 480;
    const sfm::Intrinsics K{450, 450, 320, 240};
    cv::Mat gi(H, W, CV_8U), gj;
    cv::RNG rng(7);
    rng.fill(gi, cv::RNG::UNIFORM, 0, 255);
    cv::GaussianBlur(gi, gi, cv::Size(5, 5), 1.0);
    // A fronto-parallel plane at z = 2 seen from camera j, B = 0.2 to the right of camera i:
    // disparity f B / z = 45 px, so j's image is i's shifted left by 45.
    const double B = 0.2, z = 2.0, dpx = K.fx * B / z;
    const cv::Mat shift(cv::Matx23d(1, 0, -dpx, 0, 1, 0));
    cv::warpAffine(gi, gj, shift, gi.size());
    sfm::Pose Pi, Pj;
    Pj.t = cv::Vec3d(-B, 0, 0);  // world-to-camera: centre at (+B, 0, 0)
    auto run = [&](double zNear, double zFar, cv::Mat& xyz, bool& threw) {
      threw = false;
      try {
        return sfm::stereoDepth(K, Pi, Pj, gi, gj, zNear, zFar, 192, xyz);
      } catch (const cv::Exception&) {
        threw = true;
        return false;
      }
    };
    auto medianZ = [](const cv::Mat& xyz) {
      std::vector<float> zs;
      for (int y = 0; y < xyz.rows; y++)
        for (int x = 0; x < xyz.cols; x++)
          if (xyz.at<cv::Vec3f>(y, x)[2] > 0) zs.push_back(xyz.at<cv::Vec3f>(y, x)[2]);
      if (zs.empty()) return 0.0;
      std::nth_element(zs.begin(), zs.begin() + zs.size() / 2, zs.end());
      return (double)zs[zs.size() / 2];
    };
    cv::Mat xyz;
    bool threw;
    bool ok = run(1.0, 4.0, xyz, threw);
    char what[200];
    std::snprintf(what, sizeof what, "ordinary range (disparity 22-90 px): plane at %.3f m, true %.3f", ok ? medianZ(xyz) : 0.0, z);
    check(ok && !threw && std::abs(medianZ(xyz) - z) < 0.02 * z, what);
    ok = run(0.02, 4.0, xyz, threw);  // f B / zNear = 4500 px, far past the 640 px canvas
    std::snprintf(what, sizeof what, "near end past the canvas edge: no exception, %s", ok ? "range cut at the edge" : "pair skipped");
    check(!threw, what);
    ok = run(0.02, 0.05, xyz, threw);  // even the far end (1800 px) is past it
    check(!threw && !ok, "whole range past the canvas edge: no exception, pair skipped");
  }

  // Dense chunks (S1): what a viewer builds from a snapshot's chunks and float matrices is the
  // cloud savePly writes, and a transform of the map moves the matrices only. A short gentle run
  // reaches Metric (so the map has been transformed already); then the map is transformed once
  // more by hand.
  std::printf("\n8. Dense chunks and the viewer\n");
  {
    const std::string exe = argv[0];
    const size_t slash = exe.find_last_of('/');
    const std::string cache = (slash == std::string::npos ? std::string(".") : exe.substr(0, slash)) + "/frame-cache";
    scenario::Spec spec;
    spec.name = "selfcheck-chunks";
    scenario::Options o;
    o.cacheDir = cache;
    o.verbose = false;
    scenario::ensureFrames(spec, cache, false);
    char what[240];
    o.atEnd = [&](sfm::Scanner& sc) {
      // The viewer's arithmetic: float model matrix times float vertex, as the vertex shader does.
      auto viewerCloud = [](const sfm::Snapshot& sn) {
        std::vector<cv::Vec3f> out;
        if (sn.points)
          for (const sfm::Vertex& v : *sn.points) out.emplace_back(v.x, v.y, v.z);
        for (const sfm::DenseChunk& c : sn.dense) {
          const float* m = c.model;
          for (const sfm::Vertex& v : *c.v)
            out.emplace_back(m[0] * v.x + m[4] * v.y + m[8] * v.z + m[12], m[1] * v.x + m[5] * v.y + m[9] * v.z + m[13],
                             m[2] * v.x + m[6] * v.y + m[10] * v.z + m[14]);
        }
        return out;
      };
      auto readPly = [](const std::string& path, std::vector<cv::Vec3f>& pts) {
        std::ifstream f(path, std::ios::binary);
        std::string line;
        size_t n = 0;
        while (std::getline(f, line) && line != "end_header")
          if (line.rfind("element vertex ", 0) == 0) n = std::stoul(line.substr(15));
        pts.resize(n);
        for (size_t i = 0; i < n; i++) {
          char b[15];
          if (!f.read(b, 15)) return false;
          std::memcpy(&pts[i][0], b, 12);
        }
        return true;
      };
      // Largest |a - b| / (|b| + 1 m) over the cloud; -1 if the counts differ.
      auto worst = [](const std::vector<cv::Vec3f>& a, const std::vector<cv::Vec3f>& b) {
        if (a.size() != b.size()) return -1.0;
        double w = 0;
        for (size_t i = 0; i < a.size(); i++)
          w = std::max(w, cv::norm(cv::Vec3d(a[i]) - cv::Vec3d(b[i])) / (cv::norm(cv::Vec3d(b[i])) + 1));
        return w;
      };
      auto hash = [](const std::vector<sfm::Vertex>& v) {
        uint64_t h = 1469598103934665603ull;
        const unsigned char* p = reinterpret_cast<const unsigned char*>(v.data());
        for (size_t i = 0; i < v.size() * sizeof(sfm::Vertex); i++) h = (h ^ p[i]) * 1099511628211ull;
        return h;
      };
      auto epochsAgree = [](const sfm::Snapshot& sn) {
        for (const sfm::DenseChunk& c : sn.dense)
          if (c.epoch != sn.mapEpoch) return false;
        return true;
      };
      // The live pose relative to the newest keyframe, from the snapshot's frustum.
      auto liveRel = [&](const sfm::Snapshot& sn, sfm::Pose& rel) {
        sfm::Pose live;
        const auto kfs = sc.keyframePoses();
        if (kfs.empty() || !eval::livePose(sn, live)) return false;
        const sfm::Pose& K = kfs.back().second;
        rel.R = live.R * K.R.t();
        rel.t = live.t - rel.R * K.t;
        return true;
      };
      auto plyCheck = [&](const sfm::Snapshot& sn, const char* when) {
        const std::string path = cache + "/selfcheck-chunks.ply";
        std::vector<cv::Vec3f> ply;
        const bool ok = sc.savePly(path) && readPly(path, ply);
        std::remove(path.c_str());
        const double w = ok ? worst(viewerCloud(sn), ply) : -1;
        std::snprintf(what, sizeof what, "%s: viewer cloud from %zu chunk matrices vs savePly, %zu points: worst %.2g of |X| + 1 m",
                      when, sn.dense.size(), ply.size(), w);
        check(ok && w >= 0 && w <= 1e-5, what);
      };

      const auto s0 = sc.snapshot();
      size_t frozen = 0;
      for (const sfm::DenseChunk& c : s0->dense) frozen += c.v.use_count() > 1;
      std::snprintf(what, sizeof what, "end of the run: metric %d, map transformed %llu times, %zu dense chunks, %d dense points",
                    (int)s0->metric, (unsigned long long)s0->mapEpoch, s0->dense.size(), s0->numDense);
      check(s0->metric && s0->mapEpoch > 0 && s0->dense.size() > 10 && s0->numDense > 0, what);
      check(epochsAgree(*s0), "(1) every chunk's matrix belongs to the snapshot's map epoch");
      plyCheck(*s0, "before");

      std::vector<std::pair<const void*, uint64_t>> before;
      for (const sfm::DenseChunk& c : s0->dense) before.emplace_back(c.v.get(), hash(*c.v));
      sfm::Pose rel0, rel1;
      const bool haveRel0 = liveRel(*s0, rel0);
      const std::vector<cv::Vec3f> view0 = viewerCloud(*s0);

      const double sT = 1.05;
      const cv::Matx33d RT = synth::expSO3(cv::Vec3d(0.1, -0.05, 0.15));
      sc.testTransform(sT, RT);
      const auto s1 = sc.snapshot();
      std::snprintf(what, sizeof what, "transform s %.2f, %.1f deg: map epoch %llu -> %llu, poses version %llu -> %llu", sT,
                    synth::angleDeg(RT), (unsigned long long)s0->mapEpoch, (unsigned long long)s1->mapEpoch,
                    (unsigned long long)s0->posesVersion, (unsigned long long)s1->posesVersion);
      check(s1->mapEpoch == s0->mapEpoch + 1 && s1->posesVersion != s0->posesVersion, what);
      check(epochsAgree(*s1), "(1) after it, every chunk's matrix belongs to the new epoch");

      bool same = s1->dense.size() == s0->dense.size(), versions = same;
      size_t changedBytes = 0;
      for (size_t i = 0; same && i < s1->dense.size(); i++) {
        const sfm::DenseChunk &a = s0->dense[i], &b = s1->dense[i];
        if (a.keyframe != b.keyframe || b.v.get() != before[i].first || hash(*b.v) != before[i].second) same = false;
        if (a.version != b.version) {
          versions = false;
          changedBytes += b.v->size() * sizeof(sfm::Vertex);
        }
      }
      std::snprintf(what, sizeof what, "(3) %zu chunks (%zu shared with the map) keep their vectors and bytes across it", s1->dense.size(), frozen);
      check(same, what);
      std::snprintf(what, sizeof what, "no chunk changes version: %zu dense bytes for a viewer to upload", changedBytes);
      check(versions && changedBytes == 0, what);

      const bool haveRel1 = liveRel(*s1, rel1);
      const double dRot = haveRel0 && haveRel1 ? synth::angleDeg(rel1.R * rel0.R.t()) : -1;
      const double dT = haveRel0 && haveRel1 ? cv::norm(rel1.t - sT * rel0.t) : -1;
      std::snprintf(what, sizeof what, "(2) live camera relative to the newest keyframe: %.4f deg, %.4f mm off (translation x s)", dRot,
                    1000 * dT);
      check(haveRel0 && haveRel1 && dRot < 5e-3 && dT < 1e-4 * (1 + cv::norm(rel0.t)), what);

      // The viewer's cloud moves with the map: X' = s R X.
      std::vector<cv::Vec3f> moved;
      for (const cv::Vec3f& X : view0) moved.push_back(cv::Vec3f(sT * (RT * cv::Vec3d(X))));
      const double w = worst(viewerCloud(*s1), moved);
      std::snprintf(what, sizeof what, "viewer cloud after it is s R times the one before: worst %.2g of |X| + 1 m", w);
      check(w >= 0 && w <= 1e-5, what);
      plyCheck(*s1, "after");

      // S4a: a global mapper pass applied (delta apply) is a transform of the same kind: it bumps
      // mapEpoch once, leaves every dense chunk's vertices untouched (only the matrices move)
      // and moves the viewer's cloud by exactly the pass's similarity.
      std::vector<std::pair<const void*, uint64_t>> before2;
      for (const sfm::DenseChunk& c : s1->dense) before2.emplace_back(c.v.get(), hash(*c.v));
      const std::vector<cv::Vec3f> view1 = viewerCloud(*s1);
      sfm::Pose relA;
      const bool haveRelA = liveRel(*s1, relA);
      const double sM = 0.97;
      const cv::Matx33d RM = synth::expSO3(cv::Vec3d(-0.04, 0.08, 0.02));
      const cv::Vec3d tM(0.3, -0.1, 0.05);
      const bool applied = sc.testMapperApply(sM, RM, tM);
      const auto s2 = sc.snapshot();
      std::snprintf(what, sizeof what, "mapper apply s %.2f, %.1f deg, %.0f mm: map epoch %llu -> %llu (once), poses version changes",
                    sM, synth::angleDeg(RM), 1000 * cv::norm(tM), (unsigned long long)s1->mapEpoch,
                    (unsigned long long)s2->mapEpoch);
      check(applied && s2->mapEpoch == s1->mapEpoch + 1 && s2->posesVersion != s1->posesVersion, what);
      check(epochsAgree(*s2), "after the apply, every chunk's matrix belongs to the new epoch");
      bool same2 = s2->dense.size() == s1->dense.size(), versions2 = same2;
      for (size_t i = 0; same2 && i < s2->dense.size(); i++) {
        const sfm::DenseChunk &a = s1->dense[i], &b = s2->dense[i];
        if (a.keyframe != b.keyframe || b.v.get() != before2[i].first || hash(*b.v) != before2[i].second) same2 = false;
        if (a.version != b.version) versions2 = false;
      }
      std::snprintf(what, sizeof what, "the apply leaves all %zu dense chunks' vectors, bytes and versions untouched", s2->dense.size());
      check(same2 && versions2, what);
      std::vector<cv::Vec3f> moved2;
      for (const cv::Vec3f& X : view1) moved2.push_back(cv::Vec3f(sM * (RM * cv::Vec3d(X)) + tM));
      const double w2 = worst(viewerCloud(*s2), moved2);
      std::snprintf(what, sizeof what, "viewer cloud after the apply is s R X + t of the one before: worst %.2g of |X| + 1 m", w2);
      check(w2 >= 0 && w2 <= 1e-5, what);
      sfm::Pose relB;
      const bool haveRelB = liveRel(*s2, relB);
      const double dRot2 = haveRelA && haveRelB ? synth::angleDeg(relB.R * relA.R.t()) : -1;
      const double dT2 = haveRelA && haveRelB ? cv::norm(relB.t - sM * relA.t) : -1;
      std::snprintf(what, sizeof what, "(2) live camera relative to the newest keyframe after the apply: %.4f deg, %.4f mm off", dRot2,
                    1000 * dT2);
      check(haveRelA && haveRelB && dRot2 < 5e-3 && dT2 < 1e-4 * (1 + cv::norm(relA.t)), what);
      plyCheck(*s2, "after the apply");

      // S4a: a pass that ran while the map was transformed (a refinement during the pass) is
      // moved with the map before it is applied (7552d01). The expected map is computed here from
      // the map before the job copy: the transforms alone for an identity pass (bitwise), and
      // the transforms after the pass's similarity for a known one (to 1e-9 of |X| + 1 m).
      // Dense chunks: one epoch per transform plus one for the apply; no bytes change.
      auto inFlightCase = [&](const char* name, double sP, const cv::Matx33d& RP, const cv::Vec3d& tP,
                              const std::vector<std::pair<double, cv::Matx33d>>& T, bool identity) {
        const auto sa = sc.snapshot();
        const auto kfA = sc.keyframePoses();
        const auto ptA = sc.mapObservations();
        std::vector<std::pair<const void*, uint64_t>> denseA;
        for (const sfm::DenseChunk& c : sa->dense) denseA.emplace_back(c.v.get(), hash(*c.v));
        sfm::Sim3 S;
        S.identity = false;
        S.s = sP;
        S.R = RP;
        S.t = tP;
        std::vector<sfm::Pose> kfE;
        std::vector<cv::Vec3d> ptE;
        for (const auto& k : kfA) {
          sfm::Pose P = identity ? k.second : S.apply(k.second);
          for (const auto& t : T) {
            P.R = P.R * t.second.t();
            P.t *= t.first;
          }
          kfE.push_back(P);
        }
        for (const auto& m : ptA) {
          cv::Vec3d X = identity ? m.X : S.apply(m.X);
          for (const auto& t : T) X = t.first * (t.second * X);
          ptE.push_back(X);
        }
        const bool applied = sc.testMapperApply(sP, RP, tP, T);
        const auto sb = sc.snapshot();
        const auto kfB = sc.keyframePoses();
        const auto ptB = sc.mapObservations();
        bool countsOk = applied && kfB.size() == kfA.size() && ptB.size() == ptA.size();
        size_t kfExact = 0, ptExact = 0;
        double kfWorst = 0, ptWorst = 0;
        for (size_t k = 0; countsOk && k < kfB.size(); k++) {
          const sfm::Pose &b = kfB[k].second, &e = kfE[k];
          kfExact += b.R == e.R && b.t == e.t;
          const double dc = cv::norm(b.center() - e.center()) / (cv::norm(e.center()) + 1);
          kfWorst = std::max({kfWorst, dc, synth::angleDeg(b.R * e.R.t()) * CV_PI / 180});
        }
        for (size_t i = 0; countsOk && i < ptB.size(); i++) {
          ptExact += ptB[i].X == ptE[i];
          ptWorst = std::max(ptWorst, cv::norm(ptB[i].X - ptE[i]) / (cv::norm(ptE[i]) + 1));
        }
        if (identity) {
          std::snprintf(what, sizeof what, "%s: %zu/%zu keyframe poses and %zu/%zu points bitwise equal to the transform(s) alone",
                        name, kfExact, kfB.size(), ptExact, ptB.size());
          check(countsOk && kfExact == kfB.size() && ptExact == ptB.size(), what);
        } else {
          std::snprintf(what, sizeof what, "%s: keyframes and points are the transform(s) after the pass's similarity: worst %.2g "
                        "(keyframes) and %.2g (points) of |X| + 1 m, rad; limit 1e-9", name, kfWorst, ptWorst);
          check(countsOk && kfWorst <= 1e-9 && ptWorst <= 1e-9, what);
        }
        bool dense = sb->dense.size() == sa->dense.size();
        size_t changed = 0;
        for (size_t i = 0; dense && i < sb->dense.size(); i++) {
          const sfm::DenseChunk &a = sa->dense[i], &b = sb->dense[i];
          if (a.keyframe != b.keyframe || b.v.get() != denseA[i].first || hash(*b.v) != denseA[i].second) dense = false;
          if (a.version != b.version) changed += b.v->size() * sizeof(sfm::Vertex);
        }
        std::snprintf(what, sizeof what, "%s: map epoch %llu -> %llu (%zu transform(s) + the apply); %zu dense chunks keep vectors "
                      "and bytes, %zu dense bytes to upload", name, (unsigned long long)sa->mapEpoch,
                      (unsigned long long)sb->mapEpoch, T.size(), sb->dense.size(), changed);
        check(sb->mapEpoch == sa->mapEpoch + T.size() + 1 && dense && changed == 0 && epochsAgree(*sb), what);
        plyCheck(*sb, name);
      };
      const std::pair<double, cv::Matx33d> T1(sT, RT), T2(0.98, synth::expSO3(cv::Vec3d(-0.03, 0.06, -0.02)));
      inFlightCase("(a) identity pass, one transform in flight", 1.0, cv::Matx33d::eye(), cv::Vec3d(0, 0, 0), {T1}, true);
      inFlightCase("(b) known pass, one transform in flight", sM, RM, tM, {T1}, false);
      inFlightCase("(c) known pass, two transforms in flight", sM, RM, tM, {T1, T2}, false);
      inFlightCase("(d) identity pass, two transforms in flight", 1.0, cv::Matx33d::eye(), cv::Vec3d(0, 0, 0), {T1, T2}, true);
    };
    scenario::run(spec, o);
  }

  // S2.5: the loss guard's state follows a transform of the map. A gentle run blacked out for a
  // second after reaching Metric; twice in the blackout a candidate pose is judged, the map is
  // transformed, and the same candidate moved with it is judged again. The rotation check and the
  // bias measurement must not change. The position check must not change under a rotation (s 1,
  // 10.7 deg); under a scale change (s 1.05, as in 8) it is only reported: the IMU's prediction is
  // in metres whatever the map's scale, so a scaled map is no longer consistent with it.
  std::printf("\n9. Loss guard across a map transform (S2.5)\n");
  {
    const std::string exe = argv[0];
    const size_t slash = exe.find_last_of('/');
    const std::string cache = (slash == std::string::npos ? std::string(".") : exe.substr(0, slash)) + "/frame-cache";
    scenario::Spec spec;
    spec.name = "selfcheck-guard";
    spec.blackA = 150;
    spec.blackB = 180;
    scenario::Options o;
    o.cacheDir = cache;
    o.verbose = false;
    scenario::ensureFrames(spec, cache, false);
    const cv::Matx33d RT = synth::expSO3(cv::Vec3d(0.1, -0.05, 0.15));
    const double sT[2] = {1.0, 1.05};
    const int at[2] = {160, 170};
    sfm::Scanner::GuardProbe pr[2];
    bool probed[2] = {false, false};
    o.afterFrame = [&](sfm::Scanner& sc, int k) {
      for (int i = 0; i < 2; i++)
        if (k == at[i] && !probed[i]) probed[i] = sc.testGuardAcrossTransform(sT[i], RT, &pr[i]);
    };
    scenario::run(spec, o);
    char what[300];
    for (int i = 0; i < 2; i++) {
      const sfm::Scanner::GuardProbe& p = pr[i];
      std::snprintf(what, sizeof what, "transform s %.2f, %.1f deg at frame %d, %.2f s into a loss:", sT[i], synth::angleDeg(RT), at[i],
                    p.lossS);
      check(probed[i], what);
      std::snprintf(what, sizeof what, "  rotation innovation %.6f -> %.6f deg (sigma %.4f -> %.4f), bias measurement %.6f -> %.6f rad/s",
                    p.rotDeg[0], p.rotDeg[1], p.rotSigDeg[0], p.rotSigDeg[1], p.sbg[0], p.sbg[1]);
      check(probed[i] && p.rotDeg[0] > 2 && std::abs(p.rotDeg[1] - p.rotDeg[0]) < 1e-6 &&
                std::abs(p.rotSigDeg[1] - p.rotSigDeg[0]) < 1e-9 && p.sbg[0] > 0 && std::abs(p.sbg[1] - p.sbg[0]) < 1e-9,
            what);
      if (sT[i] != 1) {  // reported, not checked
        std::printf("  info position innovation %.4f -> %.4f cm, sigma %.4f -> %.4f cm (a scale change)\n", p.posCm[0], p.posCm[1],
                    p.posSigCm[0], p.posSigCm[1]);
        continue;
      }
      std::snprintf(what, sizeof what, "  position innovation %.6f -> %.6f cm, sigma %.6f -> %.6f cm", p.posCm[0], p.posCm[1],
                    p.posSigCm[0], p.posSigCm[1]);
      check(probed[i] && p.posCm[0] > 1 && std::abs(p.posCm[1] - p.posCm[0]) <= 1e-6 * p.posCm[0] &&
                std::abs(p.posSigCm[1] - p.posSigCm[0]) <= 1e-6 * p.posSigCm[0],
            what);
    }
  }

  std::printf("\nS4a revisit detector (core/revisit.hpp) on a hand-built map\n");
  {
    // 60 keyframes along x looking at a wall of points 2 m ahead: 0-29 go out, 30-59 come back
    // over the same places. Each keyframe sees the wall points within 1.5 m of its x (its view). The return
    // leg either re-observes the outbound points (associated) or has its own copies (not).
    auto build = [](bool shareIds, sfm::RevisitInput* in) {
      in->K.fx = in->K.fy = 400;
      in->K.cx = 319.5;
      in->K.cy = 239.5;
      in->size = cv::Size(640, 480);
      const int nw = 120;
      for (int copy = 0; copy < 2; copy++)
        for (int q = 0; q < nw; q++) in->X.push_back(cv::Vec3d(-0.5 + 3.5 * q / (nw - 1), 0.3 * ((q * 7) % 5 - 2), 2.0));
      for (int k = 0; k < 60; k++) {
        const double x = k < 30 ? 0.1 * k : 0.1 * (59 - k);
        sfm::Pose P;
        P.t = cv::Vec3d(-x, 0, 0);  // R = I: camera at (x, 0, 0) looking along +z
        in->poses.push_back(P);
        std::vector<int> ids;
        for (int q = 0; q < nw; q++)
          if (std::abs(in->X[q][0] - x) < 1.5) ids.push_back(k < 30 || shareIds ? q : q + nw);
        in->points.push_back(ids);
      }
    };
    sfm::RevisitInput un, as;
    build(false, &un);
    build(true, &as);
    const sfm::RevisitReport ru = sfm::detectRevisits(un), ra = sfm::detectRevisits(as);
    char what[200];
    std::snprintf(what, sizeof what, "return leg on its own points: %d unassociated, %d associated pairs, refused",
                  ru.unassociated, ru.associated);
    check(ru.unassociated >= 3 && ru.associated == 0 && ru.refuse, what);
    std::snprintf(what, sizeof what, "return leg on the outbound points: %d associated, %d unassociated, eligible", ra.associated,
                  ra.unassociated);
    check(ra.associated == ru.unassociated && ra.unassociated == 0 && !ra.refuse, what);
    bool near24 = true;
    for (const auto& p : ru.pairs) near24 = near24 && p.j - p.i > 24 && p.distance < 1.0;
    check(near24, "every pair is more than 24 keyframes apart and within half the 2 m depth");
    sfm::RevisitInput turned = un;
    for (int k = 30; k < 60; k++) {
      const double a = 50 * CV_PI / 180;  // the return leg looks 50 deg away: no pair
      const cv::Vec3d C = turned.poses[k].center();
      turned.poses[k].R = cv::Matx33d(std::cos(a), 0, -std::sin(a), 0, 1, 0, std::sin(a), 0, std::cos(a));
      turned.poses[k].t = -(turned.poses[k].R * C);
    }
    check(sfm::detectRevisits(turned).pairs.empty(), "return leg looking 50 deg away: no pair (axis limit 40 deg)");
  }

  std::printf("\nS4a mapper delta apply (core/mapper.hpp, applyMapperResult)\n");
  {
    // A job of 8 keyframes (ks 7); the map has 3 keyframes after ks and points
    // the job never saw, and since the copy the local adjustment moved keyframes 6 and 7 (pose
    // and velocity), their points and one of the extra points.
    sfm::MapperJob job;
    job.ks = 7;
    auto rot = [](const cv::Vec3d& w) {
      cv::Matx33d R;
      cv::Rodrigues(w, R);
      return R;
    };
    sfm::MapperMap map0;
    for (int k = 0; k < 11; k++) {
      sfm::Pose P;
      P.R = rot(cv::Vec3d(0.05 * k, 0.3 - 0.02 * k, 0.01 * k * k));
      P.t = -(P.R * cv::Vec3d(0.2 * k, 0.05 * std::sin(k), 0.01 * k));
      const cv::Vec3d v(0.4, 0.1 * std::cos(k), -0.03 * k), bg(1e-3 * k, -2e-3, 3e-4), ba(0.02, -0.01 * k, 0.005);
      map0.poses.push_back(P);
      map0.v.push_back(v);
      map0.bg.push_back(bg);
      map0.ba.push_back(ba);
      if (k <= job.ks) job.kfs.push_back({0.1 * k, P, v, bg, ba, true});
    }
    for (int p = 0; p < 72; p++) {
      const int k0 = p % 11;  // in front of keyframe k0, 2-3 m away
      const sfm::Pose& P = map0.poses[k0];
      const cv::Vec3d Xc(0.4 * std::sin(1.7 * p), 0.3 * std::cos(2.3 * p), 2 + 0.5 * std::sin(0.9 * p));
      map0.X.push_back(P.R.t() * (Xc - P.t));
      map0.refKf.push_back(k0 <= job.ks ? k0 : -1);
      if (p < 60 && k0 <= job.ks) {
        job.pointId.push_back(p);
        job.X.push_back(map0.X[p]);
        std::vector<std::pair<int, cv::Point2f>> o;
        for (int k = std::max(0, k0 - 1); k <= std::min(job.ks, k0 + 1); k++) o.push_back({k, cv::Point2f(0, 0)});
        job.obs.push_back(o);
      }
    }
    for (int k : {6, 7}) {
      map0.poses[k].t += cv::Vec3d(1e-3, -2e-3, 5e-4);
      map0.poses[k].R = rot(cv::Vec3d(2e-3, 0, -1e-3)) * map0.poses[k].R;
      map0.v[k] += cv::Vec3d(0.01, 0, 0);
    }
    for (size_t j = 0; j < job.pointId.size(); j++)
      if (job.obs[j].back().first >= 6) map0.X[job.pointId[j]] += cv::Vec3d(-1e-3, 1e-3, 2e-3);
    map0.X[70] += cv::Vec3d(3e-3, 0, 0);
    auto copyResult = [&] {
      sfm::MapperResult r;
      r.solved = true;
      for (const auto& f : job.kfs) {
        r.poses.push_back(f.pose);
        r.v.push_back(f.v);
        r.bg.push_back(f.bg);
        r.ba.push_back(f.ba);
      }
      r.X = job.X;
      return r;
    };
    auto same = [](const cv::Vec3d& a, const cv::Vec3d& b) { return std::memcmp(&a, &b, sizeof a) == 0; };
    auto samePose = [](const sfm::Pose& a, const sfm::Pose& b) {
      return std::memcmp(&a.R, &b.R, sizeof a.R) == 0 && std::memcmp(&a.t, &b.t, sizeof a.t) == 0;
    };
    {
      sfm::MapperMap m = map0;
      const sfm::MapperApplied a = sfm::applyMapperResult(job, copyResult(), &m);
      bool ok = true;
      for (size_t k = 0; k < m.poses.size(); k++)
        ok = ok && samePose(m.poses[k], map0.poses[k]) && same(m.v[k], map0.v[k]) && same(m.bg[k], map0.bg[k]) &&
             same(m.ba[k], map0.ba[k]);
      for (size_t p = 0; p < m.X.size(); p++) ok = ok && same(m.X[p], map0.X[p]);
      for (double f : a.denseScale) ok = ok && f == 1.0;
      char what[200];
      std::snprintf(what, sizeof what, "mapper result == copy: map bitwise unchanged (%d keyframes kept, %d points kept, %d moved)",
                    a.kfKept, a.ptKept, a.ptMoved + a.ptDelta + a.ptMapper);
      check(ok && a.kfKept == 8 && a.ptMoved + a.ptDelta + a.ptMapper == 0, what);
    }
    {
      // The mapper returns the copy moved by a known similarity S: everything, including what
      // the local adjustment moved since the copy and what the job never saw, moves by S.
      sfm::Sim3 S;
      S.identity = false;
      S.s = 1.37;
      S.R = rot(cv::Vec3d(0.2, -0.25, 0.1));
      S.t = cv::Vec3d(0.5, -0.2, 1.1);
      sfm::MapperResult r = copyResult();
      for (size_t k = 0; k < r.poses.size(); k++) {
        r.poses[k] = S.apply(r.poses[k]);
        r.v[k] = S.turn(r.v[k]);
      }
      for (auto& X : r.X) X = S.apply(X);
      sfm::MapperMap m = map0;
      const sfm::MapperApplied a = sfm::applyMapperResult(job, r, &m);
      double worstR = 0, worstT = 0, worstV = 0, worstX = 0, worstF = 0;
      auto rel = [](const cv::Vec3d& a, const cv::Vec3d& b) { return cv::norm(a - b) / std::max(cv::norm(b), 1e-300); };
      for (size_t k = 0; k < m.poses.size(); k++) {
        const sfm::Pose e = S.apply(map0.poses[k]);
        worstR = std::max(worstR, cv::norm(cv::Mat(m.poses[k].R - e.R), cv::NORM_INF));
        worstT = std::max(worstT, rel(m.poses[k].t, e.t));
        worstV = std::max(worstV, rel(m.v[k], S.turn(map0.v[k])));
        worstF = std::max(worstF, std::abs(a.denseScale[k] / S.s - 1));
      }
      for (size_t p = 0; p < m.X.size(); p++) worstX = std::max(worstX, rel(m.X[p], S.apply(map0.X[p])));
      bool biases = true;
      for (size_t k = 0; k < m.poses.size(); k++) biases = biases && same(m.bg[k], map0.bg[k]) && same(m.ba[k], map0.ba[k]);
      char what[300];
      std::snprintf(what, sizeof what,
                    "known similarity (x1.37, 20 deg, 1.2 m): keyframes %d mapper / %d delta / %d after, points %d/%d/%d; "
                    "worst relative error R %.1e t %.1e v %.1e X %.1e dense %.1e (<= 1e-12)",
                    a.kfMapper, a.kfDelta, a.kfAfter, a.ptMapper, a.ptDelta, a.ptMoved, worstR, worstT, worstV, worstX, worstF);
      check(a.kfMapper == 6 && a.kfDelta == 2 && a.kfAfter == 3 && a.ptDelta > 0 && a.ptMoved == 72 - (int)job.pointId.size() &&
                std::max({worstR, worstT, worstV, worstX, worstF}) <= 1e-12 && biases,
            what);
    }
  }

  std::printf("\n%s\n", failures ? "SELF-CHECK FAILED" : "self-check passed");
  return failures ? 1 : 0;
}
