// Fills a map dump (mapdump.hpp) from a finished scanner: read-only accessors only.
#include "mapdump_scan.hpp"

#include <cstdio>
#include <cstdlib>

namespace mapdump {

Dump fromScanner(const sfm::Scanner& sc, const sfm::Config& cfg, const sfm::Intrinsics& K, cv::Size size,
                 const std::string& name, const std::vector<synth::ImuSample>& gyro,
                 const std::vector<synth::ImuSample>& accel, const std::function<bool(int, sfm::Pose*)>& truthOfFrame) {
  Dump d;
  d.name = name;
  d.width = size.width;
  d.height = size.height;
  d.K = K;
  d.R_cam_imu = cfg.imu.R_cam_imu;
  d.p_cam_imu = cfg.imu.p_cam_imu;
  d.gyroNoise = cfg.imu.gyroNoise;
  d.accelNoise = cfg.imu.accelNoise;
  d.gyroBiasWalk = cfg.imu.gyroBiasWalk;
  d.accelBiasWalk = cfg.imu.accelBiasWalk;
  d.gravity = cfg.imu.gravity;
  // As the scanner sets its VI-BA (scanner.cpp buildViBA): thresholds scale with the width.
  const double s = size.width / 640.0;
  d.huberPx = cfg.baHuberPx * s;
  d.pixelSigma = 1.0 * s;  // kViPixelSigma
  const sfm::InertialStatus ist = sc.inertialStatus();
  d.td = ist.td;
  d.metric = ist.state == sfm::InertialState::Metric;
  d.windowGravity = ist.windowGravity;
  // The scanner's model at the end: a lever arm fitted at initialisation replaces the configured
  // (zero) one in its VI-BA, so the dump carries that one.
  if (ist.leverArmFitted) d.p_cam_imu = ist.leverArm;
  d.mapperOn = ist.mapperOn;
  d.mapperPasses = ist.mapperPasses;
  d.mapperApplied = ist.mapperApplied;
  d.mapperRefused = ist.mapperRefused;
  d.mapperRejected = ist.mapperRejected;
  d.mapperHold = ist.mapperHold;
  d.mapEpoch = (long long)ist.mapEpoch;
  if (auto snap = sc.snapshot()) {
    d.sparseShown = snap->numSparse;
    d.dense = snap->numDense;
    d.up = cv::Vec3d(snap->up[0], snap->up[1], snap->up[2]);
  }
  const auto kp = sc.keyframePoses();
  const auto ks = sc.keyframeStates();
  for (size_t i = 0; i < kp.size(); i++) {
    Keyframe k;
    k.frame = kp[i].first;
    k.pose = kp[i].second;
    if (i < ks.size()) {
      k.t = ks[i].t;
      k.v = ks[i].v;
      k.bg = ks[i].bg;
      k.ba = ks[i].ba;
      k.hasState = ks[i].hasState;
      k.link = ks[i].link;
      k.linkT0 = ks[i].linkT0;
      k.linkT1 = ks[i].linkT1;
    }
    if (truthOfFrame) k.hasTruth = truthOfFrame(k.frame, &k.truth);
    d.kfs.push_back(k);
  }
  for (const auto& m : sc.mapObservations()) {
    Point p;
    p.X = m.X;
    for (const auto& o : m.obs) {
      p.kf.push_back(o.first);
      p.px.push_back(o.second);
    }
    d.pts.push_back(std::move(p));
  }
  // Raw IMU over the keyframes' span (plus a second each side), on the scanner's clock.
  double t0 = 1e300, t1 = -1e300;
  for (const Keyframe& k : d.kfs)
    if (k.t >= 0) {
      t0 = std::min(t0, k.t + d.td - 1);
      t1 = std::max(t1, k.t + d.td + 1);
    }
  for (const auto& x : gyro)
    if (x.t >= t0 && x.t <= t1) d.gyro.push_back({x.t, x.v});
  for (const auto& x : accel)
    if (x.t >= t0 && x.t <= t1) d.accel.push_back({x.t, x.v});
  return d;
}

void dumpIfAsked(const std::string& name, const std::function<Dump()>& make) {
  const char* e = std::getenv("SFM_DUMPMAP");
  if (!e || !*e) return;
  std::string path = e;
  const size_t at = path.find("{name}");
  if (at != std::string::npos) path.replace(at, 6, name);
  const Dump d = make();
  if (save(path, d))
    std::printf("map dump: %s (%zu keyframes, %zu points, %zu gyro + %zu accel samples)\n", path.c_str(), d.kfs.size(),
                d.pts.size(), d.gyro.size(), d.accel.size());
  else
    std::fprintf(stderr, "map dump: cannot write %s\n", path.c_str());
}

}  // namespace mapdump
