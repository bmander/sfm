#include "mapdump.hpp"

#include <cstdio>
#include <fstream>
#include <sstream>

namespace mapdump {
namespace {

bool fail(std::string* err, const std::string& m) {
  if (err) *err = m;
  return false;
}

void readPose(std::istream& is, sfm::Pose& P) {
  for (int i = 0; i < 9; i++) is >> P.R.val[i];
  for (int i = 0; i < 3; i++) is >> P.t[i];
}

void writePose(FILE* f, const sfm::Pose& P) {
  for (int i = 0; i < 9; i++) std::fprintf(f, " %.12g", P.R.val[i]);
  for (int i = 0; i < 3; i++) std::fprintf(f, " %.12g", P.t[i]);
}

}  // namespace

bool load(const std::string& path, Dump& d, std::string* err) {
  std::ifstream f(path);
  if (!f) return fail(err, "cannot open " + path);
  d = Dump();
  std::string line, tag;
  if (!std::getline(f, line) || line.rfind("sfm-mapdump 1", 0) != 0) return fail(err, path + ": not an sfm-mapdump 1 file");
  bool ended = false;
  while (std::getline(f, line)) {
    std::istringstream is(line);
    if (!(is >> tag)) continue;
    if (tag == "pt") {
      Point p;
      int n = 0;
      is >> p.X[0] >> p.X[1] >> p.X[2] >> n;
      for (int i = 0; i < n; i++) {
        int k;
        float u, v;
        is >> k >> u >> v;
        p.kf.push_back(k);
        p.px.emplace_back(u, v);
      }
      if (!is) return fail(err, "bad point line: " + line.substr(0, 80));
      d.pts.push_back(std::move(p));
    } else if (tag == "g" || tag == "a") {
      Sample s;
      is >> s.t >> s.v[0] >> s.v[1] >> s.v[2];
      (tag == "g" ? d.gyro : d.accel).push_back(s);
    } else if (tag == "kf") {
      Keyframe k;
      int i;
      is >> i >> k.frame >> k.t;
      readPose(is, k.pose);
      int hs;
      is >> k.v[0] >> k.v[1] >> k.v[2] >> k.bg[0] >> k.bg[1] >> k.bg[2] >> k.ba[0] >> k.ba[1] >> k.ba[2] >> hs >> k.link >>
          k.linkT0 >> k.linkT1;
      k.hasState = hs != 0;
      if (!is || i != (int)d.kfs.size()) return fail(err, "bad keyframe line: " + line.substr(0, 80));
      d.kfs.push_back(k);
    } else if (tag == "truth") {
      int i;
      is >> i;
      if (i < 0 || i >= (int)d.kfs.size()) return fail(err, "truth for an unknown keyframe");
      readPose(is, d.kfs[i].truth);
      d.kfs[i].hasTruth = true;
    } else if (tag == "name") {
      std::getline(is >> std::ws, d.name);
    } else if (tag == "camera") {
      is >> d.width >> d.height >> d.K.fx >> d.K.fy >> d.K.cx >> d.K.cy;
    } else if (tag == "imu") {
      for (int i = 0; i < 9; i++) is >> d.R_cam_imu.val[i];
      is >> d.p_cam_imu[0] >> d.p_cam_imu[1] >> d.p_cam_imu[2] >> d.gyroNoise >> d.accelNoise >> d.gyroBiasWalk >>
          d.accelBiasWalk >> d.gravity;
    } else if (tag == "ba") {
      is >> d.huberPx >> d.pixelSigma;
    } else if (tag == "td") {
      is >> d.td;
    } else if (tag == "metric") {
      int m;
      is >> m;
      d.metric = m != 0;
    } else if (tag == "window_gravity") {
      is >> d.windowGravity[0] >> d.windowGravity[1] >> d.windowGravity[2];
    } else if (tag == "counts") {
      is >> d.sparseShown >> d.dense;
    } else if (tag == "mapper") {
      d.mapperOn = true;
      is >> d.mapperPasses >> d.mapperApplied >> d.mapperRefused >> d.mapperRejected >> d.mapperHold >> d.mapEpoch;
    } else if (tag == "up") {
      is >> d.up[0] >> d.up[1] >> d.up[2];
    } else if (tag == "end") {
      ended = true;
      break;
    }
  }
  if (!ended) return fail(err, path + ": truncated (no end line)");
  return true;
}

bool loadLegacy(const std::string& mapPath, const std::string& trajPath, Dump& d, std::string* err) {
  d = Dump();
  d.legacy = true;
  std::ifstream tf(trajPath);
  if (!tf) return fail(err, "cannot open " + trajPath);
  std::string line;
  while (std::getline(tf, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream is(line);
    double t, x, y, z, qx, qy, qz, qw;
    if (!(is >> t >> x >> y >> z >> qx >> qy >> qz >> qw)) continue;
    const cv::Matx33d Rwc(1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw),
                          2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw),
                          2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy));
    Keyframe k;
    k.frame = (int)d.kfs.size();
    k.t = t;
    k.pose.R = Rwc.t();
    k.pose.t = -(k.pose.R * cv::Vec3d(x, y, z));
    d.kfs.push_back(k);
  }
  std::ifstream mf(mapPath);
  if (!mf) return fail(err, "cannot open " + mapPath);
  while (std::getline(mf, line)) {
    std::istringstream is(line);
    Point p;
    size_t n = 0;
    if (!(is >> p.X[0] >> p.X[1] >> p.X[2] >> n)) continue;
    for (size_t i = 0; i < n; i++) {
      int k;
      float u, v;
      is >> k >> u >> v;
      p.kf.push_back(k);
      p.px.emplace_back(u, v);
    }
    if (!is) return fail(err, "bad point line: " + line.substr(0, 80));
    d.pts.push_back(std::move(p));
  }
  return true;
}

bool save(const std::string& path, const Dump& d) {
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) return false;
  std::fprintf(f, "sfm-mapdump 1\nname %s\ncamera %d %d %.9g %.9g %.9g %.9g\nimu", d.name.c_str(), d.width, d.height,
               d.K.fx, d.K.fy, d.K.cx, d.K.cy);
  for (int i = 0; i < 9; i++) std::fprintf(f, " %.12g", d.R_cam_imu.val[i]);
  std::fprintf(f, " %.12g %.12g %.12g %.9g %.9g %.9g %.9g %.9g\n", d.p_cam_imu[0], d.p_cam_imu[1], d.p_cam_imu[2],
               d.gyroNoise, d.accelNoise, d.gyroBiasWalk, d.accelBiasWalk, d.gravity);
  std::fprintf(f, "ba %.9g %.9g\ntd %.12g\nmetric %d\nwindow_gravity %.12g %.12g %.12g\ncounts %d %d\n", d.huberPx,
               d.pixelSigma, d.td, (int)d.metric, d.windowGravity[0], d.windowGravity[1], d.windowGravity[2],
               d.sparseShown, d.dense);
  if (cv::norm(d.up) > 0) std::fprintf(f, "up %.12g %.12g %.12g\n", d.up[0], d.up[1], d.up[2]);
  if (d.mapperOn)
    std::fprintf(f, "mapper %d %d %d %d %d %lld\n", d.mapperPasses, d.mapperApplied, d.mapperRefused, d.mapperRejected,
                 d.mapperHold, d.mapEpoch);
  for (size_t i = 0; i < d.kfs.size(); i++) {
    const Keyframe& k = d.kfs[i];
    std::fprintf(f, "kf %zu %d %.9f", i, k.frame, k.t);
    writePose(f, k.pose);
    std::fprintf(f, " %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %d %d %.9f %.9f\n", k.v[0], k.v[1], k.v[2],
                 k.bg[0], k.bg[1], k.bg[2], k.ba[0], k.ba[1], k.ba[2], (int)k.hasState, k.link, k.linkT0, k.linkT1);
  }
  for (size_t i = 0; i < d.kfs.size(); i++)
    if (d.kfs[i].hasTruth) {
      std::fprintf(f, "truth %zu", i);
      writePose(f, d.kfs[i].truth);
      std::fprintf(f, "\n");
    }
  for (const Point& p : d.pts) {
    std::fprintf(f, "pt %.9g %.9g %.9g %zu", p.X[0], p.X[1], p.X[2], p.kf.size());
    for (size_t i = 0; i < p.kf.size(); i++) std::fprintf(f, " %d %.3f %.3f", p.kf[i], p.px[i].x, p.px[i].y);
    std::fprintf(f, "\n");
  }
  for (const Sample& s : d.gyro) std::fprintf(f, "g %.9f %.9g %.9g %.9g\n", s.t, s.v[0], s.v[1], s.v[2]);
  for (const Sample& s : d.accel) std::fprintf(f, "a %.9f %.9g %.9g %.9g\n", s.t, s.v[0], s.v[1], s.v[2]);
  std::fprintf(f, "end\n");
  return std::fclose(f) == 0;
}

}  // namespace mapdump
