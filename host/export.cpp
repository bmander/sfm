// sfm_host export REC OUT: a recording turned into a capture bundle (see tools/bundle/README.md, which is
// copied into every bundle): the recording itself, a pose with its uncertainty for every frame, the
// map's points with their covariances and observations, the flat areas, a dense cloud and a draft
// surface, all in one metric frame with z up.
//
// The recording is replayed as the app runs it (the whole-map solver on), then:
//  - the world is turned so that z is up (gravity) and moved so that the first keyframe is at 0;
//  - every frame's pose is fitted again to the final map through the features it tracked, starting
//    from its pose relative to the keyframe it followed (motion-only bundle adjustment, Huber);
//  - each point's covariance comes from its keyframe observations with the keyframes fixed, at the
//    pixel noise the residuals show, scaled by how far the points of flat areas actually scatter
//    about their planes against what the covariances claim (accuracy.json: calibration).
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include "dataset.hpp"
#include "mesh.hpp"
#include "replay_hooks.hpp"
#include "scanner.hpp"

int runReplay(int argc, char** argv);

namespace {

namespace fs = std::filesystem;
using cv::Matx33d;
using cv::Vec3d;

// .npy (format 1.0), little-endian float64, C order.
bool writeNpy(const std::string& path, const std::vector<double>& data, const std::vector<size_t>& shape) {
  std::string dims;
  for (size_t i = 0; i < shape.size(); i++) dims += std::to_string(shape[i]) + (shape.size() == 1 || i + 1 < shape.size() ? "," : "");
  std::string h = "{'descr': '<f8', 'fortran_order': False, 'shape': (" + dims + "), }";
  while ((10 + h.size() + 1) % 64) h += ' ';
  h += '\n';
  std::ofstream f(path, std::ios::binary);
  const unsigned short n = (unsigned short)h.size();
  f.write("\x93NUMPY\x01\x00", 8);
  f.write((const char*)&n, 2);
  f << h;
  f.write((const char*)data.data(), (std::streamsize)(data.size() * sizeof(double)));
  return (bool)f;
}

Matx33d skew(const Vec3d& v) { return Matx33d(0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0); }

Matx33d expSO3(const Vec3d& w) {
  cv::Matx33d R;
  cv::Rodrigues(w, R);
  return R;
}

// The rotation taking a onto b (unit vectors).
Matx33d rotationOnto(const Vec3d& a, const Vec3d& b) {
  const Vec3d v = a.cross(b);
  const double s = cv::norm(v), c = a.dot(b);
  if (s < 1e-12) return c > 0 ? Matx33d::eye() : Matx33d(1, 0, 0, 0, -1, 0, 0, 0, -1);
  return expSO3(v * (std::atan2(s, c) / s));
}

cv::Vec4d quaternion(const Matx33d& R) {  // w x y z
  const double tr = R(0, 0) + R(1, 1) + R(2, 2);
  cv::Vec4d q;
  if (tr > 0) {
    const double s = std::sqrt(tr + 1) * 2;
    q = {0.25 * s, (R(2, 1) - R(1, 2)) / s, (R(0, 2) - R(2, 0)) / s, (R(1, 0) - R(0, 1)) / s};
  } else if (R(0, 0) > R(1, 1) && R(0, 0) > R(2, 2)) {
    const double s = std::sqrt(1 + R(0, 0) - R(1, 1) - R(2, 2)) * 2;
    q = {(R(2, 1) - R(1, 2)) / s, 0.25 * s, (R(0, 1) + R(1, 0)) / s, (R(0, 2) + R(2, 0)) / s};
  } else if (R(1, 1) > R(2, 2)) {
    const double s = std::sqrt(1 + R(1, 1) - R(0, 0) - R(2, 2)) * 2;
    q = {(R(0, 2) - R(2, 0)) / s, (R(0, 1) + R(1, 0)) / s, 0.25 * s, (R(1, 2) + R(2, 1)) / s};
  } else {
    const double s = std::sqrt(1 + R(2, 2) - R(0, 0) - R(1, 1)) * 2;
    q = {(R(1, 0) - R(0, 1)) / s, (R(0, 2) + R(2, 0)) / s, (R(1, 2) + R(2, 1)) / s, 0.25 * s};
  }
  return q[0] < 0 ? -q : q;
}

// Pixel of X (world) and its Jacobians w.r.t. X (2x3) and, for a camera perturbed as
// R <- Exp(phi) R, t <- Exp(phi) t + rho, w.r.t. (phi, rho) (2x6).
bool projectJ(const sfm::Intrinsics& K, const sfm::Pose& P, const Vec3d& X, cv::Vec2d* uv, cv::Matx23d* JX,
              cv::Matx<double, 2, 6>* Jp) {
  const Vec3d p = P.apply(X);
  if (p[2] < 1e-6) return false;
  const double iz = 1 / p[2];
  (*uv)[0] = K.fx * p[0] * iz + K.cx;
  (*uv)[1] = K.fy * p[1] * iz + K.cy;
  const cv::Matx23d Jproj(K.fx * iz, 0, -K.fx * p[0] * iz * iz, 0, K.fy * iz, -K.fy * p[1] * iz * iz);
  if (JX) *JX = Jproj * P.R;
  if (Jp) {
    const cv::Matx23d Jphi = Jproj * (-skew(p));
    for (int r = 0; r < 2; r++)
      for (int c = 0; c < 3; c++) {
        (*Jp)(r, c) = Jphi(r, c);
        (*Jp)(r, 3 + c) = Jproj(r, c);
      }
  }
  return true;
}

struct FrameRec {
  bool have = false;
  sfm::PoseSource source = sfm::PoseSource::None;
  sfm::Pose pose;              // at its own time, in the map as it was
  int refKf = -1;              // scanner frame index of the newest keyframe then
  sfm::Pose refPose;           // its pose then
  std::vector<std::pair<int, cv::Point2f>> tracks;
};

struct Fit {
  sfm::Pose pose;
  cv::Matx<double, 6, 6> cov = cv::Matx<double, 6, 6>::zeros();  // (phi, rho) as in projectJ
  int inliers = 0;
  double rms = 0;
  bool ok = false;
};

// Motion-only bundle adjustment of one frame against fixed points.
Fit refineFrame(const sfm::Intrinsics& K, sfm::Pose P, const std::vector<std::pair<int, cv::Point2f>>& tracks,
                const std::map<int, Vec3d>& X, double sigma) {
  Fit f;
  std::vector<std::pair<Vec3d, cv::Vec2d>> m;
  for (const auto& t : tracks) {
    const auto it = X.find(t.first);
    if (it != X.end()) m.push_back({it->second, cv::Vec2d(t.second.x, t.second.y)});
  }
  if (m.size() < 12) return f;
  const double huber = 2.5 * sigma;
  for (int it = 0; it < 12; it++) {
    cv::Matx<double, 6, 6> H = cv::Matx<double, 6, 6>::zeros();
    cv::Vec<double, 6> g = cv::Vec<double, 6>::zeros();
    for (const auto& o : m) {
      cv::Vec2d uv;
      cv::Matx<double, 2, 6> J;
      if (!projectJ(K, P, o.first, &uv, nullptr, &J)) continue;
      const cv::Vec2d r = uv - o.second;
      const double e = cv::norm(r), w = e <= huber ? 1 : huber / e;
      H += w * J.t() * J;
      g += w * J.t() * r;
    }
    cv::Vec<double, 6> dx;
    if (!cv::solve(H, -g, dx, cv::DECOMP_CHOLESKY)) return f;
    const Matx33d dR = expSO3(Vec3d(dx[0], dx[1], dx[2]));
    P.R = dR * P.R;
    P.t = dR * P.t + Vec3d(dx[3], dx[4], dx[5]);
    if (cv::norm(dx) < 1e-9) break;
  }
  cv::Matx<double, 6, 6> H = cv::Matx<double, 6, 6>::zeros();
  double s2 = 0;
  for (const auto& o : m) {
    cv::Vec2d uv;
    cv::Matx<double, 2, 6> J;
    if (!projectJ(K, P, o.first, &uv, nullptr, &J)) continue;
    const double e = cv::norm(uv - o.second);
    if (e > 3 * sigma) continue;
    H += J.t() * J;
    s2 += e * e;
    f.inliers++;
  }
  if (f.inliers < 12) return f;
  f.rms = std::sqrt(s2 / f.inliers);
  f.cov = (H * (1 / (sigma * sigma))).inv(cv::DECOMP_CHOLESKY);
  f.pose = P;
  f.ok = true;
  return f;
}

std::string json(double v) {
  if (!std::isfinite(v)) return "null";
  char b[40];
  std::snprintf(b, sizeof b, "%.6g", v);
  return b;
}
std::string json(const Vec3d& v) { return "[" + json(v[0]) + ", " + json(v[1]) + ", " + json(v[2]) + "]"; }

double median(std::vector<double> v) {
  if (v.empty()) return NAN;
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return v[v.size() / 2];
}

// The recording's files, hard-linked (copied where that fails) under `to`.
int linkTree(const fs::path& from, const fs::path& to) {
  int n = 0;
  std::error_code ec;
  for (auto it = fs::recursive_directory_iterator(from, ec); it != fs::recursive_directory_iterator(); ++it) {
    const fs::path rel = fs::relative(it->path(), from), dst = to / rel;
    if (it->is_directory()) {
      fs::create_directories(dst, ec);
      continue;
    }
    fs::create_directories(dst.parent_path(), ec);
    fs::remove(dst, ec);
    fs::create_hard_link(it->path(), dst, ec);
    if (ec) fs::copy_file(it->path(), dst, fs::copy_options::overwrite_existing, ec);
    n += !ec;
  }
  return n;
}

}  // namespace

int runExport(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: sfm_host export RECORDING OUT [--td S] [--no-dense] [--start S] [--duration S]\n"
                 "  writes a capture bundle (OUT/README.md says what is in it); OUT/log.txt holds the replay's log\n");
    return 2;
  }
  const std::string rec = argv[2], out = argv[3];
  std::vector<std::string> pass;
  bool dense = true;
  for (int i = 4; i < argc; i++) {
    const std::string a = argv[i];
    if (a == "--no-dense") dense = false;
    pass.push_back(a);
  }
  std::error_code ec;
  fs::create_directories(out, ec);
  if (ec) {
    std::fprintf(stderr, "cannot create %s: %s\n", out.c_str(), ec.message().c_str());
    return 1;
  }
  const std::string readme = fs::path(__FILE__).parent_path().string() + "/../tools/bundle/README.md";

  sfm::Intrinsics K;
  cv::Size size;
  double readout = 0;
  Matx33d R_cam_imu = Matx33d::eye();
  double td = 0;
  std::vector<double> frameT;
  std::vector<std::string> files;
  std::vector<synth::ImuSample> gyro;
  {
    Sequence q;
    const int saved = dup(1);
    std::FILE* devnull = std::fopen("/dev/null", "w");
    std::fflush(stdout);
    dup2(fileno(devnull), 1);
    const bool ok = loadPhone(rec, q);
    std::fflush(stdout);
    dup2(saved, 1);
    close(saved);
    std::fclose(devnull);
    if (!ok) {
      std::fprintf(stderr, "%s: not a recording the replay can read (try sfm_host replay %s)\n", rec.c_str(), rec.c_str());
      return 1;
    }
    K = q.K;
    size = q.size;
    readout = q.readoutS;
    R_cam_imu = q.R_cam_imu;
    td = q.td;
    frameT = q.frameT;
    files = q.files;
    gyro = q.imu.gyro;
  }
  for (size_t i = 0; i + 1 < pass.size(); i++)
    if (pass[i] == "--td") td = std::atof(pass[i + 1].c_str());

  // The replay, as the app runs it.
  std::map<int, FrameRec> recs;  // dataset frame -> what it was given
  struct End {
    bool ended = false;
    std::vector<std::pair<int, sfm::Pose>> kfs;
    std::vector<sfm::Scanner::KeyframeState> kfStates;
    std::vector<sfm::Scanner::MapObservation> pts;
    Vec3d up;
    sfm::InertialStatus inertial;
    bool metric = false;
    std::vector<sfm::Vertex> dense;
    std::vector<sfm::MeshVertex> mesh;
    std::map<int, int> frameOf;
  } end;
  replayHooks().afterFrame = [&](int, int k, const sfm::Scanner& s) {
    FrameRec& r = recs[k];
    const sfm::FramePose fp = s.framePose();
    r.have = true;
    r.source = fp.source;
    r.pose = fp.pose;
    const auto kfs = s.keyframePoses();
    if (!kfs.empty()) {
      r.refKf = kfs.back().first;
      r.refPose = kfs.back().second;
    }
    r.tracks = s.frameTracks();
  };
  replayHooks().atEnd = [&](const sfm::Scanner& s, const std::map<int, int>& frameOf) {
    end.ended = true;
    end.kfs = s.keyframePoses();
    end.kfStates = s.keyframeStates();
    end.pts = s.mapObservations();
    end.up = s.up();
    end.inertial = s.inertialStatus();
    end.metric = s.status().inertial == sfm::InertialState::Metric;
    const auto snap = s.snapshot();
    const std::vector<sfm::Vertex> all = sfm::worldPoints(*snap);
    end.dense.assign(all.begin() + std::min<size_t>(all.size(), snap->numSparse), all.end());
    if (snap->mesh) end.mesh = *snap->mesh;
    end.frameOf = frameOf;
  };
  setenv("SFM_REPLAY_AS_APP", "1", 1);
  const std::string tmp = out + "/.replay";
  std::vector<std::string> args = {"sfm_host", "replay", rec, "--out", tmp};
  if (!dense) args.push_back("--no-dense");
  for (const auto& a : pass)
    if (a != "--no-dense") args.push_back(a);
  std::vector<char*> av;
  for (auto& a : args) av.push_back(&a[0]);
  std::fprintf(stderr, "export: replaying %s (log: %s/log.txt)\n", rec.c_str(), out.c_str());
  const auto clock0 = std::chrono::steady_clock::now();
  auto since = [](std::chrono::steady_clock::time_point a) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
  };
  int rc;
  {
    std::fflush(stdout);
    const int saved = dup(1);
    std::FILE* log = std::fopen((out + "/log.txt").c_str(), "w");
    dup2(fileno(log), 1);
    rc = runReplay((int)av.size(), av.data());
    std::fflush(stdout);
    dup2(saved, 1);
    close(saved);
    std::fclose(log);
  }
  replayHooks() = ReplayHooks();
  const double replayS = since(clock0);
  const auto clock1 = std::chrono::steady_clock::now();
  fs::remove_all(tmp, ec);
  if (!end.ended) {
    std::fprintf(stderr, "export: the replay failed (exit %d); see %s/log.txt\n", rc, out.c_str());
    return 1;
  }
  if (!end.metric) std::fprintf(stderr, "export: WARNING the scan never became metric: units are arbitrary, z is not up\n");

  // The bundle's world: z up, the first keyframe's camera at the origin.
  Vec3d up = end.up;
  if (!end.metric || cv::norm(up) < 0.5) up = Vec3d(0, 0, 1);
  const Matx33d W = rotationOnto(up * (1 / cv::norm(up)), Vec3d(0, 0, 1));
  const Vec3d c0 = end.kfs.empty() ? Vec3d(0, 0, 0) : end.kfs.front().second.center();
  auto toWorld = [&](const Vec3d& X) { return W * (X - c0); };
  auto poseToWorld = [&](const sfm::Pose& P) {
    sfm::Pose Q;
    Q.R = P.R * W.t();
    Q.t = P.t + P.R * c0;
    return Q;
  };

  // Keyframes: scanner frame index -> final pose; keyframe index -> dataset frame.
  std::map<int, sfm::Pose> kfByFrame;
  std::vector<int> kfDataset(end.kfs.size(), -1);
  std::vector<sfm::Pose> kfPose(end.kfs.size());
  for (size_t i = 0; i < end.kfs.size(); i++) {
    kfPose[i] = poseToWorld(end.kfs[i].second);
    kfByFrame[end.kfs[i].first] = kfPose[i];
    const auto it = end.frameOf.find(end.kfs[i].first);
    kfDataset[i] = it == end.frameOf.end() ? -1 : it->second;
  }

  // Points, the pixel noise, and their covariances.
  std::map<int, Vec3d> byId;
  for (auto& p : end.pts) {
    p.X = toWorld(p.X);
    byId[p.id] = p.X;
  }
  std::vector<double> res;
  for (const auto& p : end.pts)
    for (const auto& o : p.obs) {
      if (o.first < 0 || o.first >= (int)kfPose.size()) continue;
      cv::Point2d uv;
      if (sfm::project(K, kfPose[o.first], p.X, uv)) {
        res.push_back(std::abs(uv.x - o.second.x));
        res.push_back(std::abs(uv.y - o.second.y));
      }
    }
  const double sigma = std::max(0.3, 1.4826 * median(res));
  struct Pt {
    int id;
    Vec3d X;
    Matx33d cov;
    cv::Vec3b bgr;
    int nObs = 0;
    double rms = 0, dist = 0, angle = 0;
  };
  std::vector<Pt> pts;
  std::vector<std::vector<std::pair<int, cv::Point2f>>> ptObs;
  for (const auto& p : end.pts) {
    Matx33d H = Matx33d::zeros();
    double s2 = 0, dist = 1e300;
    int n = 0;
    std::vector<Vec3d> rays;
    std::vector<std::pair<int, cv::Point2f>> obs;
    for (const auto& o : p.obs) {
      if (o.first < 0 || o.first >= (int)kfPose.size() || kfDataset[o.first] < 0) continue;
      cv::Vec2d uv;
      cv::Matx23d J;
      if (!projectJ(K, kfPose[o.first], p.X, &uv, &J, nullptr)) continue;
      const double e = cv::norm(uv - cv::Vec2d(o.second.x, o.second.y));
      if (e > 4 * sigma) continue;
      H += J.t() * J;
      s2 += e * e;
      n++;
      const Vec3d ray = p.X - kfPose[o.first].center();
      dist = std::min(dist, cv::norm(ray));
      rays.push_back(ray * (1 / cv::norm(ray)));
      obs.push_back({kfDataset[o.first], o.second});
    }
    if (n < 2) continue;
    double angle = 0;
    for (size_t a = 0; a < rays.size(); a++)
      for (size_t b = a + 1; b < rays.size(); b++) angle = std::max(angle, std::acos(std::min(1.0, rays[a].dot(rays[b]))));
    Matx33d cov;
    if (cv::determinant(H) <= 0 || !cv::invert(H, cov, cv::DECOMP_CHOLESKY)) continue;
    cov *= sigma * sigma;
    if (std::sqrt(cv::trace(cov)) > 0.5 * dist) continue;  // depth not pinned down
    Pt q;
    q.id = p.id;
    q.X = p.X;
    q.cov = cov;
    q.bgr = p.bgr;
    q.nObs = n;
    q.rms = std::sqrt(s2 / n);
    q.dist = dist;
    q.angle = angle * 180 / CV_PI;
    pts.push_back(q);
    ptObs.push_back(obs);
  }

  // Flat areas, and how far their points scatter against what the covariances say.
  std::vector<sfm::Mesh::Point> mp;
  std::vector<double> mdist;
  for (const Pt& p : pts) {
    sfm::Mesh::Point q;
    q.id = p.id;
    q.X = p.X;
    q.sigma = std::sqrt(cv::trace(p.cov) / 3);
    q.corner = false;
    q.weight = 1;
    mp.push_back(q);
    mdist.push_back(p.dist);
  }
  const std::vector<sfm::Mesh::PlaneFit> found = sfm::Mesh::planes(mp, mdist);
  std::vector<double> z2;
  for (const auto& P : found)
    for (int i : P.on) {
      const double e = P.n.dot(pts[i].X - P.at), v = P.n.dot(pts[i].cov * P.n);
      if (v > 0) z2.push_back(e * e / v);
    }
  // The median of a chi-square with 1 degree of freedom is 0.455.
  const double calib = z2.size() >= 100 ? std::min(4.0, std::max(1.0, std::sqrt(median(z2) / 0.455))) : 1.0;
  for (Pt& p : pts) p.cov *= calib * calib;
  // One plane per flat surface: patches the finder kept apart (separated by an object, or not
  // seen as one) are merged when they lie in one plane (within 3 degrees and 1.2 cm of each
  // other), and refitted.
  struct OutPlane {
    Vec3d n, mid;
    std::vector<std::vector<int>> patches;
    std::vector<int> on;
  };
  std::vector<OutPlane> planes;
  {
    std::vector<int> group(found.size());
    for (size_t i = 0; i < found.size(); i++) group[i] = (int)i;
    std::function<int(int)> root = [&](int i) { return group[i] == i ? i : group[i] = root(group[i]); };
    // The median distance of one patch's points from the other's plane.
    auto off = [&](const sfm::Mesh::PlaneFit& A, const sfm::Mesh::PlaneFit& B) {
      std::vector<double> e;
      for (int i : B.on) e.push_back(std::abs(A.n.dot(pts[i].X - A.at)));
      return median(e);
    };
    for (size_t a = 0; a < found.size(); a++)
      for (size_t b = a + 1; b < found.size(); b++) {
        const auto &A = found[a], &B = found[b];
        if (std::abs(A.n.dot(B.n)) < std::cos(3 * CV_PI / 180)) continue;
        if (off(A, B) > 0.012 || off(B, A) > 0.012) continue;
        group[root((int)b)] = root((int)a);
      }
    std::map<int, int> slot;
    for (size_t i = 0; i < found.size(); i++) {
      const int r = root((int)i);
      if (!slot.count(r)) {
        slot[r] = (int)planes.size();
        planes.emplace_back();
      }
      OutPlane& P = planes[slot[r]];
      P.patches.push_back(found[i].on);
      P.on.insert(P.on.end(), found[i].on.begin(), found[i].on.end());
    }
    for (OutPlane& P : planes) {
      P.mid = Vec3d(0, 0, 0);
      for (int i : P.on) P.mid += pts[i].X;
      P.mid *= 1.0 / P.on.size();
      Matx33d S = Matx33d::zeros();
      for (int i : P.on) {
        const Vec3d e = pts[i].X - P.mid;
        S += e * e.t();
      }
      cv::Mat ev, evec;
      cv::eigen(cv::Mat(S), ev, evec);
      P.n = Vec3d(evec.at<double>(2, 0), evec.at<double>(2, 1), evec.at<double>(2, 2));
    }
    std::sort(planes.begin(), planes.end(), [](const OutPlane& a, const OutPlane& b) { return a.on.size() > b.on.size(); });
  }

  // Every frame's pose.
  const int nF = (int)frameT.size();
  struct FrameOut {
    int status = 0;  // 0 none, 1 inertial only, 2 vision
    bool refined = false;
    sfm::Pose pose;
    cv::Matx<double, 6, 6> cov = cv::Matx<double, 6, 6>::zeros();  // (phi in camera axes, centre in world)
    int tracks = 0;
    double rms = NAN;
    Vec3d w = Vec3d(0, 0, 0), v = Vec3d(0, 0, 0);
  };
  std::vector<FrameOut> fo(nF);
  auto fitInto = [&](FrameOut& f, const sfm::Pose& init, const std::vector<std::pair<int, cv::Point2f>>& tracks) {
    f.pose = init;
    f.tracks = (int)tracks.size();
    const Fit fit = refineFrame(K, init, tracks, byId, sigma);
    if (!fit.ok || cv::norm(fit.pose.center() - init.center()) > 0.2) return;
    f.refined = true;
    f.pose = fit.pose;
    f.rms = fit.rms;
    f.tracks = fit.inliers;
    // (phi, rho) -> (phi, centre): d centre = -R^T rho.
    cv::Matx<double, 6, 6> J = cv::Matx<double, 6, 6>::zeros();
    for (int a = 0; a < 3; a++) J(a, a) = 1;
    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++) J(3 + a, 3 + b) = -fit.pose.R(b, a);
    f.cov = J * fit.cov * J.t() * (calib * calib);
  };
  for (auto& kv : recs) {
    const int k = kv.first;
    const FrameRec& r = kv.second;
    if (k < 0 || k >= nF || !r.have || r.source == sfm::PoseSource::None) continue;
    FrameOut& f = fo[k];
    sfm::Pose init = poseToWorld(r.pose);
    const auto kf = kfByFrame.find(r.refKf);
    if (kf != kfByFrame.end()) {  // relative to the keyframe it followed, which the solver has moved since
      const sfm::Pose then = poseToWorld(r.refPose);
      const Matx33d Rrel = init.R * then.R.t();
      const Vec3d trel = init.t - Rrel * then.t;
      init.R = Rrel * kf->second.R;
      init.t = Rrel * kf->second.t + trel;
    }
    f.status = r.source == sfm::PoseSource::Vision ? 2 : 1;
    f.pose = init;
    f.tracks = (int)r.tracks.size();
    if (f.status == 2) fitInto(f, init, r.tracks);
  }
  // Keyframes: their final poses, fitted to the map's own observations (the bootstrap's first
  // keyframe had no live pose at all).
  {
    std::vector<std::vector<std::pair<int, cv::Point2f>>> seen(nF);
    for (size_t i = 0; i < pts.size(); i++)
      for (const auto& o : ptObs[i]) seen[o.first].push_back({pts[i].id, o.second});
    for (size_t i = 0; i < kfPose.size(); i++) {
      const int k = kfDataset[i];
      if (k < 0 || k >= nF) continue;
      fo[k] = FrameOut();
      fo[k].status = 2;
      fitInto(fo[k], kfPose[i], seen[k]);
    }
  }
  // Rotation rate (gyro, its bias at the nearest keyframe, camera axes) and velocity (from the
  // neighbouring frames' centres), for the rolling shutter.
  std::vector<double> kfT;
  for (const auto& s : end.kfStates) kfT.push_back(s.t);
  for (int k = 0; k < nF; k++) {
    if (!fo[k].status) continue;
    const double t = frameT[k] + td;
    Vec3d w(0, 0, 0);
    int n = 0;
    const auto lo = std::lower_bound(gyro.begin(), gyro.end(), t - 0.01, [](const synth::ImuSample& s, double x) { return s.t < x; });
    for (auto it = lo; it != gyro.end() && it->t <= t + 0.01; ++it, n++) w += it->v;
    if (n) {
      Vec3d bg(0, 0, 0);
      if (!kfT.empty()) {
        const size_t j = std::min(kfT.size() - 1, (size_t)(std::lower_bound(kfT.begin(), kfT.end(), frameT[k]) - kfT.begin()));
        if (end.kfStates[j].hasState) bg = end.kfStates[j].bg;
      }
      fo[k].w = R_cam_imu * (w * (1.0 / n) - bg);
    }
    int a = k - 1, b = k + 1;
    while (a >= 0 && !fo[a].status) a--;
    while (b < nF && !fo[b].status) b++;
    if (a < 0) a = k;
    if (b >= nF) b = k;
    if (b > a && frameT[b] - frameT[a] < 0.2) fo[k].v = (fo[b].pose.center() - fo[a].pose.center()) * (1 / (frameT[b] - frameT[a]));
  }

  // Files.
  int linked = linkTree(rec, fs::path(out) / "capture");
  std::string frameDir = "capture";
  if (!files.empty()) frameDir += "/" + fs::relative(fs::path(files[0]).parent_path(), rec).string();
  {
    std::FILE* f = std::fopen((out + "/frames.csv").c_str(), "w");
    std::fprintf(f, "frame,image,t,status,refined,tracks,rms_px,cx,cy,cz,qw,qx,qy,qz,sigma_pos_mm,sigma_rot_deg,wx,wy,wz,vx,vy,vz\n");
    std::vector<double> Rt(nF * 12, NAN), cov(nF * 36, NAN);
    static const char* st[] = {"none", "inertial", "vision"};
    for (int k = 0; k < nF; k++) {
      const FrameOut& o = fo[k];
      const std::string img = frameDir + "/" + fs::path(files[k]).filename().string();
      std::fprintf(f, "%d,%s,%.6f,%s,%d,%d,", k, img.c_str(), frameT[k] - frameT[0], st[o.status], (int)o.refined, o.tracks);
      if (!o.status) {
        std::fprintf(f, ",,,,,,,,,,,,,,,\n");  // the 16 pose columns, empty
        continue;
      }
      const Vec3d c = o.pose.center();
      const cv::Vec4d q = quaternion(o.pose.R.t());
      double sp = NAN, sr = NAN;
      if (o.refined) {
        sp = 1e3 * std::sqrt(o.cov(3, 3) + o.cov(4, 4) + o.cov(5, 5));
        sr = 180 / CV_PI * std::sqrt(o.cov(0, 0) + o.cov(1, 1) + o.cov(2, 2));
      }
      std::fprintf(f, "%s,%.6f,%.6f,%.6f,%.9f,%.9f,%.9f,%.9f,%s,%s,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f\n", o.refined ? json(o.rms).c_str() : "",
                   c[0], c[1], c[2], q[0], q[1], q[2], q[3], o.refined ? json(sp).c_str() : "", o.refined ? json(sr).c_str() : "",
                   o.w[0], o.w[1], o.w[2], o.v[0], o.v[1], o.v[2]);
      for (int r = 0; r < 3; r++) {
        for (int c2 = 0; c2 < 3; c2++) Rt[k * 12 + r * 4 + c2] = o.pose.R(r, c2);
        Rt[k * 12 + r * 4 + 3] = o.pose.t[r];
      }
      if (o.refined)
        for (int i = 0; i < 36; i++) cov[k * 36 + i] = o.cov.val[i];
    }
    std::fclose(f);
    writeNpy(out + "/frames_Rt.npy", Rt, {(size_t)nF, 3, 4});
    writeNpy(out + "/frames_cov.npy", cov, {(size_t)nF, 6, 6});
  }
  {
    const size_t n = pts.size();
    std::vector<double> X(n * 3), C(n * 9), rgb(n * 3);
    std::FILE* f = std::fopen((out + "/points.csv").c_str(), "w");
    std::fprintf(f, "point,x,y,z,sigma_x_mm,sigma_y_mm,sigma_z_mm,sigma_max_mm,r,g,b,views,rms_px,distance_m,angle_deg\n");
    size_t nObs = 0;
    for (size_t i = 0; i < n; i++) {
      const Pt& p = pts[i];
      for (int a = 0; a < 3; a++) {
        X[i * 3 + a] = p.X[a];
        rgb[i * 3 + a] = p.bgr[2 - a];
      }
      for (int a = 0; a < 9; a++) C[i * 9 + a] = p.cov.val[a];
      Vec3d ev;
      cv::eigen(p.cov, ev);
      std::fprintf(f, "%zu,%.6f,%.6f,%.6f,%.3f,%.3f,%.3f,%.3f,%d,%d,%d,%d,%.3f,%.4f,%.2f\n", i, p.X[0], p.X[1], p.X[2],
                   1e3 * std::sqrt(p.cov(0, 0)), 1e3 * std::sqrt(p.cov(1, 1)), 1e3 * std::sqrt(p.cov(2, 2)),
                   1e3 * std::sqrt(std::max(0.0, ev[0])), p.bgr[2], p.bgr[1], p.bgr[0], p.nObs, p.rms, p.dist, p.angle);
      nObs += ptObs[i].size();
    }
    std::fclose(f);
    writeNpy(out + "/points_xyz.npy", X, {n, 3});
    writeNpy(out + "/points_cov.npy", C, {n, 3, 3});
    writeNpy(out + "/points_rgb.npy", rgb, {n, 3});
    std::vector<double> O;
    O.reserve(nObs * 4);
    for (size_t i = 0; i < n; i++)
      for (const auto& o : ptObs[i]) O.insert(O.end(), {(double)i, (double)o.first, o.second.x, o.second.y});
    writeNpy(out + "/observations.npy", O, {nObs, 4});
  }
  {
    std::map<int, int> index;
    for (size_t i = 0; i < pts.size(); i++) index[pts[i].id] = (int)i;
    std::FILE* f = std::fopen((out + "/planes.json").c_str(), "w");
    std::fprintf(f, "[\n");
    for (size_t pi = 0; pi < planes.size(); pi++) {
      const auto& P = planes[pi];
      Vec3d n = P.n;
      const Vec3d mid = P.mid;
      // Facing the cameras that saw it.
      double facing = 0;
      for (int i : P.on)
        for (const auto& o : ptObs[i])
          if (fo[o.first].status) facing += n.dot(fo[o.first].pose.center() - pts[i].X);
      if (facing < 0) n = -n;
      std::vector<double> r;
      for (int i : P.on) r.push_back(n.dot(pts[i].X - mid));
      double rms = 0;
      for (double x : r) rms += x * x;
      rms = std::sqrt(rms / r.size());
      // Outlines: each patch's convex hull in the plane's own axes, on the plane.
      const Vec3d a = n.cross(std::abs(n[2]) < 0.9 ? Vec3d(0, 0, 1) : Vec3d(1, 0, 0)), u = a * (1 / cv::norm(a)), v = n.cross(u);
      // Stray points do not count: only those in 10 cm cells that hold 2 or more, with 6 or more
      // in the 3x3 cells around. The area is that of those cells.
      std::vector<std::vector<cv::Point2f>> hulls;
      double area = 0;
      constexpr double kCell = 0.1;
      for (const auto& patch : P.patches) {
        std::vector<cv::Point2f> uv, kept, hull;
        std::map<std::pair<int, int>, int> count;
        auto cellOf = [&](const cv::Point2f& q) { return std::make_pair((int)std::floor(q.x / kCell), (int)std::floor(q.y / kCell)); };
        for (int i : patch) {
          uv.push_back(cv::Point2f((float)u.dot(pts[i].X - mid), (float)v.dot(pts[i].X - mid)));
          count[cellOf(uv.back())]++;
        }
        std::set<std::pair<int, int>> cells;
        for (const auto& c : count) {
          int around = 0;
          for (int dx = -1; dx <= 1; dx++)
            for (int dy = -1; dy <= 1; dy++) {
              const auto it = count.find({c.first.first + dx, c.first.second + dy});
              if (it != count.end()) around += it->second;
            }
          if (c.second >= 2 && around >= 6) cells.insert(c.first);
        }
        for (const auto& q : uv)
          if (cells.count(cellOf(q))) kept.push_back(q);
        if (kept.size() < 3) continue;
        area += cells.size() * kCell * kCell;
        cv::convexHull(kept, hull);
        hulls.push_back(hull);
      }
      const double tilt = std::acos(std::min(1.0, std::abs(n[2]))) * 180 / CV_PI;
      std::fprintf(f, "  {\"id\": \"P%zu\", \"normal\": %s, \"d\": %s, \"centroid\": %s, \"points\": %zu, \"rms_mm\": %s, "
                   "\"sigma_offset_mm\": %s, \"tilt_deg\": %s, \"area_m2\": %s,\n   \"outlines\": [",
                   pi, json(n).c_str(), json(n.dot(mid)).c_str(), json(mid).c_str(), P.on.size(), json(1e3 * rms).c_str(),
                   json(1e3 * rms / std::sqrt((double)P.on.size())).c_str(), json(tilt).c_str(), json(area).c_str());
      for (size_t hi = 0; hi < hulls.size(); hi++) {
        std::fprintf(f, "%s[", hi ? ", " : "");
        for (size_t h = 0; h < hulls[hi].size(); h++)
          std::fprintf(f, "%s%s", h ? ", " : "", json(mid + u * (double)hulls[hi][h].x + v * (double)hulls[hi][h].y).c_str());
        std::fprintf(f, "]");
      }
      std::fprintf(f, "],\n   \"point_indices\": [");
      for (size_t h = 0; h < P.on.size(); h++) std::fprintf(f, "%s%d", h ? "," : "", P.on[h]);
      std::fprintf(f, "]}%s\n", pi + 1 < planes.size() ? "," : "");
    }
    std::fprintf(f, "]\n");
    std::fclose(f);
  }
  auto writePly = [&](const std::string& path, const std::vector<Vec3d>& X, const std::vector<cv::Vec3b>& rgb, size_t faces) {
    std::ofstream f(path, std::ios::binary);
    f << "ply\nformat binary_little_endian 1.0\nelement vertex " << X.size()
      << "\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\n";
    if (faces) f << "element face " << faces << "\nproperty list uchar int vertex_indices\n";
    f << "end_header\n";
    for (size_t i = 0; i < X.size(); i++) {
      const float p[3] = {(float)X[i][0], (float)X[i][1], (float)X[i][2]};
      f.write((const char*)p, 12);
      f.write((const char*)&rgb[i][0], 3);
    }
    for (size_t t = 0; t < faces; t++) {
      const int32_t id[3] = {(int32_t)(3 * t), (int32_t)(3 * t + 1), (int32_t)(3 * t + 2)};
      f.put(3);
      f.write((const char*)id, sizeof id);
    }
  };
  {
    std::vector<Vec3d> X;
    std::vector<cv::Vec3b> c;
    for (const Pt& p : pts) {
      X.push_back(p.X);
      c.push_back(cv::Vec3b(p.bgr[2], p.bgr[1], p.bgr[0]));
    }
    writePly(out + "/points.ply", X, c, 0);
    X.clear();
    c.clear();
    for (const auto& v : end.dense) {
      X.push_back(toWorld(Vec3d(v.x, v.y, v.z)));
      c.push_back(cv::Vec3b(v.r, v.g, v.b));
    }
    if (dense) writePly(out + "/dense.ply", X, c, 0);
    X.clear();
    c.clear();
    for (const auto& v : end.mesh) {
      X.push_back(toWorld(Vec3d(v.x, v.y, v.z)));
      c.push_back(cv::Vec3b(v.r, v.g, v.b));
    }
    writePly(out + "/surface.ply", X, c, X.size() / 3);
  }

  // Accuracy, and the bundle's description.
  int nVision = 0, nInertial = 0, nRefined = 0;
  std::vector<double> sp, sr, rmsF;
  std::vector<std::pair<double, double>> gaps;  // stretches without a vision pose
  double gapStart = -1;
  for (int k = 0; k < nF; k++) {
    nVision += fo[k].status == 2;
    nInertial += fo[k].status == 1;
    if (fo[k].refined) {
      nRefined++;
      sp.push_back(1e3 * std::sqrt(fo[k].cov(3, 3) + fo[k].cov(4, 4) + fo[k].cov(5, 5)));
      sr.push_back(180 / CV_PI * std::sqrt(fo[k].cov(0, 0) + fo[k].cov(1, 1) + fo[k].cov(2, 2)));
      rmsF.push_back(fo[k].rms);
    }
    const bool bad = fo[k].status != 2;
    if (bad && gapStart < 0) gapStart = frameT[k] - frameT[0];
    if ((!bad || k == nF - 1) && gapStart >= 0) {
      const double t1 = frameT[k] - frameT[0];
      if (t1 - gapStart > 0.3) gaps.push_back({gapStart, t1});
      gapStart = -1;
    }
  }
  std::vector<double> pmax, pz;
  for (const Pt& p : pts) {
    Vec3d ev;
    cv::eigen(p.cov, ev);
    pmax.push_back(1e3 * std::sqrt(std::max(0.0, ev[0])));
    pz.push_back(1e3 * std::sqrt(std::max(0.0, ev[0])) / p.dist);
  }
  const sfm::InertialStatus& is = end.inertial;
  const double scaleSigma = is.checkSigma > 0 ? is.checkSigma : is.scaleSigma;
  {
    std::FILE* f = std::fopen((out + "/accuracy.json").c_str(), "w");
    std::fprintf(f, "{\n  \"metric\": %s,\n  \"scale_sigma\": %s,\n  \"gravity_sigma_deg\": %s,\n", end.metric ? "true" : "false",
                 json(scaleSigma).c_str(), json(is.gravitySigmaDeg).c_str());
    std::fprintf(f, "  \"pixel_sigma\": %s,\n  \"covariance_calibration\": %s,\n  \"calibration_points\": %zu,\n", json(sigma).c_str(),
                 json(calib).c_str(), z2.size());
    std::fprintf(f, "  \"frames\": %d, \"frames_vision\": %d, \"frames_inertial_only\": %d, \"frames_refined\": %d,\n", nF, nVision,
                 nInertial, nRefined);
    std::fprintf(f, "  \"frame_sigma_pos_mm_median\": %s, \"frame_sigma_rot_deg_median\": %s, \"frame_rms_px_median\": %s,\n",
                 json(median(sp)).c_str(), json(median(sr)).c_str(), json(median(rmsF)).c_str());
    std::fprintf(f, "  \"points\": %zu, \"point_sigma_max_mm_median\": %s, \"point_sigma_max_per_m_median_mm\": %s,\n", pts.size(),
                 json(median(pmax)).c_str(), json(median(pz)).c_str());
    std::fprintf(f, "  \"planes\": %zu,\n  \"keyframes\": %zu,\n  \"mapper\": {\"passes\": %d, \"applied\": %d, \"rejected\": %d},\n",
                 planes.size(), end.kfs.size(), is.mapperPasses, is.mapperApplied, is.mapperRejected);
    std::fprintf(f, "  \"untracked_stretches_s\": [");
    for (size_t i = 0; i < gaps.size(); i++) std::fprintf(f, "%s[%.2f, %.2f]", i ? ", " : "", gaps[i].first, gaps[i].second);
    std::fprintf(f, "]\n}\n");
    std::fclose(f);
  }
  {
    std::FILE* f = std::fopen((out + "/bundle.json").c_str(), "w");
    std::fprintf(f,
                 "{\n  \"format\": \"sfm-capture-bundle\",\n  \"version\": 1,\n  \"recording\": \"%s\",\n  \"units\": \"metres, seconds, "
                 "radians unless named _deg\",\n  \"world\": \"z up (against gravity), origin at the first keyframe's camera\",\n",
                 fs::path(rec).filename().string().c_str());
    std::fprintf(f,
                 "  \"camera\": {\"model\": \"pinhole\", \"width\": %d, \"height\": %d, \"fx\": %s, \"fy\": %s, \"cx\": %s, \"cy\": %s, "
                 "\"distortion\": \"none (the frames are undistorted)\", \"axes\": \"x right, y down, z forward (OpenCV)\",\n"
                 "    \"rolling_shutter_readout_s\": %s, \"timestamp\": \"the middle of the readout\"},\n",
                 size.width, size.height, json(K.fx).c_str(), json(K.fy).c_str(), json(K.cx).c_str(), json(K.cy).c_str(),
                 json(readout).c_str());
    std::fprintf(f, "  \"frames\": %d,\n  \"duration_s\": %s,\n  \"points\": %zu,\n  \"planes\": %zu\n}\n", nF,
                 json(frameT.back() - frameT.front()).c_str(), pts.size(), planes.size());
    std::fclose(f);
  }
  fs::copy_file(readme, fs::path(out) / "README.md", fs::copy_options::overwrite_existing, ec);
  if (ec) std::fprintf(stderr, "export: WARNING no README (%s: %s)\n", readme.c_str(), ec.message().c_str());
  {  // the query tool, so that the bundle is all one needs
    const fs::path tool = fs::path(__FILE__).parent_path() / ".." / "tools" / "scanq";
    fs::remove_all(fs::path(out) / "tools" / "scanq", ec);
    fs::create_directories(fs::path(out) / "tools", ec);
    fs::copy(tool, fs::path(out) / "tools" / "scanq", fs::copy_options::recursive, ec);
    fs::remove_all(fs::path(out) / "tools" / "scanq" / "scanqlib" / "__pycache__", ec);
    if (ec) std::fprintf(stderr, "export: WARNING scanq not copied (%s: %s)\n", tool.c_str(), ec.message().c_str());
  }

  std::printf("bundle %s: %d frames (%d with a vision pose, %d refined), %zu points, %zu planes, %zu dense points; %d capture files\n",
              out.c_str(), nF, nVision, nRefined, pts.size(), planes.size(), end.dense.size(), linked);
  std::printf("  pixel sigma %.2f px, covariance calibration x%.2f (%zu plane points), scale sigma %s, frame position sigma median %.1f mm\n",
              sigma, calib, z2.size(), json(scaleSigma).c_str(), median(sp));
  if (!gaps.empty()) std::printf("  untracked: %zu stretches, the longest %.1f s\n", gaps.size(),
                                 std::max_element(gaps.begin(), gaps.end(), [](auto& a, auto& b) { return a.second - a.first < b.second - b.first; })->second -
                                     std::max_element(gaps.begin(), gaps.end(), [](auto& a, auto& b) { return a.second - a.first < b.second - b.first; })->first);
  std::printf("export done in %.1f s (replay %.1f s, solve and write %.1f s): %s\n", since(clock0), replayS,
              since(clock1), out.c_str());
  return 0;
}
