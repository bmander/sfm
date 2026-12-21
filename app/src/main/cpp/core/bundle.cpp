#include "bundle.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

#include "mesh.hpp"

namespace sfm {

namespace {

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
bool projectJ(const Intrinsics& K, const Pose& P, const Vec3d& X, cv::Vec2d* uv, cv::Matx23d* JX, cv::Matx<double, 2, 6>* Jp) {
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

struct Fit {
  Pose pose;
  cv::Matx<double, 6, 6> cov = cv::Matx<double, 6, 6>::zeros();  // (phi, rho) as in projectJ
  int inliers = 0;
  double rms = 0;
  bool ok = false;
};

// Motion-only bundle adjustment of one frame against fixed points.
Fit refineFrame(const Intrinsics& K, Pose P, const std::vector<std::pair<int, cv::Point2f>>& tracks, const std::map<int, Vec3d>& X,
                double sigma) {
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

// A string as a JSON string: quotes, backslashes and control characters escaped.
std::string jsonString(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') {
      o += '\\';
      o += c;
    } else if ((unsigned char)c < 0x20) {
      char b[8];
      std::snprintf(b, sizeof b, "\\u%04x", c);
      o += b;
    } else {
      o += c;
    }
  }
  return o + "\"";
}

double median(std::vector<double> v) {
  if (v.empty()) return NAN;
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return v[v.size() / 2];
}

std::string baseName(const std::string& p) {
  const size_t s = p.find_last_of('/');
  return s == std::string::npos ? p : p.substr(s + 1);
}

}  // namespace

BundleFrame bundleFrame(const Scanner& s) {
  BundleFrame r;
  const FramePose fp = s.framePose();
  r.frame = fp.frame;
  r.t = fp.timestamp;
  r.source = fp.source;
  r.pose = fp.pose;
  s.newestKeyframe(&r.refKf, &r.refPose, &r.refScale);
  r.tracks = s.frameTracks();
  return r;
}

BundleEnd bundleEnd(const Scanner& s) {
  BundleEnd e;
  e.kfs = s.keyframePoses();
  e.kfStates = s.keyframeStates();
  e.pts = s.mapObservations();
  e.up = s.up();
  e.inertial = s.inertialStatus();
  e.metric = s.status().inertial == InertialState::Metric;
  const auto snap = s.snapshot();
  const std::vector<Vertex> all = worldPoints(*snap);
  e.dense.assign(all.begin() + std::min<size_t>(all.size(), snap->numSparse), all.end());
  if (snap->mesh) e.mesh = *snap->mesh;
  return e;
}

bool readRecordedFrames(const std::string& recording, std::vector<double>* frameT, std::vector<std::string>* images) {
  std::ifstream f(recording + "/frames.csv");
  if (!f) return false;
  frameT->clear();
  images->clear();
  for (std::string line; std::getline(f, line);) {
    if (line.empty() || line[0] == '#') continue;
    std::stringstream ls(line);
    std::string idx, ns, file;
    if (!std::getline(ls, idx, ',') || !std::getline(ls, ns, ',') || !std::getline(ls, file)) continue;
    while (!file.empty() && (file.back() == '\r' || file.back() == ' ')) file.pop_back();
    frameT->push_back(std::atoll(ns.c_str()) * 1e-9);
    images->push_back("capture/" + file);
  }
  return !frameT->empty();
}

bool readRecordedVideo(const std::string& recording, BundleVideo* video) {
  *video = BundleVideo();
  std::ifstream f(recording + "/video.csv");
  if (!f || !std::ifstream(recording + "/video.mp4")) return false;
  std::vector<long long> vns;
  for (std::string line; std::getline(f, line);) {
    if (line.empty()) continue;
    if (line[0] == '#') {
      int w = 0, h = 0;
      if (std::sscanf(line.c_str(), "#video %d %d", &w, &h) == 2) video->size = cv::Size(w, h);
      continue;
    }
    const size_t comma = line.find(',');
    if (comma != std::string::npos) vns.push_back(std::atoll(line.c_str() + comma + 1));
  }
  std::ifstream fr(recording + "/frames.csv");
  if (vns.empty() || video->size.area() == 0 || !fr) return false;
  std::sort(vns.begin(), vns.end());
  for (std::string line; std::getline(fr, line);) {
    if (line.empty() || line[0] == '#') continue;
    const size_t comma = line.find(',');
    if (comma == std::string::npos) continue;
    const long long ns = std::atoll(line.c_str() + comma + 1);
    auto it = std::lower_bound(vns.begin(), vns.end(), ns - 100000);
    video->frameOf.push_back(it != vns.end() && std::llabs(*it - ns) <= 100000 ? (int)(it - vns.begin()) : -1);
  }
  video->frames = (int)vns.size();
  video->file = "capture/video.mp4";
  return true;
}

std::string BundleSummary::text() const {
  char b[600];
  std::snprintf(b, sizeof b,
                "%d frames (%d with a vision pose, %d refined), %zu points, %zu planes, %zu dense points, %zu keyframes%s\n"
                "pixel sigma %.2f px, covariance calibration x%.2f (%zu plane points), scale sigma %s, frame position sigma "
                "median %.1f mm",
                frames, vision, refined, points, planes, densePoints, keyframes, metric ? "" : " (NOT metric)", pixelSigma,
                calibration, calibrationPoints, json(scaleSigma).c_str(), framePosSigmaMm);
  std::string s = b;
  if (!untracked.empty()) {
    double longest = 0;
    for (const auto& g : untracked) longest = std::max(longest, g.second - g.first);
    std::snprintf(b, sizeof b, "\nuntracked: %zu stretches, the longest %.1f s", untracked.size(), longest);
    s += b;
  }
  return s;
}

bool writeBundle(const BundleInput& in, const std::string& out, const std::function<void(double, const char*)>& progress,
                 BundleSummary* summary, std::string* err) {
  auto report = [&](double f, const char* stage) {
    if (progress) progress(f, stage);
  };
  const Intrinsics& K = in.K;
  const BundleEnd& end = in.end;
  const std::vector<double>& frameT = in.frameT;
  const int nF = (int)frameT.size();
  if (nF == 0) {
    if (err) *err = "no recorded frames";
    return false;
  }
  report(0, "Measuring the points");

  // The scanner's frames, each with its recorded frame: given, or the one at its timestamp.
  std::map<int, const BundleFrame*> recs;  // recorded frame -> what the scanner had
  std::map<int, int> frameOf;              // scanner frame -> recorded frame
  for (const BundleFrame& r : in.frames) {
    int k = r.recorded;
    if (k < 0 && r.t >= 0) {
      const auto it = std::lower_bound(frameT.begin(), frameT.end(), r.t);
      int best = -1;
      double bd = 0.005;  // a sixth of a frame at 30 Hz
      for (auto j = it == frameT.begin() ? it : it - 1; j != frameT.end() && j <= it; ++j)
        if (std::abs(*j - r.t) < bd) {
          bd = std::abs(*j - r.t);
          best = (int)(j - frameT.begin());
        }
      k = best;
    }
    if (k < 0 || k >= nF) continue;
    recs[k] = &r;
    if (r.frame >= 0) frameOf[r.frame] = k;
  }

  // The bundle's world: z up, the first keyframe's camera at the origin.
  Vec3d up = end.up;
  if (!end.metric || cv::norm(up) < 0.5) up = Vec3d(0, 0, 1);
  const Matx33d W = rotationOnto(up * (1 / cv::norm(up)), Vec3d(0, 0, 1));
  const Vec3d c0 = end.kfs.empty() ? Vec3d(0, 0, 0) : end.kfs.front().second.center();
  auto toWorld = [&](const Vec3d& X) { return W * (X - c0); };
  auto poseToWorld = [&](const Pose& P) {
    Pose Q;
    Q.R = P.R * W.t();
    Q.t = P.t + P.R * c0;
    return Q;
  };

  // Keyframes: scanner frame index -> final pose; keyframe index -> recorded frame.
  std::map<int, size_t> kfByFrame;
  std::vector<int> kfDataset(end.kfs.size(), -1);
  std::vector<Pose> kfPose(end.kfs.size());
  for (size_t i = 0; i < end.kfs.size(); i++) {
    kfPose[i] = poseToWorld(end.kfs[i].second);
    kfByFrame[end.kfs[i].first] = i;
    const auto it = frameOf.find(end.kfs[i].first);
    kfDataset[i] = it == frameOf.end() ? -1 : it->second;
  }

  // Points, the pixel noise, and their covariances.
  std::vector<Scanner::MapObservation> mapPts = end.pts;
  std::map<int, Vec3d> byId;
  for (auto& p : mapPts) {
    p.X = toWorld(p.X);
    byId[p.id] = p.X;
  }
  std::vector<double> res;
  for (const auto& p : mapPts)
    for (const auto& o : p.obs) {
      if (o.first < 0 || o.first >= (int)kfPose.size()) continue;
      cv::Point2d uv;
      if (project(K, kfPose[o.first], p.X, uv)) {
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
  for (const auto& p : mapPts) {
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
  report(0.1, "Finding flat areas");

  // Flat areas, and how far their points scatter against what the covariances say.
  std::vector<Mesh::Point> mp;
  std::vector<double> mdist;
  for (const Pt& p : pts) {
    Mesh::Point q;
    q.id = p.id;
    q.X = p.X;
    q.sigma = std::sqrt(cv::trace(p.cov) / 3);
    q.corner = false;
    q.weight = 1;
    mp.push_back(q);
    mdist.push_back(p.dist);
  }
  const std::vector<Mesh::PlaneFit> found = Mesh::planes(mp, mdist);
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
    auto off = [&](const Mesh::PlaneFit& A, const Mesh::PlaneFit& B) {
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
  report(0.2, "Fitting every frame");

  // Every frame's pose.
  struct FrameOut {
    int status = 0;  // 0 none, 1 inertial only, 2 vision
    bool refined = false;
    Pose pose;
    cv::Matx<double, 6, 6> cov = cv::Matx<double, 6, 6>::zeros();  // (phi in camera axes, centre in world)
    int tracks = 0;
    double rms = NAN;
    Vec3d w = Vec3d(0, 0, 0), v = Vec3d(0, 0, 0);
  };
  std::vector<FrameOut> fo(nF);
  // A frame's pose fitted to the final map, from each of the starts given: the fit with the most
  // inliers counts if at least half of the frame's tracks on map points agree with it (within 3
  // sigma). Starts can be far off: a frame's pose relative to its keyframe was recorded in the
  // map as it was then, at a scale the solver may since have changed (before the scan became
  // metric) by tens of percent.
  auto fitInto = [&](FrameOut& f, const std::vector<Pose>& inits, const std::vector<std::pair<int, cv::Point2f>>& tracks) {
    f.pose = inits.front();
    f.tracks = (int)tracks.size();
    int known = 0;
    for (const auto& t : tracks) known += byId.count(t.first);
    Fit best;
    for (const Pose& init : inits) {
      const Fit fit = refineFrame(K, init, tracks, byId, sigma);
      if (fit.ok && fit.inliers > best.inliers) best = fit;
    }
    if (!best.ok || 2 * best.inliers < known) return;
    f.refined = true;
    f.pose = best.pose;
    f.rms = best.rms;
    f.tracks = best.inliers;
    // (phi, rho) -> (phi, centre): d centre = -R^T rho.
    cv::Matx<double, 6, 6> J = cv::Matx<double, 6, 6>::zeros();
    for (int a = 0; a < 3; a++) J(a, a) = 1;
    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++) J(3 + a, 3 + b) = -best.pose.R(b, a);
    f.cov = J * best.cov * J.t() * (calib * calib);
  };
  // In time order, so that the last refined frame (a frame or two before) is a start too.
  size_t done = 0;
  int lastRefined = -1;
  for (const auto& kv : recs) {
    if (++done % 64 == 0) report(0.2 + 0.5 * done / recs.size(), "Fitting every frame");
    const int k = kv.first;
    const BundleFrame& r = *kv.second;
    if (r.source == PoseSource::None) continue;
    FrameOut& f = fo[k];
    Pose init = poseToWorld(r.pose);
    const auto kf = kfByFrame.find(r.refKf);
    if (kf != kfByFrame.end()) {  // relative to the keyframe it followed, which the solver has moved since
      const size_t i = kf->second;
      const double scale = end.inertial.loopClosed && i < end.kfStates.size() ? end.kfStates[i].mapScale / r.refScale : 1;
      init = r.follow(kfPose[i], scale);
    }
    f.status = r.source == PoseSource::Vision ? 2 : 1;
    f.pose = init;
    f.tracks = (int)r.tracks.size();
    if (f.status != 2) continue;
    std::vector<Pose> inits = {init};
    if (lastRefined >= 0 && frameT[k] - frameT[lastRefined] < 0.25) inits.push_back(fo[lastRefined].pose);
    fitInto(f, inits, r.tracks);
    if (f.refined) lastRefined = k;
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
      fitInto(fo[k], {kfPose[i]}, seen[k]);
    }
  }
  // Rotation rate (gyro, its bias at the nearest keyframe, camera axes) and velocity (from the
  // neighbouring frames' centres), for the rolling shutter.
  std::vector<double> kfT;
  for (const auto& s : end.kfStates) kfT.push_back(s.t);
  const std::vector<BundleGyro>& gyro = in.gyro;
  for (int k = 0; k < nF; k++) {
    if (!fo[k].status) continue;
    const double t = frameT[k] + in.td;
    Vec3d w(0, 0, 0);
    int n = 0;
    const auto lo = std::lower_bound(gyro.begin(), gyro.end(), t - 0.01, [](const BundleGyro& s, double x) { return s.t < x; });
    for (auto it = lo; it != gyro.end() && it->t <= t + 0.01; ++it, n++) w += it->v;
    if (n) {
      Vec3d bg(0, 0, 0);
      if (!kfT.empty()) {
        const size_t j = std::min(kfT.size() - 1, (size_t)(std::lower_bound(kfT.begin(), kfT.end(), frameT[k]) - kfT.begin()));
        if (end.kfStates[j].hasState) bg = end.kfStates[j].bg;
      }
      fo[k].w = in.R_cam_imu * (w * (1.0 / n) - bg);
    }
    int a = k - 1, b = k + 1;
    while (a >= 0 && !fo[a].status) a--;
    while (b < nF && !fo[b].status) b++;
    if (a < 0) a = k;
    if (b >= nF) b = k;
    if (b > a && frameT[b] - frameT[a] < 0.2) fo[k].v = (fo[b].pose.center() - fo[a].pose.center()) * (1 / (frameT[b] - frameT[a]));
  }
  report(0.75, "Writing files");

  // The bundle's pixels: the video's when it is a whole multiple s of the tracker's size (each
  // tracker pixel x is video pixel s (x + 0.5) - 0.5), else the tracker's.
  const BundleVideo& vid = in.video;
  int ps = 1;
  bool useVideo = false;
  if (!vid.file.empty() && in.size.width > 0 && vid.size.width % in.size.width == 0) {
    ps = vid.size.width / in.size.width;
    useVideo = vid.size == cv::Size(in.size.width * ps, in.size.height * ps);
    if (!useVideo) ps = 1;
  }
  auto px = [&](double x) { return ps * (x + 0.5) - 0.5; };
  Intrinsics KB = K;
  KB.fx *= ps;
  KB.fy *= ps;
  KB.cx = px(K.cx);
  KB.cy = px(K.cy);
  const cv::Size bundleSize = useVideo ? vid.size : in.size;
  // Each recorded frame's video frame, or -1.
  std::vector<int> videoFrame(nF, -1);
  if (useVideo)
    for (int k = 0; k < nF && k < (int)vid.frameOf.size(); k++) videoFrame[k] = vid.frameOf[k];

  // Files.
  bool ok = true;
  auto open = [&](const char* name) {
    std::FILE* f = std::fopen((out + "/" + name).c_str(), "w");
    if (!f) {
      ok = false;
      if (err) *err = std::string("cannot write ") + out + "/" + name + ": " + std::strerror(errno);
    }
    return f;
  };
  if (std::FILE* f = open("frames.csv")) {
    std::fprintf(f, "frame,image,t,status,refined,tracks,rms_px,cx,cy,cz,qw,qx,qy,qz,sigma_pos_mm,sigma_rot_deg,wx,wy,wz,vx,vy,vz%s\n",
                 useVideo ? ",video_frame" : "");
    std::vector<double> Rt(nF * 12, NAN), cov(nF * 36, NAN);
    static const char* st[] = {"none", "inertial", "vision"};
    for (int k = 0; k < nF; k++) {
      const FrameOut& o = fo[k];
      // With a video the images are not the bundle's pixels (the tracker's size): left out.
      const std::string img = useVideo || k >= (int)in.images.size() ? std::string() : in.images[k];
      const std::string vf = useVideo ? "," + std::to_string(videoFrame[k]) : std::string();
      std::fprintf(f, "%d,%s,%.6f,%s,%d,%d,", k, img.c_str(), frameT[k] - frameT[0], st[o.status], (int)o.refined, o.tracks);
      if (!o.status) {
        std::fprintf(f, ",,,,,,,,,,,,,,,%s\n", vf.c_str());  // the 16 pose columns, empty
        continue;
      }
      const Vec3d c = o.pose.center();
      const cv::Vec4d q = quaternion(o.pose.R.t());
      double sp = NAN, sr = NAN;
      if (o.refined) {
        sp = 1e3 * std::sqrt(o.cov(3, 3) + o.cov(4, 4) + o.cov(5, 5));
        sr = 180 / CV_PI * std::sqrt(o.cov(0, 0) + o.cov(1, 1) + o.cov(2, 2));
      }
      std::fprintf(f, "%s,%.6f,%.6f,%.6f,%.9f,%.9f,%.9f,%.9f,%s,%s,%.5f,%.5f,%.5f,%.4f,%.4f,%.4f%s\n", o.refined ? json(o.rms * ps).c_str() : "",
                   c[0], c[1], c[2], q[0], q[1], q[2], q[3], o.refined ? json(sp).c_str() : "", o.refined ? json(sr).c_str() : "", o.w[0],
                   o.w[1], o.w[2], o.v[0], o.v[1], o.v[2], vf.c_str());
      for (int r = 0; r < 3; r++) {
        for (int c2 = 0; c2 < 3; c2++) Rt[k * 12 + r * 4 + c2] = o.pose.R(r, c2);
        Rt[k * 12 + r * 4 + 3] = o.pose.t[r];
      }
      if (o.refined)
        for (int i = 0; i < 36; i++) cov[k * 36 + i] = o.cov.val[i];
    }
    std::fclose(f);
    ok = writeNpy(out + "/frames_Rt.npy", Rt, {(size_t)nF, 3, 4}) && ok;
    ok = writeNpy(out + "/frames_cov.npy", cov, {(size_t)nF, 6, 6}) && ok;
  }
  report(0.8, "Writing files");
  if (std::FILE* f = open("points.csv")) {
    const size_t n = pts.size();
    std::vector<double> X(n * 3), C(n * 9), rgb(n * 3);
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
                   1e3 * std::sqrt(std::max(0.0, ev[0])), p.bgr[2], p.bgr[1], p.bgr[0], p.nObs, p.rms * ps, p.dist, p.angle);
      nObs += ptObs[i].size();
    }
    std::fclose(f);
    ok = writeNpy(out + "/points_xyz.npy", X, {n, 3}) && ok;
    ok = writeNpy(out + "/points_cov.npy", C, {n, 3, 3}) && ok;
    ok = writeNpy(out + "/points_rgb.npy", rgb, {n, 3}) && ok;
    std::vector<double> O;
    O.reserve(nObs * 4);
    for (size_t i = 0; i < n; i++)
      for (const auto& o : ptObs[i]) O.insert(O.end(), {(double)i, (double)o.first, px(o.second.x), px(o.second.y)});
    ok = writeNpy(out + "/observations.npy", O, {nObs, 4}) && ok;
  }
  report(0.85, "Writing files");
  if (std::FILE* f = open("planes.json")) {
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
      std::fprintf(f,
                   "  {\"id\": \"P%zu\", \"normal\": %s, \"d\": %s, \"centroid\": %s, \"points\": %zu, \"rms_mm\": %s, "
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
    if (!f) {
      ok = false;
      if (err) *err = "cannot write " + path;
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
    report(0.88, "Writing files");
    X.clear();
    c.clear();
    if (in.dense) {
      for (const auto& v : end.dense) {
        X.push_back(toWorld(Vec3d(v.x, v.y, v.z)));
        c.push_back(cv::Vec3b(v.r, v.g, v.b));
      }
      writePly(out + "/dense.ply", X, c, 0);
    }
    report(0.95, "Writing files");
    X.clear();
    c.clear();
    for (const auto& v : end.mesh) {
      X.push_back(toWorld(Vec3d(v.x, v.y, v.z)));
      c.push_back(cv::Vec3b(v.r, v.g, v.b));
    }
    writePly(out + "/surface.ply", X, c, X.size() / 3);
  }

  // Accuracy, and the bundle's description.
  BundleSummary S;
  S.frames = nF;
  std::vector<double> sp, sr, rmsF;
  double gapStart = -1;
  for (int k = 0; k < nF; k++) {
    S.vision += fo[k].status == 2;
    S.inertialOnly += fo[k].status == 1;
    if (fo[k].refined) {
      S.refined++;
      sp.push_back(1e3 * std::sqrt(fo[k].cov(3, 3) + fo[k].cov(4, 4) + fo[k].cov(5, 5)));
      sr.push_back(180 / CV_PI * std::sqrt(fo[k].cov(0, 0) + fo[k].cov(1, 1) + fo[k].cov(2, 2)));
      rmsF.push_back(fo[k].rms * ps);
    }
    const bool bad = fo[k].status != 2;
    if (bad && gapStart < 0) gapStart = frameT[k] - frameT[0];
    if ((!bad || k == nF - 1) && gapStart >= 0) {
      const double t1 = frameT[k] - frameT[0];
      if (t1 - gapStart > 0.3) S.untracked.push_back({gapStart, t1});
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
  const InertialStatus& is = end.inertial;
  const double scaleSigma = is.loopClosed ? NAN : (is.checkSigma > 0 ? is.checkSigma : is.scaleSigma);
  if (std::FILE* f = open("accuracy.json")) {
    std::fprintf(f, "{\n  \"metric\": %s,\n  \"scale_sigma\": %s,\n  \"gravity_sigma_deg\": %s,\n", end.metric ? "true" : "false",
                 json(scaleSigma).c_str(), json(is.gravitySigmaDeg).c_str());
    std::fprintf(f, "  \"loop_closed\": %s,\n", is.loopClosed ? "true" : "false");
    std::fprintf(f, "  \"pixel_sigma\": %s,\n  \"covariance_calibration\": %s,\n  \"calibration_points\": %zu,\n", json(sigma * ps).c_str(),
                 json(calib).c_str(), z2.size());
    std::fprintf(f, "  \"frames\": %d, \"frames_vision\": %d, \"frames_inertial_only\": %d, \"frames_refined\": %d,\n", nF, S.vision,
                 S.inertialOnly, S.refined);
    std::fprintf(f, "  \"frame_sigma_pos_mm_median\": %s, \"frame_sigma_rot_deg_median\": %s, \"frame_rms_px_median\": %s,\n",
                 json(median(sp)).c_str(), json(median(sr)).c_str(), json(median(rmsF)).c_str());
    std::fprintf(f, "  \"points\": %zu, \"point_sigma_max_mm_median\": %s, \"point_sigma_max_per_m_median_mm\": %s,\n", pts.size(),
                 json(median(pmax)).c_str(), json(median(pz)).c_str());
    std::fprintf(f, "  \"planes\": %zu,\n  \"keyframes\": %zu,\n  \"mapper\": {\"passes\": %d, \"applied\": %d, \"rejected\": %d},\n",
                 planes.size(), end.kfs.size(), is.mapperPasses, is.mapperApplied, is.mapperRejected);
    std::fprintf(f, "  \"untracked_stretches_s\": [");
    for (size_t i = 0; i < S.untracked.size(); i++)
      std::fprintf(f, "%s[%.2f, %.2f]", i ? ", " : "", S.untracked[i].first, S.untracked[i].second);
    std::fprintf(f, "]\n}\n");
    std::fclose(f);
  }
  if (std::FILE* f = open("bundle.json")) {
    std::fprintf(f,
                 "{\n  \"format\": \"sfm-capture-bundle\",\n  \"version\": 1,\n  \"recording\": %s,\n  \"units\": \"metres, seconds, "
                 "radians unless named _deg\",\n  \"world\": \"z up (against gravity), origin at the first keyframe's camera\",\n",
                 jsonString(baseName(in.recording)).c_str());
    std::fprintf(f,
                 "  \"camera\": {\"model\": \"pinhole\", \"width\": %d, \"height\": %d, \"fx\": %s, \"fy\": %s, \"cx\": %s, \"cy\": %s, "
                 "\"distortion\": \"none (the frames are undistorted)\", \"axes\": \"x right, y down, z forward (OpenCV)\",\n"
                 "    \"rolling_shutter_readout_s\": %s, \"timestamp\": \"the middle of the readout\"},\n",
                 bundleSize.width, bundleSize.height, json(KB.fx).c_str(), json(KB.fy).c_str(), json(KB.cx).c_str(),
                 json(KB.cy).c_str(), json(in.readoutS).c_str());
    if (useVideo) {
      int inVideo = 0;
      for (int v : videoFrame) inVideo += v >= 0;
      std::fprintf(f, "  \"video\": {\"file\": %s, \"frames\": %d, \"recorded_frames_in_it\": %d, \"tracker_scale\": %d},\n",
                   jsonString(vid.file).c_str(), vid.frames, inVideo, ps);
    }
    std::fprintf(f, "  \"frames\": %d,\n  \"duration_s\": %s,\n  \"points\": %zu,\n  \"planes\": %zu\n}\n", nF,
                 json(frameT.back() - frameT.front()).c_str(), pts.size(), planes.size());
    std::fclose(f);
  }
  report(1, "Writing files");

  S.points = pts.size();
  S.planes = planes.size();
  S.densePoints = in.dense ? end.dense.size() : 0;
  S.keyframes = end.kfs.size();
  S.pixelSigma = sigma;
  S.calibration = calib;
  S.calibrationPoints = z2.size();
  S.scaleSigma = scaleSigma;
  S.framePosSigmaMm = median(sp);
  S.metric = end.metric;
  if (summary) *summary = S;
  return ok;
}

}  // namespace sfm
