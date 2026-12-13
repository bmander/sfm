// Ground-truth scale check: tape-measured lengths in a recorded phone dataset.
//
//   sfm_host measure DATASET PICKS [options]
//     Replays DATASET through the scanner exactly as `sfm_host replay` does (the same code runs;
//     this mode only watches through replay_hooks.hpp), triangulates each landmark of the PICKS
//     file from the scanner's own camera poses at the frames it was picked in, and reports each
//     listed length against its tape-measured value as a scale error, with the diagnostics needed
//     to judge it (rays, angles, reprojection residuals, leave-one-out, a 1-sigma from the pick
//     precision and the geometry).
//     Options:
//       --max-err PCT    exit 1 if any length's scale error exceeds PCT percent, or the scanner is
//                        not Metric at the end, or a landmark cannot be triangulated (acceptance)
//       --pick-sigma PX  assumed 1-sigma precision of a hand pick, pixels (1.0)
//       --draw DIR       per-landmark montages of the picks (green) and the reprojection of the
//                        triangulated point (red), DIR/<landmark>.png
//       --out DIR        what `replay --out` writes (default: nothing)
//       --propose A:B:S | F1,F2,...   print where each landmark reprojects in those frames (a
//                        guide for finding more picks, not a pick)
//       --ref FILE       reference lengths for '@KEY' lengths: "KEY METRES SIGMA" lines, as
//                        --results writes them (repeatable)
//       --results FILE   write every length measured as "A-B METRES SIGMA" (sigma: picks, the
//                        largest leave-one-out change and the calibration): in metres corrected
//                        by this recording's scale error against its stated (tape) lengths when it
//                        has any, so another recording's picks can use them as @A-B
//       --poses TRAJ     no replay: take the keyframe poses from TRAJ, the trajectory.txt that
//                        `sfm_host replay DATASET --out DIR` of any build writes (for builds
//                        without this mode). Picked frames between keyframes get their rotation
//                        from the gyro and their centre from the accelerometer, fitted to the
//                        keyframes either side (metric maps; otherwise a cubic through the
//                        centres); a leave-one-keyframe-out check of that is printed. On this
//                        recording it reproduces the full mode to within 0.4%.
//       --poses-metric   TRAJ is in metres (the replay said "snapshot metric")
//       --single-view    also measure from one view at a time: in each picked frame, fit a plane
//                        (RANSAC, then least squares) to the final map's points that project inside
//                        the outline of that frame's picks, intersect each pick's ray with it, and
//                        report per view the lengths, the corner angles (at B when A-B, B-C and a
//                        longer A-C are all listed) and the plane; then per landmark how far its
//                        single-view position moves across the views. Needs the map's points: the
//                        replay's, or with --poses the cloud.ply beside TRAJ.
//       --plane-from A,B,...  only these landmarks' picks outline the plane region (default all)
//       --plane-tol M    RANSAC inlier distance, map units (0.003)
//       --K FX,FY,CX,CY  intrinsics the scanner ran with, if not what this build's loader reads
//                        (older builds took calib.txt's, newer ones camera_info.txt's)
//       anything else is passed to replay (--no-dense, --td S, --no-imu, ...)
//
//   Poses. The map is rescaled and re-oriented when it becomes Metric and whenever the scale is
//   refined, and bundle adjustment moves keyframes after the fact, so a frame's pose as reported
//   at frame time is not in the final map's coordinates. Every observation is therefore given a
//   pose in the final map: a picked frame that is a keyframe uses the keyframe's final pose; any
//   other frame uses its frame-time pose carried into the final map by the similarity that takes
//   the nearest keyframes (as they were at that frame) onto the same keyframes at the end. The
//   size of that similarity (how much the map was rescaled since) and its misfit are printed.
//
//   Helpers for making and checking picks (no scanner involved; coordinates are always in the
//   stored, sensor-oriented image, pixel centres on integers):
//   sfm_host measure sheet DATASET OUT.png [--from A] [--to B] [--step S] [--cols C] [--thumb W]
//       contact sheet of frames A..B every S, rotated upright, labelled with the frame index
//   sfm_host measure frame DATASET OUT.png FRAME[,FRAME...] [--grid N] [--scale S] [--upright] [--picks P]
//       one frame with a labelled coordinate grid every N px (sensor coordinates)
//   sfm_host measure crop DATASET OUT.png FRAME X Y [FRAME X Y ...] [--half H] [--zoom Z]
//                        [--picks P] [--stretch] [--refine W]
//       enlarged crops around (X, Y), pixel ticks every 5 px; picks in P for those frames drawn;
//       --refine W: also the sub-pixel corner (cv::cornerSubPix, half-window W) nearest (X, Y)
//   sfm_host measure show DATASET PICKS OUT.png LANDMARK [--half H] [--zoom Z] [--stretch]
//       crops of every observation of one landmark
//   sfm_host measure edges DATASET OUT.png [--search PX] F X1 Y1 X2 Y2 X3 Y3 X4 Y4 ...
//       a corner where two straight edges meet (rounded corners): two rough points on each edge
//       are moved onto the strongest step near them; prints 'F L ...' picks lines and draws them
//   sfm_host measure quad DATASET OUT.png [--search PX] [--trim F] [--inside bright|dark] F X1 Y1 ... X4 Y4 ...
//       the same for the four corners of a quadrilateral outline, rough corners in order around it
//   sfm_host measure track DATASET OUT.png FRAME X Y F1,F2,...
//       follows (X, Y) with optical flow from FRAME to each Fi: rough positions to pick near
//   Crops are shown upright (as the phone was held) with ticks in sensor coordinates; --sensor
//   shows them as stored.
//
// PICKS file: '#' starts a comment. Lines:
//   landmark NAME [description...]     starts a landmark
//   FRAME X Y                          an observation of the current landmark (dataset frame
//                                      index as in frames.csv, pixel in the stored image)
//   FRAME L X1 Y1 X2 Y2 X3 Y3 X4 Y4    the same at the intersection of two straight edges, each
//                                      given by two points on it (rounded corners)
//   length NAME_A NAME_B METRES[+-SIGMA] [label...]   a known distance between two landmarks
//   length NAME_A NAME_B @KEY [label...]      known from a --ref file (another recording's result)
//   length NAME_A NAME_B ? [label...]         unknown: measured, and written to --results
//   same NAME_A NAME_B [label...]       two landmarks that are one physical point (e.g. picked in
//                                      different passes): their separation shows how far the
//                                      map disagrees with itself between those frames
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include "dataset.hpp"
#include "eval.hpp"
#include "replay_hooks.hpp"
#include "scanner.hpp"

int runReplay(int argc, char** argv);

ReplayHooks& replayHooks() {
  static ReplayHooks h;
  return h;
}

namespace {

// ---- Picks file ---------------------------------------------------------------------------

struct Obs {
  int frame = -1;
  double x = 0, y = 0;
  // A corner given as the intersection of two straight edges, each by two points on it (for
  // rounded corners: the edges' intersection is the same physical point from every view).
  std::vector<cv::Point2d> edge;
  std::vector<struct Mark> marks() const;
};
struct Landmark {
  std::string name, desc;
  std::vector<Obs> obs;
};
struct Length {
  std::string a, b, label;
  // Tape: a stated length (a tape measure, a published dimension), metres +- sigma. Ref: the
  // length `key` from a --ref file (another recording's result). Unknown: measured only, e.g.
  // to be written to --results for other recordings to use.
  enum Kind { Tape, Ref, Unknown } kind = Tape;
  double metres = 0, sigmaM = 0;
  std::string key;  // Ref: the key looked up; results are written under "A-B"
};
struct Picks {
  std::vector<Landmark> lms;
  std::vector<Length> lengths;
  std::vector<Length> same;  // pairs that are one physical point (metres unused)
  const Landmark* find(const std::string& n) const {
    for (const auto& l : lms)
      if (l.name == n) return &l;
    return nullptr;
  }
};

bool readPicks(const std::string& path, Picks& p) {
  std::ifstream f(path);
  if (!f) {
    std::fprintf(stderr, "cannot read %s\n", path.c_str());
    return false;
  }
  int ln = 0;
  for (std::string line; std::getline(f, line);) {
    ln++;
    const size_t h = line.find('#');
    if (h != std::string::npos) line.resize(h);
    std::stringstream ss(line);
    std::string w;
    if (!(ss >> w)) continue;
    auto rest = [&] {
      std::string r;
      std::getline(ss, r);
      const size_t a = r.find_first_not_of(" \t");
      return a == std::string::npos ? std::string() : r.substr(a);
    };
    if (w == "landmark") {
      Landmark l;
      if (!(ss >> l.name)) {
        std::fprintf(stderr, "%s:%d: landmark without a name\n", path.c_str(), ln);
        return false;
      }
      l.desc = rest();
      p.lms.push_back(l);
    } else if (w == "same") {
      Length L;
      if (!(ss >> L.a >> L.b)) {
        std::fprintf(stderr, "%s:%d: want 'same A B [label]'\n", path.c_str(), ln);
        return false;
      }
      L.label = rest();
      p.same.push_back(L);
    } else if (w == "length") {
      Length L;
      std::string v;
      if (!(ss >> L.a >> L.b >> v)) {
        std::fprintf(stderr, "%s:%d: want 'length A B METRES[+-SIGMA]|@KEY|? [label]'\n", path.c_str(), ln);
        return false;
      }
      if (v == "?") L.kind = Length::Unknown;
      else if (v[0] == '@') {
        L.kind = Length::Ref;
        L.key = v.substr(1);
      } else {
        const size_t pm = v.find("+-");
        L.metres = std::atof(v.c_str());
        if (pm != std::string::npos) L.sigmaM = std::atof(v.c_str() + pm + 2);
        if (!(L.metres > 0)) {
          std::fprintf(stderr, "%s:%d: bad length '%s'\n", path.c_str(), ln, v.c_str());
          return false;
        }
      }
      L.label = rest();
      p.lengths.push_back(L);
    } else {
      Obs o;
      std::stringstream s2(line);
      std::string second;
      bool ok = (bool)(s2 >> o.frame >> second) && !p.lms.empty();
      if (ok && second == "L") {
        double v[8];
        for (double& x : v) ok = ok && (bool)(s2 >> x);
        if (ok) {
          for (int i = 0; i < 4; i++) o.edge.emplace_back(v[2 * i], v[2 * i + 1]);
          // Intersection of line(p0, p1) and line(p2, p3).
          const cv::Vec3d l1 = cv::Vec3d(v[0], v[1], 1).cross(cv::Vec3d(v[2], v[3], 1));
          const cv::Vec3d l2 = cv::Vec3d(v[4], v[5], 1).cross(cv::Vec3d(v[6], v[7], 1));
          const cv::Vec3d X = l1.cross(l2);
          ok = std::abs(X[2]) > 1e-9;
          if (ok) {
            o.x = X[0] / X[2];
            o.y = X[1] / X[2];
          }
        }
      } else if (ok) {
        o.x = std::atof(second.c_str());
        ok = (bool)(s2 >> o.y);
      }
      if (!ok) {
        std::fprintf(stderr, "%s:%d: want 'FRAME X Y' or 'FRAME L X1 Y1 X2 Y2 X3 Y3 X4 Y4' (two edges) after a "
                     "landmark line\n", path.c_str(), ln);
        return false;
      }
      p.lms.back().obs.push_back(o);
    }
  }
  std::vector<Length> all = p.lengths;
  all.insert(all.end(), p.same.begin(), p.same.end());
  for (const auto& L : all)
    if (!p.find(L.a) || !p.find(L.b)) {
      std::fprintf(stderr, "%s: length %s-%s names an unknown landmark\n", path.c_str(), L.a.c_str(), L.b.c_str());
      return false;
    }
  return true;
}

// ---- Geometry -----------------------------------------------------------------------------

struct Ray {
  sfm::Pose P;
  cv::Point2d uv;
};

cv::Vec3d rayDir(const sfm::Intrinsics& K, const Ray& r) {
  cv::Vec3d d((r.uv.x - K.cx) / K.fx, (r.uv.y - K.cy) / K.fy, 1);
  d = r.P.R.t() * d;
  return d * (1 / cv::norm(d));
}

struct Tri {
  bool ok = false;
  cv::Vec3d X;
  cv::Matx33d cov = cv::Matx33d::zeros();  // for 1 px pick noise
  std::vector<double> resid;                // px, per ray
  std::vector<double> depth;
  double maxAngleDeg = 0;
};

// Midpoint (least squares over rays), then Gauss-Newton on the reprojection error.
Tri triangulate(const sfm::Intrinsics& K, const std::vector<Ray>& rays) {
  Tri T;
  if (rays.size() < 2) return T;
  cv::Matx33d A = cv::Matx33d::zeros();
  cv::Vec3d b(0, 0, 0);
  std::vector<cv::Vec3d> dirs;
  for (const Ray& r : rays) {
    const cv::Vec3d d = rayDir(K, r), C = r.P.center();
    dirs.push_back(d);
    const cv::Matx33d M = cv::Matx33d::eye() - d * d.t();
    A += M;
    b += M * C;
  }
  for (size_t i = 0; i < dirs.size(); i++)
    for (size_t k = i + 1; k < dirs.size(); k++)
      T.maxAngleDeg = std::max(T.maxAngleDeg, std::acos(std::min(1.0, dirs[i].dot(dirs[k]))) * 180 / CV_PI);
  if (std::abs(cv::determinant(A)) < 1e-12) return T;
  cv::Vec3d X = A.solve(b, cv::DECOMP_SVD);
  cv::Matx33d JtJ;
  for (int it = 0; it < 20; it++) {
    JtJ = cv::Matx33d::zeros();
    cv::Vec3d Jtr(0, 0, 0);
    for (const Ray& r : rays) {
      const cv::Vec3d p = r.P.apply(X);
      if (p[2] <= 1e-9) return T;
      const double u = K.fx * p[0] / p[2] + K.cx, v = K.fy * p[1] / p[2] + K.cy;
      const cv::Matx<double, 2, 3> Jp(K.fx / p[2], 0, -K.fx * p[0] / (p[2] * p[2]), 0, K.fy / p[2],
                                      -K.fy * p[1] / (p[2] * p[2]));
      const cv::Matx<double, 2, 3> J = Jp * r.P.R;
      const cv::Vec2d e(u - r.uv.x, v - r.uv.y);
      JtJ += J.t() * J;
      Jtr += J.t() * e;
    }
    const cv::Vec3d dx = JtJ.solve(-Jtr, cv::DECOMP_SVD);
    X += dx;
    if (cv::norm(dx) < 1e-12 * (1 + cv::norm(X))) break;
  }
  T.X = X;
  T.cov = JtJ.inv(cv::DECOMP_SVD);
  for (const Ray& r : rays) {
    cv::Point2d uv;
    double z = 0;
    sfm::project(K, r.P, X, uv, &z);
    T.resid.push_back(std::hypot(uv.x - r.uv.x, uv.y - r.uv.y));
    T.depth.push_back(z);
  }
  T.ok = true;
  return T;
}

double angleDeg(const cv::Matx33d& R) {
  return std::acos(std::max(-1.0, std::min(1.0, (cv::trace(R) - 1) / 2))) * 180 / CV_PI;
}

// ---- What the replay is watched for ------------------------------------------------------

struct FrameRec {
  int j = -1;
  sfm::FramePose fp;
  sfm::State state = sfm::State::Initializing;
  sfm::InertialState inertial = sfm::InertialState::Off;
  std::vector<std::pair<int, sfm::Pose>> kfs;  // keyframes as they were at this frame
};

// A pose for one observation, in the final map's coordinates.
struct ObsPose {
  bool ok = false;
  sfm::Pose P;     // final-map pose
  sfm::Pose raw;   // frame-time pose as reported
  bool rawOk = false, rawMetric = false;
  std::string how;
  double rescale = 1;  // final / frame-time scale of the map around this frame
};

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

ObsPose resolvePose(int k, const std::map<int, FrameRec>& recs, const std::map<int, sfm::Pose>& kfFinal) {
  ObsPose o;
  char buf[256];
  const auto it = recs.find(k);
  if (it == recs.end() || it->second.j < 0) {
    o.how = "frame not processed (outside the replay window?)";
    return o;
  }
  const FrameRec& r = it->second;
  const bool poseHere = r.fp.frame == r.j && r.fp.source != sfm::PoseSource::None;
  if (poseHere) {
    o.raw = r.fp.pose;
    o.rawOk = true;
    o.rawMetric = r.fp.metric;
  }
  const auto kf = kfFinal.find(r.j);
  if (kf != kfFinal.end()) {
    o.ok = true;
    o.P = kf->second;
    o.how = "keyframe, final pose";
    return o;
  }
  if (!poseHere) {
    std::snprintf(buf, sizeof buf, "no pose at this frame (%s)", stateName(r.state));
    o.how = buf;
    return o;
  }
  if (r.fp.source != sfm::PoseSource::Vision) {
    std::snprintf(buf, sizeof buf, "pose dead-reckoned from the IMU (%s), not used", stateName(r.state));
    o.how = buf;
    return o;
  }
  // The nearest keyframes (in frame index) that existed at this frame and still exist.
  std::vector<std::pair<int, size_t>> near;
  for (size_t i = 0; i < r.kfs.size(); i++)
    if (kfFinal.count(r.kfs[i].first)) near.emplace_back(std::abs(r.kfs[i].first - r.j), i);
  std::sort(near.begin(), near.end());
  if (near.size() > 6) near.resize(6);
  if (near.size() < 2) {
    o.how = "fewer than 2 keyframes to carry the frame pose into the final map";
    return o;
  }
  // Rotation of the similarity from the keyframe orientations (camera orientations are well
  // determined even when the keyframe centres are nearly collinear): R_now = R_then Rs^T.
  cv::Matx33d M = cv::Matx33d::zeros();
  for (const auto& n : near) {
    const sfm::Pose& then = r.kfs[n.second].second;
    const sfm::Pose& now = kfFinal.at(r.kfs[n.second].first);
    M += now.R.t() * then.R;
  }
  cv::Mat w, u, vt;
  cv::SVD::compute(cv::Mat(M), w, u, vt);
  cv::Matx33d U(u.ptr<double>()), Vt(vt.ptr<double>()), D = cv::Matx33d::eye();
  if (cv::determinant(U) * cv::determinant(Vt) < 0) D(2, 2) = -1;
  const cv::Matx33d Rs = U * D * Vt;
  // Scale and translation from the centres: C_now = s Rs C_then + T.
  cv::Vec3d m0(0, 0, 0), m1(0, 0, 0);
  for (const auto& n : near) {
    m0 += r.kfs[n.second].second.center();
    m1 += kfFinal.at(r.kfs[n.second].first).center();
  }
  m0 *= 1.0 / near.size();
  m1 *= 1.0 / near.size();
  double num = 0, den = 0;
  for (const auto& n : near) {
    const cv::Vec3d a = Rs * (r.kfs[n.second].second.center() - m0), b = kfFinal.at(r.kfs[n.second].first).center() - m1;
    num += a.dot(b);
    den += a.dot(a);
  }
  if (den <= 0) {
    o.how = "keyframes coincide";
    return o;
  }
  const double s = num / den;
  const cv::Vec3d Tt = m1 - s * (Rs * m0);
  double res2 = 0, rotMax = 0, spread = 0;
  for (const auto& n : near) {
    const sfm::Pose& then = r.kfs[n.second].second;
    const sfm::Pose& now = kfFinal.at(r.kfs[n.second].first);
    const cv::Vec3d e = now.center() - (s * (Rs * then.center()) + Tt);
    res2 += e.dot(e);
    spread = std::max(spread, cv::norm(now.center() - m1));
    rotMax = std::max(rotMax, angleDeg(now.R.t() * then.R * Rs.t()));
  }
  // World-to-camera under X' = s Rs X + T: R' = R Rs^T, t' = s t - R' T (camera coordinates
  // scale by s, which projection ignores).
  o.P.R = r.fp.pose.R * Rs.t();
  o.P.t = s * r.fp.pose.t - o.P.R * Tt;
  o.ok = true;
  o.rescale = s;
  std::snprintf(buf, sizeof buf,
                "frame pose carried by %zu kf (map scale x%.4f since; kf misfit %.1f%% of their %.3f spread, "
                "%.2f deg)",
                near.size(), s, 100 * std::sqrt(res2 / near.size()) / std::max(1e-12, spread), spread, rotMax);
  o.how = buf;
  return o;
}

// ---- Drawing ------------------------------------------------------------------------------

cv::Mat rotateUpright(const cv::Mat& m) {
  cv::Mat r;
  cv::rotate(m, r, cv::ROTATE_90_CLOCKWISE);
  return r;
}

void label(cv::Mat& img, const std::string& s, cv::Point p, double scale = 0.45, cv::Scalar c = {255, 255, 255}) {
  cv::putText(img, s, p, cv::FONT_HERSHEY_SIMPLEX, scale, {0, 0, 0}, 3, cv::LINE_AA);
  cv::putText(img, s, p, cv::FONT_HERSHEY_SIMPLEX, scale, c, 1, cv::LINE_AA);
}

struct Mark {
  double x, y;
  cv::Scalar color;
  std::string text;
};

// Enlarged crop of the sensor-oriented `img` around sensor pixel (cx, cy), marks at sub-pixel
// positions (sensor coordinates). Upright: shown rotated as the phone was held, ticks still
// labelled in sensor coordinates (x runs down, y runs right to left).
bool g_upright = true;
bool hair = false;

cv::Mat cropView(const cv::Mat& sensorImg, double cx, double cy, int half, int zoom, std::vector<Mark> marks,
                 bool stretch, const std::string& title) {
  const int H = sensorImg.rows;
  cv::Mat img = g_upright ? rotateUpright(sensorImg) : sensorImg;
  if (g_upright) {
    const double ux = H - 1 - cy, uy = cx;
    cx = ux;
    cy = uy;
    for (Mark& m : marks) {
      const double a = H - 1 - m.y, b = m.x;
      m.x = a;
      m.y = b;
    }
  }
  // Sensor coordinate shown on a column / row of the displayed image.
  auto colLabel = [&](int c) { return g_upright ? H - 1 - c : c; };
  const char* colName = g_upright ? "y" : "x";
  const char* rowName = g_upright ? "x" : "y";
  const int x0 = (int)std::lround(cx) - half, y0 = (int)std::lround(cy) - half, n = 2 * half + 1;
  cv::Mat patch(n, n, img.type(), cv::Scalar::all(0));
  for (int y = 0; y < n; y++)
    for (int x = 0; x < n; x++) {
      const int sx = x0 + x, sy = y0 + y;
      if (sx >= 0 && sy >= 0 && sx < img.cols && sy < img.rows) patch.at<cv::Vec3b>(y, x) = img.at<cv::Vec3b>(sy, sx);
    }
  if (stretch) {
    cv::Mat g;
    cv::cvtColor(patch, g, cv::COLOR_BGR2GRAY);
    double lo, hi;
    cv::minMaxLoc(g, &lo, &hi);
    if (hi > lo) patch.convertTo(patch, -1, 255.0 / (hi - lo), -lo * 255.0 / (hi - lo));
  }
  const int pad = 38;
  cv::Mat big;
  cv::resize(patch, big, cv::Size(n * zoom, n * zoom), 0, 0, cv::INTER_NEAREST);
  cv::Mat out(big.rows + pad + 18, big.cols + pad, CV_8UC3, cv::Scalar(40, 40, 40));
  big.copyTo(out(cv::Rect(pad, pad, big.cols, big.rows)));
  auto X = [&](double sx) { return pad + (sx - x0 + 0.5) * zoom; };
  auto Y = [&](double sy) { return pad + (sy - y0 + 0.5) * zoom; };
  label(out, colName, {2, 12}, 0.4, {0, 255, 255});
  label(out, rowName, {2, 28}, 0.4, {255, 255, 0});
  for (int i = 0; i < n; i++) {
    const int sx = x0 + i, sy = y0 + i, lx = colLabel(sx);
    if (lx % 5 == 0) {
      const int px = (int)X(sx);
      cv::line(out, {px, pad - (lx % 10 ? 4 : 8)}, {px, pad}, {200, 200, 200});
      cv::line(out, {px, pad}, {px, pad + big.rows}, {90, 90, 90}, 1);
      if (lx % 10 == 0) label(out, std::to_string(lx), {px - 10, pad - 10}, 0.35, {0, 255, 255});
    }
    if (sy % 5 == 0) {
      const int py = (int)Y(sy);
      cv::line(out, {pad - (sy % 10 ? 4 : 8), py}, {pad, py}, {200, 200, 200});
      cv::line(out, {pad, py}, {pad + big.cols, py}, {90, 90, 90}, 1);
      if (sy % 10 == 0) label(out, std::to_string(sy), {1, py + 4}, 0.35, {255, 255, 0});
    }
  }
  // Edge points (cyan-yellow), in pairs: a dot each and the line through each pair.
  {
    const cv::Scalar ec(0, 200, 255);
    std::vector<cv::Point2d> ep;
    for (const Mark& m : marks)
      if (m.color == ec) ep.emplace_back(X(m.x), Y(m.y));
    for (size_t i = 0; i + 1 < ep.size(); i += 2) {
      const cv::Point2d d = ep[i + 1] - ep[i];
      const double n = std::max(1e-9, std::hypot(d.x, d.y)), L = 2.0 * (out.cols + out.rows);
      cv::line(out, ep[i] - d * (L / n), ep[i] + d * (L / n), ec, 1, cv::LINE_AA);
    }
    for (const auto& p : ep) cv::circle(out, p, 3, {255, 0, 255}, -1, cv::LINE_AA);
  }
  for (const Mark& m : marks) {
    if (m.color == cv::Scalar(0, 200, 255)) continue;
    const cv::Point2d p(X(m.x), Y(m.y));
    // Hair lines across the crop (gap at the point), to check alignment with straight edges.
    const int r = hair ? std::max(big.cols, big.rows) : std::max(6, zoom);
    cv::line(out, p + cv::Point2d(-r, 0), p + cv::Point2d(-2, 0), m.color, 1, cv::LINE_AA);
    cv::line(out, p + cv::Point2d(r, 0), p + cv::Point2d(2, 0), m.color, 1, cv::LINE_AA);
    cv::line(out, p + cv::Point2d(0, -r), p + cv::Point2d(0, -2), m.color, 1, cv::LINE_AA);
    cv::line(out, p + cv::Point2d(0, r), p + cv::Point2d(0, 2), m.color, 1, cv::LINE_AA);
    if (!m.text.empty()) label(out, m.text, cv::Point(p) + cv::Point(10, -10), 0.4, m.color);
  }
  label(out, title, {4, out.rows - 5}, 0.42);
  return out;
}

cv::Mat montage(const std::vector<cv::Mat>& tiles, int cols) {
  if (tiles.empty()) return cv::Mat();
  int w = 0, h = 0;
  for (const auto& t : tiles) {
    w = std::max(w, t.cols);
    h = std::max(h, t.rows);
  }
  cols = std::max(1, std::min(cols, (int)tiles.size()));
  const int rows = ((int)tiles.size() + cols - 1) / cols;
  cv::Mat out(rows * h, cols * w, CV_8UC3, cv::Scalar(20, 20, 20));
  for (size_t i = 0; i < tiles.size(); i++)
    tiles[i].copyTo(out(cv::Rect((int)(i % cols) * w, (int)(i / cols) * h, tiles[i].cols, tiles[i].rows)));
  return out;
}

// Marks for a frame from a picks file (all landmarks seen in that frame).
std::vector<Mark> Obs::marks() const {
  std::vector<Mark> m = {{x, y, {0, 255, 0}, ""}};
  for (const auto& e : edge) m.push_back({e.x, e.y, {0, 200, 255}, ""});
  return m;
}

std::vector<Mark> picksIn(const Picks* p, int frame) {
  std::vector<Mark> m;
  if (!p) return m;
  for (const auto& l : p->lms)
    for (const auto& o : l.obs)
      if (o.frame == frame) {
        for (Mark k : o.marks()) {
          if (k.color == cv::Scalar(0, 255, 0)) k.text = l.name;
          m.push_back(k);
        }
      }
  return m;
}

// ---- Helper modes -------------------------------------------------------------------------

// A straight edge near the segment p0-p1: the strongest step (of the sign the segment's middle
// has) along the normal within +-search px at points along the segment, fitted with a line.
// Returns p0 and p1 moved onto that line; rms is the scatter of the edge points about it.
struct EdgeFit {
  cv::Point2d a, b;
  double rms = -1;
  int n = 0;
};
// want: +1 or -1 to accept only steps that brighten (darken) along the normal (-dy, dx) of
// p0->p1, 0 for either.
EdgeFit fitEdge(const cv::Mat& gray, cv::Point2d p0, cv::Point2d p1, double search, double trim = 0.1,
                int want = 0) {
  EdgeFit r{p0, p1};
  const cv::Point2d d0 = p1 - p0;
  const double len = std::hypot(d0.x, d0.y);
  if (len < 2) return r;
  const cv::Point2d d = d0 * (1 / len), n(-d.y, d.x);
  auto at = [&](cv::Point2d q) {
    float v = 0;
    cv::getRectSubPix(gray, {1, 1}, cv::Point2f((float)q.x, (float)q.y), cv::Mat(1, 1, CV_32F, &v), CV_32F);
    return (double)v;
  };
  const double h = 0.25;
  const int ns = (int)std::round(search / h);
  std::vector<double> ts;
  for (double t = trim * len; t <= (1 - trim) * len + 1e-9; t += std::max(1.0, (1 - 2 * trim) * len / 16))
    ts.push_back(t);
  std::vector<std::vector<double>> der(ts.size(), std::vector<double>(2 * ns + 1));
  std::vector<double> mean(2 * ns + 1, 0);
  for (size_t i = 0; i < ts.size(); i++)
    for (int k = -ns; k <= ns; k++) {
      const cv::Point2d c = p0 + d * ts[i] + n * (k * h);
      der[i][k + ns] = (at(c + n * 0.5) - at(c - n * 0.5));
      mean[k + ns] += der[i][k + ns];
    }
  int kb = 0;
  auto score = [&](double m) { return want == 0 ? std::abs(m) : want * m; };
  for (int k = 0; k <= 2 * ns; k++)
    if (score(mean[k]) > score(mean[kb])) kb = k;
  const double sgn = want != 0 ? want : (mean[kb] >= 0 ? 1 : -1);
  std::vector<cv::Point2f> pts;
  for (size_t i = 0; i < ts.size(); i++) {
    int best = -1;
    for (int k = std::max(1, kb - 6); k <= std::min(2 * ns - 1, kb + 6); k++)
      if (best < 0 || sgn * der[i][k] > sgn * der[i][best]) best = k;
    if (best < 1 || best > 2 * ns - 1 || sgn * der[i][best] <= 0) continue;
    const double ym = sgn * der[i][best - 1], y0 = sgn * der[i][best], yp = sgn * der[i][best + 1];
    const double den = ym - 2 * y0 + yp, off = den < 0 ? 0.5 * (ym - yp) / den : 0;
    if (std::abs(off) > 0.5) continue;  // not a peak: the step lies beyond the window
    const cv::Point2d c = p0 + d * ts[i] + n * ((best - ns + off) * h);
    pts.emplace_back((float)c.x, (float)c.y);
  }
  if (pts.size() < 3) return r;
  cv::Vec4f L;
  cv::fitLine(pts, L, cv::DIST_HUBER, 0, 0.01, 0.01);
  const cv::Point2d u(L[0], L[1]), o(L[2], L[3]);
  r.a = o + u * (p0 - o).dot(u);
  r.b = o + u * (p1 - o).dot(u);
  const cv::Point2d nn(-u.y, u.x);
  double ss = 0;
  for (const auto& q : pts) ss += std::pow((cv::Point2d(q) - o).dot(nn), 2);
  r.rms = std::sqrt(ss / pts.size());
  r.n = (int)pts.size();
  return r;
}

int helperMain(int argc, char** argv) {
  const std::string mode = argv[2];
  std::vector<std::string> pos;
  int from = 0, to = -1, step = 30, cols = 8, thumb = 160, grid = 50, half = 20, zoom = 12, refine = 0;
  double scale = 2, search = 3, trim = 0.1;
  int inside = 0;  // quad: +1 inside brighter than outside, -1 darker
  bool upright = false, stretch = false;
  std::string picksPath;
  for (int i = 3; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    if (a == "--from") from = std::atoi(next().c_str());
    else if (a == "--to") to = std::atoi(next().c_str());
    else if (a == "--step") step = std::max(1, std::atoi(next().c_str()));
    else if (a == "--cols") cols = std::atoi(next().c_str());
    else if (a == "--thumb") thumb = std::atoi(next().c_str());
    else if (a == "--grid") grid = std::atoi(next().c_str());
    else if (a == "--scale") scale = std::atof(next().c_str());
    else if (a == "--half") half = std::atoi(next().c_str());
    else if (a == "--zoom") zoom = std::atoi(next().c_str());
    else if (a == "--refine") refine = std::atoi(next().c_str());
    else if (a == "--search") search = std::atof(next().c_str());
    else if (a == "--trim") trim = std::atof(next().c_str());
    else if (a == "--inside") {
      const std::string v = next();
      inside = v == "bright" ? 1 : v == "dark" ? -1 : 0;
    }
    else if (a == "--upright") upright = true;
    else if (a == "--sensor") g_upright = false;
    else if (a == "--hair") hair = true;
    else if (a == "--stretch") stretch = true;
    else if (a == "--picks") picksPath = next();
    else pos.push_back(a);
  }
  Picks picks;
  if (!picksPath.empty() && !readPicks(picksPath, picks)) return 2;
  const Picks* pp = picksPath.empty() ? nullptr : &picks;
  if (pos.size() < 2) {
    std::fprintf(stderr, "usage: see the top of host/measure.cpp\n");
    return 2;
  }
  Sequence q;
  if (!loadPhone(pos[0], q)) return 1;
  const std::string out = pos[1];
  const int nf = (int)q.files.size();
  if (mode == "sheet") {
    if (to < 0 || to >= nf) to = nf - 1;
    std::vector<cv::Mat> tiles;
    for (int k = from; k <= to; k += step) {
      cv::Mat u = rotateUpright(q.load(k)), t;
      cv::resize(u, t, cv::Size(thumb, thumb * u.rows / u.cols), 0, 0, cv::INTER_AREA);
      label(t, std::to_string(k), {3, 14});
      tiles.push_back(t);
    }
    cv::imwrite(out, montage(tiles, cols));
  } else if (mode == "frame") {
    if (pos.size() < 3) return 2;
    std::vector<cv::Mat> tiles;
    std::stringstream fl(pos[2]);
    for (std::string fs; std::getline(fl, fs, ',');) {
    const int k = std::atoi(fs.c_str());
    cv::Mat img = q.load(k), big;
    cv::resize(img, big, cv::Size(), scale, scale, cv::INTER_CUBIC);
    for (int x = 0; x < img.cols; x += grid) {
      cv::line(big, {(int)(x * scale), 0}, {(int)(x * scale), big.rows}, {0, 255, 255}, 1);
    }
    for (int y = 0; y < img.rows; y += grid) cv::line(big, {0, (int)(y * scale)}, {big.cols, (int)(y * scale)}, {255, 255, 0}, 1);
    for (const Mark& m : picksIn(pp, k)) {
      cv::circle(big, cv::Point2d(m.x * scale, m.y * scale), 6, m.color, 1, cv::LINE_AA);
    }
    if (upright) big = rotateUpright(big);
    // Labels after rotation so they read upright: sensor x runs down the upright image, sensor y
    // runs right to left.
    for (int x = 0; x < img.cols; x += grid) {
      const cv::Point p = upright ? cv::Point(2, (int)(x * scale) + 12) : cv::Point((int)(x * scale) + 2, 12);
      label(big, "x" + std::to_string(x), p, 0.4, {0, 255, 255});
    }
    for (int y = 0; y < img.rows; y += grid) {
      const cv::Point p = upright ? cv::Point(big.cols - 1 - (int)(y * scale) + 2, big.rows - 4)
                                  : cv::Point(2, (int)(y * scale) + 12);
      label(big, "y" + std::to_string(y), p, 0.4, {255, 255, 0});
    }
    for (const Mark& m : picksIn(pp, k)) {
      const cv::Point p = upright ? cv::Point(big.cols - 1 - (int)(m.y * scale) + 8, (int)(m.x * scale))
                                  : cv::Point((int)(m.x * scale) + 8, (int)(m.y * scale));
      label(big, m.text, p, 0.45, m.color);
    }
    label(big, "frame " + std::to_string(k), {big.cols / 2 - 40, 30}, 0.7);
    tiles.push_back(big);
    }
    cv::imwrite(out, montage(tiles, cols > 0 ? std::min(cols, 3) : 3));
  } else if (mode == "crop") {
    std::vector<cv::Mat> tiles;
    for (size_t i = 2; i + 2 < pos.size(); i += 3) {
      const int k = std::atoi(pos[i].c_str());
      const double x = std::atof(pos[i + 1].c_str()), y = std::atof(pos[i + 2].c_str());
      cv::Mat img = q.load(k);
      std::vector<Mark> marks = picksIn(pp, k);
      if (!pp) marks.push_back({x, y, {0, 0, 255}, ""});
      char t[96];
      std::snprintf(t, sizeof t, "frame %d (%.1f, %.1f)", k, x, y);
      if (refine > 0) {
        // Sub-pixel corner: the point all the edges in the window pass through (a vertex where
        // two or three edges meet). Only a suggestion: check it on the crop.
        cv::Mat g;
        cv::cvtColor(img, g, cv::COLOR_BGR2GRAY);
        std::vector<cv::Point2f> c = {cv::Point2f((float)x, (float)y)};
        cv::cornerSubPix(g, c, cv::Size(refine, refine), cv::Size(-1, -1),
                         cv::TermCriteria(cv::TermCriteria::EPS + cv::TermCriteria::COUNT, 100, 0.005));
        marks.push_back({c[0].x, c[0].y, {0, 255, 0}, ""});
        std::printf("frame %d: (%.1f, %.1f) refined to %.2f %.2f\n", k, x, y, c[0].x, c[0].y);
        std::snprintf(t, sizeof t, "f%d (%.1f, %.1f) -> (%.2f, %.2f)", k, x, y, c[0].x, c[0].y);
      }
      tiles.push_back(cropView(img, x, y, half, zoom, marks, stretch, t));
    }
    cv::imwrite(out, montage(tiles, cols > 0 ? std::min(cols, 3) : 3));
  } else if (mode == "edges") {
    // Corners as the meeting point of two straight edges: F X1 Y1 X2 Y2 X3 Y3 X4 Y4 per corner,
    // two rough points on each edge. Prints each as a picks line with the points moved onto the
    // fitted edges (--search 0: as given), and draws them: check the lines lie on the edges.
    std::vector<cv::Mat> tiles;
    for (size_t i = 2; i + 8 < pos.size(); i += 9) {
      const int k = std::atoi(pos[i].c_str());
      double v[8];
      for (int j = 0; j < 8; j++) v[j] = std::atof(pos[i + 1 + j].c_str());
      cv::Mat img = q.load(k), g;
      cv::cvtColor(img, g, cv::COLOR_BGR2GRAY);
      g.convertTo(g, CV_32F);
      cv::GaussianBlur(g, g, cv::Size(0, 0), 0.7);
      EdgeFit e1{{v[0], v[1]}, {v[2], v[3]}}, e2{{v[4], v[5]}, {v[6], v[7]}};
      if (search > 0) {
        e1 = fitEdge(g, e1.a, e1.b, search);
        e2 = fitEdge(g, e2.a, e2.b, search);
      }
      Obs o;
      o.frame = k;
      o.edge = {e1.a, e1.b, e2.a, e2.b};
      const cv::Vec3d l1 = cv::Vec3d(e1.a.x, e1.a.y, 1).cross(cv::Vec3d(e1.b.x, e1.b.y, 1));
      const cv::Vec3d l2 = cv::Vec3d(e2.a.x, e2.a.y, 1).cross(cv::Vec3d(e2.b.x, e2.b.y, 1));
      const cv::Vec3d X = l1.cross(l2);
      o.x = X[0] / X[2];
      o.y = X[1] / X[2];
      std::printf("%d L %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f   # corner %.2f %.2f; edge rms %.2f/%.2f px from "
                  "%d/%d points\n",
                  k, e1.a.x, e1.a.y, e1.b.x, e1.b.y, e2.a.x, e2.a.y, e2.b.x, e2.b.y, o.x, o.y, e1.rms, e2.rms, e1.n,
                  e2.n);
      char t[96];
      std::snprintf(t, sizeof t, "f%d (%.1f, %.1f)", k, o.x, o.y);
      tiles.push_back(cropView(img, o.x, o.y, half, zoom, o.marks(), stretch, t));
    }
    cv::imwrite(out, montage(tiles, cols > 0 ? std::min(cols, 3) : 3));
  } else if (mode == "quad") {
    // A quadrilateral outline (a keyboard well, a mat): F then its four rough corners in order
    // around it. Each side is fitted (the middle of it, --trim at each end) and each corner is the
    // meeting point of its two sides: prints one 'F L ...' picks line per corner, in the order
    // given, and draws them.
    std::vector<cv::Mat> tiles;
    for (size_t i = 2; i + 8 < pos.size(); i += 9) {
      const int k = std::atoi(pos[i].c_str());
      cv::Point2d c[4];
      for (int j = 0; j < 4; j++) c[j] = {std::atof(pos[i + 1 + 2 * j].c_str()), std::atof(pos[i + 2 + 2 * j].c_str())};
      cv::Mat img = q.load(k), g;
      cv::cvtColor(img, g, cv::COLOR_BGR2GRAY);
      g.convertTo(g, CV_32F);
      cv::GaussianBlur(g, g, cv::Size(0, 0), 0.7);
      EdgeFit e[4];
      for (int it = 0; it < 3; it++) {
        // Then twice more from the corners found, searching closer.
        const cv::Point2d cen = (c[0] + c[1] + c[2] + c[3]) * 0.25;
        for (int j = 0; j < 4; j++) {
          const cv::Point2d a = c[j], b = c[(j + 1) % 4], n(-(b - a).y, (b - a).x);
          const bool outward = n.dot((a + b) * 0.5 - cen) > 0;
          // inside bright: darker going out
          const int want = inside == 0 ? 0 : (outward ? -inside : inside);
          e[j] = fitEdge(g, a, b, it == 0 ? search : std::min(search, 2.5), trim, want);
        }
        for (int j = 0; j < 4; j++) {
          const EdgeFit &a = e[(j + 3) % 4], &b = e[j];
          const cv::Vec3d X = cv::Vec3d(a.a.x, a.a.y, 1).cross(cv::Vec3d(a.b.x, a.b.y, 1))
                                  .cross(cv::Vec3d(b.a.x, b.a.y, 1).cross(cv::Vec3d(b.b.x, b.b.y, 1)));
          if (std::abs(X[2]) > 1e-9) c[j] = {X[0] / X[2], X[1] / X[2]};
        }
      }
      std::vector<Mark> all;
      cv::Point2d mid(0, 0);
      std::printf("frame %d: side rms", k);
      for (int j = 0; j < 4; j++) std::printf(" %.2f(%d)", e[j].rms, e[j].n);
      std::printf(" px\n");
      for (int j = 0; j < 4; j++) {
        const EdgeFit &a = e[(j + 3) % 4], &b = e[j];
        Obs o;
        o.frame = k;
        o.edge = {a.a, a.b, b.a, b.b};
        const cv::Vec3d l1 = cv::Vec3d(a.a.x, a.a.y, 1).cross(cv::Vec3d(a.b.x, a.b.y, 1));
        const cv::Vec3d l2 = cv::Vec3d(b.a.x, b.a.y, 1).cross(cv::Vec3d(b.b.x, b.b.y, 1));
        const cv::Vec3d X = l1.cross(l2);
        o.x = X[0] / X[2];
        o.y = X[1] / X[2];
        mid += cv::Point2d(o.x, o.y) * 0.25;
        std::printf("%d L %.1f %.1f %.1f %.1f %.1f %.1f %.1f %.1f   # corner %d at %.1f %.1f\n", k, a.a.x, a.a.y, a.b.x,
                    a.b.y, b.a.x, b.a.y, b.b.x, b.b.y, j + 1, o.x, o.y);
        all.push_back({o.x, o.y, {0, 255, 0}, ""});
      }
      for (int j = 0; j < 4; j++) {
        all.push_back({e[j].a.x, e[j].a.y, {0, 200, 255}, ""});
        all.push_back({e[j].b.x, e[j].b.y, {0, 200, 255}, ""});
      }
      double r = 0;
      for (const auto& m : all) r = std::max(r, std::hypot(m.x - mid.x, m.y - mid.y));
      const int hz = std::max(10, (int)r + 8), zz = std::max(1, std::min(zoom, 360 / hz));
      char t[64];
      std::snprintf(t, sizeof t, "f%d", k);
      tiles.push_back(cropView(img, mid.x, mid.y, hz, zz, all, stretch, t));
    }
    cv::imwrite(out, montage(tiles, 2));
  } else if (mode == "track") {
    // Rough positions only (optical flow drifts at a silhouette): where to look in other frames.
    if (pos.size() < 6) return 2;
    const int f0 = std::atoi(pos[2].c_str());
    const cv::Point2f p0((float)std::atof(pos[3].c_str()), (float)std::atof(pos[4].c_str()));
    std::vector<int> targets;
    for (const std::string& t : [&] {
           std::vector<std::string> v;
           std::stringstream ss(pos[5]);
           for (std::string x; std::getline(ss, x, ',');) v.push_back(x);
           return v;
         }())
      targets.push_back(std::atoi(t.c_str()));
    std::vector<cv::Mat> tiles;
    for (int tf : targets) {
      cv::Point2f p = p0;
      cv::Mat prev;
      cv::cvtColor(q.load(f0), prev, cv::COLOR_BGR2GRAY);
      const int dirn = tf >= f0 ? 1 : -1;
      bool ok = true;
      for (int k = f0 + dirn; ok && k != tf + dirn; k += dirn) {
        cv::Mat cur;
        cv::cvtColor(q.load(k), cur, cv::COLOR_BGR2GRAY);
        std::vector<cv::Point2f> a = {p}, b;
        std::vector<uchar> st;
        std::vector<float> err;
        cv::calcOpticalFlowPyrLK(prev, cur, a, b, st, err, cv::Size(31, 31), 3);
        ok = st[0] && b[0].x >= 0 && b[0].y >= 0 && b[0].x < cur.cols && b[0].y < cur.rows;
        if (ok) p = b[0];
        prev = cur;
      }
      std::printf("frame %d: %s (%.1f, %.1f)\n", tf, ok ? "about" : "lost near", p.x, p.y);
      char t[64];
      std::snprintf(t, sizeof t, "frame %d ~(%.1f, %.1f)%s", tf, p.x, p.y, ok ? "" : " LOST");
      tiles.push_back(cropView(q.load(tf), p.x, p.y, half, zoom, {{p.x, p.y, {0, 0, 255}, ""}}, stretch, t));
    }
    cv::imwrite(out, montage(tiles, 4));
  } else if (mode == "show") {
    if (pos.size() < 4) return 2;
    if (!readPicks(pos[1], picks)) return 2;
    const Landmark* l = picks.find(pos[3]);
    if (!l) {
      std::fprintf(stderr, "no landmark %s\n", pos[3].c_str());
      return 2;
    }
    std::vector<cv::Mat> tiles;
    for (const Obs& o : l->obs) {
      char t[64];
      std::snprintf(t, sizeof t, "%s f%d (%.1f, %.1f)", l->name.c_str(), o.frame, o.x, o.y);
      tiles.push_back(cropView(q.load(o.frame), o.x, o.y, half, zoom, o.marks(), stretch, t));
    }
    cv::imwrite(pos[2], montage(tiles, 3));
    return 0;
  } else {
    std::fprintf(stderr, "unknown measure mode %s\n", mode.c_str());
    return 2;
  }
  std::printf("wrote %s\n", out.c_str());
  return 0;
}

// ---- Single-view measurement against the map's local plane -------------------------------

struct Plane {
  bool ok = false;
  cv::Vec3d n, p0;  // unit normal and a point on it
  int sel = 0, inl = 0;
  double rms = 0;
};

// RANSAC (fixed seed) on `pts`, then least squares on the inliers, twice.
Plane fitPlane(const std::vector<cv::Vec3d>& pts, double tol) {
  Plane best;
  best.sel = (int)pts.size();
  if (pts.size() < 10) return best;
  uint64_t s = 88172645463325252ull;
  auto rnd = [&](size_t n) {
    s ^= s << 13, s ^= s >> 7, s ^= s << 17;
    return (size_t)(s % n);
  };
  int bestCount = 0;
  cv::Vec3d bn, bp;
  for (int it = 0; it < 600; it++) {
    const cv::Vec3d a = pts[rnd(pts.size())], b = pts[rnd(pts.size())], c = pts[rnd(pts.size())];
    cv::Vec3d n = (b - a).cross(c - a);
    const double nn = cv::norm(n);
    if (nn < 1e-12) continue;
    n *= 1 / nn;
    int cnt = 0;
    for (const auto& X : pts) cnt += std::abs(n.dot(X - a)) < tol;
    if (cnt > bestCount) bestCount = cnt, bn = n, bp = a;
  }
  if (bestCount < 3) return best;
  for (int round = 0; round < 2; round++) {
    std::vector<cv::Vec3d> in;
    for (const auto& X : pts)
      if (std::abs(bn.dot(X - bp)) < tol) in.push_back(X);
    if (in.size() < 3) return best;
    cv::Vec3d m(0, 0, 0);
    for (const auto& X : in) m += X;
    m *= 1.0 / in.size();
    cv::Matx33d C = cv::Matx33d::zeros();
    for (const auto& X : in) C += (X - m) * (X - m).t();
    cv::Mat w, u, vt;
    cv::SVD::compute(cv::Mat(C), w, u, vt);
    bn = cv::Vec3d(vt.at<double>(2, 0), vt.at<double>(2, 1), vt.at<double>(2, 2));
    bp = m;
  }
  best.ok = true;
  best.n = bn;
  best.p0 = bp;
  double ss = 0;
  for (const auto& X : pts) {
    const double d = bn.dot(X - bp);
    if (std::abs(d) < tol) best.inl++, ss += d * d;
  }
  best.rms = std::sqrt(ss / std::max(1, best.inl));
  return best;
}

void singleViewReport(const Picks& picks, const sfm::Intrinsics& K, const std::function<ObsPose(int)>& poseOf,
                      const std::vector<cv::Vec3d>& mapPts, const std::set<std::string>& planeFrom, double tol,
                      const char* unit) {
  std::printf("\n== single view: each pick's ray against the plane of the map's points inside that frame's picks "
              "(%zu map points)\n", mapPts.size());
  std::map<int, std::map<std::string, cv::Point2d>> byFrame;
  for (const auto& l : picks.lms)
    for (const auto& o : l.obs) byFrame[o.frame][l.name] = {o.x, o.y};
  std::map<std::string, std::vector<std::pair<int, cv::Vec3d>>> pos;  // landmark -> (frame, X)
  std::map<std::string, std::vector<double>> lens;                     // "A-B" -> per-view lengths
  std::map<std::string, std::vector<double>> angs;                     // "A-B-C" -> per-view angles
  for (const auto& fr : byFrame) {
    const int k = fr.first;
    const ObsPose op = poseOf(k);
    if (!op.ok) {
      std::printf("frame %5d: no pose (%s)\n", k, op.how.c_str());
      continue;
    }
    std::vector<cv::Point2f> outline;
    for (const auto& kv : fr.second)
      if (planeFrom.empty() || planeFrom.count(kv.first)) outline.emplace_back((float)kv.second.x, (float)kv.second.y);
    if (outline.size() < 3) {
      std::printf("frame %5d: fewer than 3 picks to outline the plane region\n", k);
      continue;
    }
    std::vector<cv::Point2f> hull;
    cv::convexHull(outline, hull);
    cv::Point2f mc(0, 0);
    for (const auto& h : hull) mc += h;
    mc *= 1.0f / hull.size();
    for (auto& h : hull) h = mc + 1.15f * (h - mc);
    std::vector<cv::Vec3d> sel;
    for (const auto& X : mapPts) {
      const cv::Vec3d Xc = op.P.R * X + op.P.t;
      if (Xc[2] < 0.02) continue;
      const cv::Point2f uv((float)(K.fx * Xc[0] / Xc[2] + K.cx), (float)(K.fy * Xc[1] / Xc[2] + K.cy));
      if (cv::pointPolygonTest(hull, uv, false) >= 0) sel.push_back(X);
    }
    const Plane pl = fitPlane(sel, tol);
    if (!pl.ok) {
      std::printf("frame %5d: no plane (%d map points in the region)\n", k, pl.sel);
      continue;
    }
    const cv::Vec3d C = op.P.center();
    std::printf("frame %5d: plane from %d of %d points, RMS %.1f mm, tilt from level %.1f deg, camera %.3f %s above "
                "it\n",
                k, pl.inl, pl.sel, 1000 * pl.rms, std::acos(std::min(1.0, std::abs(pl.n[2]))) * 180 / CV_PI,
                std::abs(pl.n.dot(C - pl.p0)), unit);
    std::map<std::string, cv::Vec3d> X;
    for (const auto& kv : fr.second) {
      const cv::Vec3d d = rayDir(K, {op.P, kv.second});
      const double den = pl.n.dot(d);
      if (std::abs(den) < 1e-6) continue;
      const double sR = pl.n.dot(pl.p0 - C) / den;
      if (sR <= 0) continue;
      X[kv.first] = C + sR * d;
      pos[kv.first].push_back({k, X[kv.first]});
      std::printf("    %-8s (%7.4f, %7.4f, %7.4f)  range %.3f\n", kv.first.c_str(), X[kv.first][0], X[kv.first][1],
                  X[kv.first][2], sR);
    }
    auto has = [&](const std::string& n) { return X.count(n) > 0; };
    for (const auto& L : picks.lengths) {
      if (!has(L.a) || !has(L.b)) continue;
      const double D = cv::norm(X[L.a] - X[L.b]);
      lens[L.a + "-" + L.b].push_back(D);
      if (L.kind == Length::Unknown)
        std::printf("    %s-%s %.4f %s\n", L.a.c_str(), L.b.c_str(), D, unit);
      else
        std::printf("    %s-%s %.4f %s against %.4f: %+.1f%%\n", L.a.c_str(), L.b.c_str(), D, unit, L.metres,
                    100 * (D / L.metres - 1));
    }
    // Corner angles: at B for listed A-B and B-C whose listed A-C is longer than both.
    auto listed = [&](const std::string& a, const std::string& b) {
      for (const auto& L : picks.lengths)
        if ((L.a == a && L.b == b) || (L.a == b && L.b == a)) return true;
      return false;
    };
    for (const auto& b : X)
      for (const auto& a : X)
        for (const auto& c : X) {
          if (a.first >= c.first || a.first == b.first || c.first == b.first) continue;
          if (!listed(a.first, b.first) || !listed(b.first, c.first) || !listed(a.first, c.first)) continue;
          const cv::Vec3d u = a.second - b.second, v = c.second - b.second;
          const double ac = cv::norm(a.second - c.second);
          if (ac <= cv::norm(u) || ac <= cv::norm(v)) continue;
          const double ang = std::acos(u.dot(v) / (cv::norm(u) * cv::norm(v))) * 180 / CV_PI;
          angs[a.first + "-" + b.first + "-" + c.first].push_back(ang);
          std::printf("    angle at %s (%s, %s) %.1f deg\n", b.first.c_str(), a.first.c_str(), c.first.c_str(), ang);
        }
  }
  auto stats = [](std::vector<double> v, double& med, double& lo, double& hi) {
    std::sort(v.begin(), v.end());
    med = v.size() % 2 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2;
    lo = v.front(), hi = v.back();
  };
  std::printf("single view, over the views:\n");
  for (const auto& L : picks.lengths) {
    const auto it = lens.find(L.a + "-" + L.b);
    if (it == lens.end()) continue;
    double med, lo, hi;
    stats(it->second, med, lo, hi);
    std::printf("  %s-%s: %zu views, median %.4f (%.4f .. %.4f) %s", L.a.c_str(), L.b.c_str(), it->second.size(), med,
                lo, hi, unit);
    if (L.kind != Length::Unknown) std::printf(", median %+.1f%% against %.4f", 100 * (med / L.metres - 1), L.metres);
    std::printf("\n");
  }
  for (const auto& kv : angs) {
    double med, lo, hi;
    stats(kv.second, med, lo, hi);
    std::printf("  angle %s: median %.1f deg (%.1f .. %.1f)\n", kv.first.c_str(), med, lo, hi);
  }
  for (const auto& kv : pos) {
    if (kv.second.size() < 2) continue;
    double worst = 0;
    std::string wp;
    for (size_t i = 0; i < kv.second.size(); i++)
      for (size_t j = i + 1; j < kv.second.size(); j++) {
        const double d = cv::norm(kv.second[i].second - kv.second[j].second);
        if (d > worst) {
          worst = d;
          wp = "frames " + std::to_string(kv.second[i].first) + " and " + std::to_string(kv.second[j].first);
        }
      }
    std::printf("  %s: single-view position moves by up to %.4f %s across %zu views (%s); from the first view:",
                kv.first.c_str(), worst, unit, kv.second.size(), wp.c_str());
    for (const auto& fx : kv.second)
      std::printf(" f%d %.4f", fx.first, cv::norm(fx.second - kv.second.front().second));
    std::printf("\n");
  }
}

}  // namespace

// ---- The measurement ----------------------------------------------------------------------

int runMeasure(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: sfm_host measure DATASET PICKS [--max-err PCT] [--pick-sigma PX] [--draw DIR] "
                         "[--out DIR] [replay options]\n       sfm_host measure sheet|frame|crop|show ...\n");
    return 2;
  }
  {
    const std::string m = argv[2];
    if (m == "sheet" || m == "frame" || m == "crop" || m == "show" || m == "track" || m == "edges" ||
        m == "quad")
      return helperMain(argc, argv);
  }
  if (argc < 4) {
    std::fprintf(stderr, "usage: sfm_host measure DATASET PICKS ...\n");
    return 2;
  }
  const std::string dir = argv[2], picksPath = argv[3];
  double maxErr = -1, sigma = 1.0;
  std::string drawDir, outDir;
  std::vector<int> propose;
  std::vector<std::string> refPaths;
  std::string resultsPath;
  std::string posesPath;
  bool posesMetric = false;
  bool singleView = false;
  std::set<std::string> planeFrom;
  double planeTol = 0.003;
  double Kover[4] = {0, 0, 0, 0};
  std::vector<std::string> pass;
  for (int i = 4; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    if (a == "--max-err") maxErr = std::atof(next().c_str());
    else if (a == "--pick-sigma") sigma = std::atof(next().c_str());
    else if (a == "--draw") drawDir = next();
    else if (a == "--out") outDir = next();
    else if (a == "--propose") {
      const std::string v = next();
      int a0 = 0, b0 = 0, st = 1;
      if (std::sscanf(v.c_str(), "%d:%d:%d", &a0, &b0, &st) == 3)
        for (int k = a0; k <= b0; k += std::max(1, st)) propose.push_back(k);
      else {
        std::stringstream ss(v);
        for (std::string x; std::getline(ss, x, ',');) propose.push_back(std::atoi(x.c_str()));
      }
    } else if (a == "--ref") refPaths.push_back(next());
    else if (a == "--results") resultsPath = next();
    else if (a == "--poses") posesPath = next();
    else if (a == "--poses-metric") posesMetric = true;
    else if (a == "--single-view") singleView = true;
    else if (a == "--plane-from") {
      std::stringstream ss(next());
      for (std::string x; std::getline(ss, x, ',');) planeFrom.insert(x);
    } else if (a == "--plane-tol") planeTol = std::atof(next().c_str());
    else if (a == "--K") {
      if (std::sscanf(next().c_str(), "%lf,%lf,%lf,%lf", &Kover[0], &Kover[1], &Kover[2], &Kover[3]) != 4) {
        std::fprintf(stderr, "--K wants FX,FY,CX,CY\n");
        return 2;
      }
    } else pass.push_back(a);
  }
  Picks picks;
  if (!readPicks(picksPath, picks)) return 2;
  {
    std::map<std::string, std::pair<double, double>> refs;
    for (const auto& rp : refPaths) {
      std::ifstream rf(rp);
      if (!rf) {
        std::fprintf(stderr, "cannot read %s\n", rp.c_str());
        return 2;
      }
      for (std::string line; std::getline(rf, line);) {
        std::stringstream ls(line.substr(0, line.find('#')));
        std::string key;
        double m, sg;
        if (ls >> key >> m >> sg) refs[key] = {m, sg};
      }
    }
    for (auto& L : picks.lengths)
      if (L.kind == Length::Ref) {
        if (!refs.count(L.key)) {
          std::fprintf(stderr, "length %s-%s wants @%s: not in any --ref file\n", L.a.c_str(), L.b.c_str(),
                       L.key.c_str());
          return 2;
        }
        L.metres = refs[L.key].first;
        L.sigmaM = refs[L.key].second;
      }
  }
  std::set<int> wanted;
  for (const auto& l : picks.lms)
    for (const auto& o : l.obs) wanted.insert(o.frame);
  for (int k : propose) wanted.insert(k);

  // Watch the replay.
  std::map<int, FrameRec> recs;
  std::map<int, sfm::Pose> kfFinal;
  bool ended = false, metricEnd = false;
  sfm::InertialState inertialEnd = sfm::InertialState::Off;
  int firstMetricK = -1;
  std::map<int, sfm::Pose> tumKf;  // --poses: dataset frame -> keyframe pose
  std::vector<cv::Vec3d> mapPts;   // --single-view: the final map's points
  if (posesPath.empty()) {
  replayHooks().afterFrame = [&](int j, int k, const sfm::Scanner& s) {
    const sfm::Status st = s.status();
    if (firstMetricK < 0 && st.inertial == sfm::InertialState::Metric) firstMetricK = k;
    if (!wanted.count(k)) return;
    FrameRec r;
    r.j = j;
    r.fp = s.framePose();
    r.state = st.state;
    r.inertial = st.inertial;
    r.kfs = s.keyframePoses();
    recs[k] = r;
  };
  replayHooks().atEnd = [&](const sfm::Scanner& s, const std::map<int, int>&) {
    for (const auto& kf : s.keyframePoses()) kfFinal[kf.first] = kf.second;
    const auto snap = s.snapshot();
    if (singleView && snap->points)
      for (const auto& v : *snap->points) mapPts.emplace_back(v.x, v.y, v.z);
    metricEnd = snap->metric;
    inertialEnd = s.status().inertial;
    ended = true;
  };
  std::vector<std::string> args = {"sfm_host", "replay", dir, "--out", outDir};
  for (const auto& a : pass) args.push_back(a);
  std::vector<char*> av;
  for (auto& a : args) av.push_back(&a[0]);
  std::printf("== replay (as `sfm_host replay %s", dir.c_str());
  for (const auto& a : pass) std::printf(" %s", a.c_str());
  std::printf("`)\n");
  std::fflush(stdout);
  const int rc = runReplay((int)av.size(), av.data());
  replayHooks() = ReplayHooks();
  if (!ended) {
    std::printf("\nMEASURE FAIL: the replay ended before the scanner finished (exit %d)\n", rc);
    return 1;
  }
  }
  Sequence q;  // for the intrinsics and frame times (loadPhone again: cheap next to the replay)
  std::printf("\n== measurement (%s)\n", picksPath.c_str());
  if (!loadPhone(dir, q)) return 1;
  if (Kover[0] > 0) {
    q.K.fx = Kover[0];
    q.K.fy = Kover[1];
    q.K.cx = Kover[2];
    q.K.cy = Kover[3];
  }
  std::printf("intrinsics used for the rays: fx %.2f fy %.2f cx %.2f cy %.2f (must be those the scanner ran with)\n",
              q.K.fx, q.K.fy, q.K.cx, q.K.cy);
  if (!posesPath.empty()) {
    // Keyframe poses from a `replay --out` trajectory.txt of any build (all in the final map's
    // coordinates); other frames are interpolated between the keyframes either side.
    std::ifstream tf(posesPath);
    int rows = 0;
    for (std::string line; std::getline(tf, line);) {
      double t, x, y, z, qx, qy, qz, qw;
      if (line.empty() || line[0] == '#' ||
          std::sscanf(line.c_str(), "%lf %lf %lf %lf %lf %lf %lf %lf", &t, &x, &y, &z, &qx, &qy, &qz, &qw) != 8)
        continue;
      rows++;
      const auto it = std::lower_bound(q.frameT.begin(), q.frameT.end(), t - 1e-4);
      if (it == q.frameT.end() || std::abs(*it - t) > 1e-4) continue;
      const double n = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
      qw /= n, qx /= n, qy /= n, qz /= n;
      const cv::Matx33d Rwc(1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qw * qz), 2 * (qx * qz + qw * qy),
                            2 * (qx * qy + qw * qz), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qw * qx),
                            2 * (qx * qz - qw * qy), 2 * (qy * qz + qw * qx), 1 - 2 * (qx * qx + qy * qy));
      sfm::Pose P;
      P.R = Rwc.t();
      P.t = -(P.R * cv::Vec3d(x, y, z));
      tumKf[(int)(it - q.frameT.begin())] = P;
    }
    std::printf("poses from %s: %zu of %d keyframes matched to dataset frames; NO replay was run. Frames between "
                "keyframes get interpolated poses (an approximation: see their residuals)\n",
                posesPath.c_str(), tumKf.size(), rows);
    if (tumKf.size() < 2) return 1;
    if (singleView) {
      // The cloud.ply that `replay --out` writes beside trajectory.txt (binary: xyz float, rgb uchar).
      const size_t sl = posesPath.find_last_of('/');
      const std::string ply = (sl == std::string::npos ? std::string(".") : posesPath.substr(0, sl)) + "/cloud.ply";
      std::ifstream pf(ply, std::ios::binary);
      size_t n = 0;
      for (std::string line; std::getline(pf, line);) {
        if (line.rfind("element vertex", 0) == 0) n = std::strtoul(line.c_str() + 15, nullptr, 10);
        if (line == "end_header") break;
      }
      for (size_t i = 0; i < n && pf; i++) {
        float xyz[3];
        unsigned char rgb[3];
        pf.read(reinterpret_cast<char*>(xyz), sizeof xyz);
        pf.read(reinterpret_cast<char*>(rgb), sizeof rgb);
        if (pf) mapPts.emplace_back(xyz[0], xyz[1], xyz[2]);
      }
      std::printf("map points for --single-view: %zu from %s\n", mapPts.size(), ply.c_str());
    }
    metricEnd = posesMetric;
    inertialEnd = posesMetric ? sfm::InertialState::Metric : sfm::InertialState::Off;
  }
  // Gyro rotation of the camera over [t0, t1] (frame clock), integrated at `h` steps; calls
  // `step(t, Gcum)` after each step. False if the gyro does not cover it.
  auto gyroWalk = [&](double t0, double t1, const std::function<void(double, const cv::Matx33d&)>& step,
                      cv::Matx33d& G) {
    cv::Matx33d Rb_ = cv::Matx33d::eye();
    const double h = 0.001;
    for (double t = t0; t < t1 - 1e-12;) {
      const double dt = std::min(h, t1 - t);
      cv::Vec3d w;
      if (!synth::interpolate(q.imu.gyro, t + dt / 2 + q.td, w)) return false;
      Rb_ = Rb_ * synth::expSO3(w * dt);
      t += dt;
      if (step) step(t, q.R_cam_imu * Rb_ * q.R_cam_imu.t());
    }
    G = q.R_cam_imu * Rb_ * q.R_cam_imu.t();
    return true;
  };
  const bool haveGyro = q.imu.gyro.size() > 10, haveAccel = q.imu.accel.size() > 10;
  auto interp = [&](const std::map<int, sfm::Pose>& kfm, int k) -> ObsPose {
    ObsPose o;
    const auto hit = kfm.find(k);
    if (hit != kfm.end()) {
      o.ok = true;
      o.P = hit->second;
      o.how = "keyframe, final pose (trajectory file)";
      return o;
    }
    const auto b = kfm.upper_bound(k);
    if (b == kfm.begin() || b == kfm.end()) {
      o.how = "outside the keyframes of the trajectory file";
      return o;
    }
    const auto a = std::prev(b);
    const double ta = q.frameT[a->first], tb = q.frameT[b->first], tk = q.frameT[k];
    const double u = (tk - ta) / (tb - ta);
    // Window of keyframes: one either side of [a, b] when there is one.
    std::vector<std::map<int, sfm::Pose>::const_iterator> win;
    if (a != kfm.begin()) win.push_back(std::prev(a));
    win.push_back(a);
    win.push_back(b);
    if (std::next(b) != kfm.end()) win.push_back(std::next(b));
    // Rotation: in each keyframe interval the gyro's rotation from its start, with what it
    // misses at its end spread linearly; without a gyro, interpolated on SO(3).
    const cv::Matx33d Ra = a->second.R.t(), Rb = b->second.R.t();  // camera-to-world
    cv::Matx33d R = Ra * synth::expSO3(u * synth::logSO3(Ra.t() * Rb));
    bool gyroUsed = false, accelUsed = false;
    // Centre without the accelerometer: cubic Hermite through the keyframe centres.
    const cv::Vec3d Ca = a->second.center(), Cb = b->second.center();
    cv::Vec3d ma = (Cb - Ca) / (tb - ta), mb = ma;
    if (a != kfm.begin()) {
      const auto a0 = std::prev(a);
      ma = (Cb - a0->second.center()) / (tb - q.frameT[a0->first]);
    }
    if (std::next(b) != kfm.end()) {
      const auto b1 = std::next(b);
      mb = (b1->second.center() - Ca) / (q.frameT[b1->first] - ta);
    }
    const double hh = tb - ta, u2 = u * u, u3 = u2 * u;
    cv::Vec3d C = (2 * u3 - 3 * u2 + 1) * Ca + (u3 - 2 * u2 + u) * hh * ma + (-2 * u3 + 3 * u2) * Cb +
                  (u3 - u2) * hh * mb;
    if (haveGyro) {
      // Walk the window: rotation as above, and (metric maps only, where gravity is -z in metres)
      // the accelerometer's double integral S(t) of R_wb a + g from the window's start.
      const double t0 = q.frameT[win.front()->first];
      cv::Vec3d Sv(0, 0, 0), S(0, 0, 0);
      std::vector<std::pair<double, cv::Vec3d>> Sat;  // S at the window's keyframes
      cv::Vec3d Sk(0, 0, 0);
      cv::Matx33d Rk = R;
      bool ok = true;
      double tPrev = t0;
      Sat.emplace_back(t0, S);
      for (size_t i = 0; ok && i + 1 < win.size(); i++) {
        const double ti = q.frameT[win[i]->first], tj = q.frameT[win[i + 1]->first];
        const cv::Matx33d Ri = win[i]->second.R.t(), Rj = win[i + 1]->second.R.t();
        cv::Matx33d Gs;
        if (!gyroWalk(ti, tj, nullptr, Gs)) {
          ok = false;
          break;
        }
        const cv::Vec3d logE = synth::logSO3(Gs.t() * (Ri.t() * Rj));
        bool kHere = tk > ti && tk <= tj;
        auto step = [&](double t, const cv::Matx33d& G) {
          const cv::Matx33d Rt = Ri * G * synth::expSO3(((t - ti) / (tj - ti)) * logE);
          const double dt = t - tPrev;
          cv::Vec3d am;
          if (haveAccel && synth::interpolate(q.imu.accel, t - dt / 2 + q.td, am)) {
            const cv::Vec3d aw = Rt * (q.R_cam_imu * am) + cv::Vec3d(0, 0, -9.81);
            Sv += aw * dt;
            S += Sv * dt;
          } else {
            ok = false;
          }
          tPrev = t;
          if (kHere && std::abs(t - tk) < 1e-9) {
            Rk = Rt;
            Sk = S;
          }
        };
        // Step to tk exactly when it is in this interval.
        if (kHere) {
          cv::Matx33d G1, G2;
          if (!gyroWalk(ti, tk, step, G1)) ok = false;
          Rk = Ri * G1 * synth::expSO3(((tk - ti) / (tj - ti)) * logE);
          Sk = S;
          kHere = false;
          const cv::Matx33d Rmid = G1;
          if (ok && !gyroWalk(tk, tj, [&](double t, const cv::Matx33d& G) { step(t, Rmid * G); }, G2)) ok = false;
        } else if (!gyroWalk(ti, tj, step, Gs)) {
          ok = false;
        }
        Sat.emplace_back(tj, S);
      }
      if (ok) {
        R = Rk;
        gyroUsed = true;
        if (posesMetric && haveAccel && win.size() >= 3) {
          // IMU position P(t) = P0 + V (t - t0) + D (t - t0)^2 / 2 + S(t), fitted to the window's
          // keyframes (D absorbs a gravity or accelerometer bias error).
          cv::Matx33d AtA = cv::Matx33d::zeros();
          cv::Matx<double, 3, 3> AtB = cv::Matx33d::zeros();
          for (size_t i = 0; i < win.size(); i++) {
            const double dt = Sat[i].first - t0;
            const cv::Vec3d row(1, dt, dt * dt / 2);
            const cv::Vec3d Pi = win[i]->second.center() + win[i]->second.R.t() * q.p_cam_imu - Sat[i].second;
            AtA += row * row.t();
            AtB += row * Pi.t();
          }
          const cv::Matx33d X = AtA.solve(AtB, cv::DECOMP_SVD);  // rows: P0, V, D
          const double dt = tk - t0;
          const cv::Vec3d Pk = cv::Vec3d(X(0, 0), X(0, 1), X(0, 2)) + dt * cv::Vec3d(X(1, 0), X(1, 1), X(1, 2)) +
                               (dt * dt / 2) * cv::Vec3d(X(2, 0), X(2, 1), X(2, 2)) + Sk;
          C = Pk - R * q.p_cam_imu;
          accelUsed = true;
        }
      }
    }
    o.ok = true;
    o.P.R = R.t();
    o.P.t = -(o.P.R * C);
    char buf[200];
    std::snprintf(buf, sizeof buf, "interpolated between keyframes at frames %d and %d (%.0f%%; rotation %s, centre %s)",
                  a->first, b->first, 100 * u, gyroUsed ? "from the gyro" : "on SO(3)",
                  accelUsed ? "from the accelerometer" : "cubic");
    o.how = buf;
    return o;
  };
  auto poseOf = [&](int k) -> ObsPose {
    return posesPath.empty() ? resolvePose(k, recs, kfFinal) : interp(tumKf, k);
  };
  if (!posesPath.empty()) {
    // How good is the interpolation? Drop each interior keyframe in turn and interpolate it from
    // the rest (a harder case than a frame between two keyframes, the gaps being twice as long).
    std::vector<double> rotErr, posErr, gaps;
    for (auto it = std::next(tumKf.begin()); std::next(it) != tumKf.end(); ++it) {
      std::map<int, sfm::Pose> rest = tumKf;
      rest.erase(it->first);
      const ObsPose o = interp(rest, it->first);
      if (!o.ok) continue;
      rotErr.push_back(angleDeg(o.P.R * it->second.R.t()));
      posErr.push_back(cv::norm(o.P.center() - it->second.center()));
      gaps.push_back(std::next(it)->first - std::prev(it)->first);
    }
    std::printf("interpolation check (each keyframe from its neighbours, gaps median %.0f frames): rotation error "
                "median %.3f deg (p90 %.3f), centre error median %.4f %s (p90 %.4f)\n",
                eval::pct(gaps, 0.5), eval::pct(rotErr, 0.5), eval::pct(rotErr, 0.9), eval::pct(posErr, 0.5),
                posesMetric ? "m" : "units", eval::pct(posErr, 0.9));
  }
  const double t0 = q.frameT.front();
  const char* unit = metricEnd ? "m" : "units";
  std::printf("scanner at the end: %s, %zu keyframes; %s\n",
              inertialEnd == sfm::InertialState::Metric ? "Metric" : "NOT Metric", kfFinal.size(),
              metricEnd ? "final map coordinates are metres"
                        : "final map coordinates are in arbitrary model units: lengths below are NOT metres");
  if (firstMetricK >= 0)
    std::printf("Metric from dataset frame %d (%.2f s); frames picked before that had their poses carried into the "
                "final (metric) map through keyframes\n",
                firstMetricK, q.frameT[firstMetricK] - t0);

  // Per landmark.
  struct LmResult {
    const Landmark* l;
    std::vector<int> used;  // indices into l->obs
    std::vector<Ray> rays, raw;
    std::vector<char> rawOk;
    bool rawAllMetric = true;
    Tri tri, triRaw;
  };
  std::map<std::string, LmResult> res;
  bool allOk = true;
  double worstResid = 0;
  for (const auto& l : picks.lms) {
    LmResult R;
    R.l = &l;
    std::printf("\nlandmark %s: %s\n", l.name.c_str(), l.desc.c_str());
    std::vector<ObsPose> ops;
    for (size_t i = 0; i < l.obs.size(); i++) {
      const ObsPose op = poseOf(l.obs[i].frame);
      ops.push_back(op);
      if (op.ok) {
        R.used.push_back((int)i);
        R.rays.push_back({op.P, {l.obs[i].x, l.obs[i].y}});
        R.raw.push_back({op.raw, {l.obs[i].x, l.obs[i].y}});
        R.rawOk.push_back(op.rawOk);
        R.rawAllMetric = R.rawAllMetric && op.rawOk && op.rawMetric;
      }
    }
    R.tri = triangulate(q.K, R.rays);
    bool rawUsable = true;
    for (char c : R.rawOk) rawUsable = rawUsable && c;
    if (rawUsable) R.triRaw = triangulate(q.K, R.raw);
    size_t u = 0;
    for (size_t i = 0; i < l.obs.size(); i++) {
      const Obs& o = l.obs[i];
      const auto rit = recs.find(o.frame);
      std::printf("  #%zu frame %5d t %6.2f  px (%6.1f, %6.1f)  %-12s ", i, o.frame, q.frameT[o.frame] - t0, o.x, o.y,
                  rit == recs.end() ? "-" : stateName(rit->second.state));
      if (ops[i].ok && R.tri.ok) {
        std::printf("resid %5.2f px  depth %.3f %s  [%s]\n", R.tri.resid[u], R.tri.depth[u], unit, ops[i].how.c_str());
        worstResid = std::max(worstResid, R.tri.resid[u]);
        u++;
      } else {
        std::printf("not used: %s\n", ops[i].how.c_str());
      }
    }
    if (!R.tri.ok) {
      std::printf("  CANNOT TRIANGULATE (%zu usable observations)\n", R.rays.size());
      allOk = false;
    } else {
      const cv::Vec3d sd(std::sqrt(R.tri.cov(0, 0)), std::sqrt(R.tri.cov(1, 1)), std::sqrt(R.tri.cov(2, 2)));
      std::printf("  X = (%.4f, %.4f, %.4f) %s from %zu rays, widest angle between rays %.1f deg, reprojection RMS "
                  "%.2f px (max %.2f); 1-sigma position for %.1f px picks (%.4f, %.4f, %.4f) %s\n",
                  R.tri.X[0], R.tri.X[1], R.tri.X[2], unit, R.rays.size(), R.tri.maxAngleDeg, eval::rms(R.tri.resid),
                  *std::max_element(R.tri.resid.begin(), R.tri.resid.end()), sigma, sigma * sd[0], sigma * sd[1],
                  sigma * sd[2], unit);
      if (eval::rms(R.tri.resid) > 2.5)
        std::printf("  WARNING: the rays do not meet (RMS %.1f px): a wrong pick, or poses inconsistent with each "
                    "other\n",
                    eval::rms(R.tri.resid));
    }
    res[l.name] = R;
  }

  // Lengths.
  std::printf("\n== lengths (%s, %s)\n", metricEnd ? "final map, metres" : "final map, MODEL UNITS (not metric)",
              "each observation's pose in the final map's coordinates as described above");
  double worstErr = 0, errW = 0, errSum = 0;
  struct Meas {
    const Length* L;
    double D, sD;
    double loo = 0;  // largest change leaving one pick out (relative)
  };
  std::vector<Meas> measured;
  for (const auto& L : picks.lengths) {
    const LmResult& A = res[L.a];
    const LmResult& B = res[L.b];
    std::printf("\n%s - %s: %s\n", L.a.c_str(), L.b.c_str(), L.label.c_str());
    if (!A.tri.ok || !B.tri.ok) {
      std::printf("  no measurement (a landmark could not be triangulated)\n");
      allOk = false;
      continue;
    }
    const cv::Vec3d d = A.tri.X - B.tri.X;
    const double D = cv::norm(d);
    const cv::Vec3d g = d * (1 / D);
    const double sD = sigma * std::sqrt((g.t() * (A.tri.cov + B.tri.cov) * g)(0));
    measured.push_back({&L, D, sD});
    if (L.kind == Length::Unknown) {
      std::printf("  measured %.4f %s (1-sigma from %.1f px picks and the geometry: %.2f%%; no reference)\n", D, unit,
                  sigma, 100 * sD / D);
    } else {
      const double err = D / L.metres - 1, sRel = std::hypot(sD / D, L.sigmaM / L.metres);
      const char* what = L.kind == Length::Tape ? "stated" : "reference";
      char refTxt[96];
      if (L.kind == Length::Ref)
        std::snprintf(refTxt, sizeof refTxt, " (@%s, +-%.4f)", L.key.c_str(), L.sigmaM);
      else if (L.sigmaM > 0)
        std::snprintf(refTxt, sizeof refTxt, " (+-%.4f)", L.sigmaM);
      else
        refTxt[0] = 0;
      if (metricEnd) {
        std::printf("  measured %.4f m, %s %.4f m%s: ratio %.4f, SCALE ERROR %+.2f%%  (1-sigma: picks and geometry "
                    "%.2f%%, with the reference's own %.2f%%)\n",
                    D, what, L.metres, refTxt, D / L.metres, 100 * err, 100 * sD / D, 100 * sRel);
        worstErr = std::max(worstErr, std::abs(err));
      } else {
        std::printf("  measured %.4f model units (NOT METRES: the map is not metric); %s %.4f m%s; %.4f m per "
                    "model unit would make it right (1-sigma %.2f%%)\n",
                    D, what, L.metres, refTxt, L.metres / D, 100 * sRel);
      }
      if (metricEnd) {
        const double w = 1 / (sRel * sRel);
        errW += w;
        errSum += w * err;
      }
    }
    // Leave one out.
    double lo = 1e9, hi = -1e9;
    std::string loWho, hiWho;
    for (int side = 0; side < 2; side++) {
      const LmResult& M = side ? B : A;
      const LmResult& O = side ? A : B;
      if (M.rays.size() < 3) continue;
      for (size_t i = 0; i < M.rays.size(); i++) {
        std::vector<Ray> rr;
        for (size_t k = 0; k < M.rays.size(); k++)
          if (k != i) rr.push_back(M.rays[k]);
        const Tri t = triangulate(q.K, rr);
        if (!t.ok) continue;
        const double e = cv::norm(t.X - O.tri.X) / D - 1;
        char who[64];
        std::snprintf(who, sizeof who, "%s#%d (frame %d)", M.l->name.c_str(), M.used[i], M.l->obs[M.used[i]].frame);
        if (e < lo) {
          lo = e;
          loWho = who;
        }
        if (e > hi) {
          hi = e;
          hiWho = who;
        }
      }
    }
    if (hi > -1e9) measured.back().loo = std::max(std::abs(lo), std::abs(hi));
    if (hi > -1e9)
      std::printf("  leave one pick out: length changes by %+.2f%% (without %s) to %+.2f%% (without %s)\n", 100 * lo,
                  loWho.c_str(), 100 * hi, hiWho.c_str());
    if (A.triRaw.ok && B.triRaw.ok) {
      const double Dr = cv::norm(A.triRaw.X - B.triRaw.X);
      std::printf("  for comparison, from the poses as reported at frame time (no carrying into the final map%s): "
                  "%.4f %s\n",
                  A.rawAllMetric && B.rawAllMetric ? ", all metric" : "; NOT all metric, so mixed units", Dr,
                  A.rawAllMetric && B.rawAllMetric ? "m" : "(meaningless)");
    }
  }
  // Consistency between lengths that should be equal.
  for (size_t i = 0; i < picks.lengths.size(); i++)
    for (size_t k = i + 1; k < picks.lengths.size(); k++) {
      const auto &L1 = picks.lengths[i], &L2 = picks.lengths[k];
      if (L1.kind == Length::Unknown || L2.kind == Length::Unknown || std::abs(L1.metres - L2.metres) > 1e-9)
        continue;
      const auto &a1 = res[L1.a], &b1 = res[L1.b], &a2 = res[L2.a], &b2 = res[L2.b];
      if (!a1.tri.ok || !b1.tri.ok || !a2.tri.ok || !b2.tri.ok) continue;
      const double d1 = cv::norm(a1.tri.X - b1.tri.X), d2 = cv::norm(a2.tri.X - b2.tri.X);
      std::printf("\nconsistency: %s-%s and %s-%s should be equal: they differ by %.2f%%\n", L1.a.c_str(),
                  L1.b.c_str(), L2.a.c_str(), L2.b.c_str(), 200 * (d1 - d2) / (d1 + d2));
    }
  for (const auto& S : picks.same) {
    const auto &a = res[S.a], &b = res[S.b];
    if (!a.tri.ok || !b.tri.ok) continue;
    const cv::Vec3d d = a.tri.X - b.tri.X;
    const double D = cv::norm(d);
    const cv::Vec3d g = D > 0 ? d * (1 / D) : cv::Vec3d(1, 0, 0);
    const double sD = sigma * std::sqrt((g.t() * (a.tri.cov + b.tri.cov) * g)(0));
    std::printf("\nsame point: %s and %s (%s) are %.4f %s apart (1-sigma from the picks %.4f), offset (%+.4f, %+.4f, "
                "%+.4f)%s\n",
                S.a.c_str(), S.b.c_str(), S.label.c_str(), D, unit, sD, d[0], d[1], d[2],
                D > 3 * sD ? ": more than the picks explain, so the map is not consistent with itself between them"
                           : "");
  }

  if (errW > 0 && measured.size() > 1)
    std::printf("\nscale error of this map, weighted over its %s lengths: %+.2f%% +- %.2f%% (the +- counts only "
                "picks and references, not how the map's scale varies from place to place)\n",
                "reference", 100 * errSum / errW, 100 / std::sqrt(errW));
  if (!resultsPath.empty()) {
    // Calibrate by this recording's stated lengths when it has any: then the results are what
    // the objects measure in metres, not what this map says.
    std::vector<double> k;
    for (const auto& m : measured)
      if (m.L->kind == Length::Tape) k.push_back(m.L->metres / m.D);
    double kMean = 1, kRel = 0;
    if (!k.empty()) {
      double s1 = 0;
      for (double x : k) s1 += x;
      kMean = s1 / k.size();
      const double half = (*std::max_element(k.begin(), k.end()) - *std::min_element(k.begin(), k.end())) / 2;
      kRel = std::hypot(half / kMean, 0.005);  // spread between the stated lengths, and a floor
    }
    FILE* f = std::fopen(resultsPath.c_str(), "w");
    if (!f) {
      std::fprintf(stderr, "cannot write %s\n", resultsPath.c_str());
      return 2;
    }
    std::fprintf(f, "# from: sfm_host measure %s %s\n", dir.c_str(), picksPath.c_str());
    if (!k.empty())
      std::fprintf(f, "# lengths x %.5f (+-%.2f%%), the factor that makes this map's stated lengths right\n", kMean,
                   100 * kRel);
    else if (!metricEnd)
      std::fprintf(f, "# NOT METRES: model units of a map that is not metric\n");
    std::fprintf(f, "# key metres sigma  [measured in this map]\n");
    for (const auto& m : measured) {
      // Sigma: the picks' formal one, the largest leave-one-out change (which sees poses that
      // disagree between passes) and the calibration.
      const double v = m.D * kMean, sv = v * std::sqrt(std::pow(m.sD / m.D, 2) + kRel * kRel + m.loo * m.loo);
      std::fprintf(f, "%s-%s %.5f %.5f  # map %.5f, %s\n", m.L->a.c_str(), m.L->b.c_str(), v, sv, m.D,
                   m.L->label.c_str());
    }
    std::fclose(f);
    std::printf("\nwrote %s (%s)\n", resultsPath.c_str(),
                k.empty() ? "lengths as this map measures them" : "lengths corrected by the stated lengths");
  }

  if (singleView) singleViewReport(picks, q.K, poseOf, mapPts, planeFrom, planeTol, unit);

  if (!propose.empty()) {
    // Where each landmark falls in other frames, from the scanner's poses: where to look for
    // more picks (judge them by eye; this is not a pick).
    std::printf("\n== proposals (reprojected triangulated landmarks; sensor pixels)\n");
    for (int k : propose) {
      const ObsPose op = poseOf(k);
      if (!op.ok) continue;
      std::printf("frame %5d:", k);
      for (const auto& kv : res) {
        if (!kv.second.tri.ok) continue;
        cv::Point2d uv;
        if (sfm::project(q.K, op.P, kv.second.tri.X, uv) && uv.x >= 0 && uv.y >= 0 && uv.x < q.size.width &&
            uv.y < q.size.height)
          std::printf("  %s %.1f %.1f", kv.first.c_str(), uv.x, uv.y);
      }
      std::printf("\n");
    }
  }

  if (!drawDir.empty()) {
    std::system(("mkdir -p '" + drawDir + "'").c_str());
    for (const auto& kv : res) {
      const LmResult& R = kv.second;
      std::vector<cv::Mat> tiles;
      size_t u = 0;
      for (size_t i = 0; i < R.l->obs.size(); i++) {
        const Obs& o = R.l->obs[i];
        std::vector<Mark> marks = o.marks();
        char t[96];
        if (u < R.used.size() && R.used[u] == (int)i && R.tri.ok) {
          cv::Point2d uv;
          if (sfm::project(q.K, R.rays[u].P, R.tri.X, uv)) marks.push_back({uv.x, uv.y, {0, 0, 255}, ""});
          std::snprintf(t, sizeof t, "%s#%zu f%d resid %.2f px", R.l->name.c_str(), i, o.frame, R.tri.resid[u]);
          u++;
        } else {
          std::snprintf(t, sizeof t, "%s#%zu f%d not used", R.l->name.c_str(), i, o.frame);
        }
        tiles.push_back(cropView(q.load(o.frame), o.x, o.y, 16, 10, marks, false, t));
      }
      const std::string path = drawDir + "/" + kv.first + ".png";
      cv::imwrite(path, montage(tiles, 4));
    }
    std::printf("\nwrote %s/<landmark>.png (green: pick, red: triangulated point reprojected)\n", drawDir.c_str());
  }

  std::printf("\n");
  if (maxErr >= 0) {
    std::vector<std::string> why;
    if (!metricEnd) why.push_back("the map is not metric (the scanner did not reach Metric)");
    if (!allOk) why.push_back("a landmark or length could not be measured");
    if (metricEnd && 100 * worstErr > maxErr) {
      char b[96];
      std::snprintf(b, sizeof b, "scale error %.2f%% exceeds %.2f%%", 100 * worstErr, maxErr);
      why.push_back(b);
    }
    if (!why.empty()) {
      std::printf("MEASURE FAIL:");
      for (const auto& w : why) std::printf(" %s;", w.c_str());
      std::printf("\n");
      return 1;
    }
    std::printf("MEASURE PASS: worst scale error %.2f%% within %.2f%% (worst pick residual %.2f px)\n",
                100 * worstErr, maxErr, worstResid);
  }
  return 0;
}
