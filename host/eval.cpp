#include "eval.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <unordered_set>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace eval {

Similarity align(const std::vector<cv::Vec3d>& from, const std::vector<cv::Vec3d>& to, bool withScale) {
  const int n = (int)from.size();
  Similarity S;
  if (n == 0) return S;
  cv::Vec3d mf(0, 0, 0), mt(0, 0, 0);
  for (int i = 0; i < n; i++) {
    mf += from[i];
    mt += to[i];
  }
  mf *= 1.0 / n;
  mt *= 1.0 / n;
  cv::Matx33d C = cv::Matx33d::zeros();
  double var = 0;
  for (int i = 0; i < n; i++) {
    const cv::Vec3d a = from[i] - mf, b = to[i] - mt;
    C += b * a.t();
    var += a.dot(a);
  }
  cv::Mat w, u, vt;
  cv::SVD::compute(cv::Mat(C), w, u, vt);
  cv::Matx33d U(u.ptr<double>()), Vt(vt.ptr<double>());
  cv::Matx33d D = cv::Matx33d::eye();
  if (cv::determinant(U) * cv::determinant(Vt) < 0) D(2, 2) = -1;
  S.R = U * D * Vt;
  S.s = withScale && var > 0 ? (w.at<double>(0) + w.at<double>(1) + D(2, 2) * w.at<double>(2)) / var : 1;
  S.t = mt - S.s * (S.R * mf);
  return S;
}

double pct(std::vector<double> v, double q) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  return v[std::min(v.size() - 1, (size_t)(q * (v.size() - 1) + 0.5))];
}

double rms(const std::vector<double>& v) {
  double s = 0;
  for (double x : v) s += x * x;
  return v.empty() ? 0 : std::sqrt(s / v.size());
}

bool livePose(const sfm::Snapshot& snap, sfm::Pose& pose) {
  // The frustum is the last 16 vertices: for each corner i, (C, c_i), (c_i, c_{i+1}).
  const auto& L = snap.lines;
  if (L.size() < 16) return false;
  const size_t b = L.size() - 16;
  for (size_t i = b; i < L.size(); i++)
    if (L[i].r != 90 || L[i].g != 220 || L[i].b != 255) return false;
  auto P = [&](size_t i) { return cv::Vec3d(L[i].x, L[i].y, L[i].z); };
  const cv::Vec3d C = P(b), c0 = P(b + 1), c1 = P(b + 5), c3 = P(b + 13);
  cv::Vec3d x = c1 - c0, y = c3 - c0;
  x *= 1 / cv::norm(x);
  y *= 1 / cv::norm(y);
  const cv::Vec3d z = x.cross(y);
  const cv::Matx33d Rwc = synth::orthonormalize(
      cv::Matx33d(x[0], y[0], z[0], x[1], y[1], z[1], x[2], y[2], z[2]));
  pose.R = Rwc.t();
  pose.t = -(pose.R * C);
  return true;
}

namespace {

// Body rotation from IMU time ta to tb (R_a_b: takes body axes at tb to body axes at ta).
bool gyroRotation(const std::vector<synth::ImuSample>& g, double ta, double tb, const cv::Vec3d& bias,
                  cv::Matx33d& R) {
  const int n = std::max(1, (int)std::ceil((tb - ta) / 0.0025));
  const double h = (tb - ta) / n;
  R = cv::Matx33d::eye();
  for (int i = 0; i < n; i++) {
    cv::Vec3d w;
    if (!synth::interpolate(g, ta + (i + 0.5) * h, w)) return false;
    R = R * synth::expSO3((w - bias) * h);
  }
  return true;
}

}  // namespace

RotCheck gyroVsVisual(const std::vector<std::pair<double, sfm::Pose>>& kfs,
                      const std::vector<synth::ImuSample>& gyro, const cv::Matx33d& R_cam_imu, double td) {
  RotCheck rc;
  if (kfs.size() < 3 || gyro.size() < 8) return rc;
  cv::Vec3d bias(0, 0, 0);
  auto errors = [&](double tdx, std::vector<cv::Vec3d>* rcam, std::vector<cv::Vec3d>* rbody) {
    std::vector<double> e;
    for (size_t i = 1; i < kfs.size(); i++) {
      const sfm::Pose& A = kfs[i - 1].second;
      const sfm::Pose& B = kfs[i].second;
      cv::Matx33d Rb;
      if (!gyroRotation(gyro, kfs[i - 1].first + tdx, kfs[i].first + tdx, bias, Rb)) continue;
      const cv::Matx33d Rvis = A.R * B.R.t();  // camera B axes to camera A axes
      const cv::Matx33d Rimu = R_cam_imu * Rb * R_cam_imu.t();
      e.push_back(synth::angleDeg(Rvis.t() * Rimu));
      if (rcam) {
        rcam->push_back(synth::logSO3(Rvis));
        rbody->push_back(synth::logSO3(Rb));
      }
    }
    return e;
  };
  std::vector<cv::Vec3d> rcam, rbody;
  std::vector<double> e = errors(td, &rcam, &rbody);
  if (e.empty()) return rc;
  rc.rawMedianDeg = pct(e, 0.5);
  // Constant gyro bias: the measured body rotation over dt exceeds the visual one by about b dt.
  // Two passes, refitting with the bias removed (keyframe pairs the gyro does not span are
  // skipped consistently, so pairs line up with the keyframes that produced them).
  for (int pass = 0; pass < 2; pass++) {
    cv::Vec3d num(0, 0, 0);
    double den = 0;
    size_t j = 0;
    for (size_t i = 1; i < kfs.size() && j < rcam.size(); i++) {
      cv::Matx33d Rb;
      if (!gyroRotation(gyro, kfs[i - 1].first + td, kfs[i].first + td, bias, Rb)) continue;
      const double dt = kfs[i].first - kfs[i - 1].first;
      const cv::Vec3d rv = R_cam_imu.t() * rcam[j];  // visual rotation in body axes
      num += (rbody[j] - rv) * dt;
      den += dt * dt;
      j++;
    }
    if (den > 0) bias += num * (1 / den);
    rcam.clear();
    rbody.clear();
    e = errors(td, &rcam, &rbody);
  }
  rc.gyroBias = bias;
  rc.pairs = (int)e.size();
  rc.medianDeg = pct(e, 0.5);
  rc.p90Deg = pct(e, 0.9);
  std::vector<double> mag;
  for (const cv::Vec3d& r : rcam) mag.push_back(cv::norm(r) * 180 / CV_PI);
  rc.meanRotDeg = pct(mag, 0.5);
  // Time offset: coarse then fine scan around the given one.
  double best = td, bestErr = rc.medianDeg;
  for (double step : {0.002, 0.0002}) {
    const double c = best;
    for (int k = -50; k <= 50; k++) {
      if (step < 0.001 && std::abs(k) > 10) continue;
      const std::vector<double> ek = errors(c + k * step, nullptr, nullptr);
      if ((int)ek.size() < rc.pairs * 0.8) continue;
      const double m = pct(ek, 0.5);
      if (m < bestErr) {
        bestErr = m;
        best = c + k * step;
      }
    }
  }
  rc.bestTd = best;
  rc.bestTdDeg = bestErr;
  // Extrinsic rotation (Wahba on the rotation vectors of the larger steps): r_cam = R r_body.
  cv::Matx33d M = cv::Matx33d::zeros();
  int used = 0;
  for (size_t i = 0; i < rcam.size(); i++)
    if (cv::norm(rbody[i]) > 1.0 * CV_PI / 180) {
      M += rcam[i] * rbody[i].t();
      used++;
    }
  if (used >= 5) {
    cv::Mat w, u, vt;
    cv::SVD::compute(cv::Mat(M), w, u, vt);
    cv::Matx33d U(u.ptr<double>()), Vt(vt.ptr<double>());
    cv::Matx33d D = cv::Matx33d::eye();
    if (cv::determinant(U) * cv::determinant(Vt) < 0) D(2, 2) = -1;
    const cv::Matx33d R = U * D * Vt;
    rc.extrinsicDeg = synth::angleDeg(R * R_cam_imu.t());
    rc.extrinsicWeak = w.at<double>(1) < 0.05 * w.at<double>(0);
  }
  return rc;
}

double upErrorDeg(const cv::Vec3d& upModel, const std::vector<sfm::Pose>& est, const std::vector<cv::Vec3d>& upCam) {
  if (est.empty() || cv::norm(upModel) < 1e-9) return -1;
  const cv::Vec3d u = upModel * (1 / cv::norm(upModel));
  double sum = 0;
  for (size_t i = 0; i < est.size(); i++) {
    const cv::Vec3d a = est[i].R * u, b = upCam[i] * (1 / cv::norm(upCam[i]));
    sum += std::acos(std::max(-1.0, std::min(1.0, a.dot(b)))) * 180 / CV_PI;
  }
  return sum / est.size();
}

MetricEval evalMetric(const std::vector<cv::Vec3d>& est, const std::vector<cv::Vec3d>& gt,
                      const std::vector<sfm::Pose>& estPoses, const cv::Vec3d& upModel,
                      const std::vector<cv::Vec3d>& upCam) {
  MetricEval m;
  const Similarity S = align(est, gt, true);
  m.rigid = align(est, gt, false);
  m.scaleErrPct = 100 * (1 / S.s - 1);
  std::vector<double> e;
  for (size_t i = 0; i < est.size(); i++) e.push_back(cv::norm(m.rigid.apply(est[i]) - gt[i]));
  m.ateRmseMm = 1000 * rms(e);
  m.ateMaxMm = 1000 * pct(e, 1.0);
  m.gravDeg = upErrorDeg(upModel, estPoses, upCam);
  return m;
}

cv::Mat splat(const std::vector<sfm::Vertex>& pts, const Similarity& S, const sfm::Intrinsics& K,
              cv::Size size, const sfm::Pose& pose) {
  cv::Mat img(size, CV_8UC3, cv::Scalar(30, 30, 30));
  cv::Mat zb(size, CV_32F, cv::Scalar(1e9f));
  for (const sfm::Vertex& v : pts) {
    cv::Point2d uv;
    double z;
    if (!sfm::project(K, pose, S.apply(cv::Vec3d(v.x, v.y, v.z)), uv, &z)) continue;
    const int x = (int)std::lround(uv.x), y = (int)std::lround(uv.y);
    for (int dy = -1; dy < 3; dy++)
      for (int dx = -1; dx < 3; dx++) {
        const int xx = x + dx, yy = y + dy;
        if (xx < 0 || yy < 0 || xx >= size.width || yy >= size.height) continue;
        if (z >= zb.at<float>(yy, xx)) continue;
        zb.at<float>(yy, xx) = (float)z;
        img.at<cv::Vec3b>(yy, xx) = cv::Vec3b(v.b, v.g, v.r);
      }
  }
  return img;
}

void orthoViews(const sfm::Snapshot& snap, const std::vector<cv::Vec3d>& path, const std::string& prefix) {
  cv::Vec3d up(snap.up[0], snap.up[1], snap.up[2]);
  up *= 1 / std::max(1e-12, cv::norm(up));
  cv::Vec3d e1 = std::abs(up[0]) < 0.9 ? up.cross(cv::Vec3d(1, 0, 0)) : up.cross(cv::Vec3d(0, 1, 0));
  e1 *= 1 / cv::norm(e1);
  const cv::Vec3d e2 = up.cross(e1);
  const cv::Vec3d c(snap.center[0], snap.center[1], snap.center[2]);
  double ext = 2.5 * snap.radius;
  const std::vector<sfm::Vertex> cloud = sfm::worldPoints(snap);
  for (const cv::Vec3d& p : path) ext = std::max(ext, 1.1 * std::max(std::abs((p - c).dot(e1)), std::abs((p - c).dot(e2))));
  for (int view = 0; view < 2; view++) {
    const cv::Size size(900, view == 0 ? 900 : 600);
    const double px = 0.5 * size.width / ext;
    // Top: x = e1, y = -e2 (looking down along -up). Side: x = e1, y = -up, nearer = smaller e2.
    auto map = [&](const cv::Vec3d& X, double& depth) {
      const cv::Vec3d d = X - c;
      depth = view == 0 ? -d.dot(up) : d.dot(e2);
      return cv::Point2d(size.width / 2 + px * d.dot(e1),
                         size.height / 2 - px * (view == 0 ? d.dot(e2) : d.dot(up)));
    };
    cv::Mat img(size, CV_8UC3, cv::Scalar(30, 30, 30));
    cv::Mat zb(size, CV_32F, cv::Scalar(1e9f));
    for (const sfm::Vertex& v : cloud) {
        double z;
        const cv::Point2d p = map(cv::Vec3d(v.x, v.y, v.z), z);
        const int x = (int)std::lround(p.x), y = (int)std::lround(p.y);
        for (int dy = 0; dy < 2; dy++)
          for (int dx = 0; dx < 2; dx++) {
            const int xx = x + dx, yy = y + dy;
            if (xx < 0 || yy < 0 || xx >= size.width || yy >= size.height || z >= zb.at<float>(yy, xx)) continue;
            zb.at<float>(yy, xx) = (float)z;
            img.at<cv::Vec3b>(yy, xx) = cv::Vec3b(v.b, v.g, v.r);
          }
      }
    double z;
    for (size_t i = 1; i < path.size(); i++)
      cv::line(img, map(path[i - 1], z), map(path[i], z), cv::Scalar(40, 190, 255), 2, cv::LINE_AA);
    if (!path.empty()) {
      cv::circle(img, map(path.front(), z), 6, cv::Scalar(80, 220, 80), -1, cv::LINE_AA);
      cv::circle(img, map(path.back(), z), 6, cv::Scalar(60, 60, 230), -1, cv::LINE_AA);
    }
    // Scale bar: a round length near a fifth of the width.
    double bar = std::pow(10.0, std::floor(std::log10(0.4 * ext)));
    if (bar * 5 < 0.4 * ext) bar *= 5;
    else if (bar * 2 < 0.4 * ext) bar *= 2;
    const cv::Point a(20, size.height - 24), b2(20 + (int)(bar * px), size.height - 24);
    cv::line(img, a, b2, cv::Scalar(255, 255, 255), 2);
    char txt[96];
    std::snprintf(txt, sizeof txt, "%g %s  %s view, start green, end red", snap.metric ? bar * 100 : bar,
                  snap.metric ? "cm" : "units (arbitrary scale)", view == 0 ? "top" : "side");
    cv::putText(img, txt, cv::Point(20, size.height - 34), cv::FONT_HERSHEY_SIMPLEX, 0.5,
                cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    cv::imwrite(prefix + (view == 0 ? "_top.png" : "_side.png"), img);
  }
}

namespace {

cv::Vec3d axisZ(const sfm::Pose& P) { return cv::Vec3d(P.R(2, 0), P.R(2, 1), P.R(2, 2)); }

// Motion from keyframe i to j in i's camera axes: rotation R_i_j and translation.
void relMotion(const sfm::Pose& Pi, const sfm::Pose& Pj, double scale, cv::Matx33d& R, cv::Vec3d& t) {
  R = Pi.R * Pj.R.t();
  t = scale * (Pi.R * (Pj.center() - Pi.center()));
}

}  // namespace

RpeStats rpe(const std::vector<double>& t, const std::vector<sfm::Pose>& est, const std::vector<sfm::Pose>& gt,
             double scale, double window) {
  RpeStats r;
  std::vector<double> tp, rd;
  const size_t n = std::min(t.size(), std::min(est.size(), gt.size()));
  size_t j = 0;
  for (size_t i = 0; i < n; i++) {
    j = std::max(j, i + 1);
    while (j < n && t[j] < t[i] + window) j++;
    if (j >= n) break;
    double path = 0;
    for (size_t k = i; k < j; k++) path += cv::norm(gt[k + 1].center() - gt[k].center());
    if (path < 0.05) continue;
    cv::Matx33d Re, Rg;
    cv::Vec3d te, tg;
    relMotion(est[i], est[j], scale, Re, te);
    relMotion(gt[i], gt[j], 1.0, Rg, tg);
    tp.push_back(100 * cv::norm(te - tg) / path);
    rd.push_back(synth::angleDeg(Rg.t() * Re));
  }
  r.n = (int)tp.size();
  if (r.n) {
    double a = 0, b = 0;
    for (double x : tp) a += x;
    for (double x : rd) b += x;
    r.meanPct = a / r.n;
    r.meanDeg = b / r.n;
    r.p90Pct = pct(tp, 0.9);
    r.p90Deg = pct(rd, 0.9);
  }
  return r;
}

PairErr pairError(const std::vector<std::pair<int, int>>& pairs, const std::vector<sfm::Pose>& est,
                  const std::vector<sfm::Pose>& gt, double scale) {
  PairErr r;
  std::vector<double> cm, deg;
  for (const auto& p : pairs) {
    cv::Matx33d Re, Rg;
    cv::Vec3d te, tg;
    relMotion(est[p.first], est[p.second], scale, Re, te);
    relMotion(gt[p.first], gt[p.second], 1.0, Rg, tg);
    cm.push_back(100 * cv::norm(te - tg));
    deg.push_back(synth::angleDeg(Rg.t() * Re));
  }
  r.n = (int)cm.size();
  if (r.n) {
    r.medCm = pct(cm, 0.5);
    r.p90Cm = pct(cm, 0.9);
    r.medDeg = pct(deg, 0.5);
    r.p90Deg = pct(deg, 0.9);
  }
  return r;
}

std::vector<char> revisitKeyframes(const std::vector<double>& t, const std::vector<sfm::Pose>& P, double gapS,
                                   double maxDist, double maxDeg, int* stretches,
                                   std::vector<std::pair<int, int>>* pairs) {
  const size_t n = std::min(t.size(), P.size());
  std::vector<char> rev(n, 0);
  const double c = std::cos(maxDeg * CV_PI / 180);
  std::vector<cv::Vec3d> C(n), F(n);
  for (size_t i = 0; i < n; i++) {
    C[i] = P[i].center();
    F[i] = axisZ(P[i]);
  }
  int runs = 0;
  for (size_t i = 0; i < n; i++) {
    for (size_t j = 0; j < i && t[j] < t[i] - gapS; j++)
      if (cv::norm(C[i] - C[j]) < maxDist && F[i].dot(F[j]) > c) {
        rev[i] = 1;
        if (!pairs) break;
        pairs->push_back({(int)j, (int)i});
      }
    if (rev[i] && (i == 0 || !rev[i - 1])) runs++;
  }
  if (stretches) *stretches = runs;
  return rev;
}

Reobs reobservation(const std::vector<double>& kfT, const std::vector<std::vector<int>>& pointKfs, double ageS,
                    const std::vector<char>* subset) {
  Reobs r;
  std::vector<int> spans;
  for (const auto& ks : pointKfs) {
    if (ks.empty()) continue;
    const int k0 = *std::min_element(ks.begin(), ks.end()), k1 = *std::max_element(ks.begin(), ks.end());
    spans.push_back(k1 - k0);
    if (k1 - k0 > r.maxSpanKf) r.maxSpanKf = k1 - k0;
    if (k0 < 0 || k1 >= (int)kfT.size()) continue;
    r.maxSpanS = std::max(r.maxSpanS, kfT[k1] - kfT[k0]);
    for (int k : ks) {
      const bool old = kfT[k] - kfT[k0] > ageS;
      r.obs++;
      r.oldObs += old;
      if (subset && k < (int)subset->size() && (*subset)[k]) {
        r.subsetObs++;
        r.subsetOld += old;
      }
    }
  }
  r.rate = r.obs ? (double)r.oldObs / r.obs : 0;
  if (subset) r.subsetRate = r.subsetObs ? (double)r.subsetOld / r.subsetObs : 0;
  if (!spans.empty()) {
    std::sort(spans.begin(), spans.end());
    auto q = [&](double f) { return spans[(size_t)(f * (spans.size() - 1))]; };
    r.spanP50 = q(0.5);
    r.spanP90 = q(0.9);
    r.spanP99 = q(0.99);
  }
  return r;
}

double pointsPerVoxel(const std::vector<cv::Vec3d>& pts, double voxel) {
  std::unordered_set<uint64_t> occ;
  for (const cv::Vec3d& p : pts) {
    const int64_t a = (int64_t)std::floor(p[0] / voxel), b = (int64_t)std::floor(p[1] / voxel),
                  c = (int64_t)std::floor(p[2] / voxel);
    occ.insert(((uint64_t)(a & 0x1fffff) << 42) | ((uint64_t)(b & 0x1fffff) << 21) | (uint64_t)(c & 0x1fffff));
  }
  return occ.empty() ? 0 : (double)pts.size() / occ.size();
}

bool writeTum(const std::string& path, const std::vector<std::pair<double, sfm::Pose>>& poses) {
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) return false;
  std::fprintf(f, "# time tx ty tz qx qy qz qw (camera-to-world)\n");
  for (const auto& tp : poses) {
    const cv::Matx33d Rwc = tp.second.R.t();
    const cv::Vec3d C = tp.second.center();
    const cv::Vec3d r = synth::logSO3(Rwc);
    const double th = cv::norm(r), s = th > 1e-12 ? std::sin(th / 2) / th : 0.5;
    std::fprintf(f, "%.9f %.6f %.6f %.6f %.9f %.9f %.9f %.9f\n", tp.first, C[0], C[1], C[2], r[0] * s,
                 r[1] * s, r[2] * s, std::cos(th / 2));
  }
  std::fclose(f);
  return true;
}

}  // namespace eval
