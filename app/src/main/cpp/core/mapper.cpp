#include "mapper.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>

#include <opencv2/calib3d.hpp>

#include "vi_ba_sparse.hpp"

namespace sfm {

RevisitInput revisitInput(const MapperJob& job) {
  RevisitInput in;
  in.K = job.K;
  in.size = job.size;
  in.X = job.X;
  in.poses.reserve(job.kfs.size());
  for (const MapperJob::Kf& k : job.kfs) in.poses.push_back(k.pose);
  in.points.resize(job.kfs.size());
  for (size_t j = 0; j < job.obs.size(); j++)
    for (const auto& o : job.obs[j])
      if (o.first >= 0 && o.first < (int)job.kfs.size()) in.points[o.first].push_back((int)j);
  return in;
}

bool fitSimilarity(const std::vector<cv::Vec3d>& A, const std::vector<cv::Vec3d>& B, double* s, cv::Matx33d* R,
                   cv::Vec3d* t) {
  const size_t n = std::min(A.size(), B.size());
  if (n < 3) return false;
  cv::Vec3d ma(0, 0, 0), mb(0, 0, 0);
  for (size_t i = 0; i < n; i++) {
    ma += A[i];
    mb += B[i];
  }
  ma *= 1.0 / n;
  mb *= 1.0 / n;
  cv::Matx33d S = cv::Matx33d::zeros();
  double va = 0;
  for (size_t i = 0; i < n; i++) {
    const cv::Vec3d a = A[i] - ma, b = B[i] - mb;
    S += cv::Matx33d(b[0] * a[0], b[0] * a[1], b[0] * a[2], b[1] * a[0], b[1] * a[1], b[1] * a[2], b[2] * a[0],
                     b[2] * a[1], b[2] * a[2]);
    va += a.dot(a);
  }
  if (!(va > 0)) return false;
  cv::Mat W, U, Vt;
  cv::SVD::compute(cv::Mat(S), W, U, Vt);
  const cv::Matx33d Um(U), Vtm(Vt);
  cv::Matx33d D = cv::Matx33d::eye();
  if (cv::determinant(Um * Vtm) < 0) D(2, 2) = -1;
  *R = Um * D * Vtm;
  *s = (W.at<double>(0) + W.at<double>(1) + D(2, 2) * W.at<double>(2)) / va;
  *t = mb - (*s) * ((*R) * ma);
  return true;
}

namespace {

// Rotation taking unit vector a onto unit vector b (minimal).
cv::Matx33d rotationOnto(const cv::Vec3d& a, const cv::Vec3d& b) {
  const cv::Vec3d axis = a.cross(b);
  const double s = cv::norm(axis), c = a.dot(b);
  if (s < 1e-15) {
    if (c > 0) return cv::Matx33d::eye();
    // Opposite: half a turn about any axis perpendicular to a.
    cv::Vec3d p = std::abs(a[0]) < 0.9 ? cv::Vec3d(1, 0, 0) : cv::Vec3d(0, 1, 0);
    p = p - a * a.dot(p);
    p *= 1.0 / cv::norm(p);
    return 2 * cv::Matx33d(p[0] * p[0], p[0] * p[1], p[0] * p[2], p[1] * p[0], p[1] * p[1], p[1] * p[2], p[2] * p[0],
                           p[2] * p[1], p[2] * p[2]) -
           cv::Matx33d::eye();
  }
  cv::Vec3d rv = axis * (std::atan2(s, c) / s);
  cv::Matx33d R;
  cv::Rodrigues(rv, R);
  return R;
}

double inlierFraction(const std::vector<cv::Vec2d>& r, double huber) {
  if (r.empty()) return 0;
  size_t n = 0;
  for (const cv::Vec2d& e : r)
    if (std::isfinite(e[0]) && std::hypot(e[0], e[1]) <= huber) n++;
  return (double)n / r.size();
}

}  // namespace

namespace {

// Host-only test hook (reviewer R7 controls): SFM_MAPPER_TEST="focal=1.01,td=0.02,corrupt=N,px=4"
// gives every pass a wrong model (focal scale, extra time offset, a rolling-shutter readout the
// frames do not have: readout=S) or corrupts the observations
// of pass N's ten newest keyframes by +-px pixels (deterministic), or in pass N (merge=N) gives
// a fraction (frac, 0.05) of the points the observations of a point from the other half of the
// job, as false merges would. Never set in the app.
struct TestHook {
  double focal = 1, td = 0, px = 4, readout = -1, frac = 0.05;
  int corrupt = 0, merge = 0;
  bool any = false;
};

const TestHook& testHook() {
  static const TestHook h = [] {
    TestHook t;
    const char* e = std::getenv("SFM_MAPPER_TEST");
    if (!e) return t;
    t.any = true;
    std::string s(e);
    size_t i = 0;
    while (i < s.size()) {
      const size_t j = std::min(s.find(',', i), s.size());
      const std::string kv = s.substr(i, j - i);
      const size_t eq = kv.find('=');
      if (eq != std::string::npos) {
        const std::string k = kv.substr(0, eq);
        const double v = std::atof(kv.c_str() + eq + 1);
        if (k == "focal") t.focal = v;
        else if (k == "td") t.td = v;
        else if (k == "corrupt") t.corrupt = (int)v;
        else if (k == "px") t.px = v;
        else if (k == "readout") t.readout = v;
        else if (k == "merge") t.merge = (int)v;
        else if (k == "frac") t.frac = v;
      }
      i = j + 1;
    }
    return t;
  }();
  return h;
}

}  // namespace

MapperResult runMapperPass(const MapperJob& jobIn, const ImuLog& log, const MapperOptions& oIn) {
  const auto t0 = std::chrono::steady_clock::now();
  static int passCount = 0;
  passCount++;
  const TestHook& th = testHook();
  MapperJob jobT;
  if (th.any) {
    jobT = jobIn;
    jobT.K.fx *= th.focal;
    jobT.K.fy *= th.focal;
    jobT.td += th.td;
    if (th.corrupt == passCount) {
      unsigned h = 12345;
      for (auto& ob : jobT.obs)
        for (auto& o2 : ob)
          if (o2.first > jobT.ks - 10) {
            h = h * 1103515245u + 12345u;
            o2.second.x += (float)(((h >> 16) & 1) ? th.px : -th.px);
            h = h * 1103515245u + 12345u;
            o2.second.y += (float)(((h >> 16) & 1) ? th.px : -th.px);
          }
    }
  }
  if (th.any && th.merge == passCount) {
    const size_t n = jobT.obs.size(), step = std::max<size_t>(1, (size_t)(1 / std::max(th.frac, 1e-3)));
    for (size_t j = 0; j < n; j += step) {
      const size_t j2 = (j + n / 2) % n;
      std::vector<int> have;
      for (const auto& ob : jobT.obs[j]) have.push_back(ob.first);
      for (const auto& ob : jobIn.obs[j2])
        if (std::find(have.begin(), have.end(), ob.first) == have.end()) jobT.obs[j].push_back(ob);
    }
  }
  const MapperJob& job = th.any ? jobT : jobIn;
  MapperOptions oT = oIn;
  if (th.readout >= 0) oT.readoutS = th.readout;
  const MapperOptions& o = oT;
  MapperResult out;
  const int nK = (int)job.kfs.size();
  if (nK < 2) return out;

  out.revisit = detectRevisits(revisitInput(job), o.revisit);
  static const bool force = std::getenv("SFM_S4A_FORCE") != nullptr;  // host acceptance: report only
  if (out.revisit.refuse && o.revisitGate && !force) {
    out.refused = true;
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
  }

  const double s = job.size.width / 640.0;  // pixel settings are for a 640-pixel-wide image
  ViBAProblem p;
  p.K = job.K;
  p.imu = job.imu;
  p.gravity = job.gravity;
  p.refineGravity = true;
  p.huber = o.huberPx * s;
  p.pixelSigma = o.pixelSigma * s;
  p.kfs.resize(nK);
  for (int k = 0; k < nK; k++) {
    const MapperJob::Kf& a = job.kfs[k];
    ViKeyframe& f = p.kfs[k];
    f.t = a.t;
    f.pose = a.pose;
    f.v = a.v;
    f.bg = a.bg;
    f.ba = a.ba;
    f.inertial = a.hasState;
    f.poseFixed = k == 0;
    f.speedBiasFixed = (k == 0 && o.fixFirstState) || !a.hasState;
  }
  // IMU links: consecutive keyframes with state, complete raw IMU, span under maxLinkS.
  p.preint.resize(nK - 1);
  std::vector<char> linked(nK, 0);
  for (int k = 0; k + 1 < nK; k++) {
    const MapperJob::Kf &a = job.kfs[k], &b = job.kfs[k + 1];
    if (!a.hasState || !b.hasState || a.t < 0 || b.t <= a.t) continue;
    if (b.t - a.t >= o.maxLinkS ||
        !log.link(a.t, b.t, job.td, a.bg, a.ba, job.imu, &p.preint[k], o.linkHoldS, o.maxImuGapS)) {
      p.preint[k] = ImuPreintegration();
      out.linksDropped++;
      continue;
    }
    out.links++;
    linked[k] = linked[k + 1] = 1;
  }
  // A state keyframe with no link on either side has nothing to hold its velocity.
  for (int k = 1; k < nK; k++)
    if (p.kfs[k].inertial && !linked[k]) p.kfs[k].speedBiasFixed = true;
  // The first state keyframe's biases: the window's prior (MapperOptions::fixFirstState off).
  if (!o.fixFirstState && o.firstBiasSigmaG > 0 && o.firstBiasSigmaA > 0)
    for (int k = 0; k < nK; k++)
      if (p.kfs[k].inertial && !p.kfs[k].speedBiasFixed) {
        p.priors.push_back(ViPrior::biases(k, job.kfs[k].bg, job.kfs[k].ba, o.firstBiasSigmaG, o.firstBiasSigmaA));
        break;
      }
  p.pts = job.X;
  // Cross-visit flags: observations after the point's first visit.
  std::vector<char> flag;
  std::vector<int> pointFlagged(job.obs.size(), 0);
  for (size_t j = 0; j < job.obs.size(); j++) {
    std::vector<int> ks;
    for (const auto& ob : job.obs[j]) ks.push_back(ob.first);
    std::sort(ks.begin(), ks.end());
    int firstVisitEnd = ks.empty() ? 0 : ks[0];
    for (size_t i = 1; i < ks.size() && ks[i] - ks[i - 1] <= o.crossVisitGap; i++) firstVisitEnd = ks[i];
    for (const auto& ob : job.obs[j]) {
      p.obs.push_back({ob.first, (int)j, cv::Point2d(ob.second)});
      const char f = ob.first > firstVisitEnd;
      flag.push_back(f);
      out.crossVisitObs += f;
      pointFlagged[j] += f;
    }
    out.crossVisitPoints += pointFlagged[j] > 0;
  }
  if (o.crossVisitKernel && out.crossVisitObs > 0) p.obsCauchy = flag;

  // Rolling shutter (Config::readoutS): each observation's row is read (v / h - 0.5) readout
  // after the keyframe's time, with the body turning at the gyro's rate there (the mean over
  // +-10 ms, less the keyframe's gyro bias) and moving at its velocity.
  ViRollingShutter rsModel;
  const ViRollingShutter* rs = nullptr;
  if (o.readoutS > 0) {
    for (const BAObs& ob : p.obs) rsModel.obsDt.push_back((ob.px.y / job.size.height - 0.5) * o.readoutS);
    for (int k = 0; k < nK; k++) {
      const double t = job.kfs[k].t + job.td;
      cv::Vec3d w(0, 0, 0);
      int n = 0;
      for (const ImuSample& smp : log.samples(t - 0.01, t + 0.01, 0.02))
        if (std::abs(smp.t - t) <= 0.01) {
          w += smp.gyro;
          n++;
        }
      rsModel.omega.push_back(n ? w * (1.0 / n) - job.kfs[k].bg : cv::Vec3d(0, 0, 0));
    }
    rs = &rsModel;
  }

  out.inlierBefore = inlierFraction(viReprojResiduals(p, rs), p.huber);
  out.solve = viBundleAdjustSparse(p, o.maxIterations, rs);
  out.gyroBefore.assign(nK, -1);
  out.gyroAfter.assign(nK, -1);
  for (int k = 0; k + 1 < nK; k++) {
    if (!p.preint[k].valid()) continue;
    const cv::Matx33d gyro = p.preint[k].deltaR(p.kfs[k].bg);
    auto off = [&](const Pose& a, const Pose& b) {
      cv::Matx33d Ra, Rb;
      cv::Vec3d x;
      bodyFromCameraPose(a, job.imu, &Ra, &x);
      bodyFromCameraPose(b, job.imu, &Rb, &x);
      const cv::Matx33d E = gyro.t() * (Ra.t() * Rb);
      return std::acos(std::max(-1.0, std::min(1.0, (cv::trace(E) - 1) / 2))) * 180 / CV_PI;
    };
    out.gyroBefore[k] = off(job.kfs[k].pose, job.kfs[k + 1].pose);
    out.gyroAfter[k] = off(p.kfs[k].pose, p.kfs[k + 1].pose);
  }
  out.initialCost = out.solve.initialCost;
  out.finalCost = out.solve.finalCost;
  out.iterations = out.solve.iterations;
  const std::vector<cv::Vec2d> r = viReprojResiduals(p, rs);
  out.inlierAfter = inlierFraction(r, p.huber);
  // Un-merge: points whose flagged observations do not fit.
  std::vector<char> moved(p.obs.size(), 0);
  if (out.crossVisitObs > 0) {
    std::vector<double> sum2(job.obs.size(), 0);
    std::vector<int> n(job.obs.size(), 0), nAll(job.obs.size(), 0);
    for (size_t i = 0; i < p.obs.size(); i++) {
      const int j = p.obs[i].pt;
      nAll[j]++;
      if (!flag[i]) continue;
      const double e = std::isfinite(r[i][0]) ? std::hypot(r[i][0], r[i][1]) / p.pixelSigma : 1e3;
      sum2[j] += e * e;
      n[j]++;
    }
    std::vector<int> splitOf(job.obs.size(), -1);
    for (size_t j = 0; j < job.obs.size(); j++) {
      if (n[j] == 0) continue;
      const double rms = std::sqrt(sum2[j] / n[j]);
      if (rms <= o.unmergeSigma) continue;
      splitOf[j] = (int)out.splits.size();
      out.splits.push_back({(int)j, {}, rms});
    }
    for (size_t i = 0; i < p.obs.size(); i++) {
      const int j = p.obs[i].pt;
      if (!flag[i] || splitOf[j] < 0) continue;
      MapperResult::Split& sp = out.splits[splitOf[j]];
      if (n[j] >= 2 && nAll[j] - n[j] >= 2) {
        sp.kfs.push_back(p.obs[i].cam);
        moved[i] = 1;
      } else {
        out.outliers.push_back({j, p.obs[i].cam});  // too few to stand alone: dropped
        moved[i] = 1;
      }
    }
  }
  for (size_t i = 0; i < p.obs.size(); i++)
    if (!moved[i] && (!std::isfinite(r[i][0]) || std::hypot(r[i][0], r[i][1]) > o.outlierPx * s))
      out.outliers.push_back({p.obs[i].pt, p.obs[i].cam});

  // Level: rotate about the origin so that gravity is -z.
  const double G = cv::norm(p.gravity);
  out.level = rotationOnto(p.gravity * (1.0 / G), cv::Vec3d(0, 0, -1));
  const cv::Matx33d& L = out.level;
  out.gravity = cv::Vec3d(0, 0, -G);
  out.poses.resize(nK);
  out.v.resize(nK);
  out.bg.resize(nK);
  out.ba.resize(nK);
  for (int k = 0; k < nK; k++) {
    Pose P = p.kfs[k].pose;  // X_c = R X + t; with X' = L X: R' = R L^T
    P.R = P.R * L.t();
    out.poses[k] = P;
    out.v[k] = L * p.kfs[k].v;
    out.bg[k] = p.kfs[k].bg;
    out.ba[k] = p.kfs[k].ba;
  }
  out.X.resize(p.pts.size());
  for (size_t j = 0; j < p.pts.size(); j++) out.X[j] = L * p.pts[j];
  out.solved = true;
  out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return out;
}

}  // namespace sfm

namespace sfm {

namespace {

bool samePose(const Pose& a, const Pose& b) { return a.R == b.R && a.t == b.t; }

double angleDeg(const cv::Matx33d& R) {
  return std::acos(std::max(-1.0, std::min(1.0, (cv::trace(R) - 1) / 2))) * 180 / CV_PI;
}

// Delta with M = Delta o C for a camera carried with the world: X_c(M) = s X_c(C).
Sim3 deltaOf(const Pose& M, const Pose& C, double s) {
  Sim3 d;
  d.s = s;
  d.R = M.R.t() * C.R;
  d.t = M.R.t() * (s * C.t - M.t);
  d.identity = false;
  return d;
}

double median(std::vector<double>& v) {
  if (v.empty()) return 1;
  std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
  return v[v.size() / 2];
}

}  // namespace

Pose Sim3::apply(const Pose& P) const {
  if (identity) return P;
  Pose Q;
  Q.R = P.R * R.t();
  Q.t = s * P.t - Q.R * t;
  return Q;
}

MapperGate gateMapperResult(const MapperJob& job, const MapperResult& r, bool wide, double scaleBound,
                            const MapperGatePrev* prev) {
  MapperGate g;
  g.wide = wide;
  for (const auto& o : job.obs) g.obs += o.size();
  if (prev)
    g.outlierLimit = prev->valid ? (double)prev->outliers + (double)(g.obs > prev->obs ? g.obs - prev->obs : 0) *
                                                               (1 - prev->inlierAfter)
                                 : (double)g.obs * (1 - r.inlierBefore);
  g.costBefore = r.initialCost;
  g.costAfter = r.finalCost;
  g.inlierBefore = r.inlierBefore;
  g.inlierAfter = r.inlierAfter;
  if (!r.solved) {
    g.reason = r.refused ? "refused (unassociated revisits)" : "not solved";
    return g;
  }
  const int n = (int)job.kfs.size();
  std::vector<cv::Vec3d> A(n), B(n);
  for (int k = 0; k < n; k++) {
    A[k] = job.kfs[k].pose.center();
    B[k] = r.poses[k].center();
  }
  double s = 1;
  cv::Matx33d R = cv::Matx33d::eye();
  cv::Vec3d t(0, 0, 0);
  if (!fitSimilarity(A, B, &s, &R, &t)) {
    g.reason = "too few keyframes";
    return g;
  }
  g.scale = s;
  const cv::Vec3d z = R * cv::Vec3d(0, 0, 1);
  g.tiltDeg = std::acos(std::max(-1.0, std::min(1.0, z[2]))) * 180 / CV_PI;
  g.tiltAxis = z;
  // Condition 4 on the result with the similarity removed.
  Sim3 inv;
  inv.s = 1 / s;
  inv.R = R.t();
  inv.t = -(inv.s * (inv.R * t));
  inv.identity = false;
  for (int k = 0; k + 1 < n; k++) {
    const Pose &c0 = job.kfs[k].pose, &c1 = job.kfs[k + 1].pose;
    const Pose a0 = inv.apply(r.poses[k]), a1 = inv.apply(r.poses[k + 1]);
    // Relative pose of k+1 from k: R = R1 R0^T, t = t1 - R t0.
    const cv::Matx33d Rc = c1.R * c0.R.t(), Ra = a1.R * a0.R.t();
    const cv::Vec3d tc = c1.t - Rc * c0.t, ta = a1.t - Ra * a0.t;
    const double base = cv::norm(c1.center() - c0.center());
    const double move = cv::norm(ta - tc), turn = angleDeg(Ra * Rc.t());
    const double limit = 0.02 + 0.02 * base;
    if (move / limit > g.worstMoveM / std::max(g.worstMoveLimitM, 1e-12) || g.worstKf < 0) {
      g.worstMoveM = move;
      g.worstMoveLimitM = limit;
      g.worstKf = k + 1;
    }
    const bool mended = k < (int)r.gyroAfter.size() && r.gyroAfter[k] >= 0 && r.gyroAfter[k] < 0.25 &&
                        r.gyroAfter[k] < 0.5 * r.gyroBefore[k];
    if (mended && turn > 0.5) g.mended++;
    else g.worstTurnDeg = std::max(g.worstTurnDeg, turn);
  }
  const double maxScale = wide ? 0.5 : scaleBound, maxTilt = wide ? 5.0 : 1.0;
  char buf[160];
  if (!(r.finalCost < r.initialCost)) {
    g.reason = "cost did not fall";
  } else if (r.inlierAfter < r.inlierBefore - 0.02) {
    std::snprintf(buf, sizeof buf, "inliers fell %.2f -> %.2f%%", 100 * r.inlierBefore, 100 * r.inlierAfter);
    g.reason = buf;
  } else if (g.outlierLimit >= 0 && (double)r.outliers.size() > g.outlierLimit) {
    std::snprintf(buf, sizeof buf, "%zu outlier observations to remove (limit %.0f)", r.outliers.size(), g.outlierLimit);
    g.reason = buf;
  } else if (std::abs(s - 1) > maxScale) {
    std::snprintf(buf, sizeof buf, "scale changed %+.2f%% (limit %.1f%%)", 100 * (s - 1), 100 * maxScale);
    g.reason = buf;
  } else if (g.tiltDeg > maxTilt) {
    std::snprintf(buf, sizeof buf, "tilted %.2f deg (limit %.0f)", g.tiltDeg, maxTilt);
    g.reason = buf;
  } else if (g.worstMoveM > g.worstMoveLimitM) {
    std::snprintf(buf, sizeof buf, "keyframe %d moved %.1f mm against its neighbour (limit %.1f)", g.worstKf,
                  1e3 * g.worstMoveM, 1e3 * g.worstMoveLimitM);
    g.reason = buf;
  } else if (g.worstTurnDeg > 0.5) {
    std::snprintf(buf, sizeof buf, "a keyframe turned %.2f deg against its neighbour (limit 0.5)", g.worstTurnDeg);
    g.reason = buf;
  } else {
    g.pass = true;
    g.needsConfirm = std::abs(s - 1) > 0.03;
  }
  return g;
}

MapperApplied applyMapperResult(const MapperJob& job, const MapperResult& r, MapperMap* m) {
  MapperApplied out;
  const int nJ = (int)job.kfs.size(), nK = (int)m->poses.size(), ks = job.ks;
  out.delta.assign(nJ, Sim3());
  out.denseScale.assign(nK, 1.0);
  // Per keyframe <= ks: the median depth ratio of its job points, mapper over copy.
  std::vector<std::vector<double>> ratios(nJ);
  std::vector<int> newestKf(job.obs.size(), -1);
  for (size_t j = 0; j < job.obs.size(); j++)
    for (const auto& o : job.obs[j]) {
      const int k = o.first;
      newestKf[j] = std::max(newestKf[j], k);
      const double z0 = job.kfs[k].pose.apply(job.X[j])[2], z1 = r.poses[k].apply(r.X[j])[2];
      if (z0 > 0 && z1 > 0) ratios[k].push_back(z1 / z0);
    }
  std::vector<double> pooled;
  for (const auto& v : ratios) pooled.insert(pooled.end(), v.begin(), v.end());
  for (int k = 0; k < nJ && k < nK; k++) {
    const Pose &M = r.poses[k], &C = job.kfs[k].pose;
    if (samePose(M, C)) {  // the mapper returned the copy: keep what is there now
      out.kfKept++;
      continue;
    }
    // The scale of Delta_k: the median depth ratio of the keyframe's points, mapper over copy
    // (all keyframes' ratios pooled when it has fewer than 5).
    const double s = ratios[k].size() >= 5 ? median(ratios[k]) : median(pooled);
    out.delta[k] = deltaOf(M, C, s);
    out.denseScale[k] = s;
    const MapperJob::Kf& c = job.kfs[k];
    const bool untouched = samePose(m->poses[k], C) && m->v[k] == c.v && m->bg[k] == c.bg && m->ba[k] == c.ba;
    if (untouched) {
      m->poses[k] = M;
      m->v[k] = r.v[k];
      m->bg[k] = r.bg[k];
      m->ba[k] = r.ba[k];
      out.kfMapper++;
    } else {
      m->poses[k] = out.delta[k].apply(m->poses[k]);
      m->v[k] = out.delta[k].turn(m->v[k]);
      out.kfDelta++;
    }
  }
  out.deltaKs = ks >= 0 && ks < nJ ? out.delta[ks] : Sim3();
  for (int k = nJ; k < nK; k++) {
    if (out.deltaKs.identity) continue;
    m->poses[k] = out.deltaKs.apply(m->poses[k]);
    m->v[k] = out.deltaKs.turn(m->v[k]);
    out.denseScale[k] = out.deltaKs.s;
    out.kfAfter++;
  }
  // Points.
  std::vector<char> inJob(m->X.size(), 0);
  for (size_t j = 0; j < job.pointId.size(); j++) {
    const int pid = job.pointId[j];
    if (pid < 0 || pid >= (int)m->X.size()) continue;
    inJob[pid] = 1;
    if (r.X[j] == job.X[j]) {
      out.ptKept++;
      continue;
    }
    if (m->X[pid] == job.X[j]) {
      m->X[pid] = r.X[j];
      out.ptMapper++;
    } else {
      const Sim3& d = newestKf[j] >= 0 ? out.delta[newestKf[j]] : out.deltaKs;
      m->X[pid] = r.X[j] + d.turn(m->X[pid] - job.X[j]);
      out.ptDelta++;
    }
  }
  for (size_t pid = 0; pid < m->X.size(); pid++) {
    if (inJob[pid]) continue;
    const int ref = pid < m->refKf.size() ? m->refKf[pid] : -1;
    const Sim3& d = ref >= 0 && ref < nJ ? out.delta[ref] : out.deltaKs;
    if (d.identity) continue;
    m->X[pid] = d.apply(m->X[pid]);
    out.ptMoved++;
  }
  return out;
}

}  // namespace sfm
