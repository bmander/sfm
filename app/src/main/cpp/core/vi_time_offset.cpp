#include "vi_time_offset.hpp"

#include <algorithm>
#include <cmath>

#include "imu_math.hpp"

namespace sfm {
namespace {

using imu_math::expSO3;
using imu_math::logSO3;
using imu_math::Mat3;
using imu_math::rightJ;
using imu_math::rightJinv;
using imu_math::toE;
using imu_math::Vec3;

Vec3 gyroAt(const std::vector<ImuSample>& s, size_t i, double t) {
  // s[i-1].t <= t <= s[i].t
  if (i == 0) return toE(s[0].gyro);
  const ImuSample &a = s[i - 1], &b = s[i];
  const double u = b.t > a.t ? (t - a.t) / (b.t - a.t) : 0;
  return toE(a.gyro) * (1 - u) + toE(b.gyro) * u;
}

// Gyro-only version of the preintegration (same midpoint scheme), at zero bias, with the
// rotation's bias Jacobian. [ta, tb] must lie within the samples.
void integrateRotation(const std::vector<ImuSample>& s, double ta, double tb, Mat3* dR,
                       Mat3* J) {
  size_t i = std::upper_bound(s.begin(), s.end(), ta,
                              [](double v, const ImuSample& x) { return v < x.t; }) -
             s.begin();
  double tp = ta;
  Vec3 wp = gyroAt(s, std::min(i, s.size() - 1), ta);
  *dR = Mat3::Identity();
  J->setZero();
  for (; i < s.size(); i++) {
    const bool last = s[i].t >= tb;
    const double tn = last ? tb : s[i].t;
    const Vec3 wn = last ? gyroAt(s, i, tb) : toE(s[i].gyro);
    const double dt = tn - tp;
    if (dt > 0) {
      const Vec3 phi = 0.5 * (wp + wn) * dt;
      const Mat3 Rinc = expSO3(phi);
      *J = Rinc.transpose() * *J - rightJ(phi) * dt;
      *dR = *dR * Rinc;
    }
    tp = tn;
    wp = wn;
    if (last) break;
  }
}

struct Pair {
  int a, b;
  Mat3 Rvis;
};

struct Eval {
  double cost = 0, sumSq = 0;
  Vec3 bg = Vec3::Zero();
};

inline double rho(double e2, double h) {
  const double e = std::sqrt(e2);
  return e <= h ? 0.5 * e2 : h * (e - 0.5 * h);
}

Eval evaluate(const std::vector<TimedPose>& frames, const std::vector<ImuSample>& samples,
              const std::vector<Pair>& pairs, double td, double huber) {
  const size_t m = pairs.size();
  std::vector<Mat3> dR(m), J(m);
  for (size_t k = 0; k < m; k++)
    integrateRotation(samples, frames[pairs[k].a].t + td, frames[pairs[k].b].t + td, &dR[k],
                      &J[k]);
  Eval e;
  for (int it = 0; it < 4; it++) {
    Mat3 H = Mat3::Identity() * 1e-6;
    Vec3 b = Vec3::Zero();
    for (size_t k = 0; k < m; k++) {
      const Vec3 jb = J[k] * e.bg;
      const Vec3 r = logSO3((dR[k] * expSO3(jb)).transpose() * pairs[k].Rvis);
      const Mat3 Jk = -rightJinv(r) * expSO3(r).transpose() * rightJ(jb) * J[k];
      const double n = r.norm(), w = n <= huber ? 1.0 : huber / n;
      H += w * Jk.transpose() * Jk;
      b += w * Jk.transpose() * r;
    }
    e.bg -= H.ldlt().solve(b);
  }
  for (size_t k = 0; k < m; k++) {
    const Vec3 r =
        logSO3((dR[k] * expSO3(J[k] * e.bg)).transpose() * pairs[k].Rvis);
    e.cost += rho(r.squaredNorm(), huber);
    e.sumSq += r.squaredNorm();
  }
  return e;
}

}  // namespace

TimeOffsetResult estimateTimeOffset(const std::vector<TimedPose>& frames,
                                    const std::vector<ImuSample>& samples,
                                    const cv::Matx33d& R_cam_imu,
                                    const TimeOffsetOptions& opt) {
  TimeOffsetResult res;
  res.td = opt.center;
  const int F = (int)frames.size(), gap = std::max(opt.frameGap, 1);
  if (F <= gap || samples.size() < 2) return res;
  const double lo = opt.center - opt.range, hi = opt.center + opt.range;

  // Only pairs whose shifted interval stays inside the IMU data for every td searched, so the
  // cost compares the same pairs throughout.
  const Mat3 R_cb = toE(R_cam_imu);
  std::vector<Pair> pairs;
  for (int k = 0; k + gap < F; k++) {
    if (frames[k].t + lo < samples.front().t || frames[k + gap].t + hi > samples.back().t)
      continue;
    Pair p;
    p.a = k;
    p.b = k + gap;
    p.Rvis = R_cb.transpose() * toE(frames[k].pose.R) * toE(frames[k + gap].pose.R).transpose() *
             R_cb;
    pairs.push_back(p);
  }
  res.pairs = (int)pairs.size();
  if (pairs.size() < 10) return res;

  auto cost = [&](double td) { return evaluate(frames, samples, pairs, td, opt.huber).cost; };

  const int nGrid = std::max(2, (int)std::lround((hi - lo) / opt.step)) + 1;
  const double step = (hi - lo) / (nGrid - 1);
  int best = 0;
  std::vector<double> c(nGrid);
  for (int i = 0; i < nGrid; i++) {
    c[i] = cost(lo + i * step);
    if (c[i] < c[best]) best = i;
  }
  const bool interior = best > 0 && best < nGrid - 1;

  // Golden-section refinement in the bracketing grid cells.
  double a = lo + std::max(best - 1, 0) * step, b = lo + std::min(best + 1, nGrid - 1) * step;
  const double gr = 0.5 * (std::sqrt(5.0) - 1.0);
  double x1 = b - gr * (b - a), x2 = a + gr * (b - a);
  double f1 = cost(x1), f2 = cost(x2);
  while (b - a > 1e-5) {
    if (f1 < f2) {
      b = x2;
      x2 = x1;
      f2 = f1;
      x1 = b - gr * (b - a);
      f1 = cost(x1);
    } else {
      a = x1;
      x1 = x2;
      f1 = f2;
      x2 = a + gr * (b - a);
      f2 = cost(x2);
    }
  }
  const double td = 0.5 * (a + b);
  const Eval e = evaluate(frames, samples, pairs, td, opt.huber);

  // Uncertainty: for a least-squares cost C = sum r^2 / 2, var(td) = s^2 / C'' with
  // s^2 = 2 C / (number of residuals - parameters).
  const double h = 0.5 * step;
  const double cpp = (cost(td + h) - 2 * e.cost + cost(td - h)) / (h * h);
  const double s2 = 2 * e.cost / std::max(3.0 * pairs.size() - 4.0, 1.0);
  res.td = td;
  res.bg = imu_math::toCv(e.bg);
  res.rmsResidual = std::sqrt(e.sumSq / pairs.size());
  res.sigma = cpp > 0 ? std::sqrt(s2 / cpp) : INFINITY;
  res.ok = interior && cpp > 0 && res.sigma <= opt.maxSigma;
  return res;
}

}  // namespace sfm
