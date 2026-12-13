// sfm_host vicheck DIR [--euroc] [--td S] [--start S] [--duration S] [--csv FILE] [--plot PNG]
//
// Frame-by-frame agreement of the camera's rotation with the gyro, and of its orientation with
// gravity, on a recorded sequence: the measurements that tell apart the ways a real recording can
// make the visual and inertial rotations disagree. The keyframe check in `replay` only says that
// they disagree; this says how.
//
// Two visual rotation estimates per pair of consecutive frames, both independent of the IMU:
//  - "pnp":   the scanner's own per-frame pose (visual only, solved against its map), i.e. what the
//             inertial alignment is actually given (keyframes are a subset of these frames);
//  - "image": a rotation-only fit (Kabsch on bearing vectors) to KLT flow between the two frames,
//             using no map: it is what the pixels did, translation-induced flow aside.
// Both are compared with the gyro integrated over the same interval (shifted by td), in camera
// axes: x (image right; rotation about it moves the image vertically: pitch), y (image down;
// yaw) and z (optical axis; roll).
//
// What each hypothesis predicts:
//  - a timestamp error is a pure delay: gain 1 at every frequency, phase growing linearly with
//    frequency, the same on all three axes, and a time shift that removes the residual;
//  - optical image stabilisation moves the lens against hand rotation about x and y only (a lens
//    shift cannot undo roll), within a limited stroke and with a centring servo: image rotation
//    = gyro minus a high-passed copy of it, i.e. gain below 1 at high frequency, phase lag,
//    high coherence, and roll untouched;
//  - poor visual geometry is noise: low coherence, the coherent part at gain 1, no preferred
//    sign, larger on poorly textured / blurred frames;
//  - a wrong focal length (or a lens switch) scales the x/y rotations by a constant (gain != 1
//    at all frequencies on x and y, roll unaffected), a field-of-view jump shows as a sudden
//    scale change between consecutive frames;
//  - a wrong R_cam_imu mixes axes (cross-axis gain), a constant at all frequencies.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

#include "dataset.hpp"
#include "eval.hpp"
#include "scanner.hpp"
#include "trajectory.hpp"
#include "imu.hpp"
#include "vi_init.hpp"

namespace {

using synth::ImuSample;
constexpr double kDeg = 180.0 / CV_PI;

// Gyro orientation at any IMU time: cumulative trapezoid integration at the sample times,
// geodesic interpolation between them.
class GyroTrack {
 public:
  // `bias` (body, rad/s) is subtracted from every sample.
  explicit GyroTrack(const std::vector<ImuSample>& g, const cv::Vec3d& bias = cv::Vec3d(0, 0, 0)) : g_(g) {
    Q_.resize(g.size());
    if (g.empty()) return;
    Q_[0] = cv::Matx33d::eye();
    for (size_t i = 1; i < g.size(); i++)
      Q_[i] = Q_[i - 1] * synth::expSO3((0.5 * (g[i - 1].v + g[i].v) - bias) * (g[i].t - g[i - 1].t));
  }
  bool at(double t, cv::Matx33d* R) const {
    if (g_.size() < 2 || t < g_.front().t || t > g_.back().t) return false;
    size_t i = std::upper_bound(g_.begin(), g_.end(), t, [](double a, const ImuSample& s) { return a < s.t; }) -
               g_.begin();
    if (i == 0) i = 1;
    if (i >= g_.size()) i = g_.size() - 1;
    const double dt = g_[i].t - g_[i - 1].t;
    if (dt > 0.05) return false;  // a gap: no data
    const double u = (t - g_[i - 1].t) / dt;
    *R = Q_[i - 1] * synth::expSO3(u * synth::logSO3(Q_[i - 1].t() * Q_[i]));
    return true;
  }
  // Body rotation from IMU time a to b, as a rotation vector in body axes at a (maps b's body
  // axes into a's), bias not removed.
  bool rotvec(double a, double b, cv::Vec3d* r) const {
    cv::Matx33d A, B;
    if (!at(a, &A) || !at(b, &B)) return false;
    *r = synth::logSO3(A.t() * B);
    return true;
  }

 private:
  const std::vector<ImuSample>& g_;
  std::vector<cv::Matx33d> Q_;
};

// Rotation R with bA ~ R bB (least squares on unit bearings), trimming outliers.
bool kabsch(const std::vector<cv::Vec3d>& bA, const std::vector<cv::Vec3d>& bB, cv::Matx33d* R, double* rmsRad,
            int* used) {
  std::vector<char> in(bA.size(), 1);
  cv::Matx33d Rc = cv::Matx33d::eye();
  for (int it = 0; it < 4; it++) {
    cv::Matx33d M = cv::Matx33d::zeros();
    int n = 0;
    for (size_t i = 0; i < bA.size(); i++)
      if (in[i]) {
        M += bA[i] * bB[i].t();
        n++;
      }
    if (n < 20) return false;
    cv::Mat w, u, vt;
    cv::SVD::compute(cv::Mat(M), w, u, vt);
    const cv::Matx33d U(u.ptr<double>()), Vt(vt.ptr<double>());
    cv::Matx33d D = cv::Matx33d::eye();
    if (cv::determinant(U) * cv::determinant(Vt) < 0) D(2, 2) = -1;
    Rc = U * D * Vt;
    std::vector<double> e(bA.size());
    std::vector<double> ein;
    for (size_t i = 0; i < bA.size(); i++) {
      e[i] = cv::norm(bA[i] - Rc * bB[i]);
      if (in[i]) ein.push_back(e[i]);
    }
    const double med = eval::pct(ein, 0.5);
    const double thr = std::max(3.0 * med, 0.6e-3);
    double s2 = 0;
    int m = 0;
    for (size_t i = 0; i < bA.size(); i++) {
      in[i] = e[i] < thr;
      if (in[i]) {
        s2 += e[i] * e[i];
        m++;
      }
    }
    *rmsRad = m ? std::sqrt(s2 / m) : 0;
    *used = m;
  }
  *R = Rc;
  return *used >= 20;
}

struct Frame {
  double t = 0;
  bool pnp = false;
  sfm::Pose pose;
  double brightness = 0, sharpness = 0;
  // Relative to the previous frame:
  bool image = false;
  cv::Matx33d Rimg = cv::Matx33d::eye();  // camera rotation from the image (bA = R bB, A previous)
  double imgRmsPx = 0;
  int imgPts = 0;
  double simScale = 1;  // scale of a 2D similarity fit to the flow (field of view change)
  std::vector<cv::Point2f> qa, qb;  // the KLT correspondences behind Rimg (previous frame, this one)
};

struct Pair {
  double ta, tb;          // camera times
  cv::Vec3d vis;          // visual rotation vector, camera axes (frame b's axes into a's)
  cv::Vec3d gyroCam;      // gyro over [ta + td, tb + td] (bias removed), camera axes
  int a;                  // index of the earlier frame
};

// Visual rotation pairs from one source, and the gyro over each at offset td (bias fitted).
std::vector<Pair> makePairs(const std::vector<Frame>& F, bool image, const GyroTrack& G, const cv::Matx33d& Rci,
                            double td, cv::Vec3d* biasOut) {
  std::vector<Pair> P;
  std::vector<double> dts;
  for (size_t k = 1; k < F.size(); k++) dts.push_back(F[k].t - F[k - 1].t);
  const double md = eval::pct(dts, 0.5);
  for (size_t k = 1; k < F.size(); k++) {
    const Frame &A = F[k - 1], &B = F[k];
    if (B.t - A.t > 1.5 * md) continue;
    cv::Vec3d vis;
    if (image) {
      if (!B.image) continue;
      vis = synth::logSO3(B.Rimg);
    } else {
      if (!A.pnp || !B.pnp) continue;
      vis = synth::logSO3(A.pose.R * B.pose.R.t());
    }
    cv::Vec3d rb;
    if (!G.rotvec(A.t + td, B.t + td, &rb)) continue;
    P.push_back({A.t, B.t, vis, rb, (int)k - 1});
  }
  // Constant bias: body rotation exceeds the visual one by b dt. Fit, remove, in camera axes.
  cv::Vec3d num(0, 0, 0);
  double den = 0;
  for (const Pair& p : P) {
    const double dt = p.tb - p.ta;
    num += (p.gyroCam - Rci.t() * p.vis) * dt;
    den += dt * dt;
  }
  const cv::Vec3d b = den > 0 ? num * (1 / den) : cv::Vec3d(0, 0, 0);
  for (Pair& p : P) p.gyroCam = Rci * (p.gyroCam - b * (p.tb - p.ta));
  if (biasOut) *biasOut = b;
  return P;
}

double rmsAxis(const std::vector<Pair>& P, int ax, bool residual) {
  double s = 0;
  for (const Pair& p : P) {
    const double v = residual ? p.vis[ax] - p.gyroCam[ax] : p.gyroCam[ax];
    s += v * v;
  }
  return P.empty() ? 0 : std::sqrt(s / P.size()) * kDeg;
}

double rmsAll(const std::vector<Pair>& P) {
  return std::sqrt((std::pow(rmsAxis(P, 0, true), 2) + std::pow(rmsAxis(P, 1, true), 2) +
                    std::pow(rmsAxis(P, 2, true), 2)));
}

// Cross-spectral transfer function visual / gyro per camera axis over runs of consecutive pairs:
// Hann-windowed segments of N pairs (rates, deg/s), half overlapping.
void spectral(const std::vector<Pair>& P, double fs, const char* label) {
  const int N = 64;
  // Runs of consecutive pairs (each pair's a is the previous pair's b).
  std::vector<std::vector<int>> runs;
  for (size_t i = 0; i < P.size(); i++) {
    if (i == 0 || P[i].a != P[i - 1].a + 1) runs.emplace_back();
    runs.back().push_back((int)i);
  }
  const int nb = N / 2;
  std::vector<double> Sgg[3], Svv[3];
  std::vector<std::complex<double>> Svg[3];
  for (int ax = 0; ax < 3; ax++) {
    Sgg[ax].assign(nb, 0);
    Svv[ax].assign(nb, 0);
    Svg[ax].assign(nb, 0);
  }
  int segs = 0;
  for (const auto& r : runs)
    for (size_t s0 = 0; s0 + N <= r.size(); s0 += N / 2) {
      segs++;
      for (int ax = 0; ax < 3; ax++) {
        std::vector<double> g(N), v(N);
        double mg = 0, mv = 0;
        for (int i = 0; i < N; i++) {
          const Pair& p = P[r[s0 + i]];
          const double dt = p.tb - p.ta;
          g[i] = p.gyroCam[ax] / dt * kDeg;
          v[i] = p.vis[ax] / dt * kDeg;
          mg += g[i] / N;
          mv += v[i] / N;
        }
        for (int k = 1; k < nb; k++) {
          std::complex<double> G = 0, V = 0;
          for (int i = 0; i < N; i++) {
            const double w = 0.5 - 0.5 * std::cos(2 * CV_PI * i / N);
            const std::complex<double> e = std::polar(1.0, -2 * CV_PI * k * i / N);
            G += w * (g[i] - mg) * e;
            V += w * (v[i] - mv) * e;
          }
          Sgg[ax][k] += std::norm(G);
          Svv[ax][k] += std::norm(V);
          Svg[ax][k] += V * std::conj(G);
        }
      }
    }
  std::printf("  %s: transfer function image/gyro per camera axis (%d segments of %d frames)\n", label, segs, N);
  if (segs == 0) return;
  // gain: |H| of the coherent part; amp: sqrt(Svv / Sgg), how much the image moves at all in the
  // band relative to the gyro (a smoothed image has amp < 1; timing jitter or noise keeps amp >= gain).
  std::printf("    band Hz      | x (pitch): gain  amp  delay ms  coh | y (yaw): gain  amp  delay ms  coh | z (roll): gain  amp  delay ms  coh\n");
  const int edges[] = {1, 2, 4, 8, 16, 32};
  for (int b = 0; b + 1 < 6; b++) {
    const double f0 = edges[b] * fs / N, f1 = (edges[b + 1] - 1) * fs / N;
    std::printf("    %4.1f-%4.1f    ", f0, f1);
    for (int ax = 0; ax < 3; ax++) {
      double gg = 0, vv = 0, fm = 0;
      std::complex<double> vg = 0;
      for (int k = edges[b]; k < edges[b + 1]; k++) {
        gg += Sgg[ax][k];
        vv += Svv[ax][k];
        vg += Svg[ax][k];
        fm += k * fs / N * Sgg[ax][k];
      }
      fm /= std::max(gg, 1e-30);
      const std::complex<double> H = vg / std::max(gg, 1e-30);
      const double coh = std::norm(vg) / std::max(gg * vv, 1e-30);
      const double delayMs = -std::arg(H) / (2 * CV_PI * fm) * 1e3;
      std::printf("|        %5.2f %4.2f  %+7.1f  %4.2f ", std::abs(H), std::sqrt(vv / std::max(gg, 1e-30)), delayMs, coh);
    }
    std::printf("\n");
  }
}

// Residual of a time-shifted gyro, all axes, with the bias refitted: the delay that fits best.
void lagScan(const std::vector<Frame>& F, bool image, const GyroTrack& G, const cv::Matx33d& Rci, double td,
             const char* label) {
  double best = 0, bestR = 1e9, r0 = 0;
  std::vector<std::pair<double, double>> curve;
  for (int ms = -300; ms <= 200; ms += 2) {
    const std::vector<Pair> P = makePairs(F, image, G, Rci, td + ms * 1e-3, nullptr);
    if (P.size() < 50) continue;
    const double r = rmsAll(P);
    curve.push_back({(double)ms, r});
    if (ms == 0) r0 = r;
    if (r < bestR) {
      bestR = r;
      best = ms;
    }
  }
  std::printf("  %s: frame-to-frame residual RMS %.3f deg at the given td, %.3f deg at td %+.0f ms (best shift)\n",
              label, r0, bestR, best);
  std::printf("    residual vs extra shift (ms: deg):");
  for (const auto& c : curve)
    if ((int)c.first % 40 == 0) std::printf(" %+.0f:%.3f", c.first, c.second);
  std::printf("\n");
}

// OIS model on angles: image = gyro - k * HP_tau(gyro) per axis, fitted by least squares on the
// per-frame increments (k for each tau on a grid). Returns the fraction of the residual variance
// it explains.
void oisFit(const std::vector<Pair>& P, const char* label) {
  std::printf("  %s: fit image = gyro - k * highpass_tau(gyro) per axis (k = 1: the lens undoes all fast rotation)\n",
              label);
  for (int ax = 0; ax < 3; ax++) {
    double bestTau = 0, bestK = 0, bestRes = 1e300, res0 = 0;
    for (double tau : {0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 4.0}) {
      // Per run: hp[n] = a (hp[n-1] + d[n]) with d the gyro increment; c[n] = hp[n] - hp[n-1].
      std::vector<double> c(P.size()), e(P.size());
      double hp = 0;
      for (size_t i = 0; i < P.size(); i++) {
        if (i == 0 || P[i].a != P[i - 1].a + 1) hp = 0;
        const double dt = P[i].tb - P[i].ta, a = tau / (tau + dt);
        const double prev = hp;
        hp = a * (hp + P[i].gyroCam[ax]);
        c[i] = hp - prev;
        e[i] = P[i].vis[ax] - P[i].gyroCam[ax];
      }
      // e = -k c
      double num = 0, den = 0, r0 = 0;
      for (size_t i = 0; i < P.size(); i++) {
        num += -e[i] * c[i];
        den += c[i] * c[i];
        r0 += e[i] * e[i];
      }
      const double k = den > 0 ? num / den : 0;
      double r = 0;
      for (size_t i = 0; i < P.size(); i++) r += std::pow(e[i] + k * c[i], 2);
      res0 = r0;
      if (r < bestRes) {
        bestRes = r;
        bestTau = tau;
        bestK = k;
      }
    }
    std::printf("    axis %c: k %.2f, tau %.2f s, residual RMS %.3f -> %.3f deg/frame (%.0f%% of the variance)\n",
                "xyz"[ax], bestK, bestTau, std::sqrt(res0 / P.size()) * kDeg, std::sqrt(bestRes / P.size()) * kDeg,
                100 * (1 - bestRes / std::max(res0, 1e-300)));
  }
}

// Residual over windows of w frames (about a keyframe interval): what the keyframe check sees.
void windowed(const std::vector<Frame>& F, const GyroTrack& G, const cv::Matx33d& Rci, double td,
              const cv::Vec3d& bias, int w) {
  std::vector<double> e, mag;
  for (size_t k = 0; k + w < F.size(); k += w) {
    const Frame &A = F[k], &B = F[k + w];
    if (!A.pnp || !B.pnp || B.t - A.t > 1.5 * w / 30.0 + 0.1) continue;
    cv::Vec3d rb;
    if (!G.rotvec(A.t + td, B.t + td, &rb)) continue;
    rb -= bias * (B.t - A.t);
    const cv::Matx33d Rv = A.pose.R * B.pose.R.t(), Rg = Rci * synth::expSO3(rb) * Rci.t();
    e.push_back(synth::angleDeg(Rv.t() * Rg));
    mag.push_back(cv::norm(rb) * kDeg);
  }
  if (e.empty()) return;
  std::printf("  pnp over %d-frame windows: %zu windows of median %.2f deg rotation; error median %.3f p90 %.3f deg\n", w,
              e.size(), eval::pct(mag, 0.5), eval::pct(e, 0.5), eval::pct(e, 0.9));
}


// Absolute orientation: the camera orientation from the visual poses against the one from the
// integrated gyro (bias removed), aligned over a sliding +-2 s window (which absorbs map drift and
// any residual bias). What is left, e(t) in camera axes, is how far the image's orientation is
// from the body's at each instant: a stabiliser's correction (bounded, = -highpass(rotation)), a
// timestamp error (= -delay x rate) or visual noise (white). Undifferenced, so far less noisy than
// the frame-to-frame comparison. Writes a plot if `plot` is given.
void absoluteCheck(const std::vector<Frame>& F, const std::vector<ImuSample>& gyro, const cv::Matx33d& Rci,
                   double td, const cv::Vec3d& bias, const std::string& plot) {
  const GyroTrack G(gyro, bias);
  struct S {
    double t;
    cv::Matx33d Rv, Rg;  // camera-to-world: visual, gyro
    cv::Vec3d e, theta, rate;
  };
  std::vector<S> v;
  for (size_t k = 0; k < F.size(); k++) {
    if (!F[k].pnp) continue;
    cv::Matx33d Q;
    if (!G.at(F[k].t + td, &Q)) continue;
    v.push_back({F[k].t, F[k].pose.R.t(), Q * Rci.t(), cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0)});
  }
  if (v.size() < 100) return;
  // Gyro camera angle per axis (small-angle accumulation of the frame-to-frame rotations in
  // camera axes) and rate.
  for (size_t i = 1; i < v.size(); i++) {
    const cv::Vec3d d = synth::logSO3(v[i - 1].Rg.t() * v[i].Rg);
    const double dt = v[i].t - v[i - 1].t;
    v[i].theta = v[i - 1].theta + d;
    v[i].rate = d * (1 / dt);
  }
  const double W = 2.0;
  std::vector<cv::Vec3d> e(v.size());
  for (size_t i = 0; i < v.size(); i++) {
    cv::Matx33d M = cv::Matx33d::zeros();
    for (size_t j = 0; j < v.size(); j++)
      if (std::abs(v[j].t - v[i].t) <= W) M += v[j].Rv * v[j].Rg.t();
    cv::Mat w, u, vt;
    cv::SVD::compute(cv::Mat(M), w, u, vt);
    const cv::Matx33d U(u.ptr<double>()), Vt(vt.ptr<double>());
    cv::Matx33d D = cv::Matx33d::eye();
    if (cv::determinant(U) * cv::determinant(Vt) < 0) D(2, 2) = -1;
    const cv::Matx33d A = U * D * Vt;  // gyro world -> visual world, locally
    // Visual camera relative to the gyro camera, in camera axes.
    v[i].e = synth::logSO3(v[i].Rg.t() * A.t() * v[i].Rv) * kDeg;
  }
  auto detrend = [&](std::vector<double> x) {
    std::vector<double> y(x.size());
    for (size_t i = 0; i < x.size(); i++) {
      double s = 0;
      int n = 0;
      for (size_t j = 0; j < x.size(); j++)
        if (std::abs(v[j].t - v[i].t) <= W) {
          s += x[j];
          n++;
        }
      y[i] = x[i] - s / n;
    }
    return y;
  };
  std::printf("\n== absolute orientation, visual camera relative to gyro camera (+-%.0f s alignment), camera axes\n", W);
  std::vector<std::vector<double>> model(3);
  for (int ax = 0; ax < 3; ax++) {
    std::vector<double> ex, th, rt;
    for (const S& s : v) {
      ex.push_back(s.e[ax]);
      th.push_back(s.theta[ax] * kDeg);
      rt.push_back(s.rate[ax] * kDeg);
    }
    double e2 = 0, emax = 0;
    for (double x : ex) {
      e2 += x * x;
      emax = std::max(emax, std::abs(x));
    }
    const double erms = std::sqrt(e2 / ex.size());
    // e = k * hp_tau(theta) + c * rate: two-regressor least squares per tau. A stabiliser that
    // smooths the orientation with a first-order filter gives k = -1, c = 0; a delay d gives
    // k = 0, c = -d.
    double best = 1e300, bk = 0, bc = 0, btau = 0;
    std::vector<double> bfit;
    const std::vector<double> rtd = detrend(rt);
    double kd = 0, rd = 1e300;
    {
      double num = 0, den = 0;
      for (size_t i = 0; i < ex.size(); i++) {
        num += ex[i] * rtd[i];
        den += rtd[i] * rtd[i];
      }
      kd = num / den;
      rd = 0;
      for (size_t i = 0; i < ex.size(); i++) rd += std::pow(ex[i] - kd * rtd[i], 2);
    }
    for (double tau : {0.03, 0.05, 0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.4, 0.6, 1.0}) {
      std::vector<double> hp(ex.size());
      double lp = th[0];
      for (size_t i = 0; i < ex.size(); i++) {
        const double dt = i ? v[i].t - v[i - 1].t : 0;
        if (dt > 0.2) lp = th[i];
        lp += (th[i] - lp) * (dt / (tau + dt));
        hp[i] = th[i] - lp;
      }
      hp = detrend(hp);
      double a11 = 0, a12 = 0, a22 = 0, b1 = 0, b2 = 0;
      for (size_t i = 0; i < ex.size(); i++) {
        a11 += hp[i] * hp[i];
        a12 += hp[i] * rtd[i];
        a22 += rtd[i] * rtd[i];
        b1 += hp[i] * ex[i];
        b2 += rtd[i] * ex[i];
      }
      const double det = a11 * a22 - a12 * a12;
      if (std::abs(det) < 1e-30) continue;
      const double k = (b1 * a22 - b2 * a12) / det, c = (a11 * b2 - a12 * b1) / det;
      double r = 0;
      std::vector<double> fit(ex.size());
      for (size_t i = 0; i < ex.size(); i++) {
        fit[i] = k * hp[i] + c * rtd[i];
        r += std::pow(ex[i] - fit[i], 2);
      }
      if (r < best) {
        best = r;
        bk = k;
        bc = c;
        btau = tau;
        bfit = fit;
      }
    }
    model[ax] = bfit;
    std::printf("  axis %c: |e| RMS %.3f deg, max %.2f; pure delay fits %+.0f ms explaining %.0f%%; stabiliser model "
                "e = %.2f * highpass_%.2fs(angle) %+.0f ms x rate explains %.0f%% (residual %.3f deg)\n",
                "xyz"[ax], erms, emax, -kd * 1e3, 100 * (1 - rd / e2), bk, btau, -bc * 1e3, 100 * (1 - best / e2),
                std::sqrt(best / ex.size()));
  }
  if (plot.empty()) return;
  // Three panels (x, y, z): e (white), model (red), scaled gyro rate (grey).
  const int Wd = 1400, Hp = 220;
  cv::Mat img(3 * Hp, Wd, CV_8UC3, cv::Scalar(20, 20, 20));
  const double tA = v.front().t, tB = v.back().t;
  double ymax = 0.5;
  for (const S& s : v)
    for (int ax = 0; ax < 3; ax++) ymax = std::max(ymax, std::abs(s.e[ax]));
  for (int ax = 0; ax < 3; ax++) {
    const int y0 = ax * Hp + Hp / 2;
    cv::line(img, {0, y0}, {Wd, y0}, cv::Scalar(70, 70, 70));
    auto X = [&](double t) { return (int)((t - tA) / (tB - tA) * (Wd - 1)); };
    auto Y = [&](double val) { return (int)(y0 - val / ymax * (Hp / 2 - 6)); };
    for (size_t i = 1; i < v.size(); i++) {
      if (v[i].t - v[i - 1].t > 0.2) continue;
      cv::line(img, {X(v[i - 1].t), Y(v[i - 1].rate[ax] * kDeg * 0.02)}, {X(v[i].t), Y(v[i].rate[ax] * kDeg * 0.02)},
               cv::Scalar(110, 110, 110));
      if (!model[ax].empty())
        cv::line(img, {X(v[i - 1].t), Y(model[ax][i - 1])}, {X(v[i].t), Y(model[ax][i])}, cv::Scalar(60, 60, 255), 2);
      cv::line(img, {X(v[i - 1].t), Y(v[i - 1].e[ax])}, {X(v[i].t), Y(v[i].e[ax])}, cv::Scalar(255, 255, 255));
    }
    char buf[160];
    std::snprintf(buf, sizeof buf, "axis %c: visual minus gyro orientation (white), model (red), gyro rate x0.02 (grey); +-%.1f deg",
                  "xyz"[ax], ymax);
    cv::putText(img, buf, {8, ax * Hp + 16}, cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(200, 200, 200), 1);
  }
  cv::imwrite(plot, img);
  std::printf("  wrote %s\n", plot.c_str());
}


// Offline initialiser experiment (EuRoC): viInitialize on keyframes taken from the ground truth
// (poses scaled by 0.08, as the visual map would be) every `step` frames over windows of `n`,
// to separate what the inertial model does with perfect vision from what the visual poses add.
// `rotNoiseDeg` / `posNoise` (fraction of the median keyframe step) perturb the poses.
void initExperiment(const Sequence& q, int step, int n, double rotNoiseDeg, double posNoise) {
  sfm::ImuBuffer buf;
  for (const ImuSample& s : q.imu.gyro) buf.addGyro(s.t, s.v);
  for (const ImuSample& s : q.imu.accel) buf.addAccel(s.t, s.v);
  sfm::ImuConfig cfg = q.noise;
  cfg.R_cam_imu = q.R_cam_imu;
  cfg.p_cam_imu = q.p_cam_imu;
  cv::RNG rng(7);
  std::printf("init experiment: keyframes every %d frames, %d per window, rotation noise %.2f deg, position noise %.2f "
              "of a step\n", step, n, rotNoiseDeg, posNoise);
  for (size_t k0 = 0; k0 + step * n < q.frameT.size(); k0 += step * n / 2) {
    std::vector<sfm::TimedPose> kp;
    std::vector<sfm::ImuPreintegration> pre;
    bool ok = true;
    for (int i = 0; i < n && ok; i++) {
      const size_t k = k0 + i * step;
      if (!q.hasTruth[k]) ok = false;
      sfm::Pose P = q.truth[k];
      P.t *= 0.08;
      kp.push_back({q.frameT[k], P});
    }
    if (!ok) continue;
    double stepLen = 0;
    {
      std::vector<double> d;
      for (int i = 1; i < n; i++) d.push_back(cv::norm(kp[i].pose.center() - kp[i - 1].pose.center()));
      stepLen = eval::pct(d, 0.5);
    }
    for (int i = 0; i < n; i++) {
      sfm::Pose& P = kp[i].pose;
      const cv::Vec3d c = P.center() + stepLen * posNoise * cv::Vec3d(rng.gaussian(1), rng.gaussian(1), rng.gaussian(1));
      P.R = synth::expSO3(rotNoiseDeg / kDeg * cv::Vec3d(rng.gaussian(1), rng.gaussian(1), rng.gaussian(1))) * P.R;
      P.t = -(P.R * c);
    }
    for (int i = 0; i + 1 < n && ok; i++) {
      sfm::ImuPreintegration p;
      const double a = kp[i].t + q.td, b = kp[i + 1].t + q.td;
      ok = p.integrate(buf.samples(a, b), a, b, cfg, cv::Vec3d(0, 0, 0), cv::Vec3d(0, 0, 0));
      pre.push_back(p);
    }
    if (!ok) continue;
    sfm::ViInitOptions o;
    o.visualPosSigma = 3e-4 * 2.5;
    o.visualRotSigma = 5e-4;
    const sfm::ViInitResult r = sfm::viInitialize(kp, pre, cfg, o);
    const double gErr = std::acos(std::min(1.0, -r.gravity[2] / cv::norm(r.gravity))) * kDeg;
    std::printf("  t %6.1f-%6.1f: scale err %+.2f%% (sigma %.2f%%), gravity err %.2f deg (sigma %.2f), chi2 %.2f, ba (%.3f %.3f "
                "%.3f) sigma %.3f, bg (%.4f %.4f %.4f) %s\n",
                kp.front().t - q.frameT.front(), kp.back().t - q.frameT.front(), 100 * (r.scale * 0.08 - 1),
                100 * r.scaleSigma, gErr, r.gravitySigmaDeg, r.chi2PerDof, r.ba[0], r.ba[1], r.ba[2], r.accelBiasSigma,
                r.bg[0], r.bg[1], r.bg[2], r.trusted ? "trusted" : r.reason.c_str());
  }
}

}  // namespace

int runViCheck(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: sfm_host vicheck DIR [--euroc] [--td S] [--start S] [--duration S] [--csv FILE]\n");
    return 2;
  }
  bool euroc = false, tdSet = false, initExp = false;
  int expStep = 7, expN = 30;
  double expRot = 0, expPos = 0;
  double td = 0, start = 0, duration = 1e9;
  std::string csv, plot;
  for (int i = 3; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&] { return i + 1 < argc ? argv[++i] : (char*)""; };
    if (a == "--euroc") euroc = true;
    else if (a == "--td") {
      tdSet = true;
      td = std::atof(next());
    } else if (a == "--start") start = std::atof(next());
    else if (a == "--duration") duration = std::atof(next());
    else if (a == "--csv") csv = next();
    else if (a == "--plot") plot = next();
    else if (a == "--init-exp") {
      initExp = true;
      expStep = std::atoi(next());
      expN = std::atoi(next());
      expRot = std::atof(next());
      expPos = std::atof(next());
    }
    else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }
  Sequence q;
  if (!(euroc ? loadEuroc(argv[2], false, q) : loadPhone(argv[2], q))) return 1;
  if (tdSet) q.td = td;
  if (q.imu.gyro.empty()) {
    std::fprintf(stderr, "no gyro data\n");
    return 1;
  }
  if (initExp) {
    if (q.hasTruth.empty()) {
      std::fprintf(stderr, "--init-exp needs ground truth\n");
      return 1;
    }
    initExperiment(q, expStep, expN, expRot, expPos);
    return 0;
  }
  std::vector<int> idx;
  for (size_t k = 0; k < q.frameT.size(); k++) {
    const double rel = q.frameT[k] - q.frameT.front();
    if (rel >= start && rel <= start + duration) idx.push_back((int)k);
  }
  const cv::Matx33d Rci = q.R_cam_imu;
  const double f = 0.5 * (q.K.fx + q.K.fy);
  std::printf("vicheck %s: %zu frames, td %.1f ms, f %.1f px\n", q.name.c_str(), idx.size(), 1e3 * q.td, f);

  // Visual-only scanner run (no IMU: nothing inertial leaks into the visual poses) plus the
  // map-free image rotation and frame statistics.
  sfm::Config cfg;
  cfg.dense = false;
  sfm::Scanner sc(q.K, q.size, cfg);
  std::vector<Frame> F;
  cv::Mat prevGray;
  const cv::Matx33d Kinv = q.K.K().inv();
  int lostRuns = 0;
  bool wasTracking = false;
  for (int k : idx) {
    const cv::Mat bgr = q.load(k);
    sfm::FrameInput in;
    cv::cvtColor(bgr, in.gray, cv::COLOR_BGR2GRAY);
    in.timestamp = q.frameT[k];
    sc.processFrame(in);
    const sfm::FramePose fp = sc.framePose();
    Frame fr;
    fr.t = q.frameT[k];
    fr.pnp = fp.source == sfm::PoseSource::Vision;
    fr.pose = fp.pose;
    if (wasTracking && !fr.pnp) lostRuns++;
    wasTracking = fr.pnp;
    fr.brightness = cv::mean(in.gray)[0];
    {
      cv::Mat small, lap;
      cv::resize(in.gray, small, cv::Size(), 0.5, 0.5, cv::INTER_AREA);
      cv::Laplacian(small, lap, CV_32F);
      cv::Scalar m, s;
      cv::meanStdDev(lap, m, s);
      fr.sharpness = s[0] * s[0];
    }
    if (!prevGray.empty() && !F.empty() && fr.t - F.back().t < 0.1) {
      std::vector<cv::Point2f> p0, p1, pb;
      cv::goodFeaturesToTrack(prevGray, p0, 600, 0.005, 12);
      if (p0.size() >= 30) {
        std::vector<uchar> st, st2;
        std::vector<float> err;
        cv::calcOpticalFlowPyrLK(prevGray, in.gray, p0, p1, st, err, cv::Size(21, 21), 3);
        cv::calcOpticalFlowPyrLK(in.gray, prevGray, p1, pb, st2, err, cv::Size(21, 21), 3);
        std::vector<cv::Vec3d> bA, bB;
        std::vector<cv::Point2f> qa, qb;
        for (size_t i = 0; i < p0.size(); i++) {
          if (!st[i] || !st2[i] || cv::norm(pb[i] - p0[i]) > 0.7) continue;
          cv::Vec3d a = Kinv * cv::Vec3d(p0[i].x, p0[i].y, 1), b = Kinv * cv::Vec3d(p1[i].x, p1[i].y, 1);
          bA.push_back(a * (1 / cv::norm(a)));
          bB.push_back(b * (1 / cv::norm(b)));
          qa.push_back(p0[i]);
          qb.push_back(p1[i]);
        }
        double rms = 0;
        int used = 0;
        if (kabsch(bA, bB, &fr.Rimg, &rms, &used)) {
          fr.image = true;
          fr.imgRmsPx = rms * f;
          fr.imgPts = used;
        }
        fr.qa = qa;
        fr.qb = qb;
        if (qa.size() >= 30) {
          // Similarity from the earlier frame to this one after removing the rotation: a field of
          // view change scales the image about the principal point.
          const cv::Mat S = cv::estimateAffinePartial2D(qa, qb, cv::noArray(), cv::RANSAC, 1.0);
          if (!S.empty()) fr.simScale = std::sqrt(std::pow(S.at<double>(0, 0), 2) + std::pow(S.at<double>(1, 0), 2));
        }
      }
    }
    prevGray = in.gray;
    F.push_back(fr);
  }
  int npnp = 0;
  for (const Frame& fr : F) npnp += fr.pnp;
  std::printf("visual poses for %d of %zu frames (%d separate losses of tracking)\n", npnp, F.size(), lostRuns);

  const GyroTrack G(q.imu.gyro);
  std::vector<double> dts;
  for (size_t k = 1; k < F.size(); k++) dts.push_back(F[k].t - F[k - 1].t);
  const double fs = 1 / eval::pct(dts, 0.5);

  for (int src = 0; src < 2; src++) {
    const bool image = src == 1;
    const char* label = image ? "image" : "pnp";
    cv::Vec3d bias;
    const std::vector<Pair> P = makePairs(F, image, G, Rci, q.td, &bias);
    std::printf("\n== %s rotation vs gyro: %zu frame pairs; gyro bias fitted (%.4f %.4f %.4f) rad/s\n", label, P.size(),
                bias[0], bias[1], bias[2]);
    if (P.size() < 50) continue;
    std::printf("  per-frame RMS (deg), camera axes x y z: gyro %.3f %.3f %.3f, residual %.3f %.3f %.3f\n",
                rmsAxis(P, 0, false), rmsAxis(P, 1, false), rmsAxis(P, 2, false), rmsAxis(P, 0, true),
                rmsAxis(P, 1, true), rmsAxis(P, 2, true));
    {
      // Least-squares gain per axis (image = g * gyro): a focal length error scales x and y.
      double num[3] = {0, 0, 0}, den[3] = {0, 0, 0};
      for (const Pair& p : P)
        for (int ax = 0; ax < 3; ax++) {
          num[ax] += p.vis[ax] * p.gyroCam[ax];
          den[ax] += p.gyroCam[ax] * p.gyroCam[ax];
        }
      std::printf("  least-squares gain per axis: x %.3f y %.3f z %.3f\n", num[0] / den[0], num[1] / den[1],
                  num[2] / den[2]);
      // Total rotation, summed per axis, image over gyro.
      double sv[3] = {0, 0, 0}, sg[3] = {0, 0, 0};
      for (const Pair& p : P)
        for (int ax = 0; ax < 3; ax++) {
          sv[ax] += std::abs(p.vis[ax]);
          sg[ax] += std::abs(p.gyroCam[ax]);
        }
      std::printf("  summed |rotation| image/gyro: x %.3f y %.3f z %.3f\n", sv[0] / sg[0], sv[1] / sg[1], sv[2] / sg[2]);
    }
    if (image) {
      // Gain against image radius, with the gyro as the reference. Each correspondence's flow
      // from pitch and yaw (roll's own flow removed from both sides; it does not depend on the
      // focal length) is compared with what the gyro's rotation predicts through K: a focal
      // length f_true = f (1 + e) shows as gain 1 + e at the centre, residual radial distortion
      // as a gain that changes with radius. Only fast turns (pitch/yaw over 1 deg per frame), so
      // that the flow from translation (unknown depth) is a small part; it still biases the
      // gain if it correlates with the rotation, as when circling an object (gain below 1).
      const int nb = 6;
      double num[nb] = {}, den[nb] = {};
      int cnt[nb] = {}, pairs = 0;
      const cv::Point2d c0(q.K.cx, q.K.cy);
      for (const Pair& p : P) {
        if (std::hypot(p.gyroCam[0], p.gyroCam[1]) < 1.0 / kDeg) continue;
        const Frame& B = F[p.a + 1];
        if (B.qa.empty()) continue;
        pairs++;
        const cv::Matx33d R = synth::expSO3(p.gyroCam), Rz = synth::expSO3(cv::Vec3d(0, 0, p.gyroCam[2]));
        auto proj = [&](const cv::Vec3d& X) { return cv::Point2d(q.K.fx * X[0] / X[2] + q.K.cx, q.K.fy * X[1] / X[2] + q.K.cy); };
        for (size_t i = 0; i < B.qa.size(); i++) {
          const cv::Vec3d xb = Kinv * cv::Vec3d(B.qb[i].x, B.qb[i].y, 1);
          const cv::Point2d pa = proj(R * xb), pz = proj(Rz * xb);
          const cv::Point2d dp = pa - pz, dobs = cv::Point2d(B.qa[i]) - pz;
          const double r = cv::norm(cv::Point2d(B.qb[i]) - c0) / q.K.fx;
          const int bin = std::min(nb - 1, (int)(r / 0.15));
          num[bin] += dobs.dot(dp);
          den[bin] += dp.dot(dp);
          cnt[bin]++;
        }
      }
      std::printf("  flow gain against image radius (r = distance from the principal point / fx; %d fast pairs):\n   ", pairs);
      for (int b = 0; b < nb; b++)
        if (cnt[b] > 50)
          std::printf(" r %.2f-%s: %.3f (%d)", 0.15 * b, b == nb - 1 ? "" : cv::format("%.2f", 0.15 * (b + 1)).c_str(),
                      num[b] / den[b], cnt[b]);
      std::printf("\n");
    }
    lagScan(F, image, G, Rci, q.td, label);
    spectral(P, fs, label);
    oisFit(P, label);
    if (!image) {
      windowed(F, G, Rci, q.td, bias, 10);
      // Where the residual is: by sharpness, by gyro rate, over time.
      std::vector<double> sh, rate;
      for (const Pair& p : P) {
        sh.push_back(F[p.a + 1].sharpness);
        rate.push_back(cv::norm(p.gyroCam) / (p.tb - p.ta) * kDeg);
      }
      auto byTercile = [&](const std::vector<double>& key, const char* name) {
        const double a = eval::pct(key, 1.0 / 3), b = eval::pct(key, 2.0 / 3);
        double s[3] = {0, 0, 0};
        int n[3] = {0, 0, 0};
        for (size_t i = 0; i < P.size(); i++) {
          const int t = key[i] < a ? 0 : key[i] < b ? 1 : 2;
          const cv::Vec3d e = P[i].vis - P[i].gyroCam;
          s[t] += e[0] * e[0] + e[1] * e[1];
          n[t]++;
        }
        std::printf("  x/y residual RMS by %s tercile (<%.0f, <%.0f, rest): %.3f %.3f %.3f deg\n", name, a, b,
                    std::sqrt(s[0] / std::max(1, n[0])) * kDeg, std::sqrt(s[1] / std::max(1, n[1])) * kDeg,
                    std::sqrt(s[2] / std::max(1, n[2])) * kDeg);
      };
      byTercile(sh, "sharpness");
      byTercile(rate, "gyro rate deg/s");
      std::printf("  residual RMS (x y z) per 4 s of the scan:");
      const double t0 = F.front().t;
      for (double w = 0; w < F.back().t - t0; w += 4) {
        std::vector<Pair> sub;
        for (const Pair& p : P)
          if (p.ta - t0 >= w && p.ta - t0 < w + 4) sub.push_back(p);
        if (sub.size() < 10) continue;
        std::printf(" [%.0fs %.2f %.2f %.2f]", w, rmsAxis(sub, 0, true), rmsAxis(sub, 1, true), rmsAxis(sub, 2, true));
      }
      std::printf("\n");
    }
  }

  {
    cv::Vec3d bias;
    makePairs(F, false, G, Rci, q.td, &bias);
    absoluteCheck(F, q.imu.gyro, Rci, q.td, bias, plot);
  }

  // Frame statistics.
  {
    std::vector<double> sh, br, sc2, rpx;
    int jumps = 0;
    for (const Frame& fr : F) {
      sh.push_back(fr.sharpness);
      br.push_back(fr.brightness);
      if (fr.image) rpx.push_back(fr.imgRmsPx);
      if (fr.simScale != 1) sc2.push_back(fr.simScale);
      jumps += std::abs(fr.simScale - 1) > 0.02;
    }
    std::printf("\n== frames: sharpness (Laplacian variance at half size) p10 %.0f median %.0f p90 %.0f; brightness p10 %.0f "
                "median %.0f p90 %.0f\n",
                eval::pct(sh, 0.1), eval::pct(sh, 0.5), eval::pct(sh, 0.9), eval::pct(br, 0.1), eval::pct(br, 0.5),
                eval::pct(br, 0.9));
    if (!rpx.empty())
      std::printf("  rotation-only fit to frame-to-frame flow: residual median %.2f px (p90 %.2f)\n", eval::pct(rpx, 0.5),
                  eval::pct(rpx, 0.9));
    if (!sc2.empty()) {
      double cum = 1;
      for (double s : sc2) cum *= s;
      std::printf("  frame-to-frame image scale: p1 %.4f p50 %.4f p99 %.4f, %d frames beyond 2%%, product over the scan %.3f\n",
                  eval::pct(sc2, 0.01), eval::pct(sc2, 0.5), eval::pct(sc2, 0.99), jumps, cum);
    }
  }

  // Gravity: the accelerometer (low-passed) against gravity.csv, and the visual orientation's
  // view of gravity over time (a constant world gravity seen through each frame's rotation).
  {
    const std::vector<ImuSample>& A = q.imu.accel;
    auto accelMean = [&](double t, double half, cv::Vec3d* m) {
      auto lo = std::lower_bound(A.begin(), A.end(), t - half, [](const ImuSample& s, double x) { return s.t < x; });
      cv::Vec3d s(0, 0, 0);
      int n = 0;
      for (auto it = lo; it != A.end() && it->t <= t + half; ++it, ++n) s += it->v;
      if (n < 10) return false;
      *m = s * (1.0 / n);
      return true;
    };
    std::vector<double> dAG, dVis;
    std::vector<cv::Vec3d> gw;
    std::vector<double> gwT;
    for (const Frame& fr : F) {
      cv::Vec3d am, gr;
      const double ti = fr.t + q.td;
      const bool haveA = accelMean(ti, 0.5, &am);
      const bool haveG = q.gravity.size() > 4 && synth::interpolate(q.gravity, ti, gr);
      if (haveA && haveG) dAG.push_back(std::acos(std::min(1.0, am.dot(gr) / (cv::norm(am) * cv::norm(gr)))) * kDeg);
      const cv::Vec3d up = haveG ? gr : haveA ? am : cv::Vec3d(0, 0, 0);
      if (fr.pnp && cv::norm(up) > 0) {
        const cv::Vec3d upCam = Rci * (up * (1 / cv::norm(up)));
        gw.push_back(fr.pose.R.t() * upCam);  // up in the visual world frame
        gwT.push_back(fr.t);
      }
    }
    if (!dAG.empty())
      std::printf("\n== gravity: accelerometer (1 s mean) vs gravity.csv: median %.2f deg, p90 %.2f\n", eval::pct(dAG, 0.5),
                  eval::pct(dAG, 0.9));
    if (gw.size() > 30) {
      cv::Vec3d m(0, 0, 0);
      for (const cv::Vec3d& g : gw) m += g;
      m *= 1.0 / cv::norm(m);
      std::vector<double> d;
      for (const cv::Vec3d& g : gw) d.push_back(std::acos(std::min(1.0, g.dot(m))) * kDeg);
      std::printf("  up seen through the visual orientation (%s), per frame from the mean: median %.2f deg, p90 %.2f, "
                  "max %.2f\n",
                  q.gravity.empty() ? "accel" : "gravity.csv", eval::pct(d, 0.5), eval::pct(d, 0.9), eval::pct(d, 1.0));
      std::printf("    over time (deg from the mean, 2 s bins):");
      const double t0 = gwT.front();
      for (double w = 0; w < gwT.back() - t0; w += 2) {
        std::vector<double> sub;
        for (size_t i = 0; i < gw.size(); i++)
          if (gwT[i] - t0 >= w && gwT[i] - t0 < w + 2) sub.push_back(d[i]);
        if (!sub.empty()) std::printf(" %.2f", eval::pct(sub, 0.5));
      }
      std::printf("\n");
    }
  }

  if (!csv.empty()) {
    std::ofstream o(csv);
    o << "t,pnp,brightness,sharpness,image,img_rms_px,img_pts,sim_scale,vis_x,vis_y,vis_z,gyro_x,gyro_y,gyro_z\n";
    cv::Vec3d bias;
    const std::vector<Pair> P = makePairs(F, false, G, Rci, q.td, &bias);
    size_t j = 0;
    for (size_t k = 0; k < F.size(); k++) {
      const Frame& fr = F[k];
      while (j < P.size() && P[j].a + 1 < (int)k) j++;
      const bool have = j < P.size() && P[j].a + 1 == (int)k;
      char buf[512];
      std::snprintf(buf, sizeof buf, "%.6f,%d,%.1f,%.1f,%d,%.3f,%d,%.5f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n", fr.t, fr.pnp,
                    fr.brightness, fr.sharpness, fr.image, fr.imgRmsPx, fr.imgPts, fr.simScale,
                    have ? P[j].vis[0] * kDeg : NAN, have ? P[j].vis[1] * kDeg : NAN, have ? P[j].vis[2] * kDeg : NAN,
                    have ? P[j].gyroCam[0] * kDeg : NAN, have ? P[j].gyroCam[1] * kDeg : NAN,
                    have ? P[j].gyroCam[2] * kDeg : NAN);
      o << buf;
    }
    std::printf("wrote %s\n", csv.c_str());
  }
  return 0;
}
