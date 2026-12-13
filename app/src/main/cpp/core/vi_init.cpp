#include "vi_init.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "vi_factors.hpp"

namespace sfm {
namespace {

using namespace vi;
using imu_math::toCv;
using imu_math::toE;

const double kRadToDeg = 57.29577951308232;

// Visual keyframe geometry in the (up-to-scale) visual world: body orientation R_wb, camera
// centre c and lever arm l = R_wc * p_cb, so that the metric body position is s * c + l.
struct KfGeom {
  Mat3 R;
  Vec3 c, l;
  Mat3 Rwc = Mat3::Identity();  // camera orientation (l = Rwc * p_cb)
  double t = 0;  // seconds from the middle of the window
};

// Weight of a preintegration residual: IMU noise plus the visual pose noise of both keyframes
// on the rotation and position rows (the velocity rows involve no visual quantity).
Mat9 residualInfo(const ImuPreintegration& pre, const ViInitOptions& opt) {
  Mat9 C = toE(pre.cov());
  C.block<3, 3>(0, 0) += Mat3::Identity() * (2 * opt.visualRotSigma * opt.visualRotSigma);
  C.block<3, 3>(6, 6) += Mat3::Identity() * (2 * opt.visualPosSigma * opt.visualPosSigma);
  const Mat9 W = C.ldlt().solve(Mat9::Identity());
  return 0.5 * (W + W.transpose());
}

// Stage 1: gyro bias from relative rotations (Gauss-Newton on the rotation rows of the IMU
// factor; positions and velocities do not enter those rows).
Vec3 estimateGyroBias(const std::vector<KfGeom>& G, const std::vector<ImuPreintegration>& pre,
                      const ViInitOptions& opt, const Vec3& bg0) {
  Vec3 bg = bg0;
  for (int it = 0; it < 5; it++) {
    Mat3 H = Mat3::Identity() / (opt.gyroBiasPriorSigma * opt.gyroBiasPriorSigma);
    Vec3 b = H * bg;
    for (size_t k = 0; k < pre.size(); k++) {
      NavState si, sj;
      si.R = G[k].R;
      sj.R = G[k + 1].R;
      si.bg = bg;
      si.ba = toE(pre[k].linBa());
      Vec9 r;
      Mat9x15 Ji;
      imuFactor(pre[k], si, sj, Vec3::Zero(), &r, &Ji, nullptr, nullptr);
      Mat3 C = toE(pre[k].cov()).block<3, 3>(0, 0) +
               Mat3::Identity() * (2 * opt.visualRotSigma * opt.visualRotSigma);
      const Mat3 W = C.inverse();
      const Mat3 J = Ji.block<3, 3>(0, 9);
      H += J.transpose() * W * J;
      b += J.transpose() * W * r.head<3>();
    }
    const Vec3 d = -H.ldlt().solve(b);
    bg += d;
    if (d.norm() < 1e-9) break;
  }
  return bg;
}

// Stage 1 (default): the keyframes' body orientations from the gyro, not from vision. The gyro
// chain R_k = A * prod_{j<k} dR_j(bg) is fitted to the visual orientations: one rotation A
// (where the chain sits in the visual world) and the gyro bias bg, by robust Gauss-Newton on
// r_k = Log(R_k^T Rvis_k). Why: real cameras deliver images whose orientation is not the body's
// to the precision the alignment needs. A phone stream can be stabilised (the image orientation
// is a smoothed copy of the body's, up to degrees off for a fraction of a second), a rolling
// shutter skews it, a poorly conditioned PnP tilts it; and in stages 2-3 every keyframe
// orientation rotates gravity into the accelerometer's frame, so 1 degree of orientation error is
// 0.17 m/s^2 of fake acceleration, far more than hand motion provides. The gyro is exact to
// ~0.01 degree over seconds once its bias is known, and the bias comes out of the same fit: the
// visual orientation errors are bounded (they do not accumulate) so the long spans between the
// first and last keyframes pin the bias where per-pair differences cannot. With a good camera
// (synthetic, EuRoC) the visual and chained orientations agree to a few hundredths of a degree
// and the result is the same either way. Returns the RMS visual-vs-chain disagreement (rad)
// and sets *bg and *relRms, the RMS disagreement of the rotation between consecutive keyframes
// (rad): that one does not grow with the span (visual drift, bias walk) and separates a camera
// that turns with the body (EuRoC 0.03 degree, the Pixel unstabilised 0.05-0.2) from a
// stabilised stream (1.2-1.9).
double chainOrientations(std::vector<KfGeom>& G, std::vector<ImuPreintegration>& pre, const ViInitOptions& opt,
                         const Mat3& R_cb, const Vec3& p_cb, Vec3* bg, double* relRms) {
  const int N = (int)G.size();
  std::vector<Mat3> Rv(N);
  for (int k = 0; k < N; k++) Rv[k] = G[k].R;
  auto chain = [&](const Vec3& b, std::vector<Mat3>* Rg) {
    Rg->resize(N);
    (*Rg)[0] = Mat3::Identity();
    for (int k = 0; k + 1 < N; k++) (*Rg)[k + 1] = (*Rg)[k] * toE(pre[k].deltaR(toCv(b)));
  };
  // Start: chordal mean of Rv_k Rg_k^T.
  std::vector<Mat3> Rg;
  chain(*bg, &Rg);
  Mat3 M = Mat3::Zero();
  for (int k = 0; k < N; k++) M += Rv[k] * Rg[k].transpose();
  Eigen::JacobiSVD<Mat3> svd(M, Eigen::ComputeFullU | Eigen::ComputeFullV);
  Mat3 A = svd.matrixU() * svd.matrixV().transpose();
  if (A.determinant() < 0) {
    Mat3 D = Mat3::Identity();
    D(2, 2) = -1;
    A = svd.matrixU() * D * svd.matrixV().transpose();
  }
  Vec3 b = *bg;
  // Residual scale for the robust weights: a degree, about what a stabilised phone stream shows;
  // a good camera's residuals are far inside it and get full weight.
  const double c = 0.02;
  std::vector<double> w(N, 1.0);
  auto residuals = [&](const Mat3& A_, const Vec3& b_, std::vector<Vec3>* r) {
    std::vector<Mat3> R;
    chain(b_, &R);
    r->resize(N);
    for (int k = 0; k < N; k++) (*r)[k] = imu_math::logSO3((A_ * R[k]).transpose() * Rv[k]);
  };
  for (int it = 0; it < 20; it++) {
    std::vector<Vec3> r;
    residuals(A, b, &r);
    for (int k = 0; k < N; k++) w[k] = 1.0 / (1.0 + r[k].squaredNorm() / (c * c));
    // Numeric Jacobian on [dA, db], A perturbed as A * Exp(dA).
    Eigen::Matrix<double, 6, 6> H = Eigen::Matrix<double, 6, 6>::Zero();
    Eigen::Matrix<double, 6, 1> g = Eigen::Matrix<double, 6, 1>::Zero();
    std::vector<Eigen::Matrix<double, 3, 6>> J(N);
    const double eps = 1e-6;
    for (int a = 0; a < 6; a++) {
      Vec3 da = Vec3::Zero(), db = Vec3::Zero();
      (a < 3 ? da : db)[a % 3] = eps;
      std::vector<Vec3> rp, rm;
      residuals(A * imu_math::expSO3(da), b + db, &rp);
      residuals(A * imu_math::expSO3(-da), b - db, &rm);
      for (int k = 0; k < N; k++) J[k].col(a) = (rp[k] - rm[k]) / (2 * eps);
    }
    for (int k = 0; k < N; k++) {
      H += w[k] * J[k].transpose() * J[k];
      g += w[k] * J[k].transpose() * r[k];
    }
    // Weak prior on the bias about zero (as stage 1 without the chain), relative to the
    // visual orientation noise: negligible unless the span is too short to see the bias.
    const double wb = std::pow(opt.visualRotSigma / opt.gyroBiasPriorSigma, 2);
    for (int a = 3; a < 6; a++) H(a, a) += wb;
    g.tail<3>() += wb * b;
    const Eigen::Matrix<double, 6, 1> d = -H.ldlt().solve(g);
    if (!d.allFinite()) break;
    A = A * imu_math::expSO3(d.head<3>());
    b += d.tail<3>();
    if (d.norm() < 1e-12) break;
  }
  std::vector<Vec3> r;
  residuals(A, b, &r);
  double s2 = 0;
  for (int k = 0; k < N; k++) s2 += r[k].squaredNorm();
  chain(b, &Rg);
  double q2 = 0;
  for (int k = 0; k + 1 < N; k++)
    q2 += imu_math::logSO3((Rg[k].transpose() * Rg[k + 1]).transpose() * (Rv[k].transpose() * Rv[k + 1])).squaredNorm();
  *relRms = N > 1 ? std::sqrt(q2 / (N - 1)) : 0;
  for (int k = 0; k < N; k++) {
    G[k].R = A * Rg[k];
    G[k].Rwc = G[k].R * R_cb.transpose();
    G[k].l = G[k].Rwc * p_cb;
  }
  *bg = b;
  return std::sqrt(s2 / N);
}

// Stage 2: linear alignment. Unknowns [v_0 .. v_N-1, g, s]:
//    R_i^T (v_j - v_i - g dt)                          = dv
//    R_i^T (s (c_j - c_i) - v_i dt - g dt^2 / 2)       = dp - R_i^T (l_j - l_i)
bool linearAlignment(const std::vector<KfGeom>& G, const std::vector<ImuPreintegration>& pre,
                     const Vec3& bg, const ViInitOptions& opt, std::vector<Vec3>* v, Vec3* g,
                     double* s) {
  const int N = (int)G.size(), n = 3 * N + 4;
  Eigen::MatrixXd H = Eigen::MatrixXd::Zero(n, n);
  Eigen::VectorXd b = Eigen::VectorXd::Zero(n);
  for (int k = 0; k + 1 < N; k++) {
    const ImuPreintegration& P = pre[k];
    const double dt = P.dt();
    const Mat3 RiT = G[k].R.transpose();
    // Only 10 unknowns per pair: [v_k, v_k+1, g, s]; accumulate that block and scatter it.
    Eigen::Matrix<double, 6, 10> A = Eigen::Matrix<double, 6, 10>::Zero();
    Vec6 z;
    A.block<3, 3>(0, 0) = -RiT;
    A.block<3, 3>(0, 3) = RiT;
    A.block<3, 3>(0, 6) = -RiT * dt;
    A.block<3, 3>(3, 0) = -RiT * dt;
    A.block<3, 3>(3, 6) = -0.5 * dt * dt * RiT;
    A.block<3, 1>(3, 9) = RiT * (G[k + 1].c - G[k].c);
    z.head<3>() = toE(P.deltaV(toCv(bg), P.linBa()));
    z.tail<3>() = toE(P.deltaP(toCv(bg), P.linBa())) - RiT * (G[k + 1].l - G[k].l);
    Eigen::Matrix<double, 6, 6> C = toE(P.cov()).block<6, 6>(3, 3);
    C.block<3, 3>(3, 3) += Mat3::Identity() * (2 * opt.visualPosSigma * opt.visualPosSigma);
    const Eigen::Matrix<double, 6, 6> W = C.ldlt().solve(Eigen::Matrix<double, 6, 6>::Identity());
    const Eigen::Matrix<double, 10, 6> AtW = A.transpose() * W;
    const Eigen::Matrix<double, 10, 10> Hk = AtW * A;
    const Eigen::Matrix<double, 10, 1> bk = AtW * z;
    int idx[10];
    for (int a = 0; a < 3; a++) {
      idx[a] = 3 * k + a;
      idx[3 + a] = 3 * (k + 1) + a;
      idx[6 + a] = 3 * N + a;
    }
    idx[9] = 3 * N + 3;
    for (int a = 0; a < 10; a++) {
      b[idx[a]] += bk[a];
      for (int c = 0; c < 10; c++) H(idx[a], idx[c]) += Hk(a, c);
    }
  }
  // Scale the problem's columns to unit diagonal before solving: velocities, gravity and an
  // arbitrary-unit scale differ by orders of magnitude.
  Eigen::VectorXd dsc = H.diagonal().cwiseMax(1e-30).cwiseSqrt().cwiseInverse();
  Eigen::MatrixXd Hs = dsc.asDiagonal() * H * dsc.asDiagonal();
  Eigen::VectorXd x = dsc.asDiagonal() * Hs.ldlt().solve(dsc.asDiagonal() * b);
  if (!x.allFinite()) return false;
  v->resize(N);
  for (int k = 0; k < N; k++) (*v)[k] = x.segment<3>(3 * k);
  *g = x.segment<3>(3 * N);
  *s = x[3 * N + 3];
  return true;
}

// Stage 3 state.
struct MapState {
  double ls = 0;     // log scale at the middle of the window
  double drift = 0;  // its rate, per second (ViInitOptions::scaleDriftSigma)
  Vec3 pcb = Vec3::Zero();  // IMU position in the camera frame (ViInitOptions::leverArmSigma)
  Mat3 R_wg = Mat3::Identity();
  std::vector<Vec3> v;
  Vec3 bg = Vec3::Zero(), ba = Vec3::Zero();
};

struct MapProblem {
  const std::vector<KfGeom>* G;
  const std::vector<ImuPreintegration>* pre;
  std::vector<Mat9> W;
  double gravity, sbg, sba, sdrift, spcb, spcbZ;
  Vec3 pcb0 = Vec3::Zero();  // the configured lever arm (the prior's mean)

  int dim() const { return 3 * (int)G->size() + 13; }
  int ivel(int k) const { return 3 + 3 * k; }
  int ibg() const { return 3 + 3 * (int)G->size(); }
  int iba() const { return ibg() + 3; }
  int idrift() const { return iba() + 3; }
  int ipcb() const { return idrift() + 1; }

  // Time of pair k (its middle) and the scale of its displacement. A factor only sees p_j - p_i,
  // so giving both ends the pair's scale is exact: the map's displacements are scaled by
  // exp(ls + drift * tau), a monocular map whose scale drifts linearly over the window.
  double tau(int k) const { return 0.5 * ((*G)[k].t + (*G)[k + 1].t); }
  double pairScale(const MapState& x, int k) const { return std::exp(x.ls + x.drift * tau(k)); }

  NavState nav(const MapState& x, int k, double s) const {
    NavState n;
    n.R = (*G)[k].R;
    n.p = s * (*G)[k].c + (*G)[k].Rwc * x.pcb;
    n.v = x.v[k];
    n.bg = x.bg;
    n.ba = x.ba;
    return n;
  }

  // Cost and, if H/b given, the Gauss-Newton system (J^T W J, J^T W r).
  double linearize(const MapState& x, Eigen::MatrixXd* H, Eigen::VectorXd* b,
                   int* nres) const {
    const int n = dim(), N = (int)G->size();
    if (H) {
      H->setZero(n, n);
      b->setZero(n);
    }
    Mat3x2 dgd;
    const Vec3 g = gravityFromRwg(x.R_wg, gravity, &dgd);
    double cost = 0;
    for (int k = 0; k + 1 < N; k++) {
      const double s = pairScale(x, k);
      const NavState si = nav(x, k, s), sj = nav(x, k + 1, s);
      Vec9 r;
      Mat9x15 Ji, Jj;
      Mat9x3 Jg;
      imuFactor((*pre)[k], si, sj, g, &r, H ? &Ji : nullptr, H ? &Jj : nullptr,
                H ? &Jg : nullptr);
      cost += 0.5 * r.dot(W[k] * r);
      if (!H) continue;
      // Each factor touches only 19 of the 3N + 13 unknowns: [log s, gravity (2), v_k, v_k+1,
      // bg, ba, drift, p_cb]. Accumulate its 19 x 19 block and scatter it, so a linearisation
      // is O(N).
      Eigen::Matrix<double, 9, 19> J;
      J.col(0) = Ji.block<9, 3>(0, 3) * (s * (*G)[k].c) + Jj.block<9, 3>(0, 3) * (s * (*G)[k + 1].c);
      J.block<9, 2>(0, 1) = Jg * dgd;
      J.block<9, 3>(0, 3) = Ji.block<9, 3>(0, 6);
      J.block<9, 3>(0, 6) = Jj.block<9, 3>(0, 6);
      J.block<9, 3>(0, 9) = Ji.block<9, 3>(0, 9);
      J.block<9, 3>(0, 12) = Ji.block<9, 3>(0, 12);
      J.col(15) = tau(k) * J.col(0);
      J.block<9, 3>(0, 16) = Ji.block<9, 3>(0, 3) * (*G)[k].Rwc + Jj.block<9, 3>(0, 3) * (*G)[k + 1].Rwc;
      const Eigen::Matrix<double, 19, 9> JtW = J.transpose() * W[k];
      const Eigen::Matrix<double, 19, 19> Hk = JtW * J;
      const Eigen::Matrix<double, 19, 1> bk = JtW * r;
      int idx[19] = {0, 1, 2};
      for (int a = 0; a < 3; a++) {
        idx[3 + a] = ivel(k) + a;
        idx[6 + a] = ivel(k + 1) + a;
        idx[9 + a] = ibg() + a;
        idx[12 + a] = iba() + a;
      }
      idx[15] = idrift();
      for (int a = 0; a < 3; a++) idx[16 + a] = ipcb() + a;
      for (int a = 0; a < 19; a++) {
        (*b)[idx[a]] += bk[a];
        for (int c = 0; c < 19; c++) (*H)(idx[a], idx[c]) += Hk(a, c);
      }
    }
    const double wg = 1.0 / (sbg * sbg), wa = 1.0 / (sba * sba);
    const double wd = sdrift > 0 ? 1.0 / (sdrift * sdrift) : 1e12;
    // Per camera axis: x, y in the image plane, z along the optical axis.
    const double wpi = spcb > 0 ? 1.0 / (spcb * spcb) : 1e12;
    const double wpz = spcb > 0 && spcbZ > 0 ? 1.0 / (spcbZ * spcbZ) : 1e12;
    const double wpa[3] = {wpi, wpi, wpz};
    const Vec3 dp = x.pcb - pcb0;
    cost += 0.5 * (wg * x.bg.squaredNorm() + wa * x.ba.squaredNorm() + wd * x.drift * x.drift +
                   wpi * (dp[0] * dp[0] + dp[1] * dp[1]) + wpz * dp[2] * dp[2]);
    if (H) {
      for (int a = 0; a < 3; a++) {
        (*H)(ibg() + a, ibg() + a) += wg;
        (*H)(iba() + a, iba() + a) += wa;
        (*b)[ibg() + a] += wg * x.bg[a];
        (*b)[iba() + a] += wa * x.ba[a];
      }
      (*H)(idrift(), idrift()) += wd;
      (*b)[idrift()] += wd * x.drift;
      for (int a = 0; a < 3; a++) {
        (*H)(ipcb() + a, ipcb() + a) += wpa[a];
        (*b)[ipcb() + a] += wpa[a] * (x.pcb[a] - pcb0[a]);
      }
    }
    if (nres) *nres = 9 * (N - 1) + 10;
    return cost;
  }

  // Per factor at x: the chi2 of its rotation, velocity and position rows, each against its own
  // 3 x 3 block of the residual covariance (3 degrees of freedom each), for diagnostics.
  std::vector<cv::Vec3d> linkChi2(const MapState& x) const {
    std::vector<cv::Vec3d> out;
    const Vec3 g = gravityFromRwg(x.R_wg, gravity, nullptr);
    for (int k = 0; k + 1 < (int)G->size(); k++) {
      const double s = pairScale(x, k);
      Vec9 r;
      imuFactor((*pre)[k], nav(x, k, s), nav(x, k + 1, s), g, &r, nullptr, nullptr, nullptr);
      const Mat9 C = W[k].ldlt().solve(Mat9::Identity());
      cv::Vec3d c;
      for (int blk = 0; blk < 3; blk++) {
        const Vec3 rb = r.segment<3>(3 * blk);
        c[blk] = rb.dot(C.block<3, 3>(3 * blk, 3 * blk).ldlt().solve(rb));
      }
      out.push_back(c);
    }
    return out;
  }

  MapState apply(const MapState& x, const Eigen::VectorXd& d) const {
    MapState y = x;
    y.ls += d[0];
    y.R_wg = x.R_wg * imu_math::expSO3(Vec3(d[1], d[2], 0));
    for (size_t k = 0; k < y.v.size(); k++) y.v[k] += d.segment<3>(ivel((int)k));
    y.bg += d.segment<3>(ibg());
    y.ba += d.segment<3>(iba());
    y.drift += d[idrift()];
    y.pcb += d.segment<3>(ipcb());
    return y;
  }
};

// Levenberg-Marquardt; returns the final cost.
double solveMap(const MapProblem& P, MapState* x, int maxIt) {
  Eigen::MatrixXd H;
  Eigen::VectorXd b;
  double cur = P.linearize(*x, nullptr, nullptr, nullptr), lambda = 1e-4;
  for (int it = 0; it < maxIt; it++) {
    P.linearize(*x, &H, &b, nullptr);
    bool accepted = false;
    double gain = 0;
    for (int attempt = 0; attempt < 10 && !accepted; attempt++) {
      Eigen::MatrixXd A = H;
      A.diagonal() += lambda * H.diagonal() + Eigen::VectorXd::Constant(H.rows(), 1e-12);
      const Eigen::VectorXd d = A.ldlt().solve(-b);
      if (!d.allFinite()) {
        lambda *= 10;
        continue;
      }
      const MapState y = P.apply(*x, d);
      const double next = P.linearize(y, nullptr, nullptr, nullptr);
      if (next < cur) {
        gain = (cur - next) / std::max(cur, 1e-300);
        *x = y;
        cur = next;
        lambda = std::max(lambda / 10, 1e-10);
        accepted = true;
      } else {
        lambda *= 10;
      }
    }
    if (!accepted || gain < 1e-10) break;
  }
  return cur;
}

// Re-integrates at (bg, ba), skipping intervals whose linearisation bias is already within
// 1e-4 rad/s / 1e-3 m/s^2 of it: the first-order correction's error is second order in the
// bias change, ~1e-4 of the measurement noise there (the bias-correction test shows 1/10 of
// the noise at 100x these offsets). Re-integration is half the cost of a call, and this skips
// most of it when the call is repeated on keyframes already at the current biases.
void reintegrate(std::vector<ImuPreintegration>& pre, const Vec3& bg, const Vec3& ba) {
  for (ImuPreintegration& p : pre)
    if (p.needsRepropagation(toCv(bg), toCv(ba), 1e-4, 1e-3)) p.repropagate(toCv(bg), toCv(ba));
}

}  // namespace

ViInitResult viInitialize(const std::vector<TimedPose>& kfs,
                          std::vector<ImuPreintegration>& preint, const ImuConfig& cfg,
                          const ViInitOptions& opt) {
  ViInitResult res;
  const int N = (int)kfs.size();
  if (N < 3 || (int)preint.size() < N - 1) {
    res.reason = "fewer than 3 keyframes";
    return res;
  }
  for (int k = 0; k + 1 < N; k++)
    if (!preint[k].valid() || preint[k].dt() <= 0) {
      res.reason = "invalid preintegration";
      return res;
    }
  std::vector<ImuPreintegration> pre(preint.begin(), preint.begin() + (N - 1));
  res.duration = kfs.back().t - kfs.front().t;

  const Mat3 R_cb = toE(cfg.R_cam_imu);
  const Vec3 p_cb = toE(cfg.p_cam_imu);
  std::vector<KfGeom> G(N);
  for (int k = 0; k < N; k++) {
    const Mat3 Rcw = toE(kfs[k].pose.R);
    const Vec3 t = toE(kfs[k].pose.t);
    G[k].R = Rcw.transpose() * R_cb;
    G[k].c = -Rcw.transpose() * t;
    G[k].Rwc = Rcw.transpose();
    G[k].l = Rcw.transpose() * p_cb;
    G[k].t = kfs[k].t - 0.5 * (kfs.front().t + kfs.back().t);
  }

  // Stage 1. No re-integration here: stage 2 and the first MAP pass use the first-order bias
  // correction (accurate to second order in the bias change; see the bias-correction test), and
  // the preintegrations are re-integrated at the MAP biases before the second pass.
  Vec3 bg = toE(pre[0].linBg());
  if (opt.rotationsFromGyro) {
    const std::vector<KfGeom> Gvis = G;
    double rel = 0;
    res.visualRotRmsDeg = chainOrientations(G, pre, opt, R_cb, p_cb, &bg, &rel) * kRadToDeg;
    // The chain was built with the first-order bias correction; re-integrate if it moved far.
    bool far = false;
    for (const ImuPreintegration& p : pre) far = far || p.needsRepropagation(toCv(bg), p.linBa());
    if (far) {
      for (ImuPreintegration& p : pre) p.repropagate(toCv(bg), p.linBa());
      G = Gvis;
      res.visualRotRmsDeg = chainOrientations(G, pre, opt, R_cb, p_cb, &bg, &rel) * kRadToDeg;
    }
    res.visualRelRotRmsDeg = rel * kRadToDeg;
  } else {
    bg = estimateGyroBias(G, pre, opt, bg);
  }

  // Stage 2.
  std::vector<Vec3> v;
  Vec3 g;
  double s = 0;
  if (!linearAlignment(G, pre, bg, opt, &v, &g, &s) || !(s > 0) || g.norm() < 1e-6) {
    std::copy(pre.begin(), pre.end(), preint.begin());
    res.bg = toCv(bg);
    res.reason = "linear alignment failed (non-positive scale)";
    return res;
  }
  res.linearScale = s;
  res.linearGravityNorm = g.norm();

  // Stage 3: two passes, re-integrating at the new biases in between.
  MapProblem P;
  P.G = &G;
  P.pre = &pre;
  P.gravity = cfg.gravity;
  P.sbg = opt.gyroBiasPriorSigma;
  P.sba = opt.accelBiasPriorSigma;
  P.sdrift = opt.scaleDriftSigma;
  P.spcb = opt.leverArmSigma;
  P.spcbZ = opt.leverArmSigmaAxial;
  P.pcb0 = p_cb;
  MapState x;
  x.ls = std::log(s);
  x.R_wg = imu_math::rotationFromDown(g);
  x.v = v;
  x.bg = bg;
  x.ba = toE(pre[0].linBa());
  x.pcb = p_cb;
  double cost = 0;
  for (int pass = 0; pass < 2; pass++) {
    P.W.resize(N - 1);
    for (int k = 0; k + 1 < N; k++) P.W[k] = residualInfo(pre[k], opt);
    cost = solveMap(P, &x, opt.maxIterations);
    reintegrate(pre, x.bg, x.ba);
  }
  std::copy(pre.begin(), pre.end(), preint.begin());
  P.W.resize(N - 1);
  for (int k = 0; k + 1 < N; k++) P.W[k] = residualInfo(pre[k], opt);

  // Posterior covariance at the solution.
  Eigen::MatrixXd H;
  Eigen::VectorXd b;
  int nres = 0;
  cost = P.linearize(x, &H, &b, &nres);
  const int dof = std::max(nres - P.dim(), 1);
  res.chi2PerDof = 2 * cost / dof;
  if (opt.linkResiduals) res.linkChi2 = P.linkChi2(x);
  // Only the marginals of [log s, gravity (2), bg, ba] are needed: solve for those 9 columns
  // of H^-1 and keep their rows (Cov below is that 9 x 9 block, in this order).
  int sel[9] = {0, 1, 2};
  for (int a = 0; a < 3; a++) {
    sel[3 + a] = P.ibg() + a;
    sel[6 + a] = P.iba() + a;
  }
  Eigen::MatrixXd E = Eigen::MatrixXd::Zero(H.rows(), 9);
  for (int a = 0; a < 9; a++) E(sel[a], a) = 1;
  const Eigen::MatrixXd Xs = H.ldlt().solve(E);
  Eigen::Matrix<double, 9, 9> Cov;
  for (int a = 0; a < 9; a++)
    for (int c = 0; c < 9; c++) Cov(a, c) = Xs(sel[a], c);
  res.scaleSigmaModel = std::sqrt(std::max(Cov(0, 0), 0.0));
  {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es0(Eigen::Matrix2d(Cov.block<2, 2>(1, 1)));
    res.gravitySigmaModelDeg = std::sqrt(std::max(es0.eigenvalues().maxCoeff(), 0.0)) * kRadToDeg;
  }
  Cov *= std::max(1.0, res.chi2PerDof);

  // Reported at the window's middle, where the data pin it (its sigma is the acceptance test).
  // Extrapolating the drift to the newest keyframe was tried: that scale is the right one for
  // the part of the map tracking goes on from, but it is the worst-determined point of the
  // window, and on EuRoC consecutive refinements then jumped between 0.96 and 1.13.
  res.scale = std::exp(x.ls);
  res.scaleStart = std::exp(x.ls + x.drift * G.front().t);
  res.scaleMid = std::exp(x.ls);
  res.timeMid = 0.5 * (kfs.front().t + kfs.back().t);
  res.scaleDrift = x.drift;
  res.leverArm = toCv(x.pcb);
  {
    Eigen::MatrixXd e = Eigen::MatrixXd::Zero(H.rows(), 3);
    for (int a = 0; a < 3; a++) e(P.ipcb() + a, a) = 1;
    const Eigen::MatrixXd X = H.ldlt().solve(e);
    for (int a = 0; a < 3; a++)
      res.leverArmSigma[a] = std::sqrt(std::max(X(P.ipcb() + a, a), 0.0) * std::max(1.0, res.chi2PerDof));
  }
  {
    // Covariance of (log s at the middle, drift), for the drift's sigma and the newest
    // keyframe's scale sigma.
    Eigen::MatrixXd e = Eigen::MatrixXd::Zero(H.rows(), 2);
    e(0, 0) = 1;
    e(P.idrift(), 1) = 1;
    const Eigen::MatrixXd X = H.ldlt().solve(e);
    const double infl = std::max(1.0, res.chi2PerDof), te = G.back().t;
    const double vss = X(0, 0), vsd = X(P.idrift(), 0), vdd = X(P.idrift(), 1);
    res.scaleDriftSigma = std::sqrt(std::max(vdd, 0.0) * infl);
    res.scaleSigmaNewest = std::sqrt(std::max(vss + 2 * te * vsd + te * te * vdd, 0.0) * infl);
  }
  res.gravity = toCv(gravityFromRwg(x.R_wg, cfg.gravity, nullptr));
  res.bg = toCv(x.bg);
  res.ba = toCv(x.ba);
  res.velocities.resize(N);
  for (int k = 0; k < N; k++) res.velocities[k] = toCv(x.v[k]);
  res.scaleSigma = std::sqrt(std::max(Cov(0, 0), 0.0));
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2d> es(Eigen::Matrix2d(Cov.block<2, 2>(1, 1)));
  res.gravitySigmaDeg = std::sqrt(std::max(es.eigenvalues().maxCoeff(), 0.0)) * kRadToDeg;
  for (int a = 0; a < 3; a++) {
    res.gyroBiasSigma =
        std::max(res.gyroBiasSigma, std::sqrt(std::max(Cov(3 + a, 3 + a), 0.0)));
    res.accelBiasSigma =
        std::max(res.accelBiasSigma, std::sqrt(std::max(Cov(6 + a, 6 + a), 0.0)));
  }
  double a2 = 0;
  for (int k = 0; k + 1 < N; k++) {
    const double dt = pre[k].dt();
    a2 += ((x.v[k + 1] - x.v[k]) / dt).squaredNorm();
  }
  res.accelRms = std::sqrt(a2 / (N - 1));

  res.solved = std::isfinite(res.scale) && res.scale > 0 && Cov.allFinite();
  if (!res.solved) {
    res.reason = "MAP estimate not finite";
    return res;
  }
  std::string why;
  auto add = [&](const std::string& s) { why += (why.empty() ? "" : "; ") + s; };
  if (N < opt.minKeyframes) add("too few keyframes");
  if (res.duration < opt.minDuration) add("too short");
  // Say which: too little motion (the sigma is too large even if every residual were as small as
  // the noise model says), or data that do not fit together (the motion would do, but the
  // residuals are chi2/dof times larger than modelled and the sigma is inflated by that).
  if (res.scaleSigma > opt.maxScaleSigma)
    add(res.scaleSigmaModel > opt.maxScaleSigma ? "scale not observable (weak acceleration)"
                                                : "scale uncertain (visual and inertial data inconsistent)");
  if (res.gravitySigmaDeg > opt.maxGravitySigmaDeg)
    add(res.gravitySigmaModelDeg > opt.maxGravitySigmaDeg ? "gravity direction uncertain"
                                                          : "gravity uncertain (data inconsistent)");
  res.reason = why;
  res.trusted = why.empty();
  return res;
}

}  // namespace sfm
