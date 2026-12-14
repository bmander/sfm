#include "vi_ba_sparse.hpp"

#include <Eigen/Cholesky>
#include <Eigen/SparseCholesky>

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "vi_ba_profile.hpp"  // timers: nothing unless SFM_VIBA_PROFILE (host tool only)
#include "vi_factors.hpp"

// The factor set-up, cost and update steps are vi_ba.cpp's, copied unchanged so that both
// solvers take the same steps; only the linear algebra of the reduced system differs. Keep the
// copies in step with vi_ba.cpp (host/vitime.cpp --check compares the two).

namespace sfm {
namespace {

using namespace vi;
using imu_math::toCv;
using imu_math::toE;

const double kMinDepth = 1e-6;

inline double rho(double e2, double h) {
  double e = std::sqrt(e2);
  return e <= h ? 0.5 * e2 : h * (e - 0.5 * h);
}

// Cauchy: 0.5 h^2 log(1 + e^2 / h^2); its IRLS weight 1 / (1 + e^2 / h^2). Redescending: a
// residual far beyond h pulls (almost) nothing.
inline double rhoCauchy(double e2, double h) { return 0.5 * h * h * std::log1p(e2 / (h * h)); }

inline bool cauchyAt(const ViBAProblem& p, size_t i) { return i < p.obsCauchy.size() && p.obsCauchy[i]; }

struct Factors {
  Mat3 R_cb;
  Vec3 p_cb;
  Intrinsics K;            // the problem's K with fx, fy times focalScale
  bool leverFree = false;  // p_cb is an unknown with this prior (diagonal information)
  Vec3 leverMean = Vec3::Zero(), leverInfo = Vec3::Zero();
  bool tdFree = false, focalFree = false;  // the other calibration unknowns (ViLeverArm)
  double tdShift = 0, tdInfo = 0;          // observation-time shift (s), prior mean 0
  double focalScale = 1, focalInfo = 0;    // prior mean 1
  int nCal() const { return (leverFree ? 3 : 0) + (tdFree ? 1 : 0) + (focalFree ? 1 : 0); }
  double G = 9.81;
  double sigma = 1, h = 2;  // pixel sigma, Huber threshold in sigmas
  std::vector<char> imuUse;
  std::vector<Mat9> imuInfo;
  std::vector<char> walkUse;
  std::vector<Eigen::Matrix<double, 6, 1>> walkInfo;  // diagonal
  std::vector<int> priorKf;
  std::vector<NavState> priorMean;
  std::vector<Mat15> priorInfo;
};

struct Costs {
  double reproj = 0, imu = 0, bias = 0, prior = 0;
  double total() const { return reproj + imu + bias + prior; }
};

// The camera of observation i: its keyframe's, or with a rolling-shutter model and a non-zero
// readout shift the camera at the shifted body pose.
inline const BodyCamera& obsCamera(const ViRollingShutter* rs, const Factors& f, const std::vector<NavState>& X,
                                   const std::vector<BodyCamera>& cams, const BAObs& o, size_t i, BodyCamera* tmp) {
  if (!rs) return cams[o.cam];
  const double dt = rs->obsDt[i] + f.tdShift;
  if (dt == 0) return cams[o.cam];
  const NavState& x = X[o.cam];
  const cv::Vec3d& w = rs->omega[o.cam];
  *tmp = bodyCamera(f.R_cb, f.p_cb, x.R * imu_math::expSO3(Vec3(w[0], w[1], w[2]) * dt), x.p + x.v * dt);
  return *tmp;
}

Costs evalCost(const ViBAProblem& p, const Factors& f, const std::vector<NavState>& X,
               const Mat3& R_wg, const std::vector<cv::Vec3d>& pts, const ViRollingShutter* rs) {
  Costs c;
  // A point behind a camera costs as much as a 10 x Huber-width miss (as in ba.cpp).
  const double behind = rho(100 * f.h * f.h, f.h);
  const double is2 = 1.0 / (f.sigma * f.sigma);
  std::vector<BodyCamera> cams(X.size());
  for (size_t k = 0; k < X.size(); k++) cams[k] = bodyCamera(f.R_cb, f.p_cb, X[k].R, X[k].p);
  BodyCamera tmp;
  for (size_t i = 0; i < p.obs.size(); i++) {
    const BAObs& o = p.obs[i];
    Vec2 r;
    if (!reprojFactor(f.K, obsCamera(rs, f, X, cams, o, i, &tmp), toE(pts[o.pt]), Vec2(o.px.x, o.px.y), kMinDepth, &r,
                      nullptr, nullptr)) {
      c.reproj += behind;
      continue;
    }
    c.reproj += cauchyAt(p, i) ? rhoCauchy(r.squaredNorm() * is2, f.h) : rho(r.squaredNorm() * is2, f.h);
  }
  const Vec3 g = gravityFromRwg(R_wg, f.G, nullptr);
  for (size_t k = 0; k < f.imuUse.size(); k++) {
    if (f.imuUse[k]) {
      Vec9 r;
      imuFactor(p.preint[k], X[k], X[k + 1], g, &r, nullptr, nullptr, nullptr);
      c.imu += 0.5 * r.dot(f.imuInfo[k] * r);
    }
    if (f.walkUse[k]) {
      Vec6 r = biasWalkFactor(X[k], X[k + 1]);
      c.bias += 0.5 * r.dot(f.walkInfo[k].cwiseProduct(r));
    }
  }
  for (size_t q = 0; q < f.priorKf.size(); q++) {
    Vec15 r = priorFactor(f.priorMean[q], X[f.priorKf[q]], nullptr);
    c.prior += 0.5 * r.dot(f.priorInfo[q] * r);
  }
  if (f.leverFree) {
    const Vec3 r = f.p_cb - f.leverMean;
    c.prior += 0.5 * r.dot(f.leverInfo.cwiseProduct(r));
  }
  if (f.tdFree) c.prior += 0.5 * f.tdInfo * f.tdShift * f.tdShift;
  if (f.focalFree) c.prior += 0.5 * f.focalInfo * (f.focalScale - 1) * (f.focalScale - 1);
  return c;
}

// The reduced camera system as blocks. Variables are the free pose (6), speed-bias (9) and
// gravity (2) blocks, with vi_ba.cpp's offsets; only blocks (r, c) with offset(r) >= offset(c)
// are kept (the lower triangle, which is all the Cholesky factorisation reads).
struct BlockSystem {
  std::vector<int> off, size;                      // per variable
  std::unordered_map<uint64_t, int> index;         // (r, c) -> general block
  std::vector<Eigen::MatrixXd> blocks;             // general blocks (inertial factors, priors, Hcc)
  std::vector<std::pair<int, int>> blockRC;
  uint64_t key(int r, int c) const { return ((uint64_t)r << 32) | (uint32_t)c; }
  Eigen::MatrixXd& at(int r, int c) {
    const auto it = index.find(key(r, c));
    if (it != index.end()) return blocks[it->second];
    index[key(r, c)] = (int)blocks.size();
    blocks.push_back(Eigen::MatrixXd::Zero(size[r], size[c]));
    blockRC.push_back({r, c});
    return blocks.back();
  }
};

struct SegV {
  Eigen::MatrixXd J;
  int var;  // -1: fixed
};

// As vi_ba.cpp's addFactor, into the lower-triangle blocks.
void addFactorBlocks(BlockSystem& H, Eigen::VectorXd& b, const std::vector<SegV>& segs, const Eigen::MatrixXd& W,
                     const Eigen::VectorXd& r) {
  for (const SegV& sa : segs) {
    if (sa.var < 0) continue;
    const Eigen::MatrixXd JtW = sa.J.transpose() * W;
    b.segment(H.off[sa.var], sa.J.cols()) += JtW * r;
    for (const SegV& sb : segs) {
      if (sb.var < 0 || H.off[sb.var] > H.off[sa.var]) continue;
      H.at(sa.var, sb.var) += JtW * sb.J;
    }
  }
}

}  // namespace

std::vector<cv::Vec2d> viReprojResiduals(const ViBAProblem& p, const ViRollingShutter* rs) {
  Factors f;
  f.K = p.K;
  f.R_cb = toE(p.imu.R_cam_imu);
  f.p_cb = toE(p.imu.p_cam_imu);
  std::vector<NavState> X(p.kfs.size());
  std::vector<BodyCamera> cams(p.kfs.size());
  for (size_t k = 0; k < p.kfs.size(); k++) {
    cv::Matx33d R;
    cv::Vec3d t;
    bodyFromCameraPose(p.kfs[k].pose, p.imu, &R, &t);
    X[k].R = toE(R);
    X[k].p = toE(t);
    X[k].v = toE(p.kfs[k].v);
    cams[k] = bodyCamera(f.R_cb, f.p_cb, X[k].R, X[k].p);
  }
  std::vector<cv::Vec2d> out(p.obs.size(), cv::Vec2d(NAN, NAN));
  BodyCamera tmp;
  for (size_t i = 0; i < p.obs.size(); i++) {
    const BAObs& o = p.obs[i];
    Vec2 r;
    if (reprojFactor(f.K, obsCamera(rs, f, X, cams, o, i, &tmp), toE(p.pts[o.pt]), Vec2(o.px.x, o.px.y), kMinDepth,
                     &r, nullptr, nullptr))
      out[i] = cv::Vec2d(r[0], r[1]);
  }
  return out;
}

double& viBASparseStopGain() {
  static double g = 1e-5;
  return g;
}

// Cholesky of the reduced camera system. The velocities and biases are a chain (each block touches
// only its neighbours' and their poses), so they are eliminated sparsely; what is left, the
// poses, is factorised as a dense matrix: once a scan has circled back nearly every pose shares
// points with every other, and a sparse factorisation of that is a dense one done an entry at a time
// (an iteration at 300 keyframes: 3.4 s that way, 0.4 s this way, on the Mac).
class ChainDenseLLT {
 public:
  // n unknowns, of which the chain's blocks of `size` start at `blocks`, in chain order. Every other
  // block is eliminated first, then every other one of the rest, and so on, so that each brings in
  // few poses. The pattern must not change between compute()s.
  ChainDenseLLT(int n, const std::vector<int>& blocks, int size) : chain_(n, 0), at_(n) {
    for (size_t step = 1; step <= blocks.size(); step *= 2)
      for (size_t i = step - 1; i < blocks.size(); i += 2 * step)
        for (int a = 0; a < size; a++) {
          chain_[blocks[i] + a] = 1;
          at_[blocks[i] + a] = n1_++;
        }
    for (int i = 0; i < n; i++)
      if (!chain_[i]) at_[i] = n2_++;
  }
  // A: lower triangle.
  bool compute(const Eigen::SparseMatrix<double>& A) {
    typedef Eigen::Triplet<double> T;
    std::vector<T> t11, t12;
    S_.setZero(n2_, n2_);
    for (int c = 0; c < A.outerSize(); c++)
      for (Eigen::SparseMatrix<double>::InnerIterator it(A, c); it; ++it) {
        const int r = (int)it.row(), a = at_[r], b = at_[c];
        if (chain_[r] && chain_[c]) t11.emplace_back(std::max(a, b), std::min(a, b), it.value());
        else if (chain_[r]) t12.emplace_back(a, b, it.value());
        else if (chain_[c]) t12.emplace_back(b, a, it.value());
        else S_(std::max(a, b), std::min(a, b)) += it.value();
      }
    if (n1_ > 0) {
      Eigen::SparseMatrix<double> A11(n1_, n1_), A12(n1_, n2_);
      A11.setFromTriplets(t11.begin(), t11.end());
      A12.setFromTriplets(t12.begin(), t12.end());
      if (!analysed_) l_.analyzePattern(A11);
      analysed_ = true;
      l_.factorize(A11);
      if (l_.info() != Eigen::Success) return false;
      // W = L^-1 A12, column by column (Eigen's sparse right-hand side solve reallocates for
      // every entry).
      const auto& L = l_.matrixL().nestedExpression();
      Eigen::VectorXd y = Eigen::VectorXd::Zero(n1_);
      t12.clear();
      for (int c = 0; c < n2_; c++) {
        int first = n1_;
        for (Eigen::SparseMatrix<double>::InnerIterator it(A12, c); it; ++it) {
          y[it.row()] = it.value();
          first = std::min(first, (int)it.row());
        }
        for (int i = first; i < n1_; i++) {
          if (y[i] == 0) continue;
          int q = L.outerIndexPtr()[i];  // the diagonal is stored first
          const int end = L.outerIndexPtr()[i + 1];
          const double v = y[i] / L.valuePtr()[q];
          for (q++; q < end; q++) y[L.innerIndexPtr()[q]] -= v * L.valuePtr()[q];
          t12.emplace_back(i, c, v);
          y[i] = 0;
        }
      }
      W_.resize(n1_, n2_);
      W_.setFromTriplets(t12.begin(), t12.end());
      std::vector<std::pair<int, double>> row;
      for (int r = 0; r < W_.outerSize(); r++) {
        row.clear();
        for (decltype(W_)::InnerIterator it(W_, r); it; ++it) row.push_back({(int)it.col(), it.value()});
        for (size_t a = 0; a < row.size(); a++) {
          double* col = &S_(0, row[a].first);
          for (size_t b = a; b < row.size(); b++) col[row[b].first] -= row[a].second * row[b].second;
        }
      }
    }
    d_.compute(S_);
    return d_.info() == Eigen::Success;
  }
  Eigen::VectorXd solve(const Eigen::VectorXd& b) const {
    Eigen::VectorXd b1(n1_), b2(n2_), x(b.size());
    for (int i = 0; i < b.size(); i++) (chain_[i] ? b1 : b2)[at_[i]] = b[i];
    if (n1_ > 0) {
      l_.matrixL().solveInPlace(b1);
      b2 -= W_.transpose() * b1;
    }
    b2 = d_.solve(b2);
    if (n1_ > 0) {
      b1 -= W_ * b2;
      l_.matrixU().solveInPlace(b1);
    }
    for (int i = 0; i < b.size(); i++) x[i] = (chain_[i] ? b1 : b2)[at_[i]];
    return x;
  }

 private:
  std::vector<char> chain_;
  std::vector<int> at_;  // index within its part
  int n1_ = 0, n2_ = 0;
  bool analysed_ = false;
  Eigen::SimplicialLLT<Eigen::SparseMatrix<double>, Eigen::Lower, Eigen::NaturalOrdering<int>> l_;
  Eigen::SparseMatrix<double, Eigen::RowMajor> W_;
  Eigen::MatrixXd S_;
  Eigen::LLT<Eigen::MatrixXd, Eigen::Lower> d_;
};

ViBAResult viBundleAdjustSparse(ViBAProblem& p, int maxIterations, const ViRollingShutter* rs, ViLeverArm* lever) {
  VIBA_CLOCK(tSetup0);
  ViBAResult res;
  const int nK = (int)p.kfs.size(), nP = (int)p.pts.size(), nO = (int)p.obs.size();
  if (nK == 0) return res;
  const int nI = std::min((int)p.preint.size(), nK - 1);

  for (int k = 0; k < nI; k++) {
    ImuPreintegration& pre = p.preint[k];
    if (pre.valid() && pre.needsRepropagation(p.kfs[k].bg, p.kfs[k].ba)) {
      pre.repropagate(p.kfs[k].bg, p.kfs[k].ba);
      res.repropagated++;
    }
  }

  Factors f;
  f.K = p.K;
  f.R_cb = toE(p.imu.R_cam_imu);
  f.p_cb = toE(p.imu.p_cam_imu);
  f.G = cv::norm(p.gravity);
  if (!(f.G > 0)) f.G = p.imu.gravity;
  f.sigma = p.pixelSigma > 0 ? p.pixelSigma : 1.0;
  f.h = p.huber / f.sigma;
  if (lever) {
    f.leverFree = lever->freeLever;
    f.leverMean = toE(lever->priorMean);
    for (int a = 0; a < 3; a++) f.leverInfo[a] = 1.0 / (lever->priorSigma[a] * lever->priorSigma[a]);
    f.tdFree = lever->freeTd && rs;  // the time shift moves the body along omega and v
    f.tdInfo = 1.0 / (lever->tdPriorSigma * lever->tdPriorSigma);
    f.focalFree = lever->freeFocal;
    f.focalInfo = 1.0 / (lever->focalPriorSigma * lever->focalPriorSigma);
    // Resume from an earlier call on the same problem: p.K already carries lever->focalScale.
    if (f.tdFree) f.tdShift = lever->td;
    if (f.focalFree) f.focalScale = lever->focalScale;
  }
  Intrinsics Knom = p.K;  // the K the focal scale multiplies
  Knom.fx /= f.focalScale;
  Knom.fy /= f.focalScale;
  const int nC = f.nCal();
  const bool calFree = nC > 0;
  const int cTd = f.leverFree ? 3 : 0, cF = cTd + (f.tdFree ? 1 : 0);  // positions in the block
  using MatC3 = Eigen::Matrix<double, Eigen::Dynamic, 3, 0, 5, 3>;
  using MatC6 = Eigen::Matrix<double, Eigen::Dynamic, 6, 0, 5, 6>;
  using MatCC = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, 0, 5, 5>;
  using VecC = Eigen::Matrix<double, Eigen::Dynamic, 1, 0, 5, 1>;
  using Mat2C = Eigen::Matrix<double, 2, Eigen::Dynamic, 0, 2, 5>;

  std::vector<NavState> X(nK);
  for (int k = 0; k < nK; k++) {
    const ViKeyframe& kf = p.kfs[k];
    cv::Matx33d R;
    cv::Vec3d t;
    bodyFromCameraPose(kf.pose, p.imu, &R, &t);
    X[k].R = toE(R);
    X[k].p = toE(t);
    X[k].v = toE(kf.v);
    X[k].bg = toE(kf.bg);
    X[k].ba = toE(kf.ba);
  }
  Mat3 R_wg = imu_math::rotationFromDown(toE(p.gravity));

  f.imuUse.assign(std::max(nK - 1, 0), 0);
  f.imuInfo.resize(std::max(nK - 1, 0));
  f.walkUse.assign(std::max(nK - 1, 0), 0);
  f.walkInfo.resize(std::max(nK - 1, 0));
  for (int k = 0; k + 1 < nK; k++) {
    if (!p.kfs[k].inertial || !p.kfs[k + 1].inertial) continue;
    double dt = p.kfs[k + 1].t - p.kfs[k].t;
    if (k < nI && p.preint[k].valid() && p.preint[k].dt() > 1e-6) {
      const Mat9 C = toE(p.preint[k].cov());
      Mat9 W = C.ldlt().solve(Mat9::Identity());
      f.imuInfo[k] = 0.5 * (W + W.transpose());
      f.imuUse[k] = f.imuInfo[k].allFinite();
      dt = p.preint[k].dt();
    }
    if (dt > 1e-6) {
      const double ig = 1.0 / (p.imu.gyroBiasWalk * p.imu.gyroBiasWalk * dt);
      const double ia = 1.0 / (p.imu.accelBiasWalk * p.imu.accelBiasWalk * dt);
      f.walkInfo[k] << ig, ig, ig, ia, ia, ia;
      f.walkUse[k] = 1;
    }
  }
  for (const ViPrior& q : p.priors) {
    if (q.kf < 0 || q.kf >= nK) continue;
    NavState m;
    cv::Matx33d R;
    cv::Vec3d t;
    bodyFromCameraPose(q.pose, p.imu, &R, &t);
    m.R = toE(R);
    m.p = toE(t);
    m.v = toE(q.v);
    m.bg = toE(q.bg);
    m.ba = toE(q.ba);
    f.priorKf.push_back(q.kf);
    f.priorMean.push_back(m);
    f.priorInfo.push_back(toE(q.information));
  }

  // Variable layout of the reduced (camera-side) system.
  std::vector<int> poseOff(nK, -1), sbOff(nK, -1);
  int n = 0;
  for (int k = 0; k < nK; k++) {
    if (!p.kfs[k].poseFixed) {
      poseOff[k] = n;
      n += 6;
    }
    if (!p.kfs[k].speedBiasFixed && p.kfs[k].inertial) {
      sbOff[k] = n;
      n += 9;
    }
  }
  const int gOff = p.refineGravity ? n : -1;
  if (p.refineGravity) n += 2;
  const int lOff = calFree ? n : -1;  // the free calibration unknowns: last, after gravity
  n += nC;

  // Observations grouped by point and, within a point, ordered by keyframe (two stable
  // counting sorts). Since block offsets grow with the keyframe index, a point's later
  // observation then always has the larger offset, and the Schur products below land in the
  // lower triangle of S without transposes (LLT reads only the lower triangle).
  std::vector<int> start(nP + 1, 0);
  for (const BAObs& o : p.obs) start[o.pt + 1]++;
  for (int j = 0; j < nP; j++) start[j + 1] += start[j];
  std::vector<int> ord(nO);
  {
    std::vector<int> byCam(nO), cs(nK + 1, 0);
    for (const BAObs& o : p.obs) cs[o.cam + 1]++;
    for (int k = 0; k < nK; k++) cs[k + 1] += cs[k];
    for (int i = 0; i < nO; i++) byCam[cs[p.obs[i].cam]++] = i;
    std::vector<int> fill(start.begin(), start.end() - 1);
    for (int i : byCam) ord[fill[p.obs[i].pt]++] = i;
  }

  // Variables (vi_ba.cpp's offsets): poses, speed-biases, gravity.
  BlockSystem Hs;
  std::vector<int> poseVar(nK, -1), sbVar(nK, -1);
  for (int k = 0; k < nK; k++) {
    if (poseOff[k] >= 0) {
      poseVar[k] = (int)Hs.off.size();
      Hs.off.push_back(poseOff[k]);
      Hs.size.push_back(6);
    }
    if (sbOff[k] >= 0) {
      sbVar[k] = (int)Hs.off.size();
      Hs.off.push_back(sbOff[k]);
      Hs.size.push_back(9);
    }
  }
  int gVar = -1;
  if (gOff >= 0) {
    gVar = (int)Hs.off.size();
    Hs.off.push_back(gOff);
    Hs.size.push_back(2);
  }
  int lVar = -1;
  if (lOff >= 0) {
    lVar = (int)Hs.off.size();
    Hs.off.push_back(lOff);
    Hs.size.push_back(nC);
  }
  std::vector<MatC3> Hlp(calFree ? nP : 0);  // calibration-point, per point
  std::vector<MatC6> Slc(calFree ? nK : 0);  // Schur calibration-pose, per attempt
  // Pose-pose blocks of the Schur complement ("slots"), one per pair of free poses that share a
  // point, both orders folded onto (newer, older); and for each point, the slot of each pair of
  // its observations (by its keyframe-ordered list), -1 where a pose is fixed.
  std::vector<int> pairStart(nP + 1, 0);
  for (int j = 0; j < nP; j++) {
    const int m = start[j + 1] - start[j];
    pairStart[j + 1] = pairStart[j] + m * (m + 1) / 2;
  }
  std::vector<int> pairSlot(pairStart[nP], -1);
  std::unordered_map<uint64_t, int> slotOf;
  std::vector<std::pair<int, int>> slotRC;  // (newer pose var, older pose var)
  for (int j = 0; j < nP; j++) {
    int q = pairStart[j];
    for (int ia = start[j]; ia < start[j + 1]; ia++)
      for (int ic = start[j]; ic <= ia; ic++, q++) {
        const int ka = p.obs[ord[ia]].cam, kc = p.obs[ord[ic]].cam;
        const int va = poseVar[ka], vc = poseVar[kc];
        if (va < 0 || vc < 0) continue;
        const int r = Hs.off[va] >= Hs.off[vc] ? va : vc, c = r == va ? vc : va;
        const uint64_t key = ((uint64_t)r << 32) | (uint32_t)c;
        auto it = slotOf.find(key);
        if (it == slotOf.end()) {
          it = slotOf.emplace(key, (int)slotRC.size()).first;
          slotRC.push_back({r, c});
        }
        pairSlot[q] = it->second;
      }
  }
  std::vector<Eigen::Matrix<double, 6, 6>> slot(slotRC.size());
  for (int v = 0; v < (int)Hs.off.size(); v++) Hs.at(v, v);  // every diagonal block exists

  std::vector<Mat3> Hpp(nP), Hinv(nP);
  std::vector<Vec3> bp(nP);
  std::vector<Eigen::Matrix<double, 6, 3>> Hcp(nO);
  std::vector<int> camOff(nO);
  std::vector<int> list, listPos;
  std::vector<Eigen::Matrix<double, 6, 3>> Y;

  Costs cur = evalCost(p, f, X, R_wg, p.pts, rs);
  res.initialCost = cur.total();
  double lambda = 1e-3;
  Eigen::VectorXd b(n), gv(n), dx(n);
  std::vector<NavState> candX;
  std::vector<cv::Vec3d> candPts;
  const double is = 1.0 / f.sigma;
  std::vector<int> chain;
  for (int k = 0; k < nK; k++)
    if (sbOff[k] >= 0) chain.push_back(sbOff[k]);
  ChainDenseLLT llt(n, chain, 9);
  Eigen::SparseMatrix<double> Ssp(n, n);
  std::vector<Eigen::Triplet<double>> trip;
  VIBA_PROF({
    prof_->n = n;
    for (int j = 0; j < nP; j++) prof_->schurProducts += 0.5 * (start[j + 1] - start[j]) * (start[j + 1] - start[j] + 1);
    prof_->msSetup += VIBA_MS(tSetup0, std::chrono::steady_clock::now());
  });

  // With a free lever arm, one more pass after the last iteration linearises at the solution and
  // factorises undamped for its covariance (no step).
  bool covPass = false, covDone = false;
  for (int it = 0; it < maxIterations || covPass; it++) {
    VIBA_CLOCK(tIt0);
    for (Eigen::MatrixXd& B : Hs.blocks) B.setZero();
    b.setZero();
    std::fill(Hpp.begin(), Hpp.end(), Mat3::Zero());
    std::fill(bp.begin(), bp.end(), Vec3::Zero());

    // Inertial factors.
    Mat3x2 dg;
    const Vec3 g = gravityFromRwg(R_wg, f.G, &dg);
    std::vector<SegV> segs;
    for (int k = 0; k + 1 < nK; k++) {
      if (f.imuUse[k]) {
        Vec9 r;
        Mat9x15 Ji, Jj;
        Mat9x3 Jg;
        imuFactor(p.preint[k], X[k], X[k + 1], g, &r, &Ji, &Jj, &Jg);
        segs.clear();
        segs.push_back({Ji.leftCols<6>(), poseVar[k]});
        segs.push_back({Ji.rightCols<9>(), sbVar[k]});
        segs.push_back({Jj.leftCols<6>(), poseVar[k + 1]});
        segs.push_back({Jj.rightCols<9>(), sbVar[k + 1]});
        segs.push_back({Jg * dg, gVar});
        addFactorBlocks(Hs, b, segs, f.imuInfo[k], r);
      }
      if (f.walkUse[k]) {
        const Vec6 r = biasWalkFactor(X[k], X[k + 1]);
        Eigen::Matrix<double, 6, 9> Ji = Eigen::Matrix<double, 6, 9>::Zero(), Jj;
        Ji.rightCols<6>() = -Eigen::Matrix<double, 6, 6>::Identity();
        Jj = -Ji;
        segs.clear();
        segs.push_back({Ji, sbVar[k]});
        segs.push_back({Jj, sbVar[k + 1]});
        addFactorBlocks(Hs, b, segs, Eigen::MatrixXd(f.walkInfo[k].asDiagonal()), r);
      }
    }
    for (size_t q = 0; q < f.priorKf.size(); q++) {
      const int k = f.priorKf[q];
      Mat15 J;
      const Vec15 r = priorFactor(f.priorMean[q], X[k], &J);
      segs.clear();
      segs.push_back({J.leftCols<6>(), poseVar[k]});
      segs.push_back({J.rightCols<9>(), sbVar[k]});
      addFactorBlocks(Hs, b, segs, f.priorInfo[q], r);
    }

    // Reprojection.
    std::vector<BodyCamera> cams(nK);
    for (int k = 0; k < nK; k++) cams[k] = bodyCamera(f.R_cb, f.p_cb, X[k].R, X[k].p);
    std::vector<Eigen::Matrix<double, 6, 6>> Hcc(nK, Eigen::Matrix<double, 6, 6>::Zero());
    std::vector<Vec6> bc(nK, Vec6::Zero());
    std::vector<MatC6> Hlc(calFree ? nK : 0, MatC6::Zero(nC, 6));
    MatCC Hll = MatCC::Zero(nC, nC);
    VecC bl = VecC::Zero(nC);
    if (calFree) {
      std::fill(Hlp.begin(), Hlp.end(), MatC3::Zero(nC, 3));
      if (f.leverFree) {
        Hll.topLeftCorner<3, 3>() = f.leverInfo.asDiagonal();
        bl.head<3>() = f.leverInfo.cwiseProduct(f.p_cb - f.leverMean);
      }
      if (f.tdFree) {
        Hll(cTd, cTd) = f.tdInfo;
        bl[cTd] = f.tdInfo * f.tdShift;
      }
      if (f.focalFree) {
        Hll(cF, cF) = f.focalInfo;
        bl[cF] = f.focalInfo * (f.focalScale - 1);
      }
    }
    Mat2C Jcal(2, std::max(nC, 1));
    for (int i = 0; i < nO; i++) {
      const BAObs& o = p.obs[i];
      const int off = poseOff[o.cam];
      camOff[i] = -1;
      Vec2 r;
      Mat2x6 Jc;
      Mat2x3 Jp;
      BodyCamera tmp;
      const BodyCamera& cam = obsCamera(rs, f, X, cams, o, i, &tmp);
      if (!reprojFactor(f.K, cam, toE(p.pts[o.pt]), Vec2(o.px.x, o.px.y), kMinDepth,
                        &r, off >= 0 ? &Jc : nullptr, &Jp))
        continue;
      const Vec2 pred = r + Vec2(o.px.x, o.px.y);  // the predicted pixel (before scaling r)
      r *= is;
      Jp *= is;
      const double e = r.norm();
      const double w = cauchyAt(p, i) ? 1.0 / (1.0 + e * e / (f.h * f.h)) : e <= f.h ? 1.0 : f.h / e;
      Hpp[o.pt].noalias() += w * Jp.transpose() * Jp;
      bp[o.pt].noalias() += w * Jp.transpose() * r;
      if (calFree) {
        // X_c = R_cw X + t_cw with t_cw carrying + p_cb: d r / d p_cb = d proj / d X_c, and
        // Jp = d proj / d X_c * R_cw.
        const Mat2x3 Jl = Jp * cam.R_cw.transpose();
        if (f.leverFree) Jcal.leftCols<3>() = Jl;
        if (f.tdFree) {
          // The body at R Exp(omega dt), p + v dt: d X_c / d dt = -R_cb (omega x X_b) - R_cw v,
          // X_b the point in body axes (Jacobian at the shifted pose).
          const cv::Vec3d& wv = rs->omega[o.cam];
          const Vec3 Xb = f.R_cb.transpose() * (cam.R_cw * toE(p.pts[o.pt]) + cam.t_cw - f.p_cb);
          const Vec3 dXc = -f.R_cb * Vec3(wv[0], wv[1], wv[2]).cross(Xb) - cam.R_cw * X[o.cam].v;
          Jcal.col(cTd) = Jl * dXc;
        }
        if (f.focalFree)
          Jcal.col(cF) = is * Vec2((pred[0] - f.K.cx) / f.focalScale, (pred[1] - f.K.cy) / f.focalScale);
        const Mat2C Jk = Jcal.leftCols(nC);
        Hll.noalias() += w * Jk.transpose() * Jk;
        bl.noalias() += w * Jk.transpose() * r;
        Hlp[o.pt].noalias() += w * Jk.transpose() * Jp;
        if (off >= 0) Hlc[o.cam].noalias() += w * Jk.transpose() * (Jc * is);
      }
      if (off < 0) continue;
      Jc *= is;
      Hcc[o.cam].noalias() += w * Jc.transpose() * Jc;
      bc[o.cam].noalias() += w * Jc.transpose() * r;
      Hcp[i].noalias() = w * Jc.transpose() * Jp;
      camOff[i] = off;
    }
    for (int k = 0; k < nK; k++) {
      if (poseOff[k] < 0) continue;
      Hs.at(poseVar[k], poseVar[k]) += Hcc[k];
      b.segment<6>(poseOff[k]) += bc[k];
      if (calFree) Hs.at(lVar, poseVar[k]) += Hlc[k];
    }
    if (calFree) {
      Hs.at(lVar, lVar) += Hll;
      b.segment(lOff, nC) += bl;
    }
    VIBA_PROF({
      prof_->it.emplace_back();
      prof_->it.back().msLinearize = VIBA_MS(tIt0, std::chrono::steady_clock::now());
    });

    bool accepted = false;
    double gain = 0;
    {
      double gi = b.size() ? b.cwiseAbs().maxCoeff() : 0.0;
      for (const Vec3& v : bp) gi = std::max(gi, v.cwiseAbs().maxCoeff());
      res.gradInf = gi;
    }
    for (int attempt = 0; attempt < 8 && !accepted; attempt++) {
      VIBA_CLOCK(tA0);
      for (auto& B : slot) B.setZero();
      gv = b;
      MatCC Sll = MatCC::Zero(nC, nC);
      if (calFree) std::fill(Slc.begin(), Slc.end(), MatC6::Zero(nC, 6));
      for (int j = 0; j < nP; j++) {
        Mat3 Hd = Hpp[j];
        const double lam = covPass ? 0.0 : lambda;
        for (int a = 0; a < 3; a++) Hd(a, a) = Hd(a, a) * (1.0 + lam) + 1e-9;
        Hinv[j] = Hd.inverse();
        if (n == 0) continue;
        if (calFree) {
          const MatC3 Yl = Hlp[j] * Hinv[j];
          Sll.noalias() -= Yl * Hlp[j].transpose();
          gv.segment(lOff, nC) -= Yl * bp[j];
          for (int ia = start[j]; ia < start[j + 1]; ia++) {
            const int oi = ord[ia];
            if (camOff[oi] >= 0) Slc[p.obs[oi].cam].noalias() -= Yl * Hcp[oi].transpose();
          }
        }
        list.clear();
        listPos.clear();
        for (int ia = start[j]; ia < start[j + 1]; ia++)
          if (camOff[ord[ia]] >= 0) {
            list.push_back(ord[ia]);
            listPos.push_back(ia - start[j]);
          }
        Y.resize(list.size());
        for (size_t a = 0; a < list.size(); a++) {
          const int oa = camOff[list[a]];
          Y[a] = Hcp[list[a]] * Hinv[j];
          gv.segment<6>(oa) -= Y[a] * bp[j];
          const int pa = listPos[a], rowBase = pairStart[j] + pa * (pa + 1) / 2;
          for (size_t c = 0; c <= a; c++) {
            const int q = pairSlot[rowBase + listPos[c]];
            const int ka = p.obs[list[a]].cam, kc = p.obs[list[c]].cam;
            // Folded onto (newer, older): as is when a's pose comes later, else transposed.
            if (poseOff[ka] >= poseOff[kc]) slot[q].noalias() -= Y[a] * Hcp[list[c]].transpose();
            else slot[q].noalias() -= Hcp[list[c]] * Y[a].transpose();
          }
        }
      }
      // Assemble the lower triangle: general blocks, slots, damping on the diagonal.
      trip.clear();
      auto put = [&](int r, int c, const Eigen::MatrixXd& B) {
        const int ro = Hs.off[r], co = Hs.off[c];
        for (int jj = 0; jj < B.cols(); jj++)
          for (int ii = (r == c ? jj : 0); ii < B.rows(); ii++) trip.emplace_back(ro + ii, co + jj, B(ii, jj));
      };
      for (size_t q = 0; q < Hs.blocks.size(); q++) put(Hs.blockRC[q].first, Hs.blockRC[q].second, Hs.blocks[q]);
      for (size_t q = 0; q < slot.size(); q++) put(slotRC[q].first, slotRC[q].second, slot[q]);
      if (calFree) {
        put(lVar, lVar, Sll);
        for (int k = 0; k < nK; k++)
          if (poseVar[k] >= 0) put(lVar, poseVar[k], Slc[k]);
      }
      // Damping: vi_ba sets S(d, d) = H(d, d) * (1 + lambda) + 1e-9, i.e. adds H(d, d) * lambda
      // + 1e-9 to the Schur-reduced diagonal; H's diagonal lives in the general blocks.
      for (size_t q = 0; q < Hs.blocks.size(); q++) {
        const int r = Hs.blockRC[q].first;
        if (r != Hs.blockRC[q].second) continue;
        for (int d = 0; d < Hs.size[r]; d++)
          trip.emplace_back(Hs.off[r] + d, Hs.off[r] + d, Hs.blocks[q](d, d) * (covPass ? 0.0 : lambda) + 1e-9);
      }
      Ssp.setFromTriplets(trip.begin(), trip.end());
      VIBA_CLOCK(tA1);
      VIBA_PROF({
        prof_->it.back().msSchur += VIBA_MS(tA0, tA1);
        prof_->it.back().attempts++;
      });
      if (n > 0) {
        const bool factored = llt.compute(Ssp);
        if (covPass) {
          if (factored) {
            std::vector<int> idx;
            lever->covNames.clear();
            const char* ln[3] = {"lever x", "lever y", "lever z"};
            for (int a = 0; a < nC; a++) {
              idx.push_back(lOff + a);
              lever->covNames.push_back(f.leverFree && a < 3 ? ln[a] : (f.tdFree && a == cTd) ? "td" : "focal");
            }
            if (gOff >= 0)
              for (int a = 0; a < 2; a++) {
                idx.push_back(gOff + a);
                lever->covNames.push_back(a == 0 ? "gravity tilt 1" : "gravity tilt 2");
              }
            lever->cov = cv::Mat::zeros((int)idx.size(), (int)idx.size(), CV_64F);
            for (size_t a = 0; a < idx.size(); a++) {
              Eigen::VectorXd e = Eigen::VectorXd::Zero(n);
              e[idx[a]] = 1;
              const Eigen::VectorXd col = llt.solve(e);
              for (size_t c = 0; c < idx.size(); c++) lever->cov.at<double>((int)c, (int)a) = col[idx[c]];
            }
            auto sd = [&](int a) { return std::sqrt(std::max(0.0, lever->cov.at<double>(a, a))); };
            if (f.leverFree)
              for (int a = 0; a < 3; a++) lever->sigma[a] = sd(a);
            if (f.tdFree) lever->tdSigma = sd(cTd);
            if (f.focalFree) lever->focalSigma = sd(cF);
          }
          covDone = true;
          break;
        }
        if (!factored) {
          lambda *= 10;
          continue;
        }
        dx = llt.solve(-gv);
        if (!dx.allFinite()) {
          lambda *= 10;
          continue;
        }
      }

      VIBA_CLOCK(tA2);
      VIBA_PROF(prof_->it.back().msFactor += VIBA_MS(tA1, tA2));
      candX = X;
      for (int k = 0; k < nK; k++) {
        Vec15 d = Vec15::Zero();
        if (poseOff[k] >= 0) d.head<6>() = dx.segment<6>(poseOff[k]);
        if (sbOff[k] >= 0) d.tail<9>() = dx.segment<9>(sbOff[k]);
        candX[k] = retract(X[k], d);
      }
      Mat3 candRwg = R_wg;
      if (gOff >= 0)
        candRwg = R_wg * imu_math::expSO3(Vec3(dx[gOff], dx[gOff + 1], 0));
      candPts = p.pts;
      for (int j = 0; j < nP; j++) {
        Vec3 v = bp[j];
        for (int ia = start[j]; ia < start[j + 1]; ia++) {
          const int oi = ord[ia];
          if (camOff[oi] >= 0) v += Hcp[oi].transpose() * dx.segment<6>(camOff[oi]);
        }
        if (calFree) v += Hlp[j].transpose() * dx.segment(lOff, nC);
        candPts[j] -= toCv(Vec3(Hinv[j] * v));
      }
      Factors fc;
      const Factors* fe = &f;
      if (calFree) {
        fc = f;
        if (f.leverFree) fc.p_cb = f.p_cb + dx.segment<3>(lOff);
        if (f.tdFree) fc.tdShift = f.tdShift + dx[lOff + cTd];
        if (f.focalFree) {
          fc.focalScale = f.focalScale + dx[lOff + cF];
          fc.K.fx = Knom.fx * fc.focalScale;
          fc.K.fy = Knom.fy * fc.focalScale;
        }
        fe = &fc;
      }

      VIBA_CLOCK(tA3);
      VIBA_PROF(prof_->it.back().msUpdate += VIBA_MS(tA2, tA3));
      const Costs next = evalCost(p, *fe, candX, candRwg, candPts, rs);
      VIBA_PROF(prof_->it.back().msCost += VIBA_MS(tA3, std::chrono::steady_clock::now()));
      if (next.total() < cur.total()) {
        gain = (cur.total() - next.total()) / std::max(cur.total(), 1e-12);
        cur = next;
        X.swap(candX);
        p.pts.swap(candPts);
        R_wg = candRwg;
        if (calFree) f = fc;
        lambda = std::max(lambda / 5.0, 1e-9);
        accepted = true;
        res.stepInf = dx.size() ? dx.cwiseAbs().maxCoeff() : 0.0;
      } else {
        lambda *= 5.0;
      }
    }
    if (covPass) {
      VIBA_PROF(prof_->it.pop_back());
      break;
    }
    (void)covDone;
    res.iterations = it + 1;
    VIBA_PROF(prof_->it.back().cost = cur.total());
    // Stricter than ba.cpp's 1e-4: the inertial cost is orders of magnitude smaller than the
    // reprojection cost, so a relative test that loose can stop before the IMU terms settle.
    const bool stop = !accepted || gain < viBASparseStopGain() || it + 1 >= maxIterations;
    res.lastGain = gain;
    res.stopReason = !accepted ? 2 : gain < viBASparseStopGain() ? 1 : it + 1 >= maxIterations ? 3 : 0;
    if (stop && calFree && n > 0) {
      covPass = true;
      continue;
    }
    if (!accepted || gain < viBASparseStopGain()) break;
  }

  VIBA_CLOCK(tF0);
  if (f.leverFree) {
    p.imu.p_cam_imu = toCv(f.p_cb);  // the camera poses below use the estimated lever arm
  }
  if (lever) {
    lever->td = f.tdShift;
    lever->focalScale = f.focalScale;
  }
  if (f.focalFree) p.K = f.K;
  for (int k = 0; k < nK; k++) {
    ViKeyframe& kf = p.kfs[k];
    kf.pose = cameraPoseFromBody(toCv(X[k].R), toCv(X[k].p), p.imu);
    kf.v = toCv(X[k].v);
    kf.bg = toCv(X[k].bg);
    kf.ba = toCv(X[k].ba);
  }
  p.gravity = toCv(gravityFromRwg(R_wg, f.G, nullptr));
  for (int k = 0; k < nI; k++) {
    ImuPreintegration& pre = p.preint[k];
    if (pre.valid() && pre.needsRepropagation(p.kfs[k].bg, p.kfs[k].ba)) {
      pre.repropagate(p.kfs[k].bg, p.kfs[k].ba);
      res.repropagated++;
    }
  }
  res.finalCost = cur.total();
  res.reprojCost = cur.reproj;
  res.imuCost = cur.imu;
  res.biasCost = cur.bias;
  res.priorCost = cur.prior;
  VIBA_PROF(prof_->msFinal += VIBA_MS(tF0, std::chrono::steady_clock::now()));
  return res;
}

}  // namespace sfm
