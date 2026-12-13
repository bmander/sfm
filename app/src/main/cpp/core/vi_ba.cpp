#include "vi_ba.hpp"

#include <algorithm>
#include <cmath>

#include "vi_ba_profile.hpp"  // timers: nothing unless SFM_VIBA_PROFILE (host tool only)
#include "vi_factors.hpp"

namespace sfm {

ViPrior ViPrior::biases(int kf, const cv::Vec3d& bg, const cv::Vec3d& ba, double sigmaG,
                        double sigmaA) {
  ViPrior p;
  p.kf = kf;
  p.bg = bg;
  p.ba = ba;
  for (int i = 0; i < 3; i++) {
    p.information(9 + i, 9 + i) = 1.0 / (sigmaG * sigmaG);
    p.information(12 + i, 12 + i) = 1.0 / (sigmaA * sigmaA);
  }
  return p;
}

namespace {

using namespace vi;
using imu_math::toCv;
using imu_math::toE;

const double kMinDepth = 1e-6;

inline double rho(double e2, double h) {
  double e = std::sqrt(e2);
  return e <= h ? 0.5 * e2 : h * (e - 0.5 * h);
}

struct Factors {
  Mat3 R_cb;
  Vec3 p_cb;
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

Costs evalCost(const ViBAProblem& p, const Factors& f, const std::vector<NavState>& X,
               const Mat3& R_wg, const std::vector<cv::Vec3d>& pts) {
  Costs c;
  // A point behind a camera costs as much as a 10 x Huber-width miss (as in ba.cpp).
  const double behind = rho(100 * f.h * f.h, f.h);
  const double is2 = 1.0 / (f.sigma * f.sigma);
  std::vector<BodyCamera> cams(X.size());
  for (size_t k = 0; k < X.size(); k++) cams[k] = bodyCamera(f.R_cb, f.p_cb, X[k].R, X[k].p);
  for (const BAObs& o : p.obs) {
    Vec2 r;
    if (!reprojFactor(p.K, cams[o.cam], toE(pts[o.pt]), Vec2(o.px.x, o.px.y), kMinDepth, &r,
                      nullptr, nullptr)) {
      c.reproj += behind;
      continue;
    }
    c.reproj += rho(r.squaredNorm() * is2, f.h);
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
  return c;
}

// Adds J^T W J and J^T W r of one factor into the dense system; J is split column-wise into
// segments, each belonging to one variable block (offset -1: that block is fixed).
struct Seg {
  Eigen::MatrixXd J;
  int off;
};
void addFactor(Eigen::MatrixXd& H, Eigen::VectorXd& b, const std::vector<Seg>& segs,
               const Eigen::MatrixXd& W, const Eigen::VectorXd& r) {
  for (const Seg& sa : segs) {
    if (sa.off < 0) continue;
    const Eigen::MatrixXd JtW = sa.J.transpose() * W;
    b.segment(sa.off, sa.J.cols()) += JtW * r;
    for (const Seg& sb : segs) {
      if (sb.off < 0) continue;
      H.block(sa.off, sb.off, sa.J.cols(), sb.J.cols()) += JtW * sb.J;
    }
  }
}

}  // namespace

ViBAResult viBundleAdjust(ViBAProblem& p, int maxIterations) {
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
  f.R_cb = toE(p.imu.R_cam_imu);
  f.p_cb = toE(p.imu.p_cam_imu);
  f.G = cv::norm(p.gravity);
  if (!(f.G > 0)) f.G = p.imu.gravity;
  f.sigma = p.pixelSigma > 0 ? p.pixelSigma : 1.0;
  f.h = p.huber / f.sigma;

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

  std::vector<Mat3> Hpp(nP), Hinv(nP);
  std::vector<Vec3> bp(nP);
  std::vector<Eigen::Matrix<double, 6, 3>> Hcp(nO);
  std::vector<int> camOff(nO);  // pose block of the observing camera, -1 if fixed or unusable
  std::vector<int> list;        // scratch: a point's observations that touch a free pose
  std::vector<Eigen::Matrix<double, 6, 3>> Y;  // scratch: Hcp * Hpp^-1 for those

  Costs cur = evalCost(p, f, X, R_wg, p.pts);
  res.initialCost = cur.total();
  double lambda = 1e-3;
  Eigen::MatrixXd H(n, n), S(n, n);
  Eigen::VectorXd b(n), gv(n), dx(n);
  std::vector<NavState> candX;
  std::vector<cv::Vec3d> candPts;
  const double is = 1.0 / f.sigma;
  VIBA_PROF({
    prof_->n = n;
    prof_->factorFlops = (double)n * n * n / 3;
    for (int j = 0; j < nP; j++) prof_->schurProducts += 0.5 * (start[j + 1] - start[j]) * (start[j + 1] - start[j] + 1);
    prof_->msSetup += VIBA_MS(tSetup0, std::chrono::steady_clock::now());
  });

  for (int it = 0; it < maxIterations; it++) {
    VIBA_CLOCK(tIt0);
    H.setZero();
    b.setZero();
    std::fill(Hpp.begin(), Hpp.end(), Mat3::Zero());
    std::fill(bp.begin(), bp.end(), Vec3::Zero());

    // Inertial factors.
    Mat3x2 dg;
    const Vec3 g = gravityFromRwg(R_wg, f.G, &dg);
    std::vector<Seg> segs;
    for (int k = 0; k + 1 < nK; k++) {
      if (f.imuUse[k]) {
        Vec9 r;
        Mat9x15 Ji, Jj;
        Mat9x3 Jg;
        imuFactor(p.preint[k], X[k], X[k + 1], g, &r, &Ji, &Jj, &Jg);
        segs.clear();
        segs.push_back({Ji.leftCols<6>(), poseOff[k]});
        segs.push_back({Ji.rightCols<9>(), sbOff[k]});
        segs.push_back({Jj.leftCols<6>(), poseOff[k + 1]});
        segs.push_back({Jj.rightCols<9>(), sbOff[k + 1]});
        segs.push_back({Jg * dg, gOff});
        addFactor(H, b, segs, f.imuInfo[k], r);
      }
      if (f.walkUse[k]) {
        // Speed-bias block is [v, bg, ba]: the walk touches its last 6 columns.
        const Vec6 r = biasWalkFactor(X[k], X[k + 1]);
        Eigen::Matrix<double, 6, 9> Ji = Eigen::Matrix<double, 6, 9>::Zero(), Jj;
        Ji.rightCols<6>() = -Eigen::Matrix<double, 6, 6>::Identity();
        Jj = -Ji;
        segs.clear();
        segs.push_back({Ji, sbOff[k]});
        segs.push_back({Jj, sbOff[k + 1]});
        addFactor(H, b, segs, Eigen::MatrixXd(f.walkInfo[k].asDiagonal()), r);
      }
    }
    for (size_t q = 0; q < f.priorKf.size(); q++) {
      const int k = f.priorKf[q];
      Mat15 J;
      const Vec15 r = priorFactor(f.priorMean[q], X[k], &J);
      segs.clear();
      segs.push_back({J.leftCols<6>(), poseOff[k]});
      segs.push_back({J.rightCols<9>(), sbOff[k]});
      addFactor(H, b, segs, f.priorInfo[q], r);
    }

    // Reprojection (iteratively reweighted Huber, as in ba.cpp). Camera blocks are summed in
    // fixed-size storage and added to H once.
    std::vector<BodyCamera> cams(nK);
    for (int k = 0; k < nK; k++) cams[k] = bodyCamera(f.R_cb, f.p_cb, X[k].R, X[k].p);
    std::vector<Eigen::Matrix<double, 6, 6>> Hcc(nK, Eigen::Matrix<double, 6, 6>::Zero());
    std::vector<Vec6> bc(nK, Vec6::Zero());
    for (int i = 0; i < nO; i++) {
      const BAObs& o = p.obs[i];
      const int off = poseOff[o.cam];
      camOff[i] = -1;
      Vec2 r;
      Mat2x6 Jc;
      Mat2x3 Jp;
      if (!reprojFactor(p.K, cams[o.cam], toE(p.pts[o.pt]), Vec2(o.px.x, o.px.y), kMinDepth,
                        &r, off >= 0 ? &Jc : nullptr, &Jp))
        continue;
      r *= is;
      Jp *= is;
      const double e = r.norm();
      const double w = e <= f.h ? 1.0 : f.h / e;
      Hpp[o.pt].noalias() += w * Jp.transpose() * Jp;
      bp[o.pt].noalias() += w * Jp.transpose() * r;
      if (off < 0) continue;
      Jc *= is;
      Hcc[o.cam].noalias() += w * Jc.transpose() * Jc;
      bc[o.cam].noalias() += w * Jc.transpose() * r;
      Hcp[i].noalias() = w * Jc.transpose() * Jp;
      camOff[i] = off;
    }
    for (int k = 0; k < nK; k++) {
      if (poseOff[k] < 0) continue;
      H.block<6, 6>(poseOff[k], poseOff[k]) += Hcc[k];
      b.segment<6>(poseOff[k]) += bc[k];
    }
    VIBA_PROF({
      prof_->it.emplace_back();
      prof_->it.back().msLinearize = VIBA_MS(tIt0, std::chrono::steady_clock::now());
    });

    bool accepted = false;
    double gain = 0;
    for (int attempt = 0; attempt < 8 && !accepted; attempt++) {
      VIBA_CLOCK(tA0);
      S = H;
      for (int d = 0; d < n; d++) S(d, d) = H(d, d) * (1.0 + lambda) + 1e-9;
      gv = b;
      for (int j = 0; j < nP; j++) {
        Mat3 Hd = Hpp[j];
        for (int a = 0; a < 3; a++) Hd(a, a) = Hd(a, a) * (1.0 + lambda) + 1e-9;
        Hinv[j] = Hd.inverse();
        if (n == 0) continue;
        list.clear();
        for (int ia = start[j]; ia < start[j + 1]; ia++)
          if (camOff[ord[ia]] >= 0) list.push_back(ord[ia]);
        Y.resize(list.size());
        for (size_t a = 0; a < list.size(); a++) {
          const int oa = camOff[list[a]];
          Y[a] = Hcp[list[a]] * Hinv[j];
          gv.segment<6>(oa) -= Y[a] * bp[j];
          // Lower triangle only: blocks (oa, ob) with ob <= oa.
          for (size_t c = 0; c <= a; c++)
            S.block<6, 6>(oa, camOff[list[c]]).noalias() -= Y[a] * Hcp[list[c]].transpose();
        }
      }
      VIBA_CLOCK(tA1);
      VIBA_PROF({
        prof_->it.back().msSchur += VIBA_MS(tA0, tA1);
        prof_->it.back().attempts++;
      });
      if (n > 0) {
        Eigen::LLT<Eigen::MatrixXd> llt(S);
        if (llt.info() != Eigen::Success) {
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
        candPts[j] -= toCv(Vec3(Hinv[j] * v));
      }

      VIBA_CLOCK(tA3);
      VIBA_PROF(prof_->it.back().msUpdate += VIBA_MS(tA2, tA3));
      const Costs next = evalCost(p, f, candX, candRwg, candPts);
      VIBA_PROF(prof_->it.back().msCost += VIBA_MS(tA3, std::chrono::steady_clock::now()));
      if (next.total() < cur.total()) {
        gain = (cur.total() - next.total()) / std::max(cur.total(), 1e-12);
        cur = next;
        X.swap(candX);
        p.pts.swap(candPts);
        R_wg = candRwg;
        lambda = std::max(lambda / 5.0, 1e-9);
        accepted = true;
      } else {
        lambda *= 5.0;
      }
    }
    res.iterations = it + 1;
    VIBA_PROF(prof_->it.back().cost = cur.total());
    // Stricter than ba.cpp's 1e-4: the inertial cost is orders of magnitude smaller than the
    // reprojection cost, so a relative test that loose can stop before the IMU terms settle.
    if (!accepted || gain < 1e-5) break;
  }

  VIBA_CLOCK(tF0);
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
