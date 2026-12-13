#include "ba.hpp"

#include <algorithm>
#include <cmath>

namespace sfm {
namespace {

typedef cv::Matx<double, 2, 3> M23;
typedef cv::Matx<double, 2, 6> M26;
typedef cv::Matx<double, 6, 6> M66;
typedef cv::Matx<double, 6, 3> M63;
typedef cv::Vec<double, 6> V6;

const double kMinDepth = 1e-6;

inline double rho(double e2, double h) {
  double e = std::sqrt(e2);
  return e <= h ? 0.5 * e2 : h * (e - 0.5 * h);
}

inline cv::Matx33d skew(const cv::Vec3d& v) {
  return cv::Matx33d(0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0);
}

cv::Matx33d expSO3(const cv::Vec3d& w) {
  double th = cv::norm(w);
  if (th < 1e-12) return cv::Matx33d::eye() + skew(w);
  cv::Matx33d Kx = skew(w * (1.0 / th));
  return cv::Matx33d::eye() + std::sin(th) * Kx + (1.0 - std::cos(th)) * (Kx * Kx);
}

double totalCost(const BAProblem& p, const std::vector<Pose>& cams,
                 const std::vector<cv::Vec3d>& pts) {
  const double h = p.huber;
  // A point behind a camera costs as much as a 10 x Huber-width miss, so the optimiser never
  // prefers to push points through the image plane.
  const double behind = rho(100 * h * h, h);
  double c = 0;
  for (const BAObs& o : p.obs) {
    const Pose& cam = cams[o.cam];
    cv::Vec3d X = cam.R * pts[o.pt] + cam.t;
    if (X[2] < kMinDepth) {
      c += behind;
      continue;
    }
    double du = p.K.fx * X[0] / X[2] + p.K.cx - o.px.x;
    double dv = p.K.fy * X[1] / X[2] + p.K.cy - o.px.y;
    c += rho(du * du + dv * dv, h);
  }
  return c;
}

}  // namespace

BAResult bundleAdjust(BAProblem& p, int maxIterations) {
  BAResult res;
  const int nC = (int)p.cams.size(), nP = (int)p.pts.size(), nO = (int)p.obs.size();
  if (nO == 0 || nP == 0) return res;

  std::vector<int> freeIdx(nC, -1);
  int nF = 0;
  for (int c = 0; c < nC; c++)
    if (!p.camFixed[c]) freeIdx[c] = nF++;

  // Observations grouped by point (counting sort).
  std::vector<int> start(nP + 1, 0);
  for (const BAObs& o : p.obs) start[o.pt + 1]++;
  for (int j = 0; j < nP; j++) start[j + 1] += start[j];
  std::vector<int> ord(nO);
  {
    std::vector<int> fill(start.begin(), start.end() - 1);
    for (int i = 0; i < nO; i++) ord[fill[p.obs[i].pt]++] = i;
  }

  std::vector<M66> Hcc(nF);
  std::vector<V6> bc(nF);
  std::vector<cv::Matx33d> Hpp(nP), Hinv(nP);
  std::vector<cv::Vec3d> bp(nP);
  std::vector<M63> Hcp(nO);
  std::vector<char> useCam(nO);  // observation contributes a camera block

  const double h = p.huber;
  double lambda = 1e-3;
  double cur = totalCost(p, p.cams, p.pts);
  res.initialCost = res.finalCost = cur;

  const int n6 = 6 * nF;
  cv::Mat S, g, dc;
  std::vector<Pose> candCams;
  std::vector<cv::Vec3d> candPts;

  for (int it = 0; it < maxIterations; it++) {
    std::fill(Hcc.begin(), Hcc.end(), M66::zeros());
    std::fill(bc.begin(), bc.end(), V6::all(0));
    std::fill(Hpp.begin(), Hpp.end(), cv::Matx33d::zeros());
    std::fill(bp.begin(), bp.end(), cv::Vec3d(0, 0, 0));

    for (int i = 0; i < nO; i++) {
      const BAObs& o = p.obs[i];
      const Pose& cam = p.cams[o.cam];
      useCam[i] = 0;
      cv::Vec3d X = cam.R * p.pts[o.pt] + cam.t;
      if (X[2] < kMinDepth) continue;
      double iz = 1.0 / X[2];
      cv::Vec2d r(p.K.fx * X[0] * iz + p.K.cx - o.px.x, p.K.fy * X[1] * iz + p.K.cy - o.px.y);
      double e = cv::norm(r);
      double w = e <= h ? 1.0 : h / e;
      M23 Jpr(p.K.fx * iz, 0, -p.K.fx * X[0] * iz * iz, 0, p.K.fy * iz, -p.K.fy * X[1] * iz * iz);
      M23 Jp = Jpr * cam.R;
      Hpp[o.pt] += w * (Jp.t() * Jp);
      bp[o.pt] += w * (Jp.t() * r);
      int k = freeIdx[o.cam];
      if (k < 0) continue;
      // Left perturbation: Xc' = exp(dw) * Xc + dt, so dXc/d(dw, dt) = [-[Xc]x, I].
      M23 Jw = Jpr * (-1.0 * skew(X));
      M26 Jc;
      for (int a = 0; a < 2; a++)
        for (int b = 0; b < 3; b++) {
          Jc(a, b) = Jw(a, b);
          Jc(a, b + 3) = Jpr(a, b);
        }
      Hcc[k] += w * (Jc.t() * Jc);
      bc[k] += w * (Jc.t() * r);
      Hcp[i] = w * (Jc.t() * Jp);
      useCam[i] = 1;
    }

    bool accepted = false;
    double gain = 0;
    for (int attempt = 0; attempt < 8 && !accepted; attempt++) {
      if (nF > 0) {
        S = cv::Mat::zeros(n6, n6, CV_64F);
        g = cv::Mat::zeros(n6, 1, CV_64F);
        for (int k = 0; k < nF; k++) {
          for (int a = 0; a < 6; a++) {
            double* row = S.ptr<double>(6 * k + a) + 6 * k;
            for (int b = 0; b < 6; b++) row[b] = Hcc[k](a, b);
            row[a] = Hcc[k](a, a) * (1.0 + lambda) + 1e-9;
            g.at<double>(6 * k + a) = bc[k][a];
          }
        }
      }
      for (int j = 0; j < nP; j++) {
        cv::Matx33d H = Hpp[j];
        for (int a = 0; a < 3; a++) H(a, a) = H(a, a) * (1.0 + lambda) + 1e-9;
        Hinv[j] = H.inv();
        if (nF == 0) continue;
        for (int ia = start[j]; ia < start[j + 1]; ia++) {
          int oa = ord[ia];
          if (!useCam[oa]) continue;
          int ka = freeIdx[p.obs[oa].cam];
          M63 Y = Hcp[oa] * Hinv[j];
          cv::Vec<double, 6> yb = Y * bp[j];
          for (int a = 0; a < 6; a++) g.at<double>(6 * ka + a) -= yb[a];
          for (int ib = start[j]; ib < start[j + 1]; ib++) {
            int ob = ord[ib];
            if (!useCam[ob]) continue;
            int kb = freeIdx[p.obs[ob].cam];
            M66 blk = Y * Hcp[ob].t();
            for (int a = 0; a < 6; a++) {
              double* row = S.ptr<double>(6 * ka + a) + 6 * kb;
              for (int b = 0; b < 6; b++) row[b] -= blk(a, b);
            }
          }
        }
      }
      if (nF > 0) {
        if (!cv::solve(S, -g, dc, cv::DECOMP_CHOLESKY)) {
          lambda *= 10;
          continue;
        }
      }

      candCams = p.cams;
      candPts = p.pts;
      for (int c = 0; c < nC; c++) {
        int k = freeIdx[c];
        if (k < 0) continue;
        const double* d = dc.ptr<double>(6 * k);
        cv::Matx33d dR = expSO3(cv::Vec3d(d[0], d[1], d[2]));
        candCams[c].R = dR * p.cams[c].R;
        candCams[c].t = dR * p.cams[c].t + cv::Vec3d(d[3], d[4], d[5]);
      }
      for (int j = 0; j < nP; j++) {
        cv::Vec3d v = bp[j];
        for (int ia = start[j]; ia < start[j + 1]; ia++) {
          int oa = ord[ia];
          if (!useCam[oa]) continue;
          const double* d = dc.ptr<double>(6 * freeIdx[p.obs[oa].cam]);
          v += Hcp[oa].t() * V6(d[0], d[1], d[2], d[3], d[4], d[5]);
        }
        candPts[j] -= Hinv[j] * v;
      }

      double next = totalCost(p, candCams, candPts);
      if (next < cur) {
        gain = (cur - next) / std::max(cur, 1e-12);
        cur = next;
        p.cams.swap(candCams);
        p.pts.swap(candPts);
        lambda = std::max(lambda / 5.0, 1e-9);
        accepted = true;
      } else {
        lambda *= 5.0;
      }
    }
    res.iterations = it + 1;
    if (!accepted || gain < 1e-4) break;
  }
  res.finalCost = cur;
  return res;
}

}  // namespace sfm
