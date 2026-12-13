#include "calba.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace calba {
namespace {

typedef cv::Matx<double, 2, 3> M23;
typedef cv::Matx<double, 3, 3> M33;

cv::Matx33d skew(const cv::Vec3d& v) { return cv::Matx33d(0, -v[2], v[1], v[2], 0, -v[0], -v[1], v[0], 0); }

cv::Matx33d expSO3(const cv::Vec3d& w) {
  const double th = cv::norm(w);
  if (th < 1e-12) return cv::Matx33d::eye() + skew(w);
  const cv::Matx33d K = skew(w * (1.0 / th));
  return cv::Matx33d::eye() + std::sin(th) * K + (1.0 - std::cos(th)) * (K * K);
}

struct Ob {
  int cam, pt;
  cv::Point2d px;
};

struct Problem {
  sfm::Intrinsics K0;
  bool freeK1 = false;
  std::vector<sfm::Pose> cams;
  std::vector<int> freeIdx;  // per camera: index among the free ones, or -1
  std::vector<cv::Vec3d> pts;
  std::vector<Ob> obs;
  int gaugeCam = 0, scaleCam = 0;
  double scaleDist = 1, scaleW = 1;
  double huber = 1.5;
};

struct Intr {
  double s = 1, k1 = 0;
};

// Residual and Jacobians of one observation. Returns false behind the camera.
bool project(const Problem& p, const Intr& in, const sfm::Pose& cam, const cv::Vec3d& X, const cv::Point2d& px,
             cv::Vec2d* r, M23* Jpr, cv::Vec2d* Js, cv::Vec2d* Jk, cv::Vec3d* Xc) {
  const cv::Vec3d C = cam.R * X + cam.t;
  if (C[2] < 1e-6) return false;
  const double iz = 1 / C[2], x = C[0] * iz, y = C[1] * iz, r2 = x * x + y * y, d = 1 + in.k1 * r2;
  const double F = in.s * p.K0.fx, G = in.s * p.K0.fy;
  (*r)[0] = F * x * d + p.K0.cx - px.x;
  (*r)[1] = G * y * d + p.K0.cy - px.y;
  if (Jpr) {
    const cv::Matx22d Juv(F * (d + 2 * in.k1 * x * x), F * 2 * in.k1 * x * y, G * 2 * in.k1 * x * y,
                          G * (d + 2 * in.k1 * y * y));
    const M23 Jxy(iz, 0, -x * iz, 0, iz, -y * iz);
    *Jpr = Juv * Jxy;
    *Js = cv::Vec2d(p.K0.fx * x * d, p.K0.fy * y * d);
    *Jk = cv::Vec2d(F * x * r2, G * y * r2);
    *Xc = C;
  }
  return true;
}

double huberRho(double e2, double h) {
  const double e = std::sqrt(e2);
  return e <= h ? 0.5 * e2 : h * (e - 0.5 * h);
}

double cost(const Problem& p, const Intr& in, const std::vector<sfm::Pose>& cams, const std::vector<cv::Vec3d>& pts) {
  double c = 0;
  cv::Vec2d r;
  for (const Ob& o : p.obs) {
    if (!project(p, in, cams[o.cam], pts[o.pt], o.px, &r, nullptr, nullptr, nullptr, nullptr)) {
      c += huberRho(100 * p.huber * p.huber, p.huber);
      continue;
    }
    c += huberRho(r.dot(r), p.huber);
  }
  const cv::Vec3d C0 = -(cams[p.gaugeCam].R.t() * cams[p.gaugeCam].t), C1 = -(cams[p.scaleCam].R.t() * cams[p.scaleCam].t);
  const double rs = p.scaleW * (cv::norm(C1 - C0) - p.scaleDist);
  return c + 0.5 * rs * rs;
}

}  // namespace

Result selfCalibrate(const sfm::Intrinsics& K0, const std::vector<sfm::Pose>& keyframes,
                     const std::vector<sfm::Scanner::MapObservation>& map, bool freeK1, int first, int last) {
  Result res;
  Problem p;
  p.K0 = K0;
  p.freeK1 = freeK1;
  p.huber = 1.5 * K0.fx / 441.0;  // about 1.5 px at 640 wide
  first = std::max(0, first);
  last = std::min((int)keyframes.size() - 1, last);
  if (last - first < 3) return res;
  std::vector<int> camOf(keyframes.size(), -1);
  for (int k = first; k <= last; k++) {
    camOf[k] = (int)p.cams.size();
    p.cams.push_back(keyframes[k]);
  }
  // On the synthetic scenes the fit comes out 0.5-0.9% low although the tracked observations
  // show no radial or displacement bias against the truth (scenario.cpp prints that check), and
  // started from the true poses it goes to the same value. Keeping only each point's first 3 or
  // 5 observations did not remove it (gentle 0.983 and 0.987), so long tracks' drift is not
  // the cause.
  for (const auto& m : map) {
    std::vector<Ob> o;
    for (const auto& ob : m.obs)
      if (ob.first >= 0 && ob.first < (int)camOf.size() && camOf[ob.first] >= 0)
        o.push_back({camOf[ob.first], (int)p.pts.size(), cv::Point2d(ob.second)});
    if (o.size() < 2) continue;
    p.pts.push_back(m.X);
    p.obs.insert(p.obs.end(), o.begin(), o.end());
  }
  const int nC = (int)p.cams.size(), nP = (int)p.pts.size(), nO = (int)p.obs.size();
  // Cameras with few observations are held (they would only add near-singular blocks).
  std::vector<int> perCam(nC, 0);
  for (const Ob& o : p.obs) perCam[o.cam]++;
  p.gaugeCam = 0;
  p.scaleCam = nC - 1;
  while (p.scaleCam > 1 && perCam[p.scaleCam] < 20) p.scaleCam--;
  p.freeIdx.assign(nC, -1);
  int nF = 0;
  for (int c = 1; c < nC; c++)
    if (perCam[c] >= 20) p.freeIdx[c] = nF++;
  {
    const cv::Vec3d C0 = -(p.cams[0].R.t() * p.cams[0].t), C1 = -(p.cams[p.scaleCam].R.t() * p.cams[p.scaleCam].t);
    p.scaleDist = cv::norm(C1 - C0);
    if (p.scaleDist < 1e-9 || p.freeIdx[p.scaleCam] < 0) return res;
    p.scaleW = 1e4 / p.scaleDist;  // stiff: 1e-4 of the baseline costs 1/2
  }
  const int ni = freeK1 ? 2 : 1, n = 6 * nF + ni, iS = 6 * nF;
  res.cams = nC;
  res.points = nP;
  res.obs = nO;

  std::vector<int> start(nP + 1, 0), ord(nO);
  for (const Ob& o : p.obs) start[o.pt + 1]++;
  for (int j = 0; j < nP; j++) start[j + 1] += start[j];
  {
    std::vector<int> fill(start.begin(), start.end() - 1);
    for (int i = 0; i < nO; i++) ord[fill[p.obs[i].pt]++] = i;
  }

  Intr in;
  auto rmsOf = [&](const Intr& q) {
    double s = 0;
    int m = 0;
    cv::Vec2d r;
    for (const Ob& o : p.obs)
      if (project(p, q, p.cams[o.cam], p.pts[o.pt], o.px, &r, nullptr, nullptr, nullptr, nullptr) &&
          r.dot(r) < 9 * p.huber * p.huber) {
        s += r.dot(r);
        m++;
      }
    return m ? std::sqrt(s / m) : 0.0;
  };
  res.rms0 = rmsOf(in);

  // Per observation: the "side" Jacobian (free camera's 6 and the intrinsics), stored with
  // weight folded in as Hsp = w Js^T Jp (m x 3) and the side indices.
  struct Side {
    int m = 0;  // 0: no contribution (behind the camera)
    int idx[8];
    double H[8][3];  // w Js^T Jp
  };
  std::vector<Side> side(nO);
  std::vector<M33> Hpp(nP), Hinv(nP);
  std::vector<cv::Vec3d> bp(nP);
  cv::Mat S0(n, n, CV_64F), g0(n, 1, CV_64F), S, g, dx;
  double lambda = 1e-4;
  double cur = cost(p, in, p.cams, p.pts);
  const double h = p.huber;

  auto build = [&]() {
    S0.setTo(0);
    g0.setTo(0);
    std::fill(Hpp.begin(), Hpp.end(), M33::zeros());
    std::fill(bp.begin(), bp.end(), cv::Vec3d(0, 0, 0));
    for (int i = 0; i < nO; i++) {
      const Ob& o = p.obs[i];
      const sfm::Pose& cam = p.cams[o.cam];
      cv::Vec2d r, Js, Jk;
      M23 Jpr;
      cv::Vec3d Xc;
      Side& sd = side[i];
      sd.m = 0;
      if (!project(p, in, cam, p.pts[o.pt], o.px, &r, &Jpr, &Js, &Jk, &Xc)) continue;
      const double e = cv::norm(r), w = e <= h ? 1.0 : h / e;
      const M23 Jp = Jpr * cam.R;
      Hpp[o.pt] += w * (Jp.t() * Jp);
      bp[o.pt] += w * (Jp.t() * r);
      // Side columns.
      cv::Vec2d cols[8];
      int m = 0;
      const int k = p.freeIdx[o.cam];
      if (k >= 0) {
        const M23 Jw = Jpr * (-1.0 * skew(Xc));
        for (int b = 0; b < 3; b++) {
          cols[m] = cv::Vec2d(Jw(0, b), Jw(1, b));
          sd.idx[m++] = 6 * k + b;
        }
        for (int b = 0; b < 3; b++) {
          cols[m] = cv::Vec2d(Jpr(0, b), Jpr(1, b));
          sd.idx[m++] = 6 * k + 3 + b;
        }
      }
      cols[m] = Js;
      sd.idx[m++] = iS;
      if (ni > 1) {
        cols[m] = Jk;
        sd.idx[m++] = iS + 1;
      }
      sd.m = m;
      for (int a = 0; a < m; a++) {
        const int ia = sd.idx[a];
        g0.at<double>(ia) += w * cols[a].dot(r);
        double* row = S0.ptr<double>(ia);
        for (int b = 0; b < m; b++) row[sd.idx[b]] += w * cols[a].dot(cols[b]);
        for (int c = 0; c < 3; c++) sd.H[a][c] = w * (cols[a][0] * Jp(0, c) + cols[a][1] * Jp(1, c));
      }
    }
    // Scale prior on the scale camera's position (its translation part only: dC = -R^T dt).
    {
      const sfm::Pose& c1 = p.cams[p.scaleCam];
      const cv::Vec3d C0 = -(p.cams[0].R.t() * p.cams[0].t), C1 = -(c1.R.t() * c1.t);
      const cv::Vec3d u = (C1 - C0) * (1 / cv::norm(C1 - C0));
      const double rs = p.scaleW * (cv::norm(C1 - C0) - p.scaleDist);
      const cv::Vec3d J = -p.scaleW * (c1.R * u);  // d rs / d dt
      const int k = p.freeIdx[p.scaleCam];
      for (int a = 0; a < 3; a++) {
        g0.at<double>(6 * k + 3 + a) += J[a] * rs;
        for (int b = 0; b < 3; b++) S0.at<double>(6 * k + 3 + a, 6 * k + 3 + b) += J[a] * J[b];
      }
    }
  };

  auto reduce = [&](double lam) {
    S = S0.clone();
    g = g0.clone();
    for (int a = 0; a < n; a++) S.at<double>(a, a) = S.at<double>(a, a) * (1 + lam) + 1e-12;
    for (int j = 0; j < nP; j++) {
      M33 H = Hpp[j];
      for (int a = 0; a < 3; a++) H(a, a) = H(a, a) * (1 + lam) + 1e-12;
      Hinv[j] = H.inv();
      const M33& Hi = Hinv[j];
      for (int ia = start[j]; ia < start[j + 1]; ia++) {
        const Side& A = side[ord[ia]];
        if (!A.m) continue;
        double Y[8][3];  // A.H * Hinv
        for (int a = 0; a < A.m; a++)
          for (int c = 0; c < 3; c++) Y[a][c] = A.H[a][0] * Hi(0, c) + A.H[a][1] * Hi(1, c) + A.H[a][2] * Hi(2, c);
        for (int a = 0; a < A.m; a++)
          g.at<double>(A.idx[a]) -= Y[a][0] * bp[j][0] + Y[a][1] * bp[j][1] + Y[a][2] * bp[j][2];
        for (int ib = start[j]; ib < start[j + 1]; ib++) {
          const Side& B = side[ord[ib]];
          if (!B.m) continue;
          for (int a = 0; a < A.m; a++) {
            double* row = S.ptr<double>(A.idx[a]);
            for (int b = 0; b < B.m; b++)
              row[B.idx[b]] -= Y[a][0] * B.H[b][0] + Y[a][1] * B.H[b][1] + Y[a][2] * B.H[b][2];
          }
        }
      }
    }
  };

  int it = 0;
  double lastDs = 1;
  for (; it < 300; it++) {
    build();
    bool accepted = false;
    double gain = 0;
    for (int attempt = 0; attempt < 10 && !accepted; attempt++) {
      reduce(lambda);
      if (!cv::solve(S, -g, dx, cv::DECOMP_CHOLESKY)) {
        lambda *= 10;
        continue;
      }
      std::vector<sfm::Pose> cc = p.cams;
      std::vector<cv::Vec3d> pp = p.pts;
      Intr ii = in;
      for (int c = 0; c < nC; c++) {
        const int k = p.freeIdx[c];
        if (k < 0) continue;
        const double* d = dx.ptr<double>(6 * k);
        const cv::Matx33d dR = expSO3(cv::Vec3d(d[0], d[1], d[2]));
        cc[c].R = dR * p.cams[c].R;
        cc[c].t = dR * p.cams[c].t + cv::Vec3d(d[3], d[4], d[5]);
      }
      ii.s += dx.at<double>(iS);
      lastDs = std::abs(dx.at<double>(iS));
      if (ni > 1) ii.k1 += dx.at<double>(iS + 1);
      for (int j = 0; j < nP; j++) {
        cv::Vec3d v = bp[j];
        for (int ia = start[j]; ia < start[j + 1]; ia++) {
          const Side& A = side[ord[ia]];
          for (int a = 0; a < A.m; a++)
            for (int c = 0; c < 3; c++) v[c] += A.H[a][c] * dx.at<double>(A.idx[a]);
        }
        pp[j] -= Hinv[j] * v;
      }
      const double next = cost(p, ii, cc, pp);
      if (next < cur) {
        gain = (cur - next) / std::max(cur, 1e-12);
        cur = next;
        p.cams.swap(cc);
        p.pts.swap(pp);
        in = ii;
        lambda = std::max(lambda / 5, 1e-9);
        accepted = true;
      } else {
        lambda *= 5;
      }
    }
    static const bool trace = std::getenv("SFM_CALBA_TRACE") != nullptr;
    if (trace && (it % 20 == 0 || !accepted))
      std::printf("    it %d: cost %.6g s %.5f k1 %+.5f lambda %.1e gain %.1e%s\n", it, cur, in.s, in.k1, lambda, gain,
                  accepted ? "" : " (no step accepted)");
    // Converged when the cost has stopped falling (relative 1e-7) and s has stopped moving: s
    // settles within about 20 iterations on the phone maps, while far points keep creeping.
    if (!accepted || (gain < 1e-7 && lastDs < 1e-5)) break;
  }
  res.iterations = it + 1;
  // Covariance of the intrinsics: the reduced system at the solution without damping, inverted,
  // scaled by the residual variance per observation component.
  build();
  reduce(0);
  cv::Mat Sinv;
  if (cv::invert(S, Sinv, cv::DECOMP_CHOLESKY) == 0) return res;
  double s2 = 0;
  {
    cv::Vec2d r;
    for (const Ob& o : p.obs)
      if (project(p, in, p.cams[o.cam], p.pts[o.pt], o.px, &r, nullptr, nullptr, nullptr, nullptr)) {
        const double e = cv::norm(r), w = e <= h ? 1.0 : h / e;
        s2 += w * r.dot(r);
      }
    s2 /= std::max(1, 2 * nO - (n + 3 * nP));
  }
  res.ok = true;
  res.scale = in.s;
  res.scaleSigma = std::sqrt(s2 * Sinv.at<double>(iS, iS));
  if (ni > 1) {
    res.k1 = in.k1;
    res.k1Sigma = std::sqrt(s2 * Sinv.at<double>(iS + 1, iS + 1));
  }
  res.rms = rmsOf(in);
  return res;
}

void report(const sfm::Intrinsics& K0, const sfm::Scanner& scanner, const std::string& label) {
  std::vector<sfm::Pose> kf;
  for (const auto& k : scanner.keyframePoses()) kf.push_back(k.second);
  auto map = scanner.mapObservations();
  const int n = (int)kf.size();
  // SFM_CALBA_EXACT=sigma (solver check): every observation is replaced by the exact projection
  // of its point through K0 and its keyframe's pose, plus Gaussian noise of sigma px. The fit
  // must then return s = 1, k1 = 0.
  if (const char* e = std::getenv("SFM_CALBA_EXACT")) {
    const double sig = std::atof(e);
    cv::RNG rng(7);
    for (auto& m : map)
      for (auto& o : m.obs) {
        if (o.first < 0 || o.first >= n) continue;
        const cv::Vec3d C = kf[o.first].R * m.X + kf[o.first].t;
        if (C[2] <= 0) continue;
        o.second = cv::Point2f((float)(K0.fx * C[0] / C[2] + K0.cx + rng.gaussian(sig)),
                               (float)(K0.fy * C[1] / C[2] + K0.cy + rng.gaussian(sig)));
      }
    std::printf("   (SFM_CALBA_EXACT: observations replaced by exact projections + %.2f px noise)\n", sig);
  }
  std::printf("-- visual-only self-calibration (%s; focal scale s against fx %.1f, k1 on normalised radius; "
              "principal point held; no IMU)\n",
              label.c_str(), K0.fx);
  for (int withK1 = 0; withK1 < 2; withK1++) {
    const int ranges[3][2] = {{0, n - 1}, {0, n / 2}, {n / 2, n - 1}};
    const char* names[3] = {"all", "first half", "second half"};
    for (int r = 0; r < 3; r++) {
      const Result q = selfCalibrate(K0, kf, map, withK1 == 1, ranges[r][0], ranges[r][1]);
      if (!q.ok) {
        std::printf("  %-11s %s: failed\n", names[r], withK1 ? "s, k1" : "s    ");
        continue;
      }
      std::printf("  %-11s %s: s %.4f +- %.4f", names[r], withK1 ? "s, k1" : "s    ", q.scale, q.scaleSigma);
      if (withK1) std::printf(", k1 %+.4f +- %.4f", q.k1, q.k1Sigma);
      std::printf("  (kf %d-%d, %d points, %d obs, RMS %.2f -> %.2f px, %d it)\n", ranges[r][0], ranges[r][1],
                  q.points, q.obs, q.rms0, q.rms, q.iterations);
    }
  }
}

}  // namespace calba
