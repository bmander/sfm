#include "control.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace sfm {
namespace {

constexpr int kHalf = 5, kSide = 2 * kHalf + 1, kArea = kSide * kSide;  // template: 11 x 11
constexpr float kMinStd = 4.f;      // grey levels: below this a template is noise
constexpr float kMinCoarse = 0.75f, kMinFine = 0.8f;
// Repeated texture: the best position must be clearly better than any other more than 2 px away.
constexpr float kMaxSecond = 0.7f;  // (1 - best) / (1 - second)
// A corner, not an edge or a smooth patch: correlation falls off within 3 px in every direction.
constexpr float kMaxRing = 0.5f;    // (1 - best) / (1 - highest on the ring 3 px around)

inline float bilinear(const cv::Mat& m, float x, float y) {
  const int x0 = (int)x, y0 = (int)y;
  const float a = x - x0, b = y - y0;
  const uchar *p = m.ptr<uchar>(y0) + x0, *q = m.ptr<uchar>(y0 + 1) + x0;
  return (1 - b) * ((1 - a) * p[0] + a * p[1]) + b * ((1 - a) * q[0] + a * q[1]);
}

// The template of half width `h` as level `level` of the current view would show it (with one
// extra pixel each side for gradients when h > kHalf). Each template pixel averages 2 x 2 samples
// over its footprint in the patch, which is the half-resolution image's own blur at level 1.
bool warpTemplate(const ControlView& v, const cv::Matx22d& A, int level, int h, std::vector<float>* out) {
  const double det = A(0, 0) * A(1, 1) - A(0, 1) * A(1, 0);
  if (!(std::abs(det) > 1e-3)) return false;
  const cv::Matx22d Ai = A.inv();
  const int side = 2 * h + 1, c = kControlPatch / 2;
  const double ox = v.px.x - std::lround(v.px.x) + c, oy = v.px.y - std::lround(v.px.y) + c, sc = 1 << level;
  out->resize(side * side);
  for (int y = -h, i = 0; y <= h; y++)
    for (int x = -h; x <= h; x++, i++) {
      float s = 0;
      for (int k = 0; k < 4; k++) {
        const double dx = sc * (x + (k & 1 ? 0.25 : -0.25)), dy = sc * (y + (k & 2 ? 0.25 : -0.25));
        const double u = ox + Ai(0, 0) * dx + Ai(0, 1) * dy, w = oy + Ai(1, 0) * dx + Ai(1, 1) * dy;
        if (!(u >= 0 && w >= 0 && u < kControlPatch - 1 && w < kControlPatch - 1)) return false;
        s += bilinear(v.patch, (float)u, (float)w);
      }
      (*out)[i] = 0.25f * s;
    }
  return true;
}

// Subtracts the mean and divides by the norm; false for a flat template.
bool normalise(std::vector<float>* t) {
  float m = 0, n = 0;
  for (float x : *t) m += x;
  m /= t->size();
  for (float& x : *t) {
    x -= m;
    n += x * x;
  }
  if (n < kMinStd * kMinStd * t->size()) return false;
  n = 1 / std::sqrt(n);
  for (float& x : *t) x *= n;
  return true;
}

// Correlation of a normalised template with the image window centred on (x, y).
inline float zncc(const std::vector<float>& t, const cv::Mat& g, int x, int y) {
  float st = 0, s = 0, ss = 0;
  for (int r = 0; r < kSide; r++) {
    const uchar* p = g.ptr<uchar>(y - kHalf + r) + x - kHalf;
    const float* q = &t[r * kSide];
    for (int c = 0; c < kSide; c++) {
      const float f = p[c];
      st += q[c] * f;
      s += f;
      ss += f * f;
    }
  }
  const float var = ss - s * s / kArea;
  return var < kMinStd * kMinStd * kArea * 0.25f ? -1.f : st / std::sqrt(var);
}

// Best position within r of (cx, cy). *second: the best of the others, over 2 px from it.
float searchBest(const std::vector<float>& t, const cv::Mat& g, float cx, float cy, int r, cv::Point* at, float* second) {
  const int x0 = (int)std::lround(cx), y0 = (int)std::lround(cy), side = 2 * r + 1;
  std::vector<float> s(side * side, -1.f);
  float best = -1;
  for (int dy = -r; dy <= r; dy++)
    for (int dx = -r; dx <= r; dx++) {
      const int x = x0 + dx, y = y0 + dy;
      if (dx * dx + dy * dy > r * r + r || x < kHalf || y < kHalf || x >= g.cols - kHalf || y >= g.rows - kHalf) continue;
      const float c = s[(dy + r) * side + dx + r] = zncc(t, g, x, y);
      if (c > best) {
        best = c;
        *at = cv::Point(x, y);
      }
    }
  *second = -1;
  // Other local maxima only: the flank of the winning peak (an edge's) is not a second place.
  for (int dy = 1; dy + 1 < side; dy++)
    for (int dx = 1; dx + 1 < side; dx++) {
      const float c = s[dy * side + dx];
      if (c <= *second || std::max(std::abs(x0 - r + dx - at->x), std::abs(y0 - r + dy - at->y)) <= 2) continue;
      if (c >= s[dy * side + dx - 1] && c >= s[dy * side + dx + 1] && c >= s[(dy - 1) * side + dx] && c >= s[(dy + 1) * side + dx])
        *second = c;
    }
  return best;
}

}  // namespace

cv::Mat controlPatch(const cv::Mat& gray, const cv::Point2f& px) {
  const int h = kControlPatch / 2, x = (int)std::lround(px.x), y = (int)std::lround(px.y);
  if (x < h || y < h || x >= gray.cols - h || y >= gray.rows - h) return cv::Mat();
  return gray(cv::Rect(x - h, y - h, kControlPatch, kControlPatch)).clone();
}

bool controlWarp(const Intrinsics& K, const Pose& ref, const Pose& cur, const cv::Vec3d& X, const cv::Point2f& refPx,
                 cv::Matx22d* A) {
  const double z = ref.apply(X)[2];
  cv::Point2d c;
  if (z <= 0 || !project(K, cur, X, c)) return false;
  const double d = 5;
  const cv::Vec3d C = ref.center();
  for (int k = 0; k < 2; k++) {
    const cv::Vec3d r((refPx.x + (k == 0 ? d : 0) - K.cx) / K.fx, (refPx.y + (k == 1 ? d : 0) - K.cy) / K.fy, 1);
    const cv::Vec3d r0((refPx.x - K.cx) / K.fx, (refPx.y - K.cy) / K.fy, 1);
    // Offsets from the reference ray's own point, so a small reprojection error does not enter.
    cv::Point2d a, b;
    if (!project(K, cur, C + ref.R.t() * (r * z), a) || !project(K, cur, C + ref.R.t() * (r0 * z), b)) return false;
    (*A)(0, k) = (a.x - b.x) / d;
    (*A)(1, k) = (a.y - b.y) / d;
  }
  return true;
}

ControlView controlCoarse(const ControlView& v, const std::vector<cv::Mat>& levels, cv::Matx22d* A) {
  const double zoom = std::sqrt(std::abs((*A)(0, 0) * (*A)(1, 1) - (*A)(0, 1) * (*A)(1, 0)));
  int l = 0;
  while (l < (int)levels.size() && zoom * (1 << l) < 0.6) l++;
  if (l == 0) return v;
  const cv::Mat& img = levels[l - 1];
  ControlView c;
  c.kf = v.kf;
  c.px = v.px * (1.f / (1 << l));  // cv::pyrDown keeps the even pixels
  const int h = kControlPatch / 2, x = (int)std::lround(c.px.x) - h, y = (int)std::lround(c.px.y) - h;
  const cv::Rect in = cv::Rect(x, y, kControlPatch, kControlPatch) & cv::Rect(0, 0, img.cols, img.rows);
  if (in.empty()) return c;
  cv::copyMakeBorder(img(in), c.patch, in.y - y, y + kControlPatch - in.br().y, in.x - x, x + kControlPatch - in.br().x, cv::BORDER_REPLICATE);
  *A = *A * (double)(1 << l);
  return c;
}

ControlMatch findControl(const ControlView& v, const cv::Matx22d& A, const cv::Mat& gray0, const cv::Mat& gray1,
                         const cv::Point2f& at, double radius) {
  ControlMatch m;
  std::vector<float> big, t(kArea);
  if (v.patch.empty() || !warpTemplate(v, A, 0, kHalf + 1, &big)) return m;
  for (int y = 0; y < kSide; y++)
    for (int x = 0; x < kSide; x++) t[y * kSide + x] = big[(y + 1) * (kSide + 2) + x + 1];
  const std::vector<float> raw = t;
  if (!normalise(&t)) return m;
  cv::Point2f c = at;
  int r = (int)std::ceil(radius);
  if (radius > 10) {
    std::vector<float> t1;
    if (!warpTemplate(v, A, 1, kHalf, &t1) || !normalise(&t1)) return m;
    cv::Point p;
    float second;
    const float best = searchBest(t1, gray1, at.x / 2, at.y / 2, (int)std::ceil(radius / 2), &p, &second);
    m.score = best;
    if (best < kMinCoarse) return m.why = 2, m;
    if (1 - best > kMaxSecond * (1 - second)) return m.why = 3, m;
    c = cv::Point2f(2.f * p.x, 2.f * p.y)  /* cv::pyrDown keeps the even pixels */;
    r = 3;
  }
  cv::Point p;
  float second;
  m.score = searchBest(t, gray0, c.x, c.y, r, &p, &second);
  if (m.score < kMinFine) return m.why = 2, m;
  if (1 - m.score > kMaxSecond * (1 - second)) return m.why = 3, m;

  float ring = -1;
  static const int rx[16] = {3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1, 0, 1, 2, 3};
  static const int ry[16] = {0, 1, 2, 3, 3, 3, 2, 1, 0, -1, -2, -3, -3, -3, -2, -1};
  for (int k = 0; k < 16; k++) {
    const int x = p.x + rx[k], y = p.y + ry[k];
    if (x >= kHalf && y >= kHalf && x < gray0.cols - kHalf && y < gray0.rows - kHalf) ring = std::max(ring, zncc(t, gray0, x, y));
  }
  if (1 - m.score > kMaxRing * (1 - ring)) return m.why = 5, m;

  // Inverse compositional Lucas-Kanade: translation, gain and offset.
  float gx[kArea], gy[kArea], mt = 0;
  for (float x : raw) mt += x;
  mt /= kArea;
  cv::Matx33f H = cv::Matx33f::zeros();
  for (int y = 0, i = 0; y < kSide; y++)
    for (int x = 0; x < kSide; x++, i++) {
      const float* q = &big[(y + 1) * (kSide + 2) + x + 1];
      gx[i] = 0.5f * (q[1] - q[-1]);
      gy[i] = 0.5f * (q[kSide + 2] - q[-(kSide + 2)]);
    }
  float mgx = 0, mgy = 0;
  for (int i = 0; i < kArea; i++) {
    mgx += gx[i];
    mgy += gy[i];
  }
  mgx /= kArea;
  mgy /= kArea;
  for (int i = 0; i < kArea; i++) {
    const cv::Vec3f j(gx[i] - mgx, gy[i] - mgy, raw[i] - mt);
    for (int a = 0; a < 3; a++)
      for (int b = 0; b < 3; b++) H(a, b) += j[a] * j[b];
  }
  bool okInv = false;
  const cv::Matx33f Hi = H.inv(cv::DECOMP_CHOLESKY, &okInv);
  m.why = 4;
  if (!okInv) return m;
  float x = (float)p.x, y = (float)p.y;
  bool settled = false;
  for (int it = 0; it < 10 && !settled; it++) {
    if (!(x - kHalf >= 0 && y - kHalf >= 0 && x + kHalf + 1 < gray0.cols && y + kHalf + 1 < gray0.rows)) return m;
    float w[kArea], mw = 0;
    for (int r0 = 0, i = 0; r0 < kSide; r0++)
      for (int c0 = 0; c0 < kSide; c0++, i++) mw += w[i] = bilinear(gray0, x + c0 - kHalf, y + r0 - kHalf);
    mw /= kArea;
    cv::Vec3f b(0, 0, 0);
    for (int i = 0; i < kArea; i++) {
      const float e = w[i] - mw - (raw[i] - mt);
      b[0] += (gx[i] - mgx) * e;
      b[1] += (gy[i] - mgy) * e;
      b[2] += (raw[i] - mt) * e;
    }
    const cv::Vec3f d = Hi * b;
    const float g = std::max(0.3f, 1 + d[2]);  // the window's gain over the template
    x -= d[0] / g;
    y -= d[1] / g;
    if (std::hypot(x - p.x, y - p.y) > 2) return m;
    settled = std::hypot(d[0], d[1]) < 0.02f * g;
  }
  if (!settled) return m;
  m.px = cv::Point2f(x, y);
  m.found = true;
  m.why = 0;
  return m;
}

int refinePose(const Intrinsics& K, const std::vector<cv::Vec3d>& X, const std::vector<cv::Point2f>& px, double pixelSigma,
               double inlierPx, Pose* P, std::vector<char>* inlier, const cv::Vec3d* up) {
  const size_t n = X.size();
  std::vector<double> e(n), tmp;
  auto residuals = [&](const Pose& Q) {
    for (size_t i = 0; i < n; i++) {
      cv::Point2d uv;
      e[i] = project(K, Q, X[i], uv) ? std::hypot(uv.x - px[i].x, uv.y - px[i].y) : 1e6;
    }
  };
  for (int it = 0; it < 12 && n >= 4; it++) {
    residuals(*P);
    tmp = e;
    std::nth_element(tmp.begin(), tmp.begin() + n / 2, tmp.end());
    const double c = 4.685 * std::max(pixelSigma, tmp[n / 2] / 1.18);
    cv::Matx66d H = cv::Matx66d::zeros();
    cv::Vec6d b = cv::Vec6d::all(0);
    for (size_t i = 0; i < n; i++) {
      if (e[i] >= c) continue;
      const double w = (1 - (e[i] / c) * (e[i] / c)) * (1 - (e[i] / c) * (e[i] / c));
      const cv::Vec3d p = P->apply(X[i]);
      const double iz = 1 / p[2], x = p[0] * iz, y = p[1] * iz;
      const double r[2] = {K.fx * x + K.cx - px[i].x, K.fy * y + K.cy - px[i].y};
      // Left perturbation: rotation, then translation, in the camera frame.
      const double J[2][6] = {{-K.fx * x * y, K.fx * (1 + x * x), -K.fx * y, K.fx * iz, 0, -K.fx * x * iz},
                              {-K.fy * (1 + y * y), K.fy * x * y, K.fy * x, 0, K.fy * iz, -K.fy * y * iz}};
      for (int k = 0; k < 2; k++)
        for (int a = 0; a < 6; a++) {
          b[a] -= w * J[k][a] * r[k];
          for (int d = 0; d < 6; d++) H(a, d) += w * J[k][a] * J[k][d];
        }
    }
    cv::Vec6d d;
    if (up) {
      const cv::Vec3d a = P->R * *up;
      cv::Matx<double, 6, 4> S = cv::Matx<double, 6, 4>::zeros();
      for (int k = 0; k < 3; k++) {
        S(k, 0) = a[k];
        S(3 + k, 1 + k) = 1;
      }
      cv::Vec4d q;
      if (!cv::solve(S.t() * H * S, S.t() * b, q, cv::DECOMP_CHOLESKY)) break;
      d = S * q;
    } else if (!cv::solve(H, b, d, cv::DECOMP_CHOLESKY)) {
      break;
    }
    cv::Matx33d R;
    cv::Rodrigues(cv::Vec3d(d[0], d[1], d[2]), R);
    P->R = R * P->R;
    P->t = R * P->t + cv::Vec3d(d[3], d[4], d[5]);
    if (cv::norm(d) < 1e-7) break;
  }
  residuals(*P);
  int good = 0;
  if (inlier) inlier->assign(n, 0);
  for (size_t i = 0; i < n; i++)
    if (e[i] < inlierPx) {
      good++;
      if (inlier) (*inlier)[i] = 1;
    }
  return good;
}

}  // namespace sfm
