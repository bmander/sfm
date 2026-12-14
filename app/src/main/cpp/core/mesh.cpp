#include "mesh.hpp"

#include <algorithm>
#include <cmath>
#include <map>

#include <opencv2/imgproc.hpp>

namespace sfm {
namespace {

constexpr double kMaxEdge = 0.22;       // of the image width: longer edges span more than is known
constexpr double kMinFacing = 0.2;      // cosine between the view ray and the normal (78 degrees)
constexpr double kMaxDepthRatio = 1.35; // across a triangle: more is a depth edge, not a surface
constexpr double kBehind = 0.04;        // relative depth a point must be behind a triangle to contradict it
constexpr double kSameLook = 0.7, kOtherLook = 0.3;  // correlation of the interior in two views
// Where the look cannot tell (a plain surface), only small and even triangles are believed.
constexpr double kPlainEdge = 0.09, kPlainDepthRatio = 1.12;
constexpr int kPendingKfs = 15;         // a proposal not opaque by then is dropped

cv::Vec3d toCamera(const Pose& P, const cv::Vec3d& X) { return P.R * X + P.t; }

float bilinear(const cv::Mat& m, float x, float y) {
  const int xi = (int)x, yi = (int)y;
  const float a = x - xi, b = y - yi;
  const uchar *p = m.ptr<uchar>(yi) + xi, *q = m.ptr<uchar>(yi + 1) + xi;
  return (1 - b) * ((1 - a) * p[0] + a * p[1]) + b * ((1 - a) * q[0] + a * q[1]);
}

}  // namespace

Mesh::Depth Mesh::depth(const Pose& P, const Position& X, bool opaqueOnly) const {
  Depth d;
  const int w = size_.width / kCell, h = size_.height / kCell;
  d.z = cv::Mat_<float>(h, w, 1e30f);
  d.tri = cv::Mat_<int>(h, w, -1);
  for (size_t t = 0; t < tris_.size(); t++) {
    if (opaqueOnly && !tris_[t].opaque()) continue;
    double u[3], v[3], iz[3];
    bool ok = true;
    for (int i = 0; i < 3 && ok; i++) {
      cv::Vec3d p;
      ok = X(tris_[t].v[i], &p);
      if (!ok) break;
      p = toCamera(P, p);
      ok = p[2] > 1e-6;
      if (!ok) break;
      iz[i] = 1 / p[2];
      u[i] = (K_.fx * p[0] * iz[i] + K_.cx) / kCell;
      v[i] = (K_.fy * p[1] * iz[i] + K_.cy) / kCell;
    }
    if (!ok) continue;
    const double area = (u[1] - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (v[1] - v[0]);
    if (std::abs(area) < 1e-9) continue;
    const int x0 = std::max(0, (int)std::floor(std::min({u[0], u[1], u[2]}))), x1 = std::min(w - 1, (int)std::ceil(std::max({u[0], u[1], u[2]})));
    const int y0 = std::max(0, (int)std::floor(std::min({v[0], v[1], v[2]}))), y1 = std::min(h - 1, (int)std::ceil(std::max({v[0], v[1], v[2]})));
    for (int y = y0; y <= y1; y++)
      for (int x = x0; x <= x1; x++) {
        const double px = x + 0.5, py = y + 0.5;
        const double b1 = ((px - u[0]) * (v[2] - v[0]) - (u[2] - u[0]) * (py - v[0])) / area;
        const double b2 = ((u[1] - u[0]) * (py - v[0]) - (px - u[0]) * (v[1] - v[0])) / area;
        const double b0 = 1 - b1 - b2;
        if (b0 < 0 || b1 < 0 || b2 < 0) continue;
        const float z = (float)(1 / (b0 * iz[0] + b1 * iz[1] + b2 * iz[2]));  // 1/z is linear in the image
        if (z < d.z(y, x)) {
          d.z(y, x) = z;
          d.tri(y, x) = (int)t;
        }
      }
  }
  return d;
}

int Mesh::looksFlat(const std::array<cv::Vec3d, 3>& X, const View& a, const std::vector<View>& earlier) const {
  const cv::Vec3d mid = (X[0] + X[1] + X[2]) * (1.0 / 3);
  // The view that would show a wrong plane best: the largest angle up to 35 degrees.
  const View* b = nullptr;
  double best = std::cos(4 * CV_PI / 180);
  const cv::Vec3d ra = a.pose.center() - mid;
  for (const View& v : earlier) {
    const cv::Vec3d rb = v.pose.center() - mid;
    const double c = ra.dot(rb) / (cv::norm(ra) * cv::norm(rb));
    if (c < best && c > 0.82) {
      best = c;
      b = &v;
    }
  }
  if (!b) return 0;
  std::vector<float> va, vb;
  const int n = 10;
  auto sample = [&](const View& v, const cv::Vec3d& p, float* out) {
    const cv::Vec3d q = toCamera(v.pose, p);
    if (q[2] <= 1e-6) return false;
    const float x = (float)((K_.fx * q[0] / q[2] + K_.cx) / 2), y = (float)((K_.fy * q[1] / q[2] + K_.cy) / 2);
    if (x < 0 || y < 0 || x >= v.half.cols - 1 || y >= v.half.rows - 1) return false;
    *out = bilinear(v.half, x, y);
    return true;
  };
  for (int i = 0; i <= n; i++)
    for (int j = 0; i + j <= n; j++) {
      const double s = (double)i / n, t = (double)j / n;
      const cv::Vec3d p = X[0] * (1 - s - t) + X[1] * s + X[2] * t;
      float x, y;
      if (sample(a, p, &x) && sample(*b, p, &y)) {
        va.push_back(x);
        vb.push_back(y);
      }
    }
  if (va.size() < 40) return 0;
  double ma = 0, mb = 0, aa = 0, bb = 0, ab = 0;
  for (size_t i = 0; i < va.size(); i++) ma += va[i], mb += vb[i];
  ma /= va.size();
  mb /= va.size();
  for (size_t i = 0; i < va.size(); i++) {
    aa += (va[i] - ma) * (va[i] - ma);
    bb += (vb[i] - mb) * (vb[i] - mb);
    ab += (va[i] - ma) * (vb[i] - mb);
  }
  if (aa < 16.0 * va.size() && bb < 16.0 * va.size()) return 0;  // plain surface: nothing to compare
  const double c = ab / std::sqrt(std::max(1e-9, aa * bb));
  return c > kSameLook ? 1 : c < kOtherLook ? -1 : 0;
}

void Mesh::addKeyframe(int kf, const std::vector<Seen>& seen, const View& now, const std::vector<View>& earlier, const Position& X) {
  // What this keyframe says about the triangles there are.
  std::map<int, char> here;
  for (const Seen& p : seen) here[p.id] = 1;
  Depth d = depth(now.pose, X, false);
  for (const Seen& p : seen) {
    const int x = (int)(p.px.x / kCell), y = (int)(p.px.y / kCell);
    if (x < 0 || y < 0 || x >= d.z.cols || y >= d.z.rows || d.tri(y, x) < 0) continue;
    Tri& t = tris_[d.tri(y, x)];
    if (t.v[0] == p.id || t.v[1] == p.id || t.v[2] == p.id) continue;
    if (d.z(y, x) < (1 - kBehind) * toCamera(now.pose, p.X)[2]) t.against++;
  }
  size_t keep = 0;
  for (Tri& t : tris_) {
    cv::Vec3d p;
    bool ok = t.against < 2 && (t.opaque() || kf - t.kf <= kPendingKfs);
    for (int id : t.v) ok = ok && X(id, &p);
    if (!ok) continue;
    if (!t.against && here.count(t.v[0]) && here.count(t.v[1]) && here.count(t.v[2])) t.votes = std::min(t.votes + 1, 20);
    tris_[keep++] = t;
  }
  tris_.resize(keep);
  d = depth(now.pose, X, false);

  // New proposals, where there is no surface yet.
  if (seen.size() < 3) return;
  cv::Subdiv2D sub(cv::Rect(0, 0, size_.width, size_.height));
  std::map<std::pair<float, float>, int> at;
  for (size_t i = 0; i < seen.size(); i++) {
    const cv::Point2f q = seen[i].px;
    if (q.x < 0 || q.y < 0 || q.x >= size_.width || q.y >= size_.height || !at.emplace(std::make_pair(q.x, q.y), (int)i).second) continue;
    sub.insert(q);
  }
  std::vector<cv::Vec6f> list;
  sub.getTriangleList(list);
  for (const cv::Vec6f& q : list) {
    int s[3];
    bool ok = true;
    for (int i = 0; i < 3 && ok; i++) {
      const auto it = at.find({q[2 * i], q[2 * i + 1]});
      ok = it != at.end();
      if (ok) s[i] = it->second;
    }
    if (!ok) continue;
    const std::array<cv::Vec3d, 3> P = {seen[s[0]].X, seen[s[1]].X, seen[s[2]].X};
    double zmin = 1e30, zmax = 0, edge = 0;
    for (int i = 0; i < 3; i++) {
      const double z = toCamera(now.pose, P[i])[2];
      zmin = std::min(zmin, z);
      zmax = std::max(zmax, z);
      edge = std::max(edge, cv::norm(seen[s[i]].px - seen[s[(i + 1) % 3]].px));
    }
    if (edge > kMaxEdge * size_.width || zmin <= 0 || zmax > kMaxDepthRatio * zmin) continue;
    const cv::Vec3d nrm = (P[1] - P[0]).cross(P[2] - P[0]), ray = (P[0] + P[1] + P[2]) * (1.0 / 3) - now.pose.center();
    if (std::abs(nrm.dot(ray)) < kMinFacing * cv::norm(nrm) * cv::norm(ray)) continue;
    // Covered already, at this depth or in front of it?
    int covered = 0, samples = 0;
    for (int i = 0; i <= 4; i++)
      for (int j = 0; i + j <= 4; j++) {
        const double a = 0.1 + 0.7 * i / 4, b = 0.1 + 0.7 * j / 4, c = 1 - a - b;
        const cv::Point2f m = seen[s[0]].px * a + seen[s[1]].px * b + seen[s[2]].px * c;
        const int x = (int)(m.x / kCell), y = (int)(m.y / kCell);
        samples++;
        covered += x >= 0 && y >= 0 && x < d.z.cols && y < d.z.rows && d.tri(y, x) >= 0;
      }
    if (covered > 0.25 * samples) continue;
    const int look = looksFlat(P, now, earlier);
    if (look < 0 || (look == 0 && (edge > kPlainEdge * size_.width || zmax > kPlainDepthRatio * zmin))) continue;
    Tri t;
    t.v = {seen[s[0]].id, seen[s[1]].id, seen[s[2]].id};
    std::sort(t.v.begin(), t.v.end());
    t.kf = kf;
    t.votes = look > 0 ? kOpaque : 1;
    tris_.push_back(t);
  }
}

void Mesh::rename(int from, int to) {
  size_t keep = 0;
  for (Tri t : tris_) {
    for (int& id : t.v)
      if (id == from) id = to;
    std::sort(t.v.begin(), t.v.end());
    if (t.v[0] != t.v[1] && t.v[1] != t.v[2]) tris_[keep++] = t;
  }
  tris_.resize(keep);
}

}  // namespace sfm
