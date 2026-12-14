#include "mesh.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <random>
#include <set>

#include <opencv2/imgproc/detail/gcgraph.hpp>

namespace sfm {
namespace {

using cv::Vec3d;

constexpr double kApart = 4;         // corners, in standard deviations of their positions
constexpr double kFlat = 0.015;       // how far from a triangle, over its distance, a point that is no corner may be
constexpr double kOther = 0.3;        // weight of its lines of sight
constexpr double kBehind = 3;        // how far behind a point is solid, in the same
constexpr double kShape = 1.0;       // weight of a badly shaped triangle against one line of sight
constexpr double kStick = 2;         // what a triangle of the sheet so far counts for, in lines of sight
constexpr double kSameEdge = 0.5;    // longest edge, of the image width, where two views agree on the interior
constexpr double kPlainEdge = 0.2;   // and where it is too plain to tell
constexpr double kSmallEdge = 0.06;  // shorter ones hold too few pixels to judge: the labels decide
constexpr double kMinFacing = 0.17;  // cosine between the view ray and the normal (80 degrees)
constexpr double kSameLook = 0.65, kOtherLook = 0.2;   // correlation of the interior in two views
constexpr int kSupport = 6;           // lines of sight ending on a triangle that make up for its look
constexpr double kMergeOff = 0.012;   // how far from their common plane a corner to merge and its neighbours may be
constexpr double kMergeTilt = 0.9;    // cosine between that plane and the triangles there
constexpr double kMergeEdge = 0.4;    // across the hole it leaves, of the image width
constexpr size_t kPiece = 10;        // triangles in a part of the old sheet worth keeping when cut off
constexpr size_t kSettled = 40;      // a smaller sheet gives way to a larger one elsewhere

Vec3d toCamera(const Pose& P, const Vec3d& X) { return P.R * X + P.t; }

float bilinear(const cv::Mat& m, float x, float y) {
  const int xi = (int)x, yi = (int)y;
  const float a = x - xi, b = y - yi;
  const uchar *p = m.ptr<uchar>(yi) + xi, *q = m.ptr<uchar>(yi + 1) + xi;
  return (1 - b) * ((1 - a) * p[0] + a * p[1]) + b * ((1 - a) * q[0] + a * q[1]);
}

// Incremental 3D Delaunay tetrahedralisation (Bowyer, Watson) inside one huge tetrahedron, whose
// corners are vertices 0-3. Plain doubles: a point that would leave an invalid cell, which
// measured points all but never do, is left out.
struct Delaunay {
  struct Cell {
    std::array<int, 4> v;  // positively oriented
    std::array<int, 4> n;  // the neighbour opposite each vertex, -1 outside
    bool live;
  };
  static constexpr int kFace[4][3] = {{1, 2, 3}, {0, 3, 2}, {0, 1, 3}, {0, 2, 1}};  // normals point out

  std::vector<Vec3d> p;
  std::vector<Cell> cell;
  std::vector<int> dead, stamp;
  int now = 0, last = 0;

  Delaunay(const Vec3d& mid, double r) {
    r *= 60;
    p = {mid + Vec3d(-r, -r, -r), mid + Vec3d(3 * r, -r, -r), mid + Vec3d(-r, 3 * r, -r), mid + Vec3d(-r, -r, 3 * r)};
    cell.push_back({{0, 1, 2, 3}, {-1, -1, -1, -1}, true});
    stamp.push_back(0);
  }
  // Positive when x is on the side the normal of (a, b, c) points to.
  double side(int a, int b, int c, const Vec3d& x) const { return (p[b] - p[a]).cross(p[c] - p[a]).dot(x - p[a]); }
  bool inSphere(const Cell& c, const Vec3d& x) const {
    const Vec3d a = p[c.v[0]] - x, b = p[c.v[1]] - x, d = p[c.v[2]] - x, e = p[c.v[3]] - x;
    const Vec3d de = d.cross(e), ab = a.cross(b);
    return a.dot(a) * b.dot(de) - b.dot(b) * a.dot(de) + d.dot(d) * ab.dot(e) - e.dot(e) * ab.dot(d) > 0;
  }
  int locate(const Vec3d& x) const {
    int c = last, from = -1;
    for (int step = 0; step < 20000; step++) {
      int next = -2;
      for (int k = 0; k < 4 && next == -2; k++) {
        const int f = (k + step) & 3;
        if (cell[c].n[f] == from && from >= 0) continue;
        if (side(cell[c].v[kFace[f][0]], cell[c].v[kFace[f][1]], cell[c].v[kFace[f][2]], x) > 0) next = cell[c].n[f];
      }
      if (next == -2) return c;
      if (next < 0) return -1;
      from = c;
      c = next;
    }
    return -1;
  }
  // Returns the new vertex, or -1: too close to another (the nearest one is a corner of the cells
  // it would replace), or no valid cells.
  int insert(const Vec3d& x, double apart) {
    const int c0 = locate(x);
    if (c0 < 0) return -1;
    std::vector<int> hole{c0};
    struct Border {
      int a, b, c, out, outFace;
    };
    std::vector<Border> border;
    stamp[c0] = ++now;
    for (size_t i = 0; i < hole.size(); i++) {
      const Cell& c = cell[hole[i]];
      for (int f = 0; f < 4; f++) {
        if (c.v[f] >= 4 && cv::norm(p[c.v[f]] - x) < apart) return -1;
        const int n = c.n[f];
        if (n >= 0 && stamp[n] == now) continue;
        if (n >= 0 && inSphere(cell[n], x)) {
          stamp[n] = now;
          hole.push_back(n);
        }
      }
    }
    for (int h : hole)
      for (int f = 0; f < 4; f++) {
        const Cell& c = cell[h];
        const int n = c.n[f];
        if (n >= 0 && stamp[n] == now) continue;
        const Border b{c.v[kFace[f][0]], c.v[kFace[f][1]], c.v[kFace[f][2]], n,
                       n < 0 ? -1 : (int)(std::find(cell[n].n.begin(), cell[n].n.end(), h) - cell[n].n.begin())};
        const double vol = -side(b.a, b.b, b.c, x), l = cv::norm(p[b.a] - x) * cv::norm(p[b.b] - x) * cv::norm(p[b.c] - x);
        if (!(vol > 1e-11 * l)) return -1;
        border.push_back(b);
      }
    const int v = (int)p.size();
    p.push_back(x);
    for (int h : hole) {
      cell[h].live = false;
      dead.push_back(h);
    }
    std::vector<std::array<int, 4>> open;  // an edge of the border, with the new cell and face waiting there
    for (const Border& b : border) {
      int c;
      if (dead.empty()) {
        c = (int)cell.size();
        cell.push_back({});
        stamp.push_back(0);
      } else {
        c = dead.back();
        dead.pop_back();
      }
      cell[c] = {{b.a, b.c, b.b, v}, {-1, -1, -1, b.out}, true};
      if (b.out >= 0) cell[b.out].n[b.outFace] = c;
      for (int f = 0; f < 3; f++) {
        const int s = cell[c].v[(f + 1) % 3], t = cell[c].v[(f + 2) % 3], lo = std::min(s, t), hi = std::max(s, t);
        size_t k = 0;
        while (k < open.size() && (open[k][0] != lo || open[k][1] != hi)) k++;
        if (k == open.size()) {
          open.push_back({lo, hi, c, f});
        } else {
          cell[c].n[f] = open[k][2];
          cell[open[k][2]].n[open[k][3]] = c;
          open[k] = open.back();
          open.pop_back();
        }
      }
      last = c;
    }
    return v;
  }
  // Follows the line o + t d from cell c, which holds its start, to t = end: cross(cell, face, t)
  // at each face it leaves through. Returns the last cell, -1 outside.
  template <class F>
  int walk(int c, const Vec3d& o, const Vec3d& d, double end, F cross) const {
    int from = -1;
    for (int step = 0; step < 20000; step++) {
      double best = 1e300;
      int out = -1;
      const Cell& q = cell[c];
      for (int f = 0; f < 4; f++) {
        if (from >= 0 && q.n[f] == from) continue;
        const Vec3d &a = p[q.v[kFace[f][0]]], n = (p[q.v[kFace[f][1]]] - a).cross(p[q.v[kFace[f][2]]] - a);
        const double den = n.dot(d);
        if (den <= 0) continue;
        const double t = n.dot(a - o) / den;
        if (t < best) best = t, out = f;
      }
      if (out < 0 || best >= end) return c;
      cross(c, out, best);
      if (q.n[out] < 0) return -1;
      from = c;
      c = q.n[out];
    }
    return -1;
  }
};
constexpr int Delaunay::kFace[4][3];

// The same triangle from the same side, whichever corner is listed first.
Mesh::Tri sameStart(const Mesh::Tri& t) {
  const int k = (int)(std::min_element(t.begin(), t.end()) - t.begin());
  return {t[k], t[(k + 1) % 3], t[(k + 2) % 3]};
}

// The corners inside the sheet that lie in one plane with all their neighbours, no two of them
// neighbours themselves. X, reach: of a corner, and how far across the hole it leaves may be.
struct Corner {
  Vec3d X;
  double dist, reach;
};
std::vector<int> flatCorners(const std::vector<Mesh::Tri>& tris, const std::map<int, Corner>& corner) {
  std::map<int, std::map<int, int>> around;  // corner -> its neighbours, each with the next one
  std::set<int> bad;
  for (const Mesh::Tri& t : tris)
    for (int i = 0; i < 3; i++)
      if (!around[t[i]].emplace(t[(i + 1) % 3], t[(i + 2) % 3]).second) bad.insert(t[i]);
  std::vector<std::pair<double, int>> flat;
  for (const auto& a : around) {
    const int v = a.first;
    const std::map<int, int>& next = a.second;
    if (bad.count(v) || next.size() < 3) continue;
    std::vector<Vec3d> ring;
    int q = next.begin()->first;
    for (size_t i = 0; i < next.size(); i++) {
      const auto it = next.find(q);
      if (it == next.end()) break;  // on the sheet's border
      ring.push_back(corner.at(q).X);
      q = it->second;
    }
    if (ring.size() != next.size() || q != next.begin()->first) continue;
    const Corner& c = corner.at(v);
    double across = 0;
    for (size_t i = 0; i < ring.size(); i++)
      for (size_t j = 0; j < i; j++) across = std::max(across, cv::norm(ring[i] - ring[j]));
    if (across > c.reach) continue;
    Vec3d mid = c.X;
    for (const Vec3d& x : ring) mid += x;
    mid *= 1.0 / (ring.size() + 1);
    cv::Matx33d S = (c.X - mid) * (c.X - mid).t(), V;
    for (const Vec3d& x : ring) S += (x - mid) * (x - mid).t();
    Vec3d w;
    cv::eigen(S, w, V);
    const Vec3d n(V(2, 0), V(2, 1), V(2, 2));
    double off = std::abs(n.dot(c.X - mid)), turn = 0;
    bool ok = true;
    for (size_t i = 0; i < ring.size() && ok; i++) {
      off = std::max(off, std::abs(n.dot(ring[i] - mid)));
      const Vec3d m = (ring[i] - c.X).cross(ring[(i + 1) % ring.size()] - c.X);
      const double co = n.dot(m) / std::max(1e-300, cv::norm(m));
      ok = std::abs(co) > kMergeTilt && co * turn >= 0;
      turn = co;
    }
    if (ok && off < kMergeOff * c.dist) flat.push_back({off / c.dist, v});
  }
  std::sort(flat.begin(), flat.end());
  std::set<int> held;
  std::vector<int> out;
  for (const auto& f : flat) {
    if (held.count(f.second)) continue;
    out.push_back(f.second);
    for (const auto& n : around[f.second]) held.insert(n.first);
  }
  return out;
}

enum class Look { Same, Different, Unclear };  // a triangle's interior in two views

// Carries the triangle's interior from one view to the other by its plane.
Look look(const Intrinsics& K, const std::array<Vec3d, 3>& X, const Mesh::View& a, const Mesh::View& b) {
  auto sample = [&](const Mesh::View& v, const Vec3d& p, float* out) {
    const Vec3d q = toCamera(v.pose, p);
    if (q[2] <= 1e-6 || v.half.empty()) return false;
    const float x = (float)((K.fx * q[0] / q[2] + K.cx) / 2), y = (float)((K.fy * q[1] / q[2] + K.cy) / 2);
    if (x < 0 || y < 0 || x >= v.half.cols - 1 || y >= v.half.rows - 1) return false;
    *out = bilinear(v.half, x, y);
    return true;
  };
  const int n = 10;
  int m = 0;
  double sa = 0, sb = 0, aa = 0, bb = 0, ab = 0;
  for (int i = 0; i <= n; i++)
    for (int j = 0; i + j <= n; j++) {
      const double s = (double)i / n, t = (double)j / n;
      const Vec3d p = X[0] * (1 - s - t) + X[1] * s + X[2] * t;
      float x, y;
      if (!sample(a, p, &x) || !sample(b, p, &y)) continue;
      m++;
      sa += x, sb += y, aa += x * x, bb += y * y, ab += x * y;
    }
  if (m < 40) return Look::Unclear;
  aa -= sa * sa / m, bb -= sb * sb / m, ab -= sa * sb / m;
  if (aa < 16.0 * m && bb < 16.0 * m) return Look::Unclear;
  const double c = ab / std::sqrt(std::max(1e-9, aa * bb));
  return c > kSameLook ? Look::Same : c < kOtherLook ? Look::Different : Look::Unclear;
}

// The part of the sheet to keep: the one that holds most of the sheet so far, or the largest; and
// pieces of the sheet so far that were cut off from it.
std::vector<Mesh::Tri> onePart(const std::vector<Mesh::Tri>& t, const std::set<Mesh::Tri>& before) {
  std::map<std::pair<int, int>, int> edge;
  std::vector<int> up(t.size());
  for (size_t i = 0; i < t.size(); i++) up[i] = (int)i;
  auto root = [&](int i) {
    while (up[i] != i) i = up[i] = up[up[i]];
    return i;
  };
  for (int i = 0; i < (int)t.size(); i++)
    for (int k = 0; k < 3; k++) {
      const int a = t[i][k], b = t[i][(k + 1) % 3];
      const auto it = edge.emplace(std::make_pair(std::min(a, b), std::max(a, b)), i);
      if (!it.second) up[root(i)] = root(it.first->second);
    }
  std::vector<int> old(t.size(), 0), count(t.size(), 0);
  for (int i = 0; i < (int)t.size(); i++) {
    count[root(i)]++;
    old[root(i)] += before.size() >= kSettled && before.count(sameStart(t[i]));
  }
  int best = -1, big = -1;
  for (int i = 0; i < (int)t.size(); i++) {
    if (count[i] && (best < 0 || old[i] > old[best])) best = i;
    if (count[i] && (big < 0 || count[i] > count[big])) big = i;
  }
  if (best < 0 || !old[best]) best = big;
  std::vector<Mesh::Tri> out;
  for (int i = 0; i < (int)t.size(); i++) {
    const int r = root(i);
    if (r == best || (count[r] >= (int)kPiece && 2 * old[r] >= count[r])) out.push_back(t[i]);
  }
  return out;
}

}  // namespace

// Chooses the image of each triangle: from a view that saw one of its corners, as near and as head
// on as possible, all of it in the image and not behind another part of the sheet. At most kPhotos
// views are used, chosen one by one for what each adds over all triangles.
static void pickPhotos(const Mesh::Input& in, Mesh::Output* out) {
  const size_t nt = out->tris.size();
  out->view.assign(nt, -1);
  out->photos = in.photos;
  out->photos.resize(Mesh::kPhotos, -1);
  if (!nt) return;
  std::map<int, const Mesh::Point*> byId;
  for (const Mesh::Point& q : in.points) byId[q.id] = &q;
  std::map<int, int> index;  // the sheet's corners, numbered for the depth maps
  std::vector<const Mesh::Point*> pt;
  std::vector<Mesh::Tri> tris = out->tris;
  for (Mesh::Tri& t : tris)
    for (int& id : t) {
      const auto it = index.emplace(id, (int)pt.size());
      if (it.second) pt.push_back(byId.at(id));
      id = it.first->second;
    }
  std::vector<std::vector<int>> seen(in.views.size());  // triangles each view may cover
  for (size_t t = 0; t < nt; t++)
    for (int i : tris[t])
      for (int k = 0; k < pt[i]->n; k++) {
        std::vector<int>& l = seen[pt[i]->view[k]];
        if (l.empty() || l.back() != (int)t) l.push_back((int)t);
      }
  Mesh sheet(in.K, in.size);
  sheet.set(tris, {}, {});
  const Mesh::Position pos = [&](int i, Vec3d* X) {
    *X = pt[i]->X;
    return true;
  };
  std::vector<std::vector<std::pair<int, float>>> score(in.views.size());  // per view: triangle, how well covered
  std::vector<float> best(nt, 0.f);
  for (size_t v = 0; v < in.views.size(); v++) {
    if (seen[v].empty() || in.views[v].half.empty()) continue;
    const Pose& P = in.views[v].pose;
    const Vec3d C = P.center();
    const Mesh::Depth front = sheet.depth(P, pos);
    for (int t : seen[v]) {
      const Vec3d X[3] = {pt[tris[t][0]]->X, pt[tris[t][1]]->X, pt[tris[t][2]]->X};
      const Vec3d m = (X[0] + X[1] + X[2]) * (1.0 / 3), n = (X[1] - X[0]).cross(X[2] - X[0]), e = C - m;
      const double l = cv::norm(e), facing = n.dot(e) / std::max(1e-300, l * cv::norm(n));
      if (facing < 0.1) continue;
      bool ok = true;
      for (int i = 0; i < 4 && ok; i++) {
        cv::Point2d uv;
        double z;
        ok = project(in.K, P, i < 3 ? X[i] : m, uv, &z) && uv.x >= 1 && uv.y >= 1 && uv.x < in.size.width - 1 && uv.y < in.size.height - 1;
        if (!ok) break;
        ok = project(in.K, P, i < 3 ? X[i] * 0.7 + m * 0.3 : m, uv, &z);
        const float zf = front.at(cv::Point2f((float)uv.x, (float)uv.y));
        ok = ok && (zf <= 0 || z < 1.04 * zf);
      }
      if (!ok) continue;
      const float q = (float)(facing / (l * l));
      score[v].push_back({t, q});
      best[t] = std::max(best[t], q);
    }
  }
  std::map<Mesh::Tri, int> had;
  for (size_t i = 0; i < in.before.size() && i < in.beforeView.size(); i++) had[sameStart(in.before[i])] = in.beforeView[i];
  std::set<int> held(in.photos.begin(), in.photos.end()), chosen;
  std::vector<float> have(nt, 0.f);
  while ((int)chosen.size() < Mesh::kPhotos) {
    double most = 0.3;
    int pick = -1;
    for (size_t v = 0; v < score.size(); v++) {
      if (score[v].empty() || chosen.count((int)v)) continue;
      double gain = 0;
      for (const auto& q : score[v]) gain += std::max(0.f, q.second / best[q.first] - have[q.first]);
      if (held.count((int)v)) gain *= 1.5;  // already on the graphics processor
      if (gain > most) most = gain, pick = (int)v;
    }
    if (pick < 0) break;
    chosen.insert(pick);
    for (const auto& q : score[pick]) have[q.first] = std::max(have[q.first], q.second / best[q.first]);
  }
  std::vector<float> got(nt, 0.f);
  for (int v : chosen)
    for (const auto& q : score[v]) {
      const auto it = had.find(sameStart(out->tris[q.first]));
      const float w = q.second * (it != had.end() && it->second == v ? 1.4f : 1.f);  // no needless changes
      if (w > got[q.first]) got[q.first] = w, out->view[q.first] = v;
    }
  for (int& p : out->photos)
    if (!chosen.erase(p)) p = -1;
  for (int v : chosen) *std::find(out->photos.begin(), out->photos.end(), -1) = v;
}

Mesh::Output Mesh::build(const Input& in) {
  Output out;
  const auto t0 = std::chrono::steady_clock::now();
  auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
  if (in.points.size() < 20 || in.views.empty()) return out;

  // The cells: the best known points first, each far enough from the others to add shape rather
  // than noise.
  Vec3d mid(0, 0, 0);
  for (const Point& q : in.points) mid += q.X * (1.0 / in.points.size());
  double r = 0;
  for (const Point& q : in.points) r = std::max(r, cv::norm(q.X - mid));
  for (const View& v : in.views) r = std::max(r, cv::norm(v.pose.center() - mid));
  Delaunay dt(mid, r);
  std::vector<int> order;
  for (size_t i = 0; i < in.points.size(); i++)
    if (in.points[i].corner) order.push_back((int)i);
  // The corners of the sheet so far come before all others, so that the same ones are chosen again.
  std::set<Tri> before;
  std::set<int> was;
  for (const Tri& t : in.before) {
    before.insert(sameStart(t));
    was.insert(t.begin(), t.end());
  }
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    const bool p = was.count(in.points[a].id), q = was.count(in.points[b].id);
    return p != q ? p : p ? in.points[a].id < in.points[b].id : in.points[a].sigma < in.points[b].sigma;
  });
  std::vector<int> point(4, -1);  // of each vertex
  for (int i : order)
    if (dt.insert(in.points[i].X, (was.count(in.points[i].id) ? 0.4 : 1.0) * kApart * in.points[i].sigma) >= 0) point.push_back(i);
  out.corners = (int)point.size() - 4;
  out.cells = (int)(dt.cell.size() - dt.dead.size());
  if (out.corners < 10) return out;
  out.msCells = ms();

  // Lines of sight.
  const size_t nc = dt.cell.size();
  std::vector<float> empty(nc, 0.f), solid(nc, 0.f);
  std::vector<std::array<float, 4>> pass(nc, {0, 0, 0, 0});  // from the cell out through each face
  std::vector<std::array<int, 4>> on(nc, {0, 0, 0, 0});  // lines of sight that end at each face, crossing it from the cell
  std::vector<int> viewCell(in.views.size(), -2);
  std::mt19937 rng(1);
  std::uniform_real_distribution<double> jitter(-1, 1);
  for (const Point& q : in.points)
    for (int i = 0; i < q.n; i++) {
      const Vec3d C = in.views[q.view[i]].pose.center();
      int& vc = viewCell[q.view[i]];
      if (vc == -2) vc = dt.locate(C);
      if (vc < 0) continue;
      // Past its point, not through it: a vertex is on many faces at once.
      const Vec3d d = q.X + Vec3d(jitter(rng), jitter(rng), jitter(rng)) * (0.02 * q.sigma) - C;
      const double l = cv::norm(d), w = q.weight * (q.corner ? 1 : kOther), k = l / std::max(q.sigma, (q.corner ? 0.004 : kFlat) * l);
      empty[vc] += (float)w;
      const bool known = q.sigma < 0.012 * l;  // well enough to say that it is solid behind it
      const double end = known ? 1 + kBehind / k : 1;
      const int c = dt.walk(vc, C, d, end, [&](int cell, int face, double t) {
        const double e = (1 - t) * k;
        if (known && !q.corner && std::abs(e) < kBehind) on[cell][face]++;
        if (e > 0) pass[cell][face] += (float)(w * (1 - std::exp(-0.5 * e * e)));
      });
      if (known && c >= 0) solid[c] += (float)w;
      out.rays++;
    }
  out.msRays = ms() - out.msCells;

  // The minimum cut. A triangle's shape counts by the angle its plane makes with the spheres
  // around the cells it separates: on a well sampled surface both are large and on their own side.
  auto ids = [&](int c, int f) {  // the face as a triangle of a sheet with c on its solid side
    Tri t;
    for (int i = 0; i < 3; i++) {
      const int v = dt.cell[c].v[Delaunay::kFace[f][i]];
      t[i] = v < 4 ? -1 : in.points[point[v]].id;
    }
    return t;
  };
  // The sheet so far is evidence too: it was seen. Its triangles say empty before and solid behind,
  // and cost nothing for their shape.
  std::vector<std::array<char, 4>> sheet(nc, {0, 0, 0, 0});
  for (int c = 0; c < (int)nc && !before.empty(); c++)
    for (int f = 0; f < 4 && dt.cell[c].live; f++) {
      const Tri t = ids(c, f);
      const int o = dt.cell[c].n[f];
      if (o < 0 || t[0] < 0 || t[1] < 0 || t[2] < 0 || !before.count(sameStart(t))) continue;
      sheet[c][f] = 1;
      solid[c] += (float)kStick;
      empty[o] += (float)kStick;
    }
  std::vector<int> node(nc, -1);
  cv::detail::GCGraph<float> g(out.cells, 2 * out.cells);
  std::vector<Vec3d> center(nc);
  std::vector<double> radius(nc);
  for (size_t c = 0; c < nc; c++) {
    const Delaunay::Cell& q = dt.cell[c];
    if (!q.live) continue;
    node[c] = g.addVtx();
    g.addTermWeights(node[c], empty[c], solid[c]);
    const Vec3d a = dt.p[q.v[1]] - dt.p[q.v[0]], b = dt.p[q.v[2]] - dt.p[q.v[0]], e = dt.p[q.v[3]] - dt.p[q.v[0]];
    const Vec3d o = (b.cross(e) * a.dot(a) + e.cross(a) * b.dot(b) + a.cross(b) * e.dot(e)) * (0.5 / a.dot(b.cross(e)));
    center[c] = dt.p[q.v[0]] + o;
    radius[c] = cv::norm(o);
  }
  auto cosine = [&](int c, int f) {  // positive with the sphere's centre on the cell's side
    const auto& v = dt.cell[c].v;
    const Vec3d &a = dt.p[v[Delaunay::kFace[f][0]]], n = (dt.p[v[Delaunay::kFace[f][1]]] - a).cross(dt.p[v[Delaunay::kFace[f][2]]] - a);
    return std::min(1.0, std::max(-1.0, n.dot(a - center[c]) / (cv::norm(n) * radius[c])));
  };
  for (int c = 0; c < (int)nc; c++)
    for (int f = 0; f < 4 && node[c] >= 0; f++) {
      const int o = dt.cell[c].n[f];
      if (o < c) continue;  // also outside
      const int of = (int)(std::find(dt.cell[o].n.begin(), dt.cell[o].n.end(), c) - dt.cell[o].n.begin());
      const double shape = kShape * (1 - std::min(cosine(c, f), cosine(o, of)));
      g.addEdges(node[c], node[o], (float)(pass[c][f] + (sheet[o][of] ? 0 : shape)), (float)(pass[o][of] + (sheet[c][f] ? 0 : shape)));
    }
  g.maxFlow();
  out.msCut = ms() - out.msRays - out.msCells;

  // The triangles between an empty and a solid cell that some view confirms.
  std::vector<Tri> tris;
  for (int c = 0; c < (int)nc; c++) {
    if (node[c] < 0 || g.inSourceSegment(node[c])) continue;  // a solid cell: its faces point into the empty one
    for (int f = 0; f < 4; f++) {
      const int o = dt.cell[c].n[f];
      if (o < 0 || !g.inSourceSegment(node[o])) continue;
      int v[3];
      bool ok = true;
      for (int i = 0; i < 3; i++) ok &= (v[i] = dt.cell[c].v[Delaunay::kFace[f][i]]) >= 4;
      if (!ok) continue;
      const std::array<Vec3d, 3> X{dt.p[v[0]], dt.p[v[1]], dt.p[v[2]]};
      const Vec3d m = (X[0] + X[1] + X[2]) * (1.0 / 3);
      Vec3d n = (X[1] - X[0]).cross(X[2] - X[0]);
      n *= 1 / std::max(1e-300, cv::norm(n));
      // The views that saw its corners, from the empty side: the one that sees it best, and the
      // one that would show a wrong plane best, at the largest angle to it up to 35 degrees.
      const View *a = nullptr, *b = nullptr;
      double best = 0, angle = std::cos(4 * CV_PI / 180);
      for (int pass2 = 0; pass2 < 2; pass2++)
        for (int i = 0; i < 3; i++) {
          const Point& q = in.points[point[v[i]]];
          for (int k = 0; k < q.n; k++) {
            const View& w = in.views[q.view[k]];
            const Vec3d e = w.pose.center() - m;
            const double l = cv::norm(e), facing = n.dot(e) / l;
            if (facing < kMinFacing) continue;
            if (pass2 == 0) {
              cv::Point2d uv;
              if (project(in.K, w.pose, m, uv) && uv.x >= 0 && uv.y >= 0 && uv.x < in.size.width && uv.y < in.size.height && facing / l > best) {
                best = facing / l;
                a = &w;
              }
            } else {
              const Vec3d ea = a->pose.center() - m;
              const double co = e.dot(ea) / (l * cv::norm(ea));
              if (co < angle && co > 0.82) angle = co, b = &w;
            }
          }
          if (pass2 == 0 && i == 2 && !a) pass2 = 2;
        }
      out.faces++;
      const bool had = sheet[c][f];  // confirmed before: stays unless two views now contradict it
      if (!a) {
        if (had) tris.push_back(ids(c, f));
        else out.noView++;
        continue;
      }
      double edge = 0;
      for (int i = 0; i < 3; i++) edge = std::max(edge, cv::norm(X[i] - X[(i + 1) % 3]));
      edge *= in.K.fx / cv::norm(a->pose.center() - m) / in.size.width;
      if (edge > kSameEdge && !had) {
        out.tooLong++;
        continue;
      }
      const int of = (int)(std::find(dt.cell[o].n.begin(), dt.cell[o].n.end(), c) - dt.cell[o].n.begin());
      const bool shown = on[o][of] >= kSupport;  // other points lie on it
      const Look l = shown ? Look::Same : b && edge > kSmallEdge ? look(in.K, X, *a, *b) : Look::Unclear;
      if (l == Look::Different || (l == Look::Unclear && edge > kPlainEdge && !had)) {
        (l == Look::Different ? out.different : out.unclear)++;
        continue;
      }
      tris.push_back(ids(c, f));
    }
  }
  out.kept = (int)tris.size();
  out.tris = onePart(tris, before);
  std::map<int, Corner> corner;
  for (size_t v = 4; v < dt.p.size(); v++) {
    const Point& q = in.points[point[v]];
    double near = 1e300;
    for (int i = 0; i < q.n; i++) near = std::min(near, cv::norm(in.views[q.view[i]].pose.center() - q.X));
    corner[q.id] = {q.X, near, kMergeEdge * in.size.width / in.K.fx * near};
  }
  out.flat = flatCorners(out.tris, corner);
  const double t1 = ms();
  pickPhotos(in, &out);
  out.msPhotos = ms() - t1;
  out.ms = ms();
  return out;
}

Mesh::Depth Mesh::depth(const Pose& P, const Position& X) const {
  Depth d;
  const int w = size_.width / kCell, h = size_.height / kCell;
  d.z = cv::Mat_<float>(h, w, 1e30f);
  d.tri = cv::Mat_<int>(h, w, -1);
  for (size_t t = 0; t < tris_.size(); t++) {
    double u[3], v[3], iz[3];
    bool ok = true;
    for (int i = 0; i < 3 && ok; i++) {
      cv::Vec3d p;
      ok = X(tris_[t][i], &p);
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

void Mesh::rename(int from, int to) {
  size_t keep = 0;
  view_.resize(tris_.size(), -1);
  for (size_t i = 0; i < tris_.size(); i++) {
    Tri t = tris_[i];
    for (int& id : t)
      if (id == from) id = to;
    if (t[0] == t[1] || t[1] == t[2] || t[2] == t[0]) continue;
    view_[keep] = view_[i];
    tris_[keep++] = t;
  }
  tris_.resize(keep);
  view_.resize(keep);
}

}  // namespace sfm
