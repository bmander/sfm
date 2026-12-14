#include "mesh.hpp"

#include <algorithm>
#include <cmath>
#include <queue>
#include <set>

#include <opencv2/imgproc.hpp>

namespace sfm {
namespace {

constexpr double kMaxEdge = 0.2;        // of the image width: longer edges span more than is known
constexpr double kPlainEdge = 0.12;     // where the surface is too plain to compare its look
constexpr double kMinFacing = 0.17;     // cosine between the view ray and the normal (80 degrees)
constexpr double kMaxDepthRatio = 1.25; // across a triangle: more is a depth edge, not a surface
constexpr double kBehind = 0.04;        // relative depth a point must be behind a triangle to contradict it
constexpr double kSameLook = 0.65, kOtherLook = 0.35;  // correlation of the interior in two views
constexpr double kMinAngle = 12 * CV_PI / 180;  // in a triangle: no needles
constexpr double kMaxFold = -0.5;       // cosine between neighbours' normals: at most 120 degrees
constexpr double kApart = 4;            // corners, in standard deviations of their positions
constexpr int kMaxNew = 600;            // triangles a keyframe
constexpr size_t kSettled = 40;         // a smaller sheet is replaced when another start grows larger

cv::Vec3d toCamera(const Pose& P, const cv::Vec3d& X) { return P.R * X + P.t; }

float bilinear(const cv::Mat& m, float x, float y) {
  const int xi = (int)x, yi = (int)y;
  const float a = x - xi, b = y - yi;
  const uchar *p = m.ptr<uchar>(yi) + xi, *q = m.ptr<uchar>(yi + 1) + xi;
  return (1 - b) * ((1 - a) * p[0] + a * p[1]) + b * ((1 - a) * q[0] + a * q[1]);
}

}  // namespace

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
      ok = X(tris_[t].v[i], &p, nullptr);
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

Mesh::Look Mesh::look(const std::array<cv::Vec3d, 3>& X, const View& a, const std::vector<View>& earlier) const {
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
  if (!b) return Look::NoView;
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
  if (va.size() < 40) return Look::NoView;
  double ma = 0, mb = 0, aa = 0, bb = 0, ab = 0;
  for (size_t i = 0; i < va.size(); i++) ma += va[i], mb += vb[i];
  ma /= va.size();
  mb /= va.size();
  for (size_t i = 0; i < va.size(); i++) {
    aa += (va[i] - ma) * (va[i] - ma);
    bb += (vb[i] - mb) * (vb[i] - mb);
    ab += (va[i] - ma) * (vb[i] - mb);
  }
  if (aa < 16.0 * va.size() && bb < 16.0 * va.size()) return Look::Plain;
  const double c = ab / std::sqrt(std::max(1e-9, aa * bb));
  return c > kSameLook ? Look::Same : c < kOtherLook ? Look::Different : Look::Plain;
}

// One keyframe's growth: the sheet's triangles and the confident points as this view sees them.
struct Mesh::Grower {
  struct P {
    cv::Point2d u;   // projection
    cv::Vec3d X;
    double z, sigma;
  };
  using Edge = std::pair<int, int>;  // directed, as its triangle lists it
  static constexpr double kGrid = 12;

  Mesh& m;
  const View& now;
  const std::vector<View>& earlier;
  const Position& pos;
  std::map<int, P> pt;                    // points in view, by id
  std::map<Edge, int> owner;              // directed edge -> triangle, the whole sheet
  std::vector<std::vector<int>> cell;     // points by image cell
  std::vector<std::vector<int>> triCell;  // the sheet's triangles in view, by the cells their box covers
  std::vector<char> inView;               // triangle: all corners in view and facing the camera
  std::set<int> vertex;                   // the sheet's points
  int nx, ny, added = 0;

  Grower(Mesh& mesh, const View& n, const std::vector<View>& e, const Position& p)
      : m(mesh), now(n), earlier(e), pos(p), nx((int)(mesh.size_.width / kGrid) + 1), ny((int)(mesh.size_.height / kGrid) + 1) {
    cell.resize(nx * ny);
    triCell.resize(nx * ny);
  }

  int cx(double u) const { return std::min(nx - 1, std::max(0, (int)(u / kGrid))); }
  int cy(double v) const { return std::min(ny - 1, std::max(0, (int)(v / kGrid))); }
  static double cross(const cv::Point2d& a, const cv::Point2d& b, const cv::Point2d& c) { return (b - a).cross(c - a); }

  bool addPoint(int id) {
    if (pt.count(id)) return true;
    P p;
    if (!pos(id, &p.X, &p.sigma) || !project(m.K_, now.pose, p.X, p.u, &p.z)) return false;
    if (p.u.x < 0 || p.u.y < 0 || p.u.x >= m.size_.width || p.u.y >= m.size_.height) return false;
    pt[id] = p;
    cell[cy(p.u.y) * nx + cx(p.u.x)].push_back(id);
    return true;
  }
  // Puts triangle t in the lookups.
  void index(int t) {
    const Tri& q = m.tris_[t];
    for (int i = 0; i < 3; i++) {
      owner[{q.v[i], q.v[(i + 1) % 3]}] = t;
      vertex.insert(q.v[i]);
    }
    inView.resize(m.tris_.size(), 0);
    const auto a = pt.find(q.v[0]), b = pt.find(q.v[1]), c = pt.find(q.v[2]);
    inView[t] = a != pt.end() && b != pt.end() && c != pt.end() && cross(a->second.u, b->second.u, c->second.u) > 0;
    if (!inView[t]) return;
    const cv::Point2d &A = a->second.u, &B = b->second.u, &C = c->second.u;
    for (int y = cy(std::min({A.y, B.y, C.y})); y <= cy(std::max({A.y, B.y, C.y})); y++)
      for (int x = cx(std::min({A.x, B.x, C.x})); x <= cx(std::max({A.x, B.x, C.x})); x++) triCell[y * nx + x].push_back(t);
  }
  static cv::Vec3d normal(const cv::Vec3d& a, const cv::Vec3d& b, const cv::Vec3d& c) {
    const cv::Vec3d n = (b - a).cross(c - a);
    return n * (1 / std::max(1e-300, cv::norm(n)));
  }

  // Shape, depth, fold and spacing: everything but the look and the neighbourhood. nb: the
  // neighbour's normal, if any.
  bool fits(const P& a, const P& b, const P& c, double maxEdge, const cv::Vec3d* nb) const {
    if (cross(a.u, b.u, c.u) <= 1e-6) return false;  // facing the camera, in the sheet's turning sense
    const P* p[3] = {&a, &b, &c};
    double zmin = 1e300, zmax = 0;
    for (int i = 0; i < 3; i++) {
      const P &q = *p[i], &r = *p[(i + 1) % 3], &o = *p[(i + 2) % 3];
      zmin = std::min(zmin, q.z);
      zmax = std::max(zmax, q.z);
      if (cv::norm(q.u - r.u) > maxEdge) return false;
      const cv::Vec3d d = r.X - q.X, e = o.X - q.X;
      const double l = cv::norm(d);
      if (l < kApart * std::max(q.sigma, r.sigma)) return false;
      if (std::acos(std::min(1.0, std::max(-1.0, d.dot(e) / std::max(1e-300, l * cv::norm(e))))) < kMinAngle) return false;
    }
    if (zmax > kMaxDepthRatio * zmin) return false;
    const cv::Vec3d n = normal(a.X, b.X, c.X), ray = a.X - now.pose.center();
    if (std::abs(n.dot(ray)) < kMinFacing * cv::norm(ray)) return false;
    return !nb || n.dot(*nb) > kMaxFold;
  }

  // Is the image triangle free of the sheet's points and edges (at about its depth)?
  bool free(int ia, int ib, int ic) const {
    const P &a = pt.at(ia), &b = pt.at(ib), &c = pt.at(ic);
    const double x0 = std::min({a.u.x, b.u.x, c.u.x}), x1 = std::max({a.u.x, b.u.x, c.u.x});
    const double y0 = std::min({a.u.y, b.u.y, c.u.y}), y1 = std::max({a.u.y, b.u.y, c.u.y});
    const double z = (a.z + b.z + c.z) / 3;
    auto inside = [](const cv::Point2d& p, const cv::Point2d& q, const cv::Point2d& r, const cv::Point2d& x) {
      return cross(p, q, x) > 1e-9 && cross(q, r, x) > 1e-9 && cross(r, p, x) > 1e-9;
    };
    const cv::Point2d mid = (a.u + b.u + c.u) * (1.0 / 3);
    for (int y = cy(y0); y <= cy(y1); y++)
      for (int x = cx(x0); x <= cx(x1); x++) {
        for (int id : cell[y * nx + x])
          if (id != ia && id != ib && id != ic && vertex.count(id) && inside(a.u, b.u, c.u, pt.at(id).u) &&
              std::abs(pt.at(id).z - z) < 0.15 * z)
            return false;
        for (int t : triCell[y * nx + x]) {
          const Tri& q = m.tris_[t];
          const P* r[3] = {&pt.at(q.v[0]), &pt.at(q.v[1]), &pt.at(q.v[2])};
          if (std::abs((r[0]->z + r[1]->z + r[2]->z) / 3 - z) > 0.15 * z) continue;
          if (inside(r[0]->u, r[1]->u, r[2]->u, mid)) return false;
          for (int e = 0; e < 3; e++) {
            const int p = q.v[e], s = q.v[(e + 1) % 3];
            for (const auto& f : {std::make_pair(ib, ic), std::make_pair(ic, ia)}) {
              if (p == f.first || p == f.second || s == f.first || s == f.second) continue;
              const cv::Point2d &A = pt.at(p).u, &B = pt.at(s).u, &C = pt.at(f.first).u, &D = pt.at(f.second).u;
              if (cross(A, B, C) * cross(A, B, D) < 0 && cross(C, D, A) * cross(C, D, B) < 0) return false;
            }
          }
        }
      }
    return true;
  }

  bool looksRight(const P& a, const P& b, const P& c) const {
    const Look l = m.look({a.X, b.X, c.X}, now, earlier);
    if (l == Look::Same) return true;
    if (l != Look::Plain) return false;
    const double e = std::max({cv::norm(a.u - b.u), cv::norm(b.u - c.u), cv::norm(c.u - a.u)});
    return e < kPlainEdge * m.size_.width;
  }

  void add(int a, int b, int c) {
    Tri t;
    t.v = {a, b, c};
    m.tris_.push_back(t);
    index((int)m.tris_.size() - 1);
    added++;
  }

  // The best triangle on the open side of border edge (a, b) of triangle `t`; -1 none.
  int third(int ia, int ib, int t) const {
    // The sheet lists the edge a -> b; its neighbour must list b -> a.
    const P &a = pt.at(ib), &b = pt.at(ia);
    const Tri& q = m.tris_[t];
    const cv::Vec3d nb = normal(pt.at(q.v[0]).X, pt.at(q.v[1]).X, pt.at(q.v[2]).X);
    const double maxEdge = kMaxEdge * m.size_.width, l = cv::norm(a.u - b.u);
    const double reach = std::min(maxEdge, std::max(40.0 * m.size_.width / 640, 1.6 * l));
    const cv::Point2d mid = (a.u + b.u) * 0.5;
    std::vector<std::pair<double, int>> c;
    for (int y = cy(mid.y - reach); y <= cy(mid.y + reach); y++)
      for (int x = cx(mid.x - reach); x <= cx(mid.x + reach); x++)
        for (int id : cell[y * nx + x]) {
          if (id == ia || id == ib) continue;
          const P& p = pt.at(id);
          if (owner.count({ia, id}) || owner.count({id, ib})) continue;  // that side of the edge is taken
          if (!fits(a, b, p, maxEdge, &nb) || !spaced(id)) continue;
          const cv::Point2d u = a.u - p.u, v = b.u - p.u;
          c.push_back({-std::atan2(std::abs(u.cross(v)), u.dot(v)), id});
        }
    std::sort(c.begin(), c.end());
    int tried = 0;
    for (const auto& k : c) {
      if (!free(ib, ia, k.second)) continue;
      if (looksRight(a, b, pt.at(k.second))) return k.second;
      if (++tried >= 3) break;
    }
    return -1;
  }

  // Far enough from the sheet's points to add shape rather than noise?
  bool spaced(int id) const {
    if (vertex.count(id)) return true;
    const P& p = pt.at(id);
    const double r = std::min(30.0, kApart * p.sigma / p.z * m.K_.fx);
    for (int y = cy(p.u.y - r); y <= cy(p.u.y + r); y++)
      for (int x = cx(p.u.x - r); x <= cx(p.u.x + r); x++)
        for (int o : cell[y * nx + x])
          if (vertex.count(o) && cv::norm(pt.at(o).X - p.X) < kApart * std::max(p.sigma, pt.at(o).sigma)) return false;
    return true;
  }

  void grow() {
    struct Item {
      double error;
      Edge e;
      bool operator<(const Item& o) const { return error > o.error; }
    };
    std::priority_queue<Item> queue;
    auto push = [&](int t) {
      if (!inView[t]) return;
      const Tri& q = m.tris_[t];
      for (int i = 0; i < 3; i++) {
        const int a = q.v[i], b = q.v[(i + 1) % 3];
        if (!owner.count({b, a})) queue.push({std::max(pt.at(a).sigma / pt.at(a).z, pt.at(b).sigma / pt.at(b).z), {a, b}});
      }
    };
    for (int t = 0; t < (int)m.tris_.size(); t++) push(t);
    while (!queue.empty() && added < kMaxNew) {
      const Edge e = queue.top().e;
      queue.pop();
      const auto it = owner.find(e);
      if (it == owner.end() || owner.count({e.second, e.first})) continue;
      const int c = third(e.first, e.second, it->second);
      if (c < 0) continue;
      add(e.second, e.first, c);
      push((int)m.tris_.size() - 1);
    }
  }

  // Points that fall well inside a triangle of the sheet and near it split it in three.
  void refine(const std::vector<Seen>& seen) {
    for (const Seen& s : seen) {
      const auto it = pt.find(s.id);
      if (it == pt.end() || vertex.count(s.id) || added >= kMaxNew) continue;
      const P& p = it->second;
      for (int t : triCell[cy(p.u.y) * nx + cx(p.u.x)]) {
        const Tri q = m.tris_[t];
        const P &a = pt.at(q.v[0]), &b = pt.at(q.v[1]), &c = pt.at(q.v[2]);
        const double A = cross(a.u, b.u, c.u), wa = cross(b.u, c.u, p.u) / A, wb = cross(c.u, a.u, p.u) / A, wc = 1 - wa - wb;
        if (std::min({wa, wb, wc}) < 0.12 || std::abs(p.z - (wa * a.z + wb * b.z + wc * c.z)) > 0.1 * p.z) continue;
        const double maxEdge = kMaxEdge * m.size_.width;
        if (!spaced(s.id) || !fits(a, b, p, maxEdge, nullptr) || !fits(b, c, p, maxEdge, nullptr) || !fits(c, a, p, maxEdge, nullptr)) break;
        for (int i = 0; i < 3; i++) owner.erase({q.v[i], q.v[(i + 1) % 3]});
        m.tris_[t].v = {q.v[0], q.v[1], s.id};
        m.tris_[t].against = 0;
        index(t);  // its old cells stay listed: harmless, they are only a lookup
        add(q.v[1], q.v[2], s.id);
        add(q.v[2], q.v[0], s.id);
        break;
      }
    }
  }
};

void Mesh::addKeyframe(const std::vector<Seen>& seen, const View& now, const std::vector<View>& earlier, const Position& X) {
  // What this keyframe sees through the sheet.
  if (!tris_.empty()) {
    const Depth d = depth(now.pose, X);
    for (const Seen& p : seen) {
      const int x = (int)(p.px.x / kCell), y = (int)(p.px.y / kCell);
      if (x < 0 || y < 0 || x >= d.z.cols || y >= d.z.rows || d.tri(y, x) < 0) continue;
      Tri& t = tris_[d.tri(y, x)];
      if (t.v[0] == p.id || t.v[1] == p.id || t.v[2] == p.id) continue;
      if (d.z(y, x) < (1 - kBehind) * toCamera(now.pose, p.X)[2]) t.against++;
    }
    const size_t before = tris_.size();
    tris_.erase(std::remove_if(tris_.begin(), tris_.end(),
                               [&](const Tri& t) {
                                 cv::Vec3d p;
                                 return t.against >= 2 || !X(t.v[0], &p, nullptr) || !X(t.v[1], &p, nullptr) || !X(t.v[2], &p, nullptr);
                               }),
                tris_.end());
    if (tris_.size() != before) keepLargestPart();
  }
  auto run = [&](const std::vector<int>* start) {
    Grower g(*this, now, earlier, X);
    for (const Seen& p : seen) g.addPoint(p.id);
    const Depth d = tris_.empty() ? Depth() : depth(now.pose, X);
    for (const Tri& t : tris_)
      for (int id : t.v) {
        // The sheet's own points, where this view is not blocked by the sheet.
        cv::Vec3d p;
        cv::Point2d uv;
        double z;
        if (g.pt.count(id) || !X(id, &p, nullptr) || !project(K_, now.pose, p, uv, &z)) continue;
        const float f = d.at(cv::Point2f((float)uv.x, (float)uv.y));
        if (f > 0 && z > (1 + kBehind) * f) continue;
        g.addPoint(id);
      }
    for (int t = 0; t < (int)tris_.size(); t++) g.index(t);
    if (start) g.add((*start)[0], (*start)[1], (*start)[2]);
    g.refine(seen);
    g.grow();
  };
  if (!tris_.empty()) run(nullptr);
  if (tris_.size() >= kSettled || seen.size() < 20) return;

  // No sheet to speak of: try to start one at the best known triangles of this view.
  cv::Subdiv2D sub(cv::Rect(0, 0, size_.width, size_.height));
  std::map<std::pair<float, float>, int> at;
  for (size_t i = 0; i < seen.size(); i++) {
    const cv::Point2f q = seen[i].px;
    if (q.x < 0 || q.y < 0 || q.x >= size_.width || q.y >= size_.height || !at.emplace(std::make_pair(q.x, q.y), (int)i).second) continue;
    sub.insert(q);
  }
  std::vector<cv::Vec6f> list;
  sub.getTriangleList(list);
  Grower g(*this, now, earlier, X);
  for (const Seen& p : seen) g.addPoint(p.id);
  std::vector<std::pair<double, std::vector<int>>> start;
  for (const cv::Vec6f& q : list) {
    std::vector<int> id;
    for (int i = 0; i < 3; i++) {
      const auto it = at.find({q[2 * i], q[2 * i + 1]});
      if (it != at.end() && g.pt.count(seen[it->second].id)) id.push_back(seen[it->second].id);
    }
    if (id.size() != 3) continue;
    if (Grower::cross(g.pt[id[0]].u, g.pt[id[1]].u, g.pt[id[2]].u) < 0) std::swap(id[1], id[2]);
    const Grower::P &a = g.pt[id[0]], &b = g.pt[id[1]], &c = g.pt[id[2]];
    if (!g.fits(a, b, c, kPlainEdge * size_.width, nullptr)) continue;
    start.push_back({std::max({a.sigma / a.z, b.sigma / b.z, c.sigma / c.z}), id});
  }
  std::sort(start.begin(), start.end());
  std::vector<Tri> best = tris_;
  int tried = 0;
  for (const auto& s : start) {
    const Grower::P &a = g.pt[s.second[0]], &b = g.pt[s.second[1]], &c = g.pt[s.second[2]];
    if (look({a.X, b.X, c.X}, now, earlier) != Look::Same) continue;
    tris_.clear();
    run(&s.second);
    if (tris_.size() > best.size()) best = tris_;
    if (++tried >= 3) break;
  }
  tris_ = best;
}

// Triangles joined by edges to the largest group; the rest is dropped.
void Mesh::keepLargestPart() {
  std::map<std::pair<int, int>, int> edge;
  for (int t = 0; t < (int)tris_.size(); t++)
    for (int i = 0; i < 3; i++) edge[{tris_[t].v[i], tris_[t].v[(i + 1) % 3]}] = t;
  std::vector<int> part(tris_.size(), -1), stack;
  std::vector<int> count;
  for (int t = 0; t < (int)tris_.size(); t++) {
    if (part[t] >= 0) continue;
    const int p = (int)count.size();
    count.push_back(0);
    part[t] = p;
    stack.push_back(t);
    while (!stack.empty()) {
      const int q = stack.back();
      stack.pop_back();
      count[p]++;
      for (int i = 0; i < 3; i++) {
        const auto it = edge.find({tris_[q].v[(i + 1) % 3], tris_[q].v[i]});
        if (it == edge.end() || part[it->second] >= 0) continue;
        part[it->second] = p;
        stack.push_back(it->second);
      }
    }
  }
  if (count.size() < 2) return;
  const int big = (int)(std::max_element(count.begin(), count.end()) - count.begin());
  size_t keep = 0;
  for (size_t t = 0; t < tris_.size(); t++)
    if (part[t] == big) tris_[keep++] = tris_[t];
  tris_.resize(keep);
}

void Mesh::rename(int from, int to) {
  bool any = false;
  for (Tri& t : tris_)
    for (int& id : t.v)
      if (id == from) {
        id = to;
        any = true;
      }
  if (!any) return;
  // Triangles that lost an edge, or that list one another triangle now lists too, go.
  std::map<std::pair<int, int>, int> edge;
  size_t keep = 0;
  for (const Tri t : tris_) {
    bool ok = t.v[0] != t.v[1] && t.v[1] != t.v[2] && t.v[2] != t.v[0];
    for (int i = 0; i < 3 && ok; i++) ok = !edge.count({t.v[i], t.v[(i + 1) % 3]});
    if (!ok) continue;
    for (int i = 0; i < 3; i++) edge[{t.v[i], t.v[(i + 1) % 3]}] = 1;
    tris_[keep++] = t;
  }
  tris_.resize(keep);
  keepLargestPart();
}

}  // namespace sfm
