#include "revisit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <unordered_map>

namespace sfm {

namespace {

struct KfInfo {
  cv::Vec3d C, axis;
  double medDepth = 0, zMin = 0, zMax = 0;
  bool ok = false;
};

// Fraction of the points of `from` that project into keyframe `to`'s image within its depth range.
double overlap(const RevisitInput& in, const std::vector<int>& from, const Pose& P, const KfInfo& to) {
  if (from.empty()) return 0;
  int n = 0, seen = 0;
  for (int m : from) {
    if (m < 0 || m >= (int)in.X.size()) continue;
    n++;
    cv::Point2d uv;
    double z = 0;
    if (!project(in.K, P, in.X[m], uv, &z)) continue;
    if (z < to.zMin || z > to.zMax) continue;
    if (uv.x < 0 || uv.y < 0 || uv.x > in.size.width - 1 || uv.y > in.size.height - 1) continue;
    seen++;
  }
  return n ? (double)seen / n : 0;
}

int sharedCount(const std::vector<int>& a, const std::vector<int>& b) {
  int n = 0;
  size_t i = 0, j = 0;
  while (i < a.size() && j < b.size()) {
    if (a[i] < b[j]) i++;
    else if (b[j] < a[i]) j++;
    else {
      n++;
      i++;
      j++;
    }
  }
  return n;
}

}  // namespace

RevisitReport detectRevisits(const RevisitInput& in, const RevisitOptions& o) {
  RevisitReport rep;
  const int K = (int)in.poses.size();
  std::vector<KfInfo> info(K);
  std::vector<std::vector<int>> sorted(K);
  std::vector<double> radii;
  for (int k = 0; k < K; k++) {
    const Pose& P = in.poses[k];
    KfInfo& f = info[k];
    f.C = P.center();
    f.axis = cv::Vec3d(P.R(2, 0), P.R(2, 1), P.R(2, 2));  // camera z in world axes
    std::vector<double> zs;
    for (int m : (k < (int)in.points.size() ? in.points[k] : std::vector<int>())) {
      if (m < 0 || m >= (int)in.X.size()) continue;
      const double z = P.apply(in.X[m])[2];
      if (z > 0) zs.push_back(z);
      sorted[k].push_back(m);
    }
    std::sort(sorted[k].begin(), sorted[k].end());
    sorted[k].erase(std::unique(sorted[k].begin(), sorted[k].end()), sorted[k].end());
    if (zs.empty()) continue;
    std::sort(zs.begin(), zs.end());
    f.medDepth = zs[zs.size() / 2];
    f.zMin = zs.front();
    f.zMax = zs.back();
    f.ok = true;
    radii.push_back(o.distFrac * f.medDepth);
  }
  if (radii.empty()) return rep;
  std::nth_element(radii.begin(), radii.begin() + radii.size() / 2, radii.end());
  const double cell = std::max(radii[radii.size() / 2], 1e-9);
  auto key = [](int64_t x, int64_t y, int64_t z) {
    return (uint64_t)((x & 0x1fffff) | ((y & 0x1fffff) << 21) | ((z & 0x1fffff) << 42));
  };
  auto cellOf = [&](double v) { return (int64_t)std::floor(v / cell); };
  std::unordered_map<uint64_t, std::vector<int>> grid;
  for (int k = 0; k < K; k++)
    if (info[k].ok) grid[key(cellOf(info[k].C[0]), cellOf(info[k].C[1]), cellOf(info[k].C[2]))].push_back(k);
  const double cosAxis = std::cos(o.maxAxisDeg * CV_PI / 180);
  for (int i = 0; i < K; i++) {
    const KfInfo& a = info[i];
    if (!a.ok) continue;
    const double r = o.distFrac * a.medDepth;  // the pair's limit is at most this
    const int64_t cx = cellOf(a.C[0]), cy = cellOf(a.C[1]), cz = cellOf(a.C[2]);
    const int64_t span = (int64_t)std::ceil(r / cell);
    for (int64_t x = cx - span; x <= cx + span; x++)
      for (int64_t y = cy - span; y <= cy + span; y++)
        for (int64_t z = cz - span; z <= cz + span; z++) {
          const auto it = grid.find(key(x, y, z));
          if (it == grid.end()) continue;
          for (int j : it->second) {
            if (j - i <= o.minGap) continue;  // each pair once, i < j
            const KfInfo& b = info[j];
            const double d = cv::norm(a.C - b.C);
            if (d >= o.distFrac * std::min(a.medDepth, b.medDepth)) continue;
            const double c = a.axis.dot(b.axis);
            if (c < cosAxis) continue;
            rep.candidates++;
            RevisitPair p;
            p.i = i;
            p.j = j;
            p.distance = d;
            p.axisDeg = std::acos(std::max(-1.0, std::min(1.0, c))) * 180 / CV_PI;
            p.overlapIJ = overlap(in, sorted[i], in.poses[j], b);
            if (p.overlapIJ < o.minOverlap) continue;
            p.overlapJI = overlap(in, sorted[j], in.poses[i], a);
            if (p.overlapJI < o.minOverlap) continue;
            p.shared = sharedCount(sorted[i], sorted[j]);
            p.associated = p.shared >= o.minShared;
            (p.associated ? rep.associated : rep.unassociated)++;
            rep.pairs.push_back(p);
          }
        }
  }
  std::sort(rep.pairs.begin(), rep.pairs.end(),
            [](const RevisitPair& x, const RevisitPair& y) { return x.i != y.i ? x.i < y.i : x.j < y.j; });
  rep.refuse = rep.unassociated >= o.refuseAt;
  return rep;
}

}  // namespace sfm
