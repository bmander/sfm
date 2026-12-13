// sfm_host revisit: the S4a revisit detector (core/revisit.hpp, design INDEX 8.1) on a map dump.
//
//   sfm_host revisit DUMP [--min-gap N] [--worst N] [--pairs OUT] [--frames]
//
// Prints the counts (pose candidates, overlapping pairs, associated, unassociated), whether a
// mapper pass would be refused, the stretches of keyframes in unassociated pairs, and the --worst
// (5) unassociated pairs by view overlap. --pairs OUT writes every overlapping pair
// (i j frame_i frame_j distance_m axis_deg overlap_ij overlap_ji shared associated).
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "mapdump.hpp"
#include "revisit.hpp"

int runRevisit(int argc, char** argv) {
  std::string path, pairsOut;
  sfm::RevisitOptions o;
  int worst = 5;
  for (int i = 2; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    if (a == "--min-gap") o.minGap = std::atoi(next().c_str());
    else if (a == "--worst") worst = std::atoi(next().c_str());
    else if (a == "--pairs") pairsOut = next();
    else if (a[0] != '-' && path.empty()) path = a;
    else {
      std::fprintf(stderr, "revisit: unknown option %s\n", a.c_str());
      return 2;
    }
  }
  mapdump::Dump d;
  std::string err;
  if (path.empty() || !mapdump::load(path, d, &err)) {
    std::fprintf(stderr, "usage: sfm_host revisit DUMP [--min-gap N] [--worst N] [--pairs OUT] (%s)\n", err.c_str());
    return 2;
  }
  sfm::RevisitInput in;
  in.K = d.K;
  in.size = cv::Size(d.width, d.height);
  for (const auto& kf : d.kfs) in.poses.push_back(kf.pose);
  in.points.resize(d.kfs.size());
  for (size_t m = 0; m < d.pts.size(); m++) {
    in.X.push_back(d.pts[m].X);
    for (int k : d.pts[m].kf)
      if (k >= 0 && k < (int)d.kfs.size()) in.points[k].push_back((int)m);
  }
  const auto t0 = std::chrono::steady_clock::now();
  const sfm::RevisitReport r = sfm::detectRevisits(in, o);
  const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  std::printf("revisit: %s: %zu keyframes, %zu points; pairs more than %d kf apart: %d pose candidates, %zu overlapping, "
              "%d associated, %d unassociated -> %s (%.1f ms)\n",
              d.name.c_str(), d.kfs.size(), d.pts.size(), o.minGap, r.candidates, r.pairs.size(), r.associated, r.unassociated,
              r.refuse ? "REFUSED" : "eligible", ms);
  // Stretches: maximal runs of later keyframes j that are in an unassociated pair.
  std::vector<int> js, is;
  for (const auto& p : r.pairs)
    if (!p.associated) {
      js.push_back(p.j);
      is.push_back(p.i);
    }
  std::sort(js.begin(), js.end());
  js.erase(std::unique(js.begin(), js.end()), js.end());
  std::string st;
  int stretches = 0;
  for (size_t a = 0; a < js.size();) {
    size_t b = a;
    while (b + 1 < js.size() && js[b + 1] - js[b] <= 2) b++;
    char buf[96];
    std::snprintf(buf, sizeof buf, "%s%d-%d (t %.1f-%.1f s)", stretches ? ", " : "", js[a], js[b], d.kfs[js[a]].t - d.kfs[0].t,
                  d.kfs[js[b]].t - d.kfs[0].t);
    st += buf;
    stretches++;
    a = b + 1;
  }
  std::printf("revisit: %zu later keyframes in unassociated pairs, %d stretches%s%s\n", js.size(), stretches,
              stretches ? ": " : "", st.c_str());
  std::vector<sfm::RevisitPair> un;
  for (const auto& p : r.pairs)
    if (!p.associated) un.push_back(p);
  std::sort(un.begin(), un.end(), [](const sfm::RevisitPair& a, const sfm::RevisitPair& b) {
    return std::min(a.overlapIJ, a.overlapJI) > std::min(b.overlapIJ, b.overlapJI);
  });
  for (int q = 0; q < (int)un.size() && q < worst; q++) {
    const auto& p = un[q];
    std::printf("  worst %d: kf %d (frame %d) - kf %d (frame %d): %.3f m, %.1f deg, overlap %.0f%% / %.0f%%, shared %d\n", q + 1,
                p.i, d.kfs[p.i].frame, p.j, d.kfs[p.j].frame, p.distance, p.axisDeg, 100 * p.overlapIJ, 100 * p.overlapJI,
                p.shared);
  }
  if (!pairsOut.empty()) {
    FILE* f = std::fopen(pairsOut.c_str(), "w");
    if (!f) {
      std::fprintf(stderr, "revisit: cannot write %s\n", pairsOut.c_str());
      return 1;
    }
    std::fprintf(f, "# i j frame_i frame_j distance_m axis_deg overlap_ij overlap_ji shared associated\n");
    for (const auto& p : r.pairs)
      std::fprintf(f, "%d %d %d %d %.4f %.2f %.3f %.3f %d %d\n", p.i, p.j, d.kfs[p.i].frame, d.kfs[p.j].frame, p.distance,
                   p.axisDeg, p.overlapIJ, p.overlapJI, p.shared, p.associated ? 1 : 0);
    std::fclose(f);
  }
  return 0;
}
