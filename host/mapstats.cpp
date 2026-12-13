// sfm_host mapstats: statistics of a map dump (mapdump.hpp), for the streaming whole-scene
// design (parts 1, 3c and 7).
//
//   sfm_host mapstats DUMP [--ply CLOUD] [--pairs-out FILE]
//   sfm_host mapstats --legacy MAP TRAJ [--pairs FILE]    the design study's dump + trajectory.txt
//
// Prints: keyframes, points (2+ observations), observations and their histogram; the keyframe
// span of a point; covisible keyframe pairs and per-keyframe degree; revisit keyframes on the
// estimated path (another keyframe more than 20 s / 60 s older within 0.5 m and 30 deg) with
// their stretches and pairs; the re-observation rate (share of mapped observations on points
// first seen more than 20 s earlier), overall and in the revisit keyframes; the reduced camera
// system of a full VI-BA over all keyframes (15 unknowns each): nnz of the matrix and of its
// AMD-ordered sparse Cholesky factor, factor flops, and the Schur-complement build (sum over
// points of n^2), also with the revisit pairs added as extra blocks (as loop closures would).
// With --ply (the run's cloud.ply), dense points per occupied 1 cm voxel (metres: needs a
// metric map). None of it needs ground truth; with truth in the dump, revisits on the true path
// are listed too.
#include <Eigen/SparseCholesky>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "eval.hpp"
#include "mapdump.hpp"

namespace {

struct Rcs {
  long nnzA = 0, nnzL = 0;
  double flops = 0;
  int info = 0;
};

// The reduced camera system's sparsity: 15 x 15 blocks per keyframe, a full block between
// consecutive keyframes (the IMU factor), a 6 x 6 pose block between every covisible pair and
// every extra pair. Values are placeholders that keep it positive definite.
Rcs reducedSystem(int K, const std::vector<std::pair<int, int>>& covis, const std::vector<std::pair<int, int>>& extra) {
  const int B = 15;
  std::vector<Eigen::Triplet<double>> T;
  for (int a = 0; a < K; a++)
    for (int i = 0; i < B; i++) T.emplace_back(a * B + i, a * B + i, 10.0);
  for (int a = 0; a + 1 < K; a++)
    for (int i = 0; i < B; i++)
      for (int j = 0; j < B; j++) {
        T.emplace_back(a * B + i, (a + 1) * B + j, 0.01);
        T.emplace_back((a + 1) * B + j, a * B + i, 0.01);
      }
  auto pose = [&](int a, int b) {
    for (int i = 0; i < 6; i++)
      for (int j = 0; j < 6; j++) {
        T.emplace_back(a * B + i, b * B + j, 0.01);
        T.emplace_back(b * B + j, a * B + i, 0.01);
      }
  };
  for (const auto& p : covis) pose(p.first, p.second);
  for (const auto& p : extra)
    if (p.first < K && p.second < K) pose(p.first, p.second);
  Eigen::SparseMatrix<double> A(K * B, K * B);
  A.setFromTriplets(T.begin(), T.end());
  Eigen::SimplicialLLT<Eigen::SparseMatrix<double>, Eigen::Lower, Eigen::AMDOrdering<int>> llt;
  llt.analyzePattern(A);
  llt.factorize(A);
  Rcs r;
  r.info = (int)llt.info();
  r.nnzA = (long)A.nonZeros();
  Eigen::SparseMatrix<double> L = llt.matrixL();
  r.nnzL = (long)L.nonZeros();
  for (int c = 0; c < L.outerSize(); c++) {
    const double nc = L.outerIndexPtr()[c + 1] - L.outerIndexPtr()[c];
    r.flops += nc * nc;
  }
  return r;
}

double plyDensePerVoxel(const std::string& path, int skip, double voxel, long* nDense) {
  std::ifstream f(path, std::ios::binary);
  if (!f) return -1;
  std::string line;
  long n = 0;
  while (std::getline(f, line)) {
    if (line.rfind("element vertex", 0) == 0) n = std::atol(line.c_str() + 15);
    if (line == "end_header") break;
  }
  std::vector<cv::Vec3d> pts;
  char rec[15];
  for (long i = 0; i < n && f.read(rec, 15); i++) {
    if (i < skip) continue;
    float x[3];
    std::memcpy(x, rec, 12);
    pts.emplace_back(x[0], x[1], x[2]);
  }
  *nDense = (long)pts.size();
  return eval::pointsPerVoxel(pts, voxel);
}

}  // namespace

int runMapStats(int argc, char** argv) {
  std::string dumpPath, legacyMap, legacyTraj, pairsIn, pairsOut, ply;
  for (int i = 2; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    if (a == "--legacy") {
      legacyMap = next();
      legacyTraj = next();
    } else if (a == "--pairs") pairsIn = next();
    else if (a == "--pairs-out") pairsOut = next();
    else if (a == "--ply") ply = next();
    else if (a[0] != '-' && dumpPath.empty()) dumpPath = a;
    else {
      std::fprintf(stderr, "mapstats: unknown option %s\n", a.c_str());
      return 2;
    }
  }
  mapdump::Dump d;
  std::string err;
  const bool ok = !legacyMap.empty() ? mapdump::loadLegacy(legacyMap, legacyTraj, d, &err)
                                     : !dumpPath.empty() && mapdump::load(dumpPath, d, &err);
  if (!ok) {
    std::fprintf(stderr, "mapstats: %s\n", err.empty() ? "usage: sfm_host mapstats DUMP | --legacy MAP TRAJ" : err.c_str());
    return 2;
  }
  const int K = (int)d.kfs.size();
  std::vector<double> kt(K);
  std::vector<sfm::Pose> P(K), Pt;
  bool truth = K > 0;
  for (int k = 0; k < K; k++) {
    kt[k] = d.kfs[k].t;
    P[k] = d.kfs[k].pose;
    truth = truth && d.kfs[k].hasTruth;
  }
  if (truth)
    for (int k = 0; k < K; k++) Pt.push_back(d.kfs[k].truth);
  long obs = 0;
  int maxKf = -1;
  for (const auto& p : d.pts) {
    obs += (long)p.kf.size();
    for (int k : p.kf) maxKf = std::max(maxKf, k);
  }
  std::printf("map %s%s: %d keyframes (%.1f s, %.2f per s)", d.legacy ? "(legacy) " : "", d.name.c_str(), K,
              K > 1 ? kt.back() - kt.front() : 0.0, K > 1 ? (K - 1) / (kt.back() - kt.front()) : 0.0);
  if (d.sparseShown >= 0) std::printf(", sparse shown %d, dense %d", d.sparseShown, d.dense);
  std::printf("%s\n", d.legacy ? "" : d.metric ? ", metric" : ", not metric");
  if (d.mapperOn)
    std::printf("mapper: %d passes, %d applied (epoch %lld), %d rejected, %d refused%s\n", d.mapperPasses, d.mapperApplied,
                d.mapEpoch, d.mapperRejected, d.mapperRefused,
                d.mapperHold > 0 ? (", HELD by " + std::to_string(d.mapperHold) + " unassociated revisit pairs").c_str() : "");
  if (maxKf >= K) {
    std::fprintf(stderr, "mapstats: observations reference keyframe %d of %d\n", maxKf, K);
    return 2;
  }
  {
    double path = 0;
    cv::Vec3d lo(1e9, 1e9, 1e9), hi(-1e9, -1e9, -1e9);
    for (int k = 0; k < K; k++) {
      if (k) path += cv::norm(P[k].center() - P[k - 1].center());
      for (int a = 0; a < 3; a++) {
        lo[a] = std::min(lo[a], P[k].center()[a]);
        hi[a] = std::max(hi[a], P[k].center()[a]);
      }
    }
    std::printf("path %.1f, extent %.2f x %.2f x %.2f (map units)\n", path, hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
  }
  std::printf("points (2+ obs) %zu, observations %ld (%.2f per point)\n", d.pts.size(), obs,
              d.pts.empty() ? 0.0 : (double)obs / d.pts.size());
  {
    long h[13] = {};
    for (const auto& p : d.pts) h[std::min<size_t>(p.kf.size(), 12)]++;
    std::printf("obs per point:");
    for (int n = 2; n <= 12; n++) std::printf(" %s%d: %ld", n == 12 ? ">=" : "", n, h[n]);
    long mid = 0;
    for (int n = 5; n <= 11; n++) mid += h[n];
    std::printf("\n  grouped: 2: %ld, 3: %ld, 4: %ld, 5-11: %ld, 12+: %ld\n", h[2], h[3], h[4], mid, h[12]);
  }
  std::vector<std::vector<int>> pointKfs;
  for (const auto& p : d.pts) pointKfs.push_back(p.kf);
  // Revisits on the estimated path.
  int st20 = 0, st60 = 0;
  std::vector<std::pair<int, int>> pairs20;
  const std::vector<char> rev20 = eval::revisitKeyframes(kt, P, 20, 0.5, 30, &st20, &pairs20);
  const std::vector<char> rev60 = eval::revisitKeyframes(kt, P, 60, 0.5, 30, &st60);
  const eval::Reobs ro = eval::reobservation(kt, pointKfs, 20, &rev20);
  long over24 = 0;
  for (const auto& ks : pointKfs)
    if (!ks.empty() && *std::max_element(ks.begin(), ks.end()) - *std::min_element(ks.begin(), ks.end()) > 24) over24++;
  std::printf("keyframe span of a point: p50 %d p90 %d p99 %d max %d (%.1f s); > 24 kf: %ld\n", ro.spanP50, ro.spanP90,
              ro.spanP99, ro.maxSpanKf, ro.maxSpanS, over24);
  // Covisibility.
  std::unordered_map<uint64_t, int> shared;
  double sumN2 = 0, schurProducts = 0;
  for (const auto& ks : pointKfs) {
    const double n = (double)ks.size();
    sumN2 += n * n;
    schurProducts += n * (n + 1) / 2;
    for (size_t i = 0; i < ks.size(); i++)
      for (size_t j = i + 1; j < ks.size(); j++) {
        const uint64_t a = (uint64_t)std::min(ks[i], ks[j]), b = (uint64_t)std::max(ks[i], ks[j]);
        if (a != b) shared[a * (uint64_t)K + b]++;
      }
  }
  std::vector<std::pair<int, int>> covis;
  std::vector<int> deg(K, 0);
  long ge15 = 0;
  for (const auto& s : shared) {
    const int a = (int)(s.first / K), b = (int)(s.first % K);
    covis.push_back({a, b});
    deg[a]++;
    deg[b]++;
    ge15 += s.second >= 15;
  }
  std::sort(covis.begin(), covis.end());
  std::sort(deg.begin(), deg.end());
  if (K > 0)
    std::printf("covisibility: %zu keyframe pairs share a point (%ld share 15 or more); per keyframe p50 %d p90 %d max %d\n",
                covis.size(), ge15, deg[K / 2], deg[K * 9 / 10], deg[K - 1]);
  const long n20 = std::count(rev20.begin(), rev20.end(), 1), n60 = std::count(rev60.begin(), rev60.end(), 1);
  std::printf("revisits (estimated path, within 0.5 m and 30 deg): > 20 s: %ld keyframes in %d stretches, %zu pairs; "
              "> 60 s: %ld keyframes in %d stretches\n",
              n20, st20, pairs20.size(), n60, st60);
  if (truth) {
    int t20 = 0, t60 = 0;
    const std::vector<char> a = eval::revisitKeyframes(kt, Pt, 20, 0.5, 30, &t20);
    const std::vector<char> b = eval::revisitKeyframes(kt, Pt, 60, 0.5, 30, &t60);
    const eval::Reobs rt = eval::reobservation(kt, pointKfs, 20, &a);
    std::printf("revisits (true path): > 20 s: %ld keyframes in %d stretches (re-observation in them %.1f%%); > 60 s: %ld "
                "in %d\n",
                (long)std::count(a.begin(), a.end(), 1), t20, 100 * rt.subsetRate, (long)std::count(b.begin(), b.end(), 1),
                t60);
  }
  if (!pairsOut.empty()) {
    FILE* f = std::fopen(pairsOut.c_str(), "w");
    if (f) {
      for (const auto& p : pairs20) std::fprintf(f, "%d %d\n", p.first, p.second);
      std::fclose(f);
    }
  }
  std::printf("re-observation: %.2f%% of %ld observations on points first seen > 20 s earlier; in the > 20 s revisit "
              "keyframes %.2f%% (%ld obs)\n",
              100 * ro.rate, ro.obs, 100 * ro.subsetRate, ro.subsetObs);
  // Reduced camera system.
  const Rcs r0 = reducedSystem(K, covis, {});
  std::printf("reduced camera system (full VI-BA, 15 x %d = %d unknowns): nnz(A) %ld, AMD Cholesky nnz(L) %ld (%.1f MB), "
              "factor flops %.3g%s\n",
              K, 15 * K, r0.nnzA, r0.nnzL, r0.nnzL * 12 / 1e6, r0.flops, r0.info ? " (factorisation FAILED)" : "");
  std::vector<std::pair<int, int>> extra = pairs20;
  if (!pairsIn.empty()) {
    extra.clear();
    std::ifstream pf(pairsIn);
    int a, b;
    while (pf >> a >> b) extra.push_back({a, b});
  }
  const Rcs r1 = reducedSystem(K, covis, extra);
  std::printf("  with %zu revisit pairs%s as extra blocks: nnz(A) %ld, nnz(L) %ld (%.1f MB), factor flops %.3g\n", extra.size(),
              pairsIn.empty() ? " (> 20 s, estimated path)" : (" from " + pairsIn).c_str(), r1.nnzA, r1.nnzL,
              r1.nnzL * 12 / 1e6, r1.flops);
  std::printf("Schur complement build: sum over points of n^2 = %.3g; camera-camera block products (lower triangle) %.3g, "
              "about %.2g flops at 216 per 6x3x6 product\n",
              sumN2, schurProducts, 216 * schurProducts);
  std::printf("dense reduced system as vi_ba solves it today (Eigen::LLT on n x n): n = %d, %.2f GB per matrix, "
              "factorisation %.3g flops\n",
              15 * K, 8.0 * 15 * K * 15 * K / 1e9, std::pow(15.0 * K, 3) / 3);
  if (!ply.empty()) {
    long nd = 0;
    const double v = plyDensePerVoxel(ply, std::max(0, d.sparseShown), 0.01, &nd);
    std::printf("dense: %ld points, %.2f per occupied 1 cm voxel%s\n", nd, v, d.metric ? "" : " (map units, not metres)");
  }
  return 0;
}
