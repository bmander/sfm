// sfm_host xpass: offline cross-pass point association on a map dump (S0 diagnostics for the
// streaming whole-scene design: "add cross-pass associations to a desk dump, then rerun the
// oracle").
//
//   sfm_host xpass DUMP DATASET --split FRAME --out OUT [--radius PX] [--max-ham H] [--ratio R]
//                  [--min-votes N] [--max-sep MM]
//
// The dump's points are split by the dataset frames of the keyframes that observe them: pass 1
// (every observation before FRAME), pass 2 (every observation at or after it), and mixed (already
// shared; left alone). Each observation gets an ORB descriptor at its pixel in that keyframe's
// image as stored (upright, size 31). For every pass-2 keyframe, each pass-1 point is projected
// with the dump's poses; the pass-2 points observed in that keyframe within --radius pixels of
// the projection, and within --max-sep mm of the pass-1 point in 3D (default 30), are compared
// by Hamming distance (the smallest over the pass-1 point's
// descriptors). The best is a vote if it is <= --max-ham and < --ratio times the second best.
// A pass-1 point is merged with the pass-2 point that got most of its votes when that is at least
// --min-votes and the choice is mutual: the pass-2 point's observations join the pass-1 point's
// (keyframes it already has are skipped), at the pass-1 point's position, and the pass-2 point
// is removed. Nothing else in the dump changes. sfm_vitime then solves over the merged map.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/features2d.hpp>
#include <opencv2/imgcodecs.hpp>

#include "mapdump.hpp"

namespace {

int hamming(const cv::Mat& a, const cv::Mat& b) { return (int)cv::norm(a, b, cv::NORM_HAMMING); }

bool frameFiles(const std::string& dir, std::map<int, std::string>& files) {
  std::ifstream f(dir + "/frames.csv");
  std::string line;
  while (std::getline(f, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::stringstream ss(line);
    std::string a, b, c;
    if (!std::getline(ss, a, ',') || !std::getline(ss, b, ',') || !std::getline(ss, c, ',')) continue;
    files[std::atoi(a.c_str())] = dir + "/" + c;
  }
  return !files.empty();
}

}  // namespace

int runXPass(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: sfm_host xpass DUMP DATASET --split FRAME --out OUT [--radius PX] [--max-ham H] "
                         "[--ratio R] [--min-votes N] [--max-sep MM]\n");
    return 2;
  }
  const std::string dumpPath = argv[2], dataset = argv[3];
  std::string out;
  int split = -1, maxHam = 50, minVotes = 2;
  double radius = 16, ratio = 0.8, maxSep = 0.03;
  for (int i = 4; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&] { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
    if (a == "--split") split = std::atoi(next().c_str());
    else if (a == "--out") out = next();
    else if (a == "--radius") radius = std::atof(next().c_str());
    else if (a == "--max-ham") maxHam = std::atoi(next().c_str());
    else if (a == "--ratio") ratio = std::atof(next().c_str());
    else if (a == "--min-votes") minVotes = std::atoi(next().c_str());
    else if (a == "--max-sep") maxSep = 1e-3 * std::atof(next().c_str());
    else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }
  mapdump::Dump d;
  std::string err;
  if (split < 0 || out.empty() || !mapdump::load(dumpPath, d, &err)) {
    std::fprintf(stderr, "xpass: need DUMP, --split and --out (%s)\n", err.c_str());
    return 2;
  }
  std::map<int, std::string> files;
  if (!frameFiles(dataset, files)) {
    std::fprintf(stderr, "xpass: no frames.csv in %s\n", dataset.c_str());
    return 2;
  }
  const int K = (int)d.kfs.size(), N = (int)d.pts.size();

  // Descriptors per observation, computed keyframe by keyframe.
  std::vector<std::vector<cv::Mat>> desc(N);
  std::vector<std::vector<int>> obsAt(K);  // point ids observed in each keyframe
  for (int i = 0; i < N; i++) {
    desc[i].resize(d.pts[i].kf.size());
    for (int j : d.pts[i].kf) obsAt[j].push_back(i);
  }
  cv::Ptr<cv::ORB> orb = cv::ORB::create(500, 1.2f, 1, 31, 0, 2, cv::ORB::HARRIS_SCORE, 31);
  for (int k = 0; k < K; k++) {
    auto it = files.find(d.kfs[k].frame);
    if (it == files.end()) continue;
    const cv::Mat img = cv::imread(it->second, cv::IMREAD_GRAYSCALE);
    if (img.empty()) continue;
    std::vector<cv::KeyPoint> kps;
    std::vector<std::pair<int, int>> who;  // (point, observation index)
    for (int i : obsAt[k]) {
      const mapdump::Point& p = d.pts[i];
      for (size_t j = 0; j < p.kf.size(); j++)
        if (p.kf[j] == k) {
          cv::KeyPoint kp(p.px[j], 31.f, 0.f);
          kp.class_id = (int)who.size();
          kps.push_back(kp);
          who.push_back({i, (int)j});
        }
    }
    cv::Mat D;
    orb->compute(img, kps, D);  // drops keypoints too near the border
    for (size_t r = 0; r < kps.size(); r++) {
      const auto& w = who[kps[r].class_id];
      desc[w.first][w.second] = D.row((int)r).clone();
    }
  }

  // Pass of each point.
  std::vector<int> pass(N, 0);
  int n1 = 0, n2 = 0, nMixed = 0;
  for (int i = 0; i < N; i++) {
    bool a = false, b = false;
    for (int j : d.pts[i].kf) (d.kfs[j].frame < split ? a : b) = true;
    pass[i] = a && b ? 3 : a ? 1 : 2;
    (pass[i] == 1 ? n1 : pass[i] == 2 ? n2 : nMixed)++;
  }

  // Votes: projection search of pass-1 points into each pass-2 keyframe.
  std::map<std::pair<int, int>, int> votes;
  long tries = 0, cand = 0;
  for (int k = 0; k < K; k++) {
    if (d.kfs[k].frame < split) continue;
    for (int i = 0; i < N; i++) {
      if (pass[i] != 1) continue;
      cv::Point2d uv;
      double z;
      if (!sfm::project(d.K, d.kfs[k].pose, d.pts[i].X, uv, &z) || uv.x < 0 || uv.y < 0 || uv.x >= d.width ||
          uv.y >= d.height)
        continue;
      tries++;
      int best = 1 << 20, second = 1 << 20, bestId = -1;
      for (int q : obsAt[k]) {
        if (pass[q] != 2) continue;
        const mapdump::Point& p2 = d.pts[q];
        size_t j = 0;
        while (p2.kf[j] != k) j++;
        if (cv::norm(cv::Point2d(p2.px[j]) - uv) > radius || desc[q][j].empty() ||
            cv::norm(p2.X - d.pts[i].X) > maxSep)
          continue;
        cand++;
        int h = 1 << 20;
        for (const cv::Mat& m : desc[i])
          if (!m.empty()) h = std::min(h, hamming(m, desc[q][j]));
        if (h < best) {
          second = best;
          best = h;
          bestId = q;
        } else if (h < second) {
          second = h;
        }
      }
      if (bestId >= 0 && best <= maxHam && best < ratio * second) votes[{i, bestId}]++;
    }
  }

  // Mutual majority choice.
  std::map<int, std::pair<int, int>> best1, best2;  // point -> (votes, partner)
  for (const auto& v : votes) {
    auto& a = best1[v.first.first];
    if (v.second > a.first) a = {v.second, v.first.second};
    auto& b = best2[v.first.second];
    if (v.second > b.first) b = {v.second, v.first.first};
  }
  std::vector<bool> removed(N, false);
  std::vector<double> sep;
  int merged = 0, added = 0;
  for (const auto& b1 : best1) {
    const int i = b1.first, q = b1.second.second;
    if (b1.second.first < minVotes || best2[q].second != i) continue;
    mapdump::Point& p1 = d.pts[i];
    const mapdump::Point& p2 = d.pts[q];
    for (size_t j = 0; j < p2.kf.size(); j++) {
      if (std::find(p1.kf.begin(), p1.kf.end(), p2.kf[j]) != p1.kf.end()) continue;
      p1.kf.push_back(p2.kf[j]);
      p1.px.push_back(p2.px[j]);
      added++;
    }
    sep.push_back(cv::norm(p1.X - p2.X));
    removed[q] = true;
    merged++;
  }
  std::vector<mapdump::Point> kept;
  for (int i = 0; i < N; i++)
    if (!removed[i]) kept.push_back(d.pts[i]);
  d.pts = kept;
  std::sort(sep.begin(), sep.end());
  auto pct = [&](double f) { return sep.empty() ? -1.0 : 1e3 * sep[std::min(sep.size() - 1, (size_t)(f * sep.size()))]; };
  std::printf("xpass: %d points (pass 1 %d, pass 2 %d, already shared %d); %ld projections, %ld candidates within "
              "%.0f px and %.0f mm, %zu voted pairs; merged %d (min votes %d, mutual), %d observations moved\n",
              N, n1, n2, nMixed, tries, cand, radius, 1e3 * maxSep, votes.size(), merged, minVotes, added);
  std::printf("xpass: separation of merged pairs before the solve, mm: p10 %.1f p50 %.1f p90 %.1f max %.1f\n",
              pct(0.1), pct(0.5), pct(0.9), sep.empty() ? -1.0 : 1e3 * sep.back());
  if (!mapdump::save(out, d)) {
    std::fprintf(stderr, "xpass: cannot write %s\n", out.c_str());
    return 1;
  }
  std::printf("wrote %s\n", out.c_str());
  return 0;
}
