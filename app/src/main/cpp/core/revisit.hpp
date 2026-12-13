// Detector of unassociated revisits (S4a; design INDEX 8.1). A global adjustment over a map that
// returns to a place without sharing map points between the visits pulls the visits apart (on
// EuRoC V1_01 the oracle moved one stretch's points 29 -> 71 mm from their second-visit twins
// while its overall error fell), so the mapper refuses a pass on such a map.
//
// A pair of keyframes (i, j) more than minGap apart (never in a common local window) is a
// revisit when, from the current poses:
//  - their camera centres are closer than distFrac * min(median scene depth of i, of j), and
//    their optical axes within maxAxisDeg;
//  - at least minOverlap of the map points i observes project into j (in front, inside the
//    image, depth within the range of j's own points), and the same the other way.
// It is associated when i and j observe at least minShared common map points, unassociated
// otherwise. The pass is refused when there are refuseAt or more unassociated pairs.
// Purely geometric; O(K * neighbours) through a grid on the camera centres.
#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "types.hpp"

namespace sfm {

struct RevisitOptions {
  int minGap = 24;          // keyframes: baWindow 8 + 16 anchors
  double distFrac = 0.5;    // of the smaller median depth
  double maxAxisDeg = 40;
  double minOverlap = 0.25;
  int minShared = 15;       // covisibility threshold
  int refuseAt = 3;         // unassociated pairs
};

struct RevisitInput {
  Intrinsics K;
  cv::Size size;
  std::vector<Pose> poses;              // per keyframe, world-to-camera
  std::vector<std::vector<int>> points;  // per keyframe: the map points it observes (ids into X)
  std::vector<cv::Vec3d> X;
};

struct RevisitPair {
  int i = -1, j = -1;  // i < j
  double distance = 0, axisDeg = 0;
  double overlapIJ = 0, overlapJI = 0;  // fraction of i's points seen by j, and of j's by i
  int shared = 0;
  bool associated = false;
};

struct RevisitReport {
  std::vector<RevisitPair> pairs;  // every overlapping pair, by (i, j)
  int associated = 0, unassociated = 0;
  int candidates = 0;  // pairs that passed the pose test
  bool refuse = false;
};

RevisitReport detectRevisits(const RevisitInput& in, const RevisitOptions& o = RevisitOptions());

}  // namespace sfm
