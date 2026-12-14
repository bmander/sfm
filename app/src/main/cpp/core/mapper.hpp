// S4a's global mapper (design briefs s4a1-3 with the reviewer's rulings, INDEX 3 and 9): one
// visual-inertial bundle adjustment over every keyframe and map point of the scan so far
// (vi_ba_sparse), run on its own thread on a copy of the map, its result applied at a later
// keyframe. Off by default (Config::mapper).
//
// This file holds the parts that do not touch the scanner: the job (the copy, taken on the
// tracking thread), the pass (solved on the mapper thread) and its result. The scanner posts,
// collects, gates and applies (scanner.cpp).
//
// The pass:
//  - keyframes with an inertial state are full 15-DoF, the others pose-only; keyframe 0 is fully
//    fixed and gravity's direction is refined (2 DoF);
//  - IMU links between consecutive keyframes with state are re-preintegrated from the scan's
//    ImuLog at the job's time offset and the keyframes' current biases, where the raw IMU is
//    complete (no gap over 50 ms) and the span is under maxLinkS;
//  - vision is reprojection factors only (window poses are initial values, never priors);
//  - Levenberg-Marquardt warm-started from the copy, at most maxIterations;
//  - then the result is levelled: rotated about the origin so that the estimated gravity is -z;
//  - observations whose residual exceeds outlierPx are listed for removal.
// Lever arm, focal length and time offset are held fixed (anti-soaking ruling, INDEX 9).
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "imu_log.hpp"
#include "revisit.hpp"
#include "types.hpp"
#include "vi_ba.hpp"

namespace sfm {

struct MapperOptions {
  // The gauge is keyframe 0's pose (with refined gravity, the 4-DoF VI gauge). The first state
  // keyframe's velocity is estimated and its biases carry a prior at the job's values with these
  // sigmas (rad/s, m/s^2; the window bundle adjustment's; 0: no prior), as in the window. The
  // lead's ruling after the S4a gauge study: holding keyframe 0's velocity and biases as well
  // (fixFirstState, "A", kept for comparison: SFM_MAPPER_GAUGE_A) anchors the map's scale at the
  // start's (gentle, true projections: +1.6% against truth, -0.04% under the default).
  bool fixFirstState = false;
  double firstBiasSigmaG = 1e-3, firstBiasSigmaA = 0.02;
  int maxIterations = 8;
  double maxLinkS = 2.5;      // until amendment 2's measured L replaces it
  double maxImuGapS = 0.05;   // a link over a raw-IMU gap longer than this is dropped
  double linkHoldS = 0.01;    // as Vio's links (Vio::kLinkHoldS)
  double outlierPx = 3.0;     // at 640 px width
  double huberPx = 1.5;
  double pixelSigma = 1.0;
  double readoutS = 0;        // rolling-shutter readout, first to last row (Config::readoutS; 0: global shutter)
  RevisitOptions revisit;
  bool revisitGate = true;    // refuse the pass on unassociated revisits; false: only report them
  // Cross-visit observations (S4a; the matcher that makes them is S2's): a point's observations
  // fall into visits, split where consecutive observing keyframes are more than crossVisitGap
  // apart (the revisit detector's minGap); those after its first visit are flagged, solved
  // under a Cauchy kernel (crossVisitKernel), and after the pass a point whose flagged
  // observations' RMS residual exceeds unmergeSigma pixel sigmas is split: the flagged
  // observations become a new point (un-merge).
  int crossVisitGap = 24;
  bool crossVisitKernel = true;
  double unmergeSigma = 3.0;
};

// The copy a pass works on. kfs[k] is keyframe k (all keyframes 0..ks).
struct MapperJob {
  int ks = -1;            // newest keyframe in the job
  uint64_t mapEpoch = 0;  // the map's epoch when the job was taken
  double td = 0;          // Vio's time offset then
  Intrinsics K;
  cv::Size size;
  ImuConfig imu;
  cv::Vec3d gravity = cv::Vec3d(0, 0, -9.81);
  struct Kf {
    double t = -1;  // camera time
    Pose pose;
    cv::Vec3d v, bg, ba;
    bool hasState = false;
  };
  std::vector<Kf> kfs;
  std::vector<int> pointId;          // per job point: the map point it copies
  std::vector<cv::Vec3d> X;          // per job point
  std::vector<std::vector<std::pair<int, cv::Point2f>>> obs;  // per job point: (keyframe, pixel)
};

struct MapperResult {
  bool solved = false;
  bool refused = false;  // the revisit detector held the pass
  RevisitReport revisit;
  ViBAResult solve;
  int links = 0, linksDropped = 0;  // IMU links used, and consecutive state pairs without one
  double initialCost = 0, finalCost = 0;
  double inlierBefore = 0, inlierAfter = 0;  // fraction of observations within the Huber width
  std::vector<Pose> poses;                   // per keyframe, levelled
  std::vector<cv::Vec3d> v, bg, ba;          // per keyframe (state keyframes only meaningful)
  std::vector<cv::Vec3d> X;                  // per job point, levelled
  std::vector<std::pair<int, int>> outliers; // (job point, keyframe) observations to remove
  int crossVisitObs = 0, crossVisitPoints = 0;  // flagged observations, and points holding any
  // Un-merges: the job point and the keyframes whose observations leave it for a new point at
  // X (the solved position). A split leaving fewer than 2 observations on either side drops the
  // flagged observations instead (as outliers).
  struct Split {
    int point;
    std::vector<int> kfs;
    double rmsSigma;  // the flagged observations' RMS residual, pixel sigmas
  };
  std::vector<Split> splits;
  cv::Vec3d gravity;                         // levelled: (0, 0, -g)
  cv::Matx33d level = cv::Matx33d::eye();    // the levelling rotation applied
  // Per keyframe k: how far its rotation to k+1 is from what the gyro measured (deg), in the job
  // and as solved; -1 without an IMU link.
  std::vector<double> gyroBefore, gyroAfter;
  double ms = 0;
  int iterations = 0;
};

// Runs a pass on the job (mapper thread). `log` is read under its own lock.
MapperResult runMapperPass(const MapperJob& job, const ImuLog& log, const MapperOptions& o);

// The revisit detector's input from a job.
RevisitInput revisitInput(const MapperJob& job);

// ---- result gate (S4a step 4; brief s4a3) ----
// Every condition must hold or the pass is rejected (not applied; logged with the reason):
//  1. final cost < initial cost on the pass's own problem;
//  2. the fraction of observations within the Huber width falls by no more than 2 points;
//  3. the similarity between the keyframe centres before and after changes scale by at most
//     `scaleBound` (the caller's max(3%, 3 sigma_claim), sigma_claim = sqrt(sigma_model^2 + 2%^2);
//     reviewer's amendment) and tilts the vertical by <= 1 deg (<= 50% and 5 deg with `wide`: a
//     relocalisation or merge since the last applied pass; an open contradiction in the inertial
//     monitor does not widen it, reviewer (d)). A change over 3% passes only as `needsConfirm`: the caller applies it
//     only when the next pass, from the same map, agrees on scale within 1%;
//  4. with that similarity removed, no keyframe moves relative to its temporal neighbour by more
//     than 2 cm + 2% of their baseline or 0.5 deg. A larger turn is let through where the gyro
//     says that it was the map that was wrong: the solved rotation within 0.25 deg of it and at
//     most half as far as before. Without that, one bad pair of keyframes at the start (two-view
//     initialisation) had every pass rejected for good, as no pass was let through to mend it;
//  5. (with `prev`; the lead's outlier guard) the observations the pass would remove as outliers
//     number at most the previous applied pass's removals plus the observations added since, at
//     the rate the previous applied pass left outside the Huber width:
//       outliers <= prev.outliers + max(0, obs - prev.obs) * (1 - prev.inlierAfter);
//     before any applied pass, outliers <= obs * (1 - inlierBefore) (the job's own rate).
//     Removals come from the 3-px rule, a stricter test than the Huber width, so a sound pass stays
//     well inside; a pass that would delete the map's observations wholesale is refused.
struct MapperGatePrev {
  bool valid = false;  // an applied pass exists
  size_t outliers = 0, obs = 0;
  double inlierAfter = 1;
};
struct MapperGate {
  bool pass = false;
  std::string reason;  // the first failed condition
  double costBefore = 0, costAfter = 0;
  double inlierBefore = 0, inlierAfter = 0;
  double scale = 1, tiltDeg = 0;
  cv::Vec3d tiltAxis = cv::Vec3d(0, 0, 1);  // where the similarity takes the vertical (R z)
  double worstMoveM = 0, worstMoveLimitM = 0, worstTurnDeg = 0;
  int worstKf = -1;
  int mended = 0;  // larger turns let through: towards the gyro
  bool wide = false;
  bool needsConfirm = false;  // passed, but its scale change is over 3%
  size_t obs = 0;             // the job's observations
  double outlierLimit = -1;   // condition 5's bound (-1: not checked)
};
MapperGate gateMapperResult(const MapperJob& job, const MapperResult& r, bool wide, double scaleBound = 0.03,
                            const MapperGatePrev* prev = nullptr);

// ---- applying a pass (S4a step 5; the reviewer's delta form) ----
// A similarity of world coordinates, X' = s R X + t.
struct Sim3 {
  double s = 1;
  cv::Matx33d R = cv::Matx33d::eye();
  cv::Vec3d t = cv::Vec3d(0, 0, 0);
  bool identity = true;  // exactly the identity: applying it changes nothing (bitwise)
  cv::Vec3d apply(const cv::Vec3d& X) const { return identity ? X : s * (R * X) + t; }
  cv::Vec3d turn(const cv::Vec3d& v) const { return identity ? v : s * (R * v); }  // velocities
  // The camera pose (world-to-camera) of a camera carried with the world: X_c' = s X_c.
  Pose apply(const Pose& P) const;
};

// The map as the apply sees it (the scanner copies in and out).
struct MapperMap {
  std::vector<Pose> poses;            // every keyframe, now
  std::vector<cv::Vec3d> v, bg, ba;   // per keyframe (inertial state)
  std::vector<cv::Vec3d> X;           // every map point, now
  std::vector<int> refKf;             // per map point: its newest observing keyframe <= ks (-1: none)
};

struct MapperApplied {
  std::vector<Sim3> delta;            // per keyframe <= ks (identity where kept)
  Sim3 deltaKs;                       // moves everything after ks (keyframes, live pose, IMU anchor)
  std::vector<double> denseScale;     // per keyframe: factor for its dense result (1: none)
  int kfMapper = 0, kfDelta = 0, kfKept = 0, kfAfter = 0;
  int ptMapper = 0, ptDelta = 0, ptKept = 0, ptMoved = 0;
};

// Per keyframe k <= ks: if the mapper returned the copy's pose bitwise, it is kept as it is now;
// else if it is untouched since the copy (pose and state bitwise the copy's) it takes the
// mapper's pose and state; else it is moved by the similarity Delta_k = M_k o C_k^-1, whose scale
// s_k is the median depth ratio of its points, mapper over copy (so Delta_k(C_k) = M_k and the
// local adjustment's moves since the copy are kept). Its dense result is scaled by s_k.
// Keyframes after ks move by Delta_ks (the live pose too: relative to the newest keyframe it
// only scales by s_ks). Points of the job likewise (mapper position, or mapper
// position plus the local move since the copy, carried by its reference keyframe's Delta);
// other points by their reference keyframe's Delta (Delta_ks without one). Velocities: the
// mapper's for untouched keyframes, else turned by Delta; biases: the mapper's for untouched
// keyframes, else kept (the live window re-estimates them).
MapperApplied applyMapperResult(const MapperJob& job, const MapperResult& r, MapperMap* m);

// Least-squares similarity B ~ s R A + t (Umeyama). False with fewer than 3 points.
bool fitSimilarity(const std::vector<cv::Vec3d>& A, const std::vector<cv::Vec3d>& B, double* s, cv::Matx33d* R,
                   cv::Vec3d* t);

}  // namespace sfm
