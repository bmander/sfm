// viBundleAdjust (vi_ba.hpp) with a sparse reduced camera system: the same factors, Huber
// weighting, Levenberg-Marquardt damping and acceptance, step for step, but the camera-side
// system is kept as blocks (6 x 6 pose-pose blocks from the Schur complement of the points, the
// inertial blocks between neighbours) and factorised with Eigen's SimplicialLLT under an AMD
// ordering (MPL2, so EIGEN_MPL2_ONLY holds). vi_ba.cpp's dense n x n system is fine for the
// sliding window (n ~ 140) and impossible for a whole map (n = 15 per keyframe: 15,000 at 1000
// keyframes is 1.8 GB per matrix and ~1e12 flops per factorisation).
//
// Not used by the scanner yet (S0 of the streaming whole-scene design measures it; S4a's mapper
// is to adopt it). The app's build does not compile it.
#pragma once

#include "vi_ba.hpp"

namespace sfm {

ViBAResult viBundleAdjustSparse(ViBAProblem& p, int maxIterations);

}  // namespace sfm
