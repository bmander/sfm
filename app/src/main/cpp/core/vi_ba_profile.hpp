// Per-phase timers for the visual-inertial bundle adjustments (vi_ba.cpp, vi_ba_sparse.cpp),
// for the host's timing tool (host/vitime.cpp). They exist only when SFM_VIBA_PROFILE is
// defined, which only the host-only library target sfm_inertial_prof does: everywhere else the
// macros expand to nothing and the solvers compile exactly as without them.
#pragma once

#ifdef SFM_VIBA_PROFILE
#include <chrono>
#include <vector>

namespace sfm {

struct ViBAProfileIter {
  double msLinearize = 0;  // factor residuals and Jacobians, H and the point blocks
  double msSchur = 0;      // damping and the Schur complement (all attempts)
  double msFactor = 0;     // Cholesky factorisation and solve (all attempts)
  double msUpdate = 0;     // candidate states and points (all attempts)
  double msCost = 0;       // candidate cost (all attempts)
  int attempts = 0;
  double cost = 0;         // after the iteration
};

struct ViBAProfile {
  double msSetup = 0;  // repropagation, factor weights, initial cost
  double msFinal = 0;  // write-back and repropagation
  std::vector<ViBAProfileIter> it;
  int n = 0;                   // unknowns in the reduced (camera-side) system
  long nnzS = 0, nnzL = 0;     // sparse solver: lower-triangle nonzeros of S and of its factor
  double factorFlops = 0;      // sparse: sum over columns of nnz^2; dense: n^3 / 3
  double schurProducts = 0;    // 6x3x6 block products per Schur complement build
};

// The profile the solvers fill, if set (host tool only; not thread-safe, one solve at a time).
inline ViBAProfile*& viBAProfile() {
  static ViBAProfile* p = nullptr;
  return p;
}

}  // namespace sfm

#define VIBA_CLOCK(v) const auto v = std::chrono::steady_clock::now()
#define VIBA_MS(a, b) (std::chrono::duration<double, std::milli>((b) - (a)).count())
#define VIBA_PROF(...)                                      \
  do {                                                      \
    if (::sfm::ViBAProfile* prof_ = ::sfm::viBAProfile()) { \
      __VA_ARGS__;                                          \
    }                                                       \
  } while (0)
#else
#define VIBA_CLOCK(v)
#define VIBA_PROF(...)
#endif
