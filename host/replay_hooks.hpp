// Observation points in `sfm_host replay`, so that other modes (measure.cpp) can run a dataset
// through the scanner exactly as `replay` does and read what they need on the way. Unset hooks
// cost nothing. Defined in measure.cpp.
#pragma once

#include <functional>
#include <map>

#include "scanner.hpp"

struct ReplayHooks {
  // After each processFrame(): scanner frame index j (from 0, as in keyframePoses()) and the
  // dataset's frame index k.
  std::function<void(int j, int k, const sfm::Scanner&)> afterFrame;
  // After finish() and waitIdle(), before the scanner is destroyed. frameOf maps scanner frame
  // indices to dataset frames.
  std::function<void(const sfm::Scanner&, const std::map<int, int>& frameOf)> atEnd;
};
ReplayHooks& replayHooks();
