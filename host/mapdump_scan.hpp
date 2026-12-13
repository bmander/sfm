// Map dumps from a finished scanner (sfm_host only; the reader, mapdump.hpp, needs no scanner).
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "imusim.hpp"
#include "mapdump.hpp"
#include "scanner.hpp"

namespace mapdump {

// `gyro`/`accel`: the samples the run fed the scanner, on its clock. truthOfFrame (optional):
// the true pose of a scanner frame index.
Dump fromScanner(const sfm::Scanner& sc, const sfm::Config& cfg, const sfm::Intrinsics& K, cv::Size size,
                 const std::string& name, const std::vector<synth::ImuSample>& gyro,
                 const std::vector<synth::ImuSample>& accel,
                 const std::function<bool(int, sfm::Pose*)>& truthOfFrame = nullptr);

// With SFM_DUMPMAP=PATH set ("{name}" in it replaced by `name`), writes make()'s dump there.
void dumpIfAsked(const std::string& name, const std::function<Dump()>& make);

}  // namespace mapdump
