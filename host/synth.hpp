// A small ray-cast scene with known geometry: a textured floor with boxes on it, and a camera
// that orbits it the way a hand-held phone would.
#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "types.hpp"

namespace synth {

struct Face {  // textured rectangle: origin + a * eu + b * ev, a and b in [0, 1], eu perpendicular to ev
  cv::Vec3d origin, eu, ev;
  cv::Mat tex;  // CV_8UC3
};

struct Scene {
  std::vector<Face> faces;
  // Distance from a point to the nearest surface.
  double distance(const cv::Vec3d& X) const;
};

Scene makeScene(unsigned seed);

// Camera for frame k of n. Orbits the origin at 0.8 m, with a little hand shake. `portrait`
// turns the sensor the way a phone held upright has it (image x points down).
sfm::Pose orbitPose(int k, int n, double sweepDeg, bool portrait);

// Renders the scene, 2x2 supersampled, plus sensor noise.
cv::Mat render(const Scene& scene, const sfm::Intrinsics& K, cv::Size size, const sfm::Pose& pose,
               unsigned noiseSeed);

// The pinhole image `img` (intrinsics K) as a lens with distortion D (OpenCV k1 k2 p1 p2 k3,
// about K) would have recorded it: what a phone gives with its distortion correction off.
// Parts of the distorted image the pinhole one does not cover are black.
cv::Mat distort(const cv::Mat& img, const sfm::Intrinsics& K, const double D[5]);

}  // namespace synth
