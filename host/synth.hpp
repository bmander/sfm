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
  bool plain = false;  // untextured (the room's blank panels): nothing on it can be tracked
};

struct Scene {
  std::vector<Face> faces;
  // Distance from a point to the nearest surface.
  double distance(const cv::Vec3d& X) const;
  // Distance along the ray C + t dir to the first face hit (as render() finds it), or -1; the
  // face's index in *face when given.
  double raycast(const cv::Vec3d& C, const cv::Vec3d& dir, int* face = nullptr) const;
};

Scene makeScene(unsigned seed);

// Room-scale scenes (S0 of the streaming whole-scene design): a 4 x 5 x 2.5 m room, x in
// [-2, 2], y in [-2.5, 2.5], z in [0, 2.5], textured walls, floor and ceiling, furniture boxes.
//  kRoom:      the room alone.
//  kRoomBlank: plus two plain grey panels (blank-wall legs): P1 on the x = -2 wall for y in
//              [-0.9, 0.7], P2 on the x = +2 wall for y in [0.2, 1.8], both z in [0.2, 2.3].
//  kRoomTrap:  for false relocalisation: two identical stations, each a rug, a box and a
//              blinds panel (periodic stripes) on the wall behind, the second the first turned
//              180 degrees about the room's vertical axis, with identical textures; plus P1.
//  kRoomTwin:  for false relocalisation by a twin that fills the view (S2.5 review M1): the two
//              x walls carry one mural, the x = +2 one turned 180 degrees about the vertical axis,
//              so a camera at turned(P) = (-x, -y, z) sees what it sees at P; no sofa, shelf or
//              cabinet; one panel of its own texture 15 cm in front of the x = -2 mural (y in
//              [-0.55, -0.02], z in [0.5, 1.22]) that the twin wall lacks; two boxes in front of the
//              x = -2 mural near y = -1.5, and their 180-degree twins near y = +1.5.
// Scene ids 1-4 (0 is makeScene's desk scene).
enum RoomVariant { kRoom = 1, kRoomBlank = 2, kRoomTrap = 3, kRoomTwin = 4 };
Scene makeRoomScene(int variant, unsigned seed);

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
