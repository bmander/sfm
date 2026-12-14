// Opaque triangles between confident control points.
//
// A triangle is proposed where three confident points seen together are neighbours in the image
// (Delaunay, as in FLaME and Kimera's mesher) and becomes opaque once there is evidence that a
// surface is really there: its interior looks the same in two views when carried over by the
// triangle's plane, or its corners have been seen together again and again with nothing seen
// through it. A confident point seen *through* a triangle counts against it, and two such points
// remove it (the free-space test of ProFORMA). Triangles hold point ids, so they follow the map.
//
// Once opaque a triangle hides what is behind it: points there are not expected in the image.
#pragma once

#include <array>
#include <functional>
#include <vector>

#include <opencv2/core.hpp>

#include "types.hpp"

namespace sfm {

class Mesh {
 public:
  struct Tri {
    std::array<int, 3> v;  // point ids, ascending
    int kf = 0;            // keyframe it was proposed at
    int votes = 0;         // for: kOpaque makes it opaque
    int against = 0;       // points seen through it
    bool opaque() const { return votes >= kOpaque; }
  };
  struct Seen {  // a confident point observed at the keyframe
    int id;
    cv::Point2f px;
    cv::Vec3d X;
  };
  struct View {  // an earlier (or the current) keyframe's image, at half resolution
    Pose pose;
    cv::Mat half;
  };
  // Depth of the nearest opaque triangle, at kCell pixels a cell; tri is its index, -1 none.
  struct Depth {
    cv::Mat_<float> z;
    cv::Mat_<int> tri;
    // The depth at a pixel, 0 where nothing is opaque.
    float at(const cv::Point2f& p) const {
      const int x = (int)(p.x / kCell), y = (int)(p.y / kCell);
      return x >= 0 && y >= 0 && x < z.cols && y < z.rows && tri(y, x) >= 0 ? z(y, x) : 0.f;
    }
  };
  using Position = std::function<bool(int id, cv::Vec3d* X)>;  // false: the point is gone

  static constexpr int kOpaque = 3, kCell = 4;

  Mesh(const Intrinsics& K, cv::Size size) : K_(K), size_(size) {}
  void addKeyframe(int kf, const std::vector<Seen>& seen, const View& now, const std::vector<View>& earlier, const Position& X);
  Depth depth(const Pose& P, const Position& X, bool opaqueOnly = true) const;
  void rename(int from, int to);  // two points were merged
  const std::vector<Tri>& triangles() const { return tris_; }

 private:
  // Does the triangle's interior look the same in both views? 1 yes, -1 no, 0 cannot tell.
  int looksFlat(const std::array<cv::Vec3d, 3>& X, const View& a, const std::vector<View>& earlier) const;

  Intrinsics K_;
  cv::Size size_;
  std::vector<Tri> tris_;
};

}  // namespace sfm
