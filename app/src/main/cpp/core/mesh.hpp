// The opaque surface: one connected sheet of triangles between confident control points, grown
// outwards from where the map is best known.
//
// It starts at the most confident triangle whose interior looks the same in two views when carried
// over by its plane. From then on triangles are only added at the sheet's border: each border edge
// in view looks for the neighbouring point that makes the best triangle (the widest angle, the
// Delaunay choice), the edges with the best known points first. A triangle is refused when its
// interior looks different in two views, spans a jump in depth, folds back, lies edge-on, or would
// cross the sheet. Its corners must be several standard deviations of their positions apart: where
// the map is uncertain the sheet is coarse, and it is refined by points that fall inside its
// triangles as they become better known.
//
// A confident point seen through a triangle counts against it, and two such points remove it (the
// free-space test of ProFORMA). What that cuts off from the main part is dropped. Triangles hold
// point ids, so they follow the map. The sheet hides what is behind it: points there are not
// expected in the image.
#pragma once

#include <array>
#include <functional>
#include <map>
#include <vector>

#include <opencv2/core.hpp>

#include "types.hpp"

namespace sfm {

class Mesh {
 public:
  struct Tri {
    std::array<int, 3> v;  // point ids, in the same turning sense all over the sheet
    int against = 0;       // points seen through it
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
  // A point's position and its standard deviation; false: the point is gone.
  using Position = std::function<bool(int id, cv::Vec3d* X, double* sigma)>;

  static constexpr int kCell = 4;

  Mesh(const Intrinsics& K, cv::Size size) : K_(K), size_(size) {}
  // `seen`: the confident points observed at the keyframe `now`.
  void addKeyframe(const std::vector<Seen>& seen, const View& now, const std::vector<View>& earlier, const Position& X);
  Depth depth(const Pose& P, const Position& X) const;
  void rename(int from, int to);  // two points were merged
  const std::vector<Tri>& triangles() const { return tris_; }

 private:
  struct Grower;  // one keyframe's growth (mesh.cpp)
  enum class Look { Same, Different, Plain, NoView };  // of a triangle's interior in two views
  Look look(const std::array<cv::Vec3d, 3>& X, const View& a, const std::vector<View>& earlier) const;

  Intrinsics K_;
  cv::Size size_;
  void keepLargestPart();

  std::vector<Tri> tris_;
};

}  // namespace sfm
