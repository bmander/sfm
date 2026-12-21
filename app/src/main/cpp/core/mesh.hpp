// The opaque surface: the boundary between the space the camera has seen to be empty and the space
// behind what it saw.
//
// The well known control points are joined into tetrahedra (3D Delaunay). A line of sight from a
// keyframe to a point says that everything before the point is empty and that the cell just behind
// it is solid. Each tetrahedron is labelled empty or solid so that the fewest lines of sight are
// contradicted and the surface between the two is well shaped: an s-t minimum cut, as in Labatut,
// Pons, Keriven, "Robust and Efficient Surface Reconstruction From Range Data", 2009. A line of
// sight counts by how well its point is known, and not at all within the point's own uncertainty.
// The other points count too, with room for the triangles between the few corners to be flatter than
// what they stand for: near a triangle they support it, well behind it they carve it away.
//
// Corners in one plane with all their neighbours are reported as such (Output::flat): as ordinary
// points at the next rebuild they leave larger triangles, which they then support.
//
// Flat areas come first: planes that many of the points lie on (planes()). Their points are moved onto
// them for the surface (Output::shift; the map is not changed), and a triangle between three of them
// needs no other confirmation, so that desks and walls are flat and have no holes where they are plain.
//
// What the labels leave open is where nothing was seen: a triangle between an empty and a solid
// cell is kept if other points lie on it, its interior looks the same in two views, or it is small. Of those the part
// connected to the sheet so far, and any other with a flat area, is the surface.
//
// The sheet so far counts as evidence, so that a triangle stays until lines of sight contradict it.
//
// It is rebuilt from the whole map on a background thread (build); triangles hold point ids, so
// the sheet follows the map in between.
#pragma once

#include <array>
#include <functional>
#include <unordered_map>
#include <vector>

#include <opencv2/core.hpp>

#include "types.hpp"

namespace sfm {

class Mesh {
 public:
  using Tri = std::array<int, 3>;  // point ids, counterclockwise seen from the empty side
  struct View {  // a keyframe: its image at half resolution
    Pose pose;
    cv::Mat half;
  };
  struct Point {
    int id;
    cv::Vec3d X;
    double sigma;              // standard deviation of its position
    bool corner;               // known well enough to be in the surface
    float weight;              // of its lines of sight
    int n = 0;                 // views it was seen from, at most kViews of them
    std::array<int, 8> view;
  };
  static constexpr int kViews = 8;
  static constexpr int kPhotos = 64;  // keyframes whose images cover the surface, at most
  struct Input {
    Intrinsics K;
    cv::Size size;
    std::vector<Point> points;
    std::vector<View> views;
    std::vector<Tri> before;  // the sheet so far
    std::vector<int> beforeView, photos;  // and its textures: see Output
    std::vector<std::vector<int>> planes;  // and its flat areas
  };
  struct Output {
    std::vector<Tri> tris;
    std::vector<int> view;    // of each triangle: the view whose image covers it best, -1 none
    std::vector<int> photos;  // the views used so, each at the place it had before; -1 free
    std::vector<std::vector<int>> planes;      // flat areas: the ids of the points on each
    std::unordered_map<int, cv::Vec3d> shift;  // from a point to its place on its plane, where it has one
    std::vector<int> flat;  // corners the surface can do without: in one plane with all around them
    int corners = 0, rays = 0, cells = 0;
    // Triangles between an empty and a solid cell; those refused, by reason; those left, connected or not.
    int faces = 0, noView = 0, tooLong = 0, different = 0, unclear = 0, kept = 0;
    double msPlanes = 0, msCells = 0, msRays = 0, msCut = 0, msPhotos = 0, ms = 0;
  };
  static Output build(const Input& in);  // touches nothing else: any thread
  // The flat areas among the points as build() finds them (no earlier ones to keep); dist: each
  // point's distance from the nearest view that saw it. on: indices into `points`.
  struct PlaneFit {
    cv::Vec3d n, at;
    std::vector<int> on;
  };
  static std::vector<PlaneFit> planes(const std::vector<Point>& points, const std::vector<double>& dist);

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

  static constexpr int kCell = 4;

  Mesh(const Intrinsics& K, cv::Size size) : K_(K), size_(size) {}
  void set(std::vector<Tri> t, std::vector<int> view, std::vector<int> photos) {
    tris_ = std::move(t);
    view_ = std::move(view);
    photos_ = std::move(photos);
  }
  Depth depth(const Pose& P, const Position& X) const;
  void rename(int from, int to);  // two points were merged
  void setPlanes(std::vector<std::vector<int>> planes, std::unordered_map<int, cv::Vec3d> shift) {
    planes_ = std::move(planes);
    shift_ = std::move(shift);
  }
  const std::vector<std::vector<int>>& planes() const { return planes_; }
  cv::Vec3d shift(int id) const {
    const auto it = shift_.find(id);
    return it == shift_.end() ? cv::Vec3d(0, 0, 0) : it->second;
  }
  void transformShift(int id, double s, const cv::Matx33d& R) {
    auto it = shift_.find(id);
    if (it != shift_.end()) it->second = s * (R * it->second);
  }
  void transform(double s, const cv::Matx33d& R) {  // the map's coordinates changed
    for (auto& q : shift_) q.second = s * (R * q.second);
  }
  const std::vector<Tri>& triangles() const { return tris_; }
  const std::vector<int>& views() const { return view_; }  // of each triangle (Output::view)
  const std::vector<int>& photos() const { return photos_; }

 private:
  Intrinsics K_;
  cv::Size size_;
  std::vector<Tri> tris_;
  std::vector<int> view_, photos_;
  std::vector<std::vector<int>> planes_;
  std::unordered_map<int, cv::Vec3d> shift_;
};

}  // namespace sfm
