// SO(3) helpers and OpenCV <-> Eigen conversions for the inertial code. Internal: included by
// imu*.cpp / vi_*.cpp and the host test, not by the tracker (the public inertial headers use
// OpenCV types only, like the rest of the core).
#pragma once

#include <cmath>

#include <Eigen/Dense>  // Core, LU, Cholesky, Geometry, Eigenvalues
#include <opencv2/core.hpp>

namespace sfm {
namespace imu_math {

typedef Eigen::Matrix3d Mat3;
typedef Eigen::Vector3d Vec3;
typedef Eigen::Vector2d Vec2;

inline Mat3 skew(const Vec3& v) {
  Mat3 m;
  m << 0, -v.z(), v.y(), v.z(), 0, -v.x(), -v.y(), v.x(), 0;
  return m;
}

// exp: so(3) -> SO(3). Series below 1e-3 rad: (1 - cos th) / th^2 loses half its digits there,
// which would wreck the numeric-vs-analytic Jacobian tests.
inline Mat3 expSO3(const Vec3& w) {
  const double th2 = w.squaredNorm();
  const Mat3 W = skew(w);
  double a, b;  // sin(th)/th, (1 - cos(th))/th^2
  if (th2 < 1e-6) {
    a = 1.0 - th2 / 6.0 + th2 * th2 / 120.0;
    b = 0.5 - th2 / 24.0 + th2 * th2 / 720.0;
  } else {
    const double th = std::sqrt(th2);
    a = std::sin(th) / th;
    b = (1.0 - std::cos(th)) / th2;
  }
  return Mat3::Identity() + a * W + b * (W * W);
}

// log: SO(3) -> so(3), through the quaternion (well conditioned at 0 and near pi).
inline Vec3 logSO3(const Mat3& R) {
  Eigen::Quaterniond q(R);
  q.normalize();
  double w = q.w();
  Vec3 v = q.vec();
  if (w < 0) {
    w = -w;
    v = -v;
  }
  const double n = v.norm();
  if (n < 1e-8) return (2.0 / w) * (1.0 - n * n / (3.0 * w * w)) * v;
  return (2.0 * std::atan2(n, w) / n) * v;
}

// Right Jacobian of SO(3): exp(w + d) ~= exp(w) * exp(Jr(w) * d).
inline Mat3 rightJ(const Vec3& w) {
  const double th2 = w.squaredNorm();
  const Mat3 W = skew(w);
  double a, b;
  if (th2 < 1e-6) {
    a = 0.5 - th2 / 24.0;
    b = 1.0 / 6.0 - th2 / 120.0;
  } else {
    const double th = std::sqrt(th2);
    a = (1.0 - std::cos(th)) / th2;
    b = (th - std::sin(th)) / (th2 * th);
  }
  return Mat3::Identity() - a * W + b * (W * W);
}

// Inverse right Jacobian: log(exp(w) * exp(d)) ~= w + Jr^-1(w) * d.
inline Mat3 rightJinv(const Vec3& w) {
  const double th2 = w.squaredNorm();
  const Mat3 W = skew(w);
  double c;
  if (th2 < 1e-6) {
    c = 1.0 / 12.0 + th2 / 720.0;
  } else {
    const double th = std::sqrt(th2);
    c = 1.0 / th2 - (1.0 + std::cos(th)) / (2.0 * th * std::sin(th));
  }
  return Mat3::Identity() + 0.5 * W + c * (W * W);
}

// Nearest rotation (re-orthonormalises products of many small rotations).
inline Mat3 normalizeRotation(const Mat3& R) {
  Eigen::Quaterniond q(R);
  q.normalize();
  return q.toRotationMatrix();
}

// Rotation R with R * (0, 0, -1) = d (d unit): the gravity direction parametrisation. The
// rotation about the gravity axis is arbitrary (it does not change the gravity vector).
inline Mat3 rotationFromDown(const Vec3& d) {
  const Vec3 z(0, 0, -1);
  const Vec3 dn = d.normalized();
  const Vec3 ax = z.cross(dn);
  const double s = ax.norm(), c = z.dot(dn);
  if (s < 1e-12) {
    if (c > 0) return Mat3::Identity();
    return expSO3(Vec3(3.14159265358979323846, 0, 0));
  }
  return expSO3(ax / s * std::atan2(s, c));
}

template <int R, int C>
inline Eigen::Matrix<double, R, C> toE(const cv::Matx<double, R, C>& m) {
  Eigen::Matrix<double, R, C> r;
  for (int i = 0; i < R; i++)
    for (int j = 0; j < C; j++) r(i, j) = m(i, j);
  return r;
}
inline Vec3 toE(const cv::Vec3d& v) { return Vec3(v[0], v[1], v[2]); }

template <int R, int C>
inline cv::Matx<double, R, C> toCv(const Eigen::Matrix<double, R, C>& m) {
  cv::Matx<double, R, C> r;
  for (int i = 0; i < R; i++)
    for (int j = 0; j < C; j++) r(i, j) = m(i, j);
  return r;
}
inline cv::Vec3d toCv(const Vec3& v) { return cv::Vec3d(v.x(), v.y(), v.z()); }

}  // namespace imu_math
}  // namespace sfm
