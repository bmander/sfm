// Residuals and analytic Jacobians of the visual-inertial factors, on Eigen types. Internal:
// used by vi_ba.cpp, vi_init.cpp and ImuPreintegration::residual, and checked against numeric
// derivatives by host/test_inertial.cpp. Conventions (error-state ordering, perturbations,
// frames) are documented at the top of imu.hpp.
#pragma once

#include "imu.hpp"
#include "imu_math.hpp"

namespace sfm {
namespace vi {

typedef imu_math::Mat3 Mat3;
typedef imu_math::Vec3 Vec3;
typedef imu_math::Vec2 Vec2;
typedef Eigen::Matrix<double, 6, 1> Vec6;
typedef Eigen::Matrix<double, 9, 1> Vec9;
typedef Eigen::Matrix<double, 15, 1> Vec15;
typedef Eigen::Matrix<double, 9, 9> Mat9;
typedef Eigen::Matrix<double, 9, 15> Mat9x15;
typedef Eigen::Matrix<double, 9, 3> Mat9x3;
typedef Eigen::Matrix<double, 2, 6> Mat2x6;
typedef Eigen::Matrix<double, 2, 3> Mat2x3;
typedef Eigen::Matrix<double, 3, 2> Mat3x2;
typedef Eigen::Matrix<double, 15, 15> Mat15;

// Body state: R = R_wb, p = p_wb, v = world velocity of the IMU, biases.
struct NavState {
  Mat3 R = Mat3::Identity();
  Vec3 p = Vec3::Zero(), v = Vec3::Zero(), bg = Vec3::Zero(), ba = Vec3::Zero();
};

NavState toNav(const ImuState& s);
ImuState fromNav(const NavState& s, double t = 0);

// Applies a 15-dim error-state increment (imu.hpp ordering).
NavState retract(const NavState& s, const Vec15& d);

// Preintegration residual [r_R, r_v, r_p] (see ImuPreintegration::residual). Ji, Jj: w.r.t. the
// 15-dim error states of i and j (j's bias columns are zero); Jg: w.r.t. the gravity vector.
void imuFactor(const ImuPreintegration& pre, const NavState& i, const NavState& j,
               const Vec3& g, Vec9* r, Mat9x15* Ji, Mat9x15* Jj, Mat9x3* Jg);

// Camera of a body pose, precomputed once per keyframe for the reprojection factor:
//    X_c = R_cw X + t_cw,  R_cw = R_cb R_wb^T,  t_cw = p_cb - R_cw p_wb.
struct BodyCamera {
  Mat3 R_cw, R_cb;
  Vec3 t_cw, p_cb;
};
BodyCamera bodyCamera(const Mat3& R_cb, const Vec3& p_cb, const Mat3& R_wb, const Vec3& p_wb);

// Reprojection of world point X by the camera rigidly attached to the body (R_wb, p_wb):
//    X_c = R_cb * R_wb^T * (X - p_wb) + p_cb,   r = project(X_c) - px   (pixels)
// Jpose: w.r.t. the body's [dtheta, dp]; Jpt: w.r.t. X. Returns false (and leaves r and the
// Jacobians unset) if the point is not in front of the camera (depth < minDepth).
bool reprojFactor(const Intrinsics& K, const BodyCamera& cam, const Vec3& X, const Vec2& px,
                  double minDepth, Vec2* r, Mat2x6* Jpose, Mat2x3* Jpt);

// Bias random walk between consecutive keyframes: r = [bg_j - bg_i; ba_j - ba_i]. Its Jacobian
// is -I on i's bias columns (9-14) and +I on j's.
Vec6 biasWalkFactor(const NavState& i, const NavState& j);

// Prior on a whole state: r = [Log(R0^T R); p - p0; v - v0; bg - bg0; ba - ba0], and its
// Jacobian w.r.t. x's error state: blockdiag(Jr^-1(r_R), I_12).
Vec15 priorFactor(const NavState& prior, const NavState& x, Mat15* J);

// Gravity from its direction parametrisation: g = R_wg * (0, 0, -G), updated as
// R_wg <- R_wg * Exp([d0, d1, 0]). J (optional) = dg / d(d0, d1).
Vec3 gravityFromRwg(const Mat3& R_wg, double G, Mat3x2* J);

}  // namespace vi
}  // namespace sfm
