#include "vi_factors.hpp"

namespace sfm {
namespace vi {

using imu_math::expSO3;
using imu_math::logSO3;
using imu_math::rightJ;
using imu_math::rightJinv;
using imu_math::skew;
using imu_math::toE;

NavState toNav(const ImuState& s) {
  NavState n;
  n.R = toE(s.R);
  n.p = toE(s.p);
  n.v = toE(s.v);
  n.bg = toE(s.bg);
  n.ba = toE(s.ba);
  return n;
}

ImuState fromNav(const NavState& s, double t) {
  ImuState o;
  o.t = t;
  o.R = imu_math::toCv(Eigen::Matrix<double, 3, 3>(s.R));
  o.p = imu_math::toCv(s.p);
  o.v = imu_math::toCv(s.v);
  o.bg = imu_math::toCv(s.bg);
  o.ba = imu_math::toCv(s.ba);
  return o;
}

NavState retract(const NavState& s, const Vec15& d) {
  NavState o;
  o.R = s.R * expSO3(d.segment<3>(0));
  o.p = s.p + d.segment<3>(3);
  o.v = s.v + d.segment<3>(6);
  o.bg = s.bg + d.segment<3>(9);
  o.ba = s.ba + d.segment<3>(12);
  return o;
}

void imuFactor(const ImuPreintegration& pre, const NavState& i, const NavState& j,
               const Vec3& g, Vec9* r, Mat9x15* Ji, Mat9x15* Jj, Mat9x3* Jg) {
  const double dt = pre.dt();
  const Vec3 dbg = i.bg - toE(pre.linBg());
  const Vec3 dba = i.ba - toE(pre.linBa());
  const Mat3 JRg = toE(pre.JRg()), JVg = toE(pre.JVg()), JVa = toE(pre.JVa()),
             JPg = toE(pre.JPg()), JPa = toE(pre.JPa());
  const Mat3 dR = toE(pre.dR()) * expSO3(JRg * dbg);
  const Vec3 dv = toE(pre.dV()) + JVg * dbg + JVa * dba;
  const Vec3 dp = toE(pre.dP()) + JPg * dbg + JPa * dba;

  const Mat3 RiT = i.R.transpose();
  const Vec3 rR = logSO3(dR.transpose() * RiT * j.R);
  const Vec3 vv = RiT * (j.v - i.v - g * dt);
  const Vec3 pp = RiT * (j.p - i.p - i.v * dt - 0.5 * dt * dt * g);
  if (r) {
    r->segment<3>(0) = rR;
    r->segment<3>(3) = vv - dv;
    r->segment<3>(6) = pp - dp;
  }
  Mat3 Jrinv;
  if (Ji || Jj) Jrinv = rightJinv(rR);
  if (Ji) {
    Ji->setZero();
    // Log(dR^T Exp(-d) R_i^T R_j) = Log(E Exp(-R_j^T R_i d)).
    Ji->block<3, 3>(0, 0) = -Jrinv * j.R.transpose() * i.R;
    // dR(bg + e) = dR(bg) Exp(Jr(JRg dbg) JRg e).
    Ji->block<3, 3>(0, 9) = -Jrinv * expSO3(rR).transpose() * rightJ(JRg * dbg) * JRg;
    // (R_i Exp(d))^T x = R_i^T x + [R_i^T x]x d.
    Ji->block<3, 3>(3, 0) = skew(vv);
    Ji->block<3, 3>(3, 6) = -RiT;
    Ji->block<3, 3>(3, 9) = -JVg;
    Ji->block<3, 3>(3, 12) = -JVa;
    Ji->block<3, 3>(6, 0) = skew(pp);
    Ji->block<3, 3>(6, 3) = -RiT;
    Ji->block<3, 3>(6, 6) = -RiT * dt;
    Ji->block<3, 3>(6, 9) = -JPg;
    Ji->block<3, 3>(6, 12) = -JPa;
  }
  if (Jj) {
    Jj->setZero();
    Jj->block<3, 3>(0, 0) = Jrinv;
    Jj->block<3, 3>(3, 6) = RiT;
    Jj->block<3, 3>(6, 3) = RiT;
  }
  if (Jg) {
    Jg->setZero();
    Jg->block<3, 3>(3, 0) = -RiT * dt;
    Jg->block<3, 3>(6, 0) = -0.5 * dt * dt * RiT;
  }
}

BodyCamera bodyCamera(const Mat3& R_cb, const Vec3& p_cb, const Mat3& R_wb, const Vec3& p_wb) {
  BodyCamera c;
  c.R_cb = R_cb;
  c.p_cb = p_cb;
  c.R_cw = R_cb * R_wb.transpose();
  c.t_cw = p_cb - c.R_cw * p_wb;
  return c;
}

bool reprojFactor(const Intrinsics& K, const BodyCamera& cam, const Vec3& X, const Vec2& px,
                  double minDepth, Vec2* r, Mat2x6* Jpose, Mat2x3* Jpt) {
  const Vec3 Xc = cam.R_cw * X + cam.t_cw;
  if (Xc.z() < minDepth) return false;
  const double iz = 1.0 / Xc.z();
  if (r) *r = Vec2(K.fx * Xc.x() * iz + K.cx - px.x(), K.fy * Xc.y() * iz + K.cy - px.y());
  if (Jpose || Jpt) {
    Mat2x3 Jpr;
    Jpr << K.fx * iz, 0, -K.fx * Xc.x() * iz * iz, 0, K.fy * iz, -K.fy * Xc.y() * iz * iz;
    const Mat2x3 JX = Jpr * cam.R_cw;
    if (Jpose) {
      // X_b(R Exp(d)) = Exp(-d) X_b = X_b + [X_b]x d, and R_cb [X_b]x = [X_c - p_cb]x R_cb.
      Jpose->block<2, 3>(0, 0) = (Jpr * skew(Xc - cam.p_cb)) * cam.R_cb;
      Jpose->block<2, 3>(0, 3) = -JX;
    }
    if (Jpt) *Jpt = JX;
  }
  return true;
}

Vec6 biasWalkFactor(const NavState& i, const NavState& j) {
  Vec6 r;
  r.segment<3>(0) = j.bg - i.bg;
  r.segment<3>(3) = j.ba - i.ba;
  return r;
}

Vec15 priorFactor(const NavState& prior, const NavState& x, Mat15* J) {
  Vec15 r;
  r.segment<3>(0) = logSO3(prior.R.transpose() * x.R);
  r.segment<3>(3) = x.p - prior.p;
  r.segment<3>(6) = x.v - prior.v;
  r.segment<3>(9) = x.bg - prior.bg;
  r.segment<3>(12) = x.ba - prior.ba;
  if (J) {
    J->setIdentity();
    J->block<3, 3>(0, 0) = rightJinv(r.segment<3>(0));
  }
  return r;
}

Vec3 gravityFromRwg(const Mat3& R_wg, double G, Mat3x2* J) {
  const Vec3 g0(0, 0, -G);
  if (J) *J = (-R_wg * skew(g0)).leftCols<2>();
  return R_wg * g0;
}

}  // namespace vi
}  // namespace sfm
