#include "trajectory.hpp"

#include <algorithm>
#include <cmath>

namespace synth {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kDeg = kPi / 180;

// Septic smoothstep: 0 below x = 0, 1 above x = 1, first three derivatives zero at both ends (C3).
double step7(double x) {
  if (x <= 0) return 0;
  if (x >= 1) return 1;
  const double x4 = x * x * x * x;
  return x4 * (35 + x * (-84 + x * (70 - 20 * x)));
}
// Its integral: 0 below 0, x - 1/2 above 1 (a C4 ramp from standstill to unit speed).
double ramp7(double x) {
  if (x <= 0) return 0;
  if (x >= 1) return x - 0.5;
  const double x5 = x * x * x * x * x;
  return x5 * (7 + x * (-14 + x * (10 - 2.5 * x)));
}
// Bump on (0, 1), peak 1 at 1/2, C3 at the ends.
double bump(double u) {
  if (u <= 0 || u >= 1) return 0;
  const double b = 4 * u * (1 - u);
  return b * b * b * b;
}

// Camera looking from C at `target` with the horizon level apart from `roll`; the frame
// construction is the one the original orbit used.
cv::Matx33d lookAt(const cv::Vec3d& C, const cv::Vec3d& target, double roll, bool portrait) {
  cv::Vec3d f = target - C;
  f *= 1 / cv::norm(f);
  cv::Vec3d right = f.cross(cv::Vec3d(0, 0, 1));
  right *= 1 / cv::norm(right);
  const cv::Vec3d upv = right.cross(f);
  const cv::Vec3d r2 = std::cos(roll) * right + std::sin(roll) * upv;
  const cv::Vec3d u2 = -std::sin(roll) * right + std::cos(roll) * upv;
  const cv::Vec3d xc = portrait ? -u2 : r2, yc = portrait ? -r2 : -u2;
  return cv::Matx33d(xc[0], yc[0], f[0], xc[1], yc[1], f[1], xc[2], yc[2], f[2]);  // columns
}

cv::Vec3d onCircle(double r, double th, double h) { return cv::Vec3d(r * std::cos(th), r * std::sin(th), h); }

}  // namespace

const char* profileName(Profile p) {
  switch (p) {
    case Profile::Legacy: return "legacy";
    case Profile::Gentle: return "gentle";
    case Profile::Energetic: return "energetic";
    case Profile::Walk: return "walk";
    case Profile::RotateFirst: return "rotfirst";
    case Profile::StillStart: return "still";
  }
  return "?";
}

bool parseProfile(const std::string& s, Profile& p) {
  for (Profile q : {Profile::Legacy, Profile::Gentle, Profile::Energetic, Profile::Walk,
                    Profile::RotateFirst, Profile::StillStart})
    if (s == profileName(q)) {
      p = q;
      return true;
    }
  return false;
}

double defaultExcitation(Profile p) {
  switch (p) {
    case Profile::Legacy: return 0;
    case Profile::Energetic: return 1.2;
    case Profile::Walk: return 0.8;
    default: return 0.3;
  }
}

Trajectory::Trajectory(const MotionParams& p) : p_(p) {
  exc_ = p.profile == Profile::Legacy ? 0 : (p.excitation >= 0 ? p.excitation : defaultExcitation(p.profile));
  if (p.profile == Profile::Legacy) return;
  cv::RNG rng(0x5eed0000u + p.seed);
  // Translational hand motion: accelerations weighted towards 1 Hz, scaled to the RMS asked for.
  const double f[] = {0.25, 0.4, 0.7, 1.1, 1.7, 2.6};
  const double w[] = {0.3, 0.5, 0.9, 1.0, 0.9, 0.6};
  double w2 = 0;
  for (double x : w) w2 += x * x;
  const double scale = exc_ / std::sqrt(1.5 * w2);  // sum over 3 axes of (scale w)^2 / 2 = exc^2
  for (int a = 0; a < 3; a++)
    for (int i = 0; i < 6; i++) {
      const double fr = f[i] * (1 + 0.15 * rng.uniform(-1.0, 1.0));
      const double om = 2 * kPi * fr;
      hand_[a].push_back({scale * w[i] / (om * om), fr, rng.uniform(0.0, 2 * kPi)});
    }
  // Angular sway in camera axes, about 0.3 degrees RMS per axis when gentle, 0.75 when energetic.
  const double sw = 0.004 + 0.012 * std::min(exc_, 2.5);
  const double fs[] = {0.3, 0.6, 1.0, 1.6};
  for (int a = 0; a < 3; a++)
    for (double fr : fs)
      sway_[a].push_back({sw / 2, fr * (1 + 0.15 * rng.uniform(-1.0, 1.0)), rng.uniform(0.0, 2 * kPi)});
}

cv::Vec3d Trajectory::handAt(double s) const {
  cv::Vec3d o(0, 0, 0);
  for (int a = 0; a < 3; a++)
    for (const Wave& w : hand_[a]) o[a] += w.amp * std::sin(2 * kPi * w.freq * s + w.phase);
  return o;
}

cv::Vec3d Trajectory::swayAt(double s) const {
  cv::Vec3d o(0, 0, 0);
  for (int a = 0; a < 3; a++)
    for (const Wave& w : sway_[a]) o[a] += w.amp * std::sin(2 * kPi * w.freq * s + w.phase);
  return o;
}

void Trajectory::camera(double s, cv::Matx33d& R_wc, cv::Vec3d& C) const {
  double T = p_.duration;
  if (p_.holdAt >= 0 && p_.holdFor > 0) {
    // Path time stops: its rate falls from 1 to 0 over [holdAt, holdAt + 1] (step7, so C3) and
    // comes back over [holdAt + holdFor, holdAt + holdFor + 1].
    s = s - ramp7(s - p_.holdAt) + ramp7(s - p_.holdAt - p_.holdFor);
    T -= p_.holdFor;
  }
  const bool portrait = p_.portrait;
  auto sweep = [&](double deg) { return p_.sweepDeg >= 0 ? p_.sweepDeg : deg; };
  cv::Vec3d target;
  double roll = 0, gain = 1;
  cv::Vec3d flick(0, 0, 0);
  switch (p_.profile) {
    case Profile::Legacy: {
      // The original orbitPose(k, n) with t = k / 30, as a smooth function of t.
      const int n = std::max(2, (int)std::lround(T * 30));
      const double u = s / ((n - 1) / 30.0);
      const double th = (-0.5 + u) * sweep(150) * kDeg;
      const cv::Vec3d shake(0.008 * std::sin(2.1 * s) + 0.004 * std::sin(5.3 * s + 1),
                            0.006 * std::sin(1.7 * s + 2) + 0.004 * std::sin(6.1 * s),
                            0.010 * std::sin(1.3 * s + 0.5) + 0.003 * std::sin(4.7 * s + 3));
      const double r = 0.8 + 0.05 * std::sin(0.9 * s);
      C = cv::Vec3d(r * std::cos(th), r * std::sin(th), 0.45) + shake;
      target = cv::Vec3d(0.02 * std::sin(1.9 * s), 0.02 * std::sin(2.3 * s + 1), 0.08);
      R_wc = lookAt(C, target, 0.02 * std::sin(1.1 * s + 0.7), portrait);
      return;
    }
    case Profile::Gentle:
    case Profile::StillStart:
    case Profile::RotateFirst: {
      // The gentle orbit. StillStart holds its first pose for 1.5 s and RotateFirst pans on the
      // spot for 2 s; both then ease into it over one second.
      const double om = sweep(150) * kDeg / T, th0 = -0.5 * sweep(150) * kDeg;
      double th = th0 + om * s, m = 1;
      if (p_.profile == Profile::StillStart) {
        th = th0 + om * ramp7(s - 1.5);
        m = step7(s - 1.5);
        gain = 0.15 + 0.85 * m;
      } else if (p_.profile == Profile::RotateFirst) {
        th = th0 + om * ramp7(s - 2.0);
        m = step7(s - 2.0);
        gain = 0.3 + 0.7 * m;
      }
      const double r = 0.75 + m * 0.05 * std::sin(0.5 * s);
      const double h = 0.45 + m * 0.03 * std::sin(0.37 * s + 1);
      C = onCircle(r, th, h);
      target = cv::Vec3d(m * 0.02 * std::sin(0.31 * s), m * 0.02 * std::sin(0.43 * s + 1), 0.08);
      roll = m * 0.03 * std::sin(0.5 * s + 0.7);
      if (p_.profile == Profile::RotateFirst) {
        // Look left and right (about 22 degrees) and a little up and down, then settle.
        const double fade = 1 - step7(s - 1.5);
        const cv::Vec3d side(-std::sin(th0), std::cos(th0), 0);
        target += fade * (0.32 * std::sin(kPi * s) * side +
                          cv::Vec3d(0, 0, 0.10 * std::sin(1.3 * kPi * s + 0.4)));
      }
      break;
    }
    case Profile::Energetic: {
      const double om = sweep(220) * kDeg / T, th0 = -0.5 * sweep(220) * kDeg;
      const double th = th0 + om * s + 0.12 * std::sin(1.3 * s);
      C = onCircle(0.6 + 0.15 * std::sin(0.9 * s + 0.3), th, 0.42 + 0.15 * std::sin(0.7 * s + 0.5));
      target = cv::Vec3d(0.04 * std::sin(0.8 * s), 0.04 * std::sin(1.1 * s + 1), 0.08 + 0.03 * std::sin(0.6 * s));
      roll = 0.12 * std::sin(0.6 * s + 0.2);
      break;
    }
    case Profile::Walk: {
      const double om = sweep(300) * kDeg / T, th0 = -0.5 * sweep(300) * kDeg;
      const double th = th0 + om * s;
      const double k = exc_ / defaultExcitation(Profile::Walk);  // walking intensity
      C = onCircle(1.15 + 0.12 * std::sin(0.45 * s), th, 0.75);
      // Step bob at 1.8 Hz and side-to-side sway at half that.
      C += k * cv::Vec3d(0, 0, 0.012 * std::sin(2 * kPi * 1.8 * s)) +
           k * 0.010 * std::sin(2 * kPi * 0.9 * s + 0.3) * cv::Vec3d(std::cos(th), std::sin(th), 0);
      target = cv::Vec3d(0.03 * std::sin(0.5 * s), 0.03 * std::cos(0.4 * s), 0.10);
      roll = 0.05 * std::sin(0.7 * s);
      // Quick wrist turns, out and back in 0.6 s, up to about 3 rad/s.
      struct Turn {
        double t, deg;
        cv::Vec3d axis;
      };
      const Turn turns[] = {{1.8, 20, cv::Vec3d(0, 1, 0)},
                            {3.9, -16, cv::Vec3d(1, 0, 0)},
                            {6.1, 25, cv::Vec3d(0, 0, 1)},
                            {8.2, -18, cv::Vec3d(0.70710678, 0.70710678, 0)}};
      for (const Turn& q : turns) flick += q.deg * kDeg * bump((s - q.t) / 0.6 + 0.5) * q.axis;
      break;
    }
  }
  C += gain * handAt(s);
  R_wc = lookAt(C, target, roll, portrait) * expSO3(gain * swayAt(s) + flick);
}

sfm::Pose Trajectory::pose(double t) const {
  cv::Matx33d R_wc;
  cv::Vec3d C;
  camera(t, R_wc, C);
  sfm::Pose P;
  P.R = R_wc.t();
  P.t = -(P.R * C);
  return P;
}

Rig Rig::androidBack() {
  Rig r;
  r.R_cam_imu = cv::Matx33d(0, -1, 0, -1, 0, 0, 0, 0, -1);
  // IMU 2 cm towards device +x, 5 cm towards device -y, 4 mm towards the screen, from the lens.
  r.p_cam_imu = r.R_cam_imu * cv::Vec3d(0.02, -0.05, 0.004);
  return r;
}

void bodyPose(const Trajectory& tr, const Rig& rig, double t, cv::Matx33d& R_wb, cv::Vec3d& p) {
  cv::Matx33d R_wc;
  cv::Vec3d C;
  tr.camera(t, R_wc, C);
  R_wb = R_wc * rig.R_cam_imu;
  p = C + R_wc * rig.p_cam_imu;
}

BodyState bodyState(const Trajectory& tr, const Rig& rig, double t) {
  // Fourth-order central differences. The trajectory is analytic away from a few C3+ blend
  // points, and h = 1 ms keeps both truncation and round-off near 1e-9.
  const double h = 1e-3;
  cv::Matx33d R[5];
  cv::Vec3d p[5];
  for (int i = 0; i < 5; i++) bodyPose(tr, rig, t + (i - 2) * h, R[i], p[i]);
  BodyState s;
  s.R_wb = R[2];
  s.p = p[2];
  s.v = (-p[4] + 8 * p[3] - 8 * p[1] + p[0]) * (1 / (12 * h));
  s.a = (-p[4] + 16 * p[3] - 30 * p[2] + 16 * p[1] - p[0]) * (1 / (12 * h * h));
  cv::Vec3d L[5];
  for (int i = 0; i < 5; i++) L[i] = logSO3(R[2].t() * R[i]);
  s.w = (8 * (L[3] - L[1]) - (L[4] - L[0])) * (1 / (12 * h));
  return s;
}

cv::Matx33d expSO3(const cv::Vec3d& w) {
  const double th = cv::norm(w);
  const cv::Matx33d W(0, -w[2], w[1], w[2], 0, -w[0], -w[1], w[0], 0);
  double a, b;
  if (th < 1e-5) {
    a = 1 - th * th / 6;
    b = 0.5 - th * th / 24;
  } else {
    a = std::sin(th) / th;
    b = (1 - std::cos(th)) / (th * th);
  }
  return cv::Matx33d::eye() + a * W + b * (W * W);
}

cv::Vec3d logSO3(const cv::Matx33d& R) {
  const cv::Vec3d v(R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1));  // 2 sin(th) axis
  const double s = 0.5 * cv::norm(v), c = 0.5 * (R(0, 0) + R(1, 1) + R(2, 2) - 1);
  const double th = std::atan2(s, c);
  if (s < 1e-9) {
    if (c > 0) return 0.5 * v;
    // Near pi: axis from the symmetric part.
    const cv::Matx33d B = (R + cv::Matx33d::eye()) * 0.5;
    int k = 0;
    for (int i = 1; i < 3; i++)
      if (B(i, i) > B(k, k)) k = i;
    cv::Vec3d ax(B(0, k), B(1, k), B(2, k));
    return ax * (th / cv::norm(ax));
  }
  return v * (th / (2 * s));
}

double angleDeg(const cv::Matx33d& R) { return cv::norm(logSO3(R)) / kDeg; }

cv::Matx33d orthonormalize(const cv::Matx33d& M) {
  cv::Mat w, u, vt;
  cv::SVD::compute(cv::Mat(M), w, u, vt);
  cv::Matx33d U(u.ptr<double>()), Vt(vt.ptr<double>());
  cv::Matx33d D = cv::Matx33d::eye();
  if (cv::determinant(U * Vt) < 0) D(2, 2) = -1;
  return U * D * Vt;
}

}  // namespace synth
