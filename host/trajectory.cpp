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

// Room paths as a list of keys: the camera centre and the point it looks at, at given times.
// Between two keys both move along the straight line with a septic smoothstep in time, so the
// path is C3 and comes to rest at every key: a person sweeping side to side, walking from one
// place to another, or holding a view (two keys with the same values).
struct Key {
  double t;
  cv::Vec3d C, target;
};

// Corner A (x = -2, y = -2.5): side-to-side sweeps from about 1.5 m, starting at t0, for
// `dur` seconds, each sweep `per` seconds.
void sweep(std::vector<Key>& k, double t0, double dur, const cv::Vec3d& c0, const cv::Vec3d& c1,
           const cv::Vec3d& tg0, const cv::Vec3d& tg1, double per) {
  const int n = std::max(1, (int)std::lround(dur / per));
  for (int i = 0; i <= n; i++) {
    const bool odd = i % 2;
    k.push_back({t0 + dur * i / n, odd ? c1 : c0, odd ? tg1 : tg0});
  }
}

const cv::Vec3d kAc0(-0.6, -1.1, 1.45), kAc1(-1.2, -1.5, 1.3), kAt0(-1.6, -2.3, 0.8), kAt1(-1.9, -1.9, 1.0);
// The far side (y = +2.5): sofa and the far wall.
const cv::Vec3d kFc0(-0.8, 0.9, 1.4), kFc1(1.0, 1.0, 1.5), kFt0(-0.6, 2.5, 0.7), kFt1(1.1, 2.5, 0.9);
// In front of the plain panels (0.45 m away) and looking at them.
const cv::Vec3d kP1c(-1.54, -0.1, 1.25), kP1t(-2.0, -0.1, 1.2), kP2c(1.54, 1.0, 1.25), kP2t(2.0, 1.0, 1.2);
// Trap station 1 (rug, box and blinds at the y = -2.5 wall, x about -1); station 2 = -(x, y).
const cv::Vec3d kS1c0(-1.35, -0.75, 1.3), kS1c1(-0.65, -0.8, 1.35), kS1t0(-1.05, -2.1, 0.5), kS1t1(-0.95, -2.1, 0.6);
const cv::Vec3d kB1t(-1.0, -2.5, 1.3);  // the blinds' centre
cv::Vec3d turned(const cv::Vec3d& v) { return cv::Vec3d(-v[0], -v[1], v[2]); }

std::vector<Key> roomKeys(Profile p) {
  std::vector<Key> k;
  switch (p) {
    case Profile::Excursion:
      sweep(k, 0, 20, kAc0, kAc1, kAt0, kAt1, 4);
      sweep(k, 26, 60, kFc0, kFc1, kFt0, kFt1, 5);
      sweep(k, 92, 18, kAc0, kAc1, kAt0, kAt1, 4);
      break;
    case Profile::Pans: {
      // 1.6 m from the y = +2.5 wall, panning over it with a little sideways step.
      for (int i = 0; i <= 10; i++) {
        const double sg = i % 2 ? 1 : -1;
        k.push_back({6.0 * i, cv::Vec3d(0.35 * sg, 0.9, 1.4), cv::Vec3d(1.5 * sg, 2.5, 1.1 + 0.15 * sg)});
      }
      break;
    }
    case Profile::BlankReturn:
      sweep(k, 0, 20, kAc0, kAc1, kAt0, kAt1, 4);
      k.push_back({23, kP1c, kP1t});
      k.push_back({28, kP1c + cv::Vec3d(0, 0.1, 0.05), kP1t + cv::Vec3d(0, 0.1, 0)});
      k.push_back({33, kP1c, kP1t});
      sweep(k, 36, 14, kAc0, kAc1, kAt0, kAt1, 3.5);
      break;
    case Profile::BlankFar:
      sweep(k, 0, 20, kAc0, kAc1, kAt0, kAt1, 4);
      sweep(k, 26, 60, kFc0, kFc1, kFt0, kFt1, 5);
      k.push_back({89, kP2c, kP2t});
      k.push_back({94, kP2c + cv::Vec3d(0, -0.1, 0.05), kP2t + cv::Vec3d(0, -0.1, 0)});
      k.push_back({99, kP2c, kP2t});
      sweep(k, 106, 14, kAc0, kAc1, kAt0, kAt1, 3.5);
      break;
    case Profile::Trap:
    case Profile::TrapBlinds:
      sweep(k, 0, 18, kS1c0, kS1c1, kS1t0, kS1t1, 3.6);
      k.push_back({21, kP1c, kP1t});
      k.push_back({26, kP1c + cv::Vec3d(0, 0.1, 0.05), kP1t + cv::Vec3d(0, 0.1, 0)});
      k.push_back({31, kP1c, kP1t});
      if (p == Profile::Trap) {
        sweep(k, 37, 18, turned(kS1c0), turned(kS1c1), turned(kS1t0), turned(kS1t1), 3.6);
      } else {
        // Close to station 2's blinds, looking only at them (no box, no rug in view).
        const cv::Vec3d c0(0.75, 1.75, 1.35), c1(1.25, 1.75, 1.4), t0(0.8, 2.5, 1.35), t1(1.2, 2.5, 1.4);
        sweep(k, 37, 18, c0, c1, t0, t1, 3.6);
      }
      break;
    case Profile::Trap3Q:
    case Profile::TwinShort:
    case Profile::TwinLong: {
      // Facing the x = -2 mural from 1 m, then the turned station: the same view of the twin wall.
      // 24 s at the station, sweeping 0.6 m sideways (enough motion for Metric).
      const double y = p == Profile::Trap3Q ? 0.0 : -1.5;
      const double cross = p == Profile::Trap3Q ? 10 : p == Profile::TwinShort ? 2 : 6;
      const cv::Vec3d c0(-1.2, y - 0.3, 1.15), c1(-0.85, y + 0.3, 1.4), t0(-2.0, y - 0.1, 1.2), t1(-2.0, y + 0.1, 1.3);
      sweep(k, 0, 24, c0, c1, t0, t1, 3.0);
      sweep(k, 24 + cross, 18, turned(c0), turned(c1), turned(t0), turned(t1), 3.0);
      break;
    }
    default:
      break;
  }
  return k;
}

void keyedCamera(const std::vector<Key>& k, double s, cv::Vec3d& C, cv::Vec3d& target) {
  if (s <= k.front().t) {
    C = k.front().C;
    target = k.front().target;
    return;
  }
  for (size_t i = 0; i + 1 < k.size(); i++)
    if (s < k[i + 1].t) {
      const double u = step7((s - k[i].t) / (k[i + 1].t - k[i].t));
      C = k[i].C + u * (k[i + 1].C - k[i].C);
      target = k[i].target + u * (k[i + 1].target - k[i].target);
      return;
    }
  C = k.back().C;
  target = k.back().target;
}

}  // namespace

bool roomProfile(Profile p) {
  switch (p) {
    case Profile::RoomLoop:
    case Profile::Excursion:
    case Profile::Pans:
    case Profile::BlankReturn:
    case Profile::BlankFar:
    case Profile::Trap:
    case Profile::TrapBlinds:
    case Profile::Trap3Q:
    case Profile::TwinShort:
    case Profile::TwinLong: return true;
    default: return false;
  }
}

bool blankLeg(Profile p, double* a, double* b) {
  switch (p) {
    case Profile::BlankReturn: *a = 23; *b = 33; return true;
    case Profile::BlankFar: *a = 89; *b = 99; return true;
    case Profile::Trap:
    case Profile::TrapBlinds: *a = 21; *b = 31; return true;
    default: return false;
  }
}

const char* profileName(Profile p) {
  switch (p) {
    case Profile::Legacy: return "legacy";
    case Profile::Gentle: return "gentle";
    case Profile::Energetic: return "energetic";
    case Profile::Walk: return "walk";
    case Profile::RotateFirst: return "rotfirst";
    case Profile::StillStart: return "still";
    case Profile::RoomLoop: return "roomloop";
    case Profile::Excursion: return "excursion";
    case Profile::Pans: return "pans";
    case Profile::BlankReturn: return "blank-return";
    case Profile::BlankFar: return "blank-far";
    case Profile::Trap: return "trap";
    case Profile::TrapBlinds: return "trap-blinds";
    case Profile::Trap3Q: return "trap-3q";
    case Profile::TwinShort: return "twin-short";
    case Profile::TwinLong: return "twin-long";
  }
  return "?";
}

bool parseProfile(const std::string& s, Profile& p) {
  for (Profile q : {Profile::Legacy, Profile::Gentle, Profile::Energetic, Profile::Walk,
                    Profile::RotateFirst, Profile::StillStart, Profile::RoomLoop, Profile::Excursion,
                    Profile::Pans, Profile::BlankReturn, Profile::BlankFar, Profile::Trap, Profile::TrapBlinds,
                    Profile::Trap3Q, Profile::TwinShort, Profile::TwinLong})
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
    default:  // room profiles, below
      break;
  }
  if (roomProfile(p_.profile)) {
    if (p_.profile == Profile::RoomLoop) {
      // An ellipse 0.8 m in from the walls (semi-axes 1.2 and 1.7 m), twice round in T (or
      // sweepDeg / 360 times when that is set), looking at a point that leads the room's centre
      // a little towards the far side.
      const double laps = p_.sweepDeg > 0 ? p_.sweepDeg / 360 : 2;
      const double th = -0.5 * kPi + 2 * kPi * laps * s / T;
      C = cv::Vec3d(1.2 * std::cos(th), 1.7 * std::sin(th), 1.4 + 0.08 * std::sin(0.6 * s));
      target = cv::Vec3d(-0.5 * std::cos(th), -0.7 * std::sin(th), 0.9 + 0.1 * std::sin(0.45 * s + 1));
    } else {
      static const std::vector<Key> keys[] = {roomKeys(Profile::Excursion), roomKeys(Profile::Pans),
                                              roomKeys(Profile::BlankReturn), roomKeys(Profile::BlankFar),
                                              roomKeys(Profile::Trap), roomKeys(Profile::TrapBlinds),
                                              roomKeys(Profile::Trap3Q), roomKeys(Profile::TwinShort),
                                              roomKeys(Profile::TwinLong)};
      keyedCamera(keys[(int)p_.profile - (int)Profile::Excursion], s, C, target);
    }
    roll = 0.03 * std::sin(0.5 * s + 0.7);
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
