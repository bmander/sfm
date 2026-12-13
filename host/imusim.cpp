#include "imusim.hpp"

#include <algorithm>
#include <cmath>

#include "scanner.hpp"

namespace synth {
namespace {

cv::Vec3d gaussian(cv::RNG& rng, double sigma) {
  return cv::Vec3d(rng.gaussian(sigma), rng.gaussian(sigma), rng.gaussian(sigma));
}

// Quaternions (w, x, y, z), body to world.
struct Quat {
  double w, x, y, z;
};
Quat mul(const Quat& a, const Quat& b) {
  return {a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z, a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
          a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x, a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w};
}
Quat axpy(const Quat& q, double s, const Quat& d) { return {q.w + s * d.w, q.x + s * d.x, q.y + s * d.y, q.z + s * d.z}; }
Quat normalized(const Quat& q) {
  const double n = std::sqrt(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
  return {q.w / n, q.x / n, q.y / n, q.z / n};
}
cv::Matx33d toR(const Quat& q0) {
  const Quat q = normalized(q0);
  const double w = q.w, x = q.x, y = q.y, z = q.z;
  return cv::Matx33d(1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y));
}
Quat fromR(const cv::Matx33d& R) {
  const cv::Vec3d r = logSO3(R);
  const double th = cv::norm(r);
  if (th < 1e-12) return {1, 0, 0, 0};
  const double s = std::sin(th / 2) / th;
  return {std::cos(th / 2), r[0] * s, r[1] * s, r[2] * s};
}

}  // namespace

bool parseNoise(const std::string& s, ImuNoise& n) {
  if (s == "none") n = ImuNoise::none();
  else if (s == "phone") n = ImuNoise::phone();
  else if (s == "poor") n = ImuNoise::poor();
  else return false;
  return true;
}

cv::Vec3d specificForce(const BodyState& b, double gravity) {
  return b.R_wb.t() * (b.a - cv::Vec3d(0, 0, -gravity));
}

ImuStream simulateImu(const Trajectory& tr, const Rig& rig, const ImuSimParams& p, double t0,
                      double t1) {
  ImuStream out;
  cv::RNG rngG(0x6e000000u + p.seed), rngA(0xacc00000u + p.seed);
  const ImuNoise& n = p.noise;
  for (int sensor = 0; sensor < 2; sensor++) {
    const bool gyro = sensor == 0;
    cv::RNG& rng = gyro ? rngG : rngA;
    const double rate = gyro ? p.gyroRate : p.accelRate, dt = 1 / rate;
    const double white = (gyro ? n.gyroNoise : n.accelNoise) * std::sqrt(rate);
    const double walk = (gyro ? n.gyroBiasWalk : n.accelBiasWalk) * std::sqrt(dt);
    cv::Vec3d bias = gaussian(rng, gyro ? n.gyroBias : n.accelBias);
    for (int i = 0;; i++) {
      const double tImu = t0 + p.timeOffset + (gyro ? p.gyroPhase : p.accelPhase) + i * dt;
      const double t = tImu - p.timeOffset;  // the instant it measures, on the camera clock
      if (t > t1) break;
      const BodyState b = bodyState(tr, rig, t);
      const cv::Vec3d ideal = gyro ? b.w : specificForce(b, p.gravity);
      const cv::Vec3d v = ideal + bias + gaussian(rng, white);
      (gyro ? out.gyro : out.accel).push_back({tImu, v});
      (gyro ? out.gyroBias : out.accelBias).push_back(bias);
      bias += gaussian(rng, walk);
    }
  }
  return out;
}

bool interpolate(const std::vector<ImuSample>& s, double t, cv::Vec3d& v) {
  auto it = std::upper_bound(s.begin(), s.end(), t, [](double a, const ImuSample& b) { return a < b.t; });
  const long i = (long)(it - s.begin()) - 1;  // s[i].t <= t < s[i+1].t
  if (i < 1 || i + 2 >= (long)s.size()) return false;
  v = cv::Vec3d(0, 0, 0);
  for (long j = i - 1; j <= i + 2; j++) {
    double w = 1;
    for (long k = i - 1; k <= i + 2; k++)
      if (k != j) w *= (t - s[k].t) / (s[j].t - s[k].t);
    v += w * s[j].v;
  }
  return true;
}

bool integrateImu(const ImuStream& s, double td, double gravity, const cv::Vec3d& biasG,
                  const cv::Vec3d& biasA, double t0, const NavState& x0, const std::vector<double>& times,
                  std::vector<NavState>& out) {
  out.clear();
  if (s.gyro.size() < 8) return false;
  const cv::Vec3d g(0, 0, -gravity);
  const double h0 = s.gyro[1].t - s.gyro[0].t;
  struct D {
    Quat q;
    cv::Vec3d p, v;
  };
  bool ok = true;
  // Time derivative of the state at camera time t.
  auto deriv = [&](double t, const D& x) {
    cv::Vec3d w, f;
    ok = ok && interpolate(s.gyro, t + td, w) && interpolate(s.accel, t + td, f);
    w -= biasG;
    f -= biasA;
    D d;
    d.q = mul(x.q, Quat{0, 0.5 * w[0], 0.5 * w[1], 0.5 * w[2]});
    d.v = toR(x.q) * f + g;
    d.p = x.v;
    return d;
  };
  auto add = [](const D& x, double h, const D& d) {
    return D{axpy(x.q, h, d.q), x.p + h * d.p, x.v + h * d.v};
  };
  D x{fromR(x0.R_wb), x0.p, x0.v};
  double t = t0;
  for (double tOut : times) {
    while (t < tOut - 1e-12) {
      const double h = std::min(h0, tOut - t);
      const D k1 = deriv(t, x);
      const D k2 = deriv(t + h / 2, add(x, h / 2, k1));
      const D k3 = deriv(t + h / 2, add(x, h / 2, k2));
      const D k4 = deriv(t + h, add(x, h, k3));
      x.q = normalized(Quat{x.q.w + h / 6 * (k1.q.w + 2 * k2.q.w + 2 * k3.q.w + k4.q.w),
                            x.q.x + h / 6 * (k1.q.x + 2 * k2.q.x + 2 * k3.q.x + k4.q.x),
                            x.q.y + h / 6 * (k1.q.y + 2 * k2.q.y + 2 * k3.q.y + k4.q.y),
                            x.q.z + h / 6 * (k1.q.z + 2 * k2.q.z + 2 * k3.q.z + k4.q.z)});
      x.p += h / 6 * (k1.p + 2 * k2.p + 2 * k3.p + k4.p);
      x.v += h / 6 * (k1.v + 2 * k2.v + 2 * k3.v + k4.v);
      t += h;
      if (!ok) return false;
    }
    out.push_back({toR(x.q), x.p, x.v});
  }
  return true;
}

ImuFeeder::ImuFeeder(const ImuStream& s, double td, bool jitter, unsigned seed) : jitter_(jitter) {
  cv::RNG rng(0xfeed0000u + seed);
  for (int sensor = 0; sensor < 2; sensor++) {
    const std::vector<ImuSample>& v = sensor == 0 ? s.gyro : s.accel;
    double last = -1e300;
    for (size_t i = 0; i < v.size();) {
      const size_t n = jitter ? (size_t)rng.uniform(1, 7) : 1;
      const size_t e = std::min(v.size(), i + n);
      double arrive = v[e - 1].t - td;
      if (jitter) {
        arrive += 0.002 - 0.004 * std::log(1 - rng.uniform(0.0, 1.0));
        if (rng.uniform(0.0, 1.0) < 0.02) arrive += rng.uniform(0.04, 0.08);
      }
      arrive = std::max(arrive, last);
      last = arrive;
      for (size_t j = i; j < e; j++) ev_.push_back({arrive, v[j].t - td, sensor == 0, v[j]});
      i = e;
    }
  }
  std::stable_sort(ev_.begin(), ev_.end(), [](const Event& a, const Event& b) {
    return a.arrive < b.arrive || (a.arrive == b.arrive && a.measured < b.measured);
  });
}

void ImuFeeder::deliverUntil(double tFrame, sfm::Scanner& sc) {
  const double cutoff = tFrame + (jitter_ ? 0.010 : 0.0) + 1e-9;
  for (; next_ < ev_.size() && ev_[next_].arrive <= cutoff; next_++) {
    const Event& e = ev_[next_];
    if (e.gyro) sc.addGyro(e.s.t, e.s.v);
    else sc.addAccel(e.s.t, e.s.v);
  }
  // Samples this frame should have had: measured before it but still in flight.
  for (size_t i = next_; i < ev_.size() && ev_[i].arrive < cutoff + 1.0; i++)
    if (ev_[i].measured <= tFrame) {
      ev_[i].measured = 1e300;  // count once
      late_++;
    }
}

}  // namespace synth
