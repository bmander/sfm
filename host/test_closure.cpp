// Two visits to a textured wall, with a known accelerometer scale and cross-track drift.
// Exercise the same JPEG matching, IMU, solver and refusal paths as the phone.
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "bundle.hpp"
#include "closure.hpp"

using namespace sfm;

namespace {
void check(bool ok, const char* why) {
  if (!ok) {
    std::fprintf(stderr, "closure: %s\n", why);
    std::exit(1);
  }
}
}  // namespace

int main() {
  cv::setNumThreads(1);
  const Intrinsics K{320, 320, 160, 120};
  const double omega = 2 * CV_PI / 32, shake = 2 * CV_PI * 1.5;
  std::vector<TimedPose> frames;
  std::vector<ImuSample> imu;
  std::vector<ClosureView> views;
  std::vector<std::vector<uchar>> jpeg(10);
  cv::Mat texture(400, 600, CV_8U);
  cv::RNG rng(72);
  rng.fill(texture, cv::RNG::UNIFORM, 0, 256);
  cv::GaussianBlur(texture, texture, {3, 3}, .8);
  for (int i = 0; i <= 3600; ++i) {
    const double t = .01 * i;
    const double x = 2 * std::sin(omega * t), y = .04 * std::cos(shake * t);
    imu.push_back({t, {0, 0, 0}, {-omega * omega * x, -shake * shake * y, 9.81}});
    if (i % 4) continue;
    Pose p;
    p.t = cv::Vec3d(-x, -y - .25 * t / 32, 0) / 1.3;
    frames.push_back({t, p});
    if (i % 100 || (i > 400 && i < 3200)) continue;
    auto& image = jpeg.at(views.size());
    // The wall is four metres away. Project at subpixel precision.
    cv::Mat gray;
    cv::getRectSubPix(texture, {320, 240}, cv::Point2f(200 + 80 * x, 200 + 80 * y), gray);
    cv::imencode(".jpg", gray, image);
    views.push_back({frames.back(), &image});
  }
  const auto I = cv::Matx33d::eye();
  auto solve = [&] { return solveClosure(K, views, frames, imu, I, 0); };
  auto r = solve();
  std::printf("tracks %d, held %d, before %.3f after %.3f px\n", r.tracks, r.held, r.before, r.after);
  check(r.delta.size() == views.size(), "missed the return");
  check(std::abs(r.delta.front().s - 1.3) < .1, "wrong metric scale");
  auto center = [&](int k) { return r.delta[k].apply(views[k].camera.pose).center(); };
  check(cv::norm(center(0) - center(5)) < .08, "return centres too far apart");

  // The same strong image matches must not change an already consistent trajectory.
  for (auto& f : frames) f.pose.t = 1.3 * f.pose.t + cv::Vec3d(0, .25 * f.t / 32, 0);
  for (auto& v : views) v.camera = frames.at(size_t(std::lround(v.camera.t * 25)));
  const auto consistent = solve();
  check(consistent.held > 0 && consistent.delta.empty(), "modified a consistent loop");

  for (auto& v : views) v.jpeg = nullptr;
  check(solve().delta.empty(), "changed a map with no image evidence");
  for (auto& m : imu) m.accel = {0, 0, 9.81};
  check(solve().windows == 0, "accepted unobservable scale");

  BundleFrame frame;
  frame.pose.t = {-3, 0, 0};
  frame.refPose.t = {-2, 0, 0};
  const Pose now{I, {-10, 1, 2}};
  check(cv::norm(frame.follow(now, 2).t - cv::Vec3d(-12, 1, 2)) < 1e-9, "wrong relative translation");
  return 0;
}
