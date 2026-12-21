#include "closure.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <set>

#include <Eigen/SparseCholesky>
#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/flann.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "imu_math.hpp"

namespace sfm {
namespace {
using namespace imu_math;
using Eigen::VectorXd;
using Views = std::vector<ClosureView>;

double median(std::vector<double> x) {
  auto mid = x.begin() + x.size() / 2;
  std::nth_element(x.begin(), mid, x.end());
  return *mid;
}

// Compare vision and inertial acceleration in the same frequency band. The broad Gaussian
// removes gravity, bias and slow drift. The narrow one suppresses differentiated pixel noise.
// Discard windows near missing data and require both excitation and correlation.
using Scales = std::map<double, double>;  // camera time -> log scale
Scales estimateScale(const std::vector<TimedPose>& frames, const std::vector<ImuSample>& imu, const cv::Matx33d& Rcb,
                     double td) {
  constexpr double dt = .02;
  const double start = frames.front().t;
  const int n = int((frames.back().t - start) / dt);
  cv::Mat pos(1, n, CV_64FC3, cv::Scalar::all(0)), acc = pos.clone();
  std::vector<int> bad(n + 1);
  size_t f = 1, m = 1;
  for (int i = 0; i < n; ++i) {
    const double t = start + i * dt;
    while (f + 1 < frames.size() && frames[f].t < t) ++f;
    while (m + 1 < imu.size() && imu[m].t < t + td) ++m;
    const auto &a = frames[f - 1], &b = frames[f];
    const auto &p = imu[m - 1], &q = imu[m];
    bad[i + 1] = bad[i] + 1;
    if (b.t - a.t > .13 || q.t - p.t > .05 || t + td < p.t || t + td > q.t || q.t <= p.t) continue;
    bad[i + 1]--;
    const double u = (t - a.t) / (b.t - a.t), v = (t + td - p.t) / (q.t - p.t);
    pos.at<cv::Vec3d>(i) = (1 - u) * a.pose.center() + u * b.pose.center();
    const auto& c = u < .5 ? a : b;
    const Vec3 w = toE(Rcb * ((1 - v) * p.gyro + v * q.gyro));
    const Vec3 force = toE(Rcb * ((1 - v) * p.accel + v * q.accel));
    acc.at<cv::Vec3d>(i) = toCv(Vec3(toE(c.pose.R).transpose() * expSO3(w * (t - c.t)) * force));
  }
  auto band = [](cv::Mat& x) {
    cv::Mat lo, hi;
    cv::GaussianBlur(x, lo, {141, 1}, .35 / dt);
    cv::GaussianBlur(x, hi, {31, 1}, .075 / dt);
    x = hi - lo;
  };
  band(acc);
  band(pos);
  Scales result;
  for (int mid = 100; mid < n; mid += 200) {
    double aa = 0, bb = 0, ab = 0;
    int count = 0;
    for (int i = std::max(mid - 200, 71); i < std::min(mid + 200, n - 71); ++i) {
      if (bad[i + 72] != bad[i - 71]) continue;
      const auto a = acc.at<cv::Vec3d>(i);
      const auto b = (pos.at<cv::Vec3d>(i - 1) + pos.at<cv::Vec3d>(i + 1) - 2 * pos.at<cv::Vec3d>(i)) / (dt * dt);
      aa += a.dot(a);
      bb += b.dot(b);
      ab += a.dot(b);
      ++count;
    }
    if (count >= 80 && aa > count * .1 && ab > .935 * std::sqrt(aa * bb) && aa < 9 * bb && bb < 9 * aa)
      result[mid * dt + start] = .5 * std::log(aa / bb);
  }
  return result;
}

// A chain of local similarities. Each knot maps its original centre to x[0:3], rotates
// about it by x[3:6] and scales by exp(x[6]). Blend the two predictions of a centre,
// not the translations about a global origin that can be hundreds of metres away.
struct Knot {
  double t;
  Vec3 origin;
  double logScale;
};
struct Path {
  std::vector<Knot> knots;
  VectorXd initial;

  Path(const Views& v, const Scales& scales) {
    const double stride = std::max(6., (v.back().camera.t - v.front().camera.t) / 120);
    for (const auto& view : v) {
      const auto& c = view.camera;
      if (!knots.empty() && c.t - knots.back().t < stride) continue;
      // Interpolate through quiet periods. Falling back to unit scale in a quiet
      // stretch would introduce two artificial scale jumps even on a rigid map.
      auto next = scales.lower_bound(c.t);
      double scale;
      if (next == scales.end())
        scale = scales.rbegin()->second;
      else if (next == scales.begin())
        scale = next->second;
      else {
        auto prev = std::prev(next);
        const double u = (c.t - prev->first) / (next->first - prev->first);
        scale = (1 - u) * prev->second + u * next->second;
      }
      knots.push_back({c.t, toE(c.pose.center()), scale});
    }
    std::vector<double> smooth;
    for (int i = 0; i < (int)knots.size(); ++i) {
      auto at = [&](int j) { return knots[std::clamp(j, 0, int(knots.size()) - 1)].logScale; };
      smooth.push_back((at(i - 1) + 2 * at(i) + at(i + 1)) / 4);
    }
    for (size_t i = 0; i < knots.size(); ++i) knots[i].logScale = smooth[i];
    initial = VectorXd::Zero(7 * knots.size());
    Vec3 p = knots.front().origin;
    for (int i = 0; i < (int)knots.size(); ++i) {
      if (i)
        p += .5 * (std::exp(knots[i].logScale) + std::exp(knots[i - 1].logScale)) *
             (knots[i].origin - knots[i - 1].origin);
      initial.segment<3>(7 * i) = p;
      initial[7 * i + 6] = knots[i].logScale;
    }
  }

  int left(double t) const {
    auto it = std::upper_bound(knots.begin(), knots.end(), t, [](double a, const Knot& b) { return a < b.t; });
    return std::clamp(int(it - knots.begin()) - 1, 0, int(knots.size()) - 2);
  }

  Sim3 at(const TimedPose& c, const VectorXd& x) const {
    const int i = left(c.t), j = 7 * i;
    const double u = std::clamp((c.t - knots[i].t) / (knots[i + 1].t - knots[i].t), 0., 1.);
    const Vec3 p = toE(c.pose.center());
    auto center = [&](int k) -> Vec3 {
      return x.segment<3>(7 * k) + std::exp(x[7 * k + 6]) * expSO3(x.segment<3>(7 * k + 3)) * (p - knots[k].origin);
    };
    Sim3 d;
    d.identity = false;
    d.s = std::exp((1 - u) * x[j + 6] + u * x[j + 13]);
    d.R = toCv(expSO3((1 - u) * x.segment<3>(j + 3) + u * x.segment<3>(j + 10)));
    d.t = toCv(Vec3((1 - u) * center(i) + u * center(i + 1))) - d.turn(c.pose.center());
    return d;
  }
};

struct Observation {
  int k;
  cv::Point2f px;
};
using Track = std::vector<Observation>;
using Tracks = std::vector<Track>;

// Shortlist from both near and distant viewing volumes. Compare across time, including
// the tail of the walk even if its uncorrected position is far from the entrance.
std::set<std::pair<int, int>> candidates(const Views& v, const Path& path) {
  std::vector<int> ids;
  std::vector<cv::Vec3d> pos(v.size()), axis(v.size());
  const double stride = std::max(.5, (v.back().camera.t - v.front().camera.t) / 260);
  for (int i = int(v.size()) - 1; i >= 0; --i) {
    if (!v[i].jpeg || v[i].jpeg->empty()) continue;
    const auto& c = v[i].camera;
    if (!ids.empty() && v[ids.back()].camera.t - c.t < stride) continue;
    ids.push_back(i);
    pos[i] = path.at(c, path.initial).apply(c.pose.center());
    axis[i] = c.pose.R.t() * cv::Vec3d(0, 0, 1);
  }
  std::set<std::pair<int, int>> pairs;
  for (int j : ids) {
    std::vector<std::pair<double, int>> rank;
    for (int i : ids) {
      if (v[j].camera.t - v[i].camera.t < 20 || axis[i].dot(axis[j]) < .65) continue;
      const auto dp = pos[j] - pos[i], dz = axis[j] - axis[i];
      const double d = std::min(cv::norm(dp + 4 * dz), cv::norm(dp + 18 * dz));
      if (d < 30) rank.emplace_back(d + 10 * cv::norm(dz), i);
    }
    std::sort(rank.begin(), rank.end());
    for (int k = 0; k < std::min(5, int(rank.size())); ++k) pairs.emplace(rank[k].second, j);
  }
  return pairs;
}

struct Features {
  cv::Mat desc;
  std::vector<cv::KeyPoint> keys;
  explicit Features(const ClosureView& view) {
    cv::Mat gray = cv::imdecode(*view.jpeg, cv::IMREAD_GRAYSCALE);
    if (gray.empty()) return;
    cv::SIFT::create(800)->detectAndCompute(gray, cv::noArray(), keys, desc);
    if (desc.empty()) return;
    for (int r = 0; r < desc.rows; ++r) cv::normalize(desc.row(r), desc.row(r), 1, 0, cv::NORM_L1);
    cv::sqrt(desc, desc);
    desc.convertTo(desc, CV_8U, 512);  // RootSIFT, bounded cache (~27 MB at 261 views)
  }
};

// Link reciprocal matches on a locally planar patch, then take connected components.
// Conflicting observations of a point within the same keyframe invalidate its track.
Tracks match(const Views& v, const Path& path, ClosureResult& report) {
  using Key = std::pair<int, int>;
  std::map<Key, std::vector<Key>> edges;
  std::map<int, Features> cache;
  cv::Mat train;
  int last = -1;
  cv::flann::Index index;
  for (auto [i, j] : candidates(v, path)) {
    auto& a = cache.try_emplace(i, v[i]).first->second;
    auto& b = cache.try_emplace(j, v[j]).first->second;
    if (a.desc.rows < 6 || b.desc.rows < 6) continue;
    if (i != last) {
      a.desc.convertTo(train, CV_32F);
      index.build(train, cv::flann::KDTreeIndexParams(3));
      last = i;
    }
    cv::Mat query, nn, dist;
    b.desc.convertTo(query, CV_32F);
    index.knnSearch(query, nn, dist, 2, cv::flann::SearchParams(36));
    std::vector<cv::Point2f> p, q;
    std::vector<Key> ids;
    for (int r = 0; r < query.rows; ++r) {
      if (dist.at<float>(r, 0) >= .64f * dist.at<float>(r, 1)) continue;
      const int m = nn.at<int>(r, 0);
      cv::Mat d, back;
      cv::batchDistance(train.row(m), query, d, CV_32F, back, cv::NORM_L2SQR, 1);
      if (back.at<int>(0) != r) continue;
      p.push_back(a.keys[m].pt);
      q.push_back(b.keys[r].pt);
      ids.emplace_back(m, r);
    }
    cv::Mat mask;
    if (p.size() < 6 || cv::findHomography(p, q, cv::RANSAC, 2, mask, 350).empty()) continue;
    std::set<Key> cells;
    std::vector<int> good;
    for (int r = 0; r < (int)p.size(); ++r)
      if (mask.at<uchar>(r) && cells.emplace(int(p[r].x / 4), int(p[r].y / 4)).second) good.push_back(r);
    if (good.size() < 6) continue;
    ++report.pairs;
    for (int r : good) {
      Key u{i, ids[r].first}, w{j, ids[r].second};
      edges[u].push_back(w);
      edges[w].push_back(u);
    }
  }
  Tracks tracks;
  while (!edges.empty()) {
    std::vector<Key> todo{edges.begin()->first};
    std::map<int, int> component;
    bool ok = true;
    while (!todo.empty()) {
      Key key = todo.back();
      todo.pop_back();
      auto it = edges.find(key);
      if (it == edges.end()) continue;
      if (!component.insert(key).second) ok = false;
      todo.insert(todo.end(), it->second.begin(), it->second.end());
      edges.erase(it);
    }
    if (!ok || component.size() < 4 || component.size() > 24) continue;
    Track tr;
    int split = 0;
    double gap = 0;
    for (auto [i, k] : component) {
      if (!tr.empty()) {
        const double dt = v[i].camera.t - v[tr.back().k].camera.t;
        if (dt > gap) {
          split = (int)tr.size();
          gap = dt;
        }
      }
      tr.push_back({i, cache.at(i).keys[k].pt});
    }
    if (split < 2 || split + 2 > (int)tr.size() || gap < 15) continue;
    auto baseline = [&](int a, int b) {
      return cv::norm(v[tr[a].k].camera.pose.center() - v[tr[b].k].camera.pose.center());
    };
    if (std::max(baseline(0, split - 1), baseline(split, int(tr.size()) - 1)) >= .3) tracks.push_back(std::move(tr));
  }
  return tracks;
}

Vec2 error(const Intrinsics& K, const Pose& p, const Vec3& X, cv::Point2f px) {
  cv::Point2d q;
  if (!project(K, p, toCv(X), q)) return Vec2(1e4, 1e4);
  return Vec2(q.x - px.x, q.y - px.y);
}

// Intersect world rays anew for every validation. The held-out points aren't parameters
// of the fit. Reject points behind either camera or at essentially infinite depth.
double triangulate(const Intrinsics& K, const Views& views, const Track& tr, const std::vector<Sim3>& delta, Vec3& X) {
  Mat3 A = Mat3::Zero();
  Vec3 b = Vec3::Zero();
  std::vector<Pose> poses;
  for (auto [k, px] : tr) {
    const auto& c = views[k].camera.pose;
    const Pose p = delta.empty() ? c : delta[k].apply(c);
    poses.push_back(p);
    Vec3 ray = toE(p.R).transpose() * Vec3((px.x - K.cx) / K.fx, (px.y - K.cy) / K.fy, 1).normalized();
    Mat3 M = Mat3::Identity() - ray * ray.transpose();
    A += M;
    b += M * toE(p.center());
  }
  if (A.determinant() < .0001) return 1e4;
  X = A.ldlt().solve(b);
  double sum = 0;
  for (size_t i = 0; i < tr.size(); ++i) sum += error(K, poses[i], X, tr[i].px).squaredNorm();
  return std::sqrt(sum / tr.size());
}

// Sparse robust least squares. Each measurement touches two adjacent knots and at most
// one landmark. Differentiate just those small blocks, and only accept descending steps.
void optimize(const Intrinsics& K, const Views& v, const Path& path, const Tracks& tracks, VectorXd& x) {
  using Sparse = Eigen::SparseMatrix<double>;
  std::vector<Eigen::Triplet<double>> entries;
  std::vector<double> rhs;
  const int n = int(path.initial.size());
  auto evaluate = [&](double width, bool derivatives) {
    entries.clear();
    rhs.clear();
    double cost = 0;
    auto factor = [&](int start, int count, int point, auto residual) {
      const auto e = residual();
      double w = 1;
      if (point >= 0) {
        const double r = e.squaredNorm() / (width * width);
        cost += width * width * std::log1p(r);
        w = 1 / std::sqrt(1 + r);
      } else {
        cost += e.squaredNorm();
      }
      if (!derivatives) return;
      const int row = (int)rhs.size();
      for (int r = 0; r < e.size(); ++r) rhs.push_back(-w * e[r]);
      auto column = [&](int j) {
        const double old = x[j];
        x[j] += 1e-6;
        const auto d = residual();
        x[j] = old;
        for (int r = 0; r < e.size(); ++r)
          if (d[r] != e[r]) entries.emplace_back(row + r, j, w * (d[r] - e[r]) * 1e6);
      };
      for (int j = start; j < start + count; ++j) column(j);
      if (point >= 0)
        for (int j = point; j < point + 3; ++j) column(j);
    };
    for (int i = 0; i < (int)tracks.size(); ++i) {
      const int p = n + 3 * i;
      for (const auto& obs : tracks[i]) {
        const auto& c = v[obs.k].camera;
        factor(7 * path.left(c.t), 14, p,
               [&] { return error(K, path.at(c, x).apply(c.pose), x.segment<3>(p), obs.px); });
      }
    }
    for (int j = 0; j < n; j += 7) {
      // Gravity and local inertial scale. Keep the first camera fixed.
      factor(j, 7, -1, [&] {
        Vec3 r(x[j + 3] / .019, x[j + 4] / .019, (x[j + 6] - path.initial[j + 6]) / .046);
        return r;
      });
      if (!j) {
        factor(0, 6, -1, [&] { return ((x.head<6>() - path.initial.head<6>()) / .001).eval(); });
        continue;
      }
      // Preserve nearby odometry, allowing only gradual rotation and scale drift.
      factor(j - 7, 14, -1, [&] {
        auto linear = [&](int a) -> Mat3 { return std::exp(x[a + 6]) * expSO3(x.segment<3>(a + 3)); };
        const Vec3 dp = path.knots[j / 7].origin - path.knots[j / 7 - 1].origin;
        Eigen::Matrix<double, 7, 1> r;
        r.head<3>() = (x.segment<3>(j) - x.segment<3>(j - 7) - .5 * (linear(j) + linear(j - 7)) * dp) / .067;
        r.tail<4>() =
            (x.segment<4>(j + 3) - x.segment<4>(j - 4)).cwiseQuotient(Eigen::Vector4d(.008, .008, .016, .045));
        return r;
      });
    }
    return cost;
  };
  for (double width : {8., 3., 1.25}) {
    for (int it = 0; it < 8; ++it) {
      double cost = evaluate(width, true);
      Sparse J(rhs.size(), x.size());
      J.setFromTriplets(entries.begin(), entries.end());
      Sparse H = J.transpose() * J;
      H.diagonal().array() += .0001;
      Eigen::SimplicialLDLT<Sparse> solver(H);
      if (solver.info() != Eigen::Success) return;
      VectorXd step = solver.solve(J.transpose() * Eigen::Map<VectorXd>(rhs.data(), rhs.size()));
      if (!step.allFinite()) return;
      const VectorXd old = x;
      bool accepted = false;
      for (double a : {1., .5, .25, .125}) {
        x = old + a * step;
        if (evaluate(width, false) < cost) {
          accepted = true;
          break;
        }
      }
      if (!accepted) x = old;
      if (!accepted || step.norm() < 1e-5) break;
    }
  }
}
}  // namespace

ClosureResult solveClosure(const Intrinsics& K, const Views& v, const std::vector<TimedPose>& frames,
                           const std::vector<ImuSample>& imu, const cv::Matx33d& Rcb, double td) {
  ClosureResult r;
  if (v.size() < 4 || frames.size() < 2 || imu.size() < 2 || !(K.fx > 0 && K.fy > 0)) return r;
  for (size_t i = 1; i < frames.size(); ++i)
    if (!(frames[i].t > frames[i - 1].t)) return r;
  for (size_t i = 1; i < v.size(); ++i)
    if (!(v[i].camera.t > v[i - 1].camera.t)) return r;
  const double span = frames.back().t - frames.front().t;
  if (!(span >= 20 && span <= 1800) || v.back().camera.t - v.front().camera.t < 20) return r;
  const Scales scales = estimateScale(frames, imu, Rcb, td);
  r.windows = int(scales.size());
  if (r.windows < 3 || r.windows * 4 < span * .5) return r;
  const Path path(v, scales);
  std::vector<Sim3> prior;
  for (const auto& view : v) prior.push_back(path.at(view.camera, path.initial));
  Tracks train, test;
  std::vector<Vec3> xyz;
  auto tracks = match(v, path, r);
  // Spread the solve budget over the whole walk, including the final revisits.
  std::vector<std::pair<size_t, Vec3>> eligible;
  for (size_t i = 0; i < tracks.size(); ++i) {
    const auto& tr = tracks[i];
    Vec3 p;
    if (!(triangulate(K, v, tr, prior, p) < 21)) continue;
    eligible.emplace_back(i, p);
  }
  r.tracks = std::min(300, int(eligible.size()));
  for (int i = 0; i < r.tracks; ++i) {
    const auto& [idx, p] = eligible[i * eligible.size() / r.tracks];
    auto& tr = tracks[idx];
    if (i % 5 == 0) {
      test.push_back(tr);
    } else {
      train.push_back(tr);
      xyz.push_back(p);
    }
  }
  r.held = (int)test.size();
  if (r.tracks < 20) return r;
  const int n = (int)path.initial.size();
  VectorXd x(n + 3 * train.size());
  x.head(n) = path.initial;
  for (size_t i = 0; i < train.size(); ++i) x.segment<3>(n + 3 * i) = xyz[i];
  optimize(K, v, path, train, x);
  if (!x.allFinite()) return r;
  for (int j = 0; j < n; j += 7) {
    if (x.segment<3>(j + 3).norm() > .35 || std::abs(x[j + 6] - path.initial[j + 6]) > .20) return r;
  }
  std::vector<Sim3> result;
  for (const auto& view : v) result.push_back(path.at(view.camera, x));
  std::vector<double> before, after;
  for (const auto& tr : test) {
    Vec3 p;
    before.push_back(triangulate(K, v, tr, {}, p));
    after.push_back(triangulate(K, v, tr, result, p));
  }
  r.before = median(before);
  r.after = median(after);
  if (r.after < 2.5 && r.after < .7 * r.before && r.before - r.after > .5) r.delta = std::move(result);
  return r;
}
}  // namespace sfm
