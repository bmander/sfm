#include "reloc.hpp"

#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iterator>

#include <opencv2/calib3d.hpp>
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>

#include "imu.hpp"
#include "vio.hpp"

namespace sfm {
namespace {

constexpr int kThumbW = 80, kThumbH = 60;
// Thumbnail correlation on a blurred 40x30 copy inside a centred disc (corners are empty after
// the upright rotation).
constexpr int kNccW = 40, kNccH = 30;
constexpr int kTopKfs = 8;       // by descriptor votes
constexpr int kTopThumbKfs = 2;  // by thumbnail correlation
constexpr int kVoteTables = 8;   // 16-bit chunks of the 256-bit descriptor used for voting
constexpr int kMaxHamming = 50;          // ORB-SLAM's TH_LOW
constexpr double kRatio = 0.75;          // best / second best, distinct map points
constexpr double kGuidedRatio = 0.8;
constexpr double kSameCornerPx = 3;      // duplicates of one corner (ratio test), at 640 wide
constexpr double kRansacPx = 8;          // at 640 wide: realdata saw 4-9 px map error at revisits
constexpr double kHuberPx = 2;
constexpr double kGuidedRadiusPx = 10;
constexpr double kTrackPx = 4;           // final matches handed to tracking
constexpr int kOrbHalf = 15;             // ORB patch radius (31x31)

inline int hamming(const uchar* a, const uchar* b) {
  uint64_t x[4], y[4];
  std::memcpy(x, a, 32);
  std::memcpy(y, b, 32);
  return __builtin_popcountll(x[0] ^ y[0]) + __builtin_popcountll(x[1] ^ y[1]) + __builtin_popcountll(x[2] ^ y[2]) +
         __builtin_popcountll(x[3] ^ y[3]);
}

// ORB's intensity-centroid orientation (OpenCV's ICAngles, which ORB::compute does not run on
// keypoints it is given). Keypoints must be at least kOrbHalf from the border.
float centroidAngle(const cv::Mat& img, cv::Point2f p) {
  static const std::vector<int> umax = [] {
    std::vector<int> u(kOrbHalf + 1);
    for (int v = 0; v <= kOrbHalf; v++) u[v] = (int)std::floor(std::sqrt((double)kOrbHalf * kOrbHalf - v * v) + 0.5);
    return u;
  }();
  const int cx = cvRound(p.x), cy = cvRound(p.y);
  const int step = (int)img.step1();
  const uchar* c = img.ptr<uchar>(cy) + cx;
  int m01 = 0, m10 = 0;
  for (int u = -kOrbHalf; u <= kOrbHalf; ++u) m10 += u * c[u];
  for (int v = 1; v <= kOrbHalf; ++v) {
    int vs = 0;
    const int d = umax[v];
    for (int u = -d; u <= d; ++u) {
      const int a = c[u + v * step], b = c[u - v * step];
      vs += a - b;
      m10 += u * (a + b);
    }
    m01 += v * vs;
  }
  return cv::fastAtan2((float)m01, (float)m10);
}

// ORB descriptors at the given pixels (level 0). *kept: indices of the pixels that got one (those
// far enough from the border), in order.
void orbAt(const cv::Mat& gray, const std::vector<cv::Point2f>& px, cv::Mat* desc, std::vector<int>* kept) {
  std::vector<cv::KeyPoint> kps;
  kps.reserve(px.size());
  const float lo = kOrbHalf + 2.f;
  for (size_t i = 0; i < px.size(); i++) {
    const cv::Point2f p = px[i];
    if (!(p.x >= lo && p.y >= lo && p.x < gray.cols - lo && p.y < gray.rows - lo)) continue;
    cv::KeyPoint k(p, 31.f, centroidAngle(gray, p), 0.f, 0, (int)i);
    kps.push_back(k);
  }
  kept->clear();
  *desc = cv::Mat();
  if (kps.empty()) return;
  static thread_local cv::Ptr<cv::ORB> orb = cv::ORB::create(500, 1.2f, 1, 31, 0, 2, cv::ORB::HARRIS_SCORE, 31, 20);
  orb->compute(gray, kps, *desc);
  for (const cv::KeyPoint& k : kps) kept->push_back(k.class_id);
  if (desc->rows != (int)kept->size()) {  // should not happen
    kept->clear();
    *desc = cv::Mat();
  }
}

// Up direction in the image plane for up vector u (camera coordinates); false if the camera looks
// almost straight up or down.
bool imageUp(const cv::Vec3d& u, cv::Point2d* d) {
  const double n = std::hypot(u[0], u[1]);
  if (n < 0.2 * cv::norm(u)) return false;
  *d = cv::Point2d(u[0] / n, u[1] / n);
  return true;
}

// Thumbnail turned upright (the image's up direction to -y), blurred, at kNccW x kNccH, zero mean
// and unit norm inside a centred disc.
std::vector<float> nccVector(const cv::Mat& thumb, const cv::Vec3d& upCam) {
  // The rotated copy must not share the thumbnail's buffer: warpAffine into a header of the same
  // size and type writes in place, which turned the database's thumbnails a little further at
  // every query (S2.5 review M3: shadow queries then changed later Lost-mode results).
  cv::Mat t;
  cv::Point2d d;
  if (!imageUp(upCam, &d)) {
    t = thumb;
  } else {
    const double ang = std::atan2(-d.x, -d.y);  // rotation taking d to (0, -1)
    const double c = std::cos(ang), s = std::sin(ang);
    const double cx = 0.5 * (thumb.cols - 1), cy = 0.5 * (thumb.rows - 1);
    cv::Matx23d M(c, -s, cx - (c * cx - s * cy), s, c, cy - (s * cx + c * cy));
    cv::warpAffine(thumb, t, cv::Mat(M), thumb.size(), cv::INTER_LINEAR, cv::BORDER_REPLICATE);
  }
  cv::Mat f, small;
  t.convertTo(f, CV_32F);
  cv::GaussianBlur(f, f, cv::Size(0, 0), 1.5);
  cv::resize(f, small, cv::Size(kNccW, kNccH), 0, 0, cv::INTER_AREA);
  std::vector<float> v;
  const double r = 0.5 * kNccH, r2 = r * r, cx = 0.5 * (kNccW - 1), cy = 0.5 * (kNccH - 1);
  for (int y = 0; y < kNccH; y++)
    for (int x = 0; x < kNccW; x++)
      if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= r2) v.push_back(small.at<float>(y, x));
  double m = 0;
  for (float a : v) m += a;
  m /= std::max<size_t>(1, v.size());
  double n2 = 0;
  for (float& a : v) {
    a = (float)(a - m);
    n2 += (double)a * a;
  }
  const float k = n2 > 1e-6 ? (float)(1.0 / std::sqrt(n2)) : 0.f;
  for (float& a : v) a *= k;
  return v;
}

cv::Matx33d expSO3(const cv::Vec3d& w) {
  cv::Matx33d R;
  cv::Rodrigues(w, R);
  return R;
}

inline double rotAngleDeg(const cv::Matx33d& R) {
  return std::acos(std::min(1.0, std::max(-1.0, 0.5 * (R(0, 0) + R(1, 1) + R(2, 2) - 1)))) * 180 / CV_PI;
}

// Pose-only Gauss-Newton with a Huber kernel (pixels).
Pose refinePose(const Intrinsics& K, Pose P, const std::vector<cv::Vec3d>& X, const std::vector<cv::Point2f>& uv,
                double huber, int iters = 10) {
  for (int it = 0; it < iters; it++) {
    cv::Matx66d H = cv::Matx66d::zeros();
    cv::Vec6d g(0, 0, 0, 0, 0, 0);
    for (size_t i = 0; i < X.size(); i++) {
      const cv::Vec3d RX = P.R * X[i], c = RX + P.t;
      if (c[2] < 1e-6) continue;
      const double iz = 1 / c[2];
      const double u = K.fx * c[0] * iz + K.cx, v = K.fy * c[1] * iz + K.cy;
      const double ru = u - uv[i].x, rv = v - uv[i].y, e = std::hypot(ru, rv);
      const double w = e <= huber ? 1.0 : huber / e;
      // d(u,v)/dc
      const cv::Matx23d Jp(K.fx * iz, 0, -K.fx * c[0] * iz * iz, 0, K.fy * iz, -K.fy * c[1] * iz * iz);
      // dc/d(w, t): c' = exp(w) R X + t + dt  ->  -[RX]x w + dt
      const double jc[18] = {0, RX[2], -RX[1], 1, 0, 0,  //
                             -RX[2], 0, RX[0], 0, 1, 0,  //
                             RX[1], -RX[0], 0, 0, 0, 1};
      const cv::Matx<double, 3, 6> Jc(jc);
      const cv::Matx<double, 2, 6> J = Jp * Jc;
      const cv::Vec2d r(ru, rv);
      H += w * (J.t() * J);
      g += w * (J.t() * r);
    }
    cv::Vec6d dx;
    if (!cv::solve(H, -g, dx, cv::DECOMP_CHOLESKY)) break;
    const cv::Vec3d dw(dx[0], dx[1], dx[2]), dt(dx[3], dx[4], dx[5]);
    const cv::Matx33d dR = expSO3(dw);
    P.R = dR * P.R;
    P.t = dR * P.t + dt;
    if (cv::norm(dx) < 1e-9) break;
  }
  return P;
}

double reprojErr(const Intrinsics& K, const Pose& P, const cv::Vec3d& X, cv::Point2f uv) {
  cv::Point2d p;
  if (!project(K, P, X, p)) return 1e9;
  return std::hypot(p.x - uv.x, p.y - uv.y);
}

}  // namespace

GlobalReloc::GlobalReloc(const Intrinsics& K, cv::Size size, const Config& cfg, const cv::Mat& valid)
    : K_(K), size_(size), cfg_(cfg), s_(size.width / 640.0), valid_(valid.clone()) {}

GlobalReloc::~GlobalReloc() {
  {
    std::lock_guard<std::mutex> lk(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (t_.joinable()) t_.join();
}

void GlobalReloc::postJob(std::function<void()> job) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    jobs_.push_back(std::move(job));
  }
  if (!t_.joinable()) t_ = std::thread([this] { loop(); });
  cv_.notify_all();
}

void GlobalReloc::loop() {
  std::unique_lock<std::mutex> lk(mu_);
  for (;;) {
    cv_.wait(lk, [&] { return stop_ || !jobs_.empty(); });
    if (stop_) return;
    std::function<void()> job = std::move(jobs_.front());
    jobs_.pop_front();
    running_ = true;
    lk.unlock();
    job();
    lk.lock();
    running_ = false;
    cv_.notify_all();
  }
}

void GlobalReloc::waitIdle() {
  std::unique_lock<std::mutex> lk(mu_);
  cv_.wait(lk, [&] { return jobs_.empty() && !running_; });
}

void GlobalReloc::addKeyframe(int kf, double t, const cv::Mat& gray, std::vector<cv::Point2f> px,
                              std::vector<int> ids) {
  postJob([this, kf, t, gray, px = std::move(px), ids = std::move(ids)] {
    Kf k;
    k.id = kf;
    k.t = t;
    cv::resize(gray, k.thumb, cv::Size(kThumbW, kThumbH), 0, 0, cv::INTER_AREA);
    std::vector<int> kept;
    orbAt(gray, px, &k.desc, &kept);
    k.ids.reserve(kept.size());
    for (int i : kept) k.ids.push_back(ids[i]);
    db_.push_back(std::move(k));
  });
}

void GlobalReloc::post(RelocQuery q) {
  {
    std::lock_guard<std::mutex> lk(mu_);
    posted_ = true;
    done_ = false;
  }
  postJob([this, q = std::move(q)] {
    RelocResult r;
    const auto c0 = std::chrono::steady_clock::now();
    runQuery(q, &r);
    r.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();
    r.done = true;
    std::lock_guard<std::mutex> lk(mu_);
    result_ = std::move(r);
    done_ = true;
  });
}

bool GlobalReloc::busy() const {
  std::lock_guard<std::mutex> lk(mu_);
  return posted_;
}

bool GlobalReloc::ready() const {
  std::lock_guard<std::mutex> lk(mu_);
  return posted_ && done_;
}

RelocResult GlobalReloc::take() {
  std::unique_lock<std::mutex> lk(mu_);
  if (!posted_) return RelocResult();
  cv_.wait(lk, [&] { return done_; });
  posted_ = done_ = false;
  return std::move(result_);
}

size_t GlobalReloc::bytes() {
  waitIdle();
  size_t b = 0;
  for (const Kf& k : db_) b += sizeof(Kf) + k.thumb.total() + k.desc.total() + k.ids.capacity() * sizeof(int);
  return b;
}

int GlobalReloc::keyframes() {
  waitIdle();
  return (int)db_.size();
}

bool GlobalReloc::sameCorner(const RelocMap& map, int a, int b) const {
  if (map.obsStart.size() < map.X.size() + 1) return false;
  const double tol = kSameCornerPx * s_;
  for (uint32_t i = map.obsStart[a]; i < map.obsStart[a + 1]; i++) {
    const RelocMap::Ob& oa = map.obs[i];
    if (oa.kf < 0 || oa.kf >= (int)map.kfPose.size()) continue;
    cv::Point2d uv;
    if (project(K_, map.kfPose[oa.kf], map.X[b], uv) && std::hypot(uv.x - oa.x, uv.y - oa.y) <= tol) return true;
    for (uint32_t j = map.obsStart[b]; j < map.obsStart[b + 1]; j++) {
      const RelocMap::Ob& ob = map.obs[j];
      if (ob.kf == oa.kf && std::hypot(ob.x - oa.x, ob.y - oa.y) <= tol) return true;
    }
  }
  return false;
}

void GlobalReloc::buildIndex(int nkf) {
  if (idxKfs_ == nkf) return;
  idxKfs_ = nkf;
  idxBase_.assign(nkf + 1, 0);
  for (int i = 0; i < nkf; i++) idxBase_[i + 1] = idxBase_[i] + (uint32_t)db_[i].desc.rows;
  const uint32_t n = idxBase_[nkf];
  idxKf_.resize(n);
  for (int i = 0; i < nkf; i++)
    for (uint32_t e = idxBase_[i]; e < idxBase_[i + 1]; e++) idxKf_[e] = i;
  idxStart_.resize(kVoteTables);
  idxEntries_.resize(kVoteTables);
  for (int tb = 0; tb < kVoteTables; tb++) {
    std::vector<uint32_t>& start = idxStart_[tb];
    start.assign(65537, 0);
    auto key = [&](uint32_t e) {
      const uchar* d = db_[idxKf_[e]].desc.ptr<uchar>((int)(e - idxBase_[idxKf_[e]]));
      return d[2 * tb] | (d[2 * tb + 1] << 8);
    };
    for (uint32_t e = 0; e < n; e++) start[key(e) + 1]++;
    for (int k = 0; k < 65536; k++) start[k + 1] += start[k];
    std::vector<uint32_t> fill(start.begin(), start.end() - 1);
    idxEntries_[tb].resize(n);
    for (uint32_t e = 0; e < n; e++) idxEntries_[tb][fill[key(e)]++] = e;
  }
}

void GlobalReloc::releaseIndex() {
  postJob([this] {
    idxKfs_ = -1;
    std::vector<uint32_t>().swap(idxBase_);
    std::vector<int>().swap(idxKf_);
    std::vector<std::vector<uint32_t>>().swap(idxStart_);
    std::vector<std::vector<uint32_t>>().swap(idxEntries_);
    thumbs_.clear();
    thumbs_.shrink_to_fit();
    thumbFor_ = nullptr;
    thumbMapHold_.reset();
  });
}

// Matches the query descriptors (pixels qpx) against the candidate keyframes' points, then P3P
// RANSAC and a robust refinement. Returns 0 with too few matches, 1 when RANSAC fails, 2 when
// solved: *P, and *pre the inliers among *mOut at it.
int GlobalReloc::solve(const RelocMap& map, const cv::Mat& qdesc, const std::vector<cv::Point2f>& qpx,
                       const std::vector<int>& cand, std::vector<Match>* mOut, std::vector<int>* preOut, Pose* Pout,
                       int* ransacInliers) const {
  const double s = s_;
  mOut->clear();
  preOut->clear();
  *ransacInliers = 0;
  // ---- descriptor matching: best and second best over distinct map points.
  struct Ref {
    const uchar* d;
    int id;
  };
  std::vector<Ref> refs;
  for (int i : cand) {
    const Kf& k = db_[i];
    for (int j = 0; j < k.desc.rows; j++) {
      const int id = k.ids[j];
      if (id < 0 || id >= (int)map.X.size() || map.bad[id]) continue;
      refs.push_back({k.desc.ptr<uchar>(j), id});
    }
  }
  // The map holds duplicates of one surface point (a corner re-detected after its track was lost
  // becomes a new point), with near-identical descriptors, which would fail every twice-mapped
  // corner in the ratio test. The second best counts as the best's own corner (and is skipped)
  // when, in a keyframe that observes the best, it projects within kSameCornerPx of the best's
  // observed pixel, or the two are observed there within that distance. Neighbouring blind slats
  // (2.5 cm, ~11 px at 1 m) stay distinct.
  std::vector<Match> raw;
  constexpr int kTop = 6;
  for (int a = 0; a < qdesc.rows; a++) {
    const uchar* qd = qdesc.ptr<uchar>(a);
    int td[kTop], ti[kTop], nt = 0;  // the closest distinct points, ascending
    for (const Ref& f : refs) {
      const int d = hamming(qd, f.d);
      if (nt == kTop && d >= td[nt - 1]) continue;
      int k = 0;
      while (k < nt && ti[k] != f.id) k++;
      if (k < nt) {
        if (d >= td[k]) continue;
        for (; k > 0 && td[k - 1] > d; k--) {
          td[k] = td[k - 1];
          ti[k] = ti[k - 1];
        }
        td[k] = d;
        ti[k] = f.id;
        continue;
      }
      k = nt < kTop ? nt++ : kTop - 1;
      for (; k > 0 && td[k - 1] > d; k--) {
        td[k] = td[k - 1];
        ti[k] = ti[k - 1];
      }
      td[k] = d;
      ti[k] = f.id;
    }
    if (nt == 0 || td[0] > kMaxHamming) continue;
    int second = 256;
    for (int k = 1; k < nt; k++)
      if (!sameCorner(map, ti[0], ti[k])) {
        second = td[k];
        break;
      }
    if (td[0] < kRatio * second) raw.push_back({a, ti[0], td[0]});
  }
  // One query corner per map point: the closest.
  std::stable_sort(raw.begin(), raw.end(), [](const Match& a, const Match& b) { return a.d < b.d; });
  std::vector<Match>& m = *mOut;
  {
    std::vector<int> used;
    for (const Match& x : raw) {
      if (std::find(used.begin(), used.end(), x.id) != used.end()) continue;
      used.push_back(x.id);
      m.push_back(x);
    }
  }
  // At most a quarter (or 8) of the matches from one cell of a 4x4 grid: one stripe pattern cannot
  // carry the solution.
  {
    const int cap = std::max(8, (int)m.size() / 4);
    int cnt[16] = {0};
    std::vector<Match> kept;
    for (const Match& x : m) {
      const cv::Point2f p = qpx[x.q];
      const int cx = std::min(3, std::max(0, (int)(4 * p.x / size_.width)));
      const int cy = std::min(3, std::max(0, (int)(4 * p.y / size_.height)));
      if (cnt[cy * 4 + cx]++ < cap) kept.push_back(x);
    }
    m.swap(kept);
  }
  if ((int)m.size() < kMinInliers) return 0;

  // ---- P3P RANSAC, then a robust refinement on the inliers.
  std::vector<cv::Point3f> obj;
  std::vector<cv::Point2f> img;
  for (const Match& x : m) {
    const cv::Vec3d& X = map.X[x.id];
    obj.emplace_back((float)X[0], (float)X[1], (float)X[2]);
    img.push_back(qpx[x.q]);
  }
  cv::Mat rvec, tvec;
  std::vector<int> inl;
  bool ok = false;
  try {
    ok = cv::solvePnPRansac(obj, img, cv::Mat(K_.K()), cv::noArray(), rvec, tvec, false, 500, (float)(kRansacPx * s), 0.999,
                            inl, cv::SOLVEPNP_AP3P);
  } catch (const cv::Exception&) {
    ok = false;
  }
  *ransacInliers = (int)inl.size();
  if (!ok || (int)inl.size() < kMinInliers) return 1;
  Pose& P = *Pout;
  {
    cv::Mat R;
    cv::Rodrigues(rvec, R);
    R.convertTo(R, CV_64F);
    tvec.convertTo(tvec, CV_64F);
    P.R = cv::Matx33d(R.ptr<double>());
    P.t = cv::Vec3d(tvec.ptr<double>());
  }
  std::vector<cv::Vec3d> Xi;
  std::vector<cv::Point2f> ui;
  for (int k : inl) {
    Xi.push_back(map.X[m[k].id]);
    ui.push_back(qpx[m[k].q]);
  }
  P = refinePose(K_, P, Xi, ui, kHuberPx * s);
  // Inliers at the refined pose, among all matches.
  std::vector<int>& pre = *preOut;  // indices into m
  for (size_t k = 0; k < m.size(); k++)
    if (reprojErr(K_, P, map.X[m[k].id], qpx[m[k].q]) <= kRansacPx * s) pre.push_back((int)k);
  if (pre.size() >= 6) {
    Xi.clear();
    ui.clear();
    for (int k : pre) {
      Xi.push_back(map.X[m[k].id]);
      ui.push_back(qpx[m[k].q]);
    }
    P = refinePose(K_, P, Xi, ui, kHuberPx * s);
    pre.clear();
    for (size_t k = 0; k < m.size(); k++)
      if (reprojErr(K_, P, map.X[m[k].id], qpx[m[k].q]) <= kRansacPx * s) pre.push_back((int)k);
  }
  return 2;
}

void GlobalReloc::runQuery(const RelocQuery& q, RelocResult* r) {
  r->frame = q.frame;
  r->t = q.t;
  r->why = "no map";
  if (!q.map || q.gray.empty()) return;
  const RelocMap& map = *q.map;
  const double s = s_;
  // Keyframes a query may use: not newer than q.excludeAfter (shadow mode) and, for diagnosis,
  // inside SFM_RELOC_KFWIN="t0:t1" (keyframe times, s).
  static const std::pair<double, double> win = [] {
    double a = -1e300, b = 1e300;
    if (const char* e = std::getenv("SFM_RELOC_KFWIN")) std::sscanf(e, "%lf:%lf", &a, &b);
    return std::make_pair(a, b);
  }();
  auto usable = [&](int i) { return db_[i].t <= q.excludeAfter && db_[i].t >= win.first && db_[i].t <= win.second; };

  // ---- corners and descriptors: the map's detector on the frame and on a half-size copy.
  std::vector<cv::Point2f> qpx;  // full-resolution pixel of each query descriptor
  cv::Mat qdesc;
  {
    const int bd = (int)std::lround(12 * s);
    cv::Mat mask(size_, CV_8U, cv::Scalar(0));
    mask(cv::Rect(bd, bd, size_.width - 2 * bd, size_.height - 2 * bd)).setTo(255);
    if (!valid_.empty()) mask &= valid_;
    const double minDist = cfg_.minFeatureDistance * s;
    std::vector<cv::Point2f> c0;
    cv::goodFeaturesToTrack(q.gray, c0, cfg_.maxTracks, 0.005, minDist, mask, 3);
    cv::Mat d0;
    std::vector<int> k0;
    orbAt(q.gray, c0, &d0, &k0);
    for (int i : k0) qpx.push_back(c0[i]);
    cv::Mat half, maskHalf;
    cv::pyrDown(q.gray, half);
    cv::resize(mask, maskHalf, half.size(), 0, 0, cv::INTER_NEAREST);
    std::vector<cv::Point2f> c1;
    cv::goodFeaturesToTrack(half, c1, cfg_.maxTracks / 2, 0.005, 0.5 * minDist, maskHalf, 3);
    cv::Mat d1;
    std::vector<int> k1;
    orbAt(half, c1, &d1, &k1);
    for (int i : k1) qpx.push_back(cv::Point2f(2 * c1[i].x + 0.5f, 2 * c1[i].y + 0.5f));
    if (!d0.empty() && !d1.empty()) cv::vconcat(d0, d1, qdesc);
    else qdesc = d0.empty() ? d1 : d0;
  }
  r->corners = (int)qpx.size();
  r->why = "few corners";
  if (r->corners < kMinInliers) return;

  // ---- rank keyframes by upright thumbnail correlation.
  const int nkf = (int)std::min(db_.size(), map.kfPose.size());
  static const bool noCache = std::getenv("SFM_RELOC_NOCACHE") != nullptr;  // diagnosis
  if (noCache || thumbFor_ != q.map.get() || (int)thumbs_.size() > nkf) {
    thumbs_.clear();
    thumbFor_ = q.map.get();
    thumbMapHold_ = q.map;
  }
  for (int i = (int)thumbs_.size(); i < nkf; i++) {
    const int id = db_[i].id;
    const cv::Vec3d upKf = id < (int)map.kfPose.size() ? map.kfPose[id].R * map.up : cv::Vec3d(0, -1, 0);
    thumbs_.push_back(nccVector(db_[i].thumb, upKf));
  }
  cv::Mat qthumb;
  cv::resize(q.gray, qthumb, cv::Size(kThumbW, kThumbH), 0, 0, cv::INTER_AREA);
  const std::vector<float> qv = nccVector(qthumb, q.upCam);
  std::vector<std::pair<float, int>> score;  // (ncc, db index)
  for (int i = 0; i < nkf; i++) {
    if (!usable(i) || db_[i].desc.empty()) continue;
    const std::vector<float>& v = thumbs_[i];
    if (v.size() != qv.size()) continue;
    float d = 0;
    for (size_t j = 0; j < v.size(); j++) d += v[j] * qv[j];
    score.push_back({d, i});
  }
  r->why = "no keyframes";
  if (score.empty()) return;
  std::stable_sort(score.begin(), score.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  // Descriptor votes: every keyframe holding a descriptor within kMaxHamming of a query
  // descriptor that shares one of its 16-bit chunks (multi-index hashing; a true match at the
  // usual 20-40 bits shares one of kVoteTables chunks about half the time, a random descriptor
  // almost never) gets one vote per query descriptor. On the room recording the thumbnails
  // ranked the right keyframes 50th to 400th; the votes do not depend on the view's framing.
  buildIndex(nkf);
  std::vector<int> votes(nkf, 0), stampKf(nkf, -1);
  for (int a = 0; a < qdesc.rows; a++) {
    const uchar* qd = qdesc.ptr<uchar>(a);
    for (int tb = 0; tb < kVoteTables; tb++) {
      const int key = qd[2 * tb] | (qd[2 * tb + 1] << 8);
      const uint32_t* e0 = idxEntries_[tb].data() + idxStart_[tb][key];
      const uint32_t* e1 = idxEntries_[tb].data() + idxStart_[tb][key + 1];
      for (const uint32_t* e = e0; e < e1; e++) {
        const int i = idxKf_[*e];
        if (stampKf[i] == a) continue;
        if (hamming(qd, db_[i].desc.ptr<uchar>((int)(*e - idxBase_[i]))) > kMaxHamming) continue;
        stampKf[i] = a;
        votes[i]++;
      }
    }
  }
  std::vector<std::pair<int, int>> byVote;  // (votes, db index)
  for (int i = 0; i < nkf; i++)
    if (usable(i) && !db_[i].desc.empty() && votes[i] > 0) byVote.push_back({votes[i], i});
  std::stable_sort(byVote.begin(), byVote.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  std::vector<int> cand;  // db indices: the top keyframes by votes and by thumbnail, and their neighbours
  std::vector<char> inCand(nkf, 0);
  auto addCand = [&](int i) {
    for (int j : {i, i - 1, i + 1})
      if (j >= 0 && j < nkf && !inCand[j] && usable(j) && !db_[j].desc.empty()) {
        inCand[j] = 1;
        cand.push_back(j);
      }
  };
  for (int k = 0; k < (int)byVote.size() && k < kTopKfs; k++) {
    r->topKfs.push_back(db_[byVote[k].second].id);
    r->topVotes.push_back(byVote[k].first);
    addCand(byVote[k].second);
  }
  for (int k = 0; k < (int)score.size() && k < kTopThumbKfs; k++) addCand(score[k].second);
  static const bool dbgSums = std::getenv("SFM_RELOC_DEBUG") != nullptr;
  if (dbgSums) {
    char tb[320];
    double hk = 0, hx = 0, ht = 0;  // diagnosis: checksums of the map's keyframe poses and points, the thumbnails
    for (const Pose& P : map.kfPose) hk += P.t[0] + 2 * P.t[1] + 3 * P.t[2] + P.R(0, 1) + P.R(1, 2);
    for (size_t i = 0; i < map.X.size(); i++) hx += map.X[i][0] + 2 * map.X[i][1] + 3 * map.X[i][2] + (map.bad[i] ? 7 : 0);
    for (int i = 0; i < nkf; i++) ht += cv::sum(db_[i].thumb)[0] + cv::sum(db_[i].desc)[0];
    int n = std::snprintf(tb, sizeof tb, "nkf %d/%zu/%zu up %.3f %.3f %.3f h %.9g %.9g %.9g mapup %.6f %.6f %.6f:", nkf,
                          db_.size(), map.kfPose.size(), q.upCam[0], q.upCam[1], q.upCam[2], hk, hx, ht, map.up[0], map.up[1],
                          map.up[2]);
    for (int k = 0; k < (int)score.size() && k < 3 && n < (int)sizeof tb - 20; k++)
      n += std::snprintf(tb + n, sizeof tb - n, " %d:%.4f", db_[score[k].second].id, score[k].first);
    r->thumbTop = tb;
  }
  r->candidates = (int)cand.size();
  static const bool oracle = std::getenv("SFM_RELOC_ORACLE") != nullptr;
  if (oracle) {
    // Diagnosis: ratio-test matches against each keyframe alone, and that keyframe's thumbnail
    // rank, for the best few.
    std::vector<int> rankOf(nkf, -1);
    for (int k = 0; k < (int)score.size(); k++) rankOf[score[k].second] = k;
    std::vector<std::pair<int, int>> per;  // (matches, db index)
    for (int i = 0; i < nkf; i++) {
      const Kf& k = db_[i];
      if (k.desc.empty() || !usable(i)) continue;
      int c = 0;
      for (int a = 0; a < qdesc.rows; a++) {
        int b1 = 256, b2 = 256;
        for (int j = 0; j < k.desc.rows; j++) {
          const int d = hamming(qdesc.ptr<uchar>(a), k.desc.ptr<uchar>(j));
          if (d < b1) {
            b2 = b1;
            b1 = d;
          } else if (d < b2) {
            b2 = d;
          }
        }
        c += b1 <= kMaxHamming && b1 < kRatio * b2;
      }
      per.push_back({c, i});
    }
    std::stable_sort(per.begin(), per.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    std::printf("greloc oracle frame %d:", q.frame);
    for (size_t k = 0; k < per.size() && k < 6; k++)
      std::printf(" kf %d (t %.1f) %d matches, ncc rank %d, votes %d;", db_[per[k].second].id, db_[per[k].second].t,
                  per[k].first, rankOf[per[k].second], votes[per[k].second]);
    std::printf(" | by votes:");
    for (size_t k = 0; k < byVote.size() && k < 6; k++) std::printf(" %d:%d", db_[byVote[k].second].id, byVote[k].first);
    std::printf("\n");
  }

  // ---- descriptor matching, P3P RANSAC and a robust refinement (solve).
  std::vector<Match> m;
  std::vector<int> pre;  // indices into m: the inliers at P
  Pose P;
  const int st = solve(map, qdesc, qpx, cand, &m, &pre, &P, &r->ransacInliers);
  r->matches = (int)m.size();
  r->why = "few matches";
  if (st == 0) return;
  r->why = "ransac";
  if (st == 1) return;
  r->P = P;
  r->inliers = (int)pre.size();
  r->inlierRatio = (double)pre.size() / std::max<size_t>(1, m.size());
  std::vector<cv::Vec3d> Xi;
  std::vector<cv::Point2f> ui;

  // ---- single-attempt checks, on the pre-search inliers.
  {
    int quad[4] = {0, 0, 0, 0};
    std::vector<cv::Point2f> hp;
    for (int k : pre) {
      const cv::Point2f p = qpx[m[k].q];
      quad[(p.x >= 0.5f * size_.width) + 2 * (p.y >= 0.5f * size_.height)]++;
      hp.push_back(p);
    }
    const int minQ = std::max(3, (int)(0.05 * pre.size()));
    for (int qd : quad) r->quadrants += qd >= minQ;
    if (hp.size() >= 3) {
      std::vector<cv::Point2f> hull;
      cv::convexHull(hp, hull);
      r->hullPct = 100 * cv::contourArea(hull) / ((double)size_.width * size_.height);
    }
  }
  {
    const cv::Vec3d upPred = P.R * map.up;
    const double c = upPred.dot(q.upCam) / std::max(1e-12, cv::norm(upPred) * cv::norm(q.upCam));
    r->gravityDeg = std::acos(std::min(1.0, std::max(-1.0, c))) * 180 / CV_PI;
  }
  {
    // Camera centre inside the keyframe centres' box grown by 1 m; median inlier depth within
    // x0.5 to x2 of the candidate keyframes' median depths.
    cv::Vec3d lo(1e300, 1e300, 1e300), hi(-1e300, -1e300, -1e300);
    for (int i = 0; i < nkf; i++) {
      if (!usable(i)) continue;
      const cv::Vec3d C = map.kfPose[db_[i].id].center();
      for (int a = 0; a < 3; a++) {
        lo[a] = std::min(lo[a], C[a]);
        hi[a] = std::max(hi[a], C[a]);
      }
    }
    const cv::Vec3d C = P.center();
    bool inBox = true;
    for (int a = 0; a < 3; a++) inBox = inBox && C[a] >= lo[a] - 1 && C[a] <= hi[a] + 1;
    double zlo = 1e300, zhi = 0;
    for (int i : cand) {
      const Kf& k = db_[i];
      const Pose& Pk = map.kfPose[k.id];
      std::vector<double> z;
      for (int id : k.ids)
        if (id >= 0 && id < (int)map.X.size() && !map.bad[id]) z.push_back(Pk.apply(map.X[id])[2]);
      if (z.size() < 5) continue;
      std::nth_element(z.begin(), z.begin() + z.size() / 2, z.end());
      zlo = std::min(zlo, z[z.size() / 2]);
      zhi = std::max(zhi, z[z.size() / 2]);
    }
    std::vector<double> z;
    for (int k : pre) z.push_back(P.apply(map.X[m[k].id])[2]);
    bool depthOk = false;
    if (!z.empty() && zhi > 0) {
      std::nth_element(z.begin(), z.begin() + z.size() / 2, z.end());
      const double zm = z[z.size() / 2];
      depthOk = zm >= 0.5 * zlo && zm <= 2 * zhi;
    }
    r->plausible = inBox && depthOk;
  }
  // Keyframes holding the most inliers.
  std::vector<std::pair<int, int>> held;  // (inliers held, db index)
  {
    for (int i : cand) {
      const Kf& k = db_[i];
      int c = 0;
      for (int kk : pre)
        if (std::find(k.ids.begin(), k.ids.end(), m[kk].id) != k.ids.end()) c++;
      held.push_back({c, i});
    }
    std::stable_sort(held.begin(), held.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (size_t i = 0; i < held.size() && i < 3; i++)
      if (held[i].first > 0) {
        r->voteKfs.push_back(db_[held[i].second].id);
        r->voteKfDesc.push_back(votes[held[i].second]);
        r->voteKfT.push_back(db_[held[i].second].t);
      }
  }
  r->why = "inliers";
  if (r->inliers < kMinInliers) return;

  // ---- projection search over the candidate keyframes' points: more matches for tracking, and
  // the negative evidence below. It runs on every solution with enough inliers, before the other
  // checks, so that rejected solutions (a twin's) are measured too.
  r->searched = true;
  std::vector<std::pair<int, const uchar*>> pd;  // (point id, descriptor), sorted by id
  for (int i : cand) {
    const Kf& k = db_[i];
    for (int j = 0; j < k.desc.rows; j++) {
      const int id = k.ids[j];
      if (id >= 0 && id < (int)map.X.size() && !map.bad[id]) pd.push_back({id, k.desc.ptr<uchar>(j)});
    }
  }
  std::stable_sort(pd.begin(), pd.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
  const int cell = (int)std::lround(16 * s);
  const int gw = size_.width / cell + 1, gh = size_.height / cell + 1;
  std::vector<std::vector<int>> grid((size_t)gw * gh);
  for (int a = 0; a < (int)qpx.size(); a++)
    grid[(size_t)std::min(gh - 1, (int)(qpx[a].y / cell)) * gw + std::min(gw - 1, (int)(qpx[a].x / cell))].push_back(a);
  std::vector<int> pointOfQ(qpx.size(), -1), distOfQ(qpx.size(), 999);
  // Pre-search inliers first.
  for (int k : pre) {
    pointOfQ[m[k].q] = m[k].id;
    distOfQ[m[k].q] = -1;  // never displaced
  }
  const double rad = kGuidedRadiusPx * s;
  for (size_t a = 0; a < pd.size();) {
    size_t b = a;
    while (b < pd.size() && pd[b].first == pd[a].first) b++;
    const int id = pd[a].first;
    bool already = false;
    for (int k : pre) already = already || m[k].id == id;
    cv::Point2d uv;
    if (!already && project(K_, P, map.X[id], uv) && uv.x >= 0 && uv.y >= 0 && uv.x < size_.width && uv.y < size_.height) {
      int best = 256, second = 256, bq = -1;
      const int x0 = std::max(0, (int)((uv.x - rad) / cell)), x1 = std::min(gw - 1, (int)((uv.x + rad) / cell));
      const int y0 = std::max(0, (int)((uv.y - rad) / cell)), y1 = std::min(gh - 1, (int)((uv.y + rad) / cell));
      for (int gy = y0; gy <= y1; gy++)
        for (int gx = x0; gx <= x1; gx++)
          for (int qa : grid[(size_t)gy * gw + gx]) {
            if (std::hypot(qpx[qa].x - uv.x, qpx[qa].y - uv.y) > rad) continue;
            int d = 256;
            for (size_t c = a; c < b; c++) d = std::min(d, hamming(qdesc.ptr<uchar>(qa), pd[c].second));
            if (d < best) {
              second = best;
              best = d;
              bq = qa;
            } else if (d < second) {
              second = d;
            }
          }
      if (bq >= 0 && best <= kMaxHamming && best < kGuidedRatio * second && best < distOfQ[bq]) {
        pointOfQ[bq] = id;
        distOfQ[bq] = best;
      }
    }
    a = b;
  }
  Xi.clear();
  ui.clear();
  std::vector<int> fq;
  for (int a = 0; a < (int)qpx.size(); a++)
    if (pointOfQ[a] >= 0) {
      Xi.push_back(map.X[pointOfQ[a]]);
      ui.push_back(qpx[a]);
      fq.push_back(a);
    }
  const Pose P2 = refinePose(K_, P, Xi, ui, kHuberPx * s);
  r->searchMoveCm = 100 * cv::norm(P2.center() - P.center());
  r->searchMoveDeg = rotAngleDeg(P2.R * P.R.t());
  for (size_t i = 0; i < fq.size(); i++)
    if (reprojErr(K_, P2, Xi[i], ui[i]) <= kTrackPx * s) {
      r->ids.push_back(pointOfQ[fq[i]]);
      r->px.push_back(ui[i]);
    }
  r->guided = (int)r->ids.size();

  // ---- negative evidence (S2.5 review M1a). A twin (a repeated object somewhere else) agrees
  // with the map only where it repeats; the rest of what the keyframes that hold the inliers saw
  // should be in view at this pose too, and found by the search. Per image quadrant, the points
  // those keyframes predict visible (in front, inside the searched part of the image, depth within
  // the keyframes' own range) and how many were found (a pre-search inlier counts as found);
  // negativeEvidence judges them.
  {
    std::vector<int> hk;  // db indices of the keyframes holding the most inliers
    for (size_t i = 0; i < held.size() && i < 3; i++)
      if (held[i].first > 0) hk.push_back(held[i].second);
    std::vector<double> z;
    for (int i : hk) {
      const Pose& Pk = map.kfPose[db_[i].id];
      for (int id : db_[i].ids)
        if (id >= 0 && id < (int)map.X.size() && !map.bad[id]) {
          const double zz = Pk.apply(map.X[id])[2];
          if (zz > 0) z.push_back(zz);
        }
    }
    if (z.size() >= 10) {
      std::sort(z.begin(), z.end());
      const double zlo = 0.8 * z[z.size() / 20], zhi = 1.25 * z[z.size() - 1 - z.size() / 20];
      std::vector<char> found(map.X.size(), 0), seen(map.X.size(), 0), inl(map.X.size(), 0);
      for (int id : r->ids) found[id] = 1;
      for (int k : pre) found[m[k].id] = inl[m[k].id] = 1;
      const double bd = 12 * s;
      for (int i : hk)
        for (int id : db_[i].ids) {
          if (id < 0 || id >= (int)map.X.size() || map.bad[id] || seen[id]) continue;
          seen[id] = 1;
          const cv::Vec3d Xc = P.apply(map.X[id]);
          if (Xc[2] < zlo || Xc[2] > zhi) continue;
          cv::Point2d uv;
          if (!project(K_, P, map.X[id], uv) || uv.x < bd || uv.y < bd || uv.x >= size_.width - bd || uv.y >= size_.height - bd)
            continue;
          if (!valid_.empty() && !valid_.at<uchar>((int)uv.y, (int)uv.x)) continue;
          const int qd = (uv.x >= 0.5 * size_.width) + 2 * (uv.y >= 0.5 * size_.height);
          r->negN[qd]++;
          r->negFound[qd] += found[id];
          if (!inl[id]) {  // the same without the points that solved the pose
            r->negNx[qd]++;
            r->negFoundX[qd] += found[id];
          }
        }
      for (int qd = 0; qd < 4; qd++)
        if (r->negN[qd] >= kNegMinPredicted) {
          r->negQuads++;
          const double sh = (double)r->negFound[qd] / r->negN[qd];
          r->negMin = r->negMin < 0 ? sh : std::min(r->negMin, sh);
        }
      for (int qd = 0; qd < 4; qd++)
        if (r->negNx[qd] >= kNegMinPredicted) {
          const double sh = (double)r->negFoundX[qd] / r->negNx[qd];
          r->negMinX = r->negMinX < 0 ? sh : std::min(r->negMinX, sh);
        }
      r->neg = negativeEvidence(r->negN, r->negFound);
      r->negX = negativeEvidence(r->negNx, r->negFoundX);
    }
  }

  if (r->inlierRatio < kMinInlierRatio) r->why = "inlier ratio";
  else if (r->quadrants < kMinQuadrants) r->why = "quadrants";
  else if (r->hullPct < kMinHullPct) r->why = "hull";
  else if (r->gravityDeg > kMaxGravityDeg) r->why = "gravity";
  else if (!r->plausible) r->why = "implausible";
  else if (r->neg.available && r->neg.log10P < kNegMaxLog10P && !noNegativeEvidence()) r->why = "negative evidence";
  else if (r->searchMoveCm > kMaxSearchMoveCm || r->searchMoveDeg > kMaxSearchMoveDeg) r->why = "search moved the pose";
  else r->why = "";
  if (!r->why.empty()) return;
  r->why = "pass";
  r->pass = true;
}

// ---------------------------------------------------------------------------- RelocDriver

// ---------------------------------------------------------------------------- LossGuard

bool noNegativeEvidence() {
  static const bool off = std::getenv("SFM_RELOC_NO_NEG") != nullptr;
  return off;
}

namespace {
// log10 P(X <= k), X ~ Binomial(n, p).
double log10BinomLowerTail(int k, int n, double p) {
  if (k >= n || p <= 0) return 0;
  if (p >= 1) return -300;
  std::vector<double> t(k + 1);
  double m = -1e300;
  const double ln = std::lgamma(n + 1.0), lp = std::log(p), lq = std::log1p(-p);
  for (int i = 0; i <= k; i++) {
    t[i] = ln - std::lgamma(i + 1.0) - std::lgamma(n - i + 1.0) + i * lp + (n - i) * lq;
    m = std::max(m, t[i]);
  }
  double sum = 0;
  for (double x : t) sum += std::exp(x - m);
  return std::max(-300.0, (m + std::log(sum)) / std::log(10.0));
}
}  // namespace

NegVerdict negativeEvidence(const int n[4], const int f[4]) {
  NegVerdict v;
  int N = 0, F = 0;
  for (int q = 0; q < 4; q++)
    if (n[q] >= kNegMinPredicted) {
      N += n[q];
      F += f[q];
    }
  for (int q = 0; q < 4; q++) {
    if (n[q] < kNegMinPredicted) continue;
    const int No = N - n[q], Fo = F - f[q];
    if (No <= 0) continue;
    const double p = (double)Fo / No;
    if (n[q] * p < kNegMinExpected) continue;
    const double l = log10BinomLowerTail(f[q], n[q], p);
    v.verdicts++;
    if (v.quad < 0 || l < v.log10P) {
      v.log10P = l;
      v.quad = q;
    }
  }
  v.available = v.verdicts > 0;
  return v;
}

std::string describe(const NegVerdict& v) {
  if (!v.available) return "unavailable";
  char b[64];
  std::snprintf(b, sizeof b, "log10 P %.1f in quadrant %d of %d judged", v.log10P, v.quad, v.verdicts);
  return b;
}

double LossGuard::sigmaDeg(double dt, double turned, double sbg) const {
  const double r0 = kRot0Deg * CV_PI / 180;
  const double v = r0 * r0 + sbg * sbg * dt * dt + gn_ * gn_ * dt + gw_ * gw_ * dt * dt * dt / 3 +
                   kScaleFactor * kScaleFactor * turned * turned;
  return std::sqrt(v) * 180 / CV_PI;
}

// The bias residual from the tracked frames over [ta, tb]: the first one at or after ta and the
// last one at or before tb, if they span at least kBiasMinSpanS. 0 when not measurable.
double LossGuard::measureBias(double ta, double tb, double* span) const {
  *span = 0;
  const std::pair<double, cv::Matx33d>* a = nullptr;
  const std::pair<double, cv::Matx33d>* b = nullptr;
  for (const auto& h : hist_) {
    if (!a && h.first >= ta - 1e-6) a = &h;
    if (h.first <= tb + 1e-6) b = &h;
  }
  if (!a || !b || b->first - a->first < kBiasMinSpanS) return 0;
  cv::Matx33d Rg;
  if (!vio_->cameraRotation(a->first, b->first, &Rg)) return 0;
  *span = b->first - a->first;
  const double ang = rotAngleDeg((b->second * a->second.t()) * Rg.t()) * CV_PI / 180;
  return std::max(kBiasFloor, ang / *span);
}

void LossGuard::beginLoss(double t) {
  static const bool useB = [] {
    const char* e = std::getenv("SFM_RELOC_SBG");
    return e && e[0] == 'B';
  }();
  useB_ = useB;
  inLoss_ = true;
  valid_ = true;
  prop_.clear();
  prop_.push_back({t0_, R0_, 0});
  haveHealthy0_ = false;
  healthyAgeS_ = tHealthy_ >= 0 ? t0_ - tHealthy_ : -1;
  if (tHealthy_ >= 0 && t0_ - tHealthy_ < kBiasSpanS) {
    cv::Matx33d Rg;
    if (tHealthy_ >= t0_ - 1e-9) {
      R0healthy_ = Rhealthy_;
      haveHealthy0_ = true;
    } else if (vio_->cameraRotation(tHealthy_, t0_, &Rg)) {
      R0healthy_ = Rg * Rhealthy_;
      haveHealthy0_ = true;
    }
  }
  // Diagnosis (the reference itself may be failing at a loss): the attitude at t0 carried by the
  // gyro from the last tracked frame at least kEarlyRefS before it.
  haveEarly_ = false;
  for (auto it = hist_.rbegin(); it != hist_.rend(); ++it)
    if (it->first <= t0_ - kEarlyRefS + 1e-6) {
      cv::Matx33d Rg;
      if (vio_->cameraRotation(it->first, t0_, &Rg)) {
        R0early_ = Rg * it->second;
        haveEarly_ = true;
      }
      break;
    }
  double spanA = 0, spanB = 0;
  sbgA_ = measureBias(t0_ - kBiasSpanS, t0_, &spanA);
  sbgB_ = measureBias(t0_ - kBiasSpanS - 1, t0_ - 1, &spanB);
  // Not measurable (under kBiasMinSpanS of tracked history), or the bias not yet estimated (the
  // gyro still at zero bias, before the first image-vs-gyro fit): the honest figure is the prior
  // on the bias itself, the one the VI initialisation uses (ViInitOptions::gyroBiasPriorSigma).
  const double prior = ViInitOptions().gyroBiasPriorSigma;
  const bool unestimated = vio_->gyroBias() == cv::Vec3d(0, 0, 0);
  const char* srcA = spanA <= 0 ? "prior, span" : unestimated ? "prior (bias unestimated), span" : "over";
  const char* srcB = spanB <= 0 ? "prior, span" : unestimated ? "prior (bias unestimated), span" : "over";
  if (spanA <= 0 || unestimated) sbgA_ = std::max(sbgA_, prior);
  if (spanB <= 0 || unestimated) sbgB_ = std::max(sbgB_, prior);
  // Horizons with no turning (the rotation term only shortens them).
  auto horizon = [&](double sbg) {
    double h = 0;
    while (h < 600 && kRotSigmas * sigmaDeg(h + 0.1, 0, sbg) < kRotMaxDeg) h += 0.1;
    return h;
  };
  std::fprintf(stderr,
               "loss guard: loss from t %.3f (first untracked frame t %.3f): s_bg A %.5f rad/s (%s %.1f s), B %.5f rad/s "
               "(%s %.1f s); rotation check horizon A %.0f s, B %.0f s, using %s\n",
               t0_, t, sbgA_, srcA, spanA, sbgB_, srcB, spanB,
               horizon(sbgA_), horizon(sbgB_), useB_ ? "B" : "A");
  static const bool dbg = std::getenv("SFM_RELOC_DEBUG") != nullptr;
  if (dbg) {
    // Where the disagreement sits: tracked vs gyro rotation over 1 s windows back from the loss.
    const cv::Vec3d bg = vio_->gyroBias();
    std::string w;
    for (int k = 0; k < 12; k++) {
      const std::pair<double, cv::Matx33d>* a = nullptr;
      const std::pair<double, cv::Matx33d>* b = nullptr;
      for (const auto& h : hist_) {
        if (!a && h.first >= t0_ - k - 1 - 1e-6) a = &h;
        if (h.first <= t0_ - k + 1e-6) b = &h;
      }
      cv::Matx33d Rg;
      char c[64];
      if (!a || !b || b->first - a->first < 0.5 || !vio_->cameraRotation(a->first, b->first, &Rg)) {
        std::snprintf(c, sizeof c, " -");
      } else {
        std::snprintf(c, sizeof c, " %.2f/%.2f/%.2f", rotAngleDeg(b->second * a->second.t()), rotAngleDeg(Rg),
                      rotAngleDeg((b->second * a->second.t()) * Rg.t()));
      }
      w += c;
    }
    std::fprintf(stderr,
                 "loss guard detail: vio %s, gyro bias (%.4f %.4f %.4f) rad/s, tracked history from t %.3f; per 1 s back "
                 "from the loss, visual/gyro/residual deg:%s\n",
                 vio_->metric() ? "Metric" : "Aligning", bg[0], bg[1], bg[2], hist_.empty() ? -1.0 : hist_.front().first,
                 w.c_str());
  }
}

bool LossGuard::attitudeAt(double t, Carried* c, const char** why) {
  *why = "";
  if (prop_.empty()) {
    *why = "no reference";
    return false;
  }
  if (t <= prop_.back().t + 1e-6) {
    for (auto it = prop_.rbegin(); it != prop_.rend(); ++it)
      if (std::abs(it->t - t) < 1e-6) {
        *c = *it;
        return true;
      }
    *why = "not carried";
    return false;
  }
  if (!valid_) {
    *why = "gyro gap";
    return false;
  }
  cv::Matx33d Rg;
  if (!vio_->cameraRotation(prop_.back().t, t, &Rg)) {
    // Samples not arrived yet are retried next frame; a gap ends the carried attitude.
    if (t - prop_.back().t > kGapS) valid_ = false;
    *why = valid_ ? "gyro behind" : "gyro gap";
    return false;
  }
  prop_.push_back({t, Rg * prop_.back().R, prop_.back().turned + rotAngleDeg(Rg) * CV_PI / 180});
  *c = prop_.back();
  return true;
}

void LossGuard::transformWorld(const cv::Matx33d& R) {
  const cv::Matx33d Rt = R.t();
  for (auto& h : hist_) h.second = h.second * Rt;
  for (Carried& c : prop_) c.R = c.R * Rt;
  R0_ = R0_ * Rt;
  R0early_ = R0early_ * Rt;
  Rhealthy_ = Rhealthy_ * Rt;
  R0healthy_ = R0healthy_ * Rt;
}

void LossGuard::endFrame(double t, bool tracking, const Pose& pose, bool healthy) {
  static const bool off = std::getenv("SFM_RELOC_NO_DR") != nullptr;  // diagnosis
  off_ = off;
  if (!vio_ || t < 0) return;
  if (tracking) {
    haveRef_ = true;
    inLoss_ = false;
    t0_ = t;
    R0_ = pose.R;
    if (healthy) {
      tHealthy_ = t;
      Rhealthy_ = pose.R;
    }
    hist_.emplace_back(t, pose.R);
    while (!hist_.empty() && hist_.front().first < t - kBiasSpanS - 3) hist_.pop_front();
    prop_.clear();
    return;
  }
  if (!haveRef_) return;
  if (!inLoss_) beginLoss(t);
  Carried c;
  const char* why;
  attitudeAt(t, &c, &why);
}

LossGuard::Verdict LossGuard::check(double t, const Pose& P) {
  Verdict v;
  if (!vio_ || !haveRef_ || off_) {
    v.rotState = off_ ? "off" : !vio_ ? "no imu" : "no reference";
    return v;
  }
  if (!inLoss_) beginLoss(t);
  v.lossS = t - t0_;
  if (v.lossS < kPosWindowS && vio_->metric()) {
    Pose Pp;
    double sig = 0;
    if (!vio_->predict(t, &Pp, &sig)) {
      v.ok = false;
      v.why = "no prediction";
    } else {
      v.posCm = 100 * cv::norm(P.center() - Pp.center());
      v.posSigCm = 100 * sig;
      if (v.posCm > kPosSigmas * v.posSigCm) {
        v.ok = false;
        v.why = "position vs dead reckoning";
      }
    }
  }
  Carried c;
  const char* why = "";
  if (!attitudeAt(t, &c, &why)) {
    v.rotState = why;
  } else {
    const double dt = t - t0_;
    const double sd = sigmaDeg(dt, c.turned, useB_ ? sbgB_ : sbgA_);
    v.turnedDeg = c.turned * 180 / CV_PI;
    v.rotDeg = rotAngleDeg(P.R * c.R.t());
    if (haveEarly_) v.rotEarlyDeg = rotAngleDeg(P.R * (c.R * R0_.t() * R0early_).t());
    if (haveHealthy0_) {
      v.rotHealthyDeg = rotAngleDeg(P.R * (c.R * R0_.t() * R0healthy_).t());
      v.healthyAgeS = healthyAgeS_;
    }
    v.rotSigDeg = sd;
    v.rotSigAltDeg = sigmaDeg(dt, c.turned, useB_ ? sbgA_ : sbgB_);
    if (kRotSigmas * sd >= kRotMaxDeg) {
      v.rotState = "horizon";
    } else if (v.ok && v.rotDeg > std::max(kRotMinDeg, kRotSigmas * sd)) {
      v.ok = false;
      v.why = "rotation vs gyro";
    }
  }
  return v;
}

std::string LossGuard::describe(const Verdict& v) const {
  char b[400];
  int n = std::snprintf(b, sizeof b, "dead reckoning: loss %.2f s", v.lossS);
  if (v.posCm >= 0) n += std::snprintf(b + n, sizeof b - n, ", position %.1f cm (sigma %.1f)", v.posCm, v.posSigCm);
  if (v.rotDeg >= 0)
    std::snprintf(b + n, sizeof b - n,
                  ", rotation %.2f deg (sigma %.2f %s, %.2f %s; turned %.0f deg; from 1 s earlier %.2f deg; from the last healthy "
                  "frame, %.2f s earlier, %.2f deg)%s",
                  v.rotDeg, v.rotSigDeg, useB_ ? "B" : "A", v.rotSigAltDeg, useB_ ? "A" : "B", v.turnedDeg, v.rotEarlyDeg,
                  v.healthyAgeS, v.rotHealthyDeg, v.rotState[0] ? " unchecked (horizon)" : "");
  else
    std::snprintf(b + n, sizeof b - n, ", rotation unchecked (%s)", v.rotState);
  return b;
}

RelocDriver::RelocDriver(const Intrinsics& K, cv::Size size, const Config& cfg, const cv::Mat& valid, Vio* vio)
    : q_(K, size, cfg, valid), vio_(vio) {
  wait_ = cfg.relocWait;
  debug_ = std::getenv("SFM_RELOC_DEBUG") != nullptr;
  shadow_ = std::getenv("SFM_RELOC_SHADOW") != nullptr;
}

RelocDriver::~RelocDriver() {
  if (q_.busy()) q_.take();
  const int nkf = q_.keyframes();
  const size_t b = q_.bytes();
  if (debug_ || shadow_ || nAttempts_ > 0)
    std::fprintf(stderr,
                 "global reloc: %d attempts (%d passed single checks), %d accepted, probation %d passed %d failed; "
                 "query %.1f ms mean %.1f max; database %d kf, %.1f kB/kf\n",
                 nAttempts_, nPass_, nAccepted_, nProbationPassed_, nProbationFailed_, nAttempts_ ? msSum_ / nAttempts_ : 0.0,
                 msMax_, nkf, nkf ? b / 1024.0 / nkf : 0.0);
  if (debug_ || nAttempts_ > 0)
    std::fprintf(stderr,
                 "global reloc: projection searches in %d of %d attempts; rejected by negative evidence %d; by dead reckoning: "
                 "position %d, rotation %d, no prediction %d; answers dropped after a map transform %d\n",
                 nSearched_, nAttempts_, nNegative_, nDrPos_, nDrRot_, nDrNone_, nStale_);
  if (shadow_) {
    std::fprintf(stderr,
                 "global reloc shadow: %d attempts [%.1f ms mean], %d searched; passed single checks: %d correct, %d wrong, %d between; "
                 "confirmed (%d in a row + IMU): %d correct, %d wrong, %d between; revisits %d: %d passed, %d confirmed\n",
                 shAttempts_, shMsN_ ? shMs_ / shMsN_ : 0.0, shSearched_, shPass_[0], shPass_[1], shPass_[2], kConfirm,
                 shConfirmed_[0], shConfirmed_[1], shConfirmed_[2], shRevisit_, shRevisitPass_, shRevisitConfirmed_);
    // A wrong pass is a smooth offset (map inconsistency or drift) when another pass within 2 s
    // has the same offset (3 cm, 1 deg of yaw and of tilt) and it is under 50 cm and 10 deg;
    // otherwise a jump (a false match).
    int jump[2] = {0, 0}, smooth[2] = {0, 0};
    for (const ShadowPass& a : shPasses_) {
      if (a.cls != 1) continue;
      bool sm = false;
      for (const ShadowPass& b : shPasses_)
        if (&a != &b && std::abs(a.t - b.t) <= 2 && cv::norm(a.dC - b.dC) <= 0.03 && std::abs(a.yaw - b.yaw) <= 1 &&
            std::abs(a.tilt - b.tilt) <= 1)
          sm = true;
      sm = sm && a.cm <= 50 && a.deg <= 10;
      (sm ? smooth : jump)[0]++;
      if (a.confirmed) (sm ? smooth : jump)[1]++;
    }
    std::fprintf(stderr, "global reloc shadow wrong: passes %d smooth, %d jumps; confirmed %d smooth, %d jumps\n", smooth[0],
                 jump[0], smooth[1], jump[1]);
  }
}

bool RelocDriver::agrees(const std::vector<Attempt>& c, std::string* why, double* rotDeg, double* posCm) const {
  *rotDeg = 0;
  *posCm = 0;
  const size_t n = c.size();
  if (n < 2) return true;
  const ImuConfig& ic = vio_->config();
  auto body = [&](const Attempt& a, cv::Matx33d* R, cv::Vec3d* p) { bodyFromCameraPose(a.P, ic, R, p); };
  // Rotation, the newest pair.
  ImuPreintegration p12;
  const Attempt &a1 = c[n - 2], &a2 = c[n - 1];
  if (!vio_->preintegrate(a1.t, a2.t, &p12)) {
    *why = "no imu";
    return false;
  }
  cv::Matx33d R1, R2;
  cv::Vec3d x1, x2;
  body(a1, &R1, &x1);
  body(a2, &R2, &x2);
  *rotDeg = rotAngleDeg((R1 * p12.dR()).t() * R2);
  if (*rotDeg > kMaxRotDeg) {
    *why = "rotation vs gyro";
    return false;
  }
  if (n < 3) return true;
  // Position: the velocity at attempt n-2 from attempts n-3 and n-2 and the IMU between them,
  // then attempt n-1's position predicted from it.
  const Attempt& a0 = c[n - 3];
  ImuPreintegration p01;
  if (!vio_->preintegrate(a0.t, a1.t, &p01)) {
    *why = "no imu";
    return false;
  }
  cv::Matx33d R0;
  cv::Vec3d x0;
  body(a0, &R0, &x0);
  const cv::Vec3d g = vio_->navigationGravity();
  const double T = p01.dt(), U = p12.dt();
  const cv::Vec3d v0 = (x1 - x0 - 0.5 * T * T * g - R0 * p01.dP()) * (1 / T);
  const cv::Vec3d v1 = v0 + g * T + R0 * p01.dV();
  const cv::Vec3d x2p = x1 + v1 * U + 0.5 * U * U * g + R1 * p12.dP();
  *posCm = 100 * cv::norm(x2p - x2);
  if (*posCm > 100 * kMaxPosM) {
    *why = "position vs imu";
    return false;
  }
  return true;
}

bool RelocDriver::step(const Frame& f, const cv::Mat& gray, const std::vector<cv::Mat>& pyr,
                       const std::function<std::shared_ptr<RelocMap>()>& makeMap, Accept* out) {
  const bool lost = f.state == State::Lost && f.metric;
  if (f.state == State::Tracking) {
    const cv::Vec3d C = f.pose.center();
    if (haveLastC_) pathSinceAccept_ += cv::norm(C - lastC_);
    lastC_ = C;
    haveLastC_ = true;
  }
  // Lost episodes. The Lost schedule starts at an episode's first frame and depends on nothing
  // shadow mode does (S2.5 review M3); each mode keeps its own chain of passes.
  if (lost && lostStart_ < 0) {
    lostStart_ = f.idx;
    lostNext_ = f.idx;
    chain_.clear();
  } else if (!lost && lostStart_ >= 0) {
    lostStart_ = -1;
    chain_.clear();
  }
  if (!lost && episodeMap_) {
    episodeMap_.reset();
    if (!shadow_) q_.releaseIndex();
  }
  bool accepted = false;
  if (q_.busy()) {
    // A shadow query still in flight when a loss begins is taken at once and dropped, so the Lost
    // schedule never waits for it. On the host (wait mode) that is exact. In the app (never
    // waiting) the first Lost post waits until the worker has finished it, which can delay that
    // post by a few frames; acceptable because shadow mode is a diagnosis and stays off in the app.
    const bool dropShadow = lost && shadowQuery_;
    if ((f.idx >= collectAt_ || dropShadow) && (wait_ || q_.ready())) {
      const RelocResult r = q_.take();
      if (postEpoch_ != epoch_) {
        nStale_++;  // its pose is in the world frame from before a transform
        if (debug_) std::printf("greloc frame %d: answer to the query of frame %d dropped, the map moved since\n", f.idx, r.frame);
      } else if (shadowQuery_) {
        handleShadow(r, f);
      } else {
        handle(r, f, out, &accepted);
      }
      qPyr_.clear();
    }
  }
  if (accepted || q_.busy() || probation_ > 0 || !f.canPost) return accepted;
  // Diagnosis (S2.5 review M4): SFM_RELOC_XVISIT="frame:a0:a1:b0:b1", once, blocking.
  static const std::vector<double> xv = [] {
    std::vector<double> v(5);
    const char* e = std::getenv("SFM_RELOC_XVISIT");
    if (!e || std::sscanf(e, "%lf:%lf:%lf:%lf:%lf", &v[0], &v[1], &v[2], &v[3], &v[4]) != 5) v.clear();
    return v;
  }();
  if (!xv.empty() && !xvDone_ && f.idx >= (int)xv[0]) {
    xvDone_ = true;
    q_.crossVisit(makeMap(), xv[1], xv[2], xv[3], xv[4]);
  }
  const bool shadow = !lost && shadow_ && f.state == State::Tracking && f.metric;
  if (!lost && !shadow) return false;
  if (lost && f.idx < lostNext_) return false;
  if (shadow && (f.idx < shNext_ || (shChain_.empty() && f.idx % kShadowEvery != 0))) return false;
  RelocQuery q;
  q.frame = f.idx;
  q.t = f.t;
  double ferr = 1e9;
  if (f.t < 0 || !vio_->upInCamera(f.t, kUpWindowS, &q.upCam, &ferr) || ferr > kMaxForceErr) {
    if (debug_)
      std::printf("greloc%s frame %d: no attempt, gravity from the accelerometer unreliable (force off by %.2f m/s2)\n",
                  shadow ? " shadow" : "", f.idx, ferr);
    (shadow ? shNext_ : lostNext_) = f.idx + 1;
    return false;
  }
  qUpSensorDeg_ = -1;
  if (cv::norm(f.up) > 0.5) {
    const double c = f.up.dot(q.upCam) / (cv::norm(f.up) * cv::norm(q.upCam));
    qUpSensorDeg_ = std::acos(std::min(1.0, std::max(-1.0, c))) * 180 / CV_PI;
  }
  if (shadow) {
    q.map = makeMap();
    q.excludeAfter = f.t - kShadowAgeS;
    qTracked_ = f.pose;
    // A revisit: a keyframe older than the shadow age within 0.5 m and 30 deg of the tracked pose.
    qRevisit_ = false;
    const cv::Vec3d C = f.pose.center(), z(f.pose.R(2, 0), f.pose.R(2, 1), f.pose.R(2, 2));
    for (size_t k = 0; k < q.map->kfPose.size() && k < q.map->kfTime.size(); k++) {
      if (q.map->kfTime[k] > q.excludeAfter) continue;
      const Pose& Pk = q.map->kfPose[k];
      const cv::Vec3d zk(Pk.R(2, 0), Pk.R(2, 1), Pk.R(2, 2));
      if (cv::norm(Pk.center() - C) < 0.5 && z.dot(zk) > std::cos(30 * CV_PI / 180)) {
        qRevisit_ = true;
        break;
      }
    }
  } else {
    if (!episodeMap_) episodeMap_ = makeMap();
    q.map = episodeMap_;
  }
  qUp_ = q.map->up;
  q.gray = gray;
  shadowQuery_ = shadow;
  postEpoch_ = epoch_;
  qPyr_ = pyr;
  q_.post(std::move(q));
  collectAt_ = f.idx + kCollect;
  if (shadow) shNext_ = f.idx + kCollect;  // then the next multiple of kShadowEvery, or the next attempt of a run
  else lostNext_ = f.idx + (chain_.empty() ? kEvery : kEveryConfirm);
  return false;
}

namespace {

// Pose a against pose b (world-to-camera): centre difference, and the rotation between them in
// the world split into yaw about `up` (signed) and tilt.
void worldOffset(const Pose& a, const Pose& b, const cv::Vec3d& up, cv::Vec3d* dC, double* yawDeg, double* tiltDeg) {
  *dC = a.center() - b.center();
  const cv::Matx33d E = a.R.t() * b.R;  // world to world
  const cv::Vec3d u = up * (1 / cv::norm(up));
  const cv::Vec3d Eu = E * u;
  *tiltDeg = std::acos(std::min(1.0, std::max(-1.0, Eu.dot(u)))) * 180 / CV_PI;
  cv::Vec3d h = std::abs(u[0]) < 0.9 ? cv::Vec3d(1, 0, 0) : cv::Vec3d(0, 1, 0);
  h -= u * h.dot(u);
  h *= 1 / cv::norm(h);
  cv::Vec3d Eh = E * h;
  Eh -= u * Eh.dot(u);
  *yawDeg = std::atan2(u.dot(h.cross(Eh)), h.dot(Eh)) * 180 / CV_PI;
}

std::string attemptLine(const RelocResult& r) {
  std::string top, votes, neg;
  for (size_t i = 0; i < r.topKfs.size() && i < 4; i++)
    top += (i ? "," : "") + std::to_string(r.topKfs[i]) + ":" + std::to_string(r.topVotes[i]);
  for (size_t i = 0; i < r.voteKfs.size(); i++)
    votes += (i ? "," : "") + std::to_string(r.voteKfs[i]) + ":" + std::to_string(r.voteKfDesc[i]);
  std::string negx;
  for (int qd = 0; qd < 4; qd++) {
    neg += (qd ? " " : "") + std::to_string(r.negFound[qd]) + "/" + std::to_string(r.negN[qd]);
    negx += (qd ? " " : "") + std::to_string(r.negFoundX[qd]) + "/" + std::to_string(r.negNx[qd]);
  }
  char b[1400];
  std::snprintf(b, sizeof b,
                "%d corners, %d kf [top %s], %d matches, ransac %d, inliers %d (%.2f), quadrants %d, hull %.0f%%, gravity %.2f deg, "
                "%s, search %d (moved %.1f cm %.2f deg), found %s (min %.2f; %s), without inliers %s (min %.2f; %s), votes [%s] {%s}",
                r.corners, r.candidates, top.c_str(), r.matches, r.ransacInliers, r.inliers, r.inlierRatio, r.quadrants, r.hullPct,
                r.gravityDeg, r.plausible ? "plausible" : "implausible", r.guided, r.searchMoveCm, r.searchMoveDeg, neg.c_str(),
                r.negMin, describe(r.neg).c_str(), negx.c_str(), r.negMinX, describe(r.negX).c_str(), votes.c_str(),
                r.thumbTop.c_str());
  return b;
}

}  // namespace

void RelocDriver::handle(const RelocResult& r, const Frame& f, Accept* out, bool* accepted) {
  // A Lost-mode answer arriving after tracking resumed (the scanner's own relocalisation found the
  // map) is dropped.
  if (!(f.state == State::Lost && f.metric)) {
    chain_.clear();
    return;
  }
  nAttempts_++;
  msSum_ += r.ms;
  msMax_ = std::max(msMax_, r.ms);
  nPass_ += r.pass;
  nSearched_ += r.searched;
  nNegative_ += r.why == "negative evidence";
  // Dead reckoning (S2.5 review M1b, LossGuard): a pose far from where the IMU says the camera
  // is, or turned from the gyro's attitude, is a twin, however well it matches.
  std::string drWhy;
  bool ok = r.pass;
  LossGuard::Verdict dv;
  if (ok && guard_) {
    dv = guard_->check(r.t, r.P);
    if (!dv.ok) {
      ok = false;
      drWhy = dv.why;
      const std::string w = dv.why;
      nDrPos_ += w == "position vs dead reckoning";
      nDrRot_ += w == "rotation vs gyro";
      nDrNone_ += w == "no prediction";
    }
  }
  const std::string drLine = guard_ && r.pass ? "; " + guard_->describe(dv) : "";
  std::string mwhy;
  double rotDeg = 0, posCm = 0;
  if (ok) {
    chain_.push_back({r.frame, r.t, r.P});
    if (!agrees(chain_, &mwhy, &rotDeg, &posCm)) {
      ok = false;
      chain_.erase(chain_.begin(), chain_.end() - 1);  // the newest starts a new run
    }
  } else {
    chain_.clear();
  }
  const bool confirmed = ok && (int)chain_.size() >= kConfirm;
  if (debug_) {
    std::printf("greloc frame %d (posted %d): %s%s; run %zu, imu rot %.2f deg pos %.1f cm; %s%s [%.1f ms]\n", f.idx, r.frame,
                attemptLine(r).c_str(), drLine.c_str(), chain_.size(), rotDeg, posCm,
                confirmed ? "CONFIRMED" : ok ? "pass" : r.pass ? "pass, " : "reject: ",
                !r.pass ? r.why.c_str() : !drWhy.empty() ? drWhy.c_str() : mwhy.c_str(), r.ms);
  }
  if (!confirmed) return;
  chain_.clear();
  static const bool noAct = std::getenv("SFM_RELOC_NOACT") != nullptr;  // diagnosis: attempts only
  if (noAct) return;
  nAccepted_++;
  lastAcceptT_ = r.t;
  lastAcceptFrame_ = f.idx;
  pathSinceAccept_ = 0;
  haveLastC_ = false;  // the path restarts at the relocalised pose, not the pre-loss one
  out->frame = r.frame;
  out->t = r.t;
  out->P = r.P;
  out->ids = r.ids;
  out->px = r.px;
  out->pyr = qPyr_;
  out->kfs = r.voteKfs;
  std::string votes, top;
  for (size_t i = 0; i < r.voteKfs.size(); i++)
    votes += (i ? "," : "") + std::to_string(r.voteKfs[i]) + " (t " + std::to_string(r.voteKfT[i]).substr(0, 6) + ", " +
             std::to_string(r.voteKfDesc[i]) + " votes)";
  for (size_t i = 0; i < r.topKfs.size() && i < 3; i++)
    top += (i ? "," : "") + std::to_string(r.topKfs[i]) + ":" + std::to_string(r.topVotes[i]);
  std::fprintf(stderr,
               "global reloc ACCEPTED at frame %d (query frame %d, t %.3f): %d inliers (%.2f), %d tracks after search, "
               "quadrants %d, hull %.0f%%, gravity %.2f deg, found min %.2f over %d quadrants, negative evidence %s%s, imu rot %.2f deg pos %.1f cm; "
               "inliers held by keyframes %s; most votes %s; centre %.3f %.3f %.3f\n",
               f.idx, r.frame, r.t, r.inliers, r.inlierRatio, r.guided, r.quadrants, r.hullPct, r.gravityDeg, r.negMin, r.negQuads,
               describe(r.neg).c_str(), drLine.c_str(), rotDeg, posCm, votes.c_str(), top.c_str(), r.P.center()[0], r.P.center()[1], r.P.center()[2]);
  *accepted = true;
}

void RelocDriver::handleShadow(const RelocResult& r, const Frame& f) {
  // A shadow answer once tracking has failed is dropped.
  if (!(f.state == State::Tracking && f.metric)) {
    shChain_.clear();
    return;
  }
  shAttempts_++;
  shMs_ += r.ms;
  shMsN_++;
  shSearched_ += r.searched;
  std::string mwhy;
  double rotDeg = 0, posCm = 0;
  bool ok = r.pass;
  if (ok) {
    shChain_.push_back({r.frame, r.t, r.P});
    if (!agrees(shChain_, &mwhy, &rotDeg, &posCm)) {
      ok = false;
      shChain_.erase(shChain_.begin(), shChain_.end() - 1);
    }
  } else {
    shChain_.clear();
  }
  const bool confirmed = ok && (int)shChain_.size() >= kConfirm;
  if (confirmed) shChain_.clear();
  // Against the tracked pose: correct (< 5 cm and 2 deg), wrong (> 10 cm or 5 deg), in between.
  double eCm = -1, eDeg = -1, yaw = 0, tilt = 0;
  cv::Vec3d dC(0, 0, 0);
  int cls = -1;
  if (r.inliers > 0 || r.pass) {
    eCm = 100 * cv::norm(r.P.center() - qTracked_.center());
    eDeg = rotAngleDeg(r.P.R * qTracked_.R.t());
    worldOffset(r.P, qTracked_, qUp_, &dC, &yaw, &tilt);
    cls = eCm < 5 && eDeg < 2 ? 0 : (eCm > 10 || eDeg > 5) ? 1 : 2;
  }
  const bool revisit = qRevisit_;
  if (r.pass) {
    shPass_[cls]++;
    shPasses_.push_back({f.idx, r.t, dC, yaw, tilt, eCm, eDeg, cls, confirmed});
  }
  if (confirmed) shConfirmed_[cls]++;
  if (revisit) {
    shRevisit_++;
    shRevisitPass_ += r.pass && cls == 0;
    shRevisitConfirmed_ += confirmed && cls == 0;
  }
  if (debug_ || r.pass) {
    std::printf("greloc shadow frame %d (posted %d): %s; run %zu, imu rot %.2f deg pos %.1f cm; %s%s [%.1f ms]", f.idx, r.frame,
                attemptLine(r).c_str(), shChain_.size(), rotDeg, posCm,
                confirmed ? "CONFIRMED" : ok ? "pass" : r.pass ? "pass, " : "reject: ", r.pass ? mwhy.c_str() : r.why.c_str(), r.ms);
    if (cls >= 0) {
      const cv::Vec3d u = qUp_ * (1 / cv::norm(qUp_));
      const double v = dC.dot(u), hz = cv::norm(dC - v * u);
      std::printf("; vs tracked %.1f cm %.2f deg (%s)%s; offset horizontal %.1f cm, vertical %+.1f cm, yaw %+.2f deg, tilt %.2f deg",
                  eCm, eDeg, cls == 0 ? "correct" : cls == 1 ? "WRONG" : "between", revisit ? ", revisit" : "", 100 * hz, 100 * v, yaw,
                  tilt);
      if (lastAcceptT_ >= 0)
        std::printf("; since the last acceptance (frame %d) %.1f s, %.2f m tracked", lastAcceptFrame_, r.t - lastAcceptT_,
                    pathSinceAccept_);
    }
    std::printf("\n");
  }
}

void RelocDriver::transformWorld(double s, const cv::Matx33d& R, const cv::Vec3d& t) {
  epoch_++;
  // A camera pose (x_cam = R_c X + t_c) under X' = s R X + t: R_c' = R_c R^T, t_c' = s t_c - R_c' t.
  probP0_.R = probP0_.R * R.t();
  probP0_.t = s * probP0_.t - probP0_.R * t;
  lastC_ = s * (R * lastC_) + t;
  episodeMap_.reset();
  chain_.clear();
  shChain_.clear();
}

void RelocDriver::installFailed(int frame, size_t followed, size_t inliers) {
  std::fprintf(stderr, "global reloc: frame %d could not be solved from the accepted attempt (%zu followed, %zu inliers)\n", frame,
               followed, inliers);
}

void RelocDriver::startProbation(int frame, double t, const Pose& P, size_t tracks) {
  probation_ = kProbation;
  probT0_ = t;
  probP0_ = P;
  probFrame0_ = frame;
  std::fprintf(stderr, "global reloc: tracking from frame %d with %zu tracks, on probation for %d frames\n", frame, tracks,
               kProbation);
}

int RelocDriver::probationFrame(int frame, bool tracked, int mapped, int pnpN, int pnpInliers, double t, const Pose& P) {
  const double ratio = pnpN > 0 ? (double)pnpInliers / pnpN : 0;
  const char* why = !tracked ? "no pose" : mapped < kProbationMapped ? "few mapped tracks" : ratio < kProbationRatio ? "inlier ratio" : nullptr;
  if (debug_)
    std::printf("greloc probation frame %d: %s, %d mapped, pnp %d/%d (%.2f)\n", frame, why ? why : "ok", mapped, pnpInliers, pnpN,
                ratio);
  if (why) {
    probation_ = 0;
    nProbationFailed_++;
    std::fprintf(stderr, "global reloc: probation FAILED at frame %d (%d frames in): %s (%d mapped, PnP inliers %d/%d), back to Lost\n",
                 frame, frame - probFrame0_, why, mapped, pnpInliers, pnpN);
    return -1;
  }
  if (--probation_ > 0) return 0;
  nProbationPassed_++;
  const bool re = vio_->reanchor(probT0_, probP0_, t, P);
  std::fprintf(stderr, "global reloc: probation passed at frame %d (%d mapped, PnP inliers %d/%d)%s\n", frame, mapped, pnpInliers, pnpN,
               re ? ", IMU re-anchored" : ", IMU not re-anchored");
  return 1;
}

// ---------------------------------------------------------------------------- diagnosis (M4)

void GlobalReloc::crossVisit(std::shared_ptr<const RelocMap> map, double a0, double a1, double b0, double b1) {
  postJob([this, map, a0, a1, b0, b1] { runCrossVisit(*map, a0, a1, b0, b1); });
  waitIdle();
}

void GlobalReloc::runCrossVisit(const RelocMap& map, double a0, double a1, double b0, double b1) {
  std::vector<int> A, B;  // db indices
  for (int i = 0; i < (int)db_.size(); i++) {
    if (db_[i].desc.empty() || db_[i].id < 0 || db_[i].id >= (int)map.kfPose.size()) continue;
    if (db_[i].t >= a0 && db_[i].t <= a1) A.push_back(i);
    if (db_[i].t >= b0 && db_[i].t <= b1) B.push_back(i);
  }
  std::printf("greloc xvisit: %zu keyframes in [%.1f, %.1f] s (visit A), %zu in [%.1f, %.1f] s (visit B)\n", A.size(), a0, a1,
              B.size(), b0, b1);
  // Points each keyframe observes now (the map's observations), and their depth range.
  std::vector<std::vector<int>> seen(map.kfPose.size());
  for (size_t id = 0; id + 1 < map.obsStart.size(); id++) {
    if (map.bad[id]) continue;
    for (uint32_t o = map.obsStart[id]; o < map.obsStart[id + 1]; o++)
      if (map.obs[o].kf >= 0 && map.obs[o].kf < (int)seen.size()) seen[map.obs[o].kf].push_back((int)id);
  }
  auto depths = [&](int kf, double* med, double* lo, double* hi) {
    std::vector<double> z;
    for (int id : seen[kf]) {
      const double zz = map.kfPose[kf].apply(map.X[id])[2];
      if (zz > 0) z.push_back(zz);
    }
    if (z.size() < 10) return false;
    std::sort(z.begin(), z.end());
    *med = z[z.size() / 2];
    *lo = z.front();
    *hi = z.back();
    return true;
  };
  auto overlap = [&](int i, int j) {  // share of i's points that j would see
    double med, lo, hi;
    if (!depths(j, &med, &lo, &hi) || seen[i].empty()) return 0.0;
    int in = 0;
    for (int id : seen[i]) {
      const cv::Vec3d Xc = map.kfPose[j].apply(map.X[id]);
      cv::Point2d uv;
      if (Xc[2] >= lo && Xc[2] <= hi && project(K_, map.kfPose[j], map.X[id], uv) && uv.x >= 0 && uv.y >= 0 &&
          uv.x < size_.width && uv.y < size_.height)
        in++;
    }
    return (double)in / seen[i].size();
  };
  // Overlapping pairs between the visits (the 8.1 detector's tests).
  struct Pair {
    int a, b, shared;
    double ov;
  };
  std::vector<Pair> pairs;
  for (int ia : A)
    for (int ib : B) {
      const int ka = db_[ia].id, kb = db_[ib].id;
      double ma, la, ha, mb, lb, hb;
      if (!depths(ka, &ma, &la, &ha) || !depths(kb, &mb, &lb, &hb)) continue;
      const Pose &Pa = map.kfPose[ka], &Pb = map.kfPose[kb];
      if (cv::norm(Pa.center() - Pb.center()) > 0.5 * std::min(ma, mb)) continue;
      const cv::Vec3d za(Pa.R(2, 0), Pa.R(2, 1), Pa.R(2, 2)), zb(Pb.R(2, 0), Pb.R(2, 1), Pb.R(2, 2));
      if (za.dot(zb) < std::cos(40 * CV_PI / 180)) continue;
      const double oab = overlap(ka, kb), oba = overlap(kb, ka);
      if (oab < 0.25 || oba < 0.25) continue;
      std::vector<int> sa = seen[ka], sb = seen[kb], common;
      std::sort(sa.begin(), sa.end());
      std::sort(sb.begin(), sb.end());
      std::set_intersection(sa.begin(), sa.end(), sb.begin(), sb.end(), std::back_inserter(common));
      pairs.push_back({ka, kb, (int)common.size(), std::min(oab, oba)});
    }
  int unassoc = 0;
  for (const Pair& p : pairs) unassoc += p.shared < 15;
  std::stable_sort(pairs.begin(), pairs.end(), [](const Pair& x, const Pair& y) { return x.shared < y.shared; });
  std::printf("greloc xvisit: %zu overlapping pairs between the visits, %d unassociated (< 15 shared points)", pairs.size(), unassoc);
  for (size_t i = 0; i < pairs.size() && i < 5; i++)
    std::printf("%s kf %d-%d overlap %.2f shared %d", i ? ";" : ":", pairs[i].a, pairs[i].b, pairs[i].ov, pairs[i].shared);
  std::printf("\n");
  // Each B keyframe solved against visit A alone.
  std::vector<double> offs;
  for (int ib : B) {
    const Kf& k = db_[ib];
    cv::Mat qdesc;
    std::vector<cv::Point2f> qpx;
    for (int j = 0; j < k.desc.rows; j++) {
      const int id = k.ids[j];
      if (id < 0 || id + 1 >= (int)map.obsStart.size()) continue;
      for (uint32_t o = map.obsStart[id]; o < map.obsStart[id + 1]; o++)
        if (map.obs[o].kf == k.id) {
          qpx.push_back(cv::Point2f(map.obs[o].x, map.obs[o].y));
          qdesc.push_back(k.desc.row(j));
          break;
        }
    }
    std::vector<Match> m;
    std::vector<int> pre;
    Pose P;
    int ransac = 0;
    const int st = qpx.size() >= (size_t)kMinInliers ? solve(map, qdesc, qpx, A, &m, &pre, &P, &ransac) : 0;
    if (st < 2 || (int)pre.size() < kMinInliers) {
      std::printf("greloc xvisit kf %d (t %.1f): %zu corners, %zu matches, ransac %d: no solution against visit A\n", k.id, k.t,
                  qpx.size(), m.size(), ransac);
      continue;
    }
    cv::Vec3d dC;
    double yaw, tilt;
    worldOffset(P, map.kfPose[k.id], map.up, &dC, &yaw, &tilt);
    const cv::Vec3d u = map.up * (1 / cv::norm(map.up));
    const double v = dC.dot(u), hz = cv::norm(dC - v * u);
    std::printf("greloc xvisit kf %d (t %.1f): %zu corners, %zu matches, %zu inliers; pose from visit A minus its own: %.1f cm "
                "(horizontal %.1f, vertical %+.1f), yaw %+.2f deg, tilt %.2f deg\n",
                k.id, k.t, qpx.size(), m.size(), pre.size(), 100 * cv::norm(dC), 100 * hz, 100 * v, yaw, tilt);
    offs.push_back(100 * cv::norm(dC));
  }
  if (!offs.empty()) {
    std::sort(offs.begin(), offs.end());
    std::printf("greloc xvisit: %zu of %zu visit-B keyframes solved against visit A; offset median %.1f cm, range %.1f-%.1f\n",
                offs.size(), B.size(), offs[offs.size() / 2], offs.front(), offs.back());
  }
}

}  // namespace sfm
