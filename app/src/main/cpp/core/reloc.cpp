#include "reloc.hpp"

#include <cstdio>
#include <cstdlib>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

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
  cv::Mat t = thumb;
  cv::Point2d d;
  if (imageUp(upCam, &d)) {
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

void GlobalReloc::runQuery(const RelocQuery& q, RelocResult* r) {
  r->frame = q.frame;
  r->t = q.t;
  r->why = "no map";
  if (!q.map || q.gray.empty()) return;
  const RelocMap& map = *q.map;
  const double s = s_;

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
  if (thumbFor_ != q.map.get() || (int)thumbs_.size() > nkf) {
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
    if (db_[i].t > q.excludeAfter || db_[i].desc.empty()) continue;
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
    if (db_[i].t <= q.excludeAfter && !db_[i].desc.empty() && votes[i] > 0) byVote.push_back({votes[i], i});
  std::stable_sort(byVote.begin(), byVote.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
  std::vector<int> cand;  // db indices: the top keyframes by votes and by thumbnail, and their neighbours
  std::vector<char> inCand(nkf, 0);
  auto addCand = [&](int i) {
    for (int j : {i, i - 1, i + 1})
      if (j >= 0 && j < nkf && !inCand[j] && db_[j].t <= q.excludeAfter && !db_[j].desc.empty()) {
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
      if (k.desc.empty() || k.t > q.excludeAfter) continue;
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
  struct Match {
    int q, id, d;
  };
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
  std::vector<Match> m;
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
  r->matches = (int)m.size();
  r->why = "few matches";
  if (r->matches < kMinInliers) return;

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
  r->ransacInliers = (int)inl.size();
  r->why = "ransac";
  if (!ok || (int)inl.size() < kMinInliers) return;
  Pose P;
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
  std::vector<int> pre;  // indices into m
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
  r->P = P;
  r->inliers = (int)pre.size();
  r->inlierRatio = (double)pre.size() / std::max<size_t>(1, m.size());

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
      if (db_[i].t > q.excludeAfter) continue;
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
  {
    std::vector<std::pair<int, int>> held;  // (inliers held, db index)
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
  if (r->inliers < kMinInliers) r->why = "inliers";
  else if (r->inlierRatio < kMinInlierRatio) r->why = "inlier ratio";
  else if (r->quadrants < kMinQuadrants) r->why = "quadrants";
  else if (r->hullPct < kMinHullPct) r->why = "hull";
  else if (r->gravityDeg > kMaxGravityDeg) r->why = "gravity";
  else if (!r->plausible) r->why = "implausible";
  else r->why = "";
  if (!r->why.empty()) return;

  // ---- projection search over the candidate keyframes' points: more matches for tracking only.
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
  if (r->searchMoveCm > kMaxSearchMoveCm || r->searchMoveDeg > kMaxSearchMoveDeg) {
    r->why = "search moved the pose";
    return;
  }
  r->why = "pass";
  r->pass = true;
}

// ---------------------------------------------------------------------------- RelocDriver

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
  if (shadow_)
    std::fprintf(stderr,
                 "global reloc shadow: %d attempts [%.1f ms mean]; passed single checks: %d correct, %d wrong, %d between; "
                 "confirmed (%d in a row + IMU): %d correct, %d wrong, %d between; revisits %d: %d passed, %d confirmed\n",
                 shAttempts_, shMsN_ ? shMs_ / shMsN_ : 0.0, shPass_[0], shPass_[1], shPass_[2], kConfirm, shConfirmed_[0],
                 shConfirmed_[1], shConfirmed_[2], shRevisit_, shRevisitPass_, shRevisitConfirmed_);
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
  if (!lost && episodeMap_) {
    episodeMap_.reset();
    if (!shadow_) q_.releaseIndex();
  }
  bool accepted = false;
  if (q_.busy() && f.idx >= collectAt_ && (wait_ || q_.ready())) {
    const RelocResult r = q_.take();
    handle(r, f, out, &accepted);
    qPyr_.clear();
  }
  if (accepted || q_.busy() || f.idx < nextPost_ || probation_ > 0 || !f.canPost) return accepted;
  const bool shadow = shadow_ && f.state == State::Tracking && f.metric;
  if (!lost && !shadow) {
    if (!lost) chain_.clear();
    return false;
  }
  if (shadow && f.idx % kShadowEvery != 0 && chain_.empty()) return false;
  RelocQuery q;
  q.frame = f.idx;
  q.t = f.t;
  double ferr = 1e9;
  if (f.t < 0 || !vio_->upInCamera(f.t, kUpWindowS, &q.upCam, &ferr) || ferr > kMaxForceErr) {
    if (debug_)
      std::printf("greloc frame %d: no attempt, gravity from the accelerometer unreliable (force off by %.2f m/s2)\n", f.idx,
                  ferr);
    nextPost_ = f.idx + 1;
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
  q.gray = gray;
  shadowQuery_ = shadow;
  qPyr_ = pyr;
  q_.post(std::move(q));
  collectAt_ = f.idx + kCollect;
  nextPost_ = f.idx + (chain_.empty() ? (shadow ? 1 : kEvery) : kEveryConfirm);
  if (shadow && chain_.empty()) nextPost_ = f.idx + kCollect;  // then the next multiple of kShadowEvery
  return false;
}

void RelocDriver::handle(const RelocResult& r, const Frame& f, Accept* out, bool* accepted) {
  const bool shadow = shadowQuery_;
  // A Lost-mode answer arriving after tracking resumed (the scanner's own relocalisation found the
  // map) is dropped, and so is a shadow answer once tracking has failed.
  const bool relevant = shadow ? f.state == State::Tracking : f.state == State::Lost && f.metric;
  if (!relevant) {
    chain_.clear();
    return;
  }
  if (shadow) {
    shAttempts_++;
    shMs_ += r.ms;
    shMsN_++;
  } else {
    nAttempts_++;
    msSum_ += r.ms;
    msMax_ = std::max(msMax_, r.ms);
    nPass_ += r.pass;
  }
  std::string mwhy;
  double rotDeg = 0, posCm = 0;
  bool ok = r.pass;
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
  // Shadow: against the tracked pose.
  double eCm = -1, eDeg = -1;
  int cls = -1;
  bool revisit = false;
  if (shadow) {
    if (r.inliers > 0 || r.pass) {
      eCm = 100 * cv::norm(r.P.center() - qTracked_.center());
      eDeg = rotAngleDeg(r.P.R * qTracked_.R.t());
      cls = eCm < 5 && eDeg < 2 ? 0 : (eCm > 10 || eDeg > 5) ? 1 : 2;
    }
    revisit = qRevisit_;
    if (r.pass) shPass_[cls]++;
    if (confirmed) shConfirmed_[cls]++;
    if (revisit) {
      shRevisit_++;
      shRevisitPass_ += r.pass && cls == 0;
      shRevisitConfirmed_ += confirmed && cls == 0;
    }
  }
  if (debug_ || (shadow && r.pass)) {
    std::string top, votes;
    for (size_t i = 0; i < r.topKfs.size() && i < 4; i++)
      top += (i ? "," : "") + std::to_string(r.topKfs[i]) + ":" + std::to_string(r.topVotes[i]);
    for (size_t i = 0; i < r.voteKfs.size(); i++)
      votes += (i ? "," : "") + std::to_string(r.voteKfs[i]) + ":" + std::to_string(r.voteKfDesc[i]);
    std::printf("greloc%s frame %d (posted %d): %d corners, %d kf [top %s], %d matches, ransac %d, inliers %d (%.2f), "
                "quadrants %d, hull %.0f%%, gravity %.2f deg%s, %s, search %d (moved %.1f cm %.2f deg), votes [%s]; "
                "run %zu, imu rot %.2f deg pos %.1f cm; %s%s%s [%.1f ms]",
                shadow ? " shadow" : "", f.idx, r.frame, r.corners, r.candidates, top.c_str(), r.matches, r.ransacInliers,
                r.inliers, r.inlierRatio, r.quadrants, r.hullPct, r.gravityDeg,
                qUpSensorDeg_ >= 0 ? (" (sensor-vs-imu up " + std::to_string(qUpSensorDeg_).substr(0, 4) + ")").c_str() : "",
                r.plausible ? "plausible" : "implausible", r.guided, r.searchMoveCm, r.searchMoveDeg, votes.c_str(),
                chain_.size(), rotDeg, posCm, confirmed ? "CONFIRMED" : r.pass ? (ok ? "pass" : "pass, ") : "reject: ",
                r.pass ? mwhy.c_str() : r.why.c_str(), "", r.ms);
    if (shadow && cls >= 0) std::printf("; vs tracked %.1f cm %.2f deg (%s)%s", eCm, eDeg, cls == 0 ? "correct" : cls == 1 ? "WRONG" : "between", revisit ? ", revisit" : "");
    std::printf("\n");
  }
  if (!confirmed) return;
  chain_.clear();
  static const bool noAct = std::getenv("SFM_RELOC_NOACT") != nullptr;  // diagnosis: attempts only
  if (shadow || noAct) return;
  nAccepted_++;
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
               "quadrants %d, hull %.0f%%, gravity %.2f deg, imu rot %.2f deg pos %.1f cm; inliers held by keyframes %s; "
               "most votes %s; centre %.3f %.3f %.3f\n",
               f.idx, r.frame, r.t, r.inliers, r.inlierRatio, r.guided, r.quadrants, r.hullPct, r.gravityDeg, rotDeg, posCm,
               votes.c_str(), top.c_str(), r.P.center()[0], r.P.center()[1], r.P.center()[2]);
  *accepted = true;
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

}  // namespace sfm
