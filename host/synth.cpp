#include "synth.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace synth {
namespace {

// Multi-scale colour noise plus hard-edged shapes: plenty of corners at every viewing distance.
// `finest` is the number of noise cells across the texture at the smallest scale; keep one cell
// a few pixels wide on screen, or the surface is aliased noise that nothing can match.
cv::Mat makeTexture(int size, int finest, cv::RNG& rng) {
  cv::Mat acc(size, size, CV_32FC3, cv::Scalar(0, 0, 0));
  const int cells[] = {4, 16, finest / 4, finest};
  const float weight[] = {0.45f, 0.3f, 0.25f, 0.2f};
  for (int l = 0; l < 4; l++) {
    cv::Mat small(cells[l], cells[l], CV_32FC3), big;
    rng.fill(small, cv::RNG::UNIFORM, 0, 255);
    cv::resize(small, big, cv::Size(size, size), 0, 0, l < 3 ? cv::INTER_CUBIC : cv::INTER_NEAREST);
    acc += weight[l] * big;
  }
  cv::Mat tex;
  acc.convertTo(tex, CV_8UC3, 1.0 / 1.2);
  for (int i = 0; i < size / 4; i++) {
    cv::Scalar col(rng.uniform(0, 256), rng.uniform(0, 256), rng.uniform(0, 256));
    cv::Point c(rng.uniform(0, size), rng.uniform(0, size));
    int r = rng.uniform(size / 200 + 2, size / 40 + 4);
    switch (rng.uniform(0, 3)) {
      case 0: cv::rectangle(tex, c - cv::Point(r, r), c + cv::Point(r, r / 2 + 1), col, -1); break;
      case 1: cv::circle(tex, c, r, col, -1, cv::LINE_AA); break;
      default:
        cv::line(tex, c, c + cv::Point(rng.uniform(-4 * r, 4 * r), rng.uniform(-4 * r, 4 * r)), col,
                 std::max(1, r / 4), cv::LINE_AA);
    }
  }
  return tex;
}

void addBox(Scene& s, cv::Vec3d c, cv::Vec3d half, double yawDeg, cv::RNG& rng) {
  const double a = yawDeg * CV_PI / 180;
  const cv::Vec3d ax(std::cos(a), std::sin(a), 0), ay(-std::sin(a), std::cos(a), 0), az(0, 0, 1);
  const cv::Vec3d X = ax * half[0], Y = ay * half[1], Z = az * half[2];
  auto face = [&](cv::Vec3d o, cv::Vec3d eu, cv::Vec3d ev) {
    s.faces.push_back({o, eu, ev, makeTexture(512, 48, rng)});
  };
  face(c - X - Y + Z, 2 * X, 2 * Y);  // top
  face(c - X - Y - Z, 2 * X, 2 * Z);  // -y side
  face(c - X + Y - Z, 2 * X, 2 * Z);  // +y side
  face(c - X - Y - Z, 2 * Y, 2 * Z);  // -x side
  face(c + X - Y - Z, 2 * Y, 2 * Z);  // +x side
}

// A box with the given five face textures (top, -y, +y, -x, +x), as addBox lays them out.
void addBoxTex(Scene& s, cv::Vec3d c, cv::Vec3d half, double yawDeg, const std::vector<cv::Mat>& tex) {
  const double a = yawDeg * CV_PI / 180;
  const cv::Vec3d ax(std::cos(a), std::sin(a), 0), ay(-std::sin(a), std::cos(a), 0), az(0, 0, 1);
  const cv::Vec3d X = ax * half[0], Y = ay * half[1], Z = az * half[2];
  s.faces.push_back({c - X - Y + Z, 2 * X, 2 * Y, tex[0]});
  s.faces.push_back({c - X - Y - Z, 2 * X, 2 * Z, tex[1]});
  s.faces.push_back({c - X + Y - Z, 2 * X, 2 * Z, tex[2]});
  s.faces.push_back({c - X - Y - Z, 2 * Y, 2 * Z, tex[3]});
  s.faces.push_back({c + X - Y - Z, 2 * Y, 2 * Z, tex[4]});
}

// Venetian blinds: horizontal slats, `slats` periods along the texture's rows, each a light face
// shading darker towards its lower edge, then a thin dark gap. Exactly periodic, no texture
// along a slat: the aperture problem and a repeated pattern at once.
cv::Mat blindsTexture(int slats) {
  const int per = 32;
  cv::Mat tex(slats * per, 64, CV_8UC3);
  for (int y = 0; y < tex.rows; y++) {
    const int k = y % per;
    const double v = k >= per - 4 ? 70 : 215 - 60.0 * k / (per - 4);
    tex.row(y).setTo(cv::Scalar(v * 0.95, v, v * 1.02));
  }
  return tex;
}

inline cv::Vec3b sample(const cv::Mat& tex, double a, double b) {
  double x = a * (tex.cols - 1), y = b * (tex.rows - 1);
  int x0 = std::min((int)x, tex.cols - 2), y0 = std::min((int)y, tex.rows - 2);
  double fx = x - x0, fy = y - y0;
  const cv::Vec3b* r0 = tex.ptr<cv::Vec3b>(y0);
  const cv::Vec3b* r1 = tex.ptr<cv::Vec3b>(y0 + 1);
  cv::Vec3b out;
  for (int c = 0; c < 3; c++)
    out[c] = cv::saturate_cast<uchar>((1 - fy) * ((1 - fx) * r0[x0][c] + fx * r0[x0 + 1][c]) +
                                      fy * ((1 - fx) * r1[x0][c] + fx * r1[x0 + 1][c]));
  return out;
}

}  // namespace

double Scene::distance(const cv::Vec3d& X) const {
  double best = 1e18;
  for (const Face& f : faces) {
    const cv::Vec3d d = X - f.origin;
    const double lu = cv::norm(f.eu), lv = cv::norm(f.ev);
    const cv::Vec3d u = f.eu * (1 / lu), v = f.ev * (1 / lv), n = u.cross(v);
    const double a = std::min(std::max(d.dot(u), 0.0), lu), b = std::min(std::max(d.dot(v), 0.0), lv);
    const cv::Vec3d q = d - a * u - b * v;
    (void)n;
    best = std::min(best, cv::norm(q));
  }
  return best;
}

double Scene::raycast(const cv::Vec3d& C, const cv::Vec3d& dir, int* face) const {
  double best = 1e18;
  for (size_t fi = 0; fi < faces.size(); fi++) {
    const Face& f = faces[fi];
    const cv::Vec3d n = f.eu.cross(f.ev);
    const double dn = n.dot(dir);
    if (std::abs(dn) < 1e-12) continue;
    const double t = n.dot(f.origin - C) / dn;
    if (t <= 1e-6 || t >= best) continue;
    const cv::Vec3d q = C + t * dir - f.origin;
    const double a = q.dot(f.eu) / f.eu.dot(f.eu), b = q.dot(f.ev) / f.ev.dot(f.ev);
    if (a < 0 || a > 1 || b < 0 || b > 1) continue;
    best = t;
    if (face) *face = (int)fi;
  }
  return best < 1e17 ? best : -1;
}

Scene makeScene(unsigned seed) {
  cv::RNG rng(seed);
  Scene s;
  s.faces.push_back({cv::Vec3d(-1.5, -1.5, 0), cv::Vec3d(3, 0, 0), cv::Vec3d(0, 3, 0),
                     makeTexture(2048, 256, rng)});
  addBox(s, cv::Vec3d(0, 0, 0.11), cv::Vec3d(0.15, 0.10, 0.11), 20, rng);
  addBox(s, cv::Vec3d(0.27, -0.16, 0.05), cv::Vec3d(0.06, 0.06, 0.05), -35, rng);
  addBox(s, cv::Vec3d(-0.2, 0.24, 0.04), cv::Vec3d(0.09, 0.05, 0.04), 60, rng);
  return s;
}

Scene makeRoomScene(int variant, unsigned seed) {
  cv::RNG rng(seed * 7919u + 17u);
  Scene s;
  const double W = 2, L = 2.5, H = 2.5;  // half width (x), half length (y), height
  auto big = [&] { return makeTexture(2048, 128, rng); };
  s.faces.push_back({cv::Vec3d(-W, -L, 0), cv::Vec3d(2 * W, 0, 0), cv::Vec3d(0, 2 * L, 0), big()});  // floor
  s.faces.push_back({cv::Vec3d(-W, -L, H), cv::Vec3d(2 * W, 0, 0), cv::Vec3d(0, 2 * L, 0), big()});  // ceiling
  s.faces.push_back({cv::Vec3d(-W, -L, 0), cv::Vec3d(2 * W, 0, 0), cv::Vec3d(0, 0, H), big()});      // y = -L
  s.faces.push_back({cv::Vec3d(-W, L, 0), cv::Vec3d(2 * W, 0, 0), cv::Vec3d(0, 0, H), big()});       // y = +L
  if (variant == kRoomTwin) {
    // One mural on both x walls, the x = +W one the x = -W one turned 180 degrees about the
    // vertical axis: a camera at turned(P) sees what a camera at P sees.
    const cv::Mat mural = big();
    s.faces.push_back({cv::Vec3d(-W, -L, 0), cv::Vec3d(0, 2 * L, 0), cv::Vec3d(0, 0, H), mural});  // x = -W
    s.faces.push_back({cv::Vec3d(W, L, 0), cv::Vec3d(0, -2 * L, 0), cv::Vec3d(0, 0, H), mural});   // x = +W
  } else {
    s.faces.push_back({cv::Vec3d(-W, -L, 0), cv::Vec3d(0, 2 * L, 0), cv::Vec3d(0, 0, H), big()});  // x = -W
    s.faces.push_back({cv::Vec3d(W, -L, 0), cv::Vec3d(0, 2 * L, 0), cv::Vec3d(0, 0, H), big()});   // x = +W
  }
  // Furniture.
  if (variant != kRoomTrap && variant != kRoomTwin) addBox(s, cv::Vec3d(0.0, 2.05, 0.4), cv::Vec3d(1.0, 0.4, 0.4), 0, rng);  // sofa
  addBox(s, cv::Vec3d(0.3, 0.0, 0.375), cv::Vec3d(0.6, 0.4, 0.375), 10, rng);   // table
  if (variant != kRoomTwin) {
    addBox(s, cv::Vec3d(1.78, -1.0, 0.9), cv::Vec3d(0.2, 0.5, 0.9), 0, rng);   // shelf
    addBox(s, cv::Vec3d(-1.76, 1.2, 0.5), cv::Vec3d(0.22, 0.4, 0.5), 0, rng);  // cabinet
  } else {
    // A panel of its own texture 15 cm in front of the x = -W mural, at y in [-0.55, -0.02], z in
    // [0.5, 1.22]: from station T3 (x = -1, facing -x) it covers one image quadrant. Its twin
    // place on the x = +W wall is bare mural.
    s.faces.push_back({cv::Vec3d(-W + 0.15, -0.02, 0.5), cv::Vec3d(0, -0.53, 0), cv::Vec3d(0, 0, 0.72), makeTexture(512, 48, rng)});
    // Depth in front of the mural at station T2 (y = -1.5), and the same boxes turned 180 degrees
    // in front of the twin wall: a flat wall alone leaves the inertial alignment waiting.
    std::vector<cv::Mat> boxTex;
    for (int i = 0; i < 5; i++) boxTex.push_back(makeTexture(512, 48, rng));
    for (int st = 0; st < 2; st++) {
      const double m = st ? -1 : 1;
      addBoxTex(s, cv::Vec3d(m * -1.75, m * -1.75, 0.95), cv::Vec3d(0.15, 0.15, 0.25), st ? 180 : 0, boxTex);
      addBoxTex(s, cv::Vec3d(m * -1.6, m * -1.25, 1.5), cv::Vec3d(0.12, 0.12, 0.12), 20 + (st ? 180 : 0), boxTex);
    }
  }
  if (variant != kRoomTrap) addBox(s, cv::Vec3d(-0.6, -1.6, 0.15), cv::Vec3d(0.2, 0.15, 0.15), 30, rng);
  const cv::Mat plain(64, 64, CV_8UC3, cv::Scalar(150, 152, 155));
  if (variant == kRoomBlank || variant == kRoomTrap)
    s.faces.push_back({cv::Vec3d(-W + 0.01, -0.9, 0.2), cv::Vec3d(0, 1.6, 0), cv::Vec3d(0, 0, 2.1), plain, true});  // P1
  if (variant == kRoomBlank)
    s.faces.push_back({cv::Vec3d(W - 0.01, 0.2, 0.2), cv::Vec3d(0, 1.6, 0), cv::Vec3d(0, 0, 2.1), plain, true});    // P2
  if (variant == kRoomTrap) {
    // Station 1 at the y = -L end; station 2 is it turned 180 degrees about the z axis.
    const cv::Mat rug = makeTexture(1024, 96, rng), blinds = blindsTexture(35);
    std::vector<cv::Mat> boxTex;
    for (int i = 0; i < 5; i++) boxTex.push_back(makeTexture(512, 48, rng));
    for (int st = 0; st < 2; st++) {
      const double m = st == 0 ? 1 : -1;  // (x, y) -> (m x, m y)
      s.faces.push_back({cv::Vec3d(m * -1.6, m * -2.3, 0.003), cv::Vec3d(m * 1.2, 0, 0), cv::Vec3d(0, m * 1.2, 0), rug});
      s.faces.push_back({cv::Vec3d(m * -1.8, m * -(L - 0.01), 2.0), cv::Vec3d(m * 1.6, 0, 0), cv::Vec3d(0, 0, -1.4), blinds});
      addBoxTex(s, cv::Vec3d(m * -1.0, m * -1.8, 0.2), cv::Vec3d(0.25, 0.2, 0.2), 15 + (st ? 180 : 0), boxTex);
    }
  }
  return s;
}

sfm::Pose orbitPose(int k, int n, double sweepDeg, bool portrait) {
  const double u = n > 1 ? (double)k / (n - 1) : 0;
  const double th = (-0.5 + u) * sweepDeg * CV_PI / 180;
  // Hand shake: a few slow sinusoids, about a centimetre and half a degree.
  const double t = k / 30.0;
  const cv::Vec3d shake(0.008 * std::sin(2.1 * t) + 0.004 * std::sin(5.3 * t + 1),
                        0.006 * std::sin(1.7 * t + 2) + 0.004 * std::sin(6.1 * t),
                        0.010 * std::sin(1.3 * t + 0.5) + 0.003 * std::sin(4.7 * t + 3));
  const double r = 0.8 + 0.05 * std::sin(0.9 * t);
  const cv::Vec3d C = cv::Vec3d(r * std::cos(th), r * std::sin(th), 0.45) + shake;
  const cv::Vec3d target(0.02 * std::sin(1.9 * t), 0.02 * std::sin(2.3 * t + 1), 0.08);
  cv::Vec3d f = target - C;
  f *= 1 / cv::norm(f);
  cv::Vec3d right = f.cross(cv::Vec3d(0, 0, 1));
  right *= 1 / cv::norm(right);
  cv::Vec3d upv = right.cross(f);
  // Small roll.
  const double roll = 0.02 * std::sin(1.1 * t + 0.7);
  const cv::Vec3d r2 = std::cos(roll) * right + std::sin(roll) * upv;
  const cv::Vec3d u2 = -std::sin(roll) * right + std::cos(roll) * upv;
  const cv::Vec3d xc = portrait ? -u2 : r2, yc = portrait ? -r2 : -u2;
  sfm::Pose P;
  P.R = cv::Matx33d(xc[0], xc[1], xc[2], yc[0], yc[1], yc[2], f[0], f[1], f[2]);
  P.t = -(P.R * C);
  return P;
}

cv::Mat render(const Scene& scene, const sfm::Intrinsics& K, cv::Size size, const sfm::Pose& pose,
               unsigned noiseSeed) {
  cv::Mat img(size, CV_8UC3);
  const cv::Matx33d Rt = pose.R.t();
  const cv::Vec3d C = pose.center();
  struct Pre {
    cv::Vec3d n, u, v;
    double on;
  };
  std::vector<Pre> pre;
  for (const Face& f : scene.faces) {
    Pre p;
    p.n = f.eu.cross(f.ev);
    p.u = f.eu * (1 / f.eu.dot(f.eu));
    p.v = f.ev * (1 / f.ev.dot(f.ev));
    p.on = p.n.dot(f.origin - C);
    pre.push_back(p);
  }
  cv::parallel_for_(cv::Range(0, size.height), [&](const cv::Range& range) {
    for (int y = range.start; y < range.end; y++) {
      cv::Vec3b* row = img.ptr<cv::Vec3b>(y);
      for (int x = 0; x < size.width; x++) {
        int acc[3] = {0, 0, 0};
        for (int ss = 0; ss < 4; ss++) {
          const double px = x + (ss & 1 ? 0.25 : -0.25), py = y + (ss & 2 ? 0.25 : -0.25);
          const cv::Vec3d dir = Rt * cv::Vec3d((px - K.cx) / K.fx, (py - K.cy) / K.fy, 1);
          double best = 1e18;
          cv::Vec3b col(235, 215, 190);  // sky
          for (size_t i = 0; i < scene.faces.size(); i++) {
            const double dn = pre[i].n.dot(dir);
            if (std::abs(dn) < 1e-12) continue;
            const double t = pre[i].on / dn;
            if (t <= 1e-6 || t >= best) continue;
            const cv::Vec3d q = C + t * dir - scene.faces[i].origin;
            const double a = q.dot(pre[i].u), b = q.dot(pre[i].v);
            if (a < 0 || a > 1 || b < 0 || b > 1) continue;
            best = t;
            col = sample(scene.faces[i].tex, a, b);
          }
          for (int c = 0; c < 3; c++) acc[c] += col[c];
        }
        for (int c = 0; c < 3; c++) row[x][c] = (uchar)(acc[c] / 4);
      }
    }
  });
  cv::Mat noise(size, CV_16SC3);
  cv::RNG rng(noiseSeed);
  rng.fill(noise, cv::RNG::NORMAL, 0, 2.0);
  cv::Mat out;
  cv::add(img, noise, out, cv::noArray(), CV_8UC3);
  return out;
}

cv::Mat distort(const cv::Mat& img, const sfm::Intrinsics& K, const double D[5]) {
  // Each distorted pixel samples the pinhole image at its ideal position (the model inverted
  // with undistortPoints, iterated to convergence). Maps are made once per size, K and D.
  static std::mutex mu;
  static cv::Mat mapX, mapY;
  static std::vector<double> key;
  const std::vector<double> want = {(double)img.cols, (double)img.rows, K.fx, K.fy, K.cx, K.cy, D[0], D[1], D[2], D[3], D[4]};
  cv::Mat mx, my;
  {
    std::lock_guard<std::mutex> lk(mu);
    if (key != want) {
      std::vector<cv::Point2f> pts;
      for (int y = 0; y < img.rows; y++)
        for (int x = 0; x < img.cols; x++) pts.emplace_back((float)x, (float)y);
      const cv::Matx33d Km(K.fx, 0, K.cx, 0, K.fy, K.cy, 0, 0, 1);
      const cv::Mat Dm(1, 5, CV_64F, const_cast<double*>(D));
      std::vector<cv::Point2f> ideal;
      cv::undistortPoints(pts, ideal, Km, Dm, cv::noArray(), Km,
                          cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 50, 1e-12));
      mapX.create(img.size(), CV_32F);
      mapY.create(img.size(), CV_32F);
      for (int y = 0, i = 0; y < img.rows; y++)
        for (int x = 0; x < img.cols; x++, i++) {
          mapX.at<float>(y, x) = ideal[i].x;
          mapY.at<float>(y, x) = ideal[i].y;
        }
      key = want;
    }
    mx = mapX;
    my = mapY;
  }
  cv::Mat out;
  cv::remap(img, out, mx, my, cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar::all(0));
  return out;
}

}  // namespace synth
