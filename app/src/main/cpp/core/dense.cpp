#include "dense.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace sfm {

bool stereoDepth(const Intrinsics& K, const Pose& Pi, const Pose& Pj, const cv::Mat& grayI,
                 const cv::Mat& grayJ, double zNear, double zFar, int maxDisparities,
                 cv::Mat& xyzHalf) {
  const int W = grayI.cols, H = grayI.rows;
  if (grayJ.cols != W || grayJ.rows != H || zNear <= 0 || zFar <= zNear) return false;

  // Rectified frame: x along the baseline from camera i to camera j, z as close as possible to
  // the mean optical axis. Camera i is then the left camera whatever way the phone moved.
  cv::Vec3d b = Pj.center() - Pi.center();
  const double B = cv::norm(b);
  if (B < 1e-9) return false;
  cv::Vec3d xr = b * (1.0 / B);
  cv::Vec3d zi(Pi.R(2, 0), Pi.R(2, 1), Pi.R(2, 2)), zj(Pj.R(2, 0), Pj.R(2, 1), Pj.R(2, 2));
  cv::Vec3d yr = (zi + zj).cross(xr);
  double ny = cv::norm(yr);
  if (ny < 1.0) return false;  // baseline within ~30 degrees of the viewing direction
  yr *= 1.0 / ny;
  cv::Vec3d zr = xr.cross(yr);
  cv::Matx33d Rr(xr[0], xr[1], xr[2], yr[0], yr[1], yr[2], zr[0], zr[1], zr[2]);

  const cv::Matx33d Kinv = K.K().inv();
  const cv::Matx33d Ai = Rr * Pi.R.t() * Kinv, Aj = Rr * Pj.R.t() * Kinv;  // pixel -> rect ray

  // Canvas that holds both rotated images.
  double x0 = 1e9, x1 = -1e9, y0 = 1e9, y1 = -1e9;
  const cv::Vec3d corners[4] = {{0, 0, 1}, {W - 1.0, 0, 1}, {W - 1.0, H - 1.0, 1}, {0, H - 1.0, 1}};
  for (const cv::Matx33d* A : {&Ai, &Aj})
    for (const cv::Vec3d& c : corners) {
      cv::Vec3d r = (*A) * c;
      if (r[2] < 0.3 * cv::norm(r)) return false;  // rotated too far to rectify
      x0 = std::min(x0, r[0] / r[2]);
      x1 = std::max(x1, r[0] / r[2]);
      y0 = std::min(y0, r[1] / r[2]);
      y1 = std::max(y1, r[1] / r[2]);
    }
  const double f = 0.5 * (K.fx + K.fy);
  const int Wc = (int)std::ceil(f * (x1 - x0)) + 1, Hc = (int)std::ceil(f * (y1 - y0)) + 1;
  const int limit = 2 * std::max(W, H);
  if (Wc > limit || Hc > limit) return false;
  const double cxr = -f * x0, cyr = -f * y0;
  const cv::Matx33d Kr(f, 0, cxr, 0, f, cyr, 0, 0, 1);

  cv::Mat ri, rj, mi, mj;
  const cv::Mat ones(H, W, CV_8U, cv::Scalar(255));
  const cv::Size canvas(Wc, Hc);
  cv::warpPerspective(grayI, ri, cv::Mat(Kr * Ai), canvas, cv::INTER_LINEAR);
  cv::warpPerspective(grayJ, rj, cv::Mat(Kr * Aj), canvas, cv::INTER_LINEAR);
  cv::warpPerspective(ones, mi, cv::Mat(Kr * Ai), canvas, cv::INTER_NEAREST);
  cv::warpPerspective(ones, mj, cv::Mat(Kr * Aj), canvas, cv::INTER_NEAREST);
  const cv::Mat k3 = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(17, 17));
  cv::erode(mi, mi, k3);
  cv::erode(mj, mj, k3);

  // Matching is only trusted where the image has texture along the epipolar lines; in flat
  // regions SGM just smears the neighbouring surface across.
  {
    cv::Mat smooth, gx, texture;
    cv::blur(ri, smooth, cv::Size(3, 3));
    cv::Sobel(smooth, gx, CV_32F, 1, 0);
    cv::blur(cv::abs(gx), texture, cv::Size(9, 9));
    mi.setTo(0, texture < 4.0);
  }

  // Disparity d = f * B / z in the rectified pair.
  const int block = 5;
  // The search must fit the canvas: SGBM needs Wc - (minD + num) > block / 2. Its full mode
  // checks that; the 3-way mode used here does not, and sizes its row buffers from
  // Wc + min(minD, 0) - (minD + num), so a range past the canvas edge asks for a negative
  // allocation and throws (EuRoC V1_01 at back-end delay 6: zNear from a near outlier put maxD
  // beyond the canvas). A disparity that large is a point too near for both views to contain
  // it, so the range is cut at the canvas; if even the far end is beyond it, the pair has no
  // usable overlap.
  const int maxFit = Wc - block / 2 - 1;  // largest minD + num
  int minD = (int)std::floor(f * B / zFar);
  int maxD = std::min((int)std::ceil(f * B / zNear), maxFit);
  if (minD + 16 > maxFit) return false;
  int num = std::max(((maxD - minD + 15) / 16) * 16, 16);
  if (num > maxDisparities) {  // keep the near range, drop far background
    num = maxDisparities;
    minD = maxD - num;
  }
  minD = std::min(minD, maxFit - num);  // rounding num up to 16 may overshoot the canvas
  cv::Ptr<cv::StereoSGBM> sgbm =
      cv::StereoSGBM::create(minD, num, block, 8 * block * block, 32 * block * block, 1, 31, 12,
                             150, 2, cv::StereoSGBM::MODE_SGBM_3WAY);
  cv::Mat disp;
  sgbm->compute(ri, rj, disp);  // CV_16S, disparity * 16

  const cv::Matx33d M = Pi.R * Rr.t();  // rect -> camera i
  const int gw = W / 2, gh = H / 2;
  xyzHalf = cv::Mat(gh, gw, CV_32FC3, cv::Scalar(0, 0, 0));
  const int invalid = (minD - 1) * 16;
  for (int v = 0; v < Hc; v++) {
    const short* dr = disp.ptr<short>(v);
    const uchar* ml = mi.ptr<uchar>(v);
    const uchar* mr = mj.ptr<uchar>(v);
    for (int u = 0; u < Wc; u++) {
      if (dr[u] <= invalid || dr[u] <= 0 || !ml[u]) continue;
      double d = dr[u] / 16.0;
      int ur = (int)std::lround(u - d);
      if (ur < 0 || !mr[ur]) continue;
      double Z = f * B / d;
      cv::Vec3d Xc = M * cv::Vec3d((u - cxr) / f * Z, (v - cyr) / f * Z, Z);
      if (Xc[2] <= 0) continue;
      int gx = (int)std::floor((K.fx * Xc[0] / Xc[2] + K.cx) * 0.5 + 0.25);
      int gy = (int)std::floor((K.fy * Xc[1] / Xc[2] + K.cy) * 0.5 + 0.25);
      if (gx < 0 || gy < 0 || gx >= gw || gy >= gh) continue;
      cv::Vec3f& cell = xyzHalf.at<cv::Vec3f>(gy, gx);
      if (cell[2] == 0 || Xc[2] < cell[2]) cell = cv::Vec3f((float)Xc[0], (float)Xc[1], (float)Xc[2]);
    }
  }
  return true;
}

}  // namespace sfm
