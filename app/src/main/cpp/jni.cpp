// JNI surface for app.sfmscan.Native. One scanner at a time; every entry point takes its own
// reference to it, so a scan can be reset while a frame is still being processed.
#include <jni.h>

#include <android/bitmap.h>
#include <android/log.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "bundle.hpp"
#include "closure.hpp"
#include "scanner.hpp"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "sfmscan", __VA_ARGS__)

namespace {

std::mutex gMu;
std::shared_ptr<sfm::Scanner> gScanner;
jlong gScanId = 0;

// What a scan keeps for its capture bundle (sfm::writeBundle): the camera, what the scanner had
// after each frame, and the gyro. Frames come from the camera thread, gyro samples from the
// sensor thread, and buildBundle reads both: all under `mu`. About 8 kB a frame (its tracks).
struct ScanLog {
  sfm::Intrinsics K;
  cv::Size size;
  double readoutS = 0, td = 0;
  cv::Matx33d R_cam_imu = cv::Matx33d::eye();
  bool dense = true;
  std::mutex mu;
  std::vector<sfm::BundleFrame> frames;
  std::vector<sfm::BundleGyro> gyro;
};
std::shared_ptr<ScanLog> gLog;  // the current scanner's, under gMu

// Snapshot the GL thread is drawing from. The direct buffers handed to Kotlin point into it, so
// it only changes inside acquireSnapshot, which that same thread calls. gTable is its chunk
// table (see Native.chunkTable), rebuilt when the held snapshot changes.
std::shared_ptr<const sfm::Snapshot> gHeld;
std::shared_ptr<const std::vector<sfm::Vertex>> gHeldPoints;
struct ChunkRecord {
  int32_t key, count;
  int64_t version;
  float model[16];
};
static_assert(sizeof(ChunkRecord) == 80, "Native.CHUNK_RECORD_BYTES");
std::vector<ChunkRecord> gTable;

void buildTable() {
  gTable.clear();
  if (!gHeld) return;
  gTable.reserve(1 + gHeld->dense.size());
  ChunkRecord r{};
  r.key = -1;
  r.count = gHeldPoints ? (int32_t)gHeldPoints->size() : 0;
  r.version = (int64_t)gHeld->pointsVersion;
  for (int i = 0; i < 4; i++) r.model[5 * i] = 1;
  gTable.push_back(r);
  for (const sfm::DenseChunk& c : gHeld->dense) {
    r.key = c.keyframe;
    r.count = (int32_t)c.v->size();
    r.version = (int64_t)c.version;
    std::memcpy(r.model, c.model, sizeof r.model);
    gTable.push_back(r);
  }
}

std::shared_ptr<sfm::Scanner> scanner() {
  std::lock_guard<std::mutex> lk(gMu);
  return gScanner;
}

std::shared_ptr<ScanLog> scanLog() {
  std::lock_guard<std::mutex> lk(gMu);
  return gLog;
}

// After processFrame: the frame, once (a scanner that has finished gives the last one again).
void logFrame(const sfm::Scanner& s, ScanLog* log, double timestamp) {
  if (!log || timestamp < 0) return;
  sfm::BundleFrame r = sfm::bundleFrame(s);
  if (r.frame < 0) return;
  std::lock_guard<std::mutex> lk(log->mu);
  if (!log->frames.empty() && log->frames.back().frame == r.frame) return;
  log->frames.push_back(std::move(r));
}

jfloatArray toArray(JNIEnv* env, const std::vector<float>& v) {
  jfloatArray a = env->NewFloatArray((jsize)v.size());
  if (a && !v.empty()) env->SetFloatArrayRegion(a, 0, (jsize)v.size(), v.data());
  return a;
}

inline uchar clamp8(int v) { return (uchar)(v < 0 ? 0 : v > 255 ? 255 : v); }

// The inertial status line (sfm::describe) goes to logcat about once per second of frame time,
// or every 30 frames when frames have no timestamp comparable with the IMU (then it reads
// "inertial off" or similar). Frames come from one thread; start/reset rearm it from another.
std::atomic<double> gLastStatusT{-1e9};
std::atomic<int> gFramesSinceStatus{0};

void resetStatusLog() {
  gLastStatusT = -1e9;
  gFramesSinceStatus = 0;
}

void maybeLogStatus(const sfm::Scanner& s, double timestamp) {
  const int frames = ++gFramesSinceStatus;
  const bool due = timestamp >= 0 ? timestamp - gLastStatusT.load() >= 1.0 : frames >= 30;
  if (!due) return;
  if (timestamp >= 0) gLastStatusT = timestamp;
  gFramesSinceStatus = 0;
  LOGI("%s", s.inertialSummary().c_str());
}

// Destroys a scanner on a thread of its own: its workers finish what they are doing first, and a
// solve of the whole map can take seconds. Callers are the UI and camera threads.
void retire(std::shared_ptr<sfm::Scanner> old) {
  if (old) std::thread([old = std::move(old)]() mutable { old.reset(); }).detach();
}

}  // namespace

extern "C" {

// imu: null for visual-only, else R_cam_imu (9, row-major), p_cam_imu (3), time offset (1) and
// the rolling-shutter readout of a frame in seconds (1, 0 when unknown: sfm::Config::readoutS).
// focusDiopters / focalLengthMm: sfm::Config's, 0 when unknown; informational (the per-capture
// lens calibration already gives the K for the locked focus).
// distortion: null for pinhole frames, else the frames' lens distortion about K, OpenCV order
// (k1 k2 p1 p2 k3): sfm::Config::distortion, which makes the scanner undistort every frame.
JNIEXPORT void JNICALL Java_app_sfmscan_Native_start(JNIEnv* env, jobject, jint w, jint h, jfloat fx,
                                                     jfloat fy, jfloat cx, jfloat cy,
                                                     jdoubleArray imu, jdouble focusDiopters,
                                                     jdouble focalLengthMm, jdoubleArray distortion) {
  sfm::Intrinsics K;
  K.fx = fx;
  K.fy = fy;
  K.cx = cx;
  K.cy = cy;
  sfm::Config cfg;
  cfg.focusDiopters = focusDiopters;
  cfg.focalLengthMm = focalLengthMm;
  cfg.controlOnly = true;
  cfg.mapper.enabled = true;
  cfg.mapper.revisitGate = false;
  cfg.relocWait = false;  // the camera thread never waits for the relocalisation worker
  if (distortion && env->GetArrayLength(distortion) >= 5) {
    env->GetDoubleArrayRegion(distortion, 0, 5, cfg.distortion);
  }
  if (imu && env->GetArrayLength(imu) >= 13) {
    jdouble v[13];
    env->GetDoubleArrayRegion(imu, 0, 13, v);
    cfg.imu.enabled = true;
    for (int i = 0; i < 9; i++) cfg.imu.R_cam_imu.val[i] = v[i];
    cfg.imu.p_cam_imu = cv::Vec3d(v[9], v[10], v[11]);
    cfg.imu.timeOffset = v[12];
    if (env->GetArrayLength(imu) >= 14) env->GetDoubleArrayRegion(imu, 13, 1, &cfg.readoutS);
  }
  auto s = std::make_shared<sfm::Scanner>(K, cv::Size(w, h), cfg);
  auto log = std::make_shared<ScanLog>();
  log->K = K;
  log->size = cv::Size(w, h);
  log->readoutS = cfg.readoutS;
  log->td = cfg.imu.timeOffset;
  log->R_cam_imu = cfg.imu.R_cam_imu;
  log->dense = cfg.dense;
  resetStatusLog();
  LOGI("start %dx%d f=%.1f,%.1f c=%.1f,%.1f imu %s, focus %.3f dpt, lens %.2f mm, "
       "distortion %g %g %g %g %g, readout %.2f ms",
       w, h, fx, fy, cx, cy, cfg.imu.enabled ? "on" : "off", cfg.focusDiopters, cfg.focalLengthMm,
       cfg.distortion[0], cfg.distortion[1], cfg.distortion[2], cfg.distortion[3], cfg.distortion[4],
       cfg.readoutS * 1e3);
  std::lock_guard<std::mutex> lk(gMu);
  gScanner.swap(s);
  gLog = std::move(log);
  gScanId++;
  retire(std::move(s));
}

// One YUV_420_888 camera frame. Returns the tracked features as (x, y, kind) triples.
// timestamp: seconds on the IMU clock before the time offset, negative if not comparable.
JNIEXPORT jfloatArray JNICALL Java_app_sfmscan_Native_processYuv(
    JNIEnv* env, jobject, jobject yBuf, jint yStride, jobject uBuf, jobject vBuf, jint uvRowStride,
    jint uvPixelStride, jint w, jint h, jfloat upX, jfloat upY, jfloat upZ, jdouble timestamp) {
  std::shared_ptr<sfm::Scanner> s = scanner();
  if (!s) return nullptr;
  const uchar* y = (const uchar*)env->GetDirectBufferAddress(yBuf);
  const uchar* u = (const uchar*)env->GetDirectBufferAddress(uBuf);
  const uchar* v = (const uchar*)env->GetDirectBufferAddress(vBuf);
  if (!y || !u || !v) return nullptr;
  const int hw = w / 2, hh = h / 2;
  // The last row of a plane may stop short of the full stride.
  const jlong needY = (jlong)(h - 1) * yStride + w;
  const jlong needUV = (jlong)(hh - 1) * uvRowStride + (jlong)(hw - 1) * uvPixelStride + 1;
  if (env->GetDirectBufferCapacity(yBuf) < needY || env->GetDirectBufferCapacity(uBuf) < needUV ||
      env->GetDirectBufferCapacity(vBuf) < needUV)
    return nullptr;

  sfm::FrameInput in;
  in.gray = cv::Mat(h, w, CV_8UC1, (void*)y, (size_t)yStride);  // the scanner copies what it keeps
  in.up = cv::Vec3d(upX, upY, upZ);
  in.timestamp = timestamp;
  in.colorHalf = [=] {
    cv::Mat bgr(hh, hw, CV_8UC3);
    for (int r = 0; r < hh; r++) {
      const uchar* y0 = y + (size_t)(2 * r) * yStride;
      const uchar* y1 = y0 + yStride;
      const uchar* ur = u + (size_t)r * uvRowStride;
      const uchar* vr = v + (size_t)r * uvRowStride;
      cv::Vec3b* out = bgr.ptr<cv::Vec3b>(r);
      for (int c = 0; c < hw; c++) {
        const int Y = (y0[2 * c] + y0[2 * c + 1] + y1[2 * c] + y1[2 * c + 1] + 2) >> 2;
        const int U = ur[c * uvPixelStride] - 128, V = vr[c * uvPixelStride] - 128;
        out[c] = cv::Vec3b(clamp8(Y + ((1814 * U) >> 10)), clamp8(Y - ((352 * U + 731 * V) >> 10)),
                           clamp8(Y + ((1436 * V) >> 10)));
      }
    }
    return bgr;
  };
  std::vector<float> overlay;
  s->processFrame(in, &overlay);
  logFrame(*s, scanLog().get(), timestamp);
  maybeLogStatus(*s, timestamp);
  return toArray(env, overlay);
}

// A YUV_420_888 frame (any strides) shrunk by a whole factor s into NV21 at (w/s) x (h/s): each
// output pixel is the mean of an s x s block (chroma: of the chroma plane's s x s block), so the
// result covers the same field of view, pixel for pixel, as a camera stream at that size: x_out =
// x_in / s with pixel centres at +0.5. `out` is a direct buffer of (w/s)(h/s)3/2 bytes.
JNIEXPORT jboolean JNICALL Java_app_sfmscan_Native_downscaleYuv(
    JNIEnv* env, jobject, jobject yBuf, jint yStride, jobject uBuf, jobject vBuf, jint uvRowStride,
    jint uvPixelStride, jint w, jint h, jint s, jobject outBuf) {
  const uchar* y = (const uchar*)env->GetDirectBufferAddress(yBuf);
  const uchar* u = (const uchar*)env->GetDirectBufferAddress(uBuf);
  const uchar* v = (const uchar*)env->GetDirectBufferAddress(vBuf);
  uchar* out = (uchar*)env->GetDirectBufferAddress(outBuf);
  if (!y || !u || !v || !out || s < 1 || w % (2 * s) || h % (2 * s)) return JNI_FALSE;
  const int ow = w / s, oh = h / s, cw = ow / 2, ch = oh / 2;
  const jlong needY = (jlong)(h - 1) * yStride + w;
  const jlong needUV = (jlong)(h / 2 - 1) * uvRowStride + (jlong)(w / 2 - 1) * uvPixelStride + 1;
  if (env->GetDirectBufferCapacity(yBuf) < needY || env->GetDirectBufferCapacity(uBuf) < needUV ||
      env->GetDirectBufferCapacity(vBuf) < needUV ||
      env->GetDirectBufferCapacity(outBuf) < (jlong)ow * oh * 3 / 2)
    return JNI_FALSE;
  const int n = s * s, half = n / 2;
  for (int r = 0; r < oh; r++) {
    uchar* o = out + (size_t)r * ow;
    for (int c = 0; c < ow; c++) {
      int sum = 0;
      for (int dy = 0; dy < s; dy++) {
        const uchar* p = y + (size_t)(r * s + dy) * yStride + (size_t)c * s;
        for (int dx = 0; dx < s; dx++) sum += p[dx];
      }
      o[c] = (uchar)((sum + half) / n);
    }
  }
  uchar* vu = out + (size_t)ow * oh;
  for (int r = 0; r < ch; r++) {
    for (int c = 0; c < cw; c++) {
      int su = 0, sv = 0;
      for (int dy = 0; dy < s; dy++) {
        const size_t row = (size_t)(r * s + dy) * uvRowStride;
        for (int dx = 0; dx < s; dx++) {
          const size_t at = row + (size_t)(c * s + dx) * uvPixelStride;
          su += u[at];
          sv += v[at];
        }
      }
      vu[(size_t)r * ow + 2 * c] = (uchar)((sv + half) / n);
      vu[(size_t)r * ow + 2 * c + 1] = (uchar)((su + half) / n);
    }
  }
  return JNI_TRUE;
}

// Copies a YUV 4:2:0 frame between two sets of planes with their own strides (the camera's frame
// into a video encoder's input image).
JNIEXPORT jboolean JNICALL Java_app_sfmscan_Native_copyYuv(
    JNIEnv* env, jobject, jobject sy, jint syStride, jobject su, jobject sv, jint scStride, jint scPix,
    jobject dy, jint dyStride, jobject du, jobject dv, jint dcStride, jint dcPix, jint w, jint h) {
  const uchar* a[3] = {(const uchar*)env->GetDirectBufferAddress(sy), (const uchar*)env->GetDirectBufferAddress(su),
                       (const uchar*)env->GetDirectBufferAddress(sv)};
  uchar* b[3] = {(uchar*)env->GetDirectBufferAddress(dy), (uchar*)env->GetDirectBufferAddress(du),
                 (uchar*)env->GetDirectBufferAddress(dv)};
  for (int i = 0; i < 3; i++)
    if (!a[i] || !b[i]) return JNI_FALSE;
  const jobject src[3] = {sy, su, sv}, dst[3] = {dy, du, dv};
  const int cw = w / 2, ch = h / 2;
  if (env->GetDirectBufferCapacity(src[0]) < (jlong)(h - 1) * syStride + w ||
      env->GetDirectBufferCapacity(dst[0]) < (jlong)(h - 1) * dyStride + w)
    return JNI_FALSE;
  for (int i = 1; i < 3; i++)
    if (env->GetDirectBufferCapacity(src[i]) < (jlong)(ch - 1) * scStride + (jlong)(cw - 1) * scPix + 1 ||
        env->GetDirectBufferCapacity(dst[i]) < (jlong)(ch - 1) * dcStride + (jlong)(cw - 1) * dcPix + 1)
      return JNI_FALSE;
  for (int r = 0; r < h; r++) std::memcpy(b[0] + (size_t)r * dyStride, a[0] + (size_t)r * syStride, w);
  for (int i = 1; i < 3; i++)
    for (int r = 0; r < ch; r++) {
      const uchar* p = a[i] + (size_t)r * scStride;
      uchar* q = b[i] + (size_t)r * dcStride;
      if (scPix == 1 && dcPix == 1) {
        std::memcpy(q, p, cw);
      } else {
        for (int c = 0; c < cw; c++) q[(size_t)c * dcPix] = p[(size_t)c * scPix];
      }
    }
  return JNI_TRUE;
}

// One RGBA bitmap frame, for replaying recorded frames through the pipeline.
JNIEXPORT jfloatArray JNICALL Java_app_sfmscan_Native_processBitmap(JNIEnv* env, jobject,
                                                                    jobject bitmap, jfloat upX,
                                                                    jfloat upY, jfloat upZ,
                                                                    jdouble timestamp) {
  std::shared_ptr<sfm::Scanner> s = scanner();
  if (!s) return nullptr;
  AndroidBitmapInfo info;
  void* px = nullptr;
  if (AndroidBitmap_getInfo(env, bitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS ||
      info.format != ANDROID_BITMAP_FORMAT_RGBA_8888 ||
      AndroidBitmap_lockPixels(env, bitmap, &px) != ANDROID_BITMAP_RESULT_SUCCESS)
    return nullptr;
  const cv::Mat rgba((int)info.height, (int)info.width, CV_8UC4, px, info.stride);
  sfm::FrameInput in;
  cv::cvtColor(rgba, in.gray, cv::COLOR_RGBA2GRAY);
  in.up = cv::Vec3d(upX, upY, upZ);
  in.timestamp = timestamp;
  in.colorHalf = [&rgba] {
    cv::Mat half, bgr;
    cv::resize(rgba, half, cv::Size(rgba.cols / 2, rgba.rows / 2), 0, 0, cv::INTER_AREA);
    cv::cvtColor(half, bgr, cv::COLOR_RGBA2BGR);
    return bgr;
  };
  std::vector<float> overlay;
  s->processFrame(in, &overlay);
  AndroidBitmap_unlockPixels(env, bitmap);
  maybeLogStatus(*s, timestamp);
  return toArray(env, overlay);
}

// The control points of the last processed frame (sfm::Scanner::controlMarks), from the thread that
// feeds frames. 7 values of sfm::ControlStatus (expected, searched, found, median offset in pixels,
// rejoined, merged, corrections), then 6 per point: kind (sfm::ControlMark::Kind), where the map
// puts it (x, y), where it was found (x, y), confidence. Of points not recognised in this frame
// that would be drawn on top of each other or of a recognised one, only one is listed.
JNIEXPORT jfloatArray JNICALL Java_app_sfmscan_Native_controlMarks(JNIEnv* env, jobject) {
  std::shared_ptr<sfm::Scanner> s = scanner();
  if (!s) return nullptr;
  const sfm::ControlStatus c = s->controlStatus();
  static int builds = 0;
  if (c.meshBuilds != builds && (builds = c.meshBuilds) % 10 == 0)
    LOGI("surface: rebuild %d, %d corners, %.0f ms", c.meshBuilds, c.meshCorners, c.meshMs);
  const std::vector<sfm::ControlMark>& m = s->controlMarks();
  std::vector<float> v = {(float)c.expected, (float)c.searched, (float)c.found,      (float)c.offsetPx,
                          (float)c.rejoined, (float)c.merged,   (float)c.corrections};
  v.reserve(v.size() + 6 * m.size());
  constexpr int kCell = 6, kNx = 1024;
  std::vector<char> used(kNx * kNx, 0);
  auto cell = [](const cv::Point2f& p) {
    return std::min(kNx - 1, std::max(0, (int)(p.y / kCell))) * kNx + std::min(kNx - 1, std::max(0, (int)(p.x / kCell)));
  };
  for (int pass = 0; pass < 2; pass++)
    for (const sfm::ControlMark& k : m) {
      const bool seen = k.kind != sfm::ControlMark::Missed && k.kind != sfm::ControlMark::Unchecked;
      if (seen != (pass == 0)) continue;
      char& u = used[cell(k.found)];
      if (!seen && u) continue;
      u = 1;
      v.insert(v.end(), {(float)k.kind, k.at.x, k.at.y, k.found.x, k.found.y, k.confidence});
    }
  return toArray(env, v);
}

// The opaque triangles in view in the last processed frame: x, y of three corners each.
JNIEXPORT jfloatArray JNICALL Java_app_sfmscan_Native_meshInView(JNIEnv* env, jobject) {
  std::shared_ptr<sfm::Scanner> s = scanner();
  if (!s) return nullptr;
  std::vector<float> v;
  for (const cv::Point2f& p : s->meshInView()) v.insert(v.end(), {p.x, p.y});
  return toArray(env, v);
}

// Inertial samples straight from the sensor thread: seconds, device axes.
JNIEXPORT void JNICALL Java_app_sfmscan_Native_addGyro(JNIEnv*, jobject, jdouble t, jfloat x,
                                                       jfloat y, jfloat z) {
  if (std::shared_ptr<sfm::Scanner> s = scanner()) s->addGyro(t, cv::Vec3d(x, y, z));
  if (std::shared_ptr<ScanLog> log = scanLog()) {
    std::lock_guard<std::mutex> lk(log->mu);
    log->gyro.push_back({t, cv::Vec3d(x, y, z)});
  }
}

JNIEXPORT void JNICALL Java_app_sfmscan_Native_addAccel(JNIEnv*, jobject, jdouble t, jfloat x,
                                                        jfloat y, jfloat z) {
  if (std::shared_ptr<sfm::Scanner> s = scanner()) s->addAccel(t, cv::Vec3d(x, y, z));
}

JNIEXPORT void JNICALL Java_app_sfmscan_Native_finish(JNIEnv*, jobject) {
  if (std::shared_ptr<sfm::Scanner> s = scanner()) s->finish();
}

JNIEXPORT void JNICALL Java_app_sfmscan_Native_reset(JNIEnv*, jobject) {
  std::shared_ptr<sfm::Scanner> old;
  {
    std::lock_guard<std::mutex> lk(gMu);
    old.swap(gScanner);
    gLog.reset();
    gScanId++;
  }
  resetStatusLog();
  retire(std::move(old));
}

// out: state (sfm::State, 0-4 including Coasting), keyframes, sparse points, dense points,
// tracks, mapped tracks, dense queue, inertial state (sfm::InertialState).
JNIEXPORT jboolean JNICALL Java_app_sfmscan_Native_status(JNIEnv* env, jobject, jintArray out) {
  std::shared_ptr<sfm::Scanner> s = scanner();
  if (!s || env->GetArrayLength(out) < 8) return JNI_FALSE;
  const sfm::Status st = s->status();
  const jint v[8] = {(jint)st.state, st.keyframes, st.sparsePoints, st.densePoints,
                     st.tracks,      st.mapped,    st.denseQueue,   (jint)st.inertial};
  env->SetIntArrayRegion(out, 0, 8, v);
  return JNI_TRUE;
}

// sfm::describe of the inertial status (the logcat line), for the on-screen status; null when
// no scan is running.
JNIEXPORT jstring JNICALL Java_app_sfmscan_Native_inertialSummary(JNIEnv* env, jobject) {
  std::shared_ptr<sfm::Scanner> s = scanner();
  if (!s) return nullptr;
  return env->NewStringUTF(s->inertialSummary().c_str());
}

// Pins the latest snapshot for drawing. meta: sparse point count, line vertex count, centre xyz,
// radius, up xyz, point spacing, metric (1 when the coordinates are metres). Returns an id that
// changes with every snapshot (the scan in the high 32 bits).
JNIEXPORT jlong JNICALL Java_app_sfmscan_Native_acquireSnapshot(JNIEnv* env, jobject,
                                                                jfloatArray meta) {
  std::shared_ptr<sfm::Scanner> s;
  jlong scanId;
  {
    std::lock_guard<std::mutex> lk(gMu);
    s = gScanner;
    scanId = gScanId;
  }
  jfloat m[11] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0};
  if (!s) {
    gHeld.reset();
    gHeldPoints.reset();
    gTable.clear();
    if (env->GetArrayLength(meta) >= 11) env->SetFloatArrayRegion(meta, 0, 11, m);
    return scanId << 32;
  }
  std::shared_ptr<const sfm::Snapshot> snap = s->snapshot();
  if (snap != gHeld) {
    gHeld = std::move(snap);
    gHeldPoints = gHeld->points;
    buildTable();
  }
  m[0] = gHeldPoints ? (jfloat)gHeldPoints->size() : 0.f;
  m[1] = (jfloat)gHeld->lines.size();
  for (int i = 0; i < 3; i++) {
    m[2 + i] = gHeld->center[i];
    m[6 + i] = gHeld->up[i];
  }
  m[5] = gHeld->radius;
  m[9] = gHeld->pointSpacing;
  m[10] = gHeld->metric ? 1.f : 0.f;
  if (env->GetArrayLength(meta) >= 11) env->SetFloatArrayRegion(meta, 0, 11, m);
  return (scanId << 32) | (jlong)(gHeld->version & 0xffffffffu);
}

JNIEXPORT jobject JNICALL Java_app_sfmscan_Native_chunkTable(JNIEnv* env, jobject) {
  if (gTable.empty()) return nullptr;
  return env->NewDirectByteBuffer((void*)gTable.data(), (jlong)(gTable.size() * sizeof(ChunkRecord)));
}

JNIEXPORT jobject JNICALL Java_app_sfmscan_Native_chunkBuffer(JNIEnv* env, jobject, jint i) {
  if (!gHeld || i < 0 || (size_t)i >= gTable.size()) return nullptr;
  const std::vector<sfm::Vertex>* v = i == 0 ? gHeldPoints.get() : gHeld->dense[(size_t)i - 1].v.get();
  if (!v || v->empty()) return nullptr;
  return env->NewDirectByteBuffer((void*)v->data(), (jlong)(v->size() * sizeof(sfm::Vertex)));
}

// Vertex data of the pinned snapshot: 16 bytes each, float xyz then RGBA bytes.
JNIEXPORT jobject JNICALL Java_app_sfmscan_Native_pointsBuffer(JNIEnv* env, jobject) {
  if (!gHeldPoints || gHeldPoints->empty()) return nullptr;
  return env->NewDirectByteBuffer((void*)gHeldPoints->data(),
                                  (jlong)(gHeldPoints->size() * sizeof(sfm::Vertex)));
}

JNIEXPORT jobject JNICALL Java_app_sfmscan_Native_linesBuffer(JNIEnv* env, jobject) {
  if (!gHeld || gHeld->lines.empty()) return nullptr;
  return env->NewDirectByteBuffer((void*)gHeld->lines.data(),
                                  (jlong)(gHeld->lines.size() * sizeof(sfm::Vertex)));
}

// The pinned snapshot's surface: opaque triangles, three sfm::MeshVertex each, in world coordinates.
JNIEXPORT jobject JNICALL Java_app_sfmscan_Native_meshBuffer(JNIEnv* env, jobject) {
  if (!gHeld || !gHeld->mesh || gHeld->mesh->empty()) return nullptr;
  return env->NewDirectByteBuffer((void*)gHeld->mesh->data(), (jlong)(gHeld->mesh->size() * sizeof(sfm::MeshVertex)));
}

// The keyframe whose image is at each place of the surface's textures (sfm::Snapshot::photos), -1 none.
JNIEXPORT jintArray JNICALL Java_app_sfmscan_Native_meshPhotos(JNIEnv* env, jobject) {
  std::vector<jint> k;
  if (gHeld)
    for (const sfm::Snapshot::Photo& p : gHeld->photos) k.push_back(p.jpeg && !p.jpeg->empty() ? p.keyframe : -1);
  jintArray a = env->NewIntArray((jsize)k.size());
  if (a && !k.empty()) env->SetIntArrayRegion(a, 0, (jsize)k.size(), k.data());
  return a;
}

// Writes that image into the direct buffer `to`, width x height, 16 bits a pixel (RGB 565).
JNIEXPORT jboolean JNICALL Java_app_sfmscan_Native_meshPhoto(JNIEnv* env, jobject, jint i, jint width, jint height, jobject to) {
  void* d = env->GetDirectBufferAddress(to);
  if (!d || !gHeld || i < 0 || (size_t)i >= gHeld->photos.size() || env->GetDirectBufferCapacity(to) < (jlong)width * height * 2) return JNI_FALSE;
  const auto jpeg = gHeld->photos[i].jpeg;
  if (!jpeg || jpeg->empty()) return JNI_FALSE;
  cv::Mat img = cv::imdecode(*jpeg, cv::IMREAD_COLOR);
  if (img.empty()) return JNI_FALSE;
  if (img.cols != width || img.rows != height) cv::resize(img, img, cv::Size(width, height));
  cv::Mat out(height, width, CV_8UC2, d);
  cv::cvtColor(img, out, cv::COLOR_BGR2BGR565);
  return JNI_TRUE;
}

JNIEXPORT jlong JNICALL Java_app_sfmscan_Native_meshVersion(JNIEnv*, jobject) {
  return gHeld ? (jlong)gHeld->meshVersion : 0;
}

// The finished scan's capture bundle (sfm::writeBundle) into outDir, which must exist, from the
// recording in recDir (its frames.csv lists the recorded frames; their images are the caller's to
// add as capture/). Waits for the scanner's last solves first. progress: an
// app.sfmscan.Native.BundleProgress, called on this thread with (fraction, stage); fraction < 0
// while the length is unknown. Returns the summary; throws on failure.
JNIEXPORT jstring JNICALL Java_app_sfmscan_Native_buildBundle(JNIEnv* env, jobject, jstring jrec, jstring jout,
                                                               jobject progress) {
  auto str = [&](jstring j) {
    const char* c = env->GetStringUTFChars(j, nullptr);
    std::string v(c ? c : "");
    if (c) env->ReleaseStringUTFChars(j, c);
    return v;
  };
  const std::string rec = str(jrec), out = str(jout);
  jmethodID update = nullptr;
  if (progress) update = env->GetMethodID(env->GetObjectClass(progress), "update", "(FLjava/lang/String;)V");
  auto report = [&](double f, const char* stage) {
    if (!update || env->ExceptionCheck()) return;
    jstring js = env->NewStringUTF(stage);
    env->CallVoidMethod(progress, update, (jfloat)f, js);
    env->DeleteLocalRef(js);
  };
  auto fail = [&](const std::string& why) {
    if (!env->ExceptionCheck()) env->ThrowNew(env->FindClass("java/lang/RuntimeException"), why.c_str());
    return (jstring) nullptr;
  };
  std::shared_ptr<sfm::Scanner> s;
  std::shared_ptr<ScanLog> log;
  {
    std::lock_guard<std::mutex> lk(gMu);
    s = gScanner;
    log = gLog;
  }
  if (!s || !log) return fail("no scan");
  report(-1, "Finishing the map");
  if (s->status().state != sfm::State::Finished) s->finish();  // the app's stop has called it
  s->waitIdle();
  sfm::BundleInput in;
  in.recording = rec;
  in.K = log->K;
  in.size = log->size;
  in.readoutS = log->readoutS;
  in.R_cam_imu = log->R_cam_imu;
  in.td = log->td;
  in.dense = log->dense;
  if (!sfm::readRecordedFrames(rec, &in.frameT, &in.images)) return fail("no frames in " + rec + "/frames.csv");
  sfm::readRecordedVideo(rec, &in.video);  // none: the bundle keeps the images
  {
    std::lock_guard<std::mutex> lk(log->mu);
    in.frames = log->frames;
    in.gyro = log->gyro;
  }
  report(-1, "Checking for revisited places");
  const auto closure = s->correctTrajectory(in.frames);
  LOGI("loop closure: %d scale windows, %d matched pairs, %d tracks (%d held out), %.2f -> %.2f px, %s",
       closure.windows, closure.pairs, closure.tracks, closure.held, closure.before, closure.after,
       closure.delta.empty() ? "kept original" : "applied");
  in.end = sfm::bundleEnd(*s);
  std::sort(in.gyro.begin(), in.gyro.end(), [](const sfm::BundleGyro& a, const sfm::BundleGyro& b) { return a.t < b.t; });
  sfm::BundleSummary sum;
  std::string err;
  const auto t0 = std::chrono::steady_clock::now();
  const bool ok = sfm::writeBundle(in, out, [&](double f, const char* stage) { report(f, stage); }, &sum, &err);
  if (env->ExceptionCheck()) return nullptr;
  if (!ok) return fail(err);
  LOGI("bundle %s in %.1f s: %s", out.c_str(), std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
       sum.text().c_str());
  return env->NewStringUTF(sum.text().c_str());
}

JNIEXPORT jboolean JNICALL Java_app_sfmscan_Native_savePly(JNIEnv* env, jobject, jstring jpath) {
  std::shared_ptr<sfm::Scanner> s = scanner();
  if (!s) return JNI_FALSE;
  const char* c = env->GetStringUTFChars(jpath, nullptr);
  const std::string path(c ? c : "");
  if (c) env->ReleaseStringUTFChars(jpath, c);
  return s->savePly(path) ? JNI_TRUE : JNI_FALSE;
}

}  // extern "C"
