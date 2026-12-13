// The scenario suite: a fixed list of synthetic runs, a compact table, and a non-zero exit when a
// threshold is missed.
//
//   sfm_host suite [--cache DIR] [-j N] [--only NAME,NAME...] [--out DIR] [--list] [--group room]
//
// --group room runs the room-scale scenarios instead (S0 of the streaming whole-scene design):
// a separate list and table that gates nothing (exit 0); the default list is unchanged.
//
// Visual thresholds always apply: they guard today's visual-only accuracy. Inertial thresholds
// apply once VIO is live, i.e. as soon as any scenario reaches InertialState::Metric; from then on
// every scenario marked "expect metric" must reach it too. Whatever the excitation, a scanner
// that claims Metric must have its scale within kClaimScalePct.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "scenario.hpp"

namespace {

using scenario::Result;
using scenario::Spec;
using synth::Profile;

// ---- Inertial thresholds (apply once the scanner reports Metric) --------------------------
// Scale: monocular VIO on clean frames and a phone-grade IMU should land within 1-3% (published
// systems on EuRoC); 5% leaves room for 10-second clips while still catching the usual bugs
// (gravity sign, extrinsic or time-offset mistakes give 10% or worse). A metric claim worse
// than 10% is wrong in any scenario, however little the phone moved.
constexpr double kScalePct = 5.0;
constexpr double kClaimScalePct = 10.0;
// Gravity: initialisation normally gets it within a degree; 2 degrees is visible as a tilted floor.
constexpr double kGravDeg = 2.0;
// Time to Metric after the first frame, for motion with enough excitation (VIO initialisers need
// 1-2 s of translation; the 4 s allows for the visual bootstrap first).
constexpr double kMetricTimeS = 4.0;
// Blackout of 1 s: the pose must keep moving through it. Dead reckoning from good estimates
// drifts 1-3 cm per second on this IMU (selfcheck section 5); 10 cm allows for velocity and
// bias estimates that are a few times worse than that.
constexpr double kDriftMm = 100.0;
constexpr int kReacqFrames = 15;  // and the map must be tracked again within half a second

struct Thresholds {
  // Visual (always): similarity-aligned errors and robustness.
  double camMm = 0, sparseMm = 0, denseMm = 0;
  int maxLost = 0, minKf = 0;
  int reacqVisual = -1;  // blackout: frames until the map is tracked again (visual-only scanner)
  // Inertial (once VIO is live).
  bool expectMetric = true;
  double metricTimeS = kMetricTimeS;  // from the first frame
  double scalePct = kScalePct, gravDeg = kGravDeg;
  double ateMm = 30, surfMm = 10;
  int metricDrops = 0;  // times the scenario must leave Metric (a withdrawn claim); < 0: not checked
};

struct Entry {
  Spec spec;
  Thresholds th;
  std::string what;
};

Spec base(const char* name, Profile p, double excitation = -1) {
  Spec s;
  s.name = name;
  s.motion.profile = p;
  s.motion.excitation = excitation;
  return s;
}

std::vector<Entry> scenarios() {
  std::vector<Entry> v;
  // Visual limits: camera mm, sparse mm, dense mm, lost frames, minimum keyframes, and for a
  // blackout the frames until the map is tracked again. Each is the value the visual-only
  // scanner measured (Dec 2026, shown in the comment) plus about 30% and a small absolute margin,
  // so a real regression trips them and run-to-run noise does not.
  auto add = [&](Spec s, Thresholds t, const char* what) { v.push_back({s, t, what}); };
  auto vis = [](double cam, double sparse, double dense, int lost, int kf, int reacq = -1) {
    Thresholds t;
    t.camMm = cam;
    t.sparseMm = sparse;
    t.denseMm = dense;
    t.maxLost = lost;
    t.minKf = kf;
    t.reacqVisual = reacq;
    return t;
  };
  Thresholds t;
  {
    Spec s = base("legacy-vo", Profile::Legacy);
    s.imu = false;
    // 0.64 / 4.0 / 2.8 mm, 39 kf (0.5 / 3.9 / 2.5 with --raw-frames, i.e. the old harness exactly)
    add(s, vis(0.9, 5.0, 3.5, 0, 30), "the original orbit, visual only: guards the old accuracy");
  }
  add(base("gentle", Profile::Gentle), vis(0.6, 5.5, 6.5, 0, 30), "slow orbit, 0.3 m/s^2");  // 0.29/4.0/4.7, 38
  {
    Spec s = base("gentle-land", Profile::Gentle);
    s.motion.portrait = false;
    add(s, vis(1.0, 6.0, 8.0, 0, 25), "landscape");  // 0.55/4.6/6.1, 33
  }
  t = vis(1.5, 4.5, 3.5, 0, 48);  // 0.94/2.9/2.2, 64
  t.ateMm = 40;
  add(base("energetic", Profile::Energetic), t, "fast orbit, 1.2 m/s^2, 0.45-0.75 m");
  t = vis(3.0, 8.5, 9.0, 0, 52);  // 2.06/6.3/6.5, 70
  t.ateMm = 60;
  t.surfMm = 15;
  add(base("walk", Profile::Walk), t, "walking at 1.15 m, step bob, 3 rad/s wrist turns");
  t = vis(1.5, 7.0, 10.0, 0, 30);  // 1.01/5.4/7.4, 40
  t.metricTimeS = 5.5;
  add(base("rotfirst", Profile::RotateFirst), t, "2 s of panning on the spot first");
  t = vis(0.6, 5.5, 8.5, 0, 24);  // 0.30/4.1/6.3, 31
  t.metricTimeS = 5.5;
  add(base("still", Profile::StillStart), t, "held still for 1.5 s first");
  t = vis(0.6, 5.5, 6.5, 0, 28);  // 0.29/3.7/3.8, 37 and 0.29/3.7/4.3, 38
  t.expectMetric = false;
  add(base("gentle-x0.05", Profile::Gentle, 0.05), t, "almost no excitation: scale barely observable");
  add(base("gentle-x0.15", Profile::Gentle, 0.15), t, "weak excitation");
  add(base("gentle-x1.0", Profile::Gentle, 1.0), vis(1.0, 5.0, 6.0, 0, 32), "strong excitation");  // 0.57/3.5/4.1, 43
  {
    Spec s = base("gentle-poor", Profile::Gentle);
    s.noise = synth::ImuNoise::poor();
    s.noiseName = "poor";
    t = vis(0.6, 5.5, 6.5, 0, 30);
    t.scalePct = 8;
    t.ateMm = 45;
    add(s, t, "3x noise, 3x bias");
  }
  {
    Spec s = base("gentle-black", Profile::Gentle);
    s.blackA = 150;
    s.blackB = 180;
    add(s, vis(0.6, 5.5, 7.0, 30, 26, 5), "1 s blackout mid-orbit");  // 0.26/4.1/5.2, 35, reacq 0
  }
  {
    Spec s = base("walk-black", Profile::Walk);
    s.blackA = 150;
    s.blackB = 180;
    t = vis(4.5, 8.5, 9.0, 30, 48, 5);  // 3.32/6.1/6.3, 64, reacq 0
    t.ateMm = 80;
    t.surfMm = 20;
    add(s, t, "1 s blackout while walking");
  }
  {
    // Held still for 29 s after 10 s of orbit, the last second of it blacked out. No keyframes
    // while still: the velocity must not be left to integrate accelerometer error (it reached
    // 0.1-0.3 m/s and coasted 110-375 mm through the blackout before the visual velocity update).
    Spec s = base("gentle-hold", Profile::Gentle);  // 0.44/3.6/3.8, 39, reacq 0
    s.motion.duration = 42;
    s.motion.holdAt = 10;
    s.motion.holdFor = 30;
    s.blackA = 1155;
    s.blackB = 1185;
    add(s, vis(0.6, 5.0, 5.5, 30, 30, 5), "still for 29 s after 10 s of orbit, then a 1 s blackout");
  }
  {
    // A wrong Metric claim: once Metric with 20 keyframes (about 8 s) the map is scaled by 0.65,
    // as a bad alignment would leave it. The refinements must withdraw the claim (once) and the
    // re-alignment must bring the scale back within the usual 5%.
    Spec s = base("gentle-wrong", Profile::Gentle);  // 0.40/3.7/3.9, 40
    s.motion.duration = 16;
    s.scaleError = 0.65;
    t = vis(0.6, 5.0, 5.5, 0, 30);
    t.metricDrops = 1;
    add(s, t, "Metric claimed at 0.65x the true scale after 8 s: withdrawn and re-aligned");
  }
  {
    Spec s = base("gentle-td15", Profile::Gentle);
    s.td = 0.015;
    add(s, vis(0.6, 5.5, 6.5, 0, 30), "unknown 15 ms camera-IMU offset");
  }
  {
    Spec s = base("gentle-async", Profile::Gentle);
    s.accelRate = 197;
    s.accelPhase = 0.0017;
    s.jitter = true;
    s.td = 0.005;
    add(s, vis(0.6, 5.5, 6.5, 0, 30), "accel at 197 Hz between gyro ticks, bursty late delivery, td 5 ms");
  }
  {
    // Frames with the Pixel main lens's factory distortion (distortion correction off): the
    // scanner undistorts them at input (Config::distortion) and must do as well as on gentle.
    Spec s = base("gentle-raw", Profile::Gentle);
    const double d[5] = {0.09572, -0.16983, 0, 0, 0.11538};
    for (int i = 0; i < 5; i++) s.distortion[i] = d[i];
    add(s, vis(0.6, 5.5, 6.5, 0, 30), "frames with lens distortion, undistorted at input");
  }
  {
    Spec s = base("gentle-extr", Profile::Gentle);
    s.perturbDeg = 1.0;
    s.perturbMm = 5.0;
    t = vis(0.6, 5.5, 6.5, 0, 30);
    t.scalePct = 6;
    add(s, t, "extrinsics given 1 deg and 5 mm off");
  }
  return v;
}

// S4a's acceptance (brief s4a3), run with SFM_MAPPER=1: gentle-wrong as in the suite and its
// x1.5 variant, which must end within 5% of the true scale (by withdrawal or by the mapper).
// Not in the default suite.
std::vector<Entry> mapperScenarios() {
  std::vector<Entry> v;
  for (const Entry& e : scenarios())
    if (e.spec.name == "gentle-wrong") {
      Entry w = e;
      w.th.metricDrops = -1;  // the mapper may repair it without a withdrawal
      v.push_back(w);
      Entry x = w;
      x.spec.name = "gentle-wrong15";
      x.spec.scaleError = 1.5;
      x.what = "Metric claimed at 1.5x the true scale after 8 s: withdrawn and re-aligned, or repaired by the mapper";
      v.push_back(x);
    }
  return v;
}

// Room-scale scenarios (synth::makeRoomScene): measurement only, no thresholds yet. The current
// system is expected to do poorly on some; their numbers are the baseline later stages beat.
std::vector<Entry> roomScenarios() {
  std::vector<Entry> v;
  auto room = [&](const char* name, Profile p, double dur, int scene, const char* what) {
    Spec s = base(name, p);
    s.scene = scene;
    s.motion.duration = dur;
    v.push_back({s, Thresholds(), what});
    return &v.back().spec;
  };
  room("roomloop", Profile::RoomLoop, 90, synth::kRoom, "twice round the room facing in, 90 s");
  room("roomloop-1lap", Profile::RoomLoop, 45, synth::kRoom, "once round (the seen-once reference)")->motion.sweepDeg = 360;
  room("roomloop-bias", Profile::RoomLoop, 90, synth::kRoom, "roomloop, accel bias +(0.12, -0.15, 0.10) m/s^2")
      ->accelBiasExtra = cv::Vec3d(0.12, -0.15, 0.10);
  {
    Spec* s = room("roomloop-td", Profile::RoomLoop, 90, synth::kRoom, "roomloop, true td 30 ms, told 0");
    s->td = 0.030;
  }
  room("roomloop-x0.15", Profile::RoomLoop, 90, synth::kRoom, "roomloop, weak excitation 0.15 m/s^2")->motion.excitation = 0.15;
  room("excursion", Profile::Excursion, 110, synth::kRoom, "corner A 20 s, far side 60 s, back to A");
  room("pans", Profile::Pans, 60, synth::kRoom, "slow back-and-forth over one wall");
  room("blank-return", Profile::BlankReturn, 50, synth::kRoomBlank, "corner A 20 s, 10 s on a plain panel, back to A");
  room("blank-far", Profile::BlankFar, 120, synth::kRoomBlank, "A, far side 60 s, plain panel 10 s, back to A (> 60 s old)");
  room("trap", Profile::Trap, 55, synth::kRoomTrap, "station 1, plain panel, then only its identical twin");
  room("trap-blinds", Profile::TrapBlinds, 55, synth::kRoomTrap, "station 1, plain panel, then the twin's blinds alone");
  // Twins for S2.5's second defence (review M1): the crossing to the turned station is blacked out.
  auto blackout = [](Spec* s, double a, double b) {
    s->blackA = (int)std::lround(a * s->fps);
    s->blackB = (int)std::lround(b * s->fps);
  };
  blackout(room("trap-3q", Profile::Trap3Q, 52, synth::kRoomTwin, "twin mural in three quadrants, after a 10 s blackout"), 24, 34);
  blackout(room("twin-short", Profile::TwinShort, 44, synth::kRoomTwin, "full-view twin mural, after a 2 s blackout"), 24, 26);
  blackout(room("twin-long", Profile::TwinLong, 48, synth::kRoomTwin, "full-view twin mural, after a 6 s blackout"), 24, 30);
  return v;
}

std::string cell(double v, const char* f, bool bad) {
  char b[32];
  std::snprintf(b, sizeof b, f, v);
  return std::string(b) + (bad ? "*" : " ");
}
std::string dash(int w) { return std::string(w - 2 > 0 ? w - 2 : 0, ' ') + "- "; }

int runRoomGroup(const std::vector<Entry>& sel, const std::string& cache, int jobs, const std::string& outRoot) {
  const auto t0 = std::chrono::steady_clock::now();
  std::printf("room scenarios: %zu runs, frame cache %s, %d at a time (measurement only, nothing gated)\n", sel.size(),
              cache.c_str(), jobs);
  std::fflush(stdout);
  {
    std::vector<Spec> need;
    std::set<std::string> seen;
    for (const Entry& e : sel) {
      char key[160];
      std::snprintf(key, sizeof key, "%d %d %.4f %.3f %.3f %d", (int)e.spec.motion.profile, (int)e.spec.motion.portrait,
                    synth::Trajectory(e.spec.motion).excitation(), e.spec.motion.duration, e.spec.motion.sweepDeg,
                    e.spec.scene);
      if (seen.insert(key).second) need.push_back(e.spec);
    }
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (int j = 0; j < jobs; j++)
      pool.emplace_back([&] {
        for (size_t i; (i = next++) < need.size();) scenario::ensureFrames(need[i], cache, true);
      });
    for (auto& th : pool) th.join();
  }
  std::vector<Result> res(sel.size());
  {
    std::atomic<size_t> next{0};
    std::mutex mu;
    std::vector<std::thread> pool;
    for (int j = 0; j < jobs; j++)
      pool.emplace_back([&] {
        for (size_t i; (i = next++) < sel.size();) {
          scenario::Options o;
          o.cacheDir = cache;
          o.verbose = false;
          if (!outRoot.empty()) o.outDir = outRoot + "/" + sel[i].spec.name;
          res[i] = scenario::run(sel[i].spec, o);
          std::lock_guard<std::mutex> lk(mu);
          std::printf("  done %-14s %5.1f s\n", sel[i].spec.name.c_str(), res[i].wallS);
          std::fflush(stdout);
        }
      });
    for (auto& th : pool) th.join();
  }
  std::printf("\n%-15s %3s %4s %6s | %-6s %6s %5s %5s | %5s %5s | %4s %5s %5s | %5s %5s %5s %4s | %5s %5s | %5s %4s %5s\n",
              "scenario", "kf", "lost", "cam", "inert", "scale", "grav", "ATE", "RPE10", "RPE30", "revP", "revcm", "revdg",
              "reobs", "revKf", "reoRv", "span", "sp/m2", "dn/vx", "reacq", "rel", "false");
  std::printf("%-15s %3s %4s %6s | %-6s %6s %5s %5s | %5s %5s | %4s %5s %5s | %5s %5s %5s %4s | %5s %5s | %5s %4s %5s\n",
              "", "", "frm", "mm", "", "%", "deg", "mm", "%", "%", "", "med", "med", "%", "", "%", "kf", "", "", "frm", "",
              "");
  for (size_t i = 0; i < sel.size(); i++) {
    const Spec& s = sel[i].spec;
    const Result& r = res[i];
    const scenario::RoomResult& m = r.room;
    if (!r.started || !m.have) {
      std::printf("%-15s reconstruction did not start\n", s.name.c_str());
      continue;
    }
    std::printf("%-15s %3d %4d %6.1f | %-6s ", s.name.c_str(), r.keyframes, r.lostFrames, r.camMedMm,
                r.finalInertial == sfm::InertialState::Metric ? "METRIC" : r.finalInertial == sfm::InertialState::Aligning ? "align" : "off");
    if (r.snapMetric) std::printf("%+6.1f %5.1f %5.0f | ", r.scaleErrPct, r.gravDeg, r.ateRmseMm);
    else std::printf("%6s %5s %5s | ", "-", "-", "-");
    std::printf("%5.2f %5.2f | %4d %5.1f %5.2f | %5.1f %5d %5.1f %4d | %5.0f %5.2f | ", m.rpe10.meanPct, m.rpe30.meanPct,
                m.revisitPairs, m.revisit.medCm, m.revisit.medDeg, 100 * m.reobs.rate, m.revisitKfs,
                100 * std::max(0.0, m.reobs.subsetRate), m.reobs.maxSpanKf, m.sparsePerM2, m.densePerVoxel);
    if (!m.blank) std::printf("%5s ", "-");
    else if (m.reacquired) std::printf("%5d ", m.reacqAfterBlank);
    else std::printf("%5s ", "never");
    std::printf("%4zu %5d\n", m.relocs.size(), m.falseRelocs);
  }
  std::printf("\ncolumns: cam = camera position error after similarity alignment (median); scale, grav, ATE (rigid) once "
              "Metric; RPE = relative pose error over 10 s / 30 s, %% of distance (mean); revP/revcm/revdg = keyframe pairs "
              "> 20 s apart on the same true surface and their relative-pose error; reobs = share of mapped observations on "
              "points older than 20 s, revKf = pose-gated revisit keyframes (true path), reoRv = reobs over them, span = "
              "longest point span; sp/m2 = sparse points per m^2 of true surface seen, dn/vx = dense points per occupied "
              "1 cm voxel; reacq = frames from the end of the blank leg to the first relocalisation, rel = relocalisations, "
              "false = those more than 10 cm off.\n");
  for (size_t i = 0; i < sel.size(); i++) {
    std::printf("\n[%s] %s\n", sel[i].spec.name.c_str(), sel[i].what.c_str());
    scenario::printRoom(sel[i].spec, res[i]);
  }
  std::printf("%zu room scenarios, %.0f s\n", sel.size(),
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return 0;
}

}  // namespace

int runSuite(int argc, char** argv) {
  std::string exe = argv[0], cache, outRoot, only;
  const size_t slash = exe.find_last_of('/');
  cache = (slash == std::string::npos ? std::string(".") : exe.substr(0, slash)) + "/frame-cache";
  int jobs = 3;
  bool list = false;
  std::string group;
  for (int i = 2; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&] { return i + 1 < argc ? argv[++i] : (char*)""; };
    if (a == "--cache") cache = next();
    else if (a == "-j") jobs = std::max(1, std::atoi(next()));
    else if (a == "--only") only = next();
    else if (a == "--out") outRoot = next();
    else if (a == "--list") list = true;
    else if (a == "--group") group = next();
    else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }
  if (!group.empty() && group != "room" && group != "mapper") {
    std::fprintf(stderr, "unknown group %s (known: room, mapper)\n", group.c_str());
    return 2;
  }
  std::vector<Entry> all = group == "room" ? roomScenarios() : group == "mapper" ? mapperScenarios() : scenarios(), sel;
  std::set<std::string> want;
  std::stringstream ss(only);
  for (std::string x; std::getline(ss, x, ',');)
    if (!x.empty()) want.insert(x);
  for (const Entry& e : all)
    if (want.empty() || want.count(e.spec.name)) sel.push_back(e);
  if (list || sel.empty()) {
    for (const Entry& e : all) std::printf("  %-14s %s\n", e.spec.name.c_str(), e.what.c_str());
    return sel.empty() ? 2 : 0;
  }
  if (group == "room") return runRoomGroup(sel, cache, jobs, outRoot);

  const auto t0 = std::chrono::steady_clock::now();
  std::printf("scenario suite: %zu runs, frame cache %s, %d at a time\n", sel.size(), cache.c_str(), jobs);
  std::fflush(stdout);
  // Render whatever is not cached yet, one trajectory per worker.
  {
    std::vector<Spec> need;
    std::set<std::string> seen;
    for (const Entry& e : sel) {
      char key[128];
      std::snprintf(key, sizeof key, "%d %d %.4f", (int)e.spec.motion.profile, (int)e.spec.motion.portrait,
                    synth::Trajectory(e.spec.motion).excitation());
      if (seen.insert(key).second) need.push_back(e.spec);
    }
    scenario::scene();
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (int j = 0; j < jobs; j++)
      pool.emplace_back([&] {
        for (size_t i; (i = next++) < need.size();) scenario::ensureFrames(need[i], cache, true);
      });
    for (auto& th : pool) th.join();
  }
  std::vector<Result> res(sel.size());
  {
    std::atomic<size_t> next{0};
    std::mutex mu;
    std::vector<std::thread> pool;
    for (int j = 0; j < jobs; j++)
      pool.emplace_back([&] {
        for (size_t i; (i = next++) < sel.size();) {
          scenario::Options o;
          o.cacheDir = cache;
          o.verbose = false;
          if (!outRoot.empty()) o.outDir = outRoot + "/" + sel[i].spec.name;
          res[i] = scenario::run(sel[i].spec, o);
          std::lock_guard<std::mutex> lk(mu);
          std::printf("  done %-14s %5.1f s\n", sel[i].spec.name.c_str(), res[i].wallS);
          std::fflush(stdout);
        }
      });
    for (auto& th : pool) th.join();
  }

  bool vioLive = false;
  for (const Result& r : res) vioLive = vioLive || r.firstMetric >= 0;

  std::printf("\n%-14s %3s %4s %6s %6s %6s | %-6s %5s %6s %5s %5s %6s | %4s %5s %6s %5s | %s\n", "scenario", "kf",
              "lost", "cam", "sparse", "dense", "inert", "t_met", "scale", "grav", "ATE", "surf", "bLst", "coast",
              "drift", "reacq", "result");
  std::printf("%-14s %3s %4s %6s %6s %6s | %-6s %5s %6s %5s %5s %6s | %4s %5s %6s %5s |\n", "", "", "frm", "mm",
              "mm", "mm", "", "s", "%", "deg", "mm", "mm", "frm", "frm", "mm", "frm");
  std::vector<std::string> failures;
  int failed = 0;
  for (size_t i = 0; i < sel.size(); i++) {
    const Spec& s = sel[i].spec;
    const Thresholds& t = sel[i].th;
    const Result& r = res[i];
    std::vector<std::string> why;
    auto fail = [&](bool bad, const std::string& m) {
      if (bad) why.push_back(m);
      return bad;
    };
    char m[160];
    std::string row;
    char head[64];
    std::snprintf(head, sizeof head, "%-14s ", s.name.c_str());
    row += head;
    if (!r.started) {
      why.push_back("reconstruction did not start");
      row += "   reconstruction did not start";
    } else {
      std::snprintf(m, sizeof m, "%d keyframes < %d", r.keyframes, t.minKf);
      row += cell(r.keyframes, "%3.0f", fail(r.keyframes < t.minKf, m));
      std::snprintf(m, sizeof m, "%d lost frames > %d", r.lostFrames, t.maxLost);
      row += cell(r.lostFrames, "%4.0f", fail(r.lostFrames > t.maxLost, m));
      std::snprintf(m, sizeof m, "camera error %.2f mm > %.2f", r.camMedMm, t.camMm);
      row += cell(r.camMedMm, "%6.2f", fail(r.camMedMm > t.camMm, m));
      std::snprintf(m, sizeof m, "sparse surface error %.1f mm > %.1f", r.sparseMedMm, t.sparseMm);
      row += cell(r.sparseMedMm, "%6.1f", fail(r.sparseMedMm > t.sparseMm, m));
      std::snprintf(m, sizeof m, "dense surface error %.1f mm > %.1f", r.denseMedMm, t.denseMm);
      row += cell(r.denseMedMm, "%6.1f", fail(r.denseMedMm > t.denseMm || r.dense == 0, m));
      row += "| ";
      // Inertial columns.
      const char* st = !s.imu ? "-" : r.finalInertial == sfm::InertialState::Metric ? "METRIC"
                                    : r.finalInertial == sfm::InertialState::Aligning ? "align" : "off";
      std::snprintf(head, sizeof head, "%-6s ", st);
      row += head;
      const bool inert = vioLive && s.imu;
      if (s.imu && r.firstMetric >= 0) {
        std::snprintf(m, sizeof m, "Metric after %.2f s > %.2f", r.metricTime, t.metricTimeS);
        row += cell(r.metricTime, "%5.1f", inert && t.expectMetric && fail(r.metricTime > t.metricTimeS, m));
      } else {
        const bool bad = inert && t.expectMetric;
        if (bad) why.push_back("never reached Metric (VIO is live in other scenarios)");
        row += bad ? "never*" : dash(6);
      }
      if (s.imu && r.snapMetric) {
        const double lim = t.expectMetric ? t.scalePct : kClaimScalePct;
        std::snprintf(m, sizeof m, "scale error %+.2f%% beyond %.0f%%", r.scaleErrPct, lim);
        row += cell(r.scaleErrPct, "%+6.1f", fail(std::abs(r.scaleErrPct) > lim, m));
        std::snprintf(m, sizeof m, "gravity error %.2f deg > %.1f", r.gravDeg, t.gravDeg);
        row += cell(r.gravDeg, "%5.1f", fail(r.gravDeg > t.gravDeg || r.gravDeg < 0, m));
        std::snprintf(m, sizeof m, "trajectory RMSE (rigid) %.1f mm > %.0f", r.ateRmseMm, t.ateMm);
        row += cell(r.ateRmseMm, "%5.0f", fail(r.ateRmseMm > t.ateMm, m));
        std::snprintf(m, sizeof m, "dense surface error (rigid) %.1f mm > %.0f", r.surfDenseMedMm, t.surfMm);
        row += cell(r.surfDenseMedMm, "%6.1f", fail(r.surfDenseMedMm > t.surfMm, m));
      } else {
        row += dash(7) + dash(6) + dash(6) + dash(7);
      }
      if (s.imu && r.firstMetric >= 0 && !r.snapMetric) why.push_back("reported Metric but the final snapshot is not metric");
      if (s.imu && t.metricDrops >= 0 && r.metricDrops != t.metricDrops) {
        std::snprintf(m, sizeof m, "left Metric %d times (expected %d)", r.metricDrops, t.metricDrops);
        if (inert) why.push_back(m);
      }
      row += "| ";
      // Blackout columns.
      if (r.blackout) {
        row += cell(r.lostInBlackout, "%3.0f", false);
        row += cell(r.coastFrames, "%4.0f", inert && fail(r.coastFrames < r.blackFrames / 2,
                                                          "pose did not coast through the blackout"));
        if (r.driftMm >= 0) {
          std::snprintf(m, sizeof m, "blackout drift %.0f mm > %.0f", r.driftMm, kDriftMm);
          row += cell(r.driftMm, "%5.0f", inert && fail(r.driftMm > kDriftMm, m));
        } else {
          row += dash(7);
        }
        const int lim = inert ? kReacqFrames : t.reacqVisual;
        std::snprintf(m, sizeof m, "map tracked again after %d frames (limit %d)", r.reacqFrames, lim);
        const bool bad = lim >= 0 && (r.reacqFrames < 0 || r.reacqFrames > lim);
        if (bad) why.push_back(m);
        row += r.reacqFrames >= 0 ? cell(r.reacqFrames, "%4.0f", bad) : std::string(bad ? "never*" : "never ");
      } else {
        row += dash(5) + dash(6) + dash(7) + dash(6);
      }
    }
    row += "| ";
    row += why.empty() ? "pass" : "FAIL";
    std::printf("%s\n", row.c_str());
    if (!why.empty()) {
      failed++;
      for (const std::string& w : why) failures.push_back(s.name + ": " + w);
    }
  }
  std::printf("\ncolumns: cam = camera position error (median, after similarity alignment); sparse/dense = "
              "point-to-surface median after\nsimilarity alignment; inertial columns are filled once the scanner "
              "reports Metric: t_met = first Metric (s from the\nfirst frame), scale = estimated/true - 1, grav = "
              "gravity direction error, ATE = trajectory RMSE and surf = dense\npoint-to-surface median, both after a "
              "rigid alignment (no scale); blackout: bLst = frames Lost, coast = frames with an\ninertial pose "
              "(framePose), drift = error of the displacement across it, reacq = frames after it until the map is tracked.\n");
  std::printf("inertial thresholds: %s\n",
              vioLive ? "LIVE (a scenario reached Metric)" : "not applied yet (no scenario reached Metric: scanner is visual-only)");
  std::printf("  scale %.0f%% (claim limit %.0f%% everywhere), gravity %.0f deg, Metric within %.0f s, blackout: coast, "
              "drift < %.0f mm, reacquire < %d frames\n",
              kScalePct, kClaimScalePct, kGravDeg, kMetricTimeS, kDriftMm, kReacqFrames);
  for (const std::string& f : failures) std::printf("FAIL %s\n", f.c_str());
  std::printf("%zu scenarios, %d failed, %.0f s\n", sel.size(), failed,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  return failed ? 1 : 0;
}
