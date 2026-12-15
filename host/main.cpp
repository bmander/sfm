// Host test harness for the scanner.
//
//   sfm_host [options]              one synthetic run: a ray-cast scene filmed along a hand-held
//                                   trajectory with a synthesised IMU, scored against the truth
//   sfm_host selfcheck              IMU synthesis conventions and integration check
//   sfm_host suite [options]        the scenario suite: a table, non-zero exit on a regression
//   sfm_host replay DIR [options]   a dataset recorded on a phone (no ground truth)
//   sfm_host euroc DIR [options]    a EuRoC MAV sequence (ASL format) against its ground truth
//   sfm_host export REC OUT          a phone recording as a capture bundle (tools/bundle/README.md)
//   sfm_host vicheck DIR [options]  frame-by-frame visual rotation vs gyro, gravity (vicheck.cpp)
//   sfm_host measure DATASET PICKS  tape-measured lengths against the reconstruction (measure.cpp)
//   sfm_host mapstats DUMP          statistics of a map dump (SFM_DUMPMAP; mapstats.cpp)
//   sfm_host xpass DUMP DATASET ... cross-pass point association on a dump (xpass.cpp)
//   sfm_host revisit DUMP           S4a's unassociated-revisit detector on a dump (revisit_tool.cpp)
//   sfm_host mapperpass DUMP        S4a's global mapper pass on a dump: capped passes vs a full solve (mapper_tool.cpp)
//
// Synthetic run options:
//   --out DIR          cloud.ply, view_side.png, view_top.png, trajectory_est/true.txt
//   --profile P        legacy | gentle | energetic | walk | rotfirst | still   (gentle)
//   --excite A         hand-motion RMS acceleration, m/s^2 (profile default)
//   --duration S | --frames N    length (10 s at 30 fps)
//   --scale-error S    once Metric with 20 keyframes, the map is scaled by S (tests the withdrawal
//                      of a wrong Metric claim)
//   --distort k1 k2 p1 p2 k3   the frames carry this lens distortion (OpenCV order) and the
//                      scanner undistorts them at input
//   --hold A F         freeze the motion from A s for F s (eased over 1 s each way); the
//                      duration includes the pause
//   --sweep DEG        how far round the object (profile default)
//   --landscape        phone held sideways (default portrait)
//   --width W          image width (640)
//   --no-dense         skip dense stereo
//   --blackout A B     blank frames A to B-1 and report coasting and reacquisition
//   --no-imu           visual only (FrameInput::up from the truth, as the old harness did)
//   --noise none|phone|poor      IMU noise and bias level (phone)
//   --gyro-rate HZ, --accel-rate HZ, --accel-phase S   sensor rates and accel tick offset
//   --td S             true camera-IMU offset, t_imu = t_cam + td (0)
//   --td-guess S       Config::imu.timeOffset (0)
//   --jitter           bursty, late IMU delivery
//   --imu-gap T0 T1    never deliver samples measured in [T0, T1) (seconds from the first frame)
//   --imu-delay S      never deliver samples measured before S seconds from the first frame
//   --perturb DEG MM   extrinsics given to the scanner off by this much
//   --lever X,Y,Z      true p_cam_imu in metres (Android back camera default)
//   --feed-up | --no-feed-up     FrameInput::up from the truth (default: only without IMU)
//   --seed N, --imu-seed N       hand-motion phases, IMU noise
//   --cache DIR        frame cache directory
//   --dump DIR         frames as %05d.jpg for the app's replay mode
//   --record DIR       the run as a phone-format dataset (calib.txt, frames.csv, ...) plus truth.txt
//   --raw-frames       feed the rendered pixels directly (no JPEG round trip, no cache), as the
//                      old harness did
//   --scene N          0 the desk scene (default); 1 room, 2 room with plain panels, 3 room trap
//                      (synth::makeRoomScene; use with the room profiles: roomloop, excursion, pans,
//                      blank-return, blank-far, trap, trap-blinds)
//   --accel-bias X,Y,Z added to every accelerometer sample (m/s^2, body axes)
//   --peek T,T,...     write the true view at these times as peek_T.png into --out and exit
#include <cstdio>
#include <cstdlib>
#include <string>

#include <sstream>
#include <vector>

#include <opencv2/imgcodecs.hpp>

#include "scenario.hpp"

int selfCheck(int argc, char** argv);
int runSuite(int argc, char** argv);
int runReplay(int argc, char** argv);
int runEuroc(int argc, char** argv);
int runViCheck(int argc, char** argv);
int runMeasure(int argc, char** argv);
int runMapStats(int argc, char** argv);
int runXPass(int argc, char** argv);
int runRevisit(int argc, char** argv);
int runMapperPassTool(int argc, char** argv);
int runExport(int argc, char** argv);

int main(int argc, char** argv) {
  if (argc > 1) {
    const std::string cmd = argv[1];
    if (cmd == "selfcheck") return selfCheck(argc, argv);
    if (cmd == "suite") return runSuite(argc, argv);
    if (cmd == "replay") return runReplay(argc, argv);
    if (cmd == "euroc") return runEuroc(argc, argv);
    if (cmd == "vicheck") return runViCheck(argc, argv);
    if (cmd == "measure") return runMeasure(argc, argv);
    if (cmd == "mapstats") return runMapStats(argc, argv);
    if (cmd == "xpass") return runXPass(argc, argv);
    if (cmd == "revisit") return runRevisit(argc, argv);
    if (cmd == "mapperpass") return runMapperPassTool(argc, argv);
    if (cmd == "export") return runExport(argc, argv);
  }
  scenario::Spec s;
  scenario::Options o;
  o.outDir = "sfm-out";
  int frames = -1;
  std::string peek;
  for (int i = 1; i < argc; i++) {
    const std::string a = argv[i];
    auto next = [&] { return i + 1 < argc ? argv[++i] : (char*)""; };
    if (a == "--out") o.outDir = next();
    else if (a == "--profile") {
      if (!synth::parseProfile(next(), s.motion.profile)) {
        std::fprintf(stderr, "unknown profile %s\n", argv[i]);
        return 2;
      }
    } else if (a == "--excite") s.motion.excitation = std::atof(next());
    else if (a == "--duration") s.motion.duration = std::atof(next());
    else if (a == "--frames") frames = std::atoi(next());
    else if (a == "--sweep") s.motion.sweepDeg = std::atof(next());
    else if (a == "--hold") {
      s.motion.holdAt = std::atof(next());
      s.motion.holdFor = std::atof(next());
    }
    else if (a == "--landscape") s.motion.portrait = false;
    else if (a == "--width") s.width = std::atoi(next());
    else if (a == "--no-dense") s.dense = false;
    else if (a == "--blackout") {
      s.blackA = std::atoi(next());
      s.blackB = std::atoi(next());
    } else if (a == "--no-imu") s.imu = false;
    else if (a == "--noise") {
      s.noiseName = next();
      if (!synth::parseNoise(s.noiseName, s.noise)) {
        std::fprintf(stderr, "unknown noise level %s\n", s.noiseName.c_str());
        return 2;
      }
    } else if (a == "--gyro-rate") s.gyroRate = std::atof(next());
    else if (a == "--accel-rate") s.accelRate = std::atof(next());
    else if (a == "--accel-phase") s.accelPhase = std::atof(next());
    else if (a == "--td") s.td = std::atof(next());
    else if (a == "--td-guess") s.tdGuess = std::atof(next());
    else if (a == "--jitter") s.jitter = true;
    else if (a == "--imu-gap") {
      s.imuGapA = std::atof(next());
      s.imuGapB = std::atof(next());
    } else if (a == "--imu-delay") s.imuDelay = std::atof(next());
    else if (a == "--scale-error") s.scaleError = std::atof(next());
    else if (a == "--distort")
      for (int i = 0; i < 5; i++) s.distortion[i] = std::atof(next());
    else if (a == "--perturb") {
      s.perturbDeg = std::atof(next());
      s.perturbMm = std::atof(next());
    } else if (a == "--lever") {
      double x, y, z;
      if (std::sscanf(next(), "%lf,%lf,%lf", &x, &y, &z) != 3) {
        std::fprintf(stderr, "--lever wants X,Y,Z\n");
        return 2;
      }
      s.rig.p_cam_imu = cv::Vec3d(x, y, z);
    } else if (a == "--feed-up") s.feedUp = 1;
    else if (a == "--no-feed-up") s.feedUp = 0;
    else if (a == "--seed") s.motion.seed = (unsigned)std::atoi(next());
    else if (a == "--imu-seed") s.imuSeed = (unsigned)std::atoi(next());
    else if (a == "--cache") o.cacheDir = next();
    else if (a == "--dump") o.dumpDir = next();
    else if (a == "--record") o.recordDir = next();
    else if (a == "--raw-frames") o.rawFrames = true;
    else if (a == "--scene") s.scene = std::atoi(next());
    else if (a == "--peek") peek = next();
    else if (a == "--accel-bias") {
      double x, y, z;
      if (std::sscanf(next(), "%lf,%lf,%lf", &x, &y, &z) != 3) {
        std::fprintf(stderr, "--accel-bias wants X,Y,Z\n");
        return 2;
      }
      s.accelBiasExtra = cv::Vec3d(x, y, z);
    }
    else {
      std::fprintf(stderr, "unknown option %s\n", a.c_str());
      return 2;
    }
  }
  if (frames > 0) s.motion.duration = frames / s.fps;
  if (!peek.empty()) {
    std::system(("mkdir -p '" + o.outDir + "'").c_str());
    const synth::Trajectory tr(s.motion);
    std::stringstream ps(peek);
    for (std::string x; std::getline(ps, x, ',');) {
      const double t = std::atof(x.c_str());
      const cv::Mat img = synth::render(scenario::sceneFor(s.scene), scenario::intrinsics(s.width),
                                        cv::Size(s.width, s.width * 3 / 4), tr.pose(t), 1);
      cv::imwrite(o.outDir + "/peek_" + x + ".png", img);
    }
    return 0;
  }
  const scenario::Result r = scenario::run(s, o);
  scenario::print(s, r);
  if (r.started && !o.outDir.empty())
    std::printf("wrote %s/cloud.ply, view_side.png, view_top.png, trajectory_est.txt, trajectory_true.txt\n",
                o.outDir.c_str());
  return r.started ? 0 : 1;
}
