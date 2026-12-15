// sfm_host export REC OUT: a recording turned into a capture bundle (see tools/bundle/README.md, which is
// copied into every bundle), as the app makes one at the end of a scan: the recording itself, a
// pose with its uncertainty for every frame, the map's points with their covariances and
// observations, the flat areas, a dense cloud and a draft surface, all in one metric frame with
// z up.
//
// The recording is replayed as the app runs it (the whole-map solver on), with what the app keeps
// of each frame and of the scan's end (sfm::bundleFrame, sfm::bundleEnd); sfm::writeBundle does
// the rest (see core/bundle.hpp). The recording's files are hard-linked under capture/.
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "bundle.hpp"
#include "dataset.hpp"
#include "replay_hooks.hpp"
#include "scanner.hpp"

int runReplay(int argc, char** argv);

namespace {

namespace fs = std::filesystem;

// The recording's files, hard-linked (copied where that fails) under `to`.
int linkTree(const fs::path& from, const fs::path& to) {
  int n = 0;
  std::error_code ec;
  for (auto it = fs::recursive_directory_iterator(from, ec); it != fs::recursive_directory_iterator(); ++it) {
    const fs::path rel = fs::relative(it->path(), from), dst = to / rel;
    if (it->is_directory()) {
      fs::create_directories(dst, ec);
      continue;
    }
    fs::create_directories(dst.parent_path(), ec);
    fs::remove(dst, ec);
    fs::create_hard_link(it->path(), dst, ec);
    if (ec) fs::copy_file(it->path(), dst, fs::copy_options::overwrite_existing, ec);
    n += !ec;
  }
  return n;
}

}  // namespace

int runExport(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr,
                 "usage: sfm_host export RECORDING OUT [--td S] [--no-dense] [--start S] [--duration S]\n"
                 "  writes a capture bundle (OUT/README.md says what is in it); OUT/log.txt holds the replay's log\n");
    return 2;
  }
  const std::string rec = argv[2], out = argv[3];
  std::vector<std::string> pass;
  bool dense = true;
  for (int i = 4; i < argc; i++) {
    const std::string a = argv[i];
    if (a == "--no-dense") dense = false;
    pass.push_back(a);
  }
  std::error_code ec;
  fs::create_directories(out, ec);
  if (ec) {
    std::fprintf(stderr, "cannot create %s: %s\n", out.c_str(), ec.message().c_str());
    return 1;
  }
  const std::string readme = fs::path(__FILE__).parent_path().string() + "/../tools/bundle/README.md";

  sfm::BundleInput in;
  in.recording = rec;
  in.dense = dense;
  {
    Sequence q;
    const int saved = dup(1);
    std::FILE* devnull = std::fopen("/dev/null", "w");
    std::fflush(stdout);
    dup2(fileno(devnull), 1);
    const bool ok = loadPhone(rec, q);
    std::fflush(stdout);
    dup2(saved, 1);
    close(saved);
    std::fclose(devnull);
    if (!ok) {
      std::fprintf(stderr, "%s: not a recording the replay can read (try sfm_host replay %s)\n", rec.c_str(), rec.c_str());
      return 1;
    }
    in.K = q.K;
    in.size = q.size;
    in.readoutS = q.readoutS;
    in.R_cam_imu = q.R_cam_imu;
    in.td = q.td;
    in.frameT = q.frameT;
    for (const auto& f : q.files) in.images.push_back("capture/" + fs::relative(fs::path(f), rec).string());
    for (const auto& g : q.imu.gyro) in.gyro.push_back({g.t, g.v});
  }
  for (size_t i = 0; i + 1 < pass.size(); i++)
    if (pass[i] == "--td") in.td = std::atof(pass[i + 1].c_str());

  // The replay, as the app runs it.
  bool ended = false;
  replayHooks().afterFrame = [&](int, int k, const sfm::Scanner& s) {
    in.frames.push_back(sfm::bundleFrame(s));
    in.frames.back().recorded = k;
  };
  replayHooks().atEnd = [&](const sfm::Scanner& s, const std::map<int, int>&) {
    ended = true;
    in.end = sfm::bundleEnd(s);
  };
  setenv("SFM_REPLAY_AS_APP", "1", 1);
  const std::string tmp = out + "/.replay";
  std::vector<std::string> args = {"sfm_host", "replay", rec, "--out", tmp};
  if (!dense) args.push_back("--no-dense");
  for (const auto& a : pass)
    if (a != "--no-dense") args.push_back(a);
  std::vector<char*> av;
  for (auto& a : args) av.push_back(&a[0]);
  std::fprintf(stderr, "export: replaying %s (log: %s/log.txt)\n", rec.c_str(), out.c_str());
  const auto clock0 = std::chrono::steady_clock::now();
  auto since = [](std::chrono::steady_clock::time_point a) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count();
  };
  int rc;
  {
    std::fflush(stdout);
    const int saved = dup(1);
    std::FILE* log = std::fopen((out + "/log.txt").c_str(), "w");
    dup2(fileno(log), 1);
    rc = runReplay((int)av.size(), av.data());
    std::fflush(stdout);
    dup2(saved, 1);
    close(saved);
    std::fclose(log);
  }
  replayHooks() = ReplayHooks();
  const double replayS = since(clock0);
  const auto clock1 = std::chrono::steady_clock::now();
  fs::remove_all(tmp, ec);
  if (!ended) {
    std::fprintf(stderr, "export: the replay failed (exit %d); see %s/log.txt\n", rc, out.c_str());
    return 1;
  }
  if (!in.end.metric) std::fprintf(stderr, "export: WARNING the scan never became metric: units are arbitrary, z is not up\n");

  sfm::BundleSummary sum;
  std::string err;
  if (!sfm::writeBundle(in, out, nullptr, &sum, &err)) {
    std::fprintf(stderr, "export: %s\n", err.c_str());
    return 1;
  }
  const int linked = linkTree(rec, fs::path(out) / "capture");
  fs::copy_file(readme, fs::path(out) / "README.md", fs::copy_options::overwrite_existing, ec);
  if (ec) std::fprintf(stderr, "export: WARNING no README (%s: %s)\n", readme.c_str(), ec.message().c_str());
  {  // the query tool, so that the bundle is all one needs
    const fs::path tool = fs::path(__FILE__).parent_path() / ".." / "tools" / "scanq";
    fs::remove_all(fs::path(out) / "tools" / "scanq", ec);
    fs::create_directories(fs::path(out) / "tools", ec);
    fs::copy(tool, fs::path(out) / "tools" / "scanq", fs::copy_options::recursive, ec);
    fs::remove_all(fs::path(out) / "tools" / "scanq" / "scanqlib" / "__pycache__", ec);
    if (ec) std::fprintf(stderr, "export: WARNING scanq not copied (%s: %s)\n", tool.c_str(), ec.message().c_str());
  }

  std::printf("bundle %s: %d capture files\n%s\n", out.c_str(), linked, sum.text().c_str());
  std::printf("export done in %.1f s (replay %.1f s, solve and write %.1f s): %s\n", since(clock0), replayS, since(clock1), out.c_str());
  return 0;
}
