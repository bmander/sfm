# SfM Scan

A structure-from-motion 3D scanner for Android. Tap record, move the phone around something, and
watch a coloured point cloud of it build up while you film. Everything runs on the phone.

Built for a Pixel 11 Pro; it should run on any 64-bit ARM phone with Android 10 or newer.

## Using it

1. Tap the red button and move the phone **sideways** around your subject. Turning on the spot
   gives no depth; the scanner needs the camera to travel.
2. The top half shows the camera. Dots are the corners being followed: amber while a corner is
   waiting for enough parallax, green once it has a 3D position.
3. The bottom half shows the model so far: points, the camera's path (orange) and where the
   camera is now (blue). Drag to orbit, pinch to zoom, drag with two fingers to pan.
4. Tap the button again to stop. The model takes the whole screen and the last keyframes finish
   filling in. Recorded scans check for revisits while the bundle is being built. **Save**
   writes the bundle to Downloads, or the PLY if recording was disabled. **New scan** starts over.

It works best on surfaces with texture, in steady light, moving slowly. If tracking is lost,
point the camera back at what it saw a moment ago and it picks up again.

## Build and install

```sh
./gradlew :app:assembleRelease
adb install -r app/build/outputs/apk/release/app-release.apk
```

`local.properties` must point at the Android SDK (`sdk.dir=...`). The versions in use (AGP,
NDK, CMake, OpenCV, CameraX) are in `gradle/libs.versions.toml` and `app/build.gradle.kts`.
For an x86_64 emulator add `-Psfmscan.abis=arm64-v8a,x86_64`.

## Capture bundles and scanq

When a scan stops, the app builds a capture bundle: the video with every frame's camera pose, the
3D points with covariances, flat areas, a dense cloud and a draft surface, as one zip to save or
send. `tools/bundle/README.md` (also inside each bundle) describes it. `scanq` is the
command-line tool for measuring in a bundle: one download per platform from this repository's
releases, nothing to install (`tools/scanq/README.md`).

## How it works

The pipeline is in `app/src/main/cpp/core`, plain C++ on OpenCV with no Android in it.

| Step | What happens | Where |
|---|---|---|
| Tracking | Corners are followed frame to frame with pyramidal Lucas-Kanade, checked forwards and backwards. | `scanner.cpp` |
| Bootstrap | Once the image has shifted enough, a five-point essential matrix between the first frame and the current one gives the first two camera poses and the first 3D points. | `scanner.cpp` |
| Pose | Every frame: PnP with RANSAC on the tracked corners that have 3D points. | `scanner.cpp` |
| Keyframes | When the view has changed by about 3.5 degrees of parallax, the frame becomes a keyframe: new corners are triangulated, more are detected, and the last 8 keyframes are bundle-adjusted. | `scanner.cpp`, `ba.cpp` |
| Dense | In the background, each keyframe is rectified against an earlier one and matched with semi-global matching. A depth is kept once a second keyframe agrees with it. | `dense.cpp`, `scanner.cpp` |
| Display | A snapshot of the points and camera path is published about ten times a second and drawn with OpenGL ES 3. | `scanner.cpp`, `CloudView.kt` |

A single camera cannot measure size, so the scale comes from the gyroscope and accelerometer
(`vio.cpp`, `vi_init.cpp`, `vi_ba.cpp`):

- **Aligning.** At every keyframe the newest linked keyframes (up to 40) are fitted against the
  IMU between them: one scale, gravity, a velocity per keyframe, the biases, and the camera-IMU
  lever arm when it is not configured. The camera-IMU time offset is estimated alongside, from
  the gyro against the image rotation. The fit is accepted when its scale sigma is under 2% and
  its gravity sigma under 1 degree, and when the chain's two halves, solved separately, agree to
  that. The map is then scaled and levelled once and the scanner reports `Metric`. Until then
  the up direction shown comes from the phone's gravity sensor.
- **Metric.** Each keyframe's bundle adjustment (8 keyframes, plus older ones that only anchor
  points) includes the IMU factors between them. It runs on a background thread and is
  collected 4 frames later. Frames the images cannot place (covered lens, blur) are bridged on the
  IMU for up to about 2.5 s. Between keyframes the velocity is re-measured from two tracked frames
  at least 0.5 s apart, so a hand that stops does not keep drifting.
- **Refinement.** At each keyframe the alignment is solved again over the newest 40 keyframes. A
  correction to the map's scale or level is adopted only if it passes the same tests, is beyond 3
  sigma, and is not a jump (10% or 3 degrees, which only a broken track can cause). If two
  refinements in a row, at least 4 keyframes apart and covering the keyframes the claim was made
  on, say the scale is 10% or more off (beyond 5 sigma), the Metric claim is withdrawn. The
  scanner then goes back to Aligning, and the next alignment rescales the map. Until then the map
  stays in the old units.
- **Status.** `describe(InertialStatus)` is one line. Once Metric it always shows the latest
  refinement's scale ratio and sigma ("IMU check x1.007 +- 2.3%") and the withdrawals so far.

The intrinsics are the camera's per-frame calibration (`LENS_INTRINSIC_CALIBRATION` in the
capture results) at the locked focus, mapped to the stream. On the Pixel this is not the static
characteristic: at 1.75 dpt its fx is 5% longer, and it grows about 1.2% per dioptre. With the
camera's distortion correction on, frames are treated as pinhole. Frames recorded with it off
(`frame_geometry raw`) carry the per-frame distortion, and the scanner undistorts them at input
(`Config::distortion`, a `cv::remap` per frame). The phone2 recordings predate the per-frame
columns; replay uses fx extrapolated from the phone's focus slope for them, and says so.

The Android side is three small Kotlin files: `MainActivity.kt` (CameraX, the screen),
`CloudView.kt` (the 3D view) and `TrackOverlay.kt` (the dots), plus `jni.cpp`.

## Closing a loop on the phone

To help correct drift, walk past a textured, stationary part of the scene again near the
end. Keep it in view from several positions in roughly the original direction. You do not
need to finish at the exact starting point.

After Stop the Android bundle worker waits for the mapper and checks for revisits. The
pass runs locally on recorded metric scans with 20 seconds to 30 minutes of tracked motion.
It uses the straightened keyframe JPEGs already kept for the surface, the frame log and the
original IMU samples. No extra recording or video decode is needed.

- Compare band-limited camera acceleration with accelerometer readings rotated into the
  map by the camera poses and gyro. Use well-correlated windows to estimate local scale.
- Sample up to 261 keyframes from the end backwards. Match RootSIFT features between
  likely overlapping views at least 20 seconds apart. Require reciprocal matches, a
  consistent image patch and at least two observations on each visit.
- Fit a chain of local similarities and triangulated landmarks with robust reprojection
  loss, preserving local motion and constraining tilt and scale. The fit uses at most
  300 tracks. Every fifth track is reserved for validation.
- Keep the original solution unless at least 20 tracks survive, held-out reprojection
  improves by over 30% and 0.5 tracker pixels to below 2.5 pixels, and at least 98% of
  existing observations within two pixels stay within three. The thresholds are empirical.

An accepted solve updates the viewer, sparse points, dense chunk transforms and surface.
Bundle export then refits frames against the corrected map. Look for `loop closure` in
logcat and `loop_closed` in `accuracy.json`. This can add processing time after Stop.
Repeated patterns can still produce false matches. Gaps in motion evidence, unseen parts
of a route and stretches with no return views have weaker constraints.

## Testing without a phone

`host/` builds the same core for the desktop and runs it on a ray-traced scene (a textured floor
with boxes) filmed along a hand-held trajectory, with a gyroscope and accelerometer synthesised
from the same motion, then reports how far the recovered camera path and points are from the truth.

```sh
host/setup_opencv.sh          # once: builds a minimal OpenCV into .deps/
cmake -S host -B build/host && cmake --build build/host --target sfm_host -j
cmake --build build/host --target sfm_closure_test && build/host/sfm_closure_test
build/host/sfm_host selfcheck                  # IMU synthesis conventions: must pass first
build/host/sfm_host suite                      # the scenario table; exits 1 on a regression
build/host/sfm_host --profile walk --out /tmp/sfm-out
```

A single run prints accuracy figures and writes `cloud.ply`, two renders of the cloud beside the
true scene and the estimated and true trajectories (TUM format). Trajectories (`--profile`) are
smooth functions of time: `gentle`, `energetic`, `walk` (with quick wrist turns), `rotfirst` (pans
on the spot first), `still` (held still first) and `legacy` (the original orbit). `--excite A`
sets the hand motion's RMS acceleration in m/s^2, which is what makes scale observable. IMU
options: `--no-imu`, `--noise none|phone|poor`, `--td S` (true camera-IMU offset), `--td-guess S`,
`--accel-rate HZ`, `--jitter` (late, bursty delivery), `--perturb DEG MM` (wrong extrinsics). Also
`--landscape`, `--width W`, `--no-dense`, `--blackout A B` (blank frames A to B-1: coasting and
recovery), `--cache DIR` (frame cache), `--dump DIR` (frames as JPEGs), `--record DIR` (the run as a
phone dataset, below). The full list is at the top of `host/main.cpp`.

The suite runs 19 scenarios (about 75 s once the frames are cached under the build directory; the
first run renders them, about 4 minutes). Visual thresholds always apply; the inertial ones (scale,
gravity, time to Metric, rigid-only trajectory and surface error, blackout drift) apply as soon as
the scanner reports `InertialState::Metric` in any scenario.

Real data:

```sh
build/host/sfm_host replay DIR --out /tmp/replay     # a dataset from the app's recorder
build/host/sfm_host euroc .deps/datasets/V1_01_easy --out /tmp/euroc
```

A phone dataset is `calib.txt`, `frames.csv`, `frames/*.jpg`, `gyro.csv`, `accel.csv` and
optionally `gravity.csv` (see `host/replay.cpp`). Without ground truth the replay writes the
cloud, the keyframe trajectory and top and side views, and checks what it can: timing, gyro
rotation against the visual rotation between keyframes (which also fits the gyro bias, the time
offset and R_cam_imu), and the model's up against `gravity.csv`. EuRoC (ASL format) is undistorted
and scored against its ground truth.

### Diagnostic switches

Environment variables, read once. None changes what the app does: the app never sets them.

| Variable | Effect |
|---|---|
| `SFM_VIO_DEBUG=1` | Logs every alignment, refinement (with why it was or was not used), VI-BA solve, velocity update and map transform (reason, scale, cumulative scale since the first keyframes). |
| `SFM_TRACK_DEBUG=1`, `SFM_RELOC_DEBUG=1` | Log tracking and relocalisation. |
| `SFM_VIO_REFDRY=1` | Refinements are computed and logged but never applied: the map's own scale, measured locally. |
| `SFM_VIO_REFKFS=N` | Refinement window of N keyframes (default 40). A short one, with REFDRY, maps local scale drift. |
| `SFM_VIO_NOVELUPD=1` | No visual velocity update between keyframes (ablation). |
| `SFM_VIO_GRAVFREE=1` | A refinement's gravity is adopted on its own tests even when its scale failed (ablation; no gain measured). |
| `SFM_VIO_VISROT=1` | Alignment uses the images' rotations instead of the gyro's (stabilised streams). |
| `SFM_VIO_NONAVG=1` | Propagation keeps the map's gravity instead of the VI-BA window's. |
| `SFM_BACKEND_FRAMES=N` | Back end collected N frames after its keyframe (default 4; 0: at once). Re-running with 3/4/5 shows how much of a result is timing noise. |
| `SFM_FOCAL_SCALE=S` | fx and fy given to the scanner times S (replay, EuRoC, scenarios; the frames are unchanged). |
| `SFM_PP_SHIFT=D` or `DX,DY` | principal point given to the scanner moved by D px (both axes) or DX, DY (replay, EuRoC, measure; the frames are unchanged). |
| `SFM_CALBA=1` | After the run, a visual-only bundle adjustment of the final map with the focal length (then also k1) free: halves and sigmas. About 1% biased low on the synthetic scenes; the formal sigma is optimistic. `SFM_CALBA_EXACT=px` replaces the observations with exact projections plus noise (solver check). |
| `SFM_NOMINAL_INTRINSICS=1` | replay: calib.txt's intrinsics instead of camera_info's factory calibration. |
| `SFM_P_CAM_IMU="x y z"`, `SFM_GYRO_SCALE="sx sy sz"` | replay: override the lever arm; scale the gyro axes. |
| `SFM_REPLAY_BLACKOUT="A B ..."` | replay: frames A to B-1 fed black (coasting test). |
| `SFM_REPLAY_REALTIME=1`, `SFM_REPLAY_EVERY=N` | replay: feed at recorded times; status every N frames. |
| `SFM_REPLAY_PLANECHECK="A B x0,y0,x1,y1 ..."` | replay: a plane fitted to the map's points inside the box in keyframe A; the homography it induces warps A onto B, and the remaining image shifts (phase correlation) show where the map disagrees with the images. |
| `SFM_REPLAY_PLANEVIEW=PREFIX` | replay, with PLANECHECK: a 1 mm/px top-down view of that plane from keyframe A, `PREFIX_kfA.png`. |
| `SFM_REPLAY_SCALETIME=1` | replay/measure, Metric runs: per 10-keyframe run, the spread of the final map's keyframe centres over that of the live poses at their own frames: how the map's scale there changed after that time (times the final map's tape error, scale against the tape over time). |
| `SFM_REPLAY_MEMORY=1` | replay: with every 30 s segment line, malloc's bytes in use and the scanner's heap by holder, per keyframe and per dense point (`Scanner::memoryReport`). The segment line's footprint is the process's physical footprint; its resident size also counts freed pages macOS keeps as reusable. |
| `SFM_REPLAY_REVISIT=1` | replay: keyframe pairs at least 20 s apart that the map puts within 0.5 m and 25 deg; the map's relative pose scored against ORB matches (rotation, translation direction, epipolar distance). |
| `SFM_HARNESS_PRETEND_METRIC=1` | scenarios: score the visual result as Metric (tests the harness). |
| `SFM_DUMPMAP=PATH` | replay, euroc, scenarios: after the run, write the map, keyframe states and raw IMU to PATH (`{name}` in it becomes the scenario's name) for `mapstats` and `sfm_vitime`. |

### Whole-scene measurement tools

For the streaming whole-scene design (stage S0). None of them changes what the scanner does.

```sh
build/host/sfm_host suite --group room --cache DIR -j 2   # room-scale scenarios: a table, nothing gated
build/host/sfm_host --profile blank-return --scene 2 --duration 50 --out /tmp/br   # one of them
SFM_DUMPMAP=/tmp/map.txt build/host/sfm_host replay DIR --out /tmp/r    # dump the final map
build/host/sfm_host mapstats /tmp/map.txt [--ply /tmp/r/cloud.ply]      # points, span, covisibility,
                                     # revisits, re-observation, reduced-system fill and flops
build/host/sfm_vitime /tmp/map.txt --solver both --prefix 200            # VI-BA on the dump, timed
host/scripts/s0_triplet.sh build/host/sfm_host /tmp/triplet             # V1_01 + desk at delays 2/4/6
SFM_VIO_DEBUG=1 ... ; python3 -I host/scripts/s0_delaytable.py LOG2 LOG4 LOG6 --labels 2,4,6
```

The room group (`suite.cpp`, `roomScenarios`) runs a 4 x 5 x 2.5 m textured room with furniture
(`synth::makeRoomScene`): roomloop (twice round, facing in) and a single-lap reference, roomloop
with an accelerometer bias, a 30 ms time offset or weak excitation, excursion, pans, blank-return
and blank-far (a blank wall long enough to go Lost, then back to a mapped place), trap and
trap-blinds (an identical twin of a mapped station). It reports RPE over 10 and 30 s, the error
between keyframes more than 20 s apart that see the same surface, the re-observation rate,
duplicates (sparse per m^2 of surface, dense per 1 cm voxel) and every relocalisation with its
pose error (over 10 cm: FALSE-RELOC). `sfm_vitime` runs vi_ba (dense reduced system) or
`vi_ba_sparse` (block Schur complement, sparse Cholesky with AMD; host builds only) on a dump,
with per-phase times and flop counts; `--check` compares the two solvers' steps and
`--converge` runs to convergence and reports how much the map's scale and level move.

The dumped frames can be replayed through the app on a device:

```sh
adb shell am start -n app.sfmscan/.MainActivity --es replay frames --ef focal 432   # creates the folder
adb push DIR/. /sdcard/Android/data/app.sfmscan/files/frames/
adb shell am start -S -n app.sfmscan/.MainActivity --es replay frames --ef focal 432
adb logcat -s sfmscan
```

## Known limits

- Live tracking can drift around a loop. The recorded scan checks for closure only after Stop
  and leaves the map alone when it cannot verify a correction.
- Recovery after losing tracking only works near the last keyframe's viewpoint.
- Flat, untextured or shiny surfaces produce no points.
- The output is a point cloud, not a mesh.
- Scale needs motion: about 0.2 m/s^2 of hand acceleration for a few seconds before Metric.
- Scale accuracy on the Pixel desk recording is about 1% against tape, but runs that differ only
  in back-end timing (collected 2, 4 or 6 frames after the keyframe) give +0.0 / +0.5 / -1.1%
  (173213 and 173318: 1.5 and 2.6 points apart). The timing moves the keyframes, and scale is
  set by a few discrete events: the alignment (1-4% apart between runs whose keyframes differ)
  and each refinement that clears 3 sigma on its own; a residual under 3 sigma (1.5-3%) is never
  corrected, and nothing averages the proposals. On EuRoC V1_01 the scale error is about -2% and
  gravity about 2 degrees, and the same timing changes spread the ATE over 80-110 mm.
- Tracking lost to blur or a blank wall is not recovered once the camera has moved on:
  relocalisation only tries near the last keyframe (phone3 215133 lost the last 150 s of a
  5.8-minute room scan this way).
- During live tracking the refinements report scale drift. Only a drift that contradicts
  the original claim withdraws Metric. The final correction depends on finding a revisit.
- The level is good to about 0.6-1 degree against the phone's gravity sensor.

## License

MIT (`LICENSE`). Eigen, vendored under `app/src/main/cpp/third_party/eigen`, keeps its own
licences (mainly MPL 2.0; see its COPYING files).
