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
   filling in. **Save .ply** writes the cloud to Downloads; **New scan** starts over.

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

The model's scale is arbitrary (a single camera cannot measure size); its up direction comes from
the phone's gravity sensor. The camera's focal length comes from the lens and sensor size the
phone reports, and lens distortion is ignored.

The Android side is three small Kotlin files: `MainActivity.kt` (CameraX, the screen),
`CloudView.kt` (the 3D view) and `TrackOverlay.kt` (the dots), plus `jni.cpp`.

## Testing without a phone

`host/` builds the same core for the desktop and runs it on a ray-traced scene (a textured floor
with boxes) filmed along a hand-held trajectory, with a gyroscope and accelerometer synthesised
from the same motion, then reports how far the recovered camera path and points are from the truth.

```sh
host/setup_opencv.sh          # once: builds a minimal OpenCV into .deps/
cmake -S host -B build/host && cmake --build build/host --target sfm_host -j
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

The suite runs 16 scenarios (about 75 s once the frames are cached under the build directory; the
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

The dumped frames can be replayed through the app on a device:

```sh
adb shell am start -n app.sfmscan/.MainActivity --es replay frames --ef focal 432   # creates the folder
adb push DIR/. /sdcard/Android/data/app.sfmscan/files/frames/
adb shell am start -S -n app.sfmscan/.MainActivity --es replay frames --ef focal 432
adb logcat -s sfmscan
```

## Known limits

- No loop closure: after a full circle the end does not snap onto the start, so a long orbit
  shows a small seam (about 0.75% drift over 340 degrees in the synthetic test).
- Recovery after losing tracking only works near the last keyframe's viewpoint.
- Flat, untextured or shiny surfaces produce no points.
- The output is a point cloud, not a mesh.
