# Capture bundle

A phone video of a scene, with each frame's camera pose. It also holds what was inferred from the
video: 3D points with covariances, flat areas, a dense point cloud and a draft surface. The bundle
is for reconstructing the scene in CAD. Measure what you need with `scanq`, the query tool (one
self-contained program; see below), and use the clouds for context.

Everything is in one frame:

- **World:** metres, z up (against gravity), origin at the first keyframe's camera. The x and y
  directions are arbitrary.
- **Camera axes:** x right, y down, z forward (OpenCV convention).
- **Pixels:** in the frames as stored (the video's frames, or the images when there is no video),
  x right, y down. (0, 0) is the centre of the top-left pixel. The camera size in `bundle.json` is
  the frames' size.
- **Lens:** pinhole, with the intrinsics in `bundle.json`. The images are already undistorted.

## Quick start

Get scanq, one file with nothing to install, from
https://github.com/bmander/sfm/releases/latest. In a shell, from this folder:

```sh
# macOS or Linux: scanq for this machine, into this folder
os=$(uname -s | tr A-Z a-z); arch=$(uname -m | sed 's/x86_64/amd64/; s/aarch64/arm64/')
curl -fsSLo scanq https://github.com/bmander/sfm/releases/latest/download/scanq-$os-$arch
chmod +x scanq
```

```powershell
# Windows (PowerShell); use scanq-windows-arm64.exe on ARM
curl.exe -fsSLo scanq.exe https://github.com/bmander/sfm/releases/latest/download/scanq-windows-amd64.exe
```

The builds are `scanq-{darwin,linux,windows}-{amd64,arm64}`; `SHA256SUMS` on the same page holds
their checksums. On macOS, a scanq downloaded with a browser instead of curl is quarantined:
`xattr -d com.apple.quarantine scanq` clears that.

```sh
./scanq info                      # what is here; accuracy; the flat areas
./scanq view top --path --planes  # plan view with the camera path (frame numbers)
./scanq image 600 --points        # frame 600, with the map points it sees
```

scanq reads the bundle given with `-b DIR`, else `$SCANQ_BUNDLE`, else the one it is run in (the
current folder or up to three above it), else the one it sits in. Each picture goes to a new temporary file, and its path is printed. To choose the
file, pass `-o FILE.png` (or `.jpg`). To write PNG to stdout, pass `-o -`. Text commands take
`--json`. Every command has `-h`.

## Measuring a point

The core workflow: find the same physical point in two or more frames taken from different
directions, then triangulate it.

1. **Find frames that see the area.**
   - Use `scanq view top --path` to see where the camera went.
   - Or, if you know roughly where the point is, use
     `scanq frames --sees X,Y,Z --best 4`. That lists frames seeing it from directions as
     different as possible.
2. **Pick the point in one frame.**
   - Look at `scanq image F --grid`; the rulers are in frame pixels.
   - Zoom in with `--crop X0,Y0,X1,Y1` (enlarged up to 4×, rulers still in frame pixels).
   - Corners, holes, edges of labels and screw heads are good picks. Plain surfaces and blurred
     frames are bad ones.
3. **Find it in other frames.** Two helpers:
   - `scanq image G --pick F:X,Y` draws the pick's epipolar line in frame G, with distance ticks
     (0.5m, 1m, …). The point lies on that line.
   - `scanq locate F:X,Y` guesses the 3D point from nearby map points and flat areas. It prints
     where to look in other frames ("expected in: G:x,y …"). Check with
     `scanq image G --crop … --point X,Y,Z`.
4. **Triangulate.**
   - Run `scanq triangulate F:X,Y G:X,Y H:X,Y`. It prints the point, its 1-sigma uncertainty
     (per axis and as an ellipsoid), each pick's residual, and warnings.
   - Add `--refine` to snap picks 2.. onto the image patch around pick 1 by correlation. It
     reports the score and how far each pick moved, and declines poor matches.
   - `--px-sigma` is how well you placed the picks, in pixels: 1.5 by default, about 0.7 after
     `--refine`.

Reading the result:

- A residual far above its sigma means that pick is not the same point. The tool warns above
  3 sigma.
- Rays that meet at only a few degrees fix the depth poorly. Add a frame from further round.
- Distances between two triangulated points also carry the scale sigma: every length is
  uncertain by `scale_sigma` (about 1%) as a fraction of itself, on top of the points' own
  sigmas.

Each pick is placed using the camera pose at the moment its image row was read (the camera has a
rolling shutter), so picks near the top and bottom of a frame taken while turning are still
accurate.

## Files

| File | What |
|---|---|
| `bundle.json` | Camera intrinsics, image size, rolling-shutter readout, frame count, conventions; `video` when the frames are in a video. |
| `accuracy.json` | How good the scan is: scale and gravity sigma, pixel noise, covariance calibration, untracked stretches. |
| `frames.csv` | One row per video frame (see below). |
| `frames_Rt.npy` | (N, 3, 4) float64: each frame's world-to-camera [R \| t], so x_cam = R·X + t. NaN where there is no pose. |
| `frames_cov.npy` | (N, 6, 6): the pose covariance of refined frames. Order: rotation (radians, a small turn of the camera axes: R ← Exp(φ)·R), then the camera centre (metres, world). NaN where not refined. |
| `points_xyz.npy`, `points_cov.npy`, `points_rgb.npy` | The map points: position (M, 3), covariance (M, 3, 3) in m², colour (M, 3). |
| `points.csv` | The same, readable. Also: number of views, reprojection rms, distance from the nearest camera, widest angle between views. |
| `observations.npy` | (K, 4): point index, frame, x, y. The keyframe pixels each point was measured at. These pixels are straightened for the rolling shutter, so they can differ by a pixel or two from what the image shows. |
| `planes.json` | Flat areas (see below). |
| `points.ply` | The map points as a coloured point cloud. |
| `dense.ply` | Dense stereo points (about a million): the best picture of what was covered. Noisier than the map points, and without covariances. |
| `surface.ply` | A draft triangle surface between confident map points, as separate triangles with vertex colours. Context only. |
| `capture/` | The recording as it came off the phone: the frames (`video.mp4`, or `frames/NNNNNN.jpg`), raw IMU, calibration. |
| `log.txt` | The processing log. |

`frames.csv` columns:

| Column | Meaning |
|---|---|
| `frame`, `image` | Index and image path (relative to the bundle); empty when the frames are in a video. |
| `t` | Seconds from the first frame. |
| `status` | `vision`: posed from the map. `inertial`: tracking was lost and the pose comes from the IMU alone (trust it less). `none`: no pose. |
| `refined` | 1 if the pose was fitted to the final map. Then `rms_px` is the fit, `tracks` the features used, and `sigma_pos_mm`, `sigma_rot_deg` the 1-sigma. |
| `cx, cy, cz` | The camera centre (world). |
| `qw, qx, qy, qz` | Camera-to-world rotation (= Rᵀ). |
| `wx, wy, wz` | Turn rate (rad/s, camera axes), for the rolling shutter. |
| `vx, vy, vz` | Velocity (m/s, world), for the rolling shutter. |
| `video_frame` | With a video: the frame's index in it, in presentation order (−1 if it is missing from the video). |

### Video

A phone bundle usually holds its frames as one H.264 video, `capture/video.mp4`, at a higher
resolution than the scanner tracked (`bundle.json: video`: `tracker_scale` 2 means the scanner
worked on frames shrunk by 2). Everything in the bundle (intrinsics, observations, pixel errors)
is in the video's pixels. `scanq image F` decodes frame F from the video by itself; for other
tools, `scanq image F -o frame.png` writes one frame out. The video has no B-frames and a sync
frame every second, and its timestamps are the frames' sensor timestamps.

The frame timestamp is the middle of the image readout. Row y was read
(y / height − 0.5) × readout seconds after it.

`planes.json` is a list. Each flat area has:

- `normal`, facing the cameras that saw it, and `d`, so that the plane is normal·X = d;
- `centroid`, `points` (count), `rms_mm` (scatter about the plane), `tilt_deg` (from horizontal);
- `outlines`: one convex polygon per patch, in world coordinates. A table interrupted by objects
  can have several patches. Stray points are left out of the outlines;
- `area_m2`: the area of the 10 cm cells that hold its points (less than the outlines when the
  points are patchy);
- `point_indices` into the point arrays.

An area at least partly flat usually shows up here; that is a good start for walls, floors and
table tops. The outlines show only where points were found, not the edges of the real surface.

## How accurate

- **Point covariances** come from each point's observations, given the final camera poses. They
  are then multiplied by the factor in `accuracy.json: covariance_calibration`. That factor is
  measured: it is how far points on flat areas actually scatter about their planes, against what
  their covariances claim. Typically it is 1.5–2.
- **Frame pose sigmas** are each frame's fit to the map. They do not include the map's own slow
  drift over a long scan. Two frames a minute apart may disagree by more than their sigmas
  suggest, so prefer picks from frames close in time, or check consistency with the residuals.
- **Loop closure** (`accuracy.json` field `loop_closed`) is true when the phone applied a
  trajectory correction from repeated views and the IMU after Stop. The frame poses,
  points and surface include that correction. Earlier bundles omit the field.
- **Scale** (`scale_sigma`) estimates a single error shared by all lengths. After loop
  closure it is null because scale varies along the route and its uncertainty has not
  been calibrated. Point and frame covariances do not include this uncertainty.
  Gravity (`gravity_sigma_deg`) is how far "up" may be off.
- **Untracked stretches** (`accuracy.json: untracked_stretches_s`) have no vision pose. Don't
  pick in those frames.

## Using it in Blender

Import `dense.ply`, `points.ply` or `surface.ply` with File › Import › Stanford (.ply). Blender is
z-up and in metres, as here.

To place a camera as frame N:
- location = (cx, cy, cz);
- rotation = the matrix from (qw, qx, qy, qz) times diag(1, −1, −1). Blender cameras look down
  their −z with y up.
- Sensor fit horizontal, sensor width 36 mm, focal length = fx / width × 36 mm. The shift comes
  from cx, cy.

Use the frame image as the camera's background image to trace or check a model against it.

## Making a bundle

From a recording made with SfM Scan (it records every scan):

```sh
sfm_host export RECORDING_DIR OUT_DIR
```

It replays the recording through the scanner as the phone runs it. Then it:
- refits every frame to the final map;
- computes the point covariances and finds the flat areas;
- writes everything above.

The recording's files are hard-linked into `capture/`, not copied.
