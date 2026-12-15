"""Reading a capture bundle (see the bundle's README.md)."""
import csv
import json
import os

import numpy as np

from . import geom


class BundleError(Exception):
    pass


def find_bundle(path=None):
    """The bundle at `path`, else $SCANQ_BUNDLE, else the bundle this copy of scanq sits in,
    else the current directory."""
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    for p in (path, os.environ.get("SCANQ_BUNDLE"), os.path.dirname(here), here, os.getcwd()):
        if p and os.path.isfile(os.path.join(p, "bundle.json")):
            return p
    raise BundleError("no bundle found (give -b DIR, a directory holding bundle.json)")


class Bundle:
    def __init__(self, path=None):
        self.dir = find_bundle(path)
        with open(self._p("bundle.json")) as f:
            self.meta = json.load(f)
        with open(self._p("accuracy.json")) as f:
            self.accuracy = json.load(f)
        c = self.meta["camera"]
        self.K = np.array([[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1.0]])
        self.width, self.height = c["width"], c["height"]
        self.readout = c.get("rolling_shutter_readout_s") or 0.0
        self._frames = self._points = self._planes = None
        self._clouds = {}

    def _p(self, name):
        return os.path.join(self.dir, name)

    # ---- frames ----
    @property
    def frames(self):
        if self._frames is None:
            rows = list(csv.DictReader(open(self._p("frames.csv"))))
            n = len(rows)

            def col(k):
                return np.array([float(r[k]) if r[k] != "" else np.nan for r in rows])

            f = {
                "image": [r["image"] for r in rows],
                "t": col("t"),
                "status": np.array([r["status"] for r in rows]),
                "refined": np.array([r["refined"] == "1" for r in rows]),
                "tracks": col("tracks"),
                "rms_px": col("rms_px"),
                "center": np.stack([col("cx"), col("cy"), col("cz")], 1),
                "sigma_pos_mm": col("sigma_pos_mm"),
                "sigma_rot_deg": col("sigma_rot_deg"),
                "w": np.stack([col("wx"), col("wy"), col("wz")], 1),
                "v": np.stack([col("vx"), col("vy"), col("vz")], 1),
            }
            Rt = np.load(self._p("frames_Rt.npy"))
            f["R"], f["tvec"] = Rt[:, :, :3], Rt[:, :, 3]
            f["cov"] = np.load(self._p("frames_cov.npy"))
            f["n"] = n
            self._frames = f
        return self._frames

    def frame_index(self, k):
        f = self.frames
        if not 0 <= k < f["n"]:
            raise BundleError(f"frame {k} out of range 0..{f['n'] - 1}")
        return k

    def has_pose(self, k):
        return self.frames["status"][self.frame_index(k)] != "none"

    def pose(self, k, row=None):
        """World-to-camera (R, t) of frame k; at image row `row` if given (rolling shutter)."""
        f = self.frames
        k = self.frame_index(k)
        if f["status"][k] == "none":
            raise BundleError(f"frame {k} has no pose (status none: tracking was lost)")
        R, t = f["R"][k], f["tvec"][k]
        if row is None or not self.readout:
            return R, t
        dt = (row / self.height - 0.5) * self.readout
        w, v = np.nan_to_num(f["w"][k]), np.nan_to_num(f["v"][k])
        Rr = geom.exp_so3(-w * dt) @ R
        c = -R.T @ t + v * dt
        return Rr, -Rr @ c

    def pose_cov(self, k):
        """6x6 covariance of (rotation in camera axes, centre in world) or a loose stand-in for
        frames that were not refined."""
        f = self.frames
        if f["refined"][k]:
            return f["cov"][k], True
        C = np.zeros((6, 6))
        C[:3, :3] = np.eye(3) * np.radians(0.2) ** 2
        C[3:, 3:] = np.eye(3) * 0.005**2
        return C, False

    def center(self, k):
        return self.frames["center"][self.frame_index(k)]

    def image_path(self, k):
        return self._p(self.frames["image"][self.frame_index(k)])

    def image(self, k):
        from PIL import Image

        return Image.open(self.image_path(k)).convert("RGB")

    def gray(self, k):
        from PIL import Image

        return np.asarray(Image.open(self.image_path(k)).convert("L"), dtype=np.float64)

    # ---- map ----
    @property
    def points(self):
        if self._points is None:
            p = {
                "xyz": np.load(self._p("points_xyz.npy")),
                "cov": np.load(self._p("points_cov.npy")),
                "rgb": np.load(self._p("points_rgb.npy")).astype(np.uint8),
            }
            o = np.load(self._p("observations.npy"))
            p["obs_point"], p["obs_frame"], p["obs_px"] = o[:, 0].astype(int), o[:, 1].astype(int), o[:, 2:4]
            self._points = p
        return self._points

    @property
    def planes(self):
        if self._planes is None:
            with open(self._p("planes.json")) as f:
                self._planes = json.load(f)
        return self._planes

    def plane(self, pid):
        for P in self.planes:
            if P["id"].lower() == str(pid).lower() or P["id"][1:] == str(pid):
                return P
        raise BundleError(f"no plane {pid} (scanq info lists them)")

    def cloud(self, which):
        """xyz (N,3) and rgb (N,3) of 'points', 'dense' or 'surface' (corners, 3 per triangle)."""
        if which not in self._clouds:
            if which == "points":
                self._clouds[which] = (self.points["xyz"], self.points["rgb"])
            else:
                name = {"dense": "dense.ply", "surface": "surface.ply"}[which]
                if not os.path.isfile(self._p(name)):
                    raise BundleError(f"this bundle has no {name}")
                self._clouds[which] = read_ply(self._p(name))
        return self._clouds[which]


def read_ply(path):
    """Vertices of a binary little-endian PLY with float xyz and uchar rgb, as written by export."""
    with open(path, "rb") as f:
        n = 0
        while True:
            line = f.readline().decode("ascii").strip()
            if line.startswith("element vertex"):
                n = int(line.split()[2])
            if line == "end_header":
                break
        dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
        v = np.frombuffer(f.read(n * dt.itemsize), dtype=dt, count=n)
    return np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64), np.stack([v["r"], v["g"], v["b"]], 1)
