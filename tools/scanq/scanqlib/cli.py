"""scanq: command-line queries on a capture bundle. `scanq -h`, `scanq COMMAND -h`."""
import argparse
import json
import sys

import numpy as np

from . import draw, geom
from .bundle import Bundle, BundleError

# ---------------------------------------------------------------- arguments


def parse_pick(s):
    """'F:x,y' -> (F, array([x, y]))."""
    try:
        f, xy = s.split(":")
        x, y = xy.split(",")
        return int(f), np.array([float(x), float(y)])
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{s}' is not a pick FRAME:X,Y (e.g. 120:412.5,288)")


def parse_xyz(s):
    """'x,y,z[=label]' -> (array, label)."""
    label = None
    if "=" in s:
        s, label = s.split("=", 1)
    try:
        v = np.array([float(a) for a in s.split(",")])
        assert v.shape == (3,)
        return v, label
    except (ValueError, AssertionError):
        raise argparse.ArgumentTypeError(f"'{s}' is not a point X,Y,Z (metres, optionally =label)")


def parse_xy(s):
    label = None
    if "=" in s:
        s, label = s.split("=", 1)
    try:
        x, y = (float(a) for a in s.split(","))
        return np.array([x, y]), label
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{s}' is not a pixel X,Y (optionally =label)")


def parse_clip(s):
    """'z=0.6:0.8' (either side may be empty) -> (axis, lo, hi)."""
    try:
        a, r = s.split("=")
        lo, hi = r.split(":")
        return "xyz".index(a.strip().lower()), float(lo) if lo else -np.inf, float(hi) if hi else np.inf
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{s}' is not a clip AXIS=LO:HI (e.g. z=0.6:0.8, x=:1.5)")


def out_line(path, what):
    if path:
        print(f"{what}: {path}")


def fmt(v, d=4):
    return ",".join(f"{a:.{d}f}" for a in v)


# ---------------------------------------------------------------- info


def cmd_info(b, a):
    m, acc, f = b.meta, b.accuracy, b.frames
    c = m["camera"]
    st = f["status"]
    pts = b.points["xyz"]
    lo, hi = np.percentile(pts, 2, axis=0), np.percentile(pts, 98, axis=0)
    info = {
        "bundle": b.dir,
        "recording": m.get("recording"),
        "duration_s": m["duration_s"],
        "frames": int(f["n"]),
        "frames_by_status": {s: int((st == s).sum()) for s in ("vision", "inertial", "none")},
        "frames_refined": int(f["refined"].sum()),
        "camera": {k: c[k] for k in ("width", "height", "fx", "fy", "cx", "cy", "rolling_shutter_readout_s")},
        "world": m["world"],
        "metric": acc["metric"],
        "scale_sigma_pct": None if acc["scale_sigma"] is None else 100 * acc["scale_sigma"],
        "pixel_sigma_map": acc["pixel_sigma"],
        "covariance_calibration": acc["covariance_calibration"],
        "frame_sigma_pos_mm_median": acc["frame_sigma_pos_mm_median"],
        "points": int(len(pts)),
        "point_sigma_max_mm_median": acc["point_sigma_max_mm_median"],
        "extent_2_98pct": {"min": lo.round(3).tolist(), "max": hi.round(3).tolist()},
        "camera_path_extent": {"min": np.nanmin(f["center"][st == "vision"], 0).round(3).tolist(),
                               "max": np.nanmax(f["center"][st == "vision"], 0).round(3).tolist()},
        "untracked_stretches_s": acc["untracked_stretches_s"],
        "planes": [
            {k: P[k] for k in ("id", "normal", "d", "centroid", "points", "rms_mm", "tilt_deg", "area_m2")} for P in b.planes
        ],
    }
    if a.json:
        print(json.dumps(info, indent=1))
        return
    print(f"bundle {b.dir}  (recording {info['recording']})")
    print(f"  {info['duration_s']:.1f} s, {f['n']} frames {c['width']}x{c['height']}: "
          + ", ".join(f"{v} {k}" for k, v in info["frames_by_status"].items()) + f"; {info['frames_refined']} refined")
    print(f"  camera fx {c['fx']:.2f} fy {c['fy']:.2f} cx {c['cx']:.2f} cy {c['cy']:.2f}, pinhole, rolling shutter "
          f"{1e3 * (c.get('rolling_shutter_readout_s') or 0):.1f} ms")
    print(f"  world: {m['world']}; metres")
    sc = info["scale_sigma_pct"]
    print(f"  metric: {acc['metric']}, scale sigma {sc:.2f}% (every length shares this error)" if sc is not None else f"  metric: {acc['metric']}")
    print(f"  map points {len(pts)}, median worst-axis sigma {acc['point_sigma_max_mm_median']:.1f} mm "
          f"(covariances already x{acc['covariance_calibration']:.2f} for the scatter seen on flat areas)")
    print(f"  points span (2-98%): x {lo[0]:.2f}..{hi[0]:.2f}  y {lo[1]:.2f}..{hi[1]:.2f}  z {lo[2]:.2f}..{hi[2]:.2f} m")
    cp = info["camera_path_extent"]
    print(f"  camera path: x {cp['min'][0]:.2f}..{cp['max'][0]:.2f}  y {cp['min'][1]:.2f}..{cp['max'][1]:.2f}  z {cp['min'][2]:.2f}..{cp['max'][2]:.2f} m")
    if acc["untracked_stretches_s"]:
        print("  untracked (no pose or IMU-only): " + ", ".join(f"{s:.1f}-{e:.1f} s" for s, e in acc["untracked_stretches_s"]))
    print(f"  flat areas ({len(b.planes)}):")
    for P in b.planes:
        n = np.array(P["normal"])
        kind = "horizontal, faces up" if n[2] > 0.95 else "horizontal, faces down" if n[2] < -0.95 else "vertical" if abs(n[2]) < 0.1 else "sloped"
        print(f"    {P['id']:>4}: normal ({fmt(n, 3)}) {kind}, at ({fmt(P['centroid'], 3)}), {P['points']} points, "
              f"rms {P['rms_mm']:.1f} mm, {len(P['outlines'])} patch{'es' if len(P['outlines']) > 1 else ''} {P['area_m2']:.2f} m^2")


# ---------------------------------------------------------------- frames


def looking(b, k):
    R = b.frames["R"][k]
    return R[2]  # the camera's z axis in world


def seen_in(b, X, margin=8):
    """Frames with a pose whose image holds X: (frames, pixels, depths)."""
    f = b.frames
    ok = np.where(f["status"] != "none")[0]
    p = np.einsum("nij,j->ni", f["R"][ok], X) + f["tvec"][ok]
    z = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = b.K[0, 0] * p[:, 0] / z + b.K[0, 2]
        v = b.K[1, 1] * p[:, 1] / z + b.K[1, 2]
    inside = (z > 0.05) & (u >= margin) & (u < b.width - margin) & (v >= margin) & (v < b.height - margin)
    return ok[inside], np.stack([u, v], 1)[inside], z[inside]


def spread_pick(b, X, ks, count, uv=None):
    """`count` of frames `ks` that see X from directions as different as possible, preferring
    refined frames, nearer ones and ones that have it away from the image's edges (uv: its pixels
    there); greedy, starting from the best."""
    f = b.frames
    if not len(ks):
        return []
    d = X - f["center"][ks]
    dist = np.linalg.norm(d, axis=1)
    d /= dist[:, None]
    score = np.where(f["refined"][ks], 1.0, 0.5) / dist
    if uv is not None:
        edge = np.minimum.reduce([uv[:, 0], b.width - uv[:, 0], uv[:, 1], b.height - uv[:, 1]])
        score = score * (0.2 + 0.8 * np.clip(edge / (0.25 * b.height), 0, 1))
    chosen = [int(np.argmax(score))]
    while len(chosen) < min(count, len(ks)):
        ang = np.degrees(np.arccos(np.clip(d @ d[chosen].T, -1, 1))).min(axis=1)
        val = np.minimum(ang, 40) * score
        val[chosen] = -1
        j = int(np.argmax(val))
        if val[j] <= 0:
            break
        chosen.append(j)
    return [int(ks[j]) for j in chosen]


def cmd_frames(b, a):
    f = b.frames
    rows = []
    if a.sees is not None:
        X = a.sees[0]
        ks, uv, z = seen_in(b, X)
        if a.best:
            pick = spread_pick(b, X, ks, a.best, uv)
            sel = [list(ks).index(k) for k in pick]
            ks, uv, z = ks[sel], uv[sel], z[sel]
        for k, p, d in zip(ks, uv, z):
            rows.append({"frame": int(k), "t": round(float(f["t"][k]), 3), "status": str(f["status"][k]),
                         "refined": bool(f["refined"][k]), "px": [round(float(p[0]), 1), round(float(p[1]), 1)],
                         "distance_m": round(float(d), 3)})
        if not a.json:
            print(f"{len(rows)} frames see ({fmt(X, 3)})" + (" (most different directions first)" if a.best else "")
                  + "; occlusion is not checked: look at the image")
    else:
        lo, hi = 0, f["n"]
        if a.range:
            lo, hi = (int(x) for x in a.range.split(":"))
        for k in range(lo, min(hi, f["n"]), a.every):
            r = {"frame": k, "t": round(float(f["t"][k]), 3), "status": str(f["status"][k]), "refined": bool(f["refined"][k])}
            if f["status"][k] != "none":
                r["center"] = f["center"][k].round(4).tolist()
                r["looking"] = looking(b, k).round(3).tolist()
                if f["refined"][k]:
                    r["sigma_pos_mm"] = round(float(f["sigma_pos_mm"][k]), 2)
            rows.append(r)
    if a.json:
        print(json.dumps(rows, indent=1))
        return
    for r in rows:
        extra = ""
        if "px" in r:
            extra = f"  px {r['px'][0]:7.1f},{r['px'][1]:6.1f}  distance {r['distance_m']:.2f} m"
        elif "center" in r:
            extra = f"  at ({fmt(r['center'], 3)}) looking ({fmt(r['looking'], 2)})"
            if "sigma_pos_mm" in r:
                extra += f"  sigma {r['sigma_pos_mm']:.1f} mm"
        print(f"{r['frame']:6d}  t {r['t']:7.2f}  {r['status']:8s}{' refined' if r['refined'] else '        '}{extra}")


# ---------------------------------------------------------------- image


def colormap(x):
    """0..1 -> RGB (blue, cyan, green, yellow, red)."""
    stops = np.array([[48, 18, 160], [30, 140, 255], [40, 220, 120], [250, 220, 30], [230, 40, 30]], float)
    x = np.clip(np.asarray(x, float), 0, 1) * (len(stops) - 1)
    i = np.minimum(x.astype(int), len(stops) - 2)
    t = (x - i)[..., None]
    return (stops[i] * (1 - t) + stops[i + 1] * t).astype(np.uint8)


def visible_points(b, k, cell=8):
    """Map points in frame k's view that are not behind nearer ones: pixels and depths."""
    R, t = b.pose(k)
    uv, z = geom.project(b.K, R, t, b.points["xyz"])
    ok = (z > 0.05) & (uv[:, 0] >= 0) & (uv[:, 0] < b.width) & (uv[:, 1] >= 0) & (uv[:, 1] < b.height)
    idx = np.where(ok)[0]
    c = (uv[idx, 1] // cell).astype(int) * 10000 + (uv[idx, 0] // cell).astype(int)
    near = {}
    for i, cc in zip(idx, c):
        near[cc] = min(near.get(cc, np.inf), z[i])
    keep = np.array([z[i] <= 1.25 * near[cc] for i, cc in zip(idx, c)], bool) if len(idx) else np.zeros(0, bool)
    idx = idx[keep]
    return idx, uv[idx], z[idx]


def cmd_image(b, a):
    k = b.frame_index(a.frame)
    img = b.image(k)
    x0, y0, x1, y1 = 0, 0, b.width, b.height
    if a.crop:
        x0, y0, x1, y1 = (int(round(float(v))) for v in a.crop.split(","))
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(b.width, x1), min(b.height, y1)
        if x1 - x0 < 4 or y1 - y0 < 4:
            raise BundleError("--crop X0,Y0,X1,Y1 is empty")
    zoom = a.zoom or (min(4.0, max(1.0, 640 / max(x1 - x0, y1 - y0))) if a.crop else 1.0)
    img = img.crop((x0, y0, x1, y1)).resize((int((x1 - x0) * zoom), int((y1 - y0) * zoom)),
                                             resample=0 if zoom >= 3 else 3)  # nearest when much enlarged
    from PIL import ImageDraw

    dr = ImageDraw.Draw(img, "RGBA")

    def to_img(p):
        return ((p[0] - x0 + 0.5) * zoom - 0.5, (p[1] - y0 + 0.5) * zoom - 0.5)

    notes = []
    if a.points:
        if not b.has_pose(k):
            notes.append("no pose: --points skipped")
        else:
            idx, uv, z = visible_points(b, k)
            if len(z):
                lo, hi = np.percentile(z, 3), np.percentile(z, 97)
                col = colormap((z - lo) / max(hi - lo, 1e-6))
                for (u, v), c in zip(uv, col):
                    if x0 <= u < x1 and y0 <= v < y1:
                        X, Y = to_img((u, v))
                        dr.ellipse([X - 1.5, Y - 1.5, X + 1.5, Y + 1.5], fill=tuple(int(q) for q in c) + (230,))
                notes.append(f"map points coloured by distance: blue {lo:.2f} m .. red {hi:.2f} m")
    for i, (F, uv) in enumerate(a.pick or []):
        color = draw.PALETTE[i % len(draw.PALETTE)]
        if F == k:
            draw.marker(dr, to_img(uv), f"{F}:{uv[0]:.0f},{uv[1]:.0f}", color)
            continue
        if not (b.has_pose(F) and b.has_pose(k)):
            notes.append(f"pick {F}: no pose, no epipolar line")
            continue
        RF, tF = b.pose(F, uv[1])
        c, d = geom.ray(b.K, RF, tF, uv)
        R, t = b.pose(k)
        depths = np.geomspace(0.05, 30, 400)
        P, zc = geom.project(b.K, R, t, c + depths[:, None] * d)
        good = zc > 0.02
        line = [to_img(p) for p in P[good]]
        if len(line) >= 2:
            dr.line(line, fill=color + (200,), width=1)
            last = None
            for D in (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.8, 1, 1.5, 2, 3, 5, 8):
                p, zz = geom.project(b.K, R, t, c + D * d)
                if zz[0] > 0.02:
                    X, Y = to_img(p[0])
                    if last is not None and np.hypot(X - last[0], Y - last[1]) < 22:
                        continue
                    last = (X, Y)
                    dr.ellipse([X - 2, Y - 2, X + 2, Y + 2], fill=color)
                    draw.text(dr, (X + 4, Y + 2), f"{D:g}m", fill=color, size=10)
            draw.text(dr, line[-1], f"from {F}:{uv[0]:.0f},{uv[1]:.0f}", fill=color, size=11)
        else:
            notes.append(f"pick {F}: its ray is behind this camera")
    for i, (X, label) in enumerate(a.point or []):
        if not b.has_pose(k):
            break
        R, t = b.pose(k)
        p, z = geom.project(b.K, R, t, X)
        if z[0] > 0:
            color = draw.PALETTE[(i + 3) % len(draw.PALETTE)]
            draw.marker(dr, to_img(p[0]), label or f"({fmt(X, 3)})", color)
            inside = 0 <= p[0][0] < b.width and 0 <= p[0][1] < b.height
            notes.append(f"{label or fmt(X, 3)} -> {p[0][0]:.1f},{p[0][1]:.1f} at {z[0]:.2f} m" + ("" if inside else " (outside the frame)"))
        else:
            notes.append(f"{label or fmt(X, 3)} is behind the camera")
    for i, (uv, label) in enumerate(a.mark or []):
        draw.marker(dr, to_img(uv), label or f"{uv[0]:.0f},{uv[1]:.0f}", draw.PALETTE[(i + 5) % len(draw.PALETTE)])
    if not a.no_rulers:
        img, dr = draw.rulers(img, lambda v: (v - x0 + 0.5) * zoom - 0.5, lambda v: (v - y0 + 0.5) * zoom - 0.5,
                              (x0, x1), (y0, y1), "x px", "y px", grid=a.grid)
        f = b.frames
        draw.text(dr, (34, 2), f"frame {k}  t {f['t'][k]:.2f} s  {f['status'][k]}", size=12, fill=(255, 230, 120))
    path = draw.save(img, a.out, f"scanq-frame{k}")
    out_line(path, "image")
    if path:
        for n in notes:
            print("  " + n)


# ---------------------------------------------------------------- view

VIEWS = {  # right, up, into the screen
    "top": ((1, 0, 0), (0, 1, 0), (0, 0, -1)),
    "bottom": ((1, 0, 0), (0, -1, 0), (0, 0, 1)),
    "front": ((1, 0, 0), (0, 0, 1), (0, 1, 0)),
    "back": ((-1, 0, 0), (0, 0, 1), (0, -1, 0)),
    "left": ((0, -1, 0), (0, 0, 1), (1, 0, 0)),
    "right": ((0, 1, 0), (0, 0, 1), (-1, 0, 0)),
}


def axis_name(v):
    i = int(np.argmax(np.abs(v)))
    return ("-" if v[i] < 0 else "") + "xyz"[i]


def look_at(eye, at, up=(0, 0, 1)):
    fwd = np.asarray(at, float) - eye
    fwd /= np.linalg.norm(fwd)
    up = np.asarray(up, float)
    if abs(fwd @ up) > 0.99:
        up = np.array([0, 1.0, 0])
    right = np.cross(fwd, up)
    right /= np.linalg.norm(right)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd])
    return R, -R @ eye


def splat(W, H, u, v, depth, rgb, radius):
    """Nearest-wins points into an image (background dark)."""
    img = np.full((H, W, 3), 18, np.uint8)
    if not len(u):
        return img
    offs = [(dx, dy) for dx in range(-radius, radius + 1) for dy in range(-radius, radius + 1) if dx * dx + dy * dy <= radius * radius + radius]
    U = np.concatenate([np.round(u).astype(int) + dx for dx, dy in offs])
    V = np.concatenate([np.round(v).astype(int) + dy for dx, dy in offs])
    D = np.tile(depth, len(offs))
    C = np.tile(rgb, (len(offs), 1))
    ok = (U >= 0) & (U < W) & (V >= 0) & (V < H)
    U, V, D, C = U[ok], V[ok], D[ok], C[ok]
    pix = V * W + U
    o = np.lexsort((D, pix))
    first = np.ones(len(o), bool)
    first[1:] = pix[o][1:] != pix[o][:-1]
    sel = o[first]
    img.reshape(-1, 3)[pix[sel]] = C[sel]
    return img


def cloud_colors(b, a, X, rgb, keep):
    if a.color == "rgb":
        return rgb
    if a.color == "height":
        lo, hi = np.percentile(X[:, 2], 2), np.percentile(X[:, 2], 98)
        return colormap((X[:, 2] - lo) / max(hi - lo, 1e-6))
    if a.color == "sigma":
        if a.cloud != "points":
            raise BundleError("--color sigma needs --cloud points")
        s = np.sqrt(np.linalg.eigvalsh(b.points["cov"][keep])[:, -1]) * 1e3
        return colormap(np.log10(np.clip(s, 1, 100)) / 2)  # 1 mm blue .. 100 mm red
    raise BundleError(f"unknown --color {a.color}")


def cmd_view(b, a):
    X, rgb = b.cloud(a.cloud)
    keep = np.ones(len(X), bool)
    for ax, lo, hi in a.clip or []:
        keep &= (X[:, ax] >= lo) & (X[:, ax] <= hi)
    tri = None
    if a.cloud == "surface":
        k3 = keep.reshape(-1, 3).all(axis=1)
        tri = X.reshape(-1, 3, 3)[k3]
        tcol = rgb.reshape(-1, 3, 3)[k3].mean(axis=1)
        X, rgb = X[np.repeat(k3, 3)], rgb[np.repeat(k3, 3)]
    else:
        X, rgb = X[keep], rgb[keep]
    if not len(X):
        raise BundleError("nothing left after --clip")
    col = cloud_colors(b, a, X, rgb, keep) if tri is None else None
    W = H = a.size
    notes = []
    frame_bg = None
    if a.view in VIEWS:  # orthographic, fitted
        r, u, d = (np.array(v, float) for v in VIEWS[a.view])
        pu, pv, pd = X @ r, X @ u, X @ d
        lo_u, hi_u = np.percentile(pu, 0.5), np.percentile(pu, 99.5)
        lo_v, hi_v = np.percentile(pv, 0.5), np.percentile(pv, 99.5)
        if a.at is not None:
            half = a.half or 1.0
            cu, cv = a.at[0] @ r, a.at[0] @ u
            lo_u, hi_u, lo_v, hi_v = cu - half, cu + half, cv - half, cv + half
        pad = 0.04 * max(hi_u - lo_u, hi_v - lo_v, 1e-3)
        lo_u, hi_u, lo_v, hi_v = lo_u - pad, hi_u + pad, lo_v - pad, hi_v + pad
        s = min(a.size / (hi_u - lo_u), a.size / (hi_v - lo_v))
        W, H = int(np.ceil((hi_u - lo_u) * s)), int(np.ceil((hi_v - lo_v) * s))

        def to_px(P):
            P = np.atleast_2d(P)
            return np.stack([(P @ r - lo_u) * s, (hi_v - P @ u) * s], 1), P @ d

        notes.append(f"orthographic from {a.view}: right is {axis_name(r)}, up is {axis_name(u)}, {s:.0f} px per metre")
    else:  # perspective
        if a.view.startswith("frame:"):
            k = b.frame_index(int(a.view.split(":")[1]))
            R, t = b.pose(k)
            sc = a.size / max(b.width, b.height)
            W, H = int(round(b.width * sc)), int(round(b.height * sc))
            K = b.K.copy()
            K[:2] *= sc
            if a.over:
                frame_bg = np.asarray(b.image(k).resize((W, H)))
            notes.append(f"perspective from frame {k}'s camera, scaled x{sc:.2f} (frame pixel = image pixel / {sc:.2f})")
        elif a.view.startswith("eye:"):
            eye = np.array([float(v) for v in a.view[4:].split(",")])
            at = a.at[0] if a.at is not None else np.median(X, axis=0)
            R, t = look_at(eye, at)
            f = 0.5 * a.size / np.tan(np.radians(a.fov) / 2)
            K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
            notes.append(f"perspective from ({fmt(eye, 2)}) at ({fmt(at, 2)}), {a.fov:g} deg field of view")
        else:
            raise BundleError(f"unknown view '{a.view}': top, bottom, front, back, left, right, frame:F, eye:X,Y,Z")

        def to_px(P):
            uv, z = geom.project(K, R, t, P)
            return uv, z

    if tri is None:
        uv, z = to_px(X)
        ok = z > 0.02
        img = splat(W, H, uv[ok, 0], uv[ok, 1], z[ok], col[ok], a.radius)
        if frame_bg is not None:
            m = img.sum(axis=2) > 3 * 18
            bg = (frame_bg * 0.75).astype(np.uint8)
            img = np.where(m[..., None], (0.6 * img + 0.4 * frame_bg).astype(np.uint8), bg)
        from PIL import Image

        pic = Image.fromarray(img)
    else:
        from PIL import Image, ImageDraw

        pic = Image.fromarray(frame_bg if frame_bg is not None else np.full((H, W, 3), 18, np.uint8))
        dr0 = ImageDraw.Draw(pic, "RGBA")
        uv, z = to_px(tri.reshape(-1, 3))
        uv, z = uv.reshape(-1, 3, 2), z.reshape(-1, 3)
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        light = np.array([0.3, -0.5, 0.8])
        light /= np.linalg.norm(light)
        shade = 0.45 + 0.55 * np.abs(n @ light)
        c = tcol if a.color == "rgb" else colormap((tri[:, :, 2].mean(1) - np.percentile(tri[:, :, 2], 2)) / max(np.ptp(tri[:, :, 2]), 1e-6))
        c = np.clip(c * shade[:, None], 0, 255).astype(int)
        alpha = 170 if frame_bg is not None else 255
        for i in np.argsort(-z.mean(1)):
            if (z[i] > 0.02).all():
                dr0.polygon([tuple(p) for p in uv[i]], fill=tuple(c[i]) + (alpha,))
    from PIL import ImageDraw

    dr = ImageDraw.Draw(pic, "RGBA")
    if a.path:
        f = b.frames
        ks = np.where(f["status"] == "vision")[0]
        C = f["center"][ks]
        P, z = to_px(C)
        seg = []
        for j in range(len(ks)):
            joined = j > 0 and ks[j] - ks[j - 1] < 15 and np.linalg.norm(C[j] - C[j - 1]) < 0.15
            if z[j] > 0.02 and (joined or not seg):
                seg.append(tuple(P[j]))
            else:
                if len(seg) > 1:
                    dr.line(seg, fill=(255, 255, 255, 150), width=1)
                seg = [tuple(P[j])] if z[j] > 0.02 else []
        if len(seg) > 1:
            dr.line(seg, fill=(255, 255, 255, 150), width=1)
        step = max(1, len(ks) // 12)
        for j in range(0, len(ks), step):
            if z[j] > 0.02:
                dr.ellipse([P[j][0] - 2, P[j][1] - 2, P[j][0] + 2, P[j][1] + 2], fill=(255, 255, 255))
                draw.text(dr, (P[j][0] + 3, P[j][1]), str(int(ks[j])), size=10)
    if a.planes:
        for i, Pl in enumerate(b.planes):
            color = draw.PALETTE[i % len(draw.PALETTE)]
            for o in Pl["outlines"]:
                P, z = to_px(np.array(o))
                if (z > 0.02).all() and len(P) > 2:
                    dr.line([tuple(p) for p in P] + [tuple(P[0])], fill=color + (220,), width=2)
                    c = P.mean(axis=0)
                    draw.text(dr, tuple(c), Pl["id"], fill=color, size=12)
    for i, (P3, label) in enumerate(a.point or []):
        p, z = to_px(P3)
        if z[0] > 0.02 or a.view in VIEWS:
            draw.marker(dr, tuple(p[0]), label or fmt(P3, 2), draw.PALETTE[i % len(draw.PALETTE)])
    if a.view in VIEWS:
        pic, dr = draw.rulers(pic, lambda v: (v * (1 if r.sum() > 0 else -1) - lo_u) * s,
                              lambda v: (hi_v - v * (1 if u.sum() > 0 else -1)) * s,
                              sorted([lo_u * np.sign(r.sum()), hi_u * np.sign(r.sum())]),
                              sorted([lo_v * np.sign(u.sum()), hi_v * np.sign(u.sum())]),
                              axis_name(r).lstrip("-") + " (m)", axis_name(u).lstrip("-") + " (m)", grid=a.grid)
    clip = " ".join(f"{'xyz'[ax]}={'' if np.isinf(lo) else lo}:{'' if np.isinf(hi) else hi}" for ax, lo, hi in a.clip or [])
    draw.text(dr, (4, 2), f"{a.cloud} {a.view}{'  clip ' + clip if clip else ''}", size=12, fill=(255, 230, 120))
    path = draw.save(pic, a.out, f"scanq-{a.view.replace(':', '')}")
    out_line(path, "image")
    if path:
        for n in notes:
            print("  " + n)


# ---------------------------------------------------------------- triangulate


def cmd_triangulate(b, a):
    picks = a.picks
    if len(picks) < 2:
        raise BundleError("give at least two picks FRAME:X,Y of the same point")
    for F, _ in picks:
        if not b.has_pose(F):
            raise BundleError(f"frame {F} has no pose; choose another (scanq frames --sees ...)")
    uvs = [uv.copy() for _, uv in picks]
    sig = [a.px_sigma] * len(picks)
    refine = []
    if a.refine:
        ref = b.gray(picks[0][0])
        for i in range(1, len(picks)):
            m, score = geom.match_patch(ref, picks[0][1], b.gray(picks[i][0]), picks[i][1], half=a.patch, search=a.search)
            ok = m is not None and score >= a.min_score
            refine.append({"pick": i, "frame": picks[i][0], "score": round(score, 3),
                           "moved_px": None if m is None else round(float(np.linalg.norm(m - picks[i][1])), 2), "used": bool(ok)})
            if ok:
                uvs[i] = m
                sig[i] = min(a.px_sigma, 0.7)
    obs = []
    for (F, _), uv, s in zip(picks, uvs, sig):
        R, t = b.pose(F, uv[1])
        C, refined = b.pose_cov(F)
        obs.append({"K": b.K, "R": R, "t": t, "uv": uv, "pose_cov": C, "refined": refined})
    X, cov, res, depth = triangulate_weighted(obs, sig)
    centers = [geom.ray(o["K"], o["R"], o["t"], o["uv"])[0] for o in obs]
    ang = geom.ray_angles(centers, X)
    max_angle = float(ang.max())
    ax, V = geom.ellipsoid(cov)
    norm_res = [float(np.linalg.norm(r) / s) for r, s in zip(res, sig)]
    chi2 = float(sum(n * n for n in norm_res))
    dof = 2 * len(obs) - 3
    scale = b.accuracy.get("scale_sigma")
    warnings = []
    if max_angle < 3:
        warnings.append(f"the rays meet at only {max_angle:.1f} deg: depth is poorly fixed; add a pick from a frame further round")
    for i, n in enumerate(norm_res):
        if n > 3:
            warnings.append(f"pick {i} ({picks[i][0]}:{uvs[i][0]:.1f},{uvs[i][1]:.1f}) is {n:.1f} sigma off: not the same point?")
    if any(d <= 0 for d in depth):
        warnings.append("the point is behind a camera: the picks do not match")
    for o, (F, _) in zip(obs, picks):
        if not o["refined"]:
            warnings.append(f"frame {F} has no refined pose (IMU only or few tracks): loose pose assumed")
    result = {
        "xyz": X.round(5).tolist(),
        "sigma_mm": (1e3 * np.sqrt(np.diag(cov))).round(2).tolist(),
        "ellipsoid_mm": (1e3 * ax).round(2).tolist(),
        "ellipsoid_axes": V.T.round(4).tolist(),
        "cov_m2": cov.tolist(),
        "max_ray_angle_deg": round(max_angle, 2),
        "chi2": round(chi2, 2), "dof": dof,
        "picks": [{"frame": F, "px": [round(float(uv[0]), 2), round(float(uv[1]), 2)], "residual_px": [round(float(r[0]), 2), round(float(r[1]), 2)],
                   "sigma_px": s, "distance_m": round(float(d), 3)} for (F, _), uv, r, s, d in zip(picks, uvs, res, sig, depth)],
        "scale_sigma_pct": None if scale is None else round(100 * scale, 2),
        "warnings": warnings,
    }
    if refine:
        result["refine"] = refine
    if a.json:
        print(json.dumps(result, indent=1))
        return
    print(f"point ({fmt(X, 4)}) m")
    print(f"  1-sigma x {result['sigma_mm'][0]:.1f}  y {result['sigma_mm'][1]:.1f}  z {result['sigma_mm'][2]:.1f} mm; "
          f"ellipsoid {result['ellipsoid_mm'][0]:.1f} x {result['ellipsoid_mm'][1]:.1f} x {result['ellipsoid_mm'][2]:.1f} mm, "
          f"longest along ({fmt(V[:, 0], 2)})")
    print(f"  rays meet at up to {max_angle:.1f} deg; chi2 {chi2:.1f} on {dof} dof"
          + (f"; lengths also carry the {100 * scale:.1f}% scale sigma" if scale else ""))
    for i, p in enumerate(result["picks"]):
        print(f"  pick {i}: {p['frame']}:{p['px'][0]:.1f},{p['px'][1]:.1f}  residual {p['residual_px'][0]:+.2f},{p['residual_px'][1]:+.2f} px "
              f"(sigma {p['sigma_px']:.2f})  {p['distance_m']:.2f} m away")
    for r in refine:
        print(f"  refine pick {r['pick']}: match score {r['score']:.2f}, moved {r['moved_px']} px, {'used' if r['used'] else 'NOT used'}")
    for w in warnings:
        print("  WARNING " + w)


def triangulate_weighted(obs, sig):
    """geom.triangulate with a pixel sigma per observation."""
    X, _, _, _ = geom.triangulate(obs, 1.0)
    H = np.zeros((3, 3))
    for _ in range(5):
        Hn, g = np.zeros((3, 3)), np.zeros(3)
        for o, s in zip(obs, sig):
            uv, JX, _, _ = geom.project_jac(o["K"], o["R"], o["t"], X)
            Hn += JX.T @ JX / s**2
            g += JX.T @ (uv - o["uv"]) / s**2
        X = X - np.linalg.solve(Hn, g)
    res, depth = [], []
    for o, s in zip(obs, sig):
        uv, JX, Jp, z = geom.project_jac(o["K"], o["R"], o["t"], X)
        S = s**2 * np.eye(2) + Jp @ o["pose_cov"] @ Jp.T
        H += JX.T @ np.linalg.solve(S, JX)
        res.append(uv - o["uv"])
        depth.append(z)
    return X, np.linalg.inv(H), np.array(res), np.array(depth)


# ---------------------------------------------------------------- project / locate


def cmd_project(b, a):
    X = a.xyz[0]
    ks = a.frames
    if not ks:
        cand, cuv, _ = seen_in(b, X)
        ks = spread_pick(b, X, cand, a.best, cuv)
    rows = []
    for k in ks:
        if not b.has_pose(k):
            rows.append({"frame": k, "error": "no pose"})
            continue
        R, t = b.pose(k)
        uv, z = geom.project(b.K, R, t, X)
        # The row's own time (rolling shutter): two passes.
        for _ in range(2):
            R, t = b.pose(k, uv[0][1])
            uv, z = geom.project(b.K, R, t, X)
        inside = z[0] > 0 and 0 <= uv[0][0] < b.width and 0 <= uv[0][1] < b.height
        rows.append({"frame": int(k), "px": [round(float(uv[0][0]), 2), round(float(uv[0][1]), 2)], "distance_m": round(float(z[0]), 3), "in_image": bool(inside)})
    if a.json:
        print(json.dumps(rows, indent=1))
        return
    for r in rows:
        if "error" in r:
            print(f"{r['frame']:6d}  {r['error']}")
        else:
            print(f"{r['frame']:6d}  px {r['px'][0]:7.1f},{r['px'][1]:6.1f}  {r['distance_m']:.2f} m{'' if r['in_image'] else '  (outside the image)'}")
    if rows:
        print("pick list for triangulate: " + " ".join(f"{r['frame']}:{r['px'][0]:.0f},{r['px'][1]:.0f}" for r in rows if r.get("in_image")))


def cmd_locate(b, a):
    F, uv = a.pick
    R, t = b.pose(F, uv[1])
    c, d = geom.ray(b.K, R, t, uv)
    found = []
    # Flat areas the ray meets inside their outline.
    for P in b.planes:
        n = np.array(P["normal"])
        den = n @ d
        if abs(den) < 1e-6:
            continue
        s = (P["d"] - n @ c) / den
        if s <= 0.05:
            continue
        X = c + s * d
        ctr = np.array(P["centroid"])
        e1 = np.cross(n, [0, 0, 1.0] if abs(n[2]) < 0.9 else [1.0, 0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(n, e1)
        q = np.array([(X - ctr) @ e1, (X - ctr) @ e2])
        inside = any(point_in_poly(q, np.stack([(np.array(o) - ctr) @ e1, (np.array(o) - ctr) @ e2], 1)) for o in P["outlines"])
        if inside:
            found.append({"source": f"plane {P['id']}", "xyz": X, "distance_m": s,
                          "along_ray_mm": 1e3 * max(P["rms_mm"] * 1e-3 / max(abs(den), 0.2), 1e-4)})
    # Map points near the pick.
    idx, puv, z = visible_points(b, F)
    near = np.linalg.norm(puv - uv, axis=1) < a.radius
    if near.sum() >= 3:
        zz = np.sort(z[near])
        front = zz[zz <= 1.15 * zz[0] + 0.02]  # the nearest surface among them
        dist = float(np.median(front))
        spread = float(np.std(front)) if len(front) > 1 else 0.02 * dist
        cosang = d @ (R[2])
        s = dist / cosang
        found.append({"source": f"{len(front)} map points within {a.radius:g} px", "xyz": c + s * d, "distance_m": s,
                      "along_ray_mm": 1e3 * max(spread, 0.005 * dist)})
    found.sort(key=lambda r: r["distance_m"])
    out = []
    for r in found:
        X = r["xyz"]
        ks, kuv, _ = seen_in(b, X)
        far = np.abs(ks - F) > 5
        best = spread_pick(b, X, ks[far], 3, kuv[far]) if far.any() else []
        sugg = []
        for k in best:
            Rk, tk = b.pose(k)
            p, _ = geom.project(b.K, Rk, tk, X)
            sugg.append(f"{k}:{p[0][0]:.0f},{p[0][1]:.0f}")
        out.append({"source": r["source"], "xyz": X.round(4).tolist(), "distance_m": round(r["distance_m"], 3),
                    "sigma_along_ray_mm": round(r["along_ray_mm"], 1), "sigma_across_mm": round(1e3 * a.px_sigma / b.K[0, 0] * r["distance_m"], 1),
                    "look_in": sugg})
    if a.json:
        print(json.dumps({"pick": [F, uv.tolist()], "ray_origin": c.round(4).tolist(), "ray_dir": d.round(5).tolist(), "candidates": out}, indent=1))
        return
    print(f"ray from frame {F} at ({fmt(c, 3)}) along ({fmt(d, 3)})")
    if not out:
        print("  nothing found along it (no flat area, too few map points nearby): pick it in another frame and triangulate")
    for r in out:
        print(f"  {r['source']}: ({fmt(r['xyz'], 4)}) at {r['distance_m']:.2f} m, sigma ~{r['sigma_along_ray_mm']:.0f} mm along the ray")
        if r["look_in"]:
            print(f"    expected in: {' '.join(r['look_in'])}  (check those, then triangulate)")
    print("  locate guesses from surroundings; triangulate measures")


def point_in_poly(q, poly):
    inside = False
    n = len(poly)
    for i in range(n):
        a, c = poly[i], poly[(i + 1) % n]
        if (a[1] > q[1]) != (c[1] > q[1]):
            x = a[0] + (q[1] - a[1]) * (c[0] - a[0]) / (c[1] - a[1])
            if x > q[0]:
                inside = not inside
    return inside


# ---------------------------------------------------------------- main

EPILOG = """Coordinates: metres, world z up (against gravity), origin at the first keyframe's camera.
Pixels: frame images as stored, x right, y down, (0,0) the top-left pixel's centre.
Pictures go to -o PATH (.png or .jpg), to stdout as PNG with -o -, else to a new temporary file
whose path is printed. Add --json to the text commands for machine-readable output."""


def main(argv=None):
    p = argparse.ArgumentParser(prog="scanq", description="Queries on a capture bundle (sfm_host export).", epilog=EPILOG,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-b", "--bundle", help="the bundle directory (default: $SCANQ_BUNDLE, the bundle scanq sits in, or .)")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("info", help="what the bundle holds, how accurate it is, its flat areas")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_info)

    s = sub.add_parser("frames", help="list frames, or the frames that see a 3D point")
    s.add_argument("--sees", type=parse_xyz, metavar="X,Y,Z", help="only frames whose image holds this point")
    s.add_argument("--best", type=int, metavar="N", help="with --sees: N frames seeing it from directions as different as possible")
    s.add_argument("--every", type=int, default=30, metavar="N", help="every Nth frame (default 30, about 1 s)")
    s.add_argument("--range", metavar="A:B", help="frames A to B-1")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_frames)

    s = sub.add_parser("image", help="a frame, with pixel rulers and overlays")
    s.add_argument("frame", type=int)
    s.add_argument("-o", "--out", help="output file, '-' for stdout (default: a temporary file)")
    s.add_argument("--crop", metavar="X0,Y0,X1,Y1", help="this part of the frame only, enlarged (frame pixels)")
    s.add_argument("--zoom", type=float, help="enlargement (default 1, or up to 4 with --crop)")
    s.add_argument("--mark", type=parse_xy, action="append", metavar="X,Y[=LABEL]", help="mark a pixel of this frame")
    s.add_argument("--pick", type=parse_pick, action="append", metavar="F:X,Y",
                   help="a pick in another frame, drawn here as its epipolar line with distance ticks (in this frame: a mark)")
    s.add_argument("--point", type=parse_xyz, action="append", metavar="X,Y,Z[=LABEL]", help="a 3D point projected into the frame")
    s.add_argument("--points", action="store_true", help="the map points in view, coloured by distance")
    s.add_argument("--grid", action="store_true", help="grid lines at the ruler ticks")
    s.add_argument("--no-rulers", action="store_true")
    s.set_defaults(fn=cmd_image)

    s = sub.add_parser("view", help="a picture of the 3D model")
    s.add_argument("view", nargs="?", default="top",
                   help="top, bottom, front, back, left, right (orthographic with metre rulers), frame:F (as frame F's camera), eye:X,Y,Z (perspective, see --at)")
    s.add_argument("-o", "--out", help="output file, '-' for stdout (default: a temporary file)")
    s.add_argument("--cloud", default="dense", choices=["dense", "points", "surface"], help="dense points (default), map points, or the draft surface")
    s.add_argument("--clip", type=parse_clip, action="append", metavar="AXIS=LO:HI", help="keep only this slab, e.g. z=0.70:0.75 (repeatable)")
    s.add_argument("--at", type=parse_xyz, metavar="X,Y,Z", help="orthographic: centre the view here (with --half); eye: look here")
    s.add_argument("--half", type=float, metavar="M", help="orthographic with --at: half the width shown, metres (default 1)")
    s.add_argument("--fov", type=float, default=70, help="eye: field of view in degrees")
    s.add_argument("--size", type=int, default=900, help="longest side in pixels")
    s.add_argument("--radius", type=int, default=1, help="point size in pixels")
    s.add_argument("--color", default="rgb", choices=["rgb", "height", "sigma"], help="sigma: map points' worst-axis sigma, 1 mm blue to 100 mm red")
    s.add_argument("--point", type=parse_xyz, action="append", metavar="X,Y,Z[=LABEL]", help="mark a 3D point")
    s.add_argument("--path", action="store_true", help="the camera path, labelled with frame numbers")
    s.add_argument("--planes", action="store_true", help="the flat areas' outlines and ids")
    s.add_argument("--over", action="store_true", help="frame:F: over the frame's image")
    s.add_argument("--grid", action="store_true", help="grid lines at the ruler ticks")
    s.set_defaults(fn=cmd_view)

    s = sub.add_parser("triangulate", help="a 3D point, with its uncertainty, from picks of it in several frames")
    s.add_argument("picks", type=parse_pick, nargs="+", metavar="F:X,Y")
    s.add_argument("--px-sigma", type=float, default=1.5, help="how well each pick is placed, pixels (default 1.5)")
    s.add_argument("--refine", action="store_true",
                   help="move picks 2.. onto the best match of the image patch around pick 1 (searching --search px)")
    s.add_argument("--search", type=int, default=8)
    s.add_argument("--patch", type=int, default=10, help="half the patch size for --refine")
    s.add_argument("--min-score", type=float, default=0.75, help="--refine: least correlation to accept a match")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_triangulate)

    s = sub.add_parser("project", help="where a 3D point appears in frames")
    s.add_argument("xyz", type=parse_xyz, metavar="X,Y,Z")
    s.add_argument("--frames", type=lambda v: [int(x) for x in v.split(",")], default=None, metavar="F,F,...")
    s.add_argument("--best", type=int, default=4, help="without --frames: this many frames that see it from different directions")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_project)

    s = sub.add_parser("locate", help="a first guess of the 3D point under one pick (flat areas, nearby map points)")
    s.add_argument("pick", type=parse_pick, metavar="F:X,Y")
    s.add_argument("--radius", type=float, default=15, help="map points within this many pixels count (default 15)")
    s.add_argument("--px-sigma", type=float, default=1.5)
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_locate)

    a = p.parse_args(argv)
    try:
        a.fn(Bundle(a.bundle), a)
    except BundleError as e:
        print(f"scanq: {e}", file=sys.stderr)
        return 1
    except BrokenPipeError:
        return 0
    return 0
