"""Image output: where pictures go, labels, rulers and markers."""
import os
import sys
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

PALETTE = [(255, 64, 64), (64, 200, 255), (255, 210, 0), (80, 255, 120), (255, 90, 255), (255, 150, 40), (180, 140, 255), (255, 255, 255)]


def font(size=13):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:  # Pillow without FreeType sizes
        return ImageFont.load_default()


def save(img, out, stem="scanq"):
    """Write the picture to `out`: a path, '-' for PNG on stdout, or None for a new temporary
    file. Returns what to tell the user (the path), or None for stdout."""
    if out == "-":
        img.save(sys.stdout.buffer, format="PNG")
        sys.stdout.buffer.flush()
        return None
    if not out:
        fd, out = tempfile.mkstemp(prefix=stem + "-", suffix=".png")
        os.close(fd)
    d = os.path.dirname(os.path.abspath(out))
    os.makedirs(d, exist_ok=True)
    fmt = "JPEG" if out.lower().endswith((".jpg", ".jpeg")) else "PNG"
    img.save(out, format=fmt, **({"quality": 92} if fmt == "JPEG" else {}))
    return out


def text(dr, xy, s, fill=(255, 255, 255), size=13, anchor="la"):
    """Text with a dark outline, readable on any background."""
    dr.text(xy, s, font=font(size), fill=fill, anchor=anchor, stroke_width=2, stroke_fill=(0, 0, 0))


def nice_step(span, target=8):
    raw = span / max(target, 1)
    e = 10 ** np.floor(np.log10(raw))
    for m in (1, 2, 5, 10):
        if m * e >= raw:
            return m * e
    return 10 * e


def fmt_num(v, step):
    dec = max(0, int(-np.floor(np.log10(step) + 1e-9)))
    return f"{v:.{dec}f}"


def rulers(img, to_px_x, to_px_y, x_range, y_range, x_name, y_name, scale=1.0, grid=True, margin=34):
    """A frame around `img` (enlarged by `margin`) with ticks and labels: x along the top and
    bottom, y down the sides. to_px_*: a value to a pixel of `img`, before the margin."""
    W, H = img.size
    out = Image.new("RGB", (W + 2 * margin, H + 2 * margin), (24, 24, 24))
    out.paste(img, (margin, margin))
    dr = ImageDraw.Draw(out, "RGBA")
    for rng, to_px, horiz in ((x_range, to_px_x, True), (y_range, to_px_y, False)):
        step = nice_step(abs(rng[1] - rng[0]), target=max(4, (W if horiz else H) // 70))
        v = np.ceil(min(rng) / step) * step
        while v <= max(rng) + 1e-9:
            p = to_px(v)
            if horiz and 0 <= p <= W:
                X = margin + p
                if grid:
                    dr.line([(X, margin), (X, margin + H)], fill=(255, 255, 255, 40))
                dr.line([(X, margin - 6), (X, margin)], fill=(220, 220, 220))
                dr.line([(X, margin + H), (X, margin + H + 6)], fill=(220, 220, 220))
                text(dr, (X, margin - 8), fmt_num(v, step), size=11, anchor="mb")
                text(dr, (X, margin + H + 8), fmt_num(v, step), size=11, anchor="mt")
            if not horiz and 0 <= p <= H:
                Y = margin + p
                if grid:
                    dr.line([(margin, Y), (margin + W, Y)], fill=(255, 255, 255, 40))
                dr.line([(margin - 6, Y), (margin, Y)], fill=(220, 220, 220))
                dr.line([(margin + W, Y), (margin + W + 6, Y)], fill=(220, 220, 220))
                text(dr, (margin - 8, Y), fmt_num(v, step), size=11, anchor="rm")
                text(dr, (margin + W + 8, Y), fmt_num(v, step), size=11, anchor="lm")
            v += step
    text(dr, (margin + W, 2), x_name, size=11, anchor="ra", fill=(255, 230, 120))
    text(dr, (2, margin + H + margin - 2), y_name, size=11, anchor="ld", fill=(255, 230, 120))
    return out, dr


def marker(dr, xy, label=None, color=(255, 64, 64), r=7, size=13):
    x, y = xy
    dr.ellipse([x - r, y - r, x + r, y + r], outline=(0, 0, 0), width=3)
    dr.ellipse([x - r, y - r, x + r, y + r], outline=color, width=1)
    dr.line([(x - r - 4, y), (x - 2, y)], fill=color)
    dr.line([(x + 2, y), (x + r + 4, y)], fill=color)
    dr.line([(x, y - r - 4), (x, y - 2)], fill=color)
    dr.line([(x, y + 2), (x, y + r + 4)], fill=color)
    if label:
        text(dr, (x + r + 3, y - r - 3), label, fill=color, size=size, anchor="ld")


def ellipse2(dr, xy, C, color, k=2.0):
    """The k-sigma ellipse of a 2x2 pixel covariance."""
    w, V = np.linalg.eigh(C)
    t = np.linspace(0, 2 * np.pi, 48)
    pts = (V @ (k * np.sqrt(np.maximum(w, 0))[:, None] * np.stack([np.cos(t), np.sin(t)]))).T + np.asarray(xy)
    dr.line([tuple(p) for p in pts] + [tuple(pts[0])], fill=color, width=1)
