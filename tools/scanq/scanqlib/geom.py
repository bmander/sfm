"""Geometry: projection, triangulation with uncertainty, rays, patch matching."""
import numpy as np


def skew(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def exp_so3(w):
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + skew(w)
    k = skew(w / th)
    return np.eye(3) + np.sin(th) * k + (1 - np.cos(th)) * k @ k


def project(K, R, t, X):
    """Pixels (N,2) and depths (N,) of world points X (N,3)."""
    p = (np.atleast_2d(X) @ R.T) + t
    z = p[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = np.stack([K[0, 0] * p[:, 0] / z + K[0, 2], K[1, 1] * p[:, 1] / z + K[1, 2]], 1)
    return uv, z


def project_jac(K, R, t, X):
    """Pixel of X, and its Jacobians w.r.t. X (2x3) and the pose (2x6: rotation in camera axes,
    centre in world), for R <- Exp(phi) R."""
    p = R @ X + t
    iz = 1 / p[2]
    uv = np.array([K[0, 0] * p[0] * iz + K[0, 2], K[1, 1] * p[1] * iz + K[1, 2]])
    Jp = np.array([[K[0, 0] * iz, 0, -K[0, 0] * p[0] * iz * iz], [0, K[1, 1] * iz, -K[1, 1] * p[1] * iz * iz]])
    return uv, Jp @ R, np.hstack([Jp @ -skew(p), Jp @ -R]), p[2]


def ray(K, R, t, uv):
    """Camera centre and unit direction (world) through pixel uv."""
    d = R.T @ np.array([(uv[0] - K[0, 2]) / K[0, 0], (uv[1] - K[1, 2]) / K[1, 1], 1.0])
    return -R.T @ t, d / np.linalg.norm(d)


def triangulate(obs, sigma_px):
    """obs: list of dicts with K, R, t, uv, pose_cov (6x6). Returns X, its 3x3 covariance, and the
    per-observation residuals (px) and depths. The covariance includes the poses' uncertainty."""
    # Start: the point closest to all rays.
    A, b = np.zeros((3, 3)), np.zeros(3)
    for o in obs:
        c, d = ray(o["K"], o["R"], o["t"], o["uv"])
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ c
    X = np.linalg.solve(A, b)
    for _ in range(10):
        H, g = np.zeros((3, 3)), np.zeros(3)
        for o in obs:
            uv, JX, _, z = project_jac(o["K"], o["R"], o["t"], X)
            r = uv - o["uv"]
            H += JX.T @ JX
            g += JX.T @ r
        dx = np.linalg.solve(H, -g)
        X = X + dx
        if np.linalg.norm(dx) < 1e-9:
            break
    H = np.zeros((3, 3))
    res, depth = [], []
    for o in obs:
        uv, JX, Jpose, z = project_jac(o["K"], o["R"], o["t"], X)
        S = sigma_px**2 * np.eye(2) + Jpose @ o["pose_cov"] @ Jpose.T
        H += JX.T @ np.linalg.solve(S, JX)
        res.append(uv - o["uv"])
        depth.append(z)
    return X, np.linalg.inv(H), np.array(res), np.array(depth)


def ray_angles(centers, X):
    d = X - np.asarray(centers)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return np.degrees(np.arccos(np.clip(d @ d.T, -1, 1)))


def ellipsoid(C):
    """Principal 1-sigma semi-axes (lengths, unit vectors as columns), longest first."""
    w, V = np.linalg.eigh(C)
    o = np.argsort(w)[::-1]
    return np.sqrt(np.maximum(w[o], 0)), V[:, o]


def match_patch(ref, at, img, guess, half=10, search=8):
    """Where the patch of `ref` around `at` best matches `img` near `guess` (normalised cross
    correlation, subpixel). Returns (uv, score) or (None, score) when off the image."""
    ax, ay = int(round(at[0])), int(round(at[1]))
    H, W = img.shape
    if not (half <= ax < ref.shape[1] - half and half <= ay < ref.shape[0] - half):
        return None, 0.0
    # The template, resampled at the subpixel pick.
    fx, fy = at[0] - ax, at[1] - ay
    T = sample(ref, ax + fx, ay + fy, half)
    gx, gy = int(round(guess[0])), int(round(guess[1]))
    x0, y0 = gx - search - half, gy - search - half
    x1, y1 = gx + search + half + 1, gy + search + half + 1
    if x0 < 0 or y0 < 0 or x1 > W or y1 > H:
        return None, 0.0
    win = img[y0:y1, x0:x1]
    n = 2 * half + 1
    from numpy.lib.stride_tricks import sliding_window_view

    P = sliding_window_view(win, (n, n))  # (2s+1, 2s+1, n, n)
    Tz = (T - T.mean()) / (T.std() + 1e-9)
    Pm = P.mean(axis=(2, 3), keepdims=True)
    Ps = P.std(axis=(2, 3), keepdims=True) + 1e-9
    S = ((P - Pm) / Ps * Tz).mean(axis=(2, 3))
    j, i = np.unravel_index(np.argmax(S), S.shape)
    best = S[j, i]
    dx = dy = 0.0
    if 0 < i < S.shape[1] - 1:
        a, b, c = S[j, i - 1], S[j, i], S[j, i + 1]
        dx = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0
    if 0 < j < S.shape[0] - 1:
        a, b, c = S[j - 1, i], S[j, i], S[j + 1, i]
        dy = 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c < 0 else 0
    if i in (0, S.shape[1] - 1) or j in (0, S.shape[0] - 1):
        best = min(best, 0.0)  # on the edge of the search: not a peak
    return np.array([gx - search + i + dx, gy - search + j + dy]), float(best)


def sample(img, x, y, half):
    """Bilinear (2half+1)^2 patch centred on (x, y)."""
    xs = x + np.arange(-half, half + 1)
    ys = y + np.arange(-half, half + 1)
    x0, y0 = np.floor(xs).astype(int), np.floor(ys).astype(int)
    ax, ay = xs - x0, ys - y0
    I = img
    a = I[np.ix_(y0, x0)] * (1 - ax)[None] + I[np.ix_(y0, x0 + 1)] * ax[None]
    b = I[np.ix_(y0 + 1, x0)] * (1 - ax)[None] + I[np.ix_(y0 + 1, x0 + 1)] * ax[None]
    return a * (1 - ay)[:, None] + b * ay[:, None]
