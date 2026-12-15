"""Lens (barrel) distortion of a wide-angle camera, measured from the arena tape.

Plumb-line method: the outer tape rectangle has straight sides, so the radial
distortion (k1, k2 of OpenCV's model, centre = image centre) is the one that
makes the tape points on each side collinear again. No checkerboard needed.

Usage:
    python -m inference.webcam.lens --camera Innomaker            # measure from the live camera
    python -m inference.webcam.lens --camera Innomaker --click    # click the 4 outer corners yourself
    python -m inference.webcam.lens --image frame.png --name innomaker

The camera may see people / the snake; the arena border should be mostly
visible. The result goes to calibrations/lens_<name>.json and is applied
automatically by arena_warp.py to any camera whose name contains <name>
(--no-lens turns it off). Re-calibrate the arena corners afterwards: they are
measured on the undistorted picture.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

LENS_DIR = Path(__file__).with_name("calibrations")


class Lens:
    """Undistorts whole frames with a precomputed remap (a few ms at 1080p)."""

    def __init__(self, data: dict, path: Path | None = None):
        self.data = data
        self.path = path
        self.name = data.get("name", "")
        w, h = data["size"]
        self.size = (int(w), int(h))
        self.K = camera_matrix(self.size, data["f"], data.get("cx"), data.get("cy"))
        self.dist = np.array([data["k1"], data.get("k2", 0.0), 0, 0, 0], np.float64)
        # Output picture: same size, zoomed out by out_scale so the stretched
        # corners of a wide-angle picture still fit in (1 = no zoom-out).
        self.out_scale = float(data.get("out_scale", 1.0))
        self.Knew = self._knew(self.K)
        self._maps = None

    def _knew(self, K: np.ndarray) -> np.ndarray:
        Kn = K.copy()
        Kn[0, 0] *= self.out_scale
        Kn[1, 1] *= self.out_scale
        return Kn

    def undistort(self, frame: np.ndarray) -> np.ndarray:
        h, w = frame.shape[:2]
        if (w, h) != self.size:      # different resolution: scale the camera matrix
            sc = w / self.size[0]
            K = camera_matrix((w, h), self.data["f"] * sc,
                              None if "cx" not in self.data else self.data["cx"] * sc,
                              None if "cy" not in self.data else self.data["cy"] * sc)
        else:
            K = self.K
        if self._maps is None or self._maps[0] != (w, h):
            m1, m2 = cv2.initUndistortRectifyMap(K, self.dist, None, self._knew(K), (w, h),
                                                 cv2.CV_16SC2)
            self._maps = ((w, h), m1, m2)
        return cv2.remap(frame, self._maps[1], self._maps[2], cv2.INTER_LINEAR)

    def undistort_points(self, pts: np.ndarray) -> np.ndarray:
        # Fixed-point iteration of x_d = x_u (1 + k1 r^2 + k2 r^4); converges to
        # ~1e-6 px (cv2.undistortPoints stops at ~0.5 px for this much distortion).
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        f, cx, cy = self.K[0, 0], self.K[0, 2], self.K[1, 2]
        xd, yd = (p[:, 0] - cx) / f, (p[:, 1] - cy) / f
        x, y = xd.copy(), yd.copy()
        for _ in range(200):
            r2 = x * x + y * y
            k = 1 + self.dist[0] * r2 + self.dist[1] * r2 * r2
            nx, ny = xd / k, yd / k
            done = np.max(np.abs(nx - x) + np.abs(ny - y)) < 1e-10
            x, y = nx, ny
            if done:
                break
        fn = self.Knew[0, 0]
        return np.stack([x * fn + cx, y * fn + cy], axis=1)

    def distort_points(self, pts: np.ndarray) -> np.ndarray:
        """Inverse of undistort_points: undistorted pixel -> raw camera pixel."""
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        f, cx, cy = self.K[0, 0], self.K[0, 2], self.K[1, 2]
        fn = self.Knew[0, 0]
        x, y = (p[:, 0] - cx) / fn, (p[:, 1] - cy) / fn
        r2 = x * x + y * y
        k = 1 + self.dist[0] * r2 + self.dist[1] * r2 * r2
        return np.stack([x * k * f + cx, y * k * f + cy], axis=1)

    def tag(self) -> str:
        return (f"{self.name} k1={self.data['k1']:.4f} k2={self.data.get('k2', 0):.4f}"
                f" centre=({self.K[0, 2]:.0f}, {self.K[1, 2]:.0f})"
                + (f" out_scale={self.out_scale:g}" if self.out_scale != 1 else ""))

    @staticmethod
    def load(path: str | Path) -> "Lens":
        path = Path(path)
        if not path.exists():
            path = LENS_DIR / (str(path) if str(path).endswith(".json") else f"lens_{path}.json")
        return Lens(json.loads(path.read_text(encoding="utf-8")), path)

    @staticmethod
    def for_camera(camera_name: str) -> "Lens | None":
        """The saved lens whose name is part of this camera's name, if any."""
        cam = camera_name.lower()
        for p in sorted(LENS_DIR.glob("lens_*.json")):
            data = json.loads(p.read_text(encoding="utf-8"))
            if data.get("name") and data["name"].lower() in cam:
                return Lens(data, p)
        return None


def camera_matrix(size: tuple[int, int], f: float, cx: float | None = None,
                  cy: float | None = None) -> np.ndarray:
    w, h = size
    cx = (w - 1) / 2 if cx is None else cx
    cy = (h - 1) / 2 if cy is None else cy
    return np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]], np.float64)


# ---------------------------------------------------------------- measuring
def side_points(mask: np.ndarray, a: np.ndarray, b: np.ndarray, reach: float = 35,
                n: int = 120, skip: float = 0.06) -> np.ndarray:
    """Tape points along the side a-b: for each step, the centre of the tape
    found within +-reach px across the straight chord (the bowed tape)."""
    h, w = mask.shape
    d = (b - a) / np.linalg.norm(b - a)
    nrm = np.array([-d[1], d[0]])
    offs = np.arange(-reach, reach + 1)
    ts, cands = [], []          # every tape-like run across the chord, per step
    for t in np.linspace(skip, 1 - skip, n):    # skip the corner marks
        p = a + t * (b - a)
        q = np.rint(p[None, :] + offs[:, None] * nrm[None, :]).astype(int)
        ok = (q[:, 0] >= 0) & (q[:, 0] < w) & (q[:, 1] >= 0) & (q[:, 1] < h)
        hit = np.zeros(len(offs), bool)
        hit[ok] = mask[q[ok, 1], q[ok, 0]] > 0
        idx = np.nonzero(hit)[0]
        runs = np.split(idx, np.nonzero(np.diff(idx) > 2)[0] + 1) if len(idx) else []
        c = [float(offs[r].mean()) for r in runs if 2 <= len(r) <= 25]   # not blobs
        ts.append(t)
        cands.append(c)
    ts = np.array(ts)
    # The tape is a smooth (bowed) curve across the chord; cables, legs and the
    # snake are not. Fit a quadratic through all candidates robustly, then keep
    # at each step only the candidate on that curve.
    T = np.array([t for t, c in zip(ts, cands) for _ in c])
    R = np.array([v for c in cands for v in c])
    if len(T) < 10:
        return np.zeros((0, 2))
    # RANSAC: the quadratic that most candidates agree on (clutter such as the
    # snake or cables inside the search band must not pull the fit), then refine.
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(T), size=(300, 3))
    A = np.stack([T[idx] ** 2, T[idx], np.ones_like(T[idx])], axis=2)     # (300, 3, 3)
    ok = np.abs(np.linalg.det(A)) > 1e-6
    if not ok.any():
        return np.zeros((0, 2))
    K = np.linalg.solve(A[ok], R[idx[ok]][..., None])[..., 0]            # a, b, c per trial
    K = K[np.abs(K[:, 0]) <= 2 * reach]   # far more bowed than any tape side
    if not len(K):
        return np.zeros((0, 2))
    inl = np.abs(R[None, :] - (K[:, :1] * T ** 2 + K[:, 1:2] * T + K[:, 2:])) < 3.0
    # count distinct steps (not candidates) that agree with each trial
    tq = np.round(T * 1e4).astype(np.int64)
    score = [len(np.unique(tq[m])) for m in inl]
    keep = inl[int(np.argmax(score))]
    if keep.sum() < 6:
        return np.zeros((0, 2))
    for tol in (3.0, 2.0):
        if keep.sum() < 6:
            break
        k = np.polyfit(T[keep], R[keep], 2)
        keep = np.abs(R - np.polyval(k, T)) < tol
    out = []
    for t, c in zip(ts, cands):
        if not c:
            continue
        e = np.polyval(k, t)
        v = min(c, key=lambda v: abs(v - e))
        if abs(v - e) < 3.0:
            out.append(a + t * (b - a) + v * nrm)
    return np.array(out, np.float64).reshape(-1, 2)


def _line_rms(p: np.ndarray) -> np.ndarray:
    """Perpendicular distances of points to their best-fit line."""
    c = p - p.mean(axis=0)
    _, _, vt = np.linalg.svd(c, full_matrices=False)
    return c @ vt[1]


def _nelder_mead(fun, x0, steps, iters: int = 600):
    n = len(x0)
    P = [np.array(x0, float)] + [np.array(x0, float) + np.eye(n)[i] * steps[i] for i in range(n)]
    V = [fun(p) for p in P]
    for _ in range(iters):
        o = np.argsort(V)
        P, V = [P[i] for i in o], [V[i] for i in o]
        c = np.mean(P[:-1], axis=0)
        r = c + (c - P[-1])
        fr = fun(r)
        if fr < V[0]:
            e = c + 2 * (c - P[-1])
            fe = fun(e)
            P[-1], V[-1] = (e, fe) if fe < fr else (r, fr)
        elif fr < V[-2]:
            P[-1], V[-1] = r, fr
        else:
            k = c + 0.5 * (P[-1] - c)
            fk = fun(k)
            if fk < V[-1]:
                P[-1], V[-1] = k, fk
            else:
                P = [P[0] + 0.5 * (p - P[0]) for p in P]
                V = [fun(p) for p in P]
    i = int(np.argmin(V))
    return P[i], V[i]


def undistort_pts(p: np.ndarray, size, f, k1, k2, cx, cy) -> np.ndarray:
    K = camera_matrix(size, f, cx, cy)
    return cv2.undistortPoints(p.reshape(-1, 1, 2), K, np.array([k1, k2, 0, 0, 0], np.float64),
                               P=K).reshape(-1, 2)


def fit(lines: list[np.ndarray], size: tuple[int, int], f: float, use_k2: bool = True,
        free_centre: bool = False):
    """Distortion that makes every point list straight.
    Returns (params dict, rms_before, rms_after)."""
    w, h = size
    names = ["k1"] + (["k2"] if use_k2 else []) + (["cx", "cy"] if free_centre else [])
    x0 = {"k1": -0.15, "k2": 0.0, "cx": (w - 1) / 2, "cy": (h - 1) / 2}

    def full(x):
        d = dict(x0)
        d.update(zip(names, x))
        return d

    def cost(x):
        d = full(x)
        # keep the centre near the middle of the image (weakly constrained by 4 lines)
        pen = ((d["cx"] - x0["cx"]) ** 2 + (d["cy"] - x0["cy"]) ** 2) / (0.25 * h) ** 2
        return float(np.mean(np.concatenate([
            _line_rms(undistort_pts(p, size, f, d["k1"], d["k2"], d["cx"], d["cy"])) ** 2
            for p in lines]))) + 0.05 * pen

    steps = {"k1": 0.05, "k2": 0.05, "cx": 40, "cy": 40}
    x, _ = _nelder_mead(cost, [x0[n] for n in names], [steps[n] for n in names])
    x, _ = _nelder_mead(cost, x, [steps[n] / 5 for n in names])      # restart: polish
    d = full(x)
    before = np.sqrt(np.mean(np.concatenate([_line_rms(p) for p in lines]) ** 2))
    after = np.sqrt(np.mean(np.concatenate(
        [_line_rms(undistort_pts(p, size, f, d["k1"], d["k2"], d["cx"], d["cy"])) for p in lines]) ** 2))
    return d, before, after


def measure(frame: np.ndarray, quad: np.ndarray, use_k2: bool = True, f: float | None = None,
            free_centre: bool = False):
    import inference.webcam.arena_warp as aw
    h, w = frame.shape[:2]
    f = f or 0.6 * w
    mask = aw.tape_mask(frame)
    q = aw.order_corners(quad).astype(np.float64)
    lines = [side_points(mask, q[i], q[(i + 1) % 4]) for i in range(4)]
    lines = [p for p in lines if len(p) >= 20]
    if len(lines) < 2:
        raise RuntimeError("too few tape points on the border")
    d, before, after = fit(lines, (w, h), f, use_k2, free_centre)
    return {"size": [w, h], "f": round(f, 2), "k1": round(d["k1"], 5), "k2": round(d["k2"], 5),
            "cx": round(d["cx"], 1), "cy": round(d["cy"], 1),
            "rms_before_px": round(float(before), 2), "rms_after_px": round(float(after), 2),
            "points": int(sum(len(p) for p in lines))}, lines


def bow(lines, lens: Lens | None = None) -> list[float]:
    """How far (px) the middle of each side bulges from the straight chord."""
    out = []
    for p in lines:
        if lens is not None:
            p = lens.undistort_points(p)
        c = p - p.mean(axis=0)
        _, _, vt = np.linalg.svd(c, full_matrices=False)
        t, r = c @ vt[0], c @ vt[1]
        k = np.polyfit(t, r, 2)
        out.append(abs(float(k[0] * (np.ptp(t) / 2) ** 2)))
    return out


def click_corners(frame: np.ndarray) -> np.ndarray | None:
    pts: list = []
    s = min(1.0, 1280 / frame.shape[1])
    view = cv2.resize(frame, None, fx=s, fy=s)

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < 4:
            pts.append((x / s, y / s))
    cv2.namedWindow("click 4 outer corners")
    cv2.setMouseCallback("click 4 outer corners", cb)
    while len(pts) < 4:
        v = view.copy()
        for p in pts:
            cv2.circle(v, (int(p[0] * s), int(p[1] * s)), 5, (0, 0, 255), -1)
        cv2.imshow("click 4 outer corners", v)
        if cv2.waitKey(20) & 0xFF in (27, ord("q")):
            return None
    cv2.destroyWindow("click 4 outer corners")
    return np.array(pts, np.float32)


def main() -> None:
    import inference.webcam.arena_warp as aw
    import inference.webcam.webcam_live as wl
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--camera", help="camera index or part of its name")
    ap.add_argument("--image", help="measure on an image file instead")
    ap.add_argument("--name", help="lens name (part of the camera name); default from --camera")
    ap.add_argument("--click", action="store_true", help="click the 4 outer corners")
    ap.add_argument("--corners", type=float, nargs=8, help="outer corners x1 y1 ... x4 y4 (px)")
    ap.add_argument("--secs", type=float, default=2.0, help="frames to median over (live)")
    ap.add_argument("--k1-only", action="store_true", help="no k2 term")
    ap.add_argument("--free-centre", action="store_true",
                    help="also fit the distortion centre (4 lines barely constrain it: it"
                         " overfitted the Innomaker border and bent the inner lines)")
    args = ap.parse_args()

    if args.image:
        frame = cv2.imread(args.image)
        cam_name = args.name or Path(args.image).stem
    else:
        names = wl.list_cameras()
        idx = wl.resolve_camera(args.camera or "0", names)
        cam_name = names[idx] if idx < len(names) else f"camera{idx}"
        cap = wl.open_camera(idx)
        for _ in range(15):
            cap.read()
        frames, t0 = [], time.time()
        while time.time() - t0 < args.secs:
            ok, f = cap.read()
            if ok:
                frames.append(f)
        cap.release()
        frame = np.median(np.stack(frames[::max(1, len(frames) // 15)]), axis=0).astype(np.uint8)
    name = (args.name or cam_name.split("-")[0].split(" ")[0]).lower()

    if args.corners:
        quad = np.array(args.corners, np.float32).reshape(4, 2)
    elif args.click:
        quad = click_corners(frame)
    else:
        quad = aw.detect_corners(frame)
    if quad is None:
        sys.exit("Outer border not found: run again with --click and click its 4 corners.")
    res, lines = measure(frame, quad, use_k2=not args.k1_only, free_centre=args.free_centre)
    lens = Lens({"name": name, **res})
    print(f"Camera '{cam_name}': {res['points']} tape points on {len(lines)} sides")
    print(f"  k1 = {res['k1']:+.4f}  k2 = {res['k2']:+.4f}  centre ({res['cx']}, {res['cy']})"
          f"  (f = {res['f']} px)")
    print(f"  side bow (px):    before {[round(v, 1) for v in bow(lines)]},"
          f" after {[round(v, 1) for v in bow(lines, lens)]}")
    print(f"  rms off-line (px): before {res['rms_before_px']}, after {res['rms_after_px']}")
    LENS_DIR.mkdir(exist_ok=True)
    data = {"name": name, "camera": cam_name, "saved": time.strftime("%Y-%m-%d %H:%M:%S"), **res}
    out = LENS_DIR / f"lens_{name}.json"
    out.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Saved {out}  (arena_warp.py uses it for cameras named *{name}*)")
    vis = lens.undistort(frame)
    dst = LENS_DIR / f"lens_{name}_check.jpg"
    cv2.imwrite(str(dst), np.hstack([frame, vis])[::2, ::2])
    print(f"Before | after picture: {dst}")


if __name__ == "__main__":
    main()
