"""Find the black tape rectangle on the floor and warp it into a flat 2D image.

The tape border becomes the edge of the output picture (top-down view).

Usage:
    python -m inference.webcam.arena_warp --camera C170                  # live, calibrate at start
    python -m inference.webcam.arena_warp --camera C170 --calib          # live, saved calibration
    python -m inference.webcam.arena_warp --image frame.png              # one still image

Arena coordinates: the OUTER tape rectangle (the one with diagonal marks on its
corners) runs from (0, 0) at the bottom-left to (213, 150) at the top-right;
+x right, +y up, headings 0 deg = +x, 90 deg = +y. Change with --real WxH.

Inner black tape lines are found as straight segments and labelled on the
"arena" picture with their end coordinates (S1, S2, ...).

Start-up (live): for the first --calib-secs seconds (default 3) the border is
detected on every frame; then the corners are fixed to what most detections
agree on and never re-detected, so people in the arena cannot move them. The
inner lines are found once, on the per-pixel median of those frames. Keep the
arena clear for these 3 seconds (the snake may be in it).

Every calibration is also kept as calibrations/calib_YYYYmmdd_HHMMSS.json.
--calib loads calibrations/latest.json, --calib FILE any saved one: corners and
segments are taken from the file and nothing is detected at start-up, so the
snake and people can already be in the arena.

Keys (live):
    q / Esc  quit
    d        re-calibrate: corners and inner lines (3 s)
    b        re-capture only the inner lines (3 s), corners kept
    l        unlock / lock the corners (unlocked = follow the border live)
    r        pick the 4 corners by hand: click the OUTER rectangle's corners roughly,
             in any order; each side then snaps to the tape near it (refine_quad).
             Use this when the camera also sees the room and the automatic border is wrong
    w        save this calibration (corners + segments) as calibrations/latest.json;
             next time start with --calib to use it and skip calibrating
    p        print the inner line segments and save them to arena_segments.json
    s        save the warped picture (arena_YYYYmmdd_HHMMSS.png)
  snake tracking (shown in the "arena" window):
    h        swap head / tail (head = the end with the red tape; without it,
             the end without the tether cable)
    y        then click on the red head tape in the "arena" window: re-learn
             its colour (if the head is not recognised)
    k        then click on the snake in the "arena" window: re-learn its colour
             and its position (use it if the tracker locked onto something else)
    x        clear the trail

--log FILE.csv writes one row per frame (flushed at once, so another program
can read it live), all in arena coordinates:
    t_s, x, y            time; centre of the green body
    heading_deg, length  body direction (tail -> head) and length along the body
    head_x.. tail_y      the two tips
    state                ok / partial (partly covered) / hidden (last position repeated)
    head_dir_deg         direction the head module points (J1 -> head tip)
    j1_x, j1_y .. j8_x, j8_y   joint pivots, J1 = head end (sim j01_V) .. J8 =
                         next to the tail (j08_V); same points as the policy's
                         sim.get_positions(), here in cm (divide by 100 for m)

How detection works: a black-hat filter keeps only thin dark lines (the tape),
not big dark objects. Collinear line segments are merged into straight lines,
every top/bottom/left/right combination forms a candidate rectangle, and a
candidate must have tape along most of each side (partly covered is fine).
If there are several rectangles (e.g. an inner and an outer one), the OUTER one
is chosen: the one with short diagonal tape marks across its corners, and among
equals the largest.
"""
import argparse
import json
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

import inference.webcam.webcam_live as wl
from inference.webcam.snake_tracker import PxToReal, SnakeTracker

CALIB_DIR = Path(__file__).with_name("calibrations")   # calib_YYYYmmdd_HHMMSS.json + latest.json


# ---------------------------------------------------------------- detection
def tape_mask(frame: np.ndarray) -> np.ndarray:
    """Binary mask of thin dark lines (tape) on a lighter floor."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (3, 3), 0)
    k = max(9, (min(gray.shape) // 30) | 1)  # a bit wider than the tape
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT,
                                cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    otsu, _ = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Otsu is pulled up by very dark tape (e.g. an inner rectangle) and then loses
    # lighter / far-away tape, so cap it; keep a floor against wood-grain noise.
    thr = float(np.clip(otsu, 12, 18))
    return np.where(blackhat > thr, 255, 0).astype(np.uint8)


def _fit_line(segs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares line through points sampled along segments (long ones weigh more)."""
    pts = []
    for x1, y1, x2, y2 in segs:
        n = max(2, int(np.hypot(x2 - x1, y2 - y1) / 4))
        t = np.linspace(0, 1, n)[:, None]
        pts.append(np.hstack([x1 + t * (x2 - x1), y1 + t * (y2 - y1)]))
    pts = np.vstack(pts).astype(np.float32)
    vx, vy, x0, y0 = cv2.fitLine(pts, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return np.array([x0, y0]), np.array([vx, vy])


def _intersect(l1, l2) -> np.ndarray | None:
    (p, r), (q, s) = l1, l2
    den = r[0] * s[1] - r[1] * s[0]
    if abs(den) < 1e-6:
        return None
    t = ((q[0] - p[0]) * s[1] - (q[1] - p[1]) * s[0]) / den
    return p + t * r


def _seg_len(seg) -> float:
    return float(np.hypot(seg[2] - seg[0], seg[3] - seg[1]))


def _families(segs: np.ndarray, dist: float, max_dang: float = 4.0) -> list[list]:
    """Group collinear segments (same angle, endpoints near one line). Longest first."""
    fams: list[list] = []  # each: [p0, dir, angle, segments]
    for seg in sorted(segs, key=_seg_len, reverse=True):
        x1, y1, x2, y2 = seg
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1)) % 180
        for f in fams:
            p0, d, fa, members = f
            da = abs(a - fa)
            da = min(da, 180 - da)
            nrm = np.array([-d[1], d[0]])
            if da < max_dang and all(abs((np.array(e) - p0) @ nrm) < dist
                                     for e in ((x1, y1), (x2, y2))):
                members.append(seg)
                break
        else:
            d = np.array([x2 - x1, y2 - y1]) / max(_seg_len(seg), 1e-9)
            fams.append([np.array([x1, y1]), d, a, [seg]])
    return [f[3] for f in fams]


def _line_candidates(segs: np.ndarray, axis: int, dist: float, min_total: float, keep: int = 8):
    """Collinear groups -> fitted lines, strongest first: [(line, position, total_len)].
    position = where the line sits across the image (y for axis=1, x for axis=0)."""
    out = []
    for members in _families(segs, dist):
        m = np.array(members)
        total = sum(_seg_len(x) for x in m)
        if total < min_total:
            continue
        pos = np.average((m[:, axis] + m[:, axis + 2]) / 2, weights=[_seg_len(x) for x in m])
        out.append((_fit_line(m), pos, total))
    out.sort(key=lambda t: -t[2])
    return out[:keep]


def _on_mask(mask: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Boolean per point: inside the image and on the mask."""
    h, w = mask.shape
    xi, yi = np.round(pts[:, 0]).astype(int), np.round(pts[:, 1]).astype(int)
    ok = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    res = np.zeros(len(pts), bool)
    res[ok] = mask[yi[ok], xi[ok]] > 0
    return res, ok


def _side_support(mask: np.ndarray, a: np.ndarray, b: np.ndarray, n: int = 60) -> float:
    """Fraction of the visible part of side a-b that lies on tape."""
    t = np.linspace(0.08, 0.92, n)[:, None]       # skip the corner regions
    on, vis = _on_mask(mask, a + t * (b - a))
    return on.sum() / vis.sum() if vis.sum() >= n // 3 else 0.0


def _corner_mark(mask: np.ndarray, quad: np.ndarray, i: int, D: float) -> bool:
    """Is there a short diagonal tape strip across corner i? (outer-rectangle marker)

    The strip crosses the corner perpendicular to the corner bisector, so both
    of its halves stick out of the rectangle, away from both edges. We need tape
    on BOTH halves; a cable passing nearby rarely does that. A half that falls
    outside the image is not counted against it."""
    c = quad[i]
    e1 = quad[(i + 1) % 4] - c
    e2 = quad[(i - 1) % 4] - c
    e1, e2 = e1 / np.linalg.norm(e1), e2 / np.linalg.norm(e2)
    d = e1 - e2
    d /= np.linalg.norm(d)
    t = np.linspace(0.010 * D, 0.030 * D, 10)[:, None]
    # The strip may be a few degrees off: try small rotations, keep the best.
    best = 0.0
    for rot in (-15, 0, 15):
        r = np.radians(rot)
        dr = np.array([d[0] * np.cos(r) - d[1] * np.sin(r), d[0] * np.sin(r) + d[1] * np.cos(r)])
        halves = []
        for sgn in (1, -1):
            on, vis = _on_mask(mask, c + sgn * t * dr)
            halves.append(on.sum() / vis.sum() if vis.sum() >= 4 else None)
        seen = [x for x in halves if x is not None]
        if seen:
            best = max(best, min(seen) if len(seen) == 2 else seen[0] * 0.9)
    return best >= 0.5


def find_rectangles(frame: np.ndarray, debug: dict | None = None) -> list[dict]:
    """All plausible tape rectangles, best first (most corner marks, then largest).

    Each: {"quad": (4,2) TL,TR,BR,BL, "marks": corners with a diagonal marker,
    "support": mean tape coverage of the sides, "area": pixels}."""
    h, w = frame.shape[:2]
    D = float(max(w, h))
    mask = tape_mask(frame)
    lines = cv2.HoughLinesP(mask, 1, np.pi / 360, threshold=40,
                            minLineLength=int(0.08 * min(w, h)), maxLineGap=int(0.03 * D))
    if debug is not None:
        debug["mask"] = mask
        debug["lines"] = lines
    if lines is None:
        return []
    segs = np.asarray(lines).reshape(-1, 4).astype(np.float64)
    ang = np.degrees(np.arctan2(segs[:, 3] - segs[:, 1], segs[:, 2] - segs[:, 0])) % 180
    horiz = segs[(ang < 25) | (ang > 155)]
    vert = segs[(ang > 65) & (ang < 115)]

    dist = 0.012 * D + 3
    hl = _line_candidates(horiz, 1, dist, 0.15 * w, keep=7)
    vl = _line_candidates(vert, 0, dist, 0.15 * h, keep=7)
    # Fatten the mask a little so slightly-off fitted lines still count as on tape.
    fat = cv2.dilate(mask, np.ones((5, 5), np.uint8))

    def ang_diff(a, b):  # angle between two line directions, degrees (0..90)
        c = abs(float(a[1] @ b[1]))
        return float(np.degrees(np.arccos(min(1.0, c))))

    rects = []
    for i, (l1, p1, _) in enumerate(hl):
        for l2, p2, _ in hl[i + 1:]:
            # Opposite sides of a floor rectangle stay close to parallel in the image.
            if abs(p1 - p2) < 0.2 * h or ang_diff(l1, l2) > 10:
                continue
            top, bottom = (l1, l2) if p1 < p2 else (l2, l1)
            for j, (m1, q1, _) in enumerate(vl):
                for m2, q2, _ in vl[j + 1:]:
                    if abs(q1 - q2) < 0.2 * w or ang_diff(m1, m2) > 15:
                        continue
                    left, right = (m1, m2) if q1 < q2 else (m2, m1)
                    cs = [_intersect(top, left), _intersect(top, right),
                          _intersect(bottom, right), _intersect(bottom, left)]
                    if any(c is None for c in cs):
                        continue
                    quad = np.array(cs, dtype=np.float64)
                    if not cv2.isContourConvex(quad.astype(np.float32).reshape(-1, 1, 2)):
                        continue
                    area = cv2.contourArea(quad.astype(np.float32))
                    if area < 0.08 * w * h:
                        continue
                    m = 0.25 * D
                    if (quad[:, 0] < -m).any() or (quad[:, 0] > w + m).any() or \
                       (quad[:, 1] < -m).any() or (quad[:, 1] > h + m).any():
                        continue
                    sup = [_side_support(fat, quad[k], quad[(k + 1) % 4]) for k in range(4)]
                    if min(sup) < 0.35 or np.mean(sup) < 0.55:
                        continue
                    marks = sum(_corner_mark(fat, quad, k, D) for k in range(4))
                    rects.append({"quad": quad.astype(np.float32), "marks": marks,
                                  "support": float(np.mean(sup)), "area": float(area)})
    rects.sort(key=lambda r: (r["marks"], r["area"]), reverse=True)
    if debug is not None:
        debug["rects"] = rects
    return rects


def detect_corners(frame: np.ndarray, debug: dict | None = None) -> np.ndarray | None:
    """Corners (TL, TR, BR, BL) of the OUTER tape rectangle, as float32 (4, 2), or None.

    The outer rectangle is the one whose corners carry short diagonal tape marks;
    among equals (e.g. no marks visible) the largest rectangle wins."""
    rects = find_rectangles(frame, debug)
    return rects[0]["quad"] if rects else None


def refine_quad(frame: np.ndarray, quad: np.ndarray, reach: float = 20.0, min_pts: int = 25,
                max_rms: float = 2.0) -> tuple[np.ndarray | None, str]:
    """The outer border re-measured near `quad` (TL, TR, BR, BL), for following a
    slowly drifting camera: on each side, the tape within +-reach px of it is
    fitted with a straight line and the corners are where the lines meet.
    Returns (corners, "") or (None, why) when a side is hidden or not straight."""
    from inference.webcam.lens import side_points
    mask = tape_mask(frame)
    q = np.asarray(quad, np.float64)
    lines = []
    for i in range(4):
        p = side_points(mask, q[i], q[(i + 1) % 4], reach=reach, skip=0.08, n=100)
        if len(p) < min_pts:
            return None, f"side {i + 1} hidden ({len(p)} pts)"
        vx, vy, x0, y0 = cv2.fitLine(p.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        r = (p - [x0, y0]) @ np.array([-vy, vx])
        rms = float(np.sqrt(np.mean(r ** 2)))
        if rms > max_rms:
            return None, f"side {i + 1} not straight (rms {rms:.1f} px)"
        lines.append(np.cross([x0, y0, 1.0], [x0 + vx, y0 + vy, 1.0]))
    out = []
    for i in range(4):              # corner i = side i-1 meets side i
        c = np.cross(lines[i - 1], lines[i])
        if abs(c[2]) < 1e-9:
            return None, "parallel sides"
        out.append(c[:2] / c[2])
    return np.array(out, np.float32), ""


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Any 4 points -> TL, TR, BR, BL."""
    pts = np.asarray(pts, dtype=np.float32)
    c = pts.mean(axis=0)
    a = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(a)]  # clockwise on screen, starting near the left
    tl = np.argmin(pts.sum(axis=1))
    return np.roll(pts, -tl, axis=0)


# ---------------------------------------------------------------- warping
def output_size(quad: np.ndarray, real: tuple[float, float] | None, long_side: int) -> tuple[int, int]:
    if real:
        rw, rh = real
    else:  # rough guess from the image; perspective makes this approximate
        tl, tr, br, bl = quad
        rw = (np.linalg.norm(tr - tl) + np.linalg.norm(br - bl)) / 2
        rh = (np.linalg.norm(bl - tl) + np.linalg.norm(br - tr)) / 2
    s = long_side / max(rw, rh)
    return max(1, round(rw * s)), max(1, round(rh * s))


def warp(frame: np.ndarray, quad: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    W, H = size
    dst = np.float32([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]])
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    return cv2.warpPerspective(frame, M, (W, H), flags=cv2.INTER_LINEAR)


def draw_quad(img: np.ndarray, quad: np.ndarray | None, color=(0, 255, 0)) -> None:
    if quad is None:
        return
    cv2.polylines(img, [quad.astype(np.int32).reshape(-1, 1, 2)], True, color, 2)
    for i, (x, y) in enumerate(quad.astype(int)):
        cv2.circle(img, (x, y), 5, color, -1)
        cv2.putText(img, "TL TR BR BL".split()[i], (x + 6, y - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)


# ---------------------------------------------------------------- calibration file
def load_calib(name: str) -> dict:
    """A saved calibration: {"corners": (4,2) camera px, "real": [W, H],
    "segments": [{"id", "p1", "p2", "length"}] in arena units, "saved": time}.
    name: "latest", a file in calibrations/, or a path."""
    path = Path(name)
    if not path.exists():
        path = CALIB_DIR / (name if name.endswith(".json") else name + ".json")
    data = json.loads(path.read_text(encoding="utf-8"))
    data["corners"] = np.array(data["corners"], dtype=np.float32)
    data["path"] = path
    return data


def save_calib(quad: np.ndarray, real, rows, latest: bool, lens: str = "") -> Path:
    """Write the corners + segments to calibrations/calib_<time>.json; with
    latest=True also to calibrations/latest.json (what --calib loads)."""
    CALIB_DIR.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    data = {"saved": time.strftime("%Y-%m-%d %H:%M:%S"),
            "corners": np.asarray(quad).round(2).tolist(),
            "real": list(real),
            "lens": lens,             # corners are in this lens's undistorted picture
            "segments": [{"id": f"S{k}", "p1": [round(float(a[0]), 2), round(float(a[1]), 2)],
                          "p2": [round(float(b[0]), 2), round(float(b[1]), 2)],
                          "length": round(float(L), 2)}
                         for k, (a, b, L) in enumerate(rows, 1)]}
    text = json.dumps(data, indent=2)
    path = CALIB_DIR / f"calib_{stamp}.json"
    path.write_text(text, encoding="utf-8")
    if latest:
        (CALIB_DIR / "latest.json").write_text(text, encoding="utf-8")
    return path


# ---------------------------------------------------------------- start-up calibration
def consensus_quad(dets: list[dict], tol_frac: float = 0.02):
    """Corners the start-up detections agree on.

    dets: find_rectangles()[0] of each frame ({"quad", "marks", ...}). A person
    covering one corner mark can make a wrong, larger rectangle win in many
    frames, so plain majority is not enough: detections are grouped by position
    and the group that contains the most corner marks (a full 4-mark view beats
    partial ones) wins, then the bigger group. Returns (quad, n_in_group) or
    (None, 0)."""
    if not dets:
        return None, 0
    Q = np.stack([d["quad"] for d in dets]).astype(np.float64)   # (N, 4, 2)
    marks = np.array([d.get("marks", 0) for d in dets])
    diag = float(np.linalg.norm(Q[0].max(axis=0) - Q[0].min(axis=0)))
    tol = max(3.0, tol_frac * diag)
    # worst-corner distance between every pair of detections
    dist = np.linalg.norm(Q[:, None] - Q[None, :], axis=3).max(axis=2)
    best, best_key = None, None
    for i in range(len(Q)):
        members = dist[i] <= tol
        key = (marks[members].max(), members.sum())
        if best_key is None or key > best_key:
            best, best_key = members, key
    if best.sum() < 3:
        return None, 0
    return np.median(Q[best], axis=0).astype(np.float32), int(best.sum())


def median_background(frames: list[np.ndarray], quad: np.ndarray, size) -> np.ndarray:
    """Per-pixel median of the warped frames: people and hands that move during
    the capture vanish, the tape stays."""
    flats = [warp(f, quad, size) for f in frames]
    return np.median(np.stack(flats), axis=0).astype(np.uint8)


# ---------------------------------------------------------------- main
def parse_wh(s: str) -> tuple[float, float]:
    w, h = s.lower().split("x")
    return float(w), float(h)


def main() -> None:
    ap = argparse.ArgumentParser(description="Warp the black-tape rectangle into a flat image")
    ap.add_argument("--camera", default="0", help="camera index or part of its name")
    ap.add_argument("--image", help="process one image file instead of a camera")
    ap.add_argument("--real", type=parse_wh, default=(213.0, 150.0),
                    help="outer rectangle size WxH: bottom-left = (0,0), top-right = (W,H)")
    ap.add_argument("--unit", default="", help="unit name shown after numbers, e.g. cm")
    ap.add_argument("--no-lines", action="store_true", help="do not detect inner tape lines")
    ap.add_argument("--axis-only", action="store_true",
                    help="inner lines: keep only horizontal / vertical ones")
    ap.add_argument("--out-long", type=int, default=800,
                    help="long side (px) of the arena image the tracker works on")
    ap.add_argument("--view-scale", type=float, default=2.0,
                    help="the arena window shows the arena re-warped at this many times"
                         " --out-long (real camera detail; tracking speed unchanged)")
    ap.add_argument("--debug", action="store_true", help="show the tape mask")
    ap.add_argument("--calib", nargs="?", const="latest", default=None,
                    help="use a saved calibration (corners + segments) instead of calibrating:"
                         " no value = calibrations/latest.json, or a file name / path")
    ap.add_argument("--no-snake", action="store_true", help="do not track the snake")
    ap.add_argument("--log", help="CSV file to write the snake track to")
    ap.add_argument("--joints", type=int, default=8,
                    help="number of snake joints (snake_8 = 8): one output point per joint pivot")
    ap.add_argument("--calib-secs", type=float, default=3.0,
                    help="seconds at start-up to fix the corners and the inner lines")
    ap.add_argument("--policy", nargs="?", const="default", default=None, metavar="ZIP",
                    help="closed loop: run the SAC policy (default inference/best_model.zip, else the"
                         " last inference/best_model*.zip) on the"
                         " tracked snake and drive the CPG; key g = go / stop, o = click a goal")
    ap.add_argument("--port", help="serial port of the Mega running policy_servo (e.g. COM3);"
                                   " without it the policy runs dry (nothing is sent)")
    ap.add_argument("--goal", nargs=2, type=float, default=(203.0, 110.0), metavar=("X", "Y"),
                    help="goal in arena cm for --policy (training goals: x 193-213, y 100-120)")
    ap.add_argument("--sim-offset", type=float, default=38.0, metavar="CM",
                    help="--policy: real x minus this = simulator x (213 cm arena vs 175 cm"
                         " simulated; 38 lines up the right walls)")
    ap.add_argument("--lens", help="lens distortion file (lens.py); default: the saved"
                                   " calibrations/lens_<name>.json matching the camera name")
    ap.add_argument("--no-lens", action="store_true", help="do not undistort the camera picture")
    ap.add_argument("--no-follow", action="store_true",
                    help="keep the locked corners fixed (default: follow a slowly drifting"
                         " camera by re-fitting the 4 border lines about once a second)")
    ap.add_argument("--follow-secs", type=float, default=1.0, help="seconds between corner updates")
    ap.add_argument("--follow-alpha", type=float, default=0.3,
                    help="share of the measured corner change applied per update (slow follow)")
    ap.add_argument("--follow-max-jump", type=float, default=30.0,
                    help="px; a bigger measured change is taken as a mistake and ignored")
    args = ap.parse_args()
    from inference.webcam.lens import Lens
    wl.make_dpi_aware()
    import inference.webcam.arena_lines as al  # here, not at the top: arena_lines imports this module
    unit = args.unit
    u = f" {unit}" if unit else ""
    SEG_FILE = Path(__file__).with_name("arena_segments.json")

    def lines_of(flat, tracker):
        excl = tracker.debug_mask if tracker else None
        return al.find_segments(flat, excl, axis_only=args.axis_only)

    def save_segments(rows):
        SEG_FILE.write_text(json.dumps(
            {"arena": {"bottom_left": [0, 0], "top_right": list(args.real)},
             "segments": [{"id": f"S{k}", "p1": [round(a[0], 2), round(a[1], 2)],
                           "p2": [round(b[0], 2), round(b[1], 2)], "length": round(L, 2)}
                          for k, (a, b, L) in enumerate(rows, 1)]}, indent=2))
        print(f"Saved {SEG_FILE.name}")

    if args.image:
        frame = cv2.imread(args.image)
        if frame is None:
            sys.exit(f"Cannot read {args.image}")
        if args.lens and not args.no_lens:
            lens = Lens.load(args.lens)
            frame = lens.undistort(frame)
            print(f"Lens: {lens.tag()}")
        quad = detect_corners(frame)
        if quad is None:
            sys.exit("Border not found.")
        size = output_size(quad, args.real, args.out_long)
        out = warp(frame, quad, size)
        print(f"Corners TL,TR,BR,BL (camera px): {quad.round(1).tolist()}")
        conv = PxToReal(size, args.real)
        flat = out.copy()
        tracker = None
        if not args.no_snake:
            tracker = SnakeTracker(n_joints=args.joints)
            tracker.cm_per_px = conv.scale
            tracker.tape_segments = al.find_segments(flat, axis_only=args.axis_only)
            st = tracker.update(flat)
            if st is None:
                print("Snake not found.")
            else:
                x, y = conv(st.center)
                print(f"Snake at ({x:.1f}, {y:.1f}){u}, head direction "
                      f"{conv.heading(st.head_dir_deg):+.1f} deg, body heading "
                      f"{conv.heading(st.heading_deg):+.1f} deg, length {st.length_px * conv.scale:.1f}{u}")
                print("Joints (J1 = head end, = sim j01_V):")
                for i, q in enumerate(conv(st.points), 1):
                    print(f"  J{i}: ({q[0]:.1f}, {q[1]:.1f})")
        if not args.no_lines:
            rows = al.draw_segments(out, lines_of(flat, tracker), conv)
            print("Segments (S1-S4 = outer border):\n" + (al.format_rows(rows) or "  none"))
        if tracker:
            tracker.draw(out, st, conv, unit)
        dst = Path(args.image).with_name(Path(args.image).stem + "_warped.png")
        cv2.imwrite(str(dst), out)
        print(f"Saved {dst}")
        return

    names = wl.list_cameras()
    cam_idx = wl.resolve_camera(args.camera, names)
    cap = wl.open_camera(cam_idx)
    cam_name = names[cam_idx] if cam_idx < len(names) else ""
    lens = None
    if not args.no_lens:
        lens = Lens.load(args.lens) if args.lens else Lens.for_camera(cam_name)
    lens_tag = lens.tag() if lens else ""
    print(f"Camera: {cam_name or cam_idx}; lens: "
          + (f"{lens_tag} ({lens.path.name}), picture undistorted" if lens else "none"))
    print("Keys: q quit, d re-calibrate, b re-capture lines, l lock/unlock, r pick corners,"
          " w save calibration, s save picture, p print/save lines, h flip head,"
          " k pick snake colour, y pick head tape colour, x clear trail")

    quad, locked, saved = None, False, None
    if args.calib:
        try:
            saved = load_calib(args.calib)
        except (OSError, KeyError, ValueError) as e:
            sys.exit(f"Cannot load calibration '{args.calib}': {e}")
        quad, locked = saved["corners"], True
        if saved.get("lens", "") != lens_tag:
            print(f"WARNING: {saved['path'].name} was calibrated with lens"
                  f" '{saved.get('lens', '') or 'none (raw picture)'}', now"
                  f" '{lens_tag or 'none'}': the corners will be off. Press d to re-calibrate.")
        if tuple(saved.get("real", args.real)) != tuple(args.real):
            print(f"Note: calibration was saved with --real {saved['real']}, now {args.real}")
        print(f"Using calibration {saved['path'].name} (saved {saved.get('saved', '?')}),"
              " no start-up calibration. Press d to calibrate anew.")
    history: deque[np.ndarray] = deque(maxlen=15)
    clicks: list[tuple[int, int]] = []
    picking = False
    tracker = None if args.no_snake else SnakeTracker(n_joints=args.joints)
    segs_px: list = []
    seg_rows: list = []
    t_detect = 0.0
    color_click: list[tuple[int, int]] = []
    picking_color = None          # None / "snake" (key k) / "marker" (key y)
    ctl = None
    rec = {"camera": None, "arena": None}
    if args.policy and tracker:
        from inference.webcam.snake_link import DEFAULT_MODEL, PolicyController
        ctl = PolicyController(DEFAULT_MODEL if args.policy == "default" else args.policy,
                               goal_cm=args.goal, port=args.port, arena_cm=args.real,
                               sim_offset_cm=(args.sim_offset, 0.0))
        if not args.log:                   # keep the track next to the run log
            args.log = str(ctl.log.dir / "track.csv")
        print(f"Policy: g = go / stop, o then click = new goal. Run log in {ctl.log.dir}")
    log = None
    if args.log and tracker:
        log = open(args.log, "w", encoding="utf-8")
        log.write("t_s,x,y,heading_deg,length,head_x,head_y,tail_x,tail_y,state,head_dir_deg,"
                  + ",".join(f"j{i}_x,j{i}_y" for i in range(1, args.joints + 1)) + "\n")
    t0 = time.perf_counter()

    # Start-up calibration: for --calib-secs seconds collect border detections
    # (unless the corners were loaded) and raw frames. Then the corners are fixed
    # to what most detections agree on, and the inner lines are found ONCE on the
    # median of those frames, so people walking around later change nothing.
    calib = {"on": saved is None, "t0": None, "quads": [], "frames": [], "t_frame": 0.0}
    if saved is not None and not args.no_lines:
        # Saved segments are in arena units: map them into this output image.
        sv_real = saved.get("real", args.real)
        size = output_size(quad, args.real, args.out_long)
        conv = PxToReal(size, args.real)
        k = (args.real[0] / sv_real[0], args.real[1] / sv_real[1])
        segs_px = [conv.to_px(np.array([[g["p1"][0] * k[0], g["p1"][1] * k[1]],
                                        [g["p2"][0] * k[0], g["p2"][1] * k[1]]]))
                   for g in saved.get("segments", [])]
        seg_rows = al.draw_segments(np.zeros((size[1], size[0], 3), np.uint8), segs_px, conv)
        print("Segments:\n" + (al.format_rows(seg_rows) or "  none"))

    def start_calibration() -> None:
        calib.update(on=True, t0=None, quads=[], frames=[], t_frame=0.0)

    def finish_lines(quad) -> None:
        nonlocal segs_px, seg_rows
        size = output_size(quad, args.real, args.out_long)
        conv = PxToReal(size, args.real)
        if args.no_lines:
            return
        bg = median_background(calib["frames"], quad, size)
        excl = tracker.segment(bg) if tracker else None   # snake standing still
        segs_px = al.find_segments(bg, excl, axis_only=args.axis_only)
        seg_rows = al.draw_segments(bg.copy(), segs_px, conv)
        print(f"Segments, S1-S4 = outer border (from {len(calib['frames'])} frames):\n"
              + (al.format_rows(seg_rows) or "  none"))

    def on_mouse(event, x, y, flags, param):
        if picking and event == cv2.EVENT_LBUTTONDOWN and len(clicks) < 4:
            clicks.append((x, y))

    def on_arena_mouse(event, x, y, flags, param):
        if picking_color and event == cv2.EVENT_LBUTTONDOWN:   # window px -> tracker px
            color_click.append((int(x / args.view_scale), int(y / args.view_scale)))

    cv2.namedWindow("camera", cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow("arena", cv2.WINDOW_AUTOSIZE if args.view_scale == 1 else cv2.WINDOW_NORMAL)
    arena_win_size = None
    cv2.setMouseCallback("camera", on_mouse)
    cv2.setMouseCallback("arena", on_arena_mouse)

    def zoomed_view(frame, quad, flat, drawn):
        """The arena re-warped at view_scale from the camera picture, with the
        overlays drawn on the tracker-size image copied on top (upscaled)."""
        nonlocal arena_win_size
        s = args.view_scale
        if s == 1:
            return drawn
        h, w = flat.shape[:2]
        big_size = (round(w * s), round(h * s))
        big = warp(frame, quad, big_size)
        # Copy the overlay pixels (where drawn differs from the plain warp) on top.
        mark = cv2.cvtColor(cv2.absdiff(drawn, flat), cv2.COLOR_BGR2GRAY)
        mark = cv2.resize(mark, big_size, interpolation=cv2.INTER_NEAREST)
        up = cv2.resize(drawn, big_size, interpolation=cv2.INTER_NEAREST)
        cv2.copyTo(up, mark, big)
        if arena_win_size != big_size:
            cv2.resizeWindow("arena", *big_size)
            arena_win_size = big_size
        return big

    # Following camera drift (locked corners only).
    follow = {"t": 0.0, "msg": "", "start": None, "n_ok": 0, "n_skip": 0}

    # Loop timing: fps and where the time of one loop goes (shown in the arena window).
    tm = {k: 0.0 for k in ("read", "lens", "follow", "camera", "track", "arena", "wait")}
    fps, t_loop, t_print = 0.0, None, time.perf_counter()

    def lap(name: str, t: float) -> float:
        n = time.perf_counter()
        tm[name] = 0.9 * tm[name] + 0.1 * (n - t) * 1000
        return n

    def timing_text() -> str:
        return f"{fps:4.1f} fps | " + " ".join(f"{k} {v:.0f}" for k, v in tm.items()) + " ms"

    try:
        while True:
            t_ = time.perf_counter()
            if t_loop is not None:
                fps = 0.9 * fps + 0.1 / max(t_ - t_loop, 1e-6) if fps else 1 / max(t_ - t_loop, 1e-6)
            t_loop = t_
            ok, frame = cap.read()
            if not ok:
                print("Frame grab failed, stopping.")
                break
            t_ = lap("read", t_)
            if lens:
                frame = lens.undistort(frame)
            t_ = lap("lens", t_)
            if (quad is not None and locked and not args.no_follow and not calib["on"]
                    and not picking and t_ - follow["t"] > args.follow_secs):
                follow["t"] = t_
                if follow["start"] is None:
                    follow["start"] = quad.copy()
                # First update after start: search wider, the camera may have
                # drifted a lot since the calibration was saved.
                first = follow["n_ok"] == 0
                new, why = refine_quad(frame, quad, reach=60.0 if first else 20.0)
                if new is None:
                    follow["n_skip"] += 1
                    follow["msg"] = f"follow: skipped, {why}"
                else:
                    dq = new - quad
                    jump = float(np.max(np.linalg.norm(dq, axis=1)))
                    if jump > (3 if first else 1) * args.follow_max_jump:
                        follow["n_skip"] += 1
                        follow["msg"] = f"follow: jump {jump:.0f}px ignored"
                    else:
                        quad = (quad + (1.0 if first else args.follow_alpha) * dq).astype(np.float32)
                        follow["n_ok"] += 1
                        drift = float(np.max(np.linalg.norm(quad - follow["start"], axis=1)))
                        follow["msg"] = f"follow: change {jump:.1f}px, drift {drift:.1f}px"
                t_ = lap("follow", t_)

            now = time.perf_counter()
            if calib["on"] and not picking and frame.mean() > 15:   # skip warm-up black frames
                if calib["t0"] is None:
                    calib["t0"] = now
                if not locked and now - t_detect > 0.1:
                    t_detect = now
                    dbg = {} if args.debug else None
                    rects = find_rectangles(frame, dbg)
                    if rects:
                        calib["quads"].append(rects[0])
                        quad, _ = consensus_quad(calib["quads"])   # preview
                        if quad is None:
                            quad = rects[0]["quad"]
                    if dbg is not None and "mask" in dbg:
                        cv2.imshow("mask", dbg["mask"])
                if now - calib["t_frame"] > 0.15 and len(calib["frames"]) < 40:
                    calib["t_frame"] = now
                    calib["frames"].append(frame.copy())
                if now - calib["t0"] >= args.calib_secs:
                    if not locked:
                        q, n = consensus_quad(calib["quads"])
                        if q is None:
                            print(f"Border: no clear agreement in {len(calib['quads'])} "
                                  "detections, trying again...")
                            start_calibration()
                        else:
                            quad, locked = q, True
                            print(f"Corners fixed ({n}/{len(calib['quads'])} detections agree): "
                                  f"{quad.round(1).tolist()}")
                    if locked:
                        finish_lines(quad)
                        calib["on"] = False
                        path = save_calib(quad, args.real, seg_rows, latest=False, lens=lens_tag)
                        print(f"Kept as {CALIB_DIR.name}/{path.name}; press w to make it the one"
                              " --calib loads")
                        if tracker:
                            tracker.reset()
            elif not calib["on"] and not locked and not picking and now - t_detect > 0.3:
                # Unlocked by hand (key l): follow the border continuously as before.
                t_detect = now
                q = detect_corners(frame)
                if q is not None:
                    history.append(q)
                if history:
                    quad = np.median(np.stack(history), axis=0).astype(np.float32)

            if picking and len(clicks) == 4:
                quad = order_corners(np.array(clicks, dtype=np.float32))
                # Same reach as the first follow update: clicks are rough.
                snapped, why = refine_quad(frame, quad, reach=60.0)
                if snapped is None:
                    print(f"Could not snap the clicks to the tape ({why}): using the clicked corners")
                else:
                    quad = snapped
                picking, locked = False, True
                print("Corners set by hand (locked); capturing the lines...")
                start_calibration()              # re-capture the lines for these corners

            view = frame.copy()
            draw_quad(view, quad, (0, 0, 255) if locked else (0, 255, 0))
            for c in clicks if picking else []:
                cv2.circle(view, c, 5, (255, 0, 255), -1)
            if picking:
                status = "click corner %d/4" % (len(clicks) + 1)
            elif calib["on"]:
                left = args.calib_secs - (now - calib["t0"]) if calib["t0"] else args.calib_secs
                status = f"calibrating {max(left, 0):.1f}s - keep the arena clear"
            else:
                status = "LOCKED" if locked else ("tracking" if quad is not None else "searching...")
            cv2.putText(view, status, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(view, f"{fps:.1f} fps", (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            if follow["msg"] and locked and not args.no_follow:
                cv2.putText(view, follow["msg"], (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                            (0, 255, 255), 2)
            cv2.imshow("camera", view)
            t_ = lap("camera", t_)

            if quad is not None:
                size = output_size(quad, args.real, args.out_long)
                flat = warp(frame, quad, size)
                arena_view = flat.copy()
                conv = PxToReal(size, args.real)
                st = None
                if tracker:
                    if picking_color == "goal" and color_click:
                        ctl.set_goal(conv(np.array(color_click[-1], float)))
                        picking_color = None
                        color_click.clear()
                    if picking_color and color_click:
                        if picking_color == "marker":
                            tracker.set_marker_from_patch(flat, *color_click[-1])
                        else:
                            tracker.set_color_from_patch(flat, *color_click[-1])
                        picking_color = None
                        color_click.clear()
                    tracker.cm_per_px = conv.scale
                    tracker.tape_segments = segs_px
                    st = tracker.update(flat, now)
                    t_ = lap("track", t_)
                    if ctl:
                        if st is None or st.held:
                            ctl.on_frame(now, None if st is None else "hidden")
                        else:
                            ctl.on_frame(now, "partial" if st.partial else "ok", conv(st.points),
                                         conv.heading(st.head_dir_deg), conv(st.tail), conv(st.center))
                if not args.no_lines and not calib["on"]:
                    al.draw_segments(arena_view, segs_px, conv)
                if tracker:
                    tracker.draw(arena_view, st, conv, unit)
                    if ctl:
                        ctl.draw(arena_view, conv)
                    if picking_color:
                        cv2.putText(arena_view, {"snake": "click on the snake",
                                                 "goal": "click on the new goal"}.get(
                                        picking_color, "click on the red head tape"), (10, 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                    if log and st is not None:
                        c, hd, tl = conv(st.center), conv(st.head), conv(st.tail)
                        log.write(f"{now - t0:.3f},{c[0]:.2f},{c[1]:.2f},"
                                  f"{conv.heading(st.heading_deg):.1f},{st.length_px * conv.scale:.2f},"
                                  f"{hd[0]:.2f},{hd[1]:.2f},{tl[0]:.2f},{tl[1]:.2f},"
                                  f"{'hidden' if st.held else 'partial' if st.partial else 'ok'},"
                                  f"{conv.heading(st.head_dir_deg):.1f},"
                                  + ",".join(f"{q[0]:.2f},{q[1]:.2f}" for q in conv(st.points))
                                  + "\n")
                        log.flush()                # readable live by another program
                    if args.debug and tracker.debug_mask is not None:
                        cv2.imshow("snake mask", tracker.debug_mask)
                if calib["on"]:
                    cv2.putText(arena_view, "calibrating...", (10, 50),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                shown = zoomed_view(frame, quad, flat, arena_view)
                txt = timing_text()
                cv2.putText(shown, txt, (10, shown.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 0, 0), 4)
                cv2.putText(shown, txt, (10, shown.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (0, 255, 255), 1)
                cv2.imshow("arena", shown)
                if ctl:                            # videos for debugging, in the run folder
                    for name, img in (("camera", frame), ("arena", arena_view)):
                        if rec[name] is None:
                            rec[name] = cv2.VideoWriter(str(ctl.log.dir / f"{name}.mp4"),
                                                        cv2.VideoWriter_fourcc(*"mp4v"), 15,
                                                        (img.shape[1], img.shape[0]))
                        rec[name].write(img)

            if quad is not None:
                t_ = lap("arena", t_)
            key = cv2.waitKey(1) & 0xFF
            t_ = lap("wait", t_)
            if time.perf_counter() - t_print > 5:
                t_print = time.perf_counter()
                print(timing_text() + (f" | {follow['msg']} (ok {follow['n_ok']}, skipped"
                                       f" {follow['n_skip']})" if follow["msg"] else ""))
            if key in (ord("q"), 27):
                break
            if key == ord("d"):                  # full re-calibration (corners + lines)
                locked, picking = False, False
                history.clear()
                start_calibration()
            if key == ord("b") and quad is not None:   # lines only, keep the corners
                locked = True
                start_calibration()
            if key == ord("l") and quad is not None and not calib["on"]:
                locked = not locked
                history.clear()
            if key == ord("r"):
                picking, locked = True, False
                clicks.clear()
            if key == ord("w") and quad is not None and not calib["on"]:
                path = save_calib(quad, args.real, seg_rows, latest=True, lens=lens_tag)
                print(f"Saved calibration to {CALIB_DIR.name}/{path.name} and latest.json"
                      " (use it next time with --calib)")
            if key == ord("s") and quad is not None:
                name = time.strftime("arena_%Y%m%d_%H%M%S.png")
                cv2.imwrite(name, warp(frame, quad, output_size(quad, args.real, args.out_long)))
                print(f"Saved {name}")
            if key == ord("p"):
                print("Segments (S1-S4 = outer border):\n" + (al.format_rows(seg_rows) or "  none"))
                save_segments(seg_rows)
            if tracker and key == ord("h"):
                tracker.flip_head()
            if tracker and key == ord("k"):
                picking_color = "snake"
                color_click.clear()
            if tracker and key == ord("y"):
                picking_color = "marker"
                color_click.clear()
            if tracker and key == ord("x"):
                tracker.trail.clear()
            if ctl and key == ord("g"):
                ctl.toggle()
            if ctl and key == ord("o"):
                picking_color = "goal"
                color_click.clear()
            if cv2.getWindowProperty("camera", cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        if ctl:
            ctl.close()
        for v in rec.values():
            if v is not None:
                v.release()
        if log:
            log.close()
            print(f"Track written to {args.log}")
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
