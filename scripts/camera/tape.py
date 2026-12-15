"""Finds the black tape in a picture. Used by the scripts in this folder; not a script itself.

find_rectangles and consensus_quad locate the outer rectangle in the camera
picture. find_segments lists the straight lines in the flattened one.
"""
import cv2
import numpy as np

from inference.vision import tape_mask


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


def order_corners(pts: np.ndarray) -> np.ndarray:
    """Any 4 points -> TL, TR, BR, BL."""
    pts = np.asarray(pts, dtype=np.float32)
    c = pts.mean(axis=0)
    a = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(a)]  # clockwise on screen, starting near the left
    tl = np.argmin(pts.sum(axis=1))
    return np.roll(pts, -tl, axis=0)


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


def find_segments(flat: np.ndarray, exclude: np.ndarray | None = None,
                  border_frac: float = 0.035, min_len_frac: float = 0.10,
                  axis_only: bool = False, frame: bool = True) -> list[np.ndarray]:
    """Segments as (2, 2) float arrays [[x1, y1], [x2, y2]] in flat-image pixels.

    exclude: mask of pixels to ignore (e.g. the snake). axis_only keeps only
    segments within 12 deg of horizontal / vertical (drops diagonal cables).
    frame: the outer border's four sides come first (bottom, right, top, left);
    inner lines whose tape runs on into the border are extended up to it."""
    h, w = flat.shape[:2]
    D = float(max(w, h))
    mask = tape_mask(flat)
    full = mask.copy()                         # incl. the border band
    if exclude is not None:
        k = max(3, int(0.03 * D) | 1)
        full[cv2.dilate(exclude, np.ones((k, k), np.uint8)) > 0] = 0
    b = int(round(border_frac * D))           # outer tape lives along the edges
    mask[:b, :] = 0
    mask[-b:, :] = 0
    mask[:, :b] = 0
    mask[:, -b:] = 0
    if exclude is not None:
        k = max(3, int(0.03 * D) | 1)
        mask[cv2.dilate(exclude, np.ones((k, k), np.uint8)) > 0] = 0

    border = [np.array([[0, h - 1], [w - 1, h - 1]], np.float64),   # bottom
              np.array([[w - 1, h - 1], [w - 1, 0]], np.float64),   # right
              np.array([[w - 1, 0], [0, 0]], np.float64),           # top
              np.array([[0, 0], [0, h - 1]], np.float64)] if frame else []
    lines = cv2.HoughLinesP(mask, 1, np.pi / 360, threshold=30,
                            minLineLength=int(0.04 * D), maxLineGap=int(0.012 * D))
    if lines is None:
        return border
    segs = np.asarray(lines).reshape(-1, 4).astype(np.float64)

    blurred = cv2.GaussianBlur(flat, (5, 5), 0).astype(np.float32)
    out = []
    for members in _families(segs, dist=0.008 * D + 2, max_dang=5.0):
        m = np.array(members)
        p0, d = _fit_line(m)
        ang = np.degrees(np.arctan2(d[1], d[0])) % 180
        if axis_only and not (ang < 12 or ang > 168 or 78 < ang < 102):
            continue
        # Extent of each piece along the fitted line; merge overlapping pieces.
        iv = sorted(tuple(sorted(((np.array([x1, y1]) - p0) @ d, (np.array([x2, y2]) - p0) @ d)))
                    for x1, y1, x2, y2 in m)
        pieces = [list(iv[0])]
        for a, c in iv[1:]:
            if a <= pieces[-1][1] + 0.012 * D:
                pieces[-1][1] = max(pieces[-1][1], c)
            else:
                pieces.append([a, c])
        # Keep only real tape: covered, and ruler-straight (cables wiggle).
        good = []
        for a, c in pieces:
            seg = np.array([p0 + a * d, p0 + c * d])
            if _coverage(mask, seg) < 0.75:
                continue
            if c - a >= 0.05 * D and _wiggle(mask, seg) > 1.2 * D / 800:
                continue
            good.append([a, c])
        if not good:
            continue
        # Join pieces across a gap when it is short, or when something lies on
        # the tape there (cable, snake) rather than bare floor.
        merged = [good[0]]
        for a, c in good[1:]:
            gap = a - merged[-1][1]
            if gap <= 0.03 * D or _occluded(blurred, p0 + merged[-1][1] * d, p0 + a * d, d, D):
                merged[-1][1] = max(merged[-1][1], c)
            else:
                merged.append([a, c])
        for a, c in merged:
            if c - a >= min_len_frac * D:
                out.append(np.array([p0 + a * d, p0 + c * d]))
    out = _merge_parallel(out, 0.015 * D, 0.03 * D)
    if frame:
        for seg in out:
            _extend_to_border(seg, full, w, h, b + 0.015 * D)
    _snap_corners(out, 0.04 * D)
    return border + out


def _merge_parallel(segs: list[np.ndarray], dist: float, gap: float) -> list[np.ndarray]:
    """One piece of tape sometimes comes out as two nearly identical lines (its two
    edges, or a slight bend): merge near-parallel segments that lie on top of each
    other or continue each other."""
    segs = [s.copy() for s in segs]
    changed = True
    while changed:
        changed = False
        segs.sort(key=lambda s: -np.linalg.norm(s[1] - s[0]))
        for i in range(len(segs)):
            a = segs[i]
            da = (a[1] - a[0]) / np.linalg.norm(a[1] - a[0])
            nrm = np.array([-da[1], da[0]])
            for j in range(i + 1, len(segs)):
                c = segs[j]
                dc = (c[1] - c[0]) / np.linalg.norm(c[1] - c[0])
                if abs(da @ dc) < np.cos(np.radians(5)):
                    continue
                if np.abs((c - a[0]) @ nrm).max() > dist:
                    continue
                ta = sorted((a - a[0]) @ da)
                tc = sorted((c - a[0]) @ da)
                if tc[0] > ta[1] + gap or tc[1] < ta[0] - gap:
                    continue
                lo, hi = min(ta[0], tc[0]), max(ta[1], tc[1])
                segs[i] = np.array([a[0] + lo * da, a[0] + hi * da])
                del segs[j]
                changed = True
                break
            if changed:
                break
    return segs


def _extend_to_border(seg: np.ndarray, full: np.ndarray, w: int, h: int, reach: float) -> None:
    """If an end stops just short of the outer border (where the border band was
    masked out) and the tape continues there, move it onto the border."""
    for i in (0, 1):
        p, q = seg[i], seg[1 - i]
        d = (p - q) / np.linalg.norm(p - q)          # pointing outwards from this end
        best = None
        for axis, edge in ((0, 0.0), (0, w - 1.0), (1, 0.0), (1, h - 1.0)):
            if abs(d[axis]) < np.cos(np.radians(30)):
                continue                              # not heading towards this edge
            t = (edge - p[axis]) / d[axis]
            if 0 <= t <= reach and (best is None or t < best[0]):
                best = (t, p + t * d)
        if best is None:
            continue
        x = best[1]
        if best[0] < 2 or _coverage(full, np.array([p, x])) >= 0.6:
            seg[i] = np.clip(x, [0, 0], [w - 1, h - 1])


def _coverage(mask: np.ndarray, seg: np.ndarray, n: int = 50) -> float:
    fat = mask  # caller's mask is already tape-only
    t = np.linspace(0.05, 0.95, n)[:, None]
    p = np.round(seg[0] + t * (seg[1] - seg[0])).astype(int)
    h, w = mask.shape
    ok = (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)
    if ok.sum() < n // 2:
        return 0.0
    # tolerate a pixel or two of misfit across the tape
    hits = 0
    for x, y in p[ok]:
        hits += fat[max(0, y - 2):y + 3, max(0, x - 2):x + 3].any()
    return hits / ok.sum()


def _occluded(img: np.ndarray, p: np.ndarray, q: np.ndarray, d: np.ndarray, D: float,
              n: int = 30) -> bool:
    """True if the stretch p..q of a tape line is covered by something (not bare floor).

    img: blurred float image. Compares each point on the line with the floor
    just beside the line."""
    h, w = img.shape[:2]
    nrm = np.array([-d[1], d[0]])
    side = 0.025 * D
    covered = total = 0
    for t in np.linspace(0.05, 0.95, n):
        c = p + t * (q - p)
        pts = [c, c + side * nrm, c - side * nrm]
        xy = [np.round(v).astype(int) for v in pts]
        if not all(0 <= x < w and 0 <= y < h for x, y in xy):
            continue
        on, s1, s2 = (img[y, x] for x, y in xy)
        floor = (s1 + s2) / 2
        total += 1
        covered += np.linalg.norm(on - floor) > 30
    return total >= n // 3 and covered / total > 0.5


def _wiggle(mask: np.ndarray, seg: np.ndarray, n: int = 40, half: int = 8) -> float:
    """Std (px) of the tape centre's sideways offset along the segment."""
    d = seg[1] - seg[0]
    L = np.linalg.norm(d)
    d = d / L
    nrm = np.array([-d[1], d[0]])
    h, w = mask.shape
    offs = []
    for t in np.linspace(0.1, 0.9, n):
        p = seg[0] + t * L * d
        hit = [o for o in range(-half, half + 1)
               if 0 <= (q := np.round(p + o * nrm).astype(int))[0] < w and 0 <= q[1] < h
               and mask[q[1], q[0]]]
        if hit:
            offs.append(np.mean(hit))
    return float(np.std(offs)) if len(offs) > n // 2 else 99.0


def _snap_corners(segs: list[np.ndarray], r: float) -> None:
    """Where an end of one segment meets another segment at an angle, move both
    ends to the exact line intersection."""
    for i in range(len(segs)):
        for j in range(i + 1, len(segs)):
            a, b = segs[i], segs[j]
            da, db = a[1] - a[0], b[1] - b[0]
            cos = abs(da @ db) / (np.linalg.norm(da) * np.linalg.norm(db))
            if cos > np.cos(np.radians(30)):
                continue
            x = _intersect((a[0], da / np.linalg.norm(da)), (b[0], db / np.linalg.norm(db)))
            if x is None:
                continue
            ia = int(np.argmin(np.linalg.norm(a - x, axis=1)))
            ib = int(np.argmin(np.linalg.norm(b - x, axis=1)))
            near_a = np.linalg.norm(a[ia] - x) < r
            near_b = np.linalg.norm(b[ib] - x) < r
            if near_a and near_b:            # L corner: both ends meet
                a[ia] = x
                b[ib] = x
            elif near_a and _inside(b, x):   # T junction: a ends on b's middle
                a[ia] = x
            elif near_b and _inside(a, x):
                b[ib] = x


def _inside(seg: np.ndarray, x: np.ndarray) -> bool:
    d = seg[1] - seg[0]
    t = (x - seg[0]) @ d / (d @ d)
    return 0.0 < t < 1.0
