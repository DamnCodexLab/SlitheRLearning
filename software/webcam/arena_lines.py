"""Straight black tape segments inside the arena (e.g. an inner rectangle, walls).

Works on the flattened (top-down) arena image. The outer border tape and the
snake are masked out; the remaining thin dark lines are turned into straight
segments: collinear pieces are merged, gaps bridged, and endpoints that meet
another segment at an angle are snapped to the exact intersection (so the
corners of an inner rectangle come out as shared points).
"""
import cv2
import numpy as np

from arena_warp import _families, _fit_line, _intersect, _seg_len, tape_mask


def find_segments(flat: np.ndarray, exclude: np.ndarray | None = None,
                  border_frac: float = 0.035, min_len_frac: float = 0.10,
                  axis_only: bool = False) -> list[np.ndarray]:
    """Segments as (2, 2) float arrays [[x1, y1], [x2, y2]] in flat-image pixels.

    exclude: mask of pixels to ignore (e.g. the snake). axis_only keeps only
    segments within 12 deg of horizontal / vertical (drops diagonal cables)."""
    h, w = flat.shape[:2]
    D = float(max(w, h))
    mask = tape_mask(flat)
    b = int(round(border_frac * D))           # outer tape lives along the edges
    mask[:b, :] = 0
    mask[-b:, :] = 0
    mask[:, :b] = 0
    mask[:, -b:] = 0
    if exclude is not None:
        k = max(3, int(0.03 * D) | 1)
        mask[cv2.dilate(exclude, np.ones((k, k), np.uint8)) > 0] = 0

    lines = cv2.HoughLinesP(mask, 1, np.pi / 360, threshold=30,
                            minLineLength=int(0.04 * D), maxLineGap=int(0.012 * D))
    if lines is None:
        return []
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
    _snap_corners(out, 0.04 * D)
    return out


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
            if np.linalg.norm(a[ia] - x) < r and np.linalg.norm(b[ib] - x) < r:
                a[ia] = x
                b[ib] = x


def draw_segments(img: np.ndarray, segs_px: list[np.ndarray], to_real, decimals: int = 1) -> list:
    """Draw segments + coordinate labels (arena frame). Returns [(p1, p2, length)] in arena units."""
    D = max(img.shape[:2])
    fs = 0.5 * D / 800
    rows = []
    labelled: list[np.ndarray] = []
    for k, seg in enumerate(segs_px, 1):
        p1, p2 = seg.astype(int)
        cv2.line(img, tuple(p1), tuple(p2), (255, 255, 0), 2, cv2.LINE_AA)
        q = to_real(seg)
        L = float(np.linalg.norm(q[1] - q[0]))
        rows.append((q[0], q[1], L))
        mid = seg.mean(axis=0).astype(int)
        _label(img, f"S{k} L={L:.{decimals}f}", mid + np.array([4, -4]), fs, (255, 255, 0))
        for e_px, e_q in zip(seg, q):
            if any(np.linalg.norm(e_px - o) < 0.02 * D for o in labelled):
                continue  # shared corner: label once
            labelled.append(e_px)
            cv2.circle(img, tuple(e_px.astype(int)), 4, (0, 0, 255), -1)
            # Put the label towards the image centre so it stays inside.
            c = np.array([img.shape[1] / 2, img.shape[0] / 2])
            off = np.sign(c - e_px) * np.array([6, 14])
            txt = f"({e_q[0]:.{decimals}f}, {e_q[1]:.{decimals}f})"
            tw = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)[0][0]
            pos = e_px + off - np.array([tw if off[0] < 0 else 0, 0])
            _label(img, txt, pos.astype(int), fs, (0, 255, 255))
    return rows


def _label(img, txt, pos, fs, color) -> None:
    pos = tuple(int(v) for v in pos)
    cv2.putText(img, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, txt, pos, cv2.FONT_HERSHEY_SIMPLEX, fs, color, 1, cv2.LINE_AA)


def format_rows(rows) -> str:
    return "\n".join(f"S{k}: ({a[0]:.1f}, {a[1]:.1f}) -> ({b[0]:.1f}, {b[1]:.1f})  length {L:.1f}"
                     for k, (a, b, L) in enumerate(rows, 1))
