"""Track the snake robot in the flattened (top-down) arena image.

The snake is found by colour (its green ribs), the ribs are joined into one
body, and anything thinner than the body (the green tether cable) is removed.
Per frame it reports: centroid, heading (body axis), head / tail ends, body
length, and a backbone polyline. Positions are in arena units when the real
arena size is known (e.g. cm), otherwise in output-image pixels.

Head vs tail: the tether cable is attached to the TAIL. Each frame we look for
cable pixels (thin green wire, removed from the body mask) just beyond both
ends of the body; the end with clearly more cable is the tail. If neither end
shows cable (e.g. it is hidden), the head is the end the snake moves towards.
The head keeps its end from frame to frame; it only swaps when the cable (3
frames in a row) or the motion (about 10 frames) says so. Key h inverts it.

People in the arena: a candidate blob must be long and thin, about the size the
snake usually is, and close to where the snake was (it cannot jump). When no
blob passes (snake hidden under a hand or leg), the last position is held for
hold_s seconds and drawn in grey.
"""
from collections import deque
import time
from dataclasses import dataclass, field, replace

import cv2
import numpy as np


@dataclass
class SnakeState:
    center: np.ndarray            # (x, y) pixels in the warped image
    head: np.ndarray              # (x, y) pixels
    tail: np.ndarray              # (x, y) pixels
    heading_deg: float            # IMAGE frame: tail -> head, 0 = +x (right), 90 = down
    length_px: float
    backbone: np.ndarray          # (N, 2) pixels, tail -> head
    contour: np.ndarray
    area_px: float
    held: bool = False            # True = not seen this frame, last position kept
    partial: bool = False         # True = seen, but clearly smaller than usual (occluded)


@dataclass
class _Cand:
    center: np.ndarray
    axis: np.ndarray
    end_pos: np.ndarray
    end_neg: np.ndarray
    backbone: np.ndarray          # neg -> pos
    length: float
    area: float
    contour: np.ndarray
    body: np.ndarray              # mask of this blob only


@dataclass
class SnakeTracker:
    # HSV range of the snake's green ribs (OpenCV: H 0-179).
    hsv_lo: tuple = (38, 60, 30)
    hsv_hi: tuple = (95, 255, 255)
    trail_len: int = 300
    trail: deque = field(default_factory=lambda: deque(maxlen=300))
    # Robustness (people walking in the arena, hands, cables):
    hold_s: float = 2.0           # keep the last position this long when the snake is not seen
    max_speed: float = 0.12       # snake speed limit, arena long sides per second (~20 cm/s)
    min_elong: float = 2.5        # body length / width; people and shoes are stubbier
    _motion: deque = field(default_factory=lambda: deque(maxlen=10))
    _invert: bool = False         # user override (key h)
    _dir: np.ndarray | None = None  # unit vector tail -> head of the last frame (before invert)
    _swap: float = 0.0            # evidence that head and tail must be swapped
    _areas: deque = field(default_factory=lambda: deque(maxlen=60))
    _t_seen: float = -1e9
    _seed: np.ndarray | None = None  # where the user clicked the snake (key k)
    tail_by_cable: bool = False   # cable was seen at one end this frame
    raw_mask: np.ndarray | None = None
    last: SnakeState | None = None
    debug_mask: np.ndarray | None = None

    # ------------------------------------------------------------ colour
    def set_color_from_patch(self, warped: np.ndarray, x: int, y: int, r: int = 6) -> None:
        """Re-tune the colour range from a small patch the user clicked on.

        The click also tells the tracker where the snake is right now."""
        hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
        p = hsv[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].reshape(-1, 3)
        p = p[p[:, 1] > 40] if (p[:, 1] > 40).sum() > 5 else p  # drop grey gap pixels
        h = np.median(p[:, 0])
        s_lo = max(30, np.percentile(p[:, 1], 10) * 0.6)
        v_lo = max(20, np.percentile(p[:, 2], 10) * 0.5)
        self.hsv_lo = (max(0, h - 22), s_lo, v_lo)
        self.hsv_hi = (min(179, h + 22), 255, 255)
        print(f"Snake colour set: H {self.hsv_lo[0]:.0f}-{self.hsv_hi[0]:.0f}, "
              f"S>={s_lo:.0f}, V>={v_lo:.0f}")
        self.reset(seed=(x, y))

    def reset(self, seed=None) -> None:
        """Forget the track (e.g. after the arena corners changed)."""
        self.last, self._dir, self._swap = None, None, 0.0
        self._areas.clear()
        self._motion.clear()
        self.trail.clear()
        self._t_seen = -1e9
        self._seed = None if seed is None else np.array(seed, np.float64)

    # ------------------------------------------------------------ segmentation
    def segment(self, warped: np.ndarray) -> np.ndarray:
        h, w = warped.shape[:2]
        scale = max(h, w) / 800.0          # tuned on an 800 px wide arena image
        hsv = cv2.cvtColor(cv2.GaussianBlur(warped, (3, 3), 0), cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(self.hsv_lo, np.uint8), np.array(self.hsv_hi, np.uint8))
        self.raw_mask = mask.copy()        # still contains the thin cable
        # Join the ribs across the dark gaps between them...
        kc = max(3, int(round(9 * scale)) | 1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
        # ...then drop anything thinner than the body (the tether cable).
        ko = max(3, int(round(7 * scale)) | 1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))
        self.debug_mask = mask
        return mask

    # ------------------------------------------------------------ candidates
    def _candidates(self, mask: np.ndarray) -> list[_Cand]:
        h, w = mask.shape[:2]
        D = max(h, w)
        # Group pieces that lie close together (ribs split by shadows) into one body.
        kg = max(5, int(round(17 * D / 800.0)) | 1)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kg, kg))
        grouped = cv2.dilate(mask, ker)
        contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        min_area = 300 * (D / 800.0) ** 2   # of the grown blob
        cands = [c for c in contours if cv2.contourArea(c) >= min_area]
        # Cables come in from outside the arena; the snake is inside. Drop blobs
        # that touch the image border (unless nothing else is left).
        b = int(0.02 * D)
        def touches_border(c):
            x, y, cw, ch = cv2.boundingRect(c)
            return x <= b or y <= b or x + cw >= w - b or y + ch >= h - b
        inside = [c for c in cands if not touches_border(c)]
        cands = inside or cands
        out = []
        for c in cands:
            group = np.zeros(mask.shape, np.uint8)
            cv2.drawContours(group, [c], -1, 255, -1)
            blob = cv2.bitwise_and(mask, group)            # real body pixels only
            ys, xs = np.nonzero(blob)
            if len(xs) < 20:
                continue
            body = cv2.morphologyEx(blob, cv2.MORPH_CLOSE, ker)
            cnt = max(cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0],
                      key=cv2.contourArea)
            pts = cnt.reshape(-1, 2).astype(np.float64)
            P = np.column_stack([xs, ys]).astype(np.float64)
            center = P.mean(axis=0)
            # Body axis from PCA; ends = extreme contour points along it.
            _, _, vt = np.linalg.svd(P - center, full_matrices=False)
            axis = vt[0]
            proj = (pts - center) @ axis
            bb = self._backbone(P, center, axis)
            length = float(np.sum(np.linalg.norm(np.diff(bb, axis=0), axis=1))) \
                if len(bb) > 1 else 0.0
            out.append(_Cand(center, axis, pts[np.argmax(proj)], pts[np.argmin(proj)],
                             bb, length, float(len(xs)), cnt, body))
        return out

    @staticmethod
    def _elongation(c: _Cand) -> float:
        """Length / width; uses the outline so a curved body still counts as long."""
        a = max(cv2.contourArea(c.contour), 1.0)
        half_perim = cv2.arcLength(c.contour, True) / 2
        return half_perim * half_perim / a

    def _select(self, cands: list[_Cand], t: float, D: float) -> _Cand | None:
        ref = float(np.median(self._areas)) if len(self._areas) >= 5 else None
        ok = []
        for c in cands:
            if self._elongation(c) < self.min_elong:
                continue
            if ref is not None and not (0.35 * ref <= c.area <= 2.5 * ref):
                continue
            ok.append(c)
        if not ok:
            return None
        recent = self.last is not None and t - self._t_seen <= self.hold_s
        if recent:
            # The snake is slow: it cannot have jumped far since it was last seen.
            reach = 0.08 * D + self.max_speed * D * (t - self._t_seen)
            near = [c for c in ok if np.linalg.norm(c.center - self.last.center) <= reach]
            return min(near, key=lambda c: np.linalg.norm(c.center - self.last.center)) \
                if near else None
        if self._seed is not None:   # the user just clicked on it
            return min(ok, key=lambda c: np.linalg.norm(c.center - self._seed))
        if self.last is not None:    # re-acquire: usual size, near where it was lost
            r = ref or self.last.area_px
            return min(ok, key=lambda c: abs(np.log(c.area / r))
                       + np.linalg.norm(c.center - self.last.center) / (0.25 * D))
        return max(ok, key=lambda c: c.area)

    # ------------------------------------------------------------ tracking
    def update(self, warped: np.ndarray, t: float | None = None) -> SnakeState | None:
        t = time.perf_counter() if t is None else t
        h, w = warped.shape[:2]
        D = max(h, w)
        mask = self.segment(warped)
        c = self._select(self._candidates(mask), t, D)
        if c is None:
            if self.last is not None:
                self.last = replace(self.last, held=True)   # occluded: keep last position
                self._motion.clear()
                if t - self._t_seen <= self.hold_s:
                    return self.last
            return None
        self._seed = None
        ref = float(np.median(self._areas)) if len(self._areas) >= 5 else None
        partial = ref is not None and c.area < 0.7 * ref
        if ref is None or 0.6 * ref <= c.area <= 1.6 * ref:
            self._areas.append(c.area)
        if t - self._t_seen > self.hold_s:
            self._motion.clear()
        self._t_seen = t

        # Orient the PCA axis like last frame's tail -> head (the sign of a PCA
        # axis is arbitrary, so without this the head could flip at random).
        axis, end_pos, end_neg, bb = c.axis, c.end_pos, c.end_neg, c.backbone
        if self._dir is not None and axis @ self._dir < 0:
            axis, end_pos, end_neg, bb = -axis, end_neg, end_pos, bb[::-1]
        # Now "+ end = head" unless the evidence says otherwise:
        #  - the tether cable leaves from the TAIL (strong: 3 frames in a row flip it)
        #  - the snake moves head first          (weak: ~10 frames in a row flip it)
        self._motion.append(c.center)
        cable = None if partial else self._cable_side(c.body, end_pos, end_neg, D)
        self.tail_by_cable = cable is not None
        moving = None
        if len(self._motion) >= 5:
            v = self._motion[-1] - self._motion[0]
            if np.linalg.norm(v) > 0.015 * D:
                moving = "pos" if v @ axis > 0 else "neg"
        if self._dir is None:              # first sight: decide at once
            swap = cable == "pos" if cable else moving == "neg"
            self._swap = 0.0
        else:
            if cable == "pos" or (cable is None and moving == "neg"):
                self._swap += 1.0 if cable else 0.3
            elif cable == "neg" or moving == "pos":
                self._swap = 0.0
            swap = self._swap >= 3.0 - 1e-9
            if swap:
                self._swap = 0.0
        if swap:
            axis, end_pos, end_neg, bb = -axis, end_neg, end_pos, bb[::-1]
            self._motion.clear()
        head, tail = end_pos, end_neg
        d = head - tail
        n = np.linalg.norm(d)
        self._dir = d / n if n > 0 else axis
        if self._invert:                   # user override (key h)
            head, tail, bb, d = tail, head, bb[::-1], -d
        heading = float(np.degrees(np.arctan2(d[1], d[0])))
        length = c.length if len(bb) > 1 else float(n)
        self.last = SnakeState(c.center, head, tail, heading, length, bb, c.contour,
                               c.area, held=False, partial=partial)
        self.trail.append(c.center.copy())
        return self.last

    def _cable_side(self, body: np.ndarray, end_pos: np.ndarray, end_neg: np.ndarray,
                    D: float) -> str | None:
        """'pos' / 'neg' = which body end the cable leaves from; None if unclear."""
        if self.raw_mask is None:
            return None
        k = max(3, int(0.02 * D) | 1)
        outside = cv2.bitwise_and(self.raw_mask, cv2.bitwise_not(
            cv2.dilate(body, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))))
        r = int(0.08 * D)   # the wire right at the tail may be dark; green sheath starts a bit out
        counts = []
        for e in (end_pos, end_neg):
            ring = np.zeros_like(outside)
            cv2.circle(ring, tuple(int(v) for v in e), r, 255, -1)
            counts.append(int(cv2.countNonZero(cv2.bitwise_and(outside, ring))))
        hi, lo = max(counts), min(counts)
        if hi < 15 * (D / 800) ** 2 or hi < 2 * lo + 5:
            return None
        return "pos" if counts[0] > counts[1] else "neg"

    @staticmethod
    def _backbone(P: np.ndarray, center: np.ndarray, axis: np.ndarray, n: int = 12) -> np.ndarray:
        """Mid-line of the body: mean point of each slice across the PCA axis (neg -> pos)."""
        t = (P - center) @ axis
        edges = np.linspace(t.min(), t.max(), n + 1)
        out = []
        for a, b in zip(edges[:-1], edges[1:]):
            sel = (t >= a) & (t <= b)
            if sel.any():
                out.append(P[sel].mean(axis=0))
        return np.array(out)

    def flip_head(self) -> None:
        """Invert the head / tail decision by hand (if the cable rule gets it wrong)."""
        self._invert = not self._invert

    # ------------------------------------------------------------ drawing
    def draw(self, img: np.ndarray, state: SnakeState | None, to_real=None, unit: str = "px") -> None:
        if len(self.trail) > 1:
            cv2.polylines(img, [np.array(self.trail, np.int32).reshape(-1, 1, 2)],
                          False, (255, 128, 0), 1, cv2.LINE_AA)
        if state is None:
            cv2.putText(img, "snake: not found", (10, 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 0, 255), 2)
            return
        grey = (160, 160, 160)
        cv2.drawContours(img, [state.contour], -1, grey if state.held else (0, 255, 255), 1)
        cv2.polylines(img, [state.backbone.astype(np.int32).reshape(-1, 1, 2)],
                      False, grey if state.held else (255, 0, 255), 2, cv2.LINE_AA)
        c = tuple(state.center.astype(int))
        cv2.circle(img, c, 4, grey if state.held else (0, 0, 255), -1)
        cv2.arrowedLine(img, tuple(state.tail.astype(int)), tuple(state.head.astype(int)),
                        grey if state.held else (0, 0, 255), 2, cv2.LINE_AA, tipLength=0.15)
        cv2.circle(img, tuple(state.head.astype(int)), 5, grey if state.held else (0, 255, 0), -1)
        x, y = to_real(state.center) if to_real else state.center
        L = state.length_px * (to_real.scale if to_real else 1.0)
        hd = to_real.heading(state.heading_deg) if to_real else state.heading_deg
        u = f" {unit}" if unit else ""
        txt = f"snake ({x:.1f}, {y:.1f}){u}  heading {hd:+.0f} deg  len {L:.1f}"
        if state.held:
            txt += "  [hidden, last seen]"
        elif state.partial:
            txt += "  [partly hidden]"
        cv2.putText(img, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
        cv2.putText(img, txt, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)


class PxToReal:
    """Warped-image pixels -> arena coordinates.

    Arena frame: origin (0, 0) at the BOTTOM-LEFT corner of the outer tape,
    +x to the right, +y UP, top-right corner = (real_w, real_h).
    Without a real size the arena is measured in output pixels (still y up)."""

    def __init__(self, size_px: tuple[int, int], real: tuple[float, float] | None):
        W, H = size_px
        self.W, self.H = W, H
        rw, rh = real if real else (W - 1, H - 1)
        self.sx = rw / max(W - 1, 1)
        self.sy = rh / max(H - 1, 1)
        self.scale = (self.sx + self.sy) / 2

    def __call__(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float64)
        out = np.empty_like(p)
        out[..., 0] = p[..., 0] * self.sx
        out[..., 1] = (self.H - 1 - p[..., 1]) * self.sy
        return out

    def to_px(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        out = np.empty_like(q)
        out[..., 0] = q[..., 0] / self.sx
        out[..., 1] = self.H - 1 - q[..., 1] / self.sy
        return out

    @staticmethod
    def heading(deg_px: float) -> float:
        """Image heading (y down) -> arena heading (y up): 0 = +x, 90 = +y (up)."""
        d = -deg_px
        return (d + 180.0) % 360.0 - 180.0
