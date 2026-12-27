"""Track the snake robot in the flattened (top-down) arena image. vision.py makes that image.

The snake is found by colour (its green ribs), the ribs are joined into one
body, and anything thinner than the body (the green tether cable) is removed.
A centre line is traced along the body from tip to tip (it follows bends), and
the joint pivots are placed on it like in the simulation model
(hardware/description/snake_8.xml): J1 (joint j01_V, head end) ... J8 (j08_V,
next to the tail base), 4.875 cm apart; the green ribs reach 2.25 cm in front of
J1 and 0.5 cm behind J8. The points are placed so that the model's 8 ribs cover the
green stripes in the image, seen from where the camera hangs. When the stripes are
not clear, they are placed from the head tape or by fraction of the green length.
Points are where things appear in the flat image; ground() corrects for the
height of the body above the floor. Per frame it reports:
centroid, J1..J8, the head direction (head module, J1 -> head tip), the body
heading (tail tip -> head tip), the tips and the length. Positions are in arena units when the real
arena size is known (e.g. cm), otherwise in output-image pixels.

Head vs tail: a red tape on the head joint (J1) marks the HEAD; when it
is seen near one tip, that tip is the head (it beats the other cues). Otherwise:
the tether cable is attached to the TAIL. Each frame we look for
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

# Heights above the floor in cm, from the CAD (hardware/description/snake_8.xml).
RIB_TOP = 6.0
RIB_MIDDLE = 3.1
RIB_HALF_WIDTH = 2.46
RIB_AHEAD = 0.875        # the middle of a rib lies this far in front of its joint


@dataclass
class SnakeState:
    center: np.ndarray            # (x, y) pixels in the warped image
    head: np.ndarray              # (x, y) pixels
    tail: np.ndarray              # (x, y) pixels
    heading_deg: float            # IMAGE frame: tail -> head, 0 = +x (right), 90 = down
    length_px: float
    backbone: np.ndarray          # (N, 2) pixels, tail -> head, along the middle of the body
    contour: np.ndarray
    area_px: float
    points: np.ndarray            # (n_joints, 2) pixels: joint pivots, [0] = J1 (head end)
    head_dir_deg: float           # IMAGE frame: direction the head module points (J1 -> head tip)
    held: bool = False            # True = not seen this frame, last position kept
    partial: bool = False         # True = seen, but clearly smaller than usual (occluded)


class _Smoother:
    """Median of the last 3 frames (drops one-frame spikes), then a 1-euro filter
    (strong smoothing while still, little lag while moving). Values in cm."""

    def __init__(self, min_cutoff: float = 0.7, beta: float = 0.3, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self) -> None:
        self.buf: deque = deque(maxlen=3)
        self.x = self.dx = self.t = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def __call__(self, v: np.ndarray, t: float) -> np.ndarray:
        self.buf.append(v.copy())
        m = np.median(np.stack(self.buf), axis=0) if len(self.buf) == 3 else v
        if self.x is None or self.x.shape != m.shape:
            self.x, self.dx, self.t = m.copy(), np.zeros_like(m), t
            return m
        dt = max(t - self.t, 1e-3)
        self.t = t
        dx = (m - self.x) / dt
        self.dx += self._alpha(self.d_cutoff, dt) * (dx - self.dx)
        speed = float(np.sqrt(np.mean(self.dx ** 2)))        # cm/s, per value
        self.x += self._alpha(self.min_cutoff + self.beta * speed, dt) * (m - self.x)
        return self.x.copy()


@dataclass
class _Cand:
    center: np.ndarray
    area: float
    contour: np.ndarray           # full-image coordinates
    body: np.ndarray              # mask of this blob, cropped to its box
    off: np.ndarray               # (x, y) of the crop in the full image
    path: np.ndarray | None = None  # middle line of the body (set for the chosen blob)
    length: float = 0.0

    def full_body(self, shape) -> np.ndarray:
        m = np.zeros(shape[:2], np.uint8)
        x, y = self.off
        m[y:y + self.body.shape[0], x:x + self.body.shape[1]] = self.body
        return m


@dataclass
class SnakeTracker:
    # HSV range of the snake's green ribs (OpenCV: H 0-179).
    hsv_lo: tuple = (38, 60, 30)
    hsv_hi: tuple = (100, 255, 255)  # Innomaker shows the ribs at H ~80-97
    trail_len: int = 300
    trail: deque = field(default_factory=lambda: deque(maxlen=300))
    # Robustness (people walking in the arena, hands, cables):
    hold_s: float = 2.0           # keep the last position this long when the snake is not seen
    max_speed: float = 0.12       # snake speed limit, arena long sides per second (~20 cm/s)
    min_elong: float = 2.5        # body length / width; people and shoes are stubbier
    near_cm: float = 2.5          # dark pixels this close to green count as body (servos)
    # Head direction: the head block (black servo + wires) sticks out beyond the
    # last green rib, past near_cm, so it is not in the body mask. Its direction
    # is J1 -> centroid of the dark / body pixels within head_reach_cm ahead of J1.
    head_reach_cm: float = 7.0
    min_green: float = 0.25       # share of a candidate that must be green
    max_len: float = 1.8          # x model length: the cable bundle next to the tail can merge in
    smooth: bool = True           # filter the output over time (see _Smoother)
    _sm: _Smoother = field(default_factory=_Smoother)
    # Black tape lines of the arena, (2, 2) pixel arrays [[x1, y1], [x2, y2]]
    # (set by vision.py from the calibration). Dark pixels on them never count.
    tape_segments: list = field(default_factory=list)
    tape_cm: float = 3.0          # width blanked along each line (tape + blur)
    # Joint layout of snake_8 (cm): pivots joint_pitch apart; the green ribs reach
    # green_front in front of J1 and green_back behind the last joint.
    n_joints: int = 8
    joint_pitch: float = 4.875
    green_front: float = 2.25
    green_back: float = 0.5
    cm_per_px: float | None = None   # set by the caller (arena scale): joints then sit
                                     # exactly joint_pitch apart along the body
    # Pixels of the arena's long side, set by the caller when the picture also shows floor
    # around the arena. The sizes below were tuned on a picture that was the arena, 800 px
    # wide, and must not grow with a wider picture. None = the picture is the arena.
    arena_px: float | None = None
    # Camera position (x, y in pixels of the flat image, height in cm), set by
    # vision.py. The flat image is only true to scale on the floor: what is higher
    # appears farther from the camera. None = ignore that.
    camera: tuple | None = None
    min_ribs: float = 0.15        # how clearly the 8 ribs must stand out to place the joints by them
    _motion: deque = field(default_factory=lambda: deque(maxlen=10))
    _invert: bool = False         # user override (key h)
    _nat: tuple | None = None     # (head, tail) of the last frame, before the h override
    _swap: float = 0.0            # evidence that head and tail must be swapped
    _areas: deque = field(default_factory=lambda: deque(maxlen=60))
    _t_seen: float = -1e9
    _seed: np.ndarray | None = None  # where the user clicked the snake (key k)
    tail_by_cable: bool = False   # cable was seen at one end this frame
    # Head marker (red tape on the head joint). Red wraps around hue 0/179, so
    # two ranges. Key y re-learns it from a click if the light changes.
    marker_ranges: list = field(default_factory=lambda: [
        ((0, 75, 140), (10, 255, 255)),      # measured in 18 recordings, 2026-12-17 and -25:
        ((164, 75, 140), (179, 255, 255)),   # H -14..11, S 77-174, V 151-252 (5-95 %)
    ])
    marker_max_cm2: float = 7.0   # the tape is ~2 cm2 (up to 5 blurred); hands are larger
    head_by_marker: bool = False  # the marker decided the head this frame
    marker_px: np.ndarray | None = None  # where it was seen (for drawing)
    _hsv: np.ndarray | None = None
    _dark: np.ndarray | None = None       # dark pixels (tape removed), for the head block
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

    def set_marker_from_patch(self, warped: np.ndarray, x: int, y: int, r: int = 4) -> None:
        """Re-learn the head marker's colour from a patch the user clicked on (key y)."""
        hsv = cv2.cvtColor(warped, cv2.COLOR_BGR2HSV)
        p = hsv[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1].reshape(-1, 3).astype(float)
        h, sat = np.median(p[:, 0]), np.median(p[:, 1])
        v_lo = max(60.0, np.percentile(p[:, 2], 10) * 0.85)
        if sat >= 60:                        # a real colour: use hue (red wraps around 0/179)
            s_lo = max(40, np.percentile(p[:, 1], 10) * 0.6)
            hue = p[:, 0]
            if np.mean((hue < 20) | (hue > 160)) > 0.5:   # red: take the median on a circle
                h = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(hue * 2)))))) / 2 % 180
            lo_h, hi_h = h - 12, h + 12
            if lo_h < 0 or hi_h > 179:
                self.marker_ranges = [((0, s_lo, v_lo), (hi_h % 180 if hi_h > 179 else hi_h, 255, 255)),
                                      ((lo_h % 180 if lo_h < 0 else lo_h, s_lo, v_lo), (179, 255, 255))]
            else:
                self.marker_ranges = [((lo_h, s_lo, v_lo), (hi_h, 255, 255))]
        else:                                # washed out: use brightness
            self.marker_ranges = [((0, 0, v_lo), (179, min(255, np.percentile(p[:, 1], 90) + 40), 255))]
        print("Head marker set: " + ", ".join(
            f"H {lo[0]:.0f}-{hi[0]:.0f} S {lo[1]:.0f}-{hi[1]:.0f} V>={lo[2]:.0f}" for lo, hi in self.marker_ranges))
        self._nat, self._swap = None, 0.0    # decide the head afresh

    def _marker_side(self, head: np.ndarray, tail: np.ndarray, D: float) -> str | None:
        """'pos' = the head marker is at `head`, 'neg' = at `tail`, None if not seen."""
        m = self._marker_mask()
        if m is None:
            return None
        r = int(0.04 * D)                    # tape is on J1, ~2 cm in from the head tip
        counts, where = [], []
        for e in (head, tail):
            ring = np.zeros_like(m)
            cv2.circle(ring, tuple(int(v) for v in e), r, 255, -1)
            hit = cv2.bitwise_and(m, ring)
            counts.append(int(cv2.countNonZero(hit)))
            ys, xs = np.nonzero(hit)
            where.append(np.array([xs.mean(), ys.mean()]) if len(xs) else None)
        hi, lo = max(counts), min(counts)
        least = 8 * (D / 800) ** 2
        k = 0 if counts[0] > counts[1] else 1
        if self._nat is not None and counts[0] >= least and hi < 6 * lo:
            k = 0       # the head still has its tape: red at the tail is a hand or a wire
        elif hi < least or hi < 2 * lo + 3:
            self.marker_px = None
            return None
        self.marker_px = where[k]
        return "pos" if k == 0 else "neg"

    def _head_block_dir(self, pts: np.ndarray) -> np.ndarray | None:
        """J1 -> centroid of the head block (dark or body pixels within
        head_reach_cm of J1 and > 0.5 cm ahead of it along J2 -> J1), or None."""
        if self._dark is None or self.debug_mask is None or not self.cm_per_px or len(pts) < 2:
            return None
        j1, j2 = pts[0], pts[1]
        fwd = j1 - j2
        if np.linalg.norm(fwd) < 1e-6:
            return None
        fwd = fwd / np.linalg.norm(fwd)
        r = self.head_reach_cm / self.cm_per_px
        h, w = self._dark.shape
        x0, y0 = max(0, int(j1[0] - r)), max(0, int(j1[1] - r))
        x1, y1 = min(w, int(j1[0] + r) + 1), min(h, int(j1[1] + r) + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        win = self._dark[y0:y1, x0:x1] | self.debug_mask[y0:y1, x0:x1]
        ys, xs = np.nonzero(win)
        rel = np.stack([xs + x0, ys + y0], axis=1).astype(float) - j1
        cm = self.cm_per_px
        sel = (np.hypot(rel[:, 0], rel[:, 1]) * cm < self.head_reach_cm) & (rel @ fwd * cm > 0.5)
        if sel.sum() * cm * cm < 1.0:      # under 1 cm^2: nothing there
            return None
        return rel[sel].mean(axis=0)

    def reset(self, seed=None) -> None:
        """Forget the track (e.g. after the arena corners changed)."""
        self.last, self._nat, self._swap = None, None, 0.0
        self._areas.clear()
        self._motion.clear()
        self.trail.clear()
        self._sm.reset()
        self._t_seen = -1e9
        self._seed = None if seed is None else np.array(seed, np.float64)

    # ------------------------------------------------------------ segmentation
    def segment(self, warped: np.ndarray) -> np.ndarray:
        h, w = warped.shape[:2]
        scale = (self.arena_px or max(h, w)) / 800.0   # tuned on an 800 px wide arena image
        hsv = cv2.cvtColor(cv2.GaussianBlur(warped, (3, 3), 0), cv2.COLOR_BGR2HSV)
        self._hsv = hsv
        green = cv2.inRange(hsv, np.array(self.hsv_lo, np.uint8), np.array(self.hsv_hi, np.uint8))
        self.raw_mask = green.copy()       # still contains the thin cable
        # Only the ribs are green; the servos between them are dark. When the
        # snake bends, the ribs on the outside spread apart, so dark pixels
        # right next to green count as body too (the tape lines are excluded).
        r = max(3, int(round(self.near_cm / self.cm_per_px)) if self.cm_per_px else int(11 * scale))
        near = cv2.dilate(green, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)))
        # Servos have V < 60, the shadow beside the snake 80-105 on a floor of 175.
        dark_v = min(110.0, 0.45 * float(np.median(hsv[..., 2])))
        dark = cv2.inRange(hsv, (0, 0, 0), (179, 255, int(dark_v)))
        tape = self._tape_mask((h, w))
        if tape is not None:               # the black tape lines are not snake
            dark &= ~tape
        self._dark = dark.copy()
        # Keep only dark patches that lie mostly next to green (servos, the
        # gaps between ribs); a person, a laptop or a shadow is mostly far from
        # green and is dropped as a whole.
        n, lab = cv2.connectedComponents(dark, connectivity=8)
        if n > 1:
            tot = np.bincount(lab.ravel(), minlength=n)
            close_ = np.bincount(lab[near > 0], minlength=n)
            keep = (close_ >= 0.6 * np.maximum(tot, 1)).astype(np.uint8) * 255
            keep[0] = 0
            dark = keep[lab]
        mask = green | (dark & near)
        # Join the ribs across the gaps between them...
        kc = max(3, int(round(9 * scale)) | 1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kc, kc)))
        # ...then drop anything thinner than the body (the tether cable).
        ko = max(3, int(round(7 * scale)) | 1)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ko, ko)))
        self.debug_mask = mask
        return mask

    def green_share(self, c: _Cand) -> float:
        x, y = c.off
        h, w = c.body.shape
        g = self.raw_mask[y:y + h, x:x + w]
        n = cv2.countNonZero(c.body)
        return cv2.countNonZero(cv2.bitwise_and(g, c.body)) / n if n else 0.0

    def _tape_mask(self, shape) -> np.ndarray | None:
        if not self.tape_segments:
            return None
        key = (shape, self.cm_per_px, tuple(np.asarray(g, float).round(1).tobytes() for g in self.tape_segments))
        if getattr(self, "_tape_key", None) != key:
            m = np.zeros(shape, np.uint8)
            t = max(3, int(round(self.tape_cm / self.cm_per_px)) if self.cm_per_px else 15)
            for g in self.tape_segments:
                a, b = np.asarray(g, float)
                cv2.line(m, tuple(int(round(v)) for v in a), tuple(int(round(v)) for v in b), 255, t)
            self._tape_key, self._tape = key, m
        return self._tape

    # ------------------------------------------------------------ candidates
    def _candidates(self, mask: np.ndarray) -> list[_Cand]:
        h, w = mask.shape[:2]
        D = self.arena_px or max(h, w)
        mk = self._marker_mask()
        mk_min = 6 * (D / 800) ** 2
        # Pieces whose GREEN reaches the very edge of the picture come in from
        # outside the arena (the tether cable has green wires); the snake never
        # does. (Its mask can touch the edge through dark pixels - the border tape,
        # a shadow - when it runs along the wall, so only green counts.) Remove them
        # BEFORE grouping: otherwise the grouping bridges the snake's tail to them
        # through bits of its cable and the snake is lost with them. A piece
        # carrying the red head tape stays (the cable is trimmed off it below).
        mask = self._drop_edge_pieces(mask, mk, mk_min)
        # Group pieces that lie close together (ribs split by shadows) into one body.
        kg = max(5, int(round(17 * D / 800.0)) | 1)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kg, kg))
        grouped = cv2.dilate(mask, ker)
        contours, _ = cv2.findContours(grouped, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        min_area = 300 * (D / 800.0) ** 2   # of the grown blob
        cands = [c for c in contours if cv2.contourArea(c) >= min_area]
        out = []
        for c in cands:
            # Work inside the blob's box only (much faster than the full image).
            x, y, cw, ch = cv2.boundingRect(c)
            x0, y0 = max(0, x - kg), max(0, y - kg)
            x1, y1 = min(w, x + cw + kg), min(h, y + ch + kg)
            group = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.drawContours(group, [c], -1, 255, -1, offset=(-x0, -y0))
            blob = cv2.bitwise_and(mask[y0:y1, x0:x1], group)   # real body pixels only
            ys, xs = np.nonzero(blob)
            if len(xs) < 20:
                continue
            body = cv2.morphologyEx(blob, cv2.MORPH_CLOSE, ker)
            if mk is not None and self.cm_per_px:
                body, blob = self._trim_from_marker(body, blob, mk[y0:y1, x0:x1], mk_min)
                ys, xs = np.nonzero(blob)
                if len(xs) < 20:
                    continue
            cnt = max(cv2.findContours(body, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE,
                                       offset=(x0, y0))[0], key=cv2.contourArea)
            center = np.array([xs.mean() + x0, ys.mean() + y0])
            out.append(_Cand(center, float(len(xs)), cnt, body, np.array([x0, y0])))
        return out

    def _drop_edge_pieces(self, mask: np.ndarray, mk: np.ndarray | None,
                          mk_min: float, e: int = 3) -> np.ndarray:
        """mask without the connected pieces that have green within e px of the
        picture edge, except a piece holding >= mk_min red head-tape pixels or
        3 of the snake's joints of a moment ago.
        Flood fills from the edge seeds only, so it stays cheap."""
        if self.raw_mask is None:
            return mask
        h, w = mask.shape[:2]
        g, m = self.raw_mask, mask
        strips = [(slice(0, e + 1), slice(None)), (slice(h - e - 1, h), slice(None)),
                  (slice(None), slice(0, e + 1)), (slice(None), slice(w - e - 1, w))]
        seeds = []
        for sy, sx in strips:
            ys, xs = np.nonzero((g[sy, sx] > 0) & (m[sy, sx] > 0))
            seeds += list(zip(xs + (sx.start or 0), ys + (sy.start or 0)))
        if not seeds:
            return mask
        # The tape itself is not green: look for it right next to the piece.
        mpts = cv2.findNonZero(cv2.dilate(mk, np.ones((9, 9), np.uint8))) if mk is not None else None
        mpts = mpts.reshape(-1, 2) if mpts is not None else np.zeros((0, 2), int)
        seen = np.zeros((0, 2), int)
        if self.last is not None and not self.last.held:
            seen = np.clip(np.rint(self.last.points).astype(int), 0, [w - 1, h - 1])
        out = mask.copy()
        for x, y in seeds:
            if out[y, x] != 255:
                continue                              # already handled with its piece
            cv2.floodFill(out, None, (int(x), int(y)), 128, flags=8)
            keep = (np.count_nonzero(out[mpts[:, 1], mpts[:, 0]] == 128) >= 4 * mk_min
                    or np.count_nonzero(out[seen[:, 1], seen[:, 0]] == 128) >= 3)
            cv2.floodFill(out, None, (int(x), int(y)), 254 if keep else 0, flags=8)
        out[out == 254] = 255
        return out

    def _trim_from_marker(self, body: np.ndarray, blob: np.ndarray, mk: np.ndarray,
                          mk_min: float) -> tuple[np.ndarray, np.ndarray]:
        """Cut off what lies farther from the red head tape (on J1), walking inside
        the body, than the snake reaches (J1 -> tail tip + 3 cm): the tether cable
        grouped onto the tail. Unchanged if the tape is not on this body."""
        hit = cv2.bitwise_and(mk, cv2.dilate(body, np.ones((5, 5), np.uint8)))
        mys, mxs = np.nonzero(hit)
        if len(mxs) < mk_min:
            return body, blob
        reach = (self.joint_pitch * (self.n_joints - 1) + self.green_back + 3.0) / self.cm_per_px
        bys, bxs = np.nonzero(body)
        mx, my = mxs.mean(), mys.mean()
        if ((bxs - mx) ** 2 + (bys - my) ** 2).max() <= reach ** 2:
            return body, blob                         # all within reach even in a straight line
        s = 3                                         # 1/3 size: plenty for a length cut
        sh, sw = (body.shape[0] + s - 1) // s, (body.shape[1] + s - 1) // s
        # any coverage counts: plain subsampling would cut the thin links between ribs
        small = (cv2.resize(body, (sw, sh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8)
        bys, bxs = np.nonzero(small)
        if not len(bxs):
            return body, blob
        k = int(np.argmin((bxs - mx / s) ** 2 + (bys - my / s) ** 2))
        dist = self._geodesic(small, (int(bys[k]), int(bxs[k])))
        keep = ((dist >= 0) & (dist * s <= reach)).astype(np.uint8) * 255
        if cv2.countNonZero(keep) >= cv2.countNonZero(small):
            return body, blob                         # nothing beyond the tail: no cable
        keep = cv2.resize(keep, (body.shape[1], body.shape[0]), interpolation=cv2.INTER_NEAREST)
        return cv2.bitwise_and(body, keep), cv2.bitwise_and(blob, keep)

    @staticmethod
    def _geodesic(mask: np.ndarray, src: tuple[int, int]) -> np.ndarray:
        """Steps from src to every pixel of mask, moving only inside it (-1 = unreached).
        Alternating 4- and 8-neighbour steps make the distance close to Euclidean."""
        m = mask.astype(np.uint16)
        seen = np.zeros(mask.shape, np.uint16)
        seen[src] = 1
        acc = seen.copy()              # how many rounds each pixel has been reached for
        kers = (cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3)), np.ones((3, 3), np.uint8))
        n_prev, k, idle = 1, 0, 0
        while True:
            seen = cv2.bitwise_and(cv2.dilate(seen, kers[(k + 1) % 2]), m)
            n = cv2.countNonZero(seen)
            # A 4-neighbour round cannot cross a diagonal-only link; stop only
            # after two rounds in a row add nothing.
            idle = idle + 1 if n == n_prev else 0
            if idle >= 2:
                break
            n_prev, k = n, k + 1
            acc = cv2.add(acc, seen)
        dist = (k + 1 - acc.astype(np.int32))  # reached at round k+1-acc
        dist[acc == 0] = -1
        return dist

    @classmethod
    def _centerline(cls, body: np.ndarray, step: int = 2) -> np.ndarray | None:
        """Line along the middle of the body from one tip to the other, following
        its bends (an S-shaped snake too). The tips are the two pixels farthest
        apart when walking inside the body; walking from one tip, all pixels the
        same number of steps away form a cross-section of the body, and the
        middle of each cross-section is a point of the line. Done at 1/step size."""
        ys, xs = np.nonzero(body)
        if len(xs) < 10:
            return None
        x0, y0 = xs.min(), ys.min()
        crop = body[y0:ys.max() + 1, x0:xs.max() + 1]
        sw, sh = max(1, crop.shape[1] // step), max(1, crop.shape[0] // step)
        small = (cv2.resize(crop, (sw, sh), interpolation=cv2.INTER_AREA) > 64).astype(np.uint8)
        if small.sum() < 5:
            return None
        sx, sy = crop.shape[1] / sw, crop.shape[0] / sh
        small = cv2.copyMakeBorder(small, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)  # needs background
        dt = cv2.distanceTransform(small, cv2.DIST_L2, 3)
        d0 = cls._geodesic(small, np.unravel_index(np.argmax(dt), dt.shape))
        a = np.unravel_index(np.argmax(d0), d0.shape)                 # one tip
        da = cls._geodesic(small, a)
        ry, rx = np.nonzero(da >= 0)
        lv = da[ry, rx]
        n = lv.max() + 1
        cnt = np.bincount(lv, minlength=n)
        good = cnt > 0
        c = cnt[good]
        px = np.bincount(lv, rx, n)[good] / c
        py = np.bincount(lv, ry, n)[good] / c
        sp = np.column_stack([px, py])
        # The farthest pixels are CORNERS of the end ribs, so the first cross-
        # sections sit to one side. Drop the narrow end-cap sections at both ends,
        # then run straight out along the line until leaving the body: the tips
        # end up in the middle of each end.
        # Sections grown from the start corner run slanted for about one body
        # width, so skip that much there; at the far end only the narrow cap.
        med = float(np.median(c))
        i0 = max(int(np.argmax(c >= 0.5 * med)), int(np.ceil(2 * dt.max())))
        i1 = len(c) - int(np.argmax(c[::-1] >= 0.5 * med))
        if i1 - i0 >= 4:
            sp = sp[i0:i1]
            back = min(len(sp) - 1, max(2, int(2 * dt.max())))
            half = max(1.0, float(dt.max()))
            # Tips only on body-thick parts: a bit of thin cable left on the end
            # must not stretch the body.
            k = max(3, int(dt.max()) | 1)
            thick = cv2.morphologyEx(small, cv2.MORPH_OPEN,
                                     cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
            if not thick.any():
                thick = small
            sp = np.vstack([cls._run_out(thick, sp[0], sp[0] - sp[back], half), sp,
                            cls._run_out(thick, sp[-1], sp[-1] - sp[-1 - back], half)])
        sp = sp - 1.0                                           # undo the 1 px border
        pts = np.column_stack([(sp[:, 0] + 0.5) * sx - 0.5 + x0, (sp[:, 1] + 0.5) * sy - 0.5 + y0])
        return cls._smooth(pts, win=max(5.0, 2.5 * float(dt.max()) * (sx + sy) / 2))

    @staticmethod
    def _run_out(mask: np.ndarray, p: np.ndarray, d: np.ndarray, half: float) -> np.ndarray:
        """Tip of the body beyond p in direction d (x, y): the farthest body pixel
        along d within a band `half` wide either side of the line, placed on the
        line. A band, not a single ray, so a thin or slightly bent end still counts."""
        n = np.linalg.norm(d)
        if n < 1e-9:
            return p.copy()
        d = d / n
        ys, xs = np.nonzero(mask)
        rel = np.column_stack([xs, ys]).astype(np.float64) - p
        along = rel @ d
        side = np.abs(rel @ np.array([-d[1], d[0]]))
        sel = (along > 0) & (side <= half)
        return p + (along[sel].max() if sel.any() else 0.0) * d

    @staticmethod
    def _smooth(pts: np.ndarray, win: float) -> np.ndarray:
        """Resample to 1 px spacing and average over about `win` px, twice. Without
        this the line zig-zags between the ribs and its length comes out ~5 % long.
        The ends are padded by point reflection, so they stay put and a straight
        line stays straight."""
        seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        if len(pts) < 3 or s[-1] < 3:
            return pts
        q = np.linspace(0, s[-1], max(3, int(s[-1]) + 1))
        p = np.column_stack([np.interp(q, s, pts[:, 0]), np.interp(q, s, pts[:, 1])])
        k = int(win) | 1
        k = min(k, (len(p) - 1) // 2 * 2 - 1) if len(p) > 3 else 1
        if k < 3:
            return p
        h = k // 2
        for _ in range(2):
            pad = np.vstack([2 * p[0] - p[h:0:-1], p, 2 * p[-1] - p[-2:-h - 2:-1]])
            p = np.column_stack([np.convolve(pad[:, i], np.ones(k) / k, "valid") for i in (0, 1)])
        return p

    def joint_fractions(self) -> np.ndarray:
        """Where J1..Jn lie along the green body, as fractions of its length from the head tip."""
        total = self.green_front + self.joint_pitch * (self.n_joints - 1) + self.green_back
        return (self.green_front + self.joint_pitch * np.arange(self.n_joints)) / total

    def _joint_positions(self, length_px: float) -> np.ndarray:
        """Fractions of the path (from the head tip) where the joints are.

        With a known scale the joints are joint_pitch apart, and whatever the
        measured green length differs from the model (blur makes the blob a bit
        bigger) is shared equally by both ends. Without a scale, or when the
        length is far off (snake partly hidden), they are placed by proportion."""
        span = self.joint_pitch * (self.n_joints - 1)
        model = self.green_front + span + self.green_back
        if self.cm_per_px and length_px > 0:
            L = length_px * self.cm_per_px
            over = L - model
            if -6.0 <= over <= 12.0:
                # Blur widens both ends alike (<= ~1 cm); anything longer than
                # that is cable caught at the tail, so it must not move the joints.
                front = float(np.clip(over / 2, -3.0, 1.0))
                return (self.green_front + front + self.joint_pitch * np.arange(self.n_joints)) / L
        return self.joint_fractions()

    @staticmethod
    def _from_anchor(path: np.ndarray, anchor: np.ndarray, pitch_px: float, n: int) -> np.ndarray:
        """n points along path (head -> tail) pitch_px apart, the first at the path
        point nearest to `anchor` (or at the anchor itself if it lies beyond the
        head tip). Past the tail tip the line is continued straight."""
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        s0 = float(s[int(np.argmin(np.linalg.norm(path - anchor, axis=1)))])
        if s0 <= 0 and np.linalg.norm(anchor - path[0]) > 1.0:   # tape in front of the green
            # Keep J1 on the body axis: only how far forward the tape is counts
            # (its bright spot may sit to one side of the joint).
            k = min(len(path) - 1, max(2, len(path) // 8))
            t = path[0] - path[k]
            t = t / max(np.linalg.norm(t), 1e-9)
            ahead = float((anchor - path[0]) @ t)
            if ahead > 1.0:
                anchor = path[0] + ahead * t
                path = np.vstack([anchor, path])
                s = np.concatenate([[0.0], s + ahead])
        q = s0 + pitch_px * np.arange(n) if s0 > 0 else pitch_px * np.arange(n)
        out = np.column_stack([np.interp(q, s, path[:, 0]), np.interp(q, s, path[:, 1])])
        over = q > s[-1]
        if over.any() and len(path) > 1:   # continue straight beyond the tail tip
            back = max(0, len(path) - 1 - max(2, len(path) // 8))
            t = path[-1] - path[back]
            t = t / max(np.linalg.norm(t), 1e-9)
            out[over] = path[-1] + (q[over] - s[-1])[:, None] * t
        return out

    def raised(self, height: float) -> float:
        """How much farther from the camera something this high (cm) appears."""
        return self.camera[2] / (self.camera[2] - height) if self.camera else 1.0

    def ground(self, p: np.ndarray) -> np.ndarray:
        """Where points on the body's middle line, as seen in the image, really are."""
        if not self.camera:
            return p
        foot = np.array(self.camera[:2])
        return foot + (p - foot) / self.raised(RIB_MIDDLE)

    def _from_ribs(self, path: np.ndarray, anchor: np.ndarray | None) -> np.ndarray | None:
        """The joints, placed so that the 8 equally spaced ribs of the model cover the
        green stripes, or None when the stripes are not clear. path runs head -> tail.
        anchor: the head tape, which settles doubts about which stripe is the first;
        without it, J1 of the last frame does."""
        px = 1.0 / self.cm_per_px
        pitch = self.joint_pitch * px * self.raised(RIB_MIDDLE)
        ahead = RIB_AHEAD * px * self.raised(RIB_MIDDLE)
        # The line, extended straight at both ends, one point per pixel. Where the
        # body leaves the picture, by up to half a snake.
        k = min(len(path) - 1, max(2, int(pitch / 2)))
        h, w_ = self.raw_mask.shape
        out = []
        for tip, inner in ((path[0], path[k]), (path[-1], path[-1 - k])):
            d = (tip - inner) / max(np.linalg.norm(tip - inner), 1e-9)
            leaves = np.any(tip + 0.5 * pitch * d < 0) or np.any(tip + 0.5 * pitch * d > [w_ - 1, h - 1])
            out.append(tip + np.arange(1, int((5 if leaves else 1.5) * pitch))[:, None] * d)
        line = np.vstack([out[0][::-1], path, out[1]])
        s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
        q = np.arange(0.0, s[-1])
        line = np.column_stack([np.interp(q, s, line[:, i]) for i in (0, 1)])
        w = max(2, int(pitch / 4))
        t = line[np.minimum(np.arange(len(q)) + w, len(q) - 1)] - line[np.maximum(np.arange(len(q)) - w, 0)]
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9)
        normal = np.column_stack([-t[:, 1], t[:, 0]])
        # What a rib at each point would show the camera: its top and the side
        # facing the camera, as (sideways, height) in cm.
        middle = self.ground(line)
        side = np.ones(len(q))
        if self.camera:
            side = np.sign(((np.array(self.camera[:2]) - middle) * normal).sum(axis=1))
        across = np.linspace(-RIB_HALF_WIDTH, RIB_HALF_WIDTH, 9)
        shown = [(a, RIB_TOP) for a in across]
        if self.camera:
            shown += [(RIB_HALF_WIDTH, z) for z in np.linspace(1.0, RIB_TOP - 1.0, 5)]
        green, seen = np.zeros(len(q)), np.zeros(len(q))
        for a, z in shown:
            p = middle + (side * a * px)[:, None] * normal
            if self.camera:
                p = np.array(self.camera[:2]) + (p - self.camera[:2]) * self.raised(z)
            p = np.rint(p).astype(int)
            inside = (p[:, 0] >= 0) & (p[:, 0] < w_) & (p[:, 1] >= 0) & (p[:, 1] < h)
            green[inside] += self.raw_mask[p[inside, 1], p[inside, 0]] > 0
            seen += inside
        green = np.convolve(green / len(shown), np.ones(5) / 5, "same")
        seen = (seen > len(shown) / 2).astype(float)      # not outside the picture
        # Try every position of J1: green at the ribs, not in the gaps around them.
        j1 = np.arange(ahead + pitch / 2, len(q) - 1 - pitch * (self.n_joints - 0.5))
        if not len(j1):
            return None

        def at(i):
            i = np.rint(j1[:, None] - ahead + pitch * i).astype(int)
            n = seen[i].sum(axis=1)
            return (green[i] * seen[i]).sum(axis=1) / np.maximum(n, 1), n

        (ribs, n_ribs), (gaps, _) = at(np.arange(self.n_joints)), at(np.arange(self.n_joints + 1) - 0.5)
        score = np.where(n_ribs >= self.n_joints / 2, ribs - gaps, -1.0)
        guess = score
        if anchor is not None:
            if self.camera:     # the tape is on top of the rib, the line runs through its middle
                foot = np.array(self.camera[:2])
                anchor = foot + (anchor - foot) * self.raised(RIB_MIDDLE) / self.raised(RIB_TOP)
            near = float(np.argmin(np.linalg.norm(line - anchor, axis=1))) + ahead
        elif self.last is not None and not self.last.held:
            near = float(np.argmin(np.linalg.norm(line - self.last.points[0], axis=1)))
        else:
            near = None
        if near is not None:
            guess = score - 0.3 * ((j1 - near) / pitch) ** 2
        best = int(np.argmax(guess))
        if score[best] < self.min_ribs:
            return None
        q_j = j1[best] + pitch * np.arange(self.n_joints)
        return np.column_stack([np.interp(q_j, q, line[:, i]) for i in (0, 1)])

    @staticmethod
    def _along(path: np.ndarray, frac: np.ndarray) -> np.ndarray:
        """Points at the given fractions of the path length (0 = path[0])."""
        seg = np.linalg.norm(np.diff(path, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(seg)])
        if s[-1] <= 0:
            return np.repeat(path[:1], len(frac), 0)
        q = np.asarray(frac) * s[-1]
        return np.column_stack([np.interp(q, s, path[:, 0]), np.interp(q, s, path[:, 1])])

    @staticmethod
    def _elongation(c: _Cand) -> float:
        """Length / width; uses the outline so a curved body still counts as long."""
        a = max(cv2.contourArea(c.contour), 1.0)
        half_perim = cv2.arcLength(c.contour, True) / 2
        return half_perim * half_perim / a

    def model_length(self) -> float:
        """Green length of the snake in the model (cm)."""
        return self.green_front + self.joint_pitch * (self.n_joints - 1) + self.green_back

    def _trace(self, c: _Cand) -> None:
        if c.path is None:
            path = self._centerline(c.body)
            c.path = path + c.off if path is not None else np.array([c.center, c.center])
            c.length = float(np.sum(np.linalg.norm(np.diff(c.path, axis=0), axis=1)))

    def _length_cm(self, c: _Cand) -> float | None:
        if not self.cm_per_px:
            return None
        self._trace(c)
        return c.length * self.cm_per_px

    def _marker_mask(self) -> np.ndarray | None:
        if self._hsv is None:
            return None
        key = (id(self._hsv), str(self.marker_ranges))   # once per frame (and range)
        if getattr(self, "_mk_key", None) == key:
            return self._mk
        m = np.zeros(self._hsv.shape[:2], np.uint8)
        for lo, hi in self.marker_ranges:
            m |= cv2.inRange(self._hsv, np.array(lo, np.uint8), np.array(hi, np.uint8))
        if self.cm_per_px:                 # skin has nearly the same colour, but is larger
            _, lab, stats, _ = cv2.connectedComponentsWithStats(m)
            for i in np.nonzero(stats[1:, cv2.CC_STAT_AREA] * self.cm_per_px ** 2 > self.marker_max_cm2)[0] + 1:
                x, y, w, h = stats[i, :4]
                m[y:y + h, x:x + w][lab[y:y + h, x:x + w] == i] = 0
        self._mk_key, self._mk = key, m
        return m

    def _has_marker(self, c: _Cand, mk: np.ndarray, D: float) -> bool:
        """Red head tape on or right next to this candidate."""
        pad = max(2, int(0.02 * D))
        x, y = c.off
        h, w = c.body.shape
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(mk.shape[1], x + w + pad), min(mk.shape[0], y + h + pad)
        body = np.zeros((y1 - y0, x1 - x0), np.uint8)
        body[y - y0:y - y0 + h, x - x0:x - x0 + w] = c.body
        body = cv2.dilate(body, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1)))
        return cv2.countNonZero(cv2.bitwise_and(mk[y0:y1, x0:x1], body)) >= 6 * (D / 800) ** 2

    def _select(self, cands: list[_Cand], t: float, D: float) -> _Cand | None:
        ref = float(np.median(self._areas)) if len(self._areas) >= 5 else None
        ok = []
        for c in cands:
            if self._elongation(c) < self.min_elong:
                continue
            L = self._length_cm(c)
            if L is not None:
                # Known scale: the snake is ~37 cm of green (shorter if partly
                # hidden) and 2-5 cm wide (counting the gaps between ribs);
                # a laptop or a heap of cable is wider.
                if not (0.4 * self.model_length() <= L <= self.max_len * self.model_length()):
                    continue
                width = c.area * self.cm_per_px ** 2 / max(L, 1e-6)
                if not (1.5 <= width <= 9.0):
                    continue
            elif ref is not None and not (0.35 * ref <= c.area <= 2.5 * ref):
                continue
            # Ribs are about half of the snake; a green cable lying along dark
            # tape, a laptop or a shoe is mostly dark.
            if self.green_share(c) < self.min_green:
                continue
            ok.append(c)
        if not ok:
            return None
        # The red head tape is the surest sign of the snake: when a candidate has
        # it, only candidates with it count (a cable piece or a shadow has none).
        mk = self._marker_mask()
        if mk is not None:
            red = [c for c in ok if self._has_marker(c, mk, D)]
            if red:
                if self.last is not None:
                    return min(red, key=lambda c: np.linalg.norm(c.center - self.last.center))
                return max(red, key=lambda c: c.length)
        def size_err(c):
            L = self._length_cm(c)
            if L is not None:
                return abs(np.log(L / self.model_length()))
            r = ref or (self.last.area_px if self.last is not None else None)
            return abs(np.log(c.area / r)) if r else -np.log(c.area)
        def full(c):                 # a whole snake, not a piece of one
            L = self._length_cm(c)
            return L is not None and 0.8 * self.model_length() <= L <= self.max_len * self.model_length()
        recent = self.last is not None and t - self._t_seen <= self.hold_s
        if recent:
            # The snake is slow: it cannot have jumped far since it was last seen.
            reach = 0.08 * D + self.max_speed * D * (t - self._t_seen)
            near = [c for c in ok if np.linalg.norm(c.center - self.last.center) <= reach]
            pick = min(near, key=lambda c: np.linalg.norm(c.center - self.last.center)) \
                if near else None
            if pick is not None and (full(pick) or not self.cm_per_px):
                return pick
            # Nothing whole near the last position, but a whole snake elsewhere:
            # the track was on something else (or the snake was carried) - switch.
            # Not to something less green than the piece near the track, though:
            # that is the snake cut short by a hand, and a heap of cable elsewhere
            # (green wires on dark ones) passing for a whole snake.
            whole = [c for c in ok if full(c)]
            if pick is not None:
                g = self.green_share(pick)
                whole = [c for c in whole if self.green_share(c) >= g]
            if whole:
                return min(whole, key=size_err)
            return pick
        if self.cm_per_px:           # starting a new track: only a (nearly) whole snake
            ok = [c for c in ok if self._length_cm(c) >= 0.7 * self.model_length()]
            if not ok:
                return None
        if self._seed is not None:   # the user just clicked on it
            return min(ok, key=lambda c: np.linalg.norm(c.center - self._seed))
        if self.last is not None:    # re-acquire: right size, near where it was lost
            return min(ok, key=lambda c: size_err(c)
                       + np.linalg.norm(c.center - self.last.center) / (0.25 * D))
        return min(ok, key=size_err)

    # ------------------------------------------------------------ tracking
    def update(self, warped: np.ndarray, t: float | None = None) -> SnakeState | None:
        t = time.perf_counter() if t is None else t
        h, w = warped.shape[:2]
        D = self.arena_px or max(h, w)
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
        self._trace(c)
        ref = float(np.median(self._areas)) if len(self._areas) >= 5 else None
        L = self._length_cm(c)
        if L is not None:            # known scale: compare with the model length
            partial = L < 0.85 * self.model_length()
        else:
            partial = ref is not None and c.area < 0.7 * ref
        if not partial and (ref is None or 0.6 * ref <= c.area <= 1.6 * ref):
            self._areas.append(c.area)
        if t - self._t_seen > self.hold_s:
            self._motion.clear()
        self._t_seen = t

        # Which tip is the head? Keep last frame's choice: the tip nearer to the
        # previous head is the head again. It only changes on evidence:
        #  - the tether cable leaves from the TAIL (strong: 3 frames in a row flip it)
        #  - the snake moves head first          (weak: ~10 frames in a row flip it)
        head, tail, path = c.path[0], c.path[-1], c.path       # path runs head -> tail
        if self._nat is not None:
            ph, pt = self._nat
            keep = np.linalg.norm(head - ph) + np.linalg.norm(tail - pt)
            swap_ = np.linalg.norm(tail - ph) + np.linalg.norm(head - pt)
            if swap_ < keep:
                head, tail, path = tail, head, path[::-1]
        self._motion.append(c.center)
        marker = self._marker_side(head, tail, D)                         # head tape: best evidence
        self.head_by_marker = marker is not None
        cable = None if marker else self._cable_side(c.full_body(mask.shape), head, tail, D)
        self.tail_by_cable = cable is not None
        moving = None
        if len(self._motion) >= 5:
            v = self._motion[-1] - self._motion[0]
            if np.linalg.norm(v) > 0.015 * D:
                moving = "pos" if v @ (head - tail) > 0 else "neg"
        if self._nat is None:              # first sight: decide at once
            swap = marker == "neg" if marker else (cable == "pos" if cable else moving == "neg")
            self._swap = 0.0
        elif marker:                       # marker at the tail end: swap after 6 frames (a hand can look like it)
            self._swap = self._swap + 0.5 if marker == "neg" else 0.0
            swap = self._swap >= 3.0 - 1e-9
            if swap:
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
            head, tail, path = tail, head, path[::-1]
            self._motion.clear()
            self._sm.reset()
        self._nat = (head.copy(), tail.copy())
        if self._invert:                   # user override (key h)
            head, tail, path = tail, head, path[::-1]
        d = head - tail
        heading = float(np.degrees(np.arctan2(d[1], d[0])))
        mk = self.marker_px if self.head_by_marker else None
        if mk is not None and np.linalg.norm(mk - head) >= np.linalg.norm(mk - tail):
            mk = None
        pts = self._from_ribs(path, mk) if self.cm_per_px else None
        if pts is None and mk is not None and self.cm_per_px:
            # The tape sits ON the head joint: J1 = tape, the rest every joint_pitch.
            pts = self._from_anchor(path, mk, self.joint_pitch / self.cm_per_px, self.n_joints)
        elif pts is None:
            pts = self._along(path, self._joint_positions(c.length))  # J1 (head end) .. J8
        hd = path[0] - pts[0]                                    # head module: J1 -> head tip
        if len(pts) > 1:
            back = pts[0] - pts[1]
            short = np.linalg.norm(hd) < 0.3 * self.joint_pitch / (self.cm_per_px or 1e9)
            if short or hd @ back <= 0:    # no green in front of J1: use J2 -> J1
                hd = back
        hb = self._head_block_dir(pts)
        if hb is not None:
            hd = hb
        if np.linalg.norm(hd) < 1e-6:
            hd = d
        center = c.center
        if self.smooth:
            k = self.cm_per_px or 213.0 / D            # filter in cm
            u = hd / max(np.linalg.norm(hd), 1e-9) * 5.0  # head direction as a 5 cm vector
            if (self.last is not None and not self.last.held
                    and np.linalg.norm(pts[0] - self.last.points[0]) * k > 15.0):
                self._sm.reset()                        # re-acquired elsewhere: start over
            v = self._sm(np.concatenate([center * k, head * k, tail * k, pts.ravel() * k, u]), t)
            center, head, tail = v[0:2] / k, v[2:4] / k, v[4:6] / k
            pts, hd = v[6:-2].reshape(-1, 2) / k, v[-2:]
            d = head - tail
            heading = float(np.degrees(np.arctan2(d[1], d[0])))
        head_dir = float(np.degrees(np.arctan2(hd[1], hd[0])))
        self.last = SnakeState(center, head, tail, heading, c.length, path[::-1], c.contour,
                               c.area, pts, head_dir, held=False, partial=partial)
        self.trail.append(center.copy())
        return self.last

    def _cable_side(self, body: np.ndarray, end_pos: np.ndarray, end_neg: np.ndarray,
                    D: float) -> str | None:
        """'pos' = the cable leaves from end_pos, 'neg' = from end_neg, None if unclear."""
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

    def flip_head(self) -> None:
        """Invert the head / tail decision by hand (if the cable rule gets it wrong)."""
        self._invert = not self._invert
        self._sm.reset()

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
        if self.head_by_marker and self.marker_px is not None and not state.held:
            cv2.circle(img, tuple(self.marker_px.astype(int)), 9, (255, 255, 255), 2, cv2.LINE_AA)
        D = max(img.shape[:2])
        for i, p in enumerate(state.points):               # joints, 1 = J1 (head end)
            q = tuple(p.astype(int))
            cv2.circle(img, q, 4, grey if state.held else (0, 140, 255), -1)
            cv2.putText(img, str(i + 1), (q[0] + 5, q[1] - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4 * D / 800, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, str(i + 1), (q[0] + 5, q[1] - 5), cv2.FONT_HERSHEY_SIMPLEX,
                        0.4 * D / 800, (255, 255, 255), 1, cv2.LINE_AA)
        a = np.radians(state.head_dir_deg)                 # head direction arrow
        tip = state.points[0] + 0.06 * D * np.array([np.cos(a), np.sin(a)])
        cv2.arrowedLine(img, tuple(state.points[0].astype(int)), tuple(tip.astype(int)),
                        grey if state.held else (0, 255, 0), 2, cv2.LINE_AA, tipLength=0.3)
        x, y = to_real(self.ground(state.center)) if to_real else state.center
        L = state.length_px * (to_real.scale if to_real else 1.0)
        hd = to_real.heading(state.heading_deg) if to_real else state.heading_deg
        u = f" {unit}" if unit else ""
        hdir = to_real.heading(state.head_dir_deg) if to_real else state.head_dir_deg
        txt = f"snake ({x:.1f}, {y:.1f}){u}  head dir {hdir:+.0f} deg  body {hd:+.0f} deg  len {L:.1f}"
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
    Without a real size the arena is measured in output pixels (still y up).
    margin: the image shows this much floor around the arena, in arena units."""

    def __init__(self, size_px: tuple[int, int], real: tuple[float, float] | None, margin: float = 0.):
        W, H = size_px
        self.W, self.H = W, H
        self.margin = margin
        rw, rh = real if real else (W - 1, H - 1)
        self.sx = (rw + 2 * margin) / max(W - 1, 1)
        self.sy = (rh + 2 * margin) / max(H - 1, 1)
        self.scale = (self.sx + self.sy) / 2

    def __call__(self, p: np.ndarray) -> np.ndarray:
        p = np.asarray(p, dtype=np.float64)
        out = np.empty_like(p)
        out[..., 0] = p[..., 0] * self.sx - self.margin
        out[..., 1] = (self.H - 1 - p[..., 1]) * self.sy - self.margin
        return out

    def to_px(self, q) -> np.ndarray:
        q = np.asarray(q, dtype=np.float64)
        out = np.empty_like(q)
        out[..., 0] = (q[..., 0] + self.margin) / self.sx
        out[..., 1] = self.H - 1 - (q[..., 1] + self.margin) / self.sy
        return out

    @staticmethod
    def heading(deg_px: float) -> float:
        """Image heading (y down) -> arena heading (y up): 0 = +x, 90 = +y (up)."""
        d = -deg_px
        return (d + 180.0) % 360.0 - 180.0
