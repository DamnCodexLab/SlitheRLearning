from heapq import heappop, heappush

import numpy as np

from .config import ARENA_SIZE, BODY_RADIUS, GOAL_RADIUS, LINE_WIDTH, LINES


class Arena:
    """Tape lines, goal, collisions and the route between them."""

    def __init__(self, lines=LINES):
        self.lines = np.array(lines, float).reshape(-1, 2, 2)  # none on the open floor
        self.width = LINE_WIDTH
        self.radius = GOAL_RADIUS
        self.goal = np.zeros(2)
        self.low = np.array([0., 0.])
        self.high = np.array(ARENA_SIZE)
        self.body_radius = BODY_RADIUS
        self.start = self.lines[:, 0]
        self.delta = self.lines[:, 1] - self.start
        self.projection = self.delta / (self.delta ** 2).sum(axis=1, keepdims=True)
        self._lo_x, self._lo_y = float(self.low[0]), float(self.low[1])
        self._hi_x, self._hi_y = float(self.high[0]), float(self.high[1])
        self._segments = tuple(
            (float(sx), float(sy), float(dx), float(dy), float(px), float(py),
             float(min(sx, ex)), float(max(sx, ex)), float(min(sy, ey)), float(max(sy, ey)))
            for (sx, sy), (ex, ey), (dx, dy), (px, py)
            in zip(self.start, self.lines[:, 1], self.delta, self.projection)
        )

        self.grid_step = 0.02
        self.axes = [np.linspace(lo + self.body_radius, hi - self.body_radius,
                                 int(np.ceil((hi - lo) / self.grid_step)) + 1)
                     for lo, hi in zip(self.low, self.high)]
        self.grid = np.stack(np.meshgrid(*self.axes, indexing='ij'), axis=-1)
        mask = self._line_mask(self.grid.reshape(-1, 2), self.body_radius + self.grid_step)
        self.blocked = mask.reshape(self.grid.shape[:2])
        self._routes = {}

    def _line_mask(self, points, radius):
        # Closest point on each finite segment, including the two rounded ends.
        offset = points[:, None, :] - self.start
        t = np.clip((offset * self.projection).sum(axis=-1), 0, 1)
        diff = offset - t[..., None] * self.delta
        return np.any((diff ** 2).sum(axis=-1) <= (radius + self.width / 2)**2, axis=1)

    def _hits_segment(self, pts, p_xmin, p_xmax, p_ymin, p_ymax, radius):
        limit = radius + self.width / 2
        r2 = limit * limit
        for sx, sy, dx, dy, px, py, s_xmin, s_xmax, s_ymin, s_ymax in self._segments:
            if (p_xmax < s_xmin - limit or p_xmin > s_xmax + limit
                    or p_ymax < s_ymin - limit or p_ymin > s_ymax + limit):
                continue
            for x, y in pts:
                ox = x - sx
                oy = y - sy
                t = ox * px + oy * py
                if t <= 0.:
                    rx, ry = ox, oy
                elif t >= 1.:
                    rx, ry = ox - dx, oy - dy
                else:
                    rx, ry = ox - t * dx, oy - t * dy
                if rx * rx + ry * ry <= r2:
                    return True
        return False

    def touches_line(self, points, radius):
        pts = points.tolist()
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        return self._hits_segment(pts, min(xs), max(xs), min(ys), max(ys), radius)

    def failure_masks(self, positions):
        """One boundary and tape result per physics frame and world."""
        r = self.body_radius
        outside = ((positions < self.low + r) | (positions > self.high - r)).any(axis=(-1, -2))
        tape = self._line_mask(positions.reshape(-1, 2), r).reshape(positions.shape[:-1])
        return outside, tape.any(axis=-1)

    def failure(self, positions, margin=0.):
        # Conservative disks cover each rib, wheel pair and coupler in each module.
        radius = self.body_radius + margin
        lo_x, lo_y = self._lo_x + radius, self._lo_y + radius
        hi_x, hi_y = self._hi_x - radius, self._hi_y - radius
        pts = positions.tolist()
        p_xmin = p_xmax = pts[0][0]
        p_ymin = p_ymax = pts[0][1]
        for x, y in pts:
            if x < lo_x or x > hi_x or y < lo_y or y > hi_y:
                return 'out_of_bounds'
            if x < p_xmin:
                p_xmin = x
            elif x > p_xmax:
                p_xmax = x
            if y < p_ymin:
                p_ymin = y
            elif y > p_ymax:
                p_ymax = y
        if self._hits_segment(pts, p_xmin, p_xmax, p_ymin, p_ymax, radius):
            return 'collision'
        return None

    def valid_goal(self, goal):
        return (np.all(goal >= self.low + self.radius)
                and np.all(goal <= self.high - self.radius)
                and not self.touches_line(goal[None], self.radius))

    def _cell(self, point):
        return tuple(np.argmin(abs(axis - x)) for axis, x in zip(self.axes, point))

    def nearest(self, point):
        """Metres from the point to where the snake's centre would end the episode, the border or
        the edge of a tape, whichever is closer, and the unit vector towards it."""
        x, y = float(point[0]), float(point[1])
        best, bx, by = x - self._lo_x, -1., 0.
        for gap, ux, uy in ((self._hi_x - x, 1., 0.), (y - self._lo_y, 0., -1.), (self._hi_y - y, 0., 1.)):
            if gap < best:
                best, bx, by = gap, ux, uy
        for sx, sy, dx, dy, px, py, *_ in self._segments:
            ox, oy = x - sx, y - sy
            t = min(max(ox * px + oy * py, 0.), 1.)
            rx, ry = t * dx - ox, t * dy - oy
            far = (rx * rx + ry * ry) ** 0.5
            if far - self.width / 2 < best and far > 0.:
                best, bx, by = far - self.width / 2, rx / far, ry / far
        return best, (bx, by)

    def connected(self, head, goal):
        if not len(self.lines):
            return True
        end = self._cell(goal)
        if self.blocked[end]:
            return False
        return bool(np.isfinite(self._distances(end)[self._cell(head)]))

    def _distances(self, end):
        # Shortest way from the goal to every cell, once per goal cell, reused across resets.
        # Steps go to the eight neighbours, so a slanted way is at most 8 % too long
        # (41 % with four). A diagonal step may not cut the corner of a blocked cell.
        if end in self._routes:
            return self._routes[end]
        metres = np.full(self.blocked.shape, np.inf)
        metres[end] = 0
        queue = [(0., end)]
        nx, ny = metres.shape
        dx, dy = (axis[1] - axis[0] for axis in self.axes)  # a little under grid_step
        moves = [(di, dj, float(np.hypot(di * dx, dj * dy)))
                 for di in (-1, 0, 1) for dj in (-1, 0, 1) if di or dj]
        blocked = self.blocked.tolist()
        while queue:
            far, (i, j) = heappop(queue)
            if far > metres[i, j]:
                continue
            for di, dj, length in moves:
                x, y = i + di, j + dj
                if not (0 <= x < nx and 0 <= y < ny) or blocked[x][y]:
                    continue
                if di and dj and (blocked[x][j] or blocked[i][y]):
                    continue
                new = far + length
                if new < metres[x, y]:
                    metres[x, y] = new
                    heappush(queue, (new, (x, y)))
        self._routes[end] = metres
        return self._routes[end]

    def route_distance(self, point):
        """Metres from the point to the goal around the tape: the field the reward reads."""
        if not len(self.lines):
            return float(np.hypot(*(self.goal - point)))  # nothing to go around
        distances = self._distances(self._cell(self.goal))
        # Project onto reachable cells even when the point enters the safety margin.
        offsets = np.abs(self.grid - point)
        local = np.maximum(offsets[..., 0], offsets[..., 1])
        local[~np.isfinite(distances)] = np.inf
        i, j = np.unravel_index(local.argmin(), local.shape)
        nearby = np.s_[max(i-1, 0):i+2, max(j-1, 0):j+2]
        delta = self.grid[nearby] - point
        return float(np.min(distances[nearby] + np.linalg.norm(delta, axis=-1)))
