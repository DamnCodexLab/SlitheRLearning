from collections import deque

import numpy as np

from .config import ARENA_SIZE, BODY_RADIUS, GOAL_RADIUS, LINE_WIDTH, LINES


class Arena:
    """Tape lines, goal, collisions and the route between them."""

    def __init__(self, lines=LINES):
        self.lines = np.array(lines, float)
        self.width = LINE_WIDTH
        self.radius = GOAL_RADIUS
        self.goal = np.zeros(2)
        self.low = np.array([0., 0.])
        self.high = np.array(ARENA_SIZE)
        self.body_radius = BODY_RADIUS
        self.start = self.lines[:, 0]
        self.delta = self.lines[:, 1] - self.start
        self.projection = self.delta / (self.delta ** 2).sum(axis=1, keepdims=True)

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

    def touches_line(self, points, radius):
        return bool(self._line_mask(points, radius).any())

    def failure_masks(self, positions):
        """One boundary and tape result per physics frame and world."""
        r = self.body_radius
        outside = ((positions < self.low + r) | (positions > self.high - r)).any(axis=(-1, -2))
        tape = self._line_mask(positions.reshape(-1, 2), r).reshape(positions.shape[:-1])
        return outside, tape.any(axis=-1)

    def failure(self, positions, margin=0.):
        # Conservative disks cover each rib, wheel pair and coupler in each module.
        radius = self.body_radius + margin
        if np.any((positions < self.low + radius) | (positions > self.high - radius)):
            return 'out_of_bounds'
        if self.touches_line(positions, radius):
            return 'collision'
        return None

    def valid_goal(self, goal):
        return (np.all(goal >= self.low + self.radius)
                and np.all(goal <= self.high - self.radius)
                and not self.touches_line(goal[None], self.radius))

    def _cell(self, point):
        return tuple(np.argmin(abs(axis - x)) for axis, x in zip(self.axes, point))

    def connected(self, head, goal):
        end = self._cell(goal)
        if self.blocked[end]:
            return False
        return bool(np.isfinite(self._distances(end)[self._cell(head)]))

    def _distances(self, end):
        # Flood from the goal once per grid cell, reusing the map across resets.
        if end in self._routes:
            return self._routes[end]
        hops = np.full(self.blocked.shape, np.inf)
        hops[end] = 0
        queue = deque([end])
        nx, ny = hops.shape
        while queue:
            i, j = queue.popleft()
            for x, y in ((i-1, j), (i+1, j), (i, j-1), (i, j+1)):
                if (0 <= x < nx and 0 <= y < ny and not self.blocked[x, y]
                        and hops[x, y] == np.inf):
                    hops[x, y] = hops[i, j] + 1
                    queue.append((x, y))
        self._routes[end] = hops * self.grid_step
        return self._routes[end]

    def route_distance(self, head):
        distances = self._distances(self._cell(self.goal))
        # Project onto reachable cells even when the head enters the safety margin.
        offsets = np.abs(self.grid - head)
        local = np.maximum(offsets[..., 0], offsets[..., 1])
        local[~np.isfinite(distances)] = np.inf
        i, j = np.unravel_index(local.argmin(), local.shape)
        nearby = np.s_[max(i-1, 0):i+2, max(j-1, 0):j+2]
        delta = self.grid[nearby] - head
        return float(np.min(distances[nearby] + np.linalg.norm(delta, axis=-1)))
