from collections import deque

import numpy as np


class Arena:
    def __init__(self, obstacle_lines, line_width=0.02, goal_radius=0.05):
        self.lines = np.asarray(obstacle_lines, float).reshape(-1, 2, 2)
        self.width = line_width
        self.radius = goal_radius
        self.goal = np.zeros(2)
        self.low = np.array([0., 0.])
        self.high = np.array([1.75, 1.50])
        self.body_radius = 0.034
        self.start = self.lines[:, 0]
        self.delta = self.lines[:, 1] - self.start
        lengths_sq = (self.delta ** 2).sum(axis=1)
        if np.any(lengths_sq == 0):
            raise ValueError('Tape lines must have distinct endpoints')
        self.projection = self.delta / lengths_sq[:, None]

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

    def failure(self, positions, margin=0.):
        # Conservative disks cover each rib, wheel pair and coupler in each module.
        radius = self.body_radius + margin
        if np.any((positions < self.low + radius) | (positions > self.high - radius)):
            return 'out_of_bounds'
        if len(self.lines) and self.touches_line(positions, radius):
            return 'collision'
        return None

    def valid_goal(self, goal):
        return (np.all(goal >= self.low + self.radius)
                and np.all(goal <= self.high - self.radius)
                and not self.touches_line(goal[None], self.radius))

    def _cell(self, point):
        return tuple(np.argmin(abs(axis - x)) for axis, x in zip(self.axes, point))

    def connected(self, head, goal):
        if not len(self.lines):
            return True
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
        if not len(self.lines):
            return float(np.linalg.norm(head - self.goal))
        end = self._cell(self.goal)
        if self.blocked[end]:
            raise ValueError('Goal outside navigable grid')
        distances = self._distances(end)
        # Project onto reachable cells even when the head enters the safety margin.
        offsets = np.abs(self.grid - head)
        local = np.maximum(offsets[..., 0], offsets[..., 1])
        local[~np.isfinite(distances)] = np.inf
        i, j = np.unravel_index(local.argmin(), local.shape)
        nearby = np.s_[max(i-1, 0):i+2, max(j-1, 0):j+2]
        delta = self.grid[nearby] - head
        return float(np.min(distances[nearby] + np.linalg.norm(delta, axis=-1)))

    def reward(self, route_distance, elapsed, reason, progress):
        # A 2 m decay length keeps a gradient along the roughly 5 m full route. Cap the cost at 18 over 60 seconds.
        # Physical arrival takes precedence over grid rounding.
        gap = 0. if reason == 'success' else max(0., route_distance - self.radius)
        distance_reward = 0.30 * elapsed * np.expm1(-gap / 2.0)
        # Each metre gained along the route earns 10, so speed pays off every step.
        bonus = {'success': 100., 'collision': -50., 'out_of_bounds': -50., 'timeout': -30.}
        return float(distance_reward) + 10. * progress + bonus.get(reason, 0.)

    def draw(self, scene):
        import mujoco

        def add(kind, size, pos, color):
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, kind, np.array(size, float), np.array(pos, float),
                               np.eye(3).ravel(), np.array(color, np.float32))
            scene.ngeom += 1
            return geom

        add(mujoco.mjtGeom.mjGEOM_CYLINDER, [self.radius, 0.001, 0],
            [*self.goal, 0.001], [0, 1, 0, 0.7])
        center = (self.low + self.high) / 2
        half = (self.high - self.low) / 2
        for x, y in (self.low, self.high):
            add(mujoco.mjtGeom.mjGEOM_BOX, [0.003, half[1], 0.001],
                [x, center[1], 0.001], [0.3, 0.3, 0.3, 1])
            add(mujoco.mjtGeom.mjGEOM_BOX, [half[0], 0.003, 0.001],
                [center[0], y, 0.001], [0.3, 0.3, 0.3, 1])
        for a, b in self.lines:
            kind = mujoco.mjtGeom.mjGEOM_CAPSULE
            geom = add(kind, [1, 1, 1], [0, 0, 0], [0, 0, 0, 1])
            mujoco.mjv_connector(geom, kind, self.width / 2, np.r_[a, 0.], np.r_[b, 0.])
