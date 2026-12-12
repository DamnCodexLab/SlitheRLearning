import mujoco
import numpy as np


class Arena:
    def __init__(self, obstacle_lines, line_width=0.02, goal_radius=0.15):
        self.lines = np.asarray(obstacle_lines, float).reshape(-1, 2, 2)
        self.width = line_width
        self.radius = goal_radius
        self.goal = np.zeros(2)
        self.low = np.array([-0.6, -1.3])
        self.high = np.array([2., 1.3])
        self.start = self.lines[:, 0]
        self.delta = self.lines[:, 1] - self.start
        lengths_sq = (self.delta ** 2).sum(axis=1)
        if np.any(lengths_sq == 0):
            raise ValueError('Tape lines must have distinct endpoints')
        self.projection = self.delta / lengths_sq[:, None]

    def touches_line(self, points, radius):
        # Closest point on each finite segment, including the two rounded ends.
        offset = points[:, None, :] - self.start
        t = np.clip((offset * self.projection).sum(axis=-1), 0, 1)
        diff = offset - t[..., None] * self.delta
        return bool(np.any((diff ** 2).sum(axis=-1) <= (radius + self.width / 2)**2))

    def failure(self, positions):
        # Conservative disks cover each rib, wheel pair and coupler in snake_10.
        radius = 0.034
        if np.any((positions < self.low + radius) | (positions > self.high - radius)):
            return 'out_of_bounds'
        if len(self.lines) and self.touches_line(positions, radius):
            return 'collision'
        return None

    def sample_goal(self, rng):
        for _ in range(100):
            goal = rng.uniform([1.1, -0.9], [1.8, 0.9])
            if not self.touches_line(goal[None], self.radius):
                return goal
        raise ValueError('No clear goal sampled. Specify options={"goal": (x, y)}.')

    def draw(self, scene):
        def add(kind, size, pos, color):
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(geom, kind, np.array(size, float), np.array(pos, float),
                               np.eye(3).ravel(), np.array(color, np.float32))
            scene.ngeom += 1
            return geom

        add(mujoco.mjtGeom.mjGEOM_CYLINDER, [self.radius, 0.001, 0],
            [*self.goal, 0.001], [0, 1, 0, 0.7])
        for a, b in self.lines:
            kind = mujoco.mjtGeom.mjGEOM_CAPSULE
            geom = add(kind, [1, 1, 1], [0, 0, 0], [1, 0, 0, 1])
            mujoco.mjv_connector(geom, kind, self.width / 2, np.r_[a, 0.], np.r_[b, 0.])
