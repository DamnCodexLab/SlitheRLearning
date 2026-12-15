"""Draw a map on top of a MuJoCo scene."""
import mujoco
import numpy as np


def draw_map(scene, arena):
    """arena provides low, high, lines, width, goal and radius in metres."""
    def add(kind, size, pos, color):
        geom = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(geom, kind, np.array(size, float), np.array(pos, float),
                            np.eye(3).ravel(), np.array(color, np.float32))
        scene.ngeom += 1
        return geom

    add(mujoco.mjtGeom.mjGEOM_CYLINDER, [arena.radius, 0.001, 0],
        [*arena.goal, 0.001], [0, 1, 0, 0.7])
    center = (arena.low + arena.high) / 2
    half = (arena.high - arena.low) / 2
    for x, y in (arena.low, arena.high):
        add(mujoco.mjtGeom.mjGEOM_BOX, [0.003, half[1], 0.001],
            [x, center[1], 0.001], [0.3, 0.3, 0.3, 1])
        add(mujoco.mjtGeom.mjGEOM_BOX, [half[0], 0.003, 0.001],
            [center[0], y, 0.001], [0.3, 0.3, 0.3, 1])
    for a, b in arena.lines:
        kind = mujoco.mjtGeom.mjGEOM_CAPSULE
        geom = add(kind, [1, 1, 1], [0, 0, 0], [0, 0, 0, 1])
        mujoco.mjv_connector(geom, kind, arena.width / 2, np.r_[a, 0.], np.r_[b, 0.])
