"""
Make files/wheel_new.stl from the Fusion model of the new wheel.

The wheel is drawn in Fusion (document "slitherbot_wheel_new", parameters wheel_od, wheel_w,
bore_d, recess_d, recess_depth):

    outer diameter 15 mm, width 5 mm (same as the original, so it rolls at the same height)
    bore           4 mm through          (original wheel.stl: 5.25 mm, sized for two MR52 bearings)
    recess         6 mm diameter, 2 mm deep, on one face, coaxial with the bore

Export its body from Fusion as files/wheel_new_fusion.stl (mm, axle = +z through the origin,
recess face at z = 0, other face at z = 5). This script moves it into the design frame of
wheel.stl, axle along z through (x, y) = (-138.8, -15.0), wheel z 14..19, where z = 19 is the
face against the rib tab. RECESS_FACE picks which face gets the recess. wheel_L is the mirror
image, so the recess is on the same side relative to the rib on both wheels.
"""
import os

import numpy as np
import trimesh

HERE = os.path.dirname(os.path.abspath(__file__))
FILES = os.path.join(HERE, "files")
SRC = os.path.join(FILES, "wheel_new_fusion.stl")

CENTER_XY = (-138.8, -15.0)
Z0, Z1 = 14.0, 19.0          # wheel faces in the design frame; Z1 touches the rib tab
RECESS_FACE = "inner"        # "inner" = z 14, away from the rib tab; "outer" = z 19, against the tab


def main():
    w = trimesh.load(SRC, force="mesh")
    lo, hi = w.bounds
    assert np.allclose(hi[:2] - lo[:2], 15.0, atol=0.05) and abs(hi[2] - lo[2] - 5.0) < 0.05, \
        f"unexpected Fusion export size {np.round(hi - lo, 3)} (expected mm, 15 x 15 x 5)"
    if RECESS_FACE == "outer":                                    # put the recess face on z = 19
        w.apply_transform(trimesh.transformations.reflection_matrix([0, 0, 2.5], [0, 0, 1]))
    w.apply_translation([CENTER_XY[0] - (lo[0] + hi[0]) / 2, CENTER_XY[1] - (lo[1] + hi[1]) / 2, Z0 - lo[2]])
    w.fix_normals()
    assert w.is_watertight
    out = os.path.join(FILES, "wheel_new.stl")
    w.export(out)
    print(f"wrote {out} from {os.path.basename(SRC)}: recess on the {RECESS_FACE} face, volume {w.volume:.0f} mm^3, "
          f"bounds {w.bounds.round(2).tolist()}")


if __name__ == "__main__":
    main()
