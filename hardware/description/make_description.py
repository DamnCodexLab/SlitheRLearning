"""Generate URDF and MuJoCo models from the current CAD exports."""

import argparse
from pathlib import Path

import numpy as np
import trimesh
from trimesh.transformations import euler_from_matrix, quaternion_from_matrix, rotation_matrix


PWD = Path(__file__).resolve().parent
MECHANICAL = PWD.parent / "mechanical"
MESHES = PWD / "meshes"
PARTS = ("rib", "coupler", "wheel")
MM = 0.001

EXTRA_G_PER_SECTION = 5.0   # shared power/ground wires, screws and tape
SIGNAL_G_PER_SECTION = 2.0  # one signal wire spanning one section

# Fusion coordinates in mm. Model coordinates point forward, left and up.
RIB_PIVOT = (5.2, 0, 0)
COUPLER_PIN = (53.95, 0, 0)
COUPLER_MOUNT_END = 35.65
WHEEL_CENTER_XY = (-138.8, -15.0)
WHEEL_TAB_INNER_FACE = 19.0
WHEEL_AXLE_HEIGHT = -15.0
CAD_TO_MODEL = rotation_matrix(np.pi / 2, (1, 0, 0))

PLA_DENSITY = 1240.0
MASS_OVERRIDE_KG = {}  # measured masses by part name
# The weighed 8-module snake with its on-board wires, without the tether. Printed
# parts and wiring are estimates, so they are scaled together to match it.
WEIGHED = (8, 0.212)  # modules, kg
SERVO_MASS = 0.0134
SERVO_SIZE = np.array((22.8, 12.2, 22.7)) * MM
SERVO_CENTER = np.array((-5.0, 0, 11.35)) * MM
JOINT_LIMIT = np.radians(55.0)  # carried over from the previous design
SERVO_EFFORT = 0.176
SERVO_VELOCITY = 10.5
SERVO_KP = 2.0
# Back-EMF: at full torque the motor turns no faster than SERVO_VELOCITY.
SERVO_DAMPING = SERVO_EFFORT / SERVO_VELOCITY
SERVO_ARMATURE = 2e-4
SERVO_FRICTION = 0.005
WHEEL_DAMPING = 1e-5
# Coulomb friction (N m) of a wheel on its bare M2 axle. The straight snake started
# rolling forward at 40 gw: 0.392 N x 7.5 mm wheel radius / 16 wheels.
WHEEL_FRICTION = 1.84e-4


def T(xyz):
    """xyz = [dx, dy, dz]
    return:
    T = [[1, 0, 0, dx],
         [0, 1, 0, dy],
         [0, 0, 1, dz],
         [0, 0, 0,  1]]
    """
    transform = np.eye(4)
    transform[:3, 3] = xyz
    return transform


def load_meshes():
    meshes = {name: trimesh.load(MECHANICAL / f"{name}.stl", force="mesh") for name in PARTS}
    for name, pivot in (("rib", RIB_PIVOT), ("coupler", COUPLER_PIN)):
        meshes[name].apply_translation(-np.asarray(pivot))
        meshes[name].apply_transform(CAD_TO_MODEL)
    wheel = meshes["wheel"]
    wheel.apply_translation(-np.array((*WHEEL_CENTER_XY, wheel.bounds[:, 2].mean())))
    for name, mesh in meshes.items():
        mesh.apply_scale(MM)
        if not np.isfinite(mesh.volume) or mesh.volume <= 0:
            raise ValueError(f"{name}.stl must have a positive volume")
    return meshes


class Link:
    def __init__(self, name):
        self.name = name
        self.visuals, self.boxes, self.cylinders = [], [], []
        self.masses = []

    def add_part(self, name, mesh, pose, scale):
        self.visuals.append((name, pose))
        mass = MASS_OVERRIDE_KG.get(name, PLA_DENSITY * mesh.volume * scale)
        rotation = pose[:3, :3]
        center = rotation @ mesh.center_mass + pose[:3, 3]
        inertia = rotation @ mesh.moment_inertia @ rotation.T * (mass / mesh.volume)
        self.masses.append((mass, center, inertia))

    def inertial(self):
        total = sum(mass for mass, _, _ in self.masses)
        center = sum(mass * com for mass, com, _ in self.masses) / total
        inertia = np.zeros((3, 3))
        for mass, com, local_inertia in self.masses:
            offset = com - center
            inertia += local_inertia + mass * (np.dot(offset, offset) * np.eye(3) - np.outer(offset, offset))
        return total, center, inertia


class Joint:
    def __init__(self, name, kind, parent, child, xyz, axis):
        self.name, self.kind, self.parent, self.child = name, kind, parent, child
        self.xyz, self.axis = xyz, axis


def build(count, meshes, scale):
    """scale multiplies the estimated masses: printed parts without an override and wiring."""
    links, joints = {}, []
    pitch = (COUPLER_PIN[0] - RIB_PIVOT[0]) * MM
    wheel = meshes["wheel"]
    radius = np.linalg.norm(wheel.vertices[:, :2], axis=1).max()
    width = wheel.extents[2]
    axle_height = WHEEL_AXLE_HEIGHT * MM
    axle_side = WHEEL_TAB_INNER_FACE * MM - width / 2
    root_height = radius - axle_height

    rib_min, rib_max = meshes["rib"].bounds
    mount_min, mount_max = meshes["coupler"].bounds.copy()
    # The pivot end fits inside the rib. Use a collision box for the mounting block.
    mount_max[0] = (COUPLER_MOUNT_END - COUPLER_PIN[0]) * MM
    servo_inertia = SERVO_MASS / 12 * np.diag(np.sum(SERVO_SIZE**2) - SERVO_SIZE**2)

    for i in range(count + 1):
        name = f"m{i:02d}" if i else "base"
        link = links[name] = Link(name)
        section_number = count + 1 - i  # number from the head rib toward the tail
        if i:
            link.add_part("rib", meshes["rib"], np.eye(4), scale)
            link.boxes.append((T((rib_min + rib_max) / 2), rib_max - rib_min))
            # Lump wiring and small hardware at the rib's centre of mass.
            extra_mass = (EXTRA_G_PER_SECTION + section_number * SIGNAL_G_PER_SECTION) / 1000 * scale
            link.masses.append((extra_mass, meshes["rib"].center_mass, np.zeros((3, 3))))
        if i < count:
            mount = np.array((pitch if i else 0, 0, 0))
            link.add_part("coupler", meshes["coupler"], T(mount), scale)
            link.boxes.append((T(mount + (mount_min + mount_max) / 2), mount_max - mount_min))
            link.masses.append((SERVO_MASS, mount + SERVO_CENTER, servo_inertia))
        if i == 0:
            continue

        parent = "base" if i == 1 else f"m{i - 1:02d}"
        joints.append(Joint(f"j{section_number:02d}_V", "revolute", parent, name,
                            (0 if i == 1 else pitch, 0, 0), (0, 0, 1)))
        for side, sign in (("L", 1), ("R", -1)):
            wheel_name = f"{name}_wheel_{side}"
            wheel_link = links[wheel_name] = Link(wheel_name)
            pose = rotation_matrix(-sign * np.pi / 2, (1, 0, 0))
            wheel_link.add_part("wheel", wheel, pose, scale)
            wheel_link.cylinders.append((pose, radius, width))
            joints.append(
                Joint(wheel_name, "continuous", name, wheel_name, (0, sign * axle_side, axle_height), (0, 1, 0))
            )
    return links, joints, root_height


def mass_scale(meshes):
    """Scale for the estimated masses that makes the model weigh what WEIGHED says."""
    count, weighed = WEIGHED
    known, full = (sum(mass for link in build(count, meshes, scale)[0].values() for mass, _, _ in link.masses)
                   for scale in (0., 1.))
    return (weighed - known) / (full - known)


def fmt(vector):
    rounded = np.where(np.abs(vector) < 1e-12, 0, vector)
    return " ".join(f"{value:.9g}" for value in rounded)


def rpy(transform):
    return euler_from_matrix(transform, "sxyz")


def urdf(name, links, joints):
    out = [
        '<?xml version="1.0"?>',
        "<!-- generated by make_description.py; do not edit by hand -->",
        f'<robot name="{name}">',
    ]
    for lk in links.values():
        mass, com, I = lk.inertial()
        out.append(f'  <link name="{lk.name}">')
        out.append(f'    <inertial><origin xyz="{fmt(com)}" rpy="0 0 0"/><mass value="{mass:.6g}"/>'
                   f'<inertia ixx="{I[0,0]:.6g}" ixy="{I[0,1]:.6g}" ixz="{I[0,2]:.6g}" iyy="{I[1,1]:.6g}" '
                   f'iyz="{I[1,2]:.6g}" izz="{I[2,2]:.6g}"/></inertial>')
        for part, L in lk.visuals:
            out.append(f'    <visual><origin xyz="{fmt(L[:3, 3])}" rpy="{fmt(rpy(L))}"/>'
                       f'<geometry><mesh filename="meshes/{part}.stl"/></geometry></visual>')
        for L, size in lk.boxes:
            out.append(f'    <collision><origin xyz="{fmt(L[:3, 3])}" rpy="{fmt(rpy(L))}"/>'
                       f'<geometry><box size="{fmt(size)}"/></geometry></collision>')
        for L, r, w in lk.cylinders:
            out.append(
                f'    <collision><origin xyz="{fmt(L[:3, 3])}" rpy="{fmt(rpy(L))}"/>'
                f'<geometry><cylinder radius="{r:.6g}" length="{w:.6g}"/></geometry></collision>'
            )
        out.append("  </link>")
    for j in joints:
        out.append(
            f'  <joint name="{j.name}" type="{j.kind}"><parent link="{j.parent}"/><child link="{j.child}"/>'
            f'<origin xyz="{fmt(j.xyz)}"/><axis xyz="{fmt(j.axis)}"/>'
        )
        if j.kind == "revolute":
            out.append(f'    <limit lower="{-JOINT_LIMIT:.6g}" upper="{JOINT_LIMIT:.6g}" effort="{SERVO_EFFORT}" velocity="{SERVO_VELOCITY}"/>'
                       f'<dynamics damping="{SERVO_DAMPING}" friction="{SERVO_FRICTION}"/>')
        else:
            out.append(f'    <dynamics damping="{WHEEL_DAMPING}" friction="{WHEEL_FRICTION}"/>')
        out.append("  </joint>")
    out.append('</robot>')
    return "\n".join(out) + "\n"


# --- MJCF ------------------------------------------------------------------------------------
def quat(L):
    return quaternion_from_matrix(L)          # w x y z, MuJoCo order


def mjcf(name, links, joints, root_height):
    children = {}
    for j in joints:
        children.setdefault(j.parent, []).append(j)
    motors = [j for j in reversed(joints) if j.kind == "revolute"]  # head to tail
    meshes = sorted({p for lk in links.values() for p, _ in lk.visuals})
    out = [
        "<!-- generated by make_description.py; do not edit by hand -->",
        f'<mujoco model="{name}">',
        '  <compiler angle="radian" meshdir="meshes" autolimits="true"/>',
        # Elliptic cones with impratio 10 and a short wheel friction time constant make
        # friction hold until its Coulomb limit instead of creeping under any load.
        '  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10"/>',
        "  <default>",
        f'    <joint armature="{SERVO_ARMATURE}" damping="{SERVO_DAMPING}" frictionloss="{SERVO_FRICTION}"/>',
        '    <geom contype="1" conaffinity="0" condim="3" friction="1 0.005 0.0001"/>',
        '    <default class="visual"><geom type="mesh" contype="0" conaffinity="0" group="1" density="0" rgba="0.92 0.9 0.85 1"/></default>',
        '    <default class="collision"><geom group="3" density="0" rgba="0.3 0.5 0.9 0.4"/></default>',
        '    <default class="wheel"><joint armature="1e-7" damping="'
        + f"{WHEEL_DAMPING}"
        + f'" frictionloss="{WHEEL_FRICTION}" solreffriction="0.004 1"/></default>',
        "  </default>",
        "  <asset>",
    ]
    out += [f'    <mesh name="{m}" file="{m}.stl"/>' for m in meshes]
    out += ['    <texture name="grid" type="2d" builtin="checker" width="512" height="512" rgb1="0.2 0.3 0.4" rgb2="0.3 0.4 0.5"/>',
            '    <material name="grid" texture="grid" texrepeat="8 8" reflectance="0.1"/>',
            '  </asset>',
            '  <worldbody>',
            '    <light pos="0 0 2" dir="0 0 -1" directional="true"/>',
            '    <geom name="floor" type="plane" size="0 0 0.05" material="grid" contype="0" conaffinity="1"/>']

    def body(lname, L, joint, ind):
        lk = links[lname]
        pad = "  " * ind
        mass, com, I = lk.inertial()
        out.append(f'{pad}<body name="{lname}" pos="{fmt(L[:3, 3])}" quat="{fmt(quat(L))}">')
        if joint is None:
            out.append(f'{pad}  <freejoint name="root"/>')
        elif joint.kind == "revolute":
            out.append(f'{pad}  <joint name="{joint.name}" axis="{fmt(joint.axis)}" range="{-JOINT_LIMIT:.6g} {JOINT_LIMIT:.6g}"/>')
        else:
            out.append(f'{pad}  <joint name="{joint.name}" class="wheel" axis="{fmt(joint.axis)}"/>')
        out.append(f'{pad}  <inertial pos="{fmt(com)}" mass="{mass:.6g}" fullinertia="{I[0,0]:.6g} {I[1,1]:.6g} {I[2,2]:.6g} {I[0,1]:.6g} {I[0,2]:.6g} {I[1,2]:.6g}"/>')
        for part, Lv in lk.visuals:
            out.append(f'{pad}  <geom class="visual" mesh="{part}" pos="{fmt(Lv[:3, 3])}" quat="{fmt(quat(Lv))}"/>')
        for Lb, size in lk.boxes:
            out.append(f'{pad}  <geom class="collision" type="box" size="{fmt(np.asarray(size) / 2)}" pos="{fmt(Lb[:3, 3])}" quat="{fmt(quat(Lb))}"/>')
        for Lc, r, w in lk.cylinders:
            out.append(
                f'{pad}  <geom class="collision" type="cylinder" size="{r:.6g} {w / 2:.6g}" pos="{fmt(Lc[:3, 3])}" quat="{fmt(quat(Lc))}"/>'
            )
        for j in children.get(lname, []):
            body(j.child, T(j.xyz), j, ind + 1)
        out.append(f'{pad}</body>')

    body("base", T((0, 0, root_height)), None, 2)
    out.append('  </worldbody>')
    out.append('  <actuator>')
    for j in motors:
        out.append(f'    <position name="{j.name}" joint="{j.name}" kp="{SERVO_KP}" ctrlrange="{-JOINT_LIMIT:.6g} {JOINT_LIMIT:.6g}" '
                   f'forcerange="{-SERVO_EFFORT} {SERVO_EFFORT}"/>')
    out.append('  </actuator>')
    out.append('  <sensor>')
    for j in motors:
        out.append(f'    <jointpos name="{j.name}_pos" joint="{j.name}"/>')
    out.append('    <framequat name="base_quat" objtype="body" objname="base"/>')
    out.append('  </sensor>')
    out.append('</mujoco>')
    return "\n".join(out) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", metavar="N", type=int, nargs="+", help="one or more module counts")
    args = parser.parse_args()
    if any(count < 1 for count in args.counts):
        parser.error("module counts must be positive")

    try:
        meshes = load_meshes()
    except (OSError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")

    scale = mass_scale(meshes)
    outputs = {}
    for count in dict.fromkeys(args.counts):
        name = f"snake_{count}"
        links, joints, root_height = build(count, meshes, scale)
        outputs[f"{name}.urdf"] = urdf(name, links, joints)
        outputs[f"{name}.xml"] = mjcf(name, links, joints, root_height)

    MESHES.mkdir(exist_ok=True)
    for name, mesh in meshes.items():
        mesh.export(MESHES / f"{name}.stl")
    for name, contents in outputs.items():
        (PWD / name).write_text(contents, encoding="utf-8")
        print(name)


if __name__ == "__main__":
    main()
