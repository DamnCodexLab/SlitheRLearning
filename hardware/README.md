# Slitherbot hardware

Put the latest Fusion and printable STL files in `mechanical/`. Keep each
part's STL filename, units (mm) and Fusion origin consistent when
exporting a revision.

Set up the environment once.

```sh
conda env create -f hardware/environment.yml
conda activate slitherbot-hw
```

Run one command from the repository root with the module counts you want.

```sh
python hardware/description/make_description.py 8 10 12
```

Set accessory and wire masses at the top of `make_description.py`.
`EXTRA_MASS_PER_SECTION` is the fixed mass per section.
`SIGNAL_WIRE_MASS_PER_SECTION` is the mass of one signal wire spanning one
section. Both use kilograms, so enter `0.002` for 2 g. For section `i` counted
from the head starting at 1, the rib gains
`EXTRA_MASS_PER_SECTION + i × SIGNAL_WIRE_MASS_PER_SECTION`.

Open `description/snake_10.urdf` in a URDF importer or
`description/snake_10.xml` in MuJoCo. The same filenames are updated on each
run. All lengths share `description/meshes/{rib,coupler,wheel}.stl`.
After a CAD change, regenerate every length you still use so their collision
and mass settings match the shared meshes.

You can view the MuJoCo model by:

```sh
python -m mujoco.viewer --mjcf=hardware/description/snake_10.xml
```

The exposed rib is the head. Servo `j01_V` is closest to the head, and the
MuJoCo controls follow the servo numbers toward the tail. Each rib has two
passive wheels. The model starts at `base`, the tail coupler and its servo.
The assembly settings are at the top of `make_description.py`. Masses and
collisions are estimates, and the ±55° limits still need to be checked on the
snap-fit build.

Use fixed filenames for CAD, models and meshes. Keep experiments, previews
and backups in a temporary directory.

The mechanical design is based on [Slitherbot by mvipin](https://www.thingiverse.com/thing:4812686),
licensed under Creative Commons Attribution.
