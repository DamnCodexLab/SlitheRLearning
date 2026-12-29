"""Write everything the FPGA needs to find the snake: tables, program and circuit.

What: turn the calibration of the camera into the table of pixels.sv, the map of the floor and
the scale of the policy's inputs into config.hpp, and compile firmware/ for the processor.
Why: the FPGA cannot read calibration files. They change whenever the camera moves.
Goal: a directory from which Vivado builds cv_top.bin, which runs the snake without a computer.

    python -m fpga.cv_process.export models/<run>/model.npz fpga/cv_process/runs/<name>

It needs the RISC-V compiler that comes with Vivado, with vivado on PATH.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess

import cv2
import numpy as np

HERE = Path(__file__).parent
CALIBRATION = HERE.parents[1] / 'inference/calibration'   # written by scripts/camera/
LENS = 'lens_innomaker.json'
OBS_DIMS = (80, 87)    # V3, optionally with seven distances in firmware/snake.hpp

# The floor as training knows it: training/envs/config.py. test_cv.py compares them.
ARENA = (2.13, 1.20)   # m
LINES = (((1.469, 0.312), (1.472, 0.906)), ((1.272, 0.904), (1.834, 0.908)), ((0.626, 0.000), (0.629, 0.605)),
         ((0.973, 0.308), (1.469, 0.312)), ((1.831, 0.299), (1.837, 0.669)), ((0.283, 0.898), (0.645, 0.901)),
         ((0.299, 0.304), (0.305, 0.613)), ((0.981, 0.608), (0.981, 0.909)))
NODES = dict(
    TL=(0.15, 1.05), J1=(0.80, 1.05), J2=(1.12, 1.05), TR=(1.98, 1.05), RC=(1.98, 0.79), BR=(1.98, 0.15),
    BE=(1.65, 0.15), PK=(1.65, 0.79), CB=(0.80, 0.15), J3=(0.80, 0.46), J0=(0.80, 0.75), RM=(1.12, 0.46),
    UR=(0.47, 0.75), BC=(0.47, 0.15), LB=(0.15, 0.15), LM=(0.15, 0.75))
WAYS = tuple(way.split() for way in (
         'TL J1', 'J1 J2', 'J2 TR', 'TR RC', 'RC BR', 'BR BE', 'BE CB', 'BE PK', 'PK RC', 'CB J3', 'J3 J0',
         'J0 J1', 'J3 RM', 'RM J2', 'J0 UR', 'UR BC', 'BC LB', 'LB LM', 'LM TL', 'LM UR'))

# The cells of planes.sv. A decision: 5 mm is what training assumes as noise of a joint, and
# the camera has 4 to 7 pixels per cm there, so no cell is left without a pixel.
CELL = 0.5             # cm
MARGIN = 20.           # cm around the border, as in inference/vision.py
STEP = 32              # camera pixels between two nodes of the table


class Camera:
    """Where a camera pixel lies on the floor and back."""

    def __init__(self, folder=CALIBRATION):
        self.lens = json.loads((Path(folder) / LENS).read_text(encoding='utf-8'))
        arena = json.loads((Path(folder) / 'arena.json').read_text(encoding='utf-8'))
        if not np.allclose(arena['real'], 100 * np.array(ARENA)):
            raise SystemExit(f"{folder}: the arena was calibrated as {arena['real']} cm and is {ARENA} m now. "
                             'Run: python -m scripts.camera.arena')
        width, height = arena['real']
        floor = np.float64([[0, height], [width, height], [width, 0], [0, 0]])
        corners = np.float64(arena['corners'])
        lens = self.lens
        self.centre = np.array([lens['cx'], lens['cy']])
        self.zoomed = lens['f'] * lens['out_scale']
        # floor = H (straightened picture); solved exactly for the four corners
        rows = [row for (u, v), (x, y) in zip(corners, floor)
                for row in ([u, v, 1, 0, 0, 0, -x*u, -x*v], [0, 0, 0, u, v, 1, -y*u, -y*v])]
        self.H = np.append(np.linalg.solve(rows, floor.ravel()), 1.).reshape(3, 3)
        matrix = np.array([[self.zoomed, 0, lens['cx']], [0, self.zoomed, lens['cy']], [0, 0, 1]])
        _, turn, shift = cv2.solvePnP(np.column_stack((floor, np.zeros(4))), corners, matrix, None)
        self.turn, self.shift = cv2.Rodrigues(turn)[0], shift.ravel()
        *self.foot, self.height = -self.turn.T @ self.shift    # cm

    def floor(self, pixels):
        """cm on the floor for camera pixels (..., 2); nan above the horizon."""
        lens = self.lens
        p = (np.asarray(pixels, float) - self.centre) / lens['f']
        bent = np.linalg.norm(p, axis=-1, keepdims=True)
        r = bent.copy()
        for _ in range(20):                                    # Newton: r (1 + k1 r2 + k2 r4) = bent
            r -= ((r * (1 + lens['k1']*r**2 + lens['k2']*r**4) - bent)
                  / (1 + 3*lens['k1']*r**2 + 5*lens['k2']*r**4))
        straight = p * np.where(bent > 0, r / np.maximum(bent, 1e-12), 1.) * self.zoomed + self.centre
        q = np.concatenate((straight, np.ones_like(bent)), -1) @ self.H.T
        ahead = q[..., 2:] * np.sign((self.H @ [*self.centre, 1.])[2])
        return np.where(ahead > 1e-6, q[..., :2] / np.where(ahead > 1e-6, q[..., 2:], 1.), np.nan)

    def pixel(self, points):
        """Camera pixels for points (..., 3) in cm, z up."""
        lens = self.lens
        p = np.asarray(points, float) @ self.turn.T + self.shift
        p = p[..., :2] / p[..., 2:]
        r2 = (p ** 2).sum(-1, keepdims=True)
        return p * (1 + lens['k1']*r2 + lens['k2']*r2**2) * lens['f'] + self.centre


def cell(floor):
    """Column and row, with fractions, of points in cm. Row 0 is beyond the far border."""
    x, y = np.moveaxis(np.asarray(floor), -1, 0)
    return np.stack(((x + MARGIN) / CELL, (100 * ARENA[1] + MARGIN - y) / CELL), -1)


def node_table(camera):
    """Cells * 32 at every node, (36, 62, 2). A node is the middle of its pair of pixels."""
    u, v = np.meshgrid(np.arange(62) * STEP + 0.5, np.arange(36) * STEP)
    cells = cell(camera.floor(np.stack((u, v), -1)))
    return np.rint(np.clip(np.nan_to_num(cells, nan=-1000.), -1000., 1000.) * 32).astype(int)


def write_map(camera, out):
    table = node_table(camera)
    for bank in range(4):
        words = np.zeros((32, 32), int)
        part = table[bank // 2::2, bank % 2::2]
        words[:part.shape[0], :part.shape[1]] = (part[..., 0] & 0xFFFF) << 16 | part[..., 1] & 0xFFFF
        (out / f'map{bank}.hex').write_text(''.join(f'{word:08x}\n' for word in words.ravel()))


def write_config(camera, scale, out):
    def numbers(values):
        return ', '.join(f'{float(v)!r}f' for v in np.ravel(values))

    def points(values):
        return ', '.join(f'{{{numbers(v)}}}' for v in values)
    names = list(NODES)
    out.write_text(f'''// Written by export.py.
#pragma once
#define ARENA_X {ARENA[0]!r}f
#define ARENA_Y {ARENA[1]!r}f
#define CAMERA_HEIGHT {float(camera.height)!r}f
#define CAMERA_FOOT (Vec{{{numbers(camera.foot)}}})
#define NODE_COUNT {len(NODES)}
#define WAY_COUNT {len(WAYS)}
struct Vec {{ float x, y; }};
static const Vec TAPES[][2] = {{{', '.join(f'{{{points(line)}}}' for line in LINES)}}};
static const Vec NODES[] = {{{points(NODES.values())}}};
static const int WAYS[][2] = {{{', '.join(f'{{{names.index(a)}, {names.index(b)}}}' for a, b in WAYS)}}};
static const float SCALE[] = {{{numbers(scale)}}};
''')


def compile_firmware(out):
    """firmware.hex for processor.sv, from the sources and config.hpp in out."""
    vivado = shutil.which('vivado')
    if not vivado:
        raise SystemExit('vivado is not on PATH; the RISC-V compiler comes with it')
    tools = Path(vivado).parents[1] / 'gnu/riscv/nt/riscv64-unknown-elf/bin'
    source = HERE / 'firmware'
    subprocess.run([tools / 'riscv64-unknown-elf-g++', '-march=rv32imf_zicsr', '-mabi=ilp32f', '-O2',
                    '-ffast-math', '-fsingle-precision-constant', '-fno-exceptions', '-fno-rtti',
                    '-fno-threadsafe-statics', '-ffunction-sections', '-Wl,--gc-sections,--no-warn-rwx-segments', '-nostartfiles',
                    '-Wall', '-Wdouble-promotion', '-I', out, '-T', source / 'link.ld', source / 'start.S',
                    source / 'main.cpp', '-o', out / 'firmware.elf', '-lm'], check=True)
    subprocess.run([tools / 'riscv64-unknown-elf-size', out / 'firmware.elf'], check=True)
    subprocess.run([tools / 'riscv64-unknown-elf-objcopy', '-O', 'binary', out / 'firmware.elf',
                    out / 'firmware.bin'], check=True)
    data = (out / 'firmware.bin').read_bytes()
    words = np.frombuffer(data + bytes(-len(data) % 4), '<u4')
    (out / 'firmware.hex').write_text(''.join(f'{word:08x}\n' for word in words))


def export(model, out, calibration=CALIBRATION):
    """model: a DiscreteController of fpga/dwc, whose circuit is put next to this one."""
    from fpga.dwc.usb_board import write_circuit
    if model.obs_dim not in OBS_DIMS:
        raise SystemExit(f'This model takes {model.obs_dim} inputs, expected one of {OBS_DIMS}')
    camera = Camera(calibration)
    out.mkdir(parents=True)
    write_circuit(model, out, 100_000_000)      # dwc_usb.sv, gait.sv and their memory
    write_map(camera, out)
    write_config(camera, model.scale, out / 'config.hpp')
    compile_firmware(out)
    for source in [*HERE.glob('*.sv'), HERE.parent / 'ethernet/ethernet_rx.sv',
                   HERE / 'board.xdc', HERE / 'build.tcl', HERE / 'program.tcl']:
        shutil.copyfile(source, out / source.name)


if __name__ == '__main__':
    from fpga.dwc.controller import DiscreteController
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('model', type=Path, help='model.npz of fpga/dwc/distill.py')
    parser.add_argument('out', type=Path, help='new directory')
    args = parser.parse_args()
    export(DiscreteController(args.model), args.out)
    print(f'Wrote {args.out}')
