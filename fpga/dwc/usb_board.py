"""Prepare the small Nexys A7 circuit that answers the computer over USB.

What: write the tables of a DWC checkpoint and the gait generator as the memory of
usb/dwc_usb.sv, with test messages for the simulation and the Vivado scripts.
Why: this circuit runs the policy and the servos of the real snake. board.py makes the
self-test of the large parallel circuit instead.
Goal: a directory from which Vivado builds dwc_usb.bin for the flash of the board.

    python -m fpga.dwc.usb_board <run>/model.npz <run>/test_observations.npz <new directory>
"""
import argparse
from pathlib import Path
import shutil

import numpy as np

from fpga.dwc import gait
from fpga.dwc.controller import DiscreteController, quantize

BLOCK = 4096      # words of 9 bits in a block RAM
BLOCKS = 3
MARK = 0x100      # bit 8 of a word
MAX_GROUP = 64    # the circuit counts the ones of an action up to here
EVALUATE, STOP, WALK = 0xA4, 0xA5, 0xA6   # commands, see usb/dwc_usb.sv
ANSWER = 59       # bytes


def program(model):
    """Memory contents, in the order the circuit walks through them.

    0-511    observation, two bytes per value, written by the computer; ends at 511
    512      check byte of the message
    513-     first layer, per LUT:  6 x (observation, threshold low, high), 8 table bytes
             then per action:
               second layer, per LUT:  6 x (marked: output of the first layer), 8 table bytes
               action table, low and high byte for 64, 63 .. 0 ones

    The circuit compares with >, so a threshold is one less than in model.npz. That also
    fits "never" (32768) into 16 bits.
    The first layer goes through a shift register, so output 0 ends up furthest back.
    Marks: last table byte of the second layer's group, high byte of the last entry of an
    action table.
    The tables must end just before the memory of the gait, where pc walks on. LUTs without
    effect fill the space: the shift register forgets extra ones of the first layer, and
    empty ones of the second layer never count.
    """
    values, width = len(model.scale), len(model.tables[0])
    group = len(model.tables[1]) // model.actions
    if values > 256 or width > 256 or group > MAX_GROUP:
        raise ValueError('The circuit fits at most 256 observations and 256 LUTs per layer')
    first, second = [], []

    def table(bits):
        return np.packbits(bits, bitorder='little').tolist()

    for wires, bits in zip(model.mapping[0], model.tables[0]):
        for wire in wires:
            value, bit = divmod(int(wire), model.thresholds.shape[1])
            threshold = max(int(model.thresholds[value, bit]) - 1, -32768) + 32768
            first += [256 - values + value, threshold & 0xFF, threshold >> 8]
        first += table(bits)
    for action, rom in enumerate(model.rom):
        for lut in range(action * group, (action + 1) * group):
            second += [MARK | width - 1 - int(wire) for wire in model.mapping[1][lut]]
            second += table(model.tables[1][lut])
        second[-1] |= MARK
        for ones in range(MAX_GROUP, -1, -1):
            entry = int(rom[ones]) & 0xFFFF if ones <= group else 0
            second += [entry & 0xFF, entry >> 8]
        second[-1] |= MARK
    # One word is left over, because 513 is odd: the zero behind the actions of an answer.
    space = BLOCKS * BLOCK - 513 - len(first) - len(second) - 1
    empty = next(n for n in range(13) if (space - 14 * n) % 26 == 0)
    return ([0] * 513 + [0] * (space - 14 * empty) + first + ([MARK] * 6 + [0] * 8) * empty + second + [0])


def question(q, command=EVALUATE):
    """The message for one quantized observation."""
    data = bytes([command]) + (np.asarray(q, dtype=np.int32) + 32768).astype('<u2').tobytes().rjust(512, b'\0')
    return data + bytes([-sum(data) & 0xFF])


def answer(data):
    """The actions and the bytes of the gait in an answer of the FPGA; None if it is damaged."""
    if len(data) < ANSWER or sum(data[:-1]) & 0xFF != data[-1]:
        return None
    return np.frombuffer(data[:8], '<i2'), data[9:-2]


def export(model, out, q, clock=100_000_000):
    """Write memory, circuit and a simulation with the quantized observations q."""
    host, wait = [], [0x100]
    for row in q:
        host += [*question(row), *wait]
    # A damaged message gets no answer. After one that was cut off, zeros bring the
    # circuit back to waiting for a start byte.
    good = question(q[0])
    damaged = bytearray(good)
    damaged[7] ^= 4
    host += [*damaged, *good, *wait, *good[:len(good) // 2], *bytes(len(good)), *good, *wait]
    fpga = model.predict_quantized(np.array([*q, q[0], q[0]])).astype('<i2').tobytes()
    write_circuit(model, out, clock)
    write_messages(out, host, fpga)


def write_hex(path, words, digits=3):
    path.write_text(''.join(f'{word:0{digits}x}\n' for word in words))


def write_messages(out, host, fpga):
    write_hex(out / 'host.hex', host)
    write_hex(out / 'fpga.hex', fpga, digits=2)
    (out / 'vectors.svh').write_text(f'localparam HOST = {len(host)};\nlocalparam ANSWERS = {len(fpga) // 8};\n')


def write_circuit(model, out, clock):
    words = program(model)
    for i in range(BLOCKS):
        write_hex(out / f'program{i}.hex', words[i * BLOCK:(i + 1) * BLOCK])
    write_hex(out / 'gait.hex', gait.memory(clock))
    for source in Path(__file__).with_name('usb').iterdir():
        shutil.copyfile(source, out / source.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('checkpoint', type=Path, help='DWC model.npz')
    parser.add_argument('observations', type=Path, help='its test_observations.npz')
    parser.add_argument('out', type=Path, help='new directory')
    args = parser.parse_args()
    model = DiscreteController(args.checkpoint)
    with np.load(args.observations, allow_pickle=False) as data:
        states = data['dwc']
    args.out.mkdir(parents=True)
    export(model, args.out, quantize(states[np.linspace(0, len(states) - 1, 8, dtype=int)], model.scale))
    print(f'Wrote {args.out}')


if __name__ == '__main__':
    main()
