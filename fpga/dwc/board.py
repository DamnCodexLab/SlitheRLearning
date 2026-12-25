"""Prepare a Nexys A7 self-test from a DWC checkpoint to verify inference on hardware.

The output directory contains the RTL, NumPy reference vectors and Vivado build.
"""
import argparse
from pathlib import Path
import shutil

import numpy as np

from fpga.dwc.controller import DiscreteController
from fpga.dwc.rtl import export_rtl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path, help='Exported DWC model.npz')
    parser.add_argument('observations', type=Path, help='Matching test_observations.npz')
    parser.add_argument('out', type=Path, help='New directory for the board build')
    args = parser.parse_args()
    model = DiscreteController(args.checkpoint)
    with np.load(args.observations, allow_pickle=False) as data:
        states = data['dwc']
    if states.ndim != 2 or states.shape[1] != len(model.scale) or len(states) < 8:
        parser.error('Expected at least eight held-out states matching the checkpoint input width')
    # Sample across the saved rollout rather than taking eight adjacent frames.
    rows = np.linspace(0, len(states) - 1, 8, dtype=int)
    args.out.mkdir(parents=True, exist_ok=False)
    export_rtl(model, args.out, states[rows])
    (args.out / 'dimensions.svh').write_text(
        f'localparam OBS_BITS = {16 * len(model.scale)};\n'
        f'localparam ACTION_BITS = {16 * model.actions};\n'
        f'localparam VECTORS = {len(rows)};\n')
    for source in Path(__file__).with_name('nexys').iterdir():
        shutil.copyfile(source, args.out / source.name)
    print(f'{args.checkpoint}: {len(model.scale)} observations, {model.actions} actions')
    print('Held-out dwc rows and packed NumPy action words:')
    for row, word in zip(rows, (args.out / 'outputs.hex').read_text().splitlines()):
        print(f'{row:6d}  {word}')


if __name__ == '__main__':
    main()
