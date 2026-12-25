"""Does the policy on the FPGA answer exactly like the model on the computer?

What: send observations over USB and compare every bit of the actions with model.npz.
Why: the simulation of the circuit covers neither the cable nor the chip itself.
Goal: "PASS" before the FPGA is allowed to move the snake, and how long an answer takes.
Nothing moves during this check.

The board needs the circuit of the same model (README.md):
    python -m fpga.dwc.usb_check --port COM5 models/dwc_stage1
"""
import argparse
import time
from pathlib import Path

import numpy as np

from fpga.dwc.controller import DiscreteController, quantize
from fpga.dwc.usb_link import Nexys


def main(port, run, count):
    model = DiscreteController(run / 'model.npz')
    with np.load(run / 'test_observations.npz') as data:
        real = quantize(np.concatenate([data['teacher'], data['dwc']]), model.scale)
    # Random values, and values right at a threshold, where one bit decides.
    rng = np.random.default_rng(1)
    edge = rng.permuted(model.thresholds, axis=1).T[rng.integers(0, model.thresholds.shape[1], count)]
    edge = np.clip(edge + rng.integers(-1, 2, edge.shape), -32767, 32767)
    questions = np.concatenate([real, rng.integers(-32767, 32768, (count, model.obs_dim)), edge])

    nexys = Nexys(port, model)
    seconds = []
    for i, q in enumerate(questions):
        start = time.perf_counter()
        answer = nexys.ask(q)[0]
        seconds.append(time.perf_counter() - start)
        expected = model.predict_quantized(q)
        if not np.array_equal(answer, expected):
            raise SystemExit(f'FAIL at observation {i}: {answer} instead of {expected}')
    nexys.close()
    print(f'PASS: {len(questions)} observations ({len(real)} from simulated runs), every bit the same')
    print(f'An answer takes {np.median(seconds) * 1000:.1f} ms, at most {max(seconds) * 1000:.1f} ms')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('run', type=Path, help='directory with model.npz and test_observations.npz')
    parser.add_argument('--port', required=True, help='for example COM5')
    parser.add_argument('--count', type=int, default=500, help='random observations of each kind')
    main(**vars(parser.parse_args()))
