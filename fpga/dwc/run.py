"""Let the Nexys A7 drive the real snake, without an Arduino.

What: the camera loop of inference/run.py with the FPGA as the board. The computer finds
the snake and builds the observation. The FPGA runs the policy, makes the gait and moves
the eight servos.
Why: this is the robot the FPGA was made for.
Goal: the snake crawls to the goal. Wiring and checks before the first run: README.md.

    python -m fpga.dwc.run --camera Innomaker --port COM5 --model models/dwc_stage1/model.npz

Keys and logs are those of inference/run.py: g goes and stops, h swaps head and tail,
q quits. Without --port it only shows what the camera finds.
"""
import argparse
from pathlib import Path

from fpga.dwc.controller import DiscreteController
from fpga.dwc.usb_link import Nexys
from inference.policy import CPGState, OBS_DIM, RAY_OBS_DIM, Policy
from inference.run import main


class DwcPolicy(Policy):
    """The observation of inference/policy.py for a model.npz."""

    def __init__(self, model):
        self.model = model
        self.reset()


class Board(Nexys):
    def state(self):
        return CPGState(*super().state())

    def walk(self, **params):
        """Nothing to send: the FPGA already walks with the actions it has just found."""

    def stop(self):
        try:
            super().stop()
        except OSError:
            pass  # it also stops by itself, 3 s after the last decision


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--camera', default='0', help='index or part of the name')
    parser.add_argument('--port', help='of the Nexys A7, for example COM5; without it only the camera runs')
    parser.add_argument('--model', type=Path, required=True, help='the model.npz on the FPGA')
    args = parser.parse_args()
    model = DiscreteController(args.model)
    if model.obs_dim not in (OBS_DIM, RAY_OBS_DIM):
        raise SystemExit(f'This model takes {model.obs_dim} inputs, expected {OBS_DIM} or {RAY_OBS_DIM}')
    board = Board(args.port, model) if args.port else None
    main(args.camera, DwcPolicy(board or model), board, f'Model {args.model}, Nexys {args.port}')
