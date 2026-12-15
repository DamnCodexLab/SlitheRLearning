# SAC to DWC

Distill the deterministic actor from an SB3 SAC ZIP or extracted archive, test
closed-loop behavior in the existing MuJoCo curriculum, and export a binary
LUT controller with synthesizable SystemVerilog. The source checkpoint is
read-only. No FPGA or GPU is needed for these steps.

Use the environment from `training/environment.yaml` (Python >=3.11,
MuJoCo >=4.0.1, NumPy, PyTorch, Gymnasium and Stable-Baselines3). Run from the
repository root. Icarus Verilog (`iverilog` and `vvp` on PATH) is needed only
for RTL simulation; Vivado is needed for FPGA implementation.

```sh
python dwc/distill.py train \
  --teacher fpga/dwc/best_model --stage 1 \
  --out dwc/runs/stage1 \
  --train-episodes 64 --validation-episodes 16 --test-episodes 30 \
  --epochs 120 --dagger-rounds 1 --dagger-episodes 32 --rtl-sim
```

`--stage` is explicit because old checkpoints may not store their curriculum
stage. The supplied checkpoint has 234 inputs, four outputs, and no saved stage.
The current observation is described in [training/README.md](../../training/README.md):
eleven XY history frames, per-joint measured/CPG state, goal, and padded tape
coordinates. History and CPG stay in the environment. Input dimensions are
checked before any data collection; incompatible checkpoints fail immediately.

This trains only the DWC, not the SAC teacher. Defaults use CPU and randomized
friction/motors, matching `training/eval.py`; `--nominal` disables randomization
for both policies. The output directory must be new. Existing checkpoints and
run directories are never replaced by the pipeline.

## Model and training

The inference architecture follows the [DWC paper](2512.01467v2.pdf):

```text
234 signed 16-bit observations
 -> 63 thermometer bits per input
 -> 256 LUT6 -> 256 LUT6
 -> four popcounts over 64 bits each
 -> four action ROMs with 65 entries each
 -> four signed 16-bit action words
```

Both truth tables and connections are learned. This is a CPU implementation
using a hard binary forward pass, straight-through table updates, local Boolean
finite-difference gradients, and learnable routing among eight candidate wires
per LUT input. It is **not a reproduction of the paper's CUDA EFD trainer or
its full connectivity search**. Only the exported Boolean circuit executes at
inference; there are no dense neural network weights in that circuit. Compare
the [authors' implementation](https://github.com/FKresse/differentiable_weightless_controllers)
for the original training method.

Training minimizes deterministic action MSE. Calibration and routing candidates
use training trajectories only. Best checkpoints are selected by validation MSE,
never by test results. DAgger rounds collect student-driven trajectories on new
training seeds and ask the unchanged teacher for labels. Calibration remains
frozen during these rounds. Validation and test episodes have separate seed
intervals; adjacent frames are not randomly split across datasets.

The default group size allows at most 65 distinct values per action. Increasing
`--width` to 512 allows 129. Increasing the output word width alone does not
increase this number. Quality must be measured, not assumed.

## Outputs and behavior comparison

| File | Purpose |
| --- | --- |
| `model.npz` | Deployable thresholds, input scales, hard wiring, truth tables and action ROMs |
| `student.pt` | Final trainable PyTorch parameters and architecture settings |
| `round_*.npz` | Discrete checkpoint after each distillation round |
| `dataset.npz` | Actual collected training/validation observations and teacher actions |
| `config.json` | Arguments, package versions, teacher and environment file hashes |
| `report.json` | Validation loss history, export check, paired behavior metrics and RTL results |
| `training_history.json`, `training_report.json` | Training progress saved before closed-loop testing and RTL simulation |
| `trajectories.npz` | Head XY trajectories for each paired test seed |
| `behavior.png` | Side-by-side head trajectory comparisons for the first four test seeds |
| `test_observations.npz` | Teacher-driven and student-driven held-out states |
| `rtl/` | SystemVerilog core, testbench, packed hex vectors and Vivado script |

Each policy starts from the same test seed, with the same scene and randomized
physical parameters. Reported action errors are evaluated on **identical inputs**
from teacher trajectories and, separately, from DWC trajectories. The report
also compares success, termination reasons, reward, final distance, episode time
and head-path deviation over the common rollout prefix. `mean_time` includes
failed episodes; it is not mean time to a successful arrival. Matching failure
reasons or success rates alone does not establish behavioral equivalence.

Test the exported model again without retraining:

```sh
python dwc/distill.py compare \
  --teacher fpga/dwc/best_model --student fpga/dwc/runs/stage1/model.npz \
  --stage 1 --out dwc/runs/stage1_recheck --test-episodes 30 --rtl-sim
```

Use the NumPy reference from Python (with `dwc/` on `sys.path`):

```python
from model import DiscreteController

policy = DiscreteController('dwc/runs/stage1/model.npz')
action = policy.predict(obs)  # four float32 values in [-1, 1]
obs, reward, terminated, truncated, info = env.step(action)
```

## FPGA contract

The host quantizes each observation channel with the saved scale:
`q = clip(round_to_even(obs / scale), -32767, 32767)`.
The RTL receives these signed 16-bit values, not IEEE floating point.
Normalization is folded into signed 17-bit integer thresholds; sentinel values
preserve comparisons outside the representable input range. The `-10` normalized
threshold is always true, consistent with clipping and `>=`. Training, NumPy and
RTL use the same comparisons and LUT address order.

The action ROM includes the learned affine head and `tanh`. Its signed output
is decoded as `action = word / 32767`, then passed through the unchanged
`SnakeEnv._action_to_params` and CPG. The ROM is not an identity lookup.

`dwc_policy.sv` accepts a complete vector on `in_valid` at a rising edge and
registers `action` with `out_valid`. `rst` is active-high and synchronous.
Observation/action index zero occupies the least significant 16-bit word.
Each LUT address bit `k` reads connection `mapping[..., k]`.
Only threshold comparisons referenced by the frozen wiring are emitted. LUT
outputs use individual scalar wires, avoiding broad bus event updates in RTL
simulators while preserving the circuit's sparse connections.

RTL tests compare exact action words against NumPy on actual rollout states,
random lattice inputs and threshold boundaries, including reset, idle cycles
and consecutive valid inputs. Unit tests additionally exercise signed extremes,
all 64 LUT addresses and non-power-of-two popcount groups.

```sh
python -m unittest discover -s dwc -p test_dwc.py -v
cd dwc/runs/stage1/rtl
iverilog -g2012 -s tb -o simulation dwc_policy.sv tb.sv
vvp simulation
vivado -mode batch -source synth.tcl
```

The Vivado script defaults to the Nexys A7-100T part `xc7a100tcsg324-1` and a
100 MHz clock. Pass the exact part printed for your board with `-tclargs PART`.
It performs out-of-context implementation and writes utilization/timing reports.
RTL simulation does **not** prove timing closure or board resource usage.

This exports the policy core, not a board `.bit` file: the wide observation bus
is an internal interface. A Nexys A7 top-level UART/register wrapper, XDC pin
constraints and the CPG/PWM endpoint still need to be integrated before physical
board deployment. Keep all 234 observation fields and history timing consistent
with training when constructing that interface.
