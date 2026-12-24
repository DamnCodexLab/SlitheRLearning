# SAC to DWC

If you already have `model.npz`, skip to the [Nexys A7-100T self-test](#nexys-a7-100t-self-test).

## Train a DWC from SAC

Distill the deterministic actor from an SB3 SAC ZIP or extracted archive, test
closed-loop behavior in the existing MuJoCo curriculum, and export a binary
LUT controller with synthesizable SystemVerilog. The source checkpoint is
read-only. No FPGA or GPU is needed for these steps.

Use the environment from `training/environment.yaml` (Python >=3.11,
MuJoCo >=4.0.1, NumPy, PyTorch, Gymnasium and Stable-Baselines3). Run from the
repository root. Icarus Verilog (`iverilog` and `vvp` on PATH) is needed only
for RTL simulation; Vivado is needed for FPGA implementation.

```sh
python -m fpga.dwc.distill train \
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
python -m fpga.dwc.distill compare \
  --teacher fpga/dwc/best_model --student dwc/runs/stage1/model.npz \
  --stage 1 --out dwc/runs/stage1_recheck --test-episodes 30 --rtl-sim
```

Use the NumPy reference from the repository root:

```python
from fpga.dwc.model import DiscreteController

policy = DiscreteController('dwc/runs/stage1/model.npz')
action = policy.predict(obs)  # four float32 values in [-1, 1]
obs, reward, terminated, truncated, info = env.step(action)
```

## Nexys A7-100T self-test

The FPGA runs eight saved inputs through the DWC and compares each output
bit for bit with NumPy. If `fpga/dwc/runs/nexys_stage1/` already contains
the export for your checkpoint, **start at step 2**.

### 1. Export the circuit and test vectors

Open Windows PowerShell at the repository root with NumPy and PyTorch installed.
Use both files from the same training run and choose a new output directory
for each export.

```powershell
$run = ".\dwc\runs\stage1_cpu_20261213"
python -m fpga.dwc.board "$run\model.npz" "$run\test_observations.npz" .\fpga\dwc\runs\nexys_stage1
```

[board.py](board.py) reads the checkpoint and samples eight evenly spaced
observations from the saved DWC trajectories. It calls [rtl.py](rtl.py) to
write the circuit (`dwc_policy.sv`), quantized inputs (`inputs.hex`) and NumPy
reference outputs (`outputs.hex`) to `fpga/dwc/runs/nexys_stage1/`. It also
copies the board design from [nexys/](nexys/).

This checkpoint takes 234 signed 16-bit inputs. Each line of `outputs.hex`
packs four 16-bit actions, with action 0 in the rightmost four hex digits.

### 2. Simulate the core and board

Start PowerShell at the repository root with `iverilog.exe` and `vvp.exe` on PATH.
Stay in the export directory for the build.

```powershell
Set-Location .\fpga\dwc\runs\nexys_stage1
iverilog.exe -g2012 -s tb -o simulation dwc_policy.sv tb.sv
vvp.exe .\simulation
iverilog.exe -g2012 -s board_tb -o board_sim dwc_policy.sv board_top.sv board_tb.sv
vvp.exe .\board_sim
```

Icarus Verilog compiles two simulations. `simulation` checks the DWC core.
`board_sim` checks the board logic, including reset, comparison and LED status.
Look for both PASS messages.

```text
PASS: 8 vectors, reset, idle and streaming
PASS: board reset, every vector, one-bit fault and retry
```

### 3. Build and program the FPGA

If you switch computers, copy the entire export directory so Vivado can read
both `.hex` files. Run PowerShell in that directory with Artix-7 support
installed and `vivado.bat` on PATH.
Use `synth.tcl` only for standalone core analysis.

```powershell
vivado.bat -mode batch -source .\build_board.tcl
```

Check for the bitstream `nexys_dwc.bit`, timing report `board_timing.rpt`
and utilization report `board_utilization.rpt`. Connect a USB data cable to
**PROG/UART**, power on the board and set SW0 down. In Vivado, choose
**Hardware Manager → Open Target → Auto Connect**. Select the XC7A100T,
click **Program Device** and choose the new `nexys_dwc.bit`.

### 4. Demonstrate PASS → FAIL → PASS

For each row, set **SW0**, hold the center button **BTNC** until both LEDs
turn off, then release it. The [board logic](nexys/board_top.sv) checks
`out_valid` and all 64 action bits for each input.

| SW0 | Expected LED | What the board checks |
| --- | --- | --- |
| Down | LD0 only (PASS) | All eight outputs are valid and match NumPy exactly. |
| Up | LD1 only (FAIL) | The comparator catches a deliberate one-bit change in the last reference word. |
| Down again | LD0 only (PASS) | All eight outputs match the original references again. |

SW0 changes only the reference value. All three runs use the same bitstream.
If both LEDs stay off after release, the test has not passed. Keep the
checkpoint path, build and programming logs, and all three LED results together
to document which model you tested.
