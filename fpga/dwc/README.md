# SAC to DWC

If you already have `model.npz`, skip to the [Nexys A7-100T self-test](#nexys-a7-100t-self-test),
or to [driving the snake](#drive-the-snake).

Everything for the FPGA is in `fpga/`. Finding the snake on the FPGA as well, without a computer:
[cv_process](../cv_process/README.md).

| Path | Job |
| --- | --- |
| `dwc/distill.py`, `dwc/model.py` | SAC teacher to `model.npz` |
| `dwc/controller.py` | Runs `model.npz` with NumPy: the reference for every circuit |
| `dwc/rtl.py`, `dwc/board.py`, `dwc/nexys/` | The parallel circuit and its self-test |
| `dwc/usb_board.py`, `dwc/gait.py`, `dwc/usb/` | The small circuit that runs the whole snake |
| `dwc/usb_link.py`, `dwc/usb_check.py` | The computer's end of the cable, and a test of the board |
| `dwc/run.py` | Drives the real snake |
| `environment.yaml` | The Python environment |

Only two things come from other folders, because a copy would soon differ from the
original: `distill.py` uses the simulation in `training/` that the teacher was trained in,
and `run.py` the camera, tracker and calibration in `inference/`.

## Train a DWC from SAC

Distill the deterministic actor from an SB3 SAC ZIP or extracted archive, test
closed-loop behavior in the MuJoCo curriculum of `training/`, and export a binary
LUT controller with synthesizable SystemVerilog. The source checkpoint is
read-only. No FPGA or GPU is needed for these steps.

Use the environment from `fpga/environment.yaml` (Python >=3.11,
MuJoCo >=4.0.1, NumPy, PyTorch, Gymnasium and Stable-Baselines3). Run from the
repository root. Icarus Verilog (`iverilog` and `vvp` on PATH) is needed only
for RTL simulation; Vivado is needed for FPGA implementation.

```sh
python -m fpga.dwc.distill train \
  --teacher models/sac_20261215_173645_best_model --stage 1 \
  --out models/dwc_stage1 \
  --train-episodes 64 --validation-episodes 16 --test-episodes 30 \
  --epochs 120 --dagger-rounds 1 --dagger-episodes 32 --rtl-sim
```

All checkpoints, SAC teachers and distilled DWCs alike, live in `models/` at the
repository root, which git ignores. Give their paths relative to the root.

`--stage` is explicit because old checkpoints may not store their curriculum
stage. `sac_20261215_173645_best_model` has 224 inputs, four outputs, and was
saved in stage 6; use `--stage 6` for the full course.
An observation holds eleven XY history frames, per-joint measured/CPG state, goal,
and padded tape coordinates. History and CPG stay in the environment. Input dimensions are
checked before any data collection; incompatible checkpoints fail immediately.

This trains only the DWC, not the SAC teacher. Defaults use CPU and randomized
friction/motors, as the teacher was trained; `--nominal` disables randomization
for both policies. The output directory must be new. Existing checkpoints and
run directories are never replaced by the pipeline.

## Model and training

The inference architecture follows the [DWC paper](2512.01467v2.pdf):

```text
224 signed 16-bit observations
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
  --teacher models/sac_20261215_173645_best_model --student models/dwc_stage1/model.npz \
  --stage 1 --out models/dwc_stage1_recheck --test-episodes 30 --rtl-sim
```

Use the NumPy reference from the repository root:

```python
from fpga.dwc.controller import DiscreteController

policy = DiscreteController('models/dwc_stage1/model.npz')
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
$run = ".\models\dwc_stage1"
python -m fpga.dwc.board "$run\model.npz" "$run\test_observations.npz" .\fpga\dwc\runs\nexys_stage1
```

[board.py](board.py) reads the checkpoint and samples eight evenly spaced
observations from the saved DWC trajectories. It calls [rtl.py](rtl.py) to
write the circuit (`dwc_policy.sv`), quantized inputs (`inputs.hex`) and NumPy
reference outputs (`outputs.hex`) to `fpga/dwc/runs/nexys_stage1/`. It also
copies the board design from [nexys/](nexys/).

This checkpoint takes 224 signed 16-bit inputs. Each line of `outputs.hex`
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

## Drive the snake

The self-test compares stored inputs. This circuit instead drives the snake, without an
Arduino. The computer finds the snake in the camera picture and sends an observation over
the USB cable every second. The FPGA does the rest:

```
camera -> computer --USB--> policy -> gait generator -> 8 servos
             ^                              |
             +------- state of the wave ----+
```

It gives the same actions as the parallel circuit and the same wave as the Arduino, but
works through both one step at a time, because there is plenty of time:

| Nexys A7-100T, stage 1 model | LUTs | Registers | Block RAMs | DSPs |
| --- | --- | --- | --- | --- |
| Self-test: policy only, everything in parallel | 10984 | 355 | 0 | 0 |
| [usb/](usb/dwc_usb.sv): policy, gait and servos | 148 | 125 | 4 | 1 |

The model is only the contents of the block RAMs, so the size does not change with
training. It fits up to 256 observations and `--width 256`.

### 1. Build and program

Only for a new model, or after changing `SIGN` or `TRIM_DEG` in [gait.py](gait.py). In
PowerShell from the repository root:

```powershell
python -m fpga.dwc.usb_board models/dwc_stage1/model.npz models/dwc_stage1/test_observations.npz fpga/dwc/runs/usb_stage1
Set-Location fpga\dwc\runs\usb_stage1
iverilog.exe -g2012 -s dwc_usb_tb "-Pdwc_usb_tb.BIT=6" -o simulation dwc_usb.sv gait.sv dwc_usb_tb.sv
vvp.exe simulation                                  # PASS: 10 answers
vivado.bat -mode batch -source build.tcl            # dwc_usb.bin, utilization.rpt, timing.rpt
vivado.bat -mode batch -source program.tcl          # once per model: the board keeps it
Set-Location ..\..\..\..
python -m fpga.dwc.usb_check --port COM5 models/dwc_stage1
```

`program.tcl` writes the flash of the board, which holds one image and keeps it without
power. With the jumper JP1 on QSPI the board loads it about a second after it is switched
on, on any computer. The last command compares the board with `model.npz`, bit for bit.

### 2. Wire the servos

**Switch off the board and the servo supply first.** The signals go to Pmod **JA**. Seen
from the front, looking into the holes:

```
top row:      6 = 3.3 V   5 = GND    4   3   2   1
bottom row:  12 = 3.3 V  11 = GND   10   9   8   7
```

| Servo | Signal (orange) | Arduino pin before | LED and switch |
| --- | --- | --- | --- |
| Joint 1, **head** | JA 1 | 2 | 0 |
| Joint 2 | JA 2 | 3 | 1 |
| Joint 3 | JA 3 | 4 | 2 |
| Joint 4 | JA 4 | 5 | 3 |
| Joint 5 | JA 7 | 6 | 4 |
| Joint 6 | JA 8 | 7 | 5 |
| Joint 7 | JA 9 | 8 | 6 |
| Joint 8, tail | JA 10 | 9 | 7 |

| Other wires | From | To |
| --- | --- | --- |
| Servo power, all red wires | + of the separate 5 V / 3 A supply | |
| Servo ground, all brown wires | - of that supply | |
| Common ground | - of that supply | JA 5 (GND) |

- **Leave JA 6 and JA 12 empty.** They are the 3.3 V supply of the board, far too weak for
  servos. 5-6 V on any pin of JA can destroy the FPGA.
- Without the common ground the servos twitch or do nothing.
- The signal has 3.3 V instead of the Arduino's 5 V. MG90S servos usually accept that at a
  5 V supply, but the datasheet does not promise it. If they jitter, lower a 6 V supply to
  5 V or put a level shifter such as a 74HCT245 in between.

### 3. Check the wiring

1. All switches down. Switch on the board: LEDs 0-7 glow dimly, one per servo signal.
2. Lift the snake or give it room. Switch on the servo supply: it straightens itself.
3. Move switch 0 up: joint 1 at the head turns the part ahead of it 20 degrees **left**,
   seen from above and looking forward. Down again: straight. Repeat with switches 1-7.

Wrong joint: swap the signal wires. Wrong direction: set its `SIGN` in `gait.py` to -1. Not
straight: set `TRIM_DEG`. After either, build and program again. Keep the switches down
while the snake crawls.

### 4. Run

If the camera moved: `python -m scripts.camera.arena --camera Innomaker`. Then, with the
servo supply off until the window shows the snake correctly:

```powershell
python -m fpga.dwc.run --camera Innomaker --port COM5 --model models/dwc_stage1/model.npz
```

`g` goes and stops, `h` swaps head and tail, `q` quits. Without a new decision for 3 s
the FPGA lets the wave fade out by itself. Angles stay within 55 degrees and change by at
most 600 degrees per second, as on the Arduino. A `model.npz` does not know its map, so
unlike for a `.zip` nothing checks that it fits the one in `inference/policy.py`.
