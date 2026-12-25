# inference/

Runs a trained policy on the real snake. Only what is needed for every run lives
here; measuring and calibrating is in [scripts/](../scripts/README.md).

```
camera ─→ vision.py ─→ policy.py ─→ run.py ─→ arduino/cpg ─→ servos
          where is it   which gait   the loop   the wave itself
                        ↑                       │
                        └── state of the wave ──┘   every 0.5 s
```

| File | Job |
| --- | --- |
| `run.py` | The program: camera loop, go and stop, talking to the board, log |
| `vision.py` | Opens the camera, straightens the picture, views the arena from above |
| `tracker.py` | Finds the snake in that view: eight servo axes and the head's direction |
| `policy.py` | Builds the observation, runs the model and turns its action into a gait |
| `calibration/` | Written by `scripts/camera/`: the lens, and where the arena is in the picture |
| `test_policy.py` | Checks `policy.py` and the board's CPG against `training/` |
| `arduino/` | [The sketches](arduino/README.md) |

The same without an Arduino, on an FPGA: [fpga/dwc](../fpga/dwc/README.md#drive-the-snake).

## Run

1. `pip install -r inference/requirements.txt`
2. Upload `arduino/cpg`. Copy a model to `inference/best_model.zip`.
3. If the camera moved: `python -m scripts.camera.arena --camera Innomaker`
4. `python -m inference.run --camera Innomaker --port COM3`, then press `g`.

Without `--port` it only shows what the camera finds.

## When training changes

`policy.py` repeats the observation, the actions and the map of `training/`, so
this computer needs neither MuJoCo nor PyTorch. `arduino/cpg/cpg.h` repeats the
CPG. Change both sides, then, with a C++ compiler (`c++`) installed:

```sh
python -m unittest inference.test_policy    # in the training environment
```
