# inference/

Runs a trained policy on the real snake. Only what is needed for every run lives
here; measuring and calibrating is in [scripts/](../scripts/README.md).

```
camera ─→ vision.py ─→ policy.py ─→ run.py ─→ arduino/policy_servo ─→ servos
          where is it    which gait   the loop   8 angles, 50 times a second
```

| File | Job |
| --- | --- |
| `run.py` | The program. Camera loop, go and stop, log, and the CPG that moves the servos |
| `vision.py` | Opens the camera, straightens the picture, views the arena from above |
| `tracker.py` | Finds the snake in that view: eight servo axes and the head's direction |
| `policy.py` | Builds the observation, runs the model and turns its action into a gait |
| `calibration/` | Written by `scripts/camera/`: the lens, and where the arena is in the picture |
| `test_policy.py` | Checks `policy.py` against `training/` |
| `arduino/` | [The sketches](arduino/README.md) |

## Run

1. `pip install -r inference/requirements.txt`
2. Upload `arduino/policy_servo`. Copy a model to `inference/best_model.zip`.
3. If the camera moved: `python -m scripts.camera.arena --camera Innomaker`
4. `python -m inference.run --camera Innomaker --port COM3`, then press `g`.

Without `--port` nothing moves: check this way that the snake is found.

## When training changes

`policy.py` repeats the observation, the actions, the map and the CPG of
`training/`, so this computer needs neither MuJoCo nor PyTorch. Change both, then:

```sh
python -m unittest inference.test_policy    # in the training environment
```
