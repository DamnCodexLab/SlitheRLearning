"""
Simulate what serpentine/serpentine.ino (mvipin's gait, ported to the Mega) makes the snake do.

The sketch itself runs on the PC (run_serpentine.cpp with Arduino stand-ins in pc_stubs/). Every
20 ms servo frame's pulse widths become joint targets on the all side-to-side 8-servo model (v8):

    angle = (pulse - 1500 us) * 180 / (USMAX - USMIN)      (the sketch's own pulse scale)

    python software/arduino/replay_serpentine.py                        # 30 s forward, both wheel models
    python software/arduino/replay_serpentine.py --block 12 13 --plot p.png --video v.mp4

--block A B: the IR sensor sees an obstacle from A to B s (the sketch checks it after each wave,
then backs up one wave and turns). --compute-us: Mega time per step outside delay(), default 1500 us.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sinusoidal"))
import run_gait as R  # noqa: E402

USMIN, USMAX = 500, 2470          # as in serpentine.ino


def sketch_targets(seconds, compute_us, block):
    exe = os.path.join(tempfile.gettempdir(), "slitherbot_run_serpentine")
    subprocess.run(["g++", "-O2", "-I", os.path.join(HERE, "pc_stubs"), "-o", exe,
                    os.path.join(HERE, "run_serpentine.cpp")], check=True)
    args = [exe, str(seconds), str(compute_us)] + ([str(block[0]), str(block[1])] if block else [])
    rows = [r.split(",") for r in subprocess.run(args, check=True, capture_output=True, text=True).stdout.splitlines()
            if r and not r.startswith("#")]
    t = np.array([float(r[0]) for r in rows])
    us = np.array([[int(x) for x in r[1:-1]] for r in rows])
    blocked = np.array([r[-1] == "1" for r in rows])
    deg = (us - 1500) * 180.0 / (USMAX - USMIN)
    return t, deg, blocked


def heading(com, i0, i1, span=50):
    a, b = com[i0], com[min(i0 + span, i1)]
    c, d = com[max(i1 - span, i0)], com[i1]
    h0 = np.degrees(np.arctan2(*(b - a)[::-1])); h1 = np.degrees(np.arctan2(*(d - c)[::-1]))
    return h0, (h1 - h0 + 180) % 360 - 180


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="v8_bare")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--compute-us", type=float, default=1500.0)
    ap.add_argument("--block", type=float, nargs=2, metavar=("FROM", "TO"))
    ap.add_argument("--plot")
    ap.add_argument("--video", help="mp4 of the ideal-wheel run (MUJOCO_GL=egl when headless)")
    a = ap.parse_args()

    t, deg, blocked = sketch_targets(a.seconds, a.compute_us, a.block)
    print(f"sketch: {deg.shape[1]} servos, {len(t)} frames; angles {deg.min():.1f} .. {deg.max():.1f} deg")
    x = deg[:, 0] - deg[:, 0].mean()
    up = np.where((x[:-1] < 0) & (x[1:] >= 0) & (t[1:] > 1.0))[0]      # j1 crossing its mean upwards
    if len(up) > 2:
        print(f"one wave every {np.median(np.diff(t[up])):.2f} s")

    def gait(time):
        return np.radians(deg[min(int(round(time / 0.02)), len(deg) - 1)])

    results = {}
    for name, play in (("ideal wheels", None), ("wheels on bare screw", True)):
        m = R.load(a.model, wheel_play=play)
        layout, _ = R.joint_layout(m)
        assert len(layout) == deg.shape[1], f"model {a.model} has {len(layout)} servos, sketch {deg.shape[1]}"
        _, log = R.run(m, gait, float(t[-1]))
        com = (log["com"] - log["com0"])[:, :2]
        tt = log["t"]
        i0 = np.searchsorted(tt, 1.0 + 3.0)                  # skip the 1 s start pose + first waves
        i1 = (np.searchsorted(tt, a.block[0]) - 1) if a.block else len(tt) - 1
        d = com[i1] - com[i0]
        h0, turn = heading(com, i0, i1)
        sat = (np.abs(log["force"]) > 0.99 * m.actuator_forcerange[:, 1]).mean() * 100
        print(f"\n{a.model}, {name}:")
        print(f"  forward phase {tt[i0]:.0f}-{tt[i1]:.0f} s: {np.linalg.norm(d) / (tt[i1] - tt[i0]) * 1000:.0f} mm/s, "
              f"heading {h0:+.0f} deg from +x, path turned {turn:+.0f} deg")
        if a.block:
            j0 = np.searchsorted(tt, a.block[0]); h_before = heading(com, i0, j0)[0]
            h_after = heading(com, len(tt) - 150, len(tt) - 1)[0]
            print(f"  after the obstacle: heading {h_after:+.0f} deg (changed {(h_after - h_before + 180) % 360 - 180:+.0f} deg)")
        print(f"  end position x {com[-1, 0] * 1000:+.0f} mm, y {com[-1, 1] * 1000:+.0f} mm; "
              f"servo torque at limit {sat:.1f}% of the time")
        results[name] = (tt, com)

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(13, 5))
        for name, (tt, com) in results.items():
            ax[0].plot(com[:, 0] * 1000, com[:, 1] * 1000, lw=1.2, label=name)
            if a.block:
                for b in a.block:
                    i = np.searchsorted(tt, b); ax[0].plot(com[i, 0] * 1000, com[i, 1] * 1000, "kx")
        ax[0].plot(0, 0, "ko", ms=4)
        ax[0].set_aspect("equal", "datalim"); ax[0].grid(alpha=0.3); ax[0].legend()
        ax[0].set_xlabel("x (mm), snake starts facing +x"); ax[0].set_ylabel("y (mm)")
        ax[0].set_title("centre of mass path (top view)")
        sel = t < 8
        for k in range(deg.shape[1]):
            ax[1].plot(t[sel], deg[sel, k], lw=0.9, label=f"j{k + 1}")
        ax[1].set_xlabel("t (s)"); ax[1].set_ylabel("servo angle (deg)"); ax[1].legend(fontsize=7, ncol=4)
        ax[1].set_title("serpentine.ino servo commands, first 8 s (j1 = tail)")
        fig.tight_layout(); fig.savefig(a.plot, dpi=100)
        print("wrote", os.path.abspath(a.plot))
    if a.video:
        R.record_video(R.load(a.model), gait, float(t[-1]), a.video)
        print("wrote", os.path.abspath(a.video))


if __name__ == "__main__":
    main()
