"""
Check the Arduino gait code in simulation: run test_gait (the sketch's gait.h compiled on the PC),
compare its joint targets with the Python SerpenoidGait, then play them on the MuJoCo model and
report how far the snake goes in each phase of the command script.

    python software/arduino/replay_in_sim.py                       # vh8_bare, loose wheels (bare M2 screw)
    python software/arduino/replay_in_sim.py --ideal-wheels --plot replay.png
"""
import argparse
import csv
import io
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sinusoidal"))
import run_gait as R  # noqa: E402


def targets():
    exe = os.path.join(tempfile.gettempdir(), "slitherbot_test_gait")
    subprocess.run(["g++", "-O2", "-o", exe, os.path.join(HERE, "test_gait.cpp")], check=True)
    rows = list(csv.reader(io.StringIO(subprocess.run([exe], check=True, capture_output=True, text=True).stdout)))
    t = np.array([float(r[0]) for r in rows[1:]])
    cmds = [(float(r[0]), r[1]) for r in rows[1:] if r[1]]
    q = np.array([[float(x) for x in r[2:]] for r in rows[1:]])
    return t, cmds, q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="vh8_bare")
    ap.add_argument("--ideal-wheels", action="store_true", help="ideal wheel hinges instead of the bare-screw play")
    ap.add_argument("--plot")
    a = ap.parse_args()

    t, cmds, q = targets()
    m = R.load(a.model, wheel_play=None if a.ideal_wheels else True)
    layout, _ = R.joint_layout(m)
    assert q.shape[1] == len(layout), f"sketch has {q.shape[1]} joints, model {a.model} has {len(layout)}"

    # 1. same law as the Python gait: compare in steady forward motion (5-12 s, amplitude settled)
    ref = R.SerpenoidGait(layout, 20, 0.5, 45, 0, ramp_s=0)
    sel = (t > 5) & (t < 11.9)
    err = max(np.max(np.abs(np.degrees(ref(ti)) - qi)) for ti, qi in zip(t[sel], q[sel]))
    print(f"sketch vs Python gait, steady forward: max difference {err:.4f} deg")
    print(f"largest change between 50 Hz updates: {np.abs(np.diff(q, axis=0)).max():.2f} deg")

    # 2. play the sketch's targets on the model
    def gait(time):
        return np.radians(q[min(int(time / 0.02), len(q) - 1)])
    _, log = R.run(m, gait, float(t[-1]))
    com = log["com"][:, :2]
    tt = log["t"]
    edges = [c[0] for c in cmds] + [float(t[-1])]
    print(f"\n{a.model}, {'ideal' if a.ideal_wheels else 'loose'} wheels:")
    for (t0, c), t1 in zip(cmds, edges[1:]):
        i0, i1 = np.searchsorted(tt, t0 + 3), np.searchsorted(tt, t1 - 1e-6) - 1   # skip 3 s of transition
        d = com[i1] - com[i0]
        h0 = com[min(i0 + 25, i1)] - com[i0]
        h1 = com[i1] - com[max(i1 - 25, i0)]
        turn = (np.degrees(np.arctan2(h1[1], h1[0]) - np.arctan2(h0[1], h0[0])) + 180) % 360 - 180
        print(f"  from {t0:5.1f} s '{c}': {np.linalg.norm(d) / (tt[i1] - tt[i0]) * 1000:5.0f} mm/s, "
              f"path turned {turn:+5.0f} deg")
    sat = (np.abs(log["force"]) > 0.99 * m.actuator_forcerange[:, 1]).mean() * 100
    print(f"  servo torque at limit {sat:.1f}% of the time, final position {com[-1].round(2)} m")

    if a.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        ax[0].plot(com[:, 0], com[:, 1], "k-", lw=1)
        for t0, c in cmds:
            i = np.searchsorted(tt, t0)
            ax[0].plot(*com[i], "o"); ax[0].annotate(c, com[i])
        ax[0].set_aspect("equal"); ax[0].grid(alpha=0.3); ax[0].set_title("centre of mass path (m)")
        for k in range(q.shape[1]):
            ax[1].plot(t, q[:, k], lw=0.8, label=f"j{k + 1}_{layout[k]}")
        ax[1].set_xlabel("t (s)"); ax[1].set_ylabel("target (deg)"); ax[1].legend(fontsize=7, ncol=2)
        ax[1].set_title("sketch joint targets")
        fig.tight_layout(); fig.savefig(a.plot, dpi=100)
        print("wrote", os.path.abspath(a.plot))


if __name__ == "__main__":
    main()
