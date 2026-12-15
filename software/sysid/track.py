"""Run the existing SnakeTracker offline on recorded runs -> track.csv in each run folder.

    python -m sysid.track sysid/data/cpg/day1            # every run below the folder
    python -m sysid.track RUN --overlay                  # also write track_overlay.avi to check by eye
    python -m sysid.track RUN --seed 412,230             # warped-image pixel on the snake: re-learn its colour

Positions are arena centimetres from the homography (floor plane, no parallax correction; the
resulting error is part of the camera_check positions RMSE).
"""
import argparse
from pathlib import Path

from .hardware.camera import track_run


def runs_below(paths):
    for p in paths:
        p = Path(p)
        if (p / 'video.avi').exists():
            yield p
        else:
            yield from sorted(v.parent for v in p.rglob('video.avi'))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('paths', nargs='+')
    ap.add_argument('--calib', help='arena calibration (default: the copy stored with the run)')
    ap.add_argument('--overlay', action='store_true')
    ap.add_argument('--seed', help='x,y in the warped image of a point on the snake (first frame)')
    ap.add_argument('--force', action='store_true', help='redo runs that already have track.csv')
    args = ap.parse_args(argv)
    seed = tuple(int(v) for v in args.seed.split(',')) if args.seed else None
    for run in runs_below(args.paths):
        if (run / 'track.csv').exists() and not args.force:
            print(f'{run.name}: track.csv exists (use --force)')
            continue
        if not (run / 'arena_calib.json').exists() and not args.calib:
            print(f'{run.name}: no arena calibration stored; pass --calib')
            continue
        path, n = track_run(run, args.calib, seed, args.overlay)
        print(f'{run.name}: {n} frames -> {path.name}')


if __name__ == '__main__':
    main()
