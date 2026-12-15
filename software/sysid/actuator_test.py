"""Servo tests with ArUco markers on the two modules next to one joint.

    python -m sysid.actuator_test markers --out markers.png          # print, stick on the modules
    python -m sysid.actuator_test live --camera 1                    # check marker angle sign (no motors)
    python -m sysid.actuator_test run --test reference --joint 4 --port COM3 --camera 1
    python -m sysid.actuator_test run --test sweep --joint 4 --load air --port COM3 --camera 1 --arm
    python -m sysid.actuator_test sign --port COM3 --arm             # +10 deg per joint, you answer
    python -m sysid.actuator_test analyze RUN [RUN ...] --reference REF_RUN
    python -m sysid.actuator_test summary results/actuator/j04_air.yaml ...  # actuator_model.yaml

Angle convention: positive = the head-side module turns counter-clockwise seen from above,
the same as a positive MuJoCo joint angle. Marker A sits on the tail-side module, marker B on
the head-side module. The camera looks straight down; pass --mirrored if its image is mirrored.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

from .common import (CONFIG, DATA, N_JOINTS, RESULTS, CsvLog, load_yaml, local_poly, read_csv,
                     save_yaml, wrap_deg, zoh)
from .model.servo import DATASHEET, fit_servo, load_inertia, servo_response

TESTS = ('reference', 'sweep', 'step', 'sine')


# ================================================================ test plans
def plan(test, amp, limit):
    """[(seconds, command deg)] for the tested joint. Other joints hold 0."""
    a = min(amp, limit)
    if test == 'sweep':
        levels = np.arange(5., a + 1e-9, 5.)
        seq = [0.] + list(levels) + list(levels[::-1][1:]) + [0.] + list(-levels) + list(-levels[::-1][1:]) + [0.]
        return [(2.0, float(v)) for v in seq]
    if test == 'step':
        out = [(2.0, 0.)]
        for s in (5., 10., 20.):
            if s <= a:
                out += [(1.5, s), (1.5, 0.), (1.5, -s), (1.5, 0.)]
        out += [(1.5, -a), (1.5, a), (1.5, -a), (1.5, 0.)]
        return out
    raise ValueError(test)


SINES = [(f, A) for f in (0.25, 0.5, 1.0, 2.0) for A in (5., 15.)]


def sine_commands(limit, dt=0.02, cycles=4, rest=1.0):
    t, cmd, label = [], [], []
    now = 0.
    for f, A in SINES:
        A = min(A, limit)
        for k in range(int(round(rest / dt))):
            t.append(now)
            cmd.append(0.)
            label.append('rest')
            now += dt
        n = int(round(max(cycles / f, 3.) / dt))
        for k in range(n):
            t.append(now)
            cmd.append(float(A * np.sin(2 * np.pi * f * k * dt)))
            label.append(f'sine {f} {A}')
            now += dt
    return np.array(t), np.array(cmd), label


# ================================================================ markers
def cmd_markers(args):
    import cv2
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, args.dictionary))
    px = int(args.size_mm / 25.4 * args.dpi)
    tiles = []
    for i in args.ids:
        img = cv2.aruco.generateImageMarker(d, i, px) if hasattr(cv2.aruco, 'generateImageMarker') \
            else cv2.aruco.drawMarker(d, i, px)
        pad = cv2.copyMakeBorder(img, px // 4, px // 2, px // 4, px // 4, cv2.BORDER_CONSTANT, value=255)
        cv2.putText(pad, f'id {i}', (px // 4, pad.shape[0] - px // 8), cv2.FONT_HERSHEY_SIMPLEX,
                    px / 250, 0, max(1, px // 120))
        tiles.append(pad)
    cv2.imwrite(args.out, np.hstack(tiles))
    print(f'wrote {args.out}: {len(tiles)} markers of {args.size_mm} mm at {args.dpi} dpi (print at 100 %)')


def relative_angle(det, a, b, mirrored):
    """World angle of marker b relative to marker a, degrees (counter-clockwise from above)."""
    if a not in det or b not in det:
        return np.nan
    rel = wrap_deg(det[b][1] - det[a][1])
    # Image y points down, so a counter-clockwise turn on the floor is clockwise in the image.
    return float(rel if mirrored else -rel)


def cmd_live(args):
    import cv2
    from .hardware.camera import _webcam, aruco_detector, detect_markers
    _, _, wl = _webcam()
    cap = wl.open_camera(wl.resolve_camera(str(args.camera), wl.list_cameras()))
    det = aruco_detector(args.dictionary)
    print('Rotate the head-side module (marker B) counter-clockwise seen from above: the angle must '
          'increase. q quits.')
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        d = detect_markers(frame, det)
        ang = relative_angle(d, args.marker_a, args.marker_b, args.mirrored)
        for i, (c, a, side) in d.items():
            cv2.circle(frame, tuple(int(v) for v in c), 4, (0, 0, 255), -1)
            cv2.putText(frame, f'{i}', tuple(int(v) for v in c), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.putText(frame, f'B relative to A: {ang:+.1f} deg', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow('markers', frame)
        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            break
    cap.release()
    cv2.destroyAllWindows()


# ================================================================ run on hardware
def cmd_run(args):
    from .common import new_run_dir
    from .hardware.rig import hold, run_experiment
    from .hardware.serial_bridge import HardwareConfig
    hw = HardwareConfig.load(args.hardware)
    j = args.joint - 1
    if not 0 <= j < N_JOINTS:
        sys.exit('--joint must be 1..8 (1 = head joint j01)')
    name = f'{args.test}_j{args.joint:02d}_{args.load}'
    run_dir = new_run_dir('actuator', name, Path(args.root))
    meta = {'kind': 'actuator', 'test': args.test, 'joint': args.joint, 'load': args.load,
            'moving_side': args.moving, 'markers': {'a': args.marker_a, 'b': args.marker_b,
                                                     'dictionary': args.dictionary, 'mirrored': args.mirrored},
            'amp_deg': args.amp, 'control_dt': 0.02}
    events = CsvLog(run_dir / 'segments.csv', ['t', 'label', 'cmd_deg'])

    def control(bridge, robot, stop, event):
        zero = np.zeros(N_JOINTS)
        if args.test == 'reference':
            bridge.disarm('reference: servos limp')
            end = time.perf_counter() + args.seconds
            while time.perf_counter() < end:
                if stop.is_set():
                    return
                time.sleep(0.05)
            return
        hold(robot, zero, 1.0)
        if args.test == 'sine':
            _, cmds, labels = sine_commands(hw.limit)
            prev = None
            for c, lab in zip(cmds, labels):
                if lab != prev:
                    events.write([bridge.now(), lab, c])
                    prev = lab
                cmd = zero.copy()
                cmd[j] = c
                robot.set_joints(cmd)
                robot.step(0.02)
        else:
            for seconds, c in plan(args.test, args.amp, hw.limit):
                events.write([bridge.now(), 'hold', c])
                cmd = zero.copy()
                cmd[j] = c
                hold(robot, cmd, seconds)
        hold(robot, zero, 1.0)

    if args.test == 'sine':
        dur = sine_commands(hw.limit)[0][-1]
    elif args.test in ('sweep', 'step'):
        dur = sum(s for s, _ in plan(args.test, args.amp, hw.limit))
    else:
        dur = args.seconds
    overlay = None
    if args.camera not in (None, 'none'):
        from .hardware.camera import aruco_detector, detect_markers
        det = aruco_detector(args.dictionary)

        def overlay(view, frame):
            import cv2
            ang = relative_angle(detect_markers(frame, det), args.marker_a, args.marker_b, args.mirrored)
            cv2.putText(view, f'joint {ang:+.1f} deg', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            return view
    try:
        reason = run_experiment(run_dir, args, control, max_s=dur + 10., meta=meta, overlay=overlay)
    finally:
        events.close()
    print(f'{run_dir}: {reason}')


def cmd_sign(args):
    """Move each joint to +angle and ask which way the head-side module turned."""
    from .hardware.rig import hold
    from .hardware.serial_bridge import HardwareConfig, HardwareRobot, SerialBridge
    from .common import new_run_dir
    hw = HardwareConfig.load(args.hardware)
    angle = min(args.angle, hw.limit)
    run_dir = new_run_dir('actuator', 'sign', Path(args.root))
    answers = {}
    import threading
    never = threading.Event()

    def feed(done):
        # Keep sending the held command while waiting for an answer (the watchdog needs it).
        while not done.is_set():
            robot.step(0.02)

    with SerialBridge(args.port, hw, log_dir=run_dir) as bridge:
        robot = HardwareRobot(bridge, never, hw.limit)
        bridge.send(np.zeros(N_JOINTS))
        if not args.arm:
            sys.exit('add --arm to move the servos')
        bridge.arm()
        try:
            for j in range(N_JOINTS):
                cmd = np.zeros(N_JOINTS)
                cmd[j] = angle
                hold(robot, np.zeros(N_JOINTS), 0.5)
                hold(robot, cmd, 1.0)
                done = threading.Event()
                t = threading.Thread(target=feed, args=(done,), daemon=True)
                t.start()
                try:
                    a = input(f'j{j + 1:02d} at +{angle:g} deg. Seen from above, did the HEAD-side part turn '
                              'counter-clockwise (c), clockwise (w), or not move (n)? ').strip().lower()
                finally:
                    done.set()
                    t.join()
                answers[f'j{j + 1:02d}'] = {'c': 1, 'w': -1}.get(a, 0)
                hold(robot, np.zeros(N_JOINTS), 0.5)
        finally:
            bridge.disarm('sign test end')
    sign = [hw.sign[j] * answers[f'j{j + 1:02d}'] if answers[f'j{j + 1:02d}'] else None for j in range(N_JOINTS)]
    save_yaml(run_dir / 'sign.yaml', {'answers': answers, 'current_sign': hw.sign.tolist(), 'suggested_sign': sign})
    print('suggested sign for config/hardware.yaml:', sign)
    if None in sign:
        print('Some joints did not move: check wiring and servo_index before going on.')


# ================================================================ analysis
def marker_series(run_dir, meta, force=False):
    """markers.csv (t_grab, angle_a, angle_b, rel_deg, side_a, side_b), detected from video.avi."""
    path = Path(run_dir) / 'markers.csv'
    if path.exists() and not force:
        return read_csv(path)
    from .hardware.camera import aruco_detector, detect_markers, iter_video
    mk = meta['markers']
    det = aruco_detector(mk.get('dictionary', 'DICT_4X4_50'))
    times = read_csv(Path(run_dir) / 'frames.csv')['t_grab']
    log = CsvLog(path, ['frame', 't_grab', 'angle_a', 'angle_b', 'rel_deg', 'side_a', 'side_b'])
    for i, frame in enumerate(iter_video(Path(run_dir) / 'video.avi')):
        if i >= len(times):
            break
        d = detect_markers(frame, det)
        a, b = d.get(mk['a']), d.get(mk['b'])
        log.write([i, float(times[i]), a[1] if a else '', b[1] if b else '',
                   relative_angle(d, mk['a'], mk['b'], mk.get('mirrored', False)),
                   a[2] if a else '', b[2] if b else ''])
    log.close()
    return read_csv(path)


def load_test(run_dir, reference=0.):
    from .runs import command_times
    run_dir = Path(run_dir)
    meta = load_yaml(run_dir / 'meta.yaml')
    m = marker_series(run_dir, meta)
    t_cmd, cmds, clock = command_times(run_dir)
    j = meta['joint']
    cmd = cmds[f'cmd_j{j:02d}']
    good = np.isfinite(m['rel_deg'])
    t = m['t_grab'][good]
    theta = wrap_deg(m['rel_deg'][good] - reference)
    return {'meta': meta, 't': t, 'theta': theta, 't_cmd': t_cmd, 'cmd': cmd, 'clock': clock,
            'visible': float(good.mean()) if len(good) else 0., 'frames': len(good)}


def plateaus(d, min_hold=1.0, settle_frac=0.5):
    """Constant-command intervals: (cmd, previous cmd, mean angle, std, n)."""
    t_cmd, cmd = d['t_cmd'], d['cmd']
    change = np.flatnonzero(np.diff(cmd) != 0) + 1
    starts = np.concatenate([[0], change])
    ends = np.concatenate([change, [len(cmd)]])
    out = []
    for s, e in zip(starts, ends):
        t0, t1 = t_cmd[s], t_cmd[e - 1]
        if t1 - t0 < min_hold:
            continue
        sel = (d['t'] >= t0 + settle_frac * (t1 - t0)) & (d['t'] <= t1)
        if sel.sum() < 3:
            continue
        prev = cmd[s - 1] if s > 0 else cmd[s]
        out.append((float(cmd[s]), float(prev), float(np.mean(d['theta'][sel])),
                    float(np.std(d['theta'][sel])), int(sel.sum())))
    return out


def static_map(plats):
    """theta = gain * cmd + offset, with a separate offset for rising and falling approaches."""
    P = np.array([(c, p, th) for c, p, th, _, _ in plats])
    if len(P) < 3:
        return None
    c, prev, th = P[:, 0], P[:, 1], P[:, 2]
    up = (c > prev).astype(float)
    down = (c < prev).astype(float)
    A = np.column_stack([c, np.ones_like(c)])
    (g, o), *_ = np.linalg.lstsq(A, th, rcond=None)
    resid = th - A @ [g, o]
    out = {'gain': float(g), 'offset_deg': float(o), 'residual_rms_deg': float(np.sqrt(np.mean(resid ** 2))),
           'plateaus': int(len(P))}
    if up.sum() >= 2 and down.sum() >= 2:
        B = np.column_stack([c, up, down, 1 - up - down])
        coef, *_ = np.linalg.lstsq(B, th, rcond=None)
        out['hysteresis_deg'] = float(coef[1] - coef[2])   # rising minus falling approach
    small = [(cc, t) for cc, _, t, _, _ in plats if abs(cc) <= 5.]
    if small:
        out['max_error_small_cmd_deg'] = float(max(abs(t - (g * cc + o)) for cc, t in small))
    return out


def step_metrics(d, gain, offset):
    """Per command change: onset delay, 10-90 % rise time, overshoot, peak speed."""
    t, th = d['t'], d['theta']
    t_cmd, cmd = d['t_cmd'], d['cmd']
    change = np.flatnonzero(np.diff(cmd) != 0) + 1
    vel = None
    if len(t) > 10:
        # At least ~5 frames per local fit (0.05 s alone holds only 3 frames at 30 fps).
        vel = local_poly(t, th, t, max(0.05, 2.5 * float(np.median(np.diff(t)))), order=2, deriv=1)
    out = []
    for k, i in enumerate(change):
        t0 = t_cmd[i]
        t_next = t_cmd[change[k + 1]] if k + 1 < len(change) else t[-1]
        before = (t > t0 - 0.3) & (t <= t0)
        after = (t > t0) & (t < t_next)
        if before.sum() < 2 or after.sum() < 5:
            continue
        a0 = np.mean(th[before])
        target = gain * cmd[i] + offset
        span = target - a0
        if abs(span) < 3:
            continue
        frac = (th[after] - a0) / span
        ta = t[after]

        def first(level):
            idx = np.flatnonzero(frac >= level)
            return float(ta[idx[0]] - t0) if len(idx) else np.nan
        row = {'t': float(t0), 'from_deg': float(a0), 'to_deg': float(target), 'step_deg': float(span),
               'onset_s': first(0.1), 'rise_10_90_s': first(0.9) - first(0.1),
               'overshoot_pct': float(max(0., (frac.max() - 1) * 100))}
        if vel is not None:
            v = vel[after]
            row['peak_speed_deg_s'] = float(np.nanmax(np.abs(v))) if np.isfinite(v).any() else np.nan
        out.append(row)
    return out


def sine_metrics(d, run_dir):
    seg = read_csv(Path(run_dir) / 'segments.csv')
    out = []
    labels = list(seg['label'])
    for k, lab in enumerate(labels):
        if not str(lab).startswith('sine'):
            continue
        _, f, A = str(lab).split()
        f, A = float(f), float(A)
        t0 = seg['t'][k] + 1. / f            # skip the first cycle
        t1 = seg['t'][k + 1] if k + 1 < len(labels) else d['t'][-1]
        sel = (d['t'] >= t0) & (d['t'] <= t1)
        if sel.sum() < 10:
            continue
        tt = d['t'][sel] - seg['t'][k]
        X = np.column_stack([np.sin(2 * np.pi * f * tt), np.cos(2 * np.pi * f * tt), np.ones_like(tt)])
        (s, c, m), *_ = np.linalg.lstsq(X, d['theta'][sel], rcond=None)
        u = zoh(d['t_cmd'], d['cmd'], d['t'][sel])
        (su, cu, _), *_ = np.linalg.lstsq(X, u, rcond=None)
        gain = np.hypot(s, c) / np.hypot(su, cu)
        lag = np.angle(complex(su, cu)) - np.angle(complex(s, c))
        lag = (lag + np.pi) % (2 * np.pi) - np.pi
        resid = d['theta'][sel] - X @ [s, c, m]
        out.append({'freq_hz': f, 'amp_deg': A, 'gain': float(gain), 'phase_lag_deg': float(np.degrees(lag)),
                    'equivalent_delay_s': float(lag / (2 * np.pi * f)),
                    'tracking_rms_deg': float(np.sqrt(np.mean((d['theta'][sel] - u) ** 2))),
                    'fit_residual_rms_deg': float(np.sqrt(np.mean(resid ** 2)))})
    return out


def cmd_analyze(args):
    notes = ['camera latency is not measured: delay_s and onset_s include it (an upper bound on the servo delay)']
    ref = 0.
    if args.reference:
        r = load_test(args.reference)
        ref = float(np.median(r['theta']))
        notes.append(f'zero = straight reference {Path(args.reference).name} ({ref:+.2f} deg marker mounting angle)')
    else:
        notes.append('no straight reference: offset_deg includes the marker mounting angle')
    tests = [load_test(p, ref) for p in args.runs]
    joints = {d['meta']['joint'] for d in tests}
    loads = {d['meta']['load'] for d in tests}
    if len(joints) != 1 or len(loads) != 1:
        sys.exit('analyze runs of one joint and one load condition at a time')
    joint, load = joints.pop(), loads.pop()
    hw = load_yaml(Path(args.runs[0]) / 'hardware.yaml')
    if any(load_yaml(Path(p) / 'hardware.yaml') != hw for p in args.runs[1:]):
        notes.append('WARNING: hardware.yaml differs between these runs')
    plats = [p for d in tests if d['meta']['test'] in ('sweep', 'step') for p in plateaus(d)]
    sm = static_map(plats)
    if sm is None:
        sys.exit('need a sweep or step run with at least 3 plateaus')
    steps = [s for d in tests if d['meta']['test'] == 'step' for s in step_metrics(d, sm['gain'], sm['offset_deg'])]
    sines = [s for d, p in zip(tests, args.runs) if d['meta']['test'] == 'sine' for s in sine_metrics(d, p)]
    moving = tests[0]['meta'].get('moving_side', 'head')
    J, arm, fl = load_inertia(joint, moving)
    force = args.stall_torque or DATASHEET['stall_torque_Nm']
    noise = float(np.median([p[3] for p in plats])) if plats else 0.5
    dyn = [d for d in tests if d['meta']['test'] in ('step', 'sine')]
    model = fit_servo(dyn, sm['gain'], sm['offset_deg'], J, arm, fl, force, max(noise, 0.3)) if dyn else None
    result = {'joint': joint, 'load': load, 'moving_side': moving, 'runs': [str(p) for p in args.runs],
              'hardware': hw,
              'marker_visibility': {Path(p).name: d['visible'] for p, d in zip(args.runs, tests)},
              'plateau_noise_deg': noise, 'static_map': sm,
              'steps': steps, 'step_summary': summarize(steps), 'sines': sines,
              'load_inertia_kg_m2': J, 'servo_force_assumed_Nm': force,
              'servo_force_source': 'measured (--stall-torque)' if args.stall_torque else DATASHEET['source'],
              'effective_model': model, 'clock': tests[0]['clock'], 'notes': notes}
    if model:
        b = force / model['omega_max_rad_s']
        result['mujoco'] = {'servo_force': force, 'servo_damping': b, 'servo_kp': b / model['small_signal_T_s'],
                            'motor_delay': model['delay_s']}
        result['identifiability'] = (
            'Only omega_max = force/damping, the small-signal time constant damping/kp and the delay are '
            'determined by these tests. The torque limit itself is the datasheet value unless measured; '
            'kp and damping follow from it, so they are an effective model, not the servo internals.')
    out = Path(args.out or RESULTS / 'actuator' / f'j{joint:02d}_{load}.yaml')
    save_yaml(out, result)
    plot_actuator(out.with_suffix('.png'), tests, args.runs, sm, model, J, arm, fl, force)
    print(f"j{joint:02d} {load}: gain {sm['gain']:.3f}, offset {sm['offset_deg']:+.2f} deg, "
          f"hysteresis {sm.get('hysteresis_deg', float('nan')):.2f} deg")
    if model:
        print(f"  delay {model['delay_s'] * 1000:.0f} ms, omega_max {model['omega_max_rad_s']:.1f} rad/s, "
              f"T {model['small_signal_T_s'] * 1000:.0f} ms, residual {model['residual_rms_deg']:.2f} deg")
    for n in notes:
        print('  note:', n)
    print(f'wrote {out}')


def summarize(steps):
    if not steps:
        return {}
    keys = ('onset_s', 'rise_10_90_s', 'overshoot_pct', 'peak_speed_deg_s')
    return {k: {'median': float(np.nanmedian([s.get(k, np.nan) for s in steps])),
                'max': float(np.nanmax([s.get(k, np.nan) for s in steps]))} for k in keys}


def plot_actuator(path, tests, runs, sm, model, J, arm, fl, force):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(len(tests), 1, figsize=(11, 2.6 * len(tests)), squeeze=False)
    for ax, d, p in zip(axes[:, 0], tests, runs):
        u = sm['gain'] * zoh(d['t_cmd'], d['cmd'], d['t']) + sm['offset_deg']
        ax.plot(d['t'], u, 'k-', lw=0.8, label='g*cmd+o')
        ax.plot(d['t'], d['theta'], 'C0.', ms=2, label='measured')
        if model and d['meta']['test'] in ('step', 'sine'):
            sim = servo_response((model['delay_s'], model['omega_max_rad_s'], model['small_signal_T_s']),
                                 d['t_cmd'], d['cmd'], d['t'], sm['gain'], sm['offset_deg'], J, arm, fl, force,
                                 d['theta'][0])
            ax.plot(d['t'], sim, 'C1-', lw=0.8, label='effective model')
        ax.set_title(f"{Path(p).name}", fontsize=8)
        ax.set_ylabel('deg')
        ax.legend(fontsize=7, loc='upper right')
    axes[-1, 0].set_xlabel('t (s)')
    fig.tight_layout()
    fig.savefig(path, dpi=100)
    plt.close(fig)


def cmd_summary(args):
    """Combine per-joint results into actuator_model.yaml (shared delay and dynamics, per-joint map)."""
    res = [load_yaml(p) for p in args.files]
    gain = [1.] * N_JOINTS
    offset = [0.] * N_JOINTS
    measured = [False] * N_JOINTS
    for r in res:
        if args.load and r['load'] != args.load:
            continue
        j = r['joint'] - 1
        gain[j], offset[j], measured[j] = r['static_map']['gain'], r['static_map']['offset_deg'], True
    dyn = [r for r in res if r.get('effective_model') and (not args.load or r['load'] == args.load)]
    out = {'hardware': res[0]['hardware'], 'load': args.load, 'files': list(map(str, args.files)),
           'joints_measured': [f'j{j + 1:02d}' for j in range(N_JOINTS) if measured[j]],
           'mujoco': {'motor_gain': gain, 'motor_offset': offset}, 'notes': []}
    if not all(measured):
        out['notes'].append('unmeasured joints use gain 1 and offset 0')
    if dyn:
        for key in ('servo_force', 'servo_damping', 'servo_kp', 'motor_delay'):
            vals = [r['mujoco'][key] for r in dyn]
            out['mujoco'][key] = float(np.median(vals))
            out.setdefault('spread', {})[key] = [float(min(vals)), float(max(vals))]
        out['notes'].append('servo_* and motor_delay: median over joints (shared parameters)')
    hw = [r['hardware'] for r in res]
    if any(h != hw[0] for h in hw):
        out['notes'].append('WARNING: the tests used different hardware.yaml mappings')
    path = Path(args.out or RESULTS / 'actuator' / 'actuator_model.yaml')
    save_yaml(path, out)
    print(f'wrote {path}')
    for n in out['notes']:
        print('note:', n)


# ================================================================ CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)

    def marker_args(p):
        p.add_argument('--marker-a', type=int, default=0, help='marker id on the tail-side module')
        p.add_argument('--marker-b', type=int, default=1, help='marker id on the head-side module')
        p.add_argument('--dictionary', default='DICT_4X4_50')
        p.add_argument('--mirrored', action='store_true', help='camera image is mirrored')

    p = sub.add_parser('markers', help='write a printable marker sheet')
    p.add_argument('--out', default='markers.png')
    p.add_argument('--ids', type=int, nargs='+', default=[0, 1])
    p.add_argument('--size-mm', type=float, default=20.)
    p.add_argument('--dpi', type=int, default=300)
    p.add_argument('--dictionary', default='DICT_4X4_50')
    p.set_defaults(fn=cmd_markers)
    p = sub.add_parser('live', help='show the marker angle live (no motors)')
    p.add_argument('--camera', default='0')
    marker_args(p)
    p.set_defaults(fn=cmd_live)
    p = sub.add_parser('run', help='run one test on the robot')
    from .hardware.rig import add_hardware_args
    add_hardware_args(p, camera_default='0')
    marker_args(p)
    p.add_argument('--test', choices=TESTS, required=True)
    p.add_argument('--joint', type=int, default=1, help='1..8, 1 = j01 at the head')
    p.add_argument('--load', default='air', help="air (moving side lifted) or floor (on its wheels), free text")
    p.add_argument('--moving', choices=['head', 'tail'], default='head', help='which side of the joint moves')
    p.add_argument('--amp', type=float, default=25., help='largest sweep/step command, deg (capped by the soft limit)')
    p.add_argument('--seconds', type=float, default=4., help='reference capture length')
    p.add_argument('--root', default=str(DATA / 'actuator'))
    p.set_defaults(fn=cmd_run)
    p = sub.add_parser('sign', help='check the sign of every servo by eye')
    p.add_argument('--port', required=True)
    p.add_argument('--arm', action='store_true')
    p.add_argument('--angle', type=float, default=10.)
    p.add_argument('--hardware', default=str(CONFIG / 'hardware.yaml'))
    p.add_argument('--root', default=str(DATA / 'actuator'))
    p.set_defaults(fn=cmd_sign)
    p = sub.add_parser('analyze', help='static map, step/sine metrics and effective servo model')
    p.add_argument('runs', nargs='+')
    p.add_argument('--reference', help='reference run (servos limp, joint held straight)')
    p.add_argument('--stall-torque', type=float, help='measured stall torque N m (default: datasheet)')
    p.add_argument('--out')
    p.set_defaults(fn=cmd_analyze)
    p = sub.add_parser('summary', help='combine per-joint results')
    p.add_argument('files', nargs='+')
    p.add_argument('--load', help='use only this load condition')
    p.add_argument('--out')
    p.set_defaults(fn=cmd_summary)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == '__main__':
    main()
