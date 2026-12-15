"""Run one hardware experiment: camera recorder, serial bridge and a control script in
its own thread, with the safety checks every real run shares.

Safety (the board runs inference/arduino/policy_servo):
  - Commands reach the servos only with arm=True (the --arm flag). Without it every command
    is logged but nothing is sent, so the servos keep holding straight.
  - Every command passes the soft limit in config/hardware.yaml (SerialBridge.check); the
    sketch also clamps to +-55 deg and limits the servo speed to 600 deg/s (400 before 2026-12-15).
  - Stop keys in the preview window: space, Esc or q. Ctrl+C in the terminal also stops.
  - Stops on: board timeout ("idle") or serial fault, camera failure, the snake leaving the
    arena margin (when tracking is on), and max_s.
  - Every exit path stops sending; the sketch then eases the body back to straight after
    its 250 ms timeout.
"""
import shutil
import threading
import time
import traceback
from pathlib import Path

import numpy as np

from ..common import CONFIG, git_state, load_yaml, save_yaml
from .serial_bridge import HardwareConfig, HardwareRobot, SerialBridge, Stop

STOP_KEYS = {ord(' '), 27, ord('q')}


class StopFlag(threading.Event):
    reason = None

    def stop(self, reason):
        if not self.is_set():
            self.reason = reason
            self.set()


def add_hardware_args(ap, camera_default=None):
    ap.add_argument('--port', required=True, help="serial port, e.g. COM3 or /dev/ttyACM0; 'fake' for a dry run")
    ap.add_argument('--arm', action='store_true',
                    help='send the commands to the servos. Without it nothing moves; commands are still logged')
    ap.add_argument('--camera', default=camera_default,
                    help="camera index or part of its name; 'none' records no video")
    ap.add_argument('--width', type=int, default=0)
    ap.add_argument('--height', type=int, default=0)
    ap.add_argument('--hardware', default=str(CONFIG / 'hardware.yaml'), help='serial settings and soft limit')
    ap.add_argument('--no-preview', action='store_true', help='no window (stop with Ctrl+C)')
    ap.add_argument('--note', default='', help='free text stored in meta.yaml')


def write_meta(run_dir, meta):
    save_yaml(Path(run_dir) / 'meta.yaml', meta)


def run_experiment(run_dir, args, control, max_s, meta, calib=None, geofence_cm=None,
                   overlay=None):
    """control(bridge, robot, stop, log_event) runs in a thread and returns normally when done.

    Returns the termination reason ('completed', 'estop', 'boundary', 'timeout', ...)."""
    run_dir = Path(run_dir)
    hw_path = Path(args.hardware)
    hw = HardwareConfig.load(hw_path)
    shutil.copyfile(hw_path, run_dir / 'hardware.yaml')
    meta = dict(meta, created=time.strftime('%Y-%m-%d %H:%M:%S'), port=args.port, armed=bool(args.arm),
                git=git_state(), note=args.note, max_s=max_s,
                hardware=dict(load_yaml(hw_path), file=str(hw_path)))
    camera = None
    tracker = arena = None
    stop = StopFlag()
    t0 = time.perf_counter()
    result = {'reason': None, 'error': None}
    write_meta(run_dir, dict(meta, status='running'))

    if args.camera not in (None, 'none'):
        from .camera import Arena, CameraRecorder, copy_calibration
        camera = CameraRecorder(args.camera, run_dir, t0, args.width, args.height)
        meta['camera'] = camera.info()
        if calib:
            meta['arena_calibration'] = str(copy_calibration(calib, run_dir))
            arena = Arena(run_dir / 'arena_calib.json')
            if geofence_cm is not None:
                tracker = arena.tracker()
        camera.start()

    bridge = None
    try:
        bridge = SerialBridge(args.port, hw, log_dir=run_dir, t0=t0)
        rtt = bridge.sync(20)
        meta['sync_rtt_median_s'] = rtt
        robot = HardwareRobot(bridge, stop, hw.limit)

        def body():
            try:
                bridge.send(np.zeros(8))
                if args.arm:
                    bridge.arm()
                control(bridge, robot, stop, bridge._event)
                stop.stop('completed')
            except Stop as s:
                stop.stop(s.reason)
            except Exception as error:
                result['error'] = ''.join(traceback.format_exception(error))
                stop.stop(f'error: {error}')
            finally:
                bridge.disarm('control end')

        worker = threading.Thread(target=body, daemon=True)
        if camera is not None:
            time.sleep(0.5)          # first frames before anything moves
        worker.start()
        _supervise(worker, stop, bridge, camera, arena, tracker, geofence_cm, max_s, t0,
                   preview=not args.no_preview and camera is not None, overlay=overlay)
        worker.join(timeout=2.)
        bridge.disarm('end')
        try:
            bridge.sync(10)
        except RuntimeError:
            pass
        meta['overruns'] = robot.overruns
    except KeyboardInterrupt:
        stop.stop('estop (Ctrl+C)')
    except Exception as error:
        stop.stop(f'error: {error}')
        result['error'] = ''.join(traceback.format_exception(error))
    finally:
        if bridge is not None:
            bridge.close()
        if camera is not None:
            meta['frames'] = camera.count
            meta['camera_error'] = camera.error
            camera.close()
        try:
            import cv2
            cv2.destroyAllWindows()
        except Exception:
            pass
    reason = stop.reason or 'unknown'
    meta.update(status='completed' if reason == 'completed' else 'stopped', reason=reason,
                t_end=time.perf_counter() - t0, error=result['error'])
    write_meta(run_dir, meta)
    print(f'{run_dir.name}: {reason}')
    if result['error']:
        print(result['error'])
    return reason


def _supervise(worker, stop, bridge, camera, arena, tracker, geofence_cm, max_s, t0, preview, overlay):
    cv2 = None
    if preview:
        import cv2
        cv2.namedWindow('sysid', cv2.WINDOW_AUTOSIZE)
    last_frame = -1
    try:
        while worker.is_alive():
            now = time.perf_counter() - t0
            if now > max_s:
                stop.stop('timeout')
            if bridge.fault:
                stop.stop(bridge.fault)
            if camera is not None and camera.error:
                stop.stop(camera.error)
            latest = camera.frame() if camera is not None else None
            if latest is not None and latest[0] != last_frame:
                last_frame, t_frame, frame = latest
                view = frame
                if arena is not None:
                    view = arena.warp(frame)
                    if tracker is not None:
                        state = tracker.update(view, t_frame)
                        if state is not None and not state.held:
                            xy = arena.conv(state.points)
                            lo = geofence_cm
                            hi = np.array(arena.real) - geofence_cm
                            if np.any(xy < lo) or np.any(xy > hi):
                                stop.stop('boundary')
                        if preview:
                            view = view.copy()
                            tracker.draw(view, state, arena.conv, 'cm')
                if overlay is not None and preview:
                    view = overlay(view.copy(), frame)
                if preview:
                    cv2.putText(view, f'{now:5.1f}s  space/Esc/q = STOP', (10, view.shape[0] - 12),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                    cv2.imshow('sysid', view)
            if preview:
                if (cv2.waitKey(1) & 0xFF) in STOP_KEYS:
                    stop.stop('estop (key)')
                    bridge.disarm('estop key')
            else:
                time.sleep(0.01)
            if stop.is_set():
                bridge.disarm(stop.reason)
                worker.join(timeout=1.)
                return
    except KeyboardInterrupt:
        stop.stop('estop (Ctrl+C)')
        bridge.disarm('estop Ctrl+C')


def hold(robot, angles, seconds, dt=0.02):
    """Send the same command every control tick for `seconds` (keeps the board's timeout fed)."""
    robot.set_joints(np.asarray(angles, float))
    for _ in range(int(round(seconds / dt))):
        robot.step(dt)
