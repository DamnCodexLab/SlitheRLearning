"""PC side of software/arduino/sysid_bridge: logged, limited servo commands.

All times are seconds of time.perf_counter() minus the run origin t0, the same
clock the camera recorder uses. Commands are in degrees, MuJoCo joint order
(j01 = head), before the mapping in config/hardware.yaml.
"""
import queue
import threading
import time

import numpy as np

from ..common import CONFIG, N_JOINTS, CsvLog, load_yaml

HANDSHAKE = 'READY sysid_bridge'


class SafetyError(RuntimeError):
    pass


class Stop(Exception):
    """Raised inside a control loop to end the experiment with a reason."""

    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


class HardwareConfig:
    def __init__(self, data):
        self.data = data
        self.servo_index = np.asarray(data['servo_index'], int)
        self.sign = np.asarray(data['sign'], float)
        self.trim = np.asarray(data.get('trim_deg', [0] * N_JOINTS), float)
        self.center = float(data['center_us'])
        self.us_per_deg = float(data['us_per_deg'])
        self.limit = float(data['soft_limit_deg'])
        self.watchdog_ms = int(data.get('watchdog_ms', 300))
        self.baud = int(data.get('baud', 115200))
        for name, arr in (('servo_index', self.servo_index), ('sign', self.sign), ('trim_deg', self.trim)):
            if arr.shape != (N_JOINTS,):
                raise ValueError(f'hardware config: {name} needs {N_JOINTS} entries')
        if sorted(self.servo_index) != list(range(N_JOINTS)):
            raise ValueError('hardware config: servo_index must be a permutation of 0..7')
        if not set(np.abs(self.sign)) <= {1.}:
            raise ValueError('hardware config: sign entries must be +1 or -1')
        if not 0 < self.limit <= 55:
            raise ValueError('hardware config: soft_limit_deg must be in (0, 55]')
        if np.any(np.abs(self.trim) > 10):
            raise ValueError('hardware config: |trim_deg| above 10 deg looks like a mounting error')

    @classmethod
    def load(cls, path=None):
        return cls(load_yaml(path or CONFIG / 'hardware.yaml'))

    def to_us(self, cmd_deg):
        us = np.empty(N_JOINTS, int)
        logical = np.asarray(cmd_deg, float) + self.trim
        us[self.servo_index] = np.rint(self.center + self.sign * self.us_per_deg * logical).astype(int)
        return us


def sleep_until(t):
    while True:
        left = t - time.perf_counter()
        if left <= 0:
            return
        time.sleep(left - 0.002 if left > 0.003 else 0)


class FakeBoard:
    """Stands in for the serial port and firmware (--port fake): no hardware moves."""

    def __init__(self, clock_offset=12.345678, drift=50e-6, latency=0.002):
        self.replies = queue.Queue()
        self.start = time.perf_counter()
        self.clock_offset, self.drift, self.latency = clock_offset, drift, latency
        self.armed = False
        self.last = 0.
        self.timeout = 0.3
        self.pulse = [1500] * N_JOINTS
        self.led = 0
        self.replies.put(HANDSHAKE + ' 1 8 (fake)\n')

    def micros(self, t=None):
        t = time.perf_counter() if t is None else t
        return int(((t - self.start) * (1 + self.drift) + self.clock_offset) * 1e6) % 2**32

    def write(self, data):
        t_rx = time.perf_counter() + self.latency
        for text in data.decode().splitlines():
            self._handle(text.strip(), t_rx)

    def _handle(self, text, t_rx):
        put, us = self.replies.put, self.micros(t_rx)
        parts = text.split()
        if not parts:
            return
        if parts[0] == 'C' and len(parts) == 2 + N_JOINTS:
            values = [int(v) for v in parts[2:]]
            clamped = sum(abs(v - 1500) > 600 for v in values)
            self.pulse = [min(max(v, 900), 2100) for v in values]
            if self.armed:
                self.last = t_rx
            put(f'K {parts[1]} {us} {us + 150} {clamped}\n')
        elif parts[0] == 'C':
            put(f'E length {us}\n')
        elif parts[0] == 'A':
            self.armed, self.last = True, t_rx
            put(f'S armed {us}\n')
        elif parts[0] == 'D':
            self.armed = False
            put(f'S disarmed {us}\n')
        elif parts[0] == 'P':
            put(f'Q {parts[1]} {us}\n')
        elif parts[0] == 'L':
            self.led = int(parts[1] != '0')
            put(f'G {self.led} {us}\n')
        elif parts[0] == 'T':
            self.timeout = min(max(int(parts[1]), 50), 2000) / 1000
            put(f'S {"armed" if self.armed else "disarmed"} {us}\n')
        else:
            put(f'E parse {us}\n')

    def readline(self):
        if self.armed and time.perf_counter() - self.last > self.timeout:
            self.armed = False
            self.replies.put(f'E timeout {self.micros()}\n')
            self.replies.put(f'S disarmed {self.micros()}\n')
        try:
            return self.replies.get(timeout=0.02).encode()
        except queue.Empty:
            return b''

    def reset_input_buffer(self):
        pass

    def close(self):
        pass


class SerialBridge:
    """Send logged, limited commands. Use as a context manager: it always disarms."""

    def __init__(self, port, config=None, log_dir=None, t0=None, ready_timeout=8.):
        self.config = config or HardwareConfig.load()
        self.t0 = time.perf_counter() if t0 is None else t0
        self.lock = threading.Lock()
        self.pings = {}
        self.ping_event = threading.Event()
        self.state = 'disarmed'
        self.state_event = threading.Event()
        self.fault = None
        self.seq = 0
        self.expect_armed = False
        self.running = True
        self.last_cmd = None
        self.logs = {}
        if log_dir is not None:
            self.logs = {
                'commands': CsvLog(log_dir / 'commands.csv', ['seq', 't_send'] + [f'cmd_j{i:02d}' for i in range(1, 9)]
                                   + [f'us_s{k}' for k in range(N_JOINTS)]),
                'acks': CsvLog(log_dir / 'acks.csv', ['seq', 't_recv', 'arduino_rx_us', 'arduino_wr_us', 'clamped']),
                'sync': CsvLog(log_dir / 'sync.csv', ['seq', 't_send', 't_recv', 'arduino_us']),
                'events': CsvLog(log_dir / 'events.csv', ['t', 'kind', 'text']),
            }
        if port == 'fake':
            self.io = FakeBoard()
        else:
            try:
                import serial
            except ImportError as error:
                raise SystemExit('pyserial is missing: pip install pyserial') from error
            # Opening the port resets the Mega; the sketch then prints its banner.
            self.io = serial.Serial(port, self.config.baud, timeout=0.02)
        self._wait_ready(ready_timeout)
        self.reader = threading.Thread(target=self._read_loop, daemon=True)
        self.reader.start()
        self._write(f'T {self.config.watchdog_ms}')

    # ------------------------------------------------------------------ plumbing
    def now(self):
        return time.perf_counter() - self.t0

    def _event(self, kind, text):
        if 'events' in self.logs:
            self.logs['events'].write([self.now(), kind, text])

    def _wait_ready(self, timeout):
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            line = self.io.readline().decode(errors='replace').strip()
            if line.startswith(HANDSHAKE):
                self._event('ready', line)
                return
        self.io.close()
        raise RuntimeError(f'No "{HANDSHAKE}" banner: upload software/arduino/sysid_bridge and check the port')

    def _write(self, text):
        with self.lock:
            self.io.write((text + '\n').encode())

    def _read_loop(self):
        while self.running:
            try:
                raw = self.io.readline()
            except Exception as error:  # port unplugged
                self.fault = f'serial error: {error}'
                self._event('fault', self.fault)
                return
            if not raw:
                continue
            t = self.now()
            parts = raw.decode(errors='replace').split()
            if not parts:
                continue
            tag = parts[0]
            try:
                if tag == 'K' and 'acks' in self.logs:
                    self.logs['acks'].write([int(parts[1]), t, int(parts[2]), int(parts[3]), int(parts[4])])
                    if int(parts[4]):
                        self._event('clamped', ' '.join(parts))
                elif tag == 'Q':
                    self.pings[int(parts[1])] = (t, int(parts[2]))
                    self.ping_event.set()
                elif tag == 'S':
                    self.state = parts[1]
                    self.state_event.set()
                    self._event('state', parts[1])
                    if parts[1] == 'disarmed' and self.expect_armed:
                        self.fault = self.fault or 'board disarmed unexpectedly'
                elif tag == 'E':
                    self._event('error', ' '.join(parts[1:]))
                    if parts[1] == 'timeout':
                        self.fault = 'firmware watchdog timeout'
                elif tag == 'G':
                    self._event('led', ' '.join(parts[1:]))
                else:
                    self._event('text', ' '.join(parts))
            except (IndexError, ValueError):
                self._event('garbled', raw.decode(errors='replace').strip())

    # ------------------------------------------------------------------ API
    def sync(self, n=20):
        """Ping round trips that map Arduino micros() onto the PC clock (sync.csv)."""
        rows = []
        for _ in range(n):
            self.seq += 1
            seq = self.seq
            self.ping_event.clear()
            t_send = self.now()
            self._write(f'P {seq}')
            end = time.perf_counter() + 0.3
            while seq not in self.pings and time.perf_counter() < end:
                self.ping_event.wait(0.05)
            if seq in self.pings:
                t_recv, us = self.pings.pop(seq)
                rows.append((seq, t_send, t_recv, us))
                if 'sync' in self.logs:
                    self.logs['sync'].write([seq, t_send, t_recv, us])
            time.sleep(0.005)
        if not rows:
            raise RuntimeError('No ping replies from the board')
        rtt = np.array([r[2] - r[1] for r in rows])
        return float(np.median(rtt))

    def check(self, cmd_deg):
        cmd = np.asarray(cmd_deg, float)
        if cmd.shape != (N_JOINTS,) or not np.all(np.isfinite(cmd)):
            raise SafetyError(f'command must be {N_JOINTS} finite angles')
        if np.any(np.abs(cmd) > self.config.limit + 1e-9):
            raise SafetyError(f'command {np.round(cmd, 1)} exceeds soft_limit_deg {self.config.limit}')
        return cmd

    def send(self, cmd_deg):
        if self.fault:
            raise Stop(self.fault)
        cmd = self.check(cmd_deg)
        us = self.config.to_us(cmd)
        self.seq += 1
        t = self.now()
        self._write('C %d %s' % (self.seq, ' '.join(str(int(v)) for v in us)))
        if 'commands' in self.logs:
            self.logs['commands'].write([self.seq, t] + [float(v) for v in cmd] + [int(v) for v in us])
        self.last_cmd = cmd
        return self.seq

    def arm(self, timeout=1.):
        """Attach the servos at the last command (send one first)."""
        if self.last_cmd is None:
            raise SafetyError('send a command before arming, so the first pulse is known')
        self.state_event.clear()
        self._write('A')
        end = time.perf_counter() + timeout
        while self.state != 'armed' and time.perf_counter() < end:
            self.state_event.wait(0.05)
            self.state_event.clear()
        if self.state != 'armed':
            raise RuntimeError('board did not confirm arming')
        self.expect_armed = True
        self.fault = None
        self._event('arm', 'pc')

    def disarm(self, reason='pc'):
        """Detach all servos. Never raises: it is the emergency stop."""
        self.expect_armed = False
        for _ in range(2):
            try:
                self._write('D')
            except Exception:
                pass
        end = time.perf_counter() + 0.5
        while self.state != 'disarmed' and time.perf_counter() < end:
            self.state_event.wait(0.05)
            self.state_event.clear()
        self._event('disarm', reason)

    def close(self):
        try:
            self.disarm('close')
        finally:
            self.running = False
            if hasattr(self, 'reader'):
                self.reader.join(timeout=1.)
            self.io.close()
            for log in self.logs.values():
                log.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class HardwareRobot:
    """The robot interface gait.Gait expects (n_joints, joint_limits, set_joints, step).

    step(dt) sends the current target and waits for the next control tick, so
    gait.CPG produces exactly the commands it produces in simulation."""

    def __init__(self, bridge, stop_event, limit_deg):
        self.bridge = bridge
        self.stop_event = stop_event
        self.n_joints = N_JOINTS
        self.joint_limits = np.tile([-limit_deg, limit_deg], (N_JOINTS, 1)).astype(float)
        self.target = np.zeros(N_JOINTS)
        self.t_next = None
        self.overruns = 0
        self.on_send = None

    def set_joints(self, angles):
        if np.shape(angles) != self.target.shape:
            raise ValueError(f'Expected {self.n_joints} angles')
        self.target[:] = angles

    def step(self, dt):
        if self.stop_event.is_set():
            raise Stop(getattr(self.stop_event, 'reason', 'stop'))
        now = time.perf_counter()
        if self.t_next is None:
            self.t_next = now
        elif now - self.t_next > dt:
            self.overruns += 1
        seq = self.bridge.send(self.target)
        if self.on_send:
            self.on_send(seq)
        self.t_next += dt
        sleep_until(self.t_next)
        return dt


def fit_clock(sync):
    """Map Arduino micros() to PC seconds from sync.csv columns.

    Uses the pings with the shortest round trips; assumes the reply was stamped
    halfway through the round trip. Returns (to_pc, info)."""
    t_send, t_recv = np.asarray(sync['t_send']), np.asarray(sync['t_recv'])
    us = np.unwrap(np.asarray(sync['arduino_us'], float), period=2.**32)
    rtt = t_recv - t_send
    # Fastest 30 % of pings in each burst (rig syncs before and after a run), so the drift
    # fit always sees both ends even if one burst had slower round trips.
    burst = np.concatenate([[0], np.cumsum(np.diff(t_send) > 0.5)])
    keep = np.zeros(len(rtt), bool)
    for b in np.unique(burst):
        sel = burst == b
        keep[sel] = rtt[sel] <= np.quantile(rtt[sel], 0.3) + 1e-9
    mid = (t_send + t_recv)[keep] / 2
    ard = us[keep] * 1e-6
    if len(mid) >= 2 and np.ptp(mid) > 1.:
        slope, intercept = np.polyfit(mid, ard, 1)
    else:
        slope, intercept = 1., float(np.mean(ard - mid))
    resid = ard - (slope * mid + intercept)

    def to_pc(arduino_us):
        a = np.unwrap(np.asarray(arduino_us, float), period=2.**32) * 1e-6
        return (a - intercept) / slope

    return to_pc, {'rtt_median_s': float(np.median(rtt)), 'rtt_min_s': float(rtt.min()),
                   'drift_ppm': float((slope - 1) * 1e6), 'residual_s': float(np.std(resid)),
                   'pings_used': int(keep.sum())}
