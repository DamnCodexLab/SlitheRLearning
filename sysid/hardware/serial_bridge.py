"""PC side of inference/arduino/policy_servo for system identification: logged, limited,
timed servo commands, sent through webcam/snake_link.SerialLink (the same frames the
closed-loop policy uses, plus the sequence-numbered ones the sketch acknowledges).

All times are seconds of time.perf_counter() minus the run origin t0, the same
clock the camera recorder uses. Commands are in degrees, MuJoCo joint order
(j01 = head) and sign; the servo mapping (pins, signs, trims) lives in policy_servo.ino.

Safety: nothing is sent to the servos until arm(). disarm() stops sending; the sketch then
eases the body back to straight after its 250 ms timeout (policy_servo.ino).
"""
import struct
import threading
import time

import numpy as np

from ..common import CONFIG, N_JOINTS, CsvLog, import_webcam, load_yaml

HANDSHAKE = 'policy_servo ready'
LIMIT_DEG = 55.          # policy_servo.ino LIMIT_DEG
TIMEOUT_S = 0.25         # policy_servo.ino TIMEOUT_MS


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
        self.limit = float(data['soft_limit_deg'])
        self.baud = int(data.get('baud', 115200))
        if not 0 < self.limit <= LIMIT_DEG:
            raise ValueError(f'hardware config: soft_limit_deg must be in (0, {LIMIT_DEG:g}]')

    @classmethod
    def load(cls, path=None):
        return cls(load_yaml(path or CONFIG / 'hardware.yaml'))


def sleep_until(t):
    while True:
        left = t - time.perf_counter()
        if left <= 0:
            return
        time.sleep(left - 0.002 if left > 0.003 else 0)


class FakeBoard:
    """Serial-port stand-in that answers like policy_servo.ino (--port fake): it decodes the
    frames SerialLink writes, acknowledges and answers pings, and prints the once-a-second
    status line. No hardware moves."""

    def __init__(self, clock_offset=12.345678, drift=50e-6, latency=0.002):
        self.start = time.perf_counter()
        self.clock_offset, self.drift, self.latency = clock_offset, drift, latency
        self.lock = threading.Lock()
        self.inbuf = bytearray()
        self.out = bytearray(b'policy_servo ready (waiting for angles)\r\n')
        self.target = np.zeros(N_JOINTS)
        self.n_ok = self.n_bad = 0
        self.last_frame = None
        self.last_report = self.start

    def micros(self, t=None):
        t = time.perf_counter() if t is None else t
        return int(((t - self.start) * (1 + self.drift) + self.clock_offset) * 1e6) % 2**32

    def write(self, data):
        t_rx = time.perf_counter() + self.latency
        with self.lock:
            self.inbuf += data
            while True:
                i = self.inbuf.find(0xA5)
                if i < 0:
                    self.inbuf.clear()
                    return
                del self.inbuf[:i]
                if len(self.inbuf) < 2:
                    return
                need = {0x5A: 19, 0x5B: 21, 0x50: 5}.get(self.inbuf[1])
                if need is None:
                    del self.inbuf[:1]
                    continue
                if len(self.inbuf) < need:
                    return
                frame = bytes(self.inbuf[:need])
                del self.inbuf[:need]
                if sum(frame[2:-1]) & 0xFF != frame[-1]:
                    self.n_bad += 1
                    continue
                seq, us = struct.unpack_from('<H', frame, 2)[0], self.micros(t_rx)
                if frame[1] == 0x50:
                    self.out += f'Q {seq} {us}\r\n'.encode()
                    continue
                angles = np.frombuffer(frame[4 if frame[1] == 0x5B else 2:-1], '<i2') * 0.01
                clamped = int(np.sum(np.abs(angles) > LIMIT_DEG))
                self.target = np.clip(angles, -LIMIT_DEG, LIMIT_DEG)
                self.n_ok += 1
                self.last_frame = t_rx
                if frame[1] == 0x5B:
                    self.out += f'K {seq} {us} {clamped}\r\n'.encode()

    @property
    def in_waiting(self):
        now = time.perf_counter()
        with self.lock:
            if now - self.last_report >= 1.:
                self.last_report = now
                alive = self.last_frame is not None and now - self.last_frame < TIMEOUT_S
                self.out += f'{"ok" if alive else "idle"} {self.n_ok} bad {self.n_bad}\r\n'.encode()
            return len(self.out)

    def read(self, n):
        with self.lock:
            data = bytes(self.out[:n])
            del self.out[:n]
            return data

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
        self.ready = threading.Event()
        self.armed = False
        self.t_armed = None
        self.fault = None
        self.seq = 0
        self.running = True
        self.last_cmd = None
        self.logs = {}
        if log_dir is not None:
            self.logs = {
                'commands': CsvLog(log_dir / 'commands.csv', ['seq', 't_send'] + [f'cmd_j{i:02d}' for i in range(1, 9)]),
                'acks': CsvLog(log_dir / 'acks.csv', ['seq', 't_recv', 'arduino_rx_us', 'clamped']),
                'sync': CsvLog(log_dir / 'sync.csv', ['seq', 't_send', 't_recv', 'arduino_us']),
                'events': CsvLog(log_dir / 'events.csv', ['t', 'kind', 'text']),
            }
        if port != 'fake':
            try:
                import serial  # noqa: F401  (SerialLink opens the port)
            except ImportError as error:
                raise SystemExit('pyserial is missing: pip install pyserial') from error
        link = import_webcam('snake_link').SerialLink
        # Opening a real port resets the Mega; SerialLink waits for it, the sketch then prints its banner.
        self.link = link(FakeBoard() if port == 'fake' else port, self.config.baud, on_line=self._on_line)
        self._wait_ready(ready_timeout)
        self.reader = threading.Thread(target=self._read_loop, daemon=True)
        self.reader.start()

    # ------------------------------------------------------------------ plumbing
    def now(self):
        return time.perf_counter() - self.t0

    def _event(self, kind, text):
        if 'events' in self.logs:
            self.logs['events'].write([self.now(), kind, text])

    def _wait_ready(self, timeout):
        end = time.perf_counter() + timeout
        while not self.ready.is_set() and time.perf_counter() < end:
            self.link.poll()
            time.sleep(0.01)
        if not self.ready.is_set():
            self.link.ser.close()
            raise RuntimeError(f'No "{HANDSHAKE}" banner: upload inference/arduino/policy_servo and check the port')

    def _read_loop(self):
        while self.running:
            try:
                self.link.poll()
            except Exception as error:  # port unplugged
                self.fault = f'serial error: {error}'
                self._event('fault', self.fault)
                return
            time.sleep(0.0005)

    def _full_seq(self, seq16):
        """The sketch echoes seq modulo 2^16; acknowledged commands and pings are recent."""
        return self.seq - ((self.seq - seq16) & 0xFFFF)

    def _on_line(self, t_pc, line):
        t = t_pc - self.t0
        parts = line.split()
        if not parts:
            return
        tag = parts[0]
        try:
            if line.startswith(HANDSHAKE):
                self._event('ready', line)
                self.ready.set()
            elif tag == 'K':
                clamped = int(parts[3])
                if 'acks' in self.logs:
                    self.logs['acks'].write([self._full_seq(int(parts[1])), t, int(parts[2]), clamped])
                if clamped:
                    self._event('clamped', line)
            elif tag == 'Q':
                self.pings[self._full_seq(int(parts[1]))] = (t, int(parts[2]))
                self.ping_event.set()
            elif tag in ('ok', 'idle'):
                self._event('status', line)
                # The sketch reports "idle" when no valid angle frame came for 250 ms.
                if tag == 'idle' and self.armed and t - self.t_armed > 1.5:
                    self.fault = self.fault or 'board timeout: no valid angle frames for 250 ms'
            else:
                self._event('text', line)
        except (IndexError, ValueError):
            self._event('garbled', line)

    # ------------------------------------------------------------------ API
    def sync(self, n=20):
        """Ping round trips that map Arduino micros() onto the PC clock (sync.csv)."""
        rows = []
        for _ in range(n):
            self.seq += 1
            seq = self.seq
            self.ping_event.clear()
            t_send = self.now()
            with self.lock:
                self.link.ping(seq)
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
        """Log the command; it reaches the servos only while armed."""
        if self.fault:
            raise Stop(self.fault)
        cmd = self.check(cmd_deg)
        self.seq += 1
        t = self.now()
        if self.armed:
            with self.lock:
                self.link.send(cmd, self.seq)
        if 'commands' in self.logs:
            self.logs['commands'].write([self.seq, t] + [float(v) for v in cmd])
        self.last_cmd = cmd
        return self.seq

    def arm(self):
        """Start sending commands to the servos (send one first, so the first target is known)."""
        if self.last_cmd is None:
            raise SafetyError('send a command before arming, so the first target is known')
        self.fault = None
        self.t_armed = self.now()
        self.armed = True
        self._event('arm', 'pc')

    def disarm(self, reason='pc'):
        """Stop sending. Never raises: it is the emergency stop. The sketch eases the body
        back to straight once its 250 ms timeout passes."""
        if self.armed:
            self._event('disarm', reason)
        self.armed = False

    def close(self):
        try:
            self.disarm('close')
        finally:
            self.running = False
            if hasattr(self, 'reader'):
                self.reader.join(timeout=1.)
            self.link.ser.close()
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
