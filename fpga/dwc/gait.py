"""The gait generator on the FPGA: writes the memory of usb/gait.sv.

It does the work of inference/arduino/cpg: the CPG of training/gait/cpg.py, the limits on
the servos, and stopping when the computer falls silent. The numbers of training/ are
repeated here on purpose, like on the Arduino; test_dwc.py compares the two.

Differences from the Arduino, none of which the policy can see:
  - The CPG takes one exact step per 20 ms instead of ten small ones.
  - The servos get their pulses one after the other within these 20 ms.
  - Standing still is not a mode: without time left to walk the wave has no amplitude.

One instruction is p = (0, p, p if negative or p if not) + (word[x] - word[y]) * factor.
Words have 25 bits. Angles of servos are in 1/8192 deg; phases use all 25 bits for one
turn, so they wrap by themselves.
"""
import numpy as np

# Joint 1 is at the head. After changing these two, build the circuit again.
SIGN = [1] * 8        # +1: a longer pulse turns the part ahead left
# Read from video on 2026-12-26: the joints stood this far from straight while crawling.
# With these the snake turned 27 deg in 6 s instead of 108. Not measured on the horns.
TRIM_DEG = [0., -3., -8., -8., 0., 4.5, 3., 0.]   # if a horn is not mounted exactly straight

FRAME = 0.02          # s between servo pulses, CONTROL_DT in training
RANGES = dict(freq=(0.5, 1.), amp=(30., 50.), phase=(25., 35.), bias=(-25., 25.))
START_PHASE = 45.     # deg between neighbours when the snake lies still
MU, A = 10., 10.      # 1/s, how fast phases and amplitudes settle
LIMIT_DEG = 55.       # joint range of the model
MAX_RATE = 600.       # deg/s, the servo's top speed
TEST_DEG = 20.        # for a switch that is up
US_PER_DEG = 2000 / 180   # 500..2500 us = 180 deg

DEG = 2 ** 13         # units of a servo angle
TURN = 2 ** 25        # units of a phase
TIMEOUT = 3               # s the snake walks on after a command, as on the Arduino; one comes every second
SECOND = 127 * 2 ** 17 // TIMEOUT   # units of time left: dwc_usb.sv writes the byte 0x7F for TIMEOUT
ACTION = 32767 * 2 ** 9   # units of an action of 1
ONE = 2 ** 16         # units of a factor

# The computer reads STATE. The circuit increases "end" before and "start" after changing
# the state, so equal numbers mean that the words in between belong together.
STATE = ['start'] + [f'phase{i}' for i in range(8)] + ['r', 'offset', 'end']
WORD = dict(big=0, small=1, one=2, amp=3, bias=4, inc=5, lag=6, lead=7,
            offset_lead=48, gate=49, minus_gate=50, width=51)
for i in range(8):
    WORD |= {f'zero{i}': 8 + i, f'new{i}': 16 + i, f'now{i}': 24 + i}
# dwc_usb.sv knows these places: the state, the actions and the time left to walk.
WORD |= {name: 32 + i for i, name in enumerate(STATE)}
WORD |= dict(action0=44, action1=45, action2=46, action3=47, left=60)
CONSTANTS = dict(big=2 ** 23, small=2 ** 17, one=1)
NOTHING, ALL, IF_NEGATIVE, IF_POSITIVE = range(4)            # what is kept of p
PLAIN, SINE, PAUSE, PULSE, SWITCH, LAST = range(6)           # see gait.sv


def instruction(x='zero0', y='zero0', factor=0., keep=ALL, what=PLAIN, store=False):
    factor = round(factor * ONE)
    assert -2 ** 17 <= factor < 2 ** 17, factor
    return keep << 34 | store << 33 | what << 30 | WORD[x] << 24 | WORD[y] << 18 | factor & 0x3FFFF


class Program(list):
    def add(self, x, factor=1., keep=ALL, y='zero0', **more):
        """p = kept p + (x - y) * factor"""
        self.append(instruction(x, y, factor, keep, **more))

    def load(self, x, factor=1., y='zero0'):
        self.add(x, factor, NOTHING, y)

    def constant(self, value, keep=ALL, **more):
        base = 'small' if abs(value) < 2 * CONSTANTS['small'] - 2 else 'big'
        self.add(base, value / CONSTANTS[base], keep, **more)

    def store(self, name):
        self.append(instruction(y=name, store=True))

    def limit(self, value):
        """Keep p between -value and value, a number or the word 'gate'."""
        if value == 'gate':
            self.add('minus_gate')
            self.add('gate', keep=IF_NEGATIVE)
            self.add('gate')            # twice the gate may not fit a word
            self.add('minus_gate', keep=IF_POSITIVE)
        else:
            self.constant(-value)
            self.constant(2 * value, IF_NEGATIVE)
            self.constant(-value, IF_POSITIVE)

    def at_most(self, name):
        self.add(name, -1.)
        self.add(name, keep=IF_NEGATIVE)

    def set_gate(self):
        """The limit 'gate' becomes p, or 0 if p is negative."""
        self.add('zero0', keep=IF_POSITIVE)
        self.store('gate')
        self.load('gate', -1.)
        self.store('minus_gate')


def coupling():
    """How the wrong part of each of the 7 phase lags moves the 8 phases within a frame."""
    pull = np.eye(8, 7, -1) - np.eye(8, 7)     # lag j is phase j - phase j+1
    values, vectors = np.linalg.eigh(pull.T @ pull)
    return pull @ vectors @ np.diag((1 - np.exp(-MU * FRAME * values)) / values) @ vectors.T


def program(clock):
    """The list of instructions for one frame. clock: cycles per second."""
    p = Program()
    p.load('end')
    p.add('one')
    p.store('end')

    # Time left to walk: TIMEOUT after each command, runs down to -1 s and stays there.
    p.load('left')
    p.constant(-SECOND * FRAME)
    p.constant(SECOND)
    p.constant(-SECOND, IF_POSITIVE)
    p.store('left')

    # Actions to settings. Without time left amplitude and steering are 0 and the wave fades
    # out; a second later it also stands still.
    def setting(i, name, unit):
        low, high = RANGES[name]
        p.load(f'action{i}', (high - low) / 2 * unit / ACTION)
        if low + high:
            p.constant((high + low) / 2 * unit)
    p.load('left')
    p.set_gate()
    setting(1, 'amp', DEG)
    p.at_most('gate')
    p.store('amp')
    setting(3, 'bias', DEG)
    p.limit('gate')
    p.store('bias')
    setting(0, 'freq', FRAME * TURN)
    p.constant(-SECOND)
    p.at_most('left')
    p.constant(SECOND)
    p.store('inc')
    setting(2, 'phase', TURN / 360)
    p.store('lag')

    # Amplitude r and steering follow their settings, each through a leading value:
    # lead' = A/2 (amp - lead), r' = A/2 (lead - r). This is Eq. 10 in two halves.
    decay = np.exp(-A / 2 * FRAME)
    for goal, lead, value in (('amp', 'lead', 'r'), ('bias', 'offset_lead', 'offset')):
        p.load(value)
        p.add(lead, 1 - decay, y=value)
        p.add(goal, 1 - decay - A / 2 * FRAME * decay, y=lead)
        p.store(value)
        p.load(lead)
        p.add(goal, 1 - decay, y=lead)
        p.store(lead)

    # Phases: the wave moves on and neighbours pull each other towards the lag.
    for i, row in enumerate(coupling()):
        p.load(f'phase{i}')
        p.add('inc')
        p.add('lag', -row.sum())
        for j, factor in enumerate(row):
            p.add(f'phase{j}', factor, y=f'phase{j + 1}')
        p.store(f'new{i}')
    # At rest (left = -1 s) they return to the start position, else the gate is 0.
    p.load('left', -1.)
    p.constant(-SECOND * (1 - FRAME))
    p.set_gate()
    for _ in range(3):
        p.add('minus_gate', -1.9)
    p.set_gate()
    for i in range(8):
        p.load(f'new{i}', -1.)
        p.constant(((-i * START_PHASE + 180) % 360 - 180) / 360 * TURN)
        p.store('width')           # a word wraps, so this is the short way round
        p.load('width')
        p.limit('gate')
        p.add(f'new{i}')
        p.store(f'phase{i}')
    p.load('end')
    p.store('start')

    for i in range(8):
        now, zero = f'now{i}', f'zero{i}'
        p.load(f'phase{i}')
        p.constant(TURN / 1024, what=SINE)     # rounds; then p = r * sine
        p.add('offset')
        p.constant(TEST_DEG * DEG, y=zero, what=SWITCH)
        p.limit(LIMIT_DEG * DEG)
        p.add(now, -1.)
        p.limit(MAX_RATE * FRAME * DEG)
        p.add(now)
        p.store(now)
        us = clock / 1e6
        p.load(now, SIGN[i] * US_PER_DEG * us / DEG)
        p.constant((1500 + TRIM_DEG[i] * US_PER_DEG) * us)
        p.store('width')
        p.add('one', -1., y=zero, what=PULSE)
        p.append(None)                         # the pause fills up the frame, below
        p.add('width', -1.)
        p.add('one', -1., what=PAUSE)
    p.append(instruction(what=LAST))
    pause = Program()
    # Every instruction takes 8 cycles, also the 8 from the sine table. A count takes one
    # more for each number and one to see the end. Pulse and pause of a servo share the rest.
    pause.constant((clock * FRAME - 8 * (len(p) + 8)) / 8 - 2, NOTHING)
    return [pause[0] if code is None else code for code in p]


def memory(clock=100_000_000):
    """The block RAM of gait.sv as 4096 numbers of 9 bits: sine table, program, variables."""
    variables = [0] * 64
    start = {f'phase{i}': round(-i * START_PHASE / 360 * TURN) for i in range(8)}
    for name, value in {**CONSTANTS, **start, 'left': -SECOND}.items():
        value = value % 2 ** 25 << 7
        variables[WORD[name]] = sum((value >> 8 * i & 0xFF) << 9 * i for i in range(4))
    # The first byte behind STATE has a marker that ends the answer. For the byte after
    # it, 0x7F, see dwc_usb.sv.
    variables[WORD['end'] + 1] = 0x100 | 0x7F << 9
    code = program(clock)
    assert len(code) <= 448
    sines = [instruction('r', factor=np.sin(2 * np.pi * i / 512), keep=NOTHING) for i in range(512)]
    words = sines + code + [0] * (448 - len(code)) + variables
    return [word >> 9 * i & 0x1FF for word in words for i in range(4)]


def decode(data):
    """The bytes of STATE to phases (rad), amplitude and steering (deg), or None if
    the circuit was changing them just then."""
    start, *phases, r, offset, end = np.frombuffer(data, '<i4') >> 7
    if start != end:
        return None
    return np.array(phases) * (2 * np.pi / TURN), r / DEG, offset / DEG
