"""What: Time a light on the Nexys A7 until the FPGA holds a decoded picture that shows it.
Why: On the FPGA route the policy sees pictures this old at best, and training has to delay
the simulated pictures alike (RECOGNITION in training/sim/config.py). latency.py answers
the same question for the route through the computer.
Goal: P5 / P50 / P95 of the delay over 200 switches, and a CSV with each of them.

fpga/latency_fpga.sv switches the light and times both ends with the clock of the FPGA. This
script only reads its reports, so neither the computer nor the USB cable is in the number.

Included: exposure and read-out of the camera, its JPEG encoder, USB, sender on the Pi,
Ethernet, the JPEG decoder of the FPGA up to the last pixel of the picture, and the wait
for the next picture, as the light switches at any time.
Not included: finding the snake in the picture and the policy, which this route does not
have yet, and the servos. Add their time to this number. Showing the picture on VGA is not
included either, and does not matter for the snake.

Steps and wiring are in README.md. Run python -m scripts.sysid.latency_fpga --port COM5
"""
import argparse
import csv
import struct
import time
from pathlib import Path

import numpy as np
import serial

from scripts.sysid.latency import transition

CLOCK = 81.25e6                         # Hz, of the memory controller in ethernet_test.sv
MESSAGE = struct.Struct('<4sIIB1088sB')  # latency_fpga.sv describes it
SWITCHES = 200


def messages(board):
    buffer = b''
    while True:
        data = board.read(max(1, board.in_waiting))
        if not data:
            raise SystemExit('The FPGA sends nothing. Check the port and that it holds latency_fpga.')
        buffer += data
        while (start := buffer.find(b'LED!')) >= 0 and len(buffer) >= start + MESSAGE.size:
            message = buffer[start:start + MESSAGE.size]
            if sum(message) % 256:      # cut off or damaged
                buffer = buffer[start + 1:]
                continue
            buffer = buffer[start + MESSAGE.size:]
            _, now, switched, flags, tiles, _ = MESSAGE.unpack(message)
            yield now, switched, flags & 1, flags >> 1, np.frombuffer(tiles, '<u2').reshape(17, 32)[:, :30]


def record(board):
    """Time, time of the last switch, light and tiles of each picture."""
    pictures, switches, missing = [], 0, 0
    for now, switched, on, picture, tiles in messages(board):
        missing = 0 if picture else missing + 1
        if missing == 5:                # 2 s
            raise SystemExit('The FPGA answers but gets no complete picture. '
                             'Check the network cable and sender on the Pi.')
        if not picture:
            continue
        if pictures and switched != pictures[-1][1]:
            switches += 1
            if switches % 10 == 0:
                print(f'{switches}/{SWITCHES}')
        pictures.append((now, switched, on, tiles))
        if switches > SWITCHES:         # the last one only ends the one before
            break
    now, switched, on, tiles = map(np.array, zip(*pictures))
    # The counters start again every 53 s.
    times = np.concatenate([[0], np.cumsum(np.diff(now.astype(np.int64)) % 2**32)]) / CLOCK
    switched = times - (now.astype(np.int64) - switched) % 2**32 / CLOCK
    return times, switched, on, tiles


def find_light(starts, on, tiles):
    """The tile that tells the light on from off best, and how much brighter it gets."""
    settled = np.array([np.median(tiles[b-5:b], axis=0) for b in starts[1:]])
    lit = on[starts[:-1]] == 1
    dark, light = settled[~lit], settled[lit]
    # Not the largest change: LED0 of the board blinks too, with the pictures.
    gap = np.percentile(light, 10, axis=0) - np.percentile(dark, 90, axis=0)
    row, column = np.unravel_index(gap.argmax(), gap.shape)
    off, bright = np.median(dark[:, row, column]), np.median(light[:, row, column])
    print(f'Light in rows {row*64}-{row*64+63}, columns {column*64}-{column*64+63} '
          f'of the picture: OFF {off:.0f}, ON {bright:.0f}')
    if gap.max() <= 0:
        raise SystemExit('Cannot tell the light on from off. Bring the camera closer to the board.')
    return row, column, bright - off


def report(times, switched, on, tiles):
    starts = np.flatnonzero(np.diff(switched, prepend=-np.inf) > 1e-3)  # first picture after each
    row, column, contrast = find_light(starts, on, tiles)
    values = tiles[:, row, column].astype(float)
    folder = Path(__file__).with_name('data')
    folder.mkdir(exist_ok=True)
    path = folder / time.strftime('latency_fpga_%Y%m%d_%H%M%S.csv')
    np.savetxt(path.with_name(path.stem + '_frames.csv'), np.column_stack([times, values]),
               delimiter=',', header='picture_s,brightness', comments='', fmt='%.8f')
    delays = []
    with path.open('x', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['on', 'switch_s', 'picture_s', 'delay_ms'])
        # The first picture belongs to a switch before the recording.
        for a, b in zip(starts[1:-1], starts[2:]):
            hit = transition(values[max(0, a-5):a], values[a:b], on[a], contrast)
            if hit is None:
                writer.writerow([on[a], switched[a], '', ''])
                continue
            delays.append((times[a + hit] - switched[a]) * 1000)
            writer.writerow([on[a], switched[a], times[a + hit], delays[-1]])
    print(path)
    print(f'FPS {(len(times)-1)/(times[-1]-times[0]):.1f}, valid {len(delays)}/{len(starts)-2}')
    if delays:
        print('Light to decoded picture P5 / P50 / P95 (ms):', np.round(np.percentile(delays, [5, 50, 95]), 2))
        print(f'Mean {np.mean(delays):.2f}, std {np.std(delays):.2f}, max {max(delays):.2f} ms')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', required=True)
    args = parser.parse_args()
    with serial.Serial(args.port, 1_000_000, timeout=2) as board:
        report(*record(board))
