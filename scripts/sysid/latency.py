"""What: Time the external LED's transitions in the deployment camera feed.
Why: The camera contributes to the delay measured by servo.py.
Goal: A CSV of event-to-frame delays and serial timing bounds.

Upload inference/arduino/latency_led first. Run python -m scripts.sysid.latency --camera Innomaker --port COM8
"""
import argparse
import csv
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import serial

from inference.vision import Vision, open_camera


def switch(board, on):
    command = b'1' if on else b'0'
    start = perf_counter()
    board.write(command)
    reply = board.read(1)
    end = perf_counter()
    if reply != command:
        raise SystemExit('No matching ACK. Check the port and upload latency_led.')
    return start, end


def read(cap):
    ok, frame = cap.read()
    t = perf_counter()
    if not ok:
        raise RuntimeError('Camera stopped')
    return t, frame


def record(cap, roi, stop, vision):
    x, y, w, h = roi
    samples, processing = [], []
    while not stop.is_set():
        t, frame = read(cap)
        patch = frame[y:y+h, x:x+w]
        samples.append((t, cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).mean()))
        if vision is not None:
            start = perf_counter()
            snake = vision.look(frame, t)
            done = perf_counter()
            processing.append((done, (done - start) * 1000, int(snake is not None)))
    return (*np.array(samples).T, np.asarray(processing))


def measure(board, cap, vision):
    switch(board, True)
    until = perf_counter() + 5  # allow exposure to settle
    while perf_counter() < until:
        _, frame = read(cap)
    scale = min(1, 1100 / frame.shape[1], 650 / frame.shape[0])
    preview = cv2.resize(frame, None, fx=scale, fy=scale)
    box = cv2.selectROI('Select external LED and press Enter', preview, False)
    cv2.destroyAllWindows()
    if not all(box[2:]):
        raise SystemExit('Selection cancelled')
    roi = [round(v / scale) for v in box]
    stop = threading.Event()
    events = []
    with ThreadPoolExecutor(1) as pool:
        video = pool.submit(record, cap, roi, stop, vision)
        try:
            levels = []
            for on in (False, True):
                _, ack = switch(board, on)
                time.sleep(1)
                levels.append((ack + 0.5, perf_counter()))
            # Check the calibration before starting the full run.
            stop.set()
            times, values, _ = video.result()
            dark, light = [values[(times >= a) & (times <= b)] for a, b in levels]
            if not len(dark) or not len(light) or dark.max() >= light.min():
                raise SystemExit('Cannot separate LED levels. Select the LED more tightly and retry.')
            contrast = np.median(light) - np.median(dark)
            print(f'OFF {np.median(dark):.1f}, ON {np.median(light):.1f}')
            stop.clear()
            video = pool.submit(record, cap, roi, stop, vision)
            for i in range(200):
                time.sleep(random.uniform(0.5, 1.5))  # vary phase relative to frames
                if video.done():
                    video.result()
                on = bool(i % 2)
                events.append((*switch(board, on), on))
                if (i + 1) % 10 == 0:
                    print(f'{i + 1}/200')
            time.sleep(1)
        finally:
            stop.set()
    return events, *video.result(), contrast


def transition(before, after, on, contrast):
    """Return the first frame of a confirmed change, or None if ambiguous."""
    if len(before) < 5 or len(after) < 5:
        return None
    # Use five frames on each side to follow slow changes in room lighting.
    old, new = np.median(before), np.median(after[-5:])
    direction = 1 if on else -1
    if direction * (new - old) < contrast / 2:  # assume at least half the calibrated change
        return None
    changed = direction * (after - (old + new) / 2) > 0
    hits = np.flatnonzero(changed[:-1] & changed[1:])
    if not len(hits):
        return None
    remaining = changed[hits[0]:]
    if np.any(~remaining[:-1] & ~remaining[1:]):
        return None
    return hits[0]


def report(events, times, values, processing, contrast):
    folder = Path(__file__).with_name('data')
    folder.mkdir(exist_ok=True)
    prefix = 'latency_loaded_' if processing.size else 'latency_'
    path = folder / (prefix + time.strftime('%Y%m%d_%H%M%S.csv'))
    columns = [times, values]
    header = 'frame_s,brightness'
    if processing.size:
        columns.extend(processing.T)
        header += ',done_s,processing_ms,detected'
        print(f'Detected {int(processing[:, 2].sum())}/{len(times)}')
        print(f'Vision.look P50 (ms): {np.median(processing[:, 1]):.2f}')
    with path.with_name(path.stem + '_frames.csv').open('x') as frames:
        np.savetxt(frames, np.column_stack(columns), delimiter=',',
                   header=header, comments='', fmt='%.8f')
    delays, completed = [], []
    with path.open('x', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['on', 'send_s', 'ack_s', 'frame_s', 'low_ms', 'delay_ms', 'high_ms'])
        for i, (start, ack, on) in enumerate(events):
            end = events[i+1][0] if i+1 < len(events) else np.inf
            a, b = np.searchsorted(times, [start, end])
            hit = transition(values[max(0, a-5):a], values[a:b], on, contrast)
            if hit is None:
                writer.writerow([int(on), start, ack, '', '', '', ''])
                continue
            t = times[a + hit]
            delay = (t - (start + ack) / 2) * 1000
            delays.append(delay)
            if processing.size:
                completed.append((processing[a + hit, 0] - (start + ack) / 2) * 1000)
            writer.writerow([int(on), start, ack, t, (t-ack)*1000, delay, (t-start)*1000])
    print(path)
    print(f'FPS {(len(times)-1)/(times[-1]-times[0]):.1f}, valid {len(delays)}/{len(events)}')
    if completed:
        print('LED to vision completion P5 / P50 / P95 (ms):', np.round(np.percentile(completed, [5, 50, 95]), 2))
    if delays:
        print('LED to frame P5 / P50 / P95 (ms):', np.round(np.percentile(delays, [5, 50, 95]), 2))
        print(f'Mean {np.mean(delays):.2f}, std {np.std(delays):.2f}, max {max(delays):.2f} ms')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', required=True)
    parser.add_argument('--port', required=True)
    parser.add_argument('--loaded', action='store_true', help='run Vision.look before reading the next frame')
    args = parser.parse_args()
    cap, name = open_camera(args.camera)
    try:
        print(name)
        with serial.Serial(args.port, 115200, timeout=1) as board:
            time.sleep(2)  # Mega resets when the port opens
            board.reset_input_buffer()
            try:
                report(*measure(board, cap, Vision(name) if args.loaded else None))
            finally:
                board.write(b'0')
    finally:
        cap.release()
