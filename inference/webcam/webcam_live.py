"""Live webcam viewer.

Usage:
    python -m inference.webcam.webcam_live --list            # show available cameras
    python -m inference.webcam.webcam_live [--camera 0|C170] [--width W --height H] [--mirror]

--camera takes an index or part of a camera name (e.g. "C170").
By default each camera runs at its largest *uncompressed* mode (YUY2/NV12...),
which is the sensor's real resolution on most webcams; bigger MJPG-only modes are
often just upscaled by the driver (e.g. Logitech C170: 1024x768 is a blurry,
cropped upscale of its 640x480 sensor). Frames are shown 1:1, without Windows
display scaling. --width/--height override.

Keys:
    q / Esc  quit
    c        switch to the next camera
    s        save a snapshot (snapshot_YYYYmmdd_HHMMSS.png)
    m        toggle mirror
"""
import argparse
import sys
import time

import cv2


def list_cameras() -> list[str]:
    """Camera names in the order OpenCV's DirectShow backend numbers them."""
    if sys.platform == "win32":
        try:
            from pygrabber.dshow_graph import FilterGraph
            return FilterGraph().get_input_devices()
        except ImportError:
            pass
    # Fallback: probe indices without names.
    names = []
    for i in range(8):
        cap = cv2.VideoCapture(i)
        if not cap.isOpened():
            break
        names.append(f"camera {i}")
        cap.release()
    return names


COMPRESSED = {"MJPG", "H264", "HEVC", "H265"}


def make_dpi_aware() -> None:
    """Stop Windows from bitmap-stretching the OpenCV window on >100% scaling (blurry)."""
    if sys.platform != "win32":
        return
    import ctypes
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # per-monitor DPI aware
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def best_mode(index: int) -> tuple[int, int, str | None]:
    """Best native (width, height, fourcc) for the camera; (0, 0, None) if unknown."""
    if sys.platform != "win32":
        return 0, 0, None
    try:
        from pygrabber.dshow_graph import FilterGraph
        g = FilterGraph()
        g.add_video_input_device(index)
        formats = g.get_input_device().get_formats()
    except Exception:
        return 0, 0, None
    if not formats:
        return 0, 0, None
    # The largest uncompressed size is the real sensor size; bigger compressed
    # modes are driver upscales (C170). At or below it, take the largest mode
    # that still runs >= 15 fps, preferring uncompressed on ties: some cameras
    # (Innomaker U20CAM) only do 1080p at 5 fps raw but 30 fps as MJPG.
    area = lambda f: f["width"] * f["height"]
    raw = [f for f in formats if f["media_type_str"] not in COMPRESSED]
    cap_area = max(map(area, raw)) if raw else max(map(area, formats))
    ok = [f for f in formats if area(f) <= cap_area and f["max_framerate"] >= 15] or formats
    f = max(ok, key=lambda f: (area(f), f["media_type_str"] not in COMPRESSED, f["max_framerate"]))
    return f["width"], f["height"], f["media_type_str"]


# Per-camera driver settings, by part of the camera name. Innomaker U20CAM's
# default colours are pale (snake ribs S~59, red marker S<120): max saturation.
CAMERA_TWEAKS = {
    "innomaker": {cv2.CAP_PROP_SATURATION: 110},
}


def resolve_camera(spec: str, names: list[str]) -> int:
    if spec.isdigit():
        return int(spec)
    for i, n in enumerate(names):
        if spec.lower() in n.lower():
            return i
    sys.exit(f"No camera matching '{spec}'. Available: {names}")


def open_camera(index: int, width: int = 0, height: int = 0) -> cv2.VideoCapture:
    # CAP_DSHOW opens much faster than the default backend on Windows.
    backend = cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera {index}")
    fourcc = None
    if not (width and height):
        width, height, fourcc = best_mode(index)
    # DirectShow drivers differ on the order: C170 wants the pixel format
    # before the size, Innomaker after it (else it falls back to 5-fps YUY2).
    # Setting it on both sides works for both.
    if fourcc and len(fourcc) == 4:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    if width:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fourcc and len(fourcc) == 4:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    names = list_cameras()
    name = names[index].lower() if index < len(names) else ""
    for key, props in CAMERA_TWEAKS.items():
        if key in name:
            for prop, val in props.items():
                cap.set(prop, val)
    return cap


def main() -> None:
    ap = argparse.ArgumentParser(description="Live webcam viewer")
    ap.add_argument("--camera", default="0", help="camera index or part of its name")
    ap.add_argument("--list", action="store_true", help="list cameras and exit")
    ap.add_argument("--width", type=int, default=0, help="0 = camera's native max")
    ap.add_argument("--height", type=int, default=0, help="0 = camera's native max")
    ap.add_argument("--mirror", action="store_true", help="flip horizontally")
    args = ap.parse_args()
    make_dpi_aware()

    names = list_cameras()
    if args.list:
        for i, n in enumerate(names):
            print(f"{i}: {n}")
        return

    index = resolve_camera(args.camera, names)

    def start(i: int) -> cv2.VideoCapture:
        cap = open_camera(i, args.width, args.height)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fcc = int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little").decode(errors="replace")
        name = names[i] if i < len(names) else f"camera {i}"
        print(f"[{i}] {name} opened at {w}x{h} {fcc}")
        return cap

    try:
        cap = start(index)
    except RuntimeError as e:
        sys.exit(str(e))
    print("Keys: q quit, c next camera, s snapshot, m mirror.")

    win = "Webcam"
    # AUTOSIZE: window matches the frame, shown pixel-for-pixel (no stretching).
    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    mirror = args.mirror
    fps, last = 0.0, time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Frame grab failed, stopping.")
                break
            if mirror:
                frame = cv2.flip(frame, 1)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now
            shown = frame.copy()
            cv2.putText(shown, f"{fps:5.1f} FPS", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow(win, shown)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                name = time.strftime("snapshot_%Y%m%d_%H%M%S.png")
                cv2.imwrite(name, frame)
                print(f"Saved {name}")
            if key == ord("m"):
                mirror = not mirror
            if key == ord("c") and len(names) > 1:
                cap.release()
                index = (index + 1) % len(names)
                try:
                    cap = start(index)
                except RuntimeError as e:
                    print(e)
                    break
            # Window closed with the X button.
            if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
