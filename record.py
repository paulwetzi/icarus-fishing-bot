"""Record the Icarus window and the mouse buttons while fishing by hand.

Writes recordings/<timestamp>/ with
  video.mp4    game window, one video frame per captured frame
  frames.csv   video frame number, time in seconds, left and right button state
  buttons.csv  time in seconds, button, down/up

Nothing is recorded while another window is in front.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import threading
import time
from pathlib import Path

import cv2

from capture import CaptureError, WindowCapture

BUTTONS = {"left": 0x01, "right": 0x02}
GetAsyncKeyState = ctypes.windll.user32.GetAsyncKeyState
GetAsyncKeyState.restype = ctypes.c_short


def pressed(button: str) -> bool:
    return bool(GetAsyncKeyState(BUTTONS[button]) & 0x8000)


def watch_buttons(capture, start, stop, path) -> None:
    state = {name: False for name in BUTTONS}
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["time", "button", "action"])
        while not stop.is_set():
            active = capture.is_foreground()
            for name in BUTTONS:
                now = active and pressed(name)
                if now != state[name]:
                    state[name] = now
                    writer.writerow([f"{time.perf_counter() - start:.4f}", name, "down" if now else "up"])
                    file.flush()
            time.sleep(0.002)


def record(seconds: float, root: Path) -> Path:
    folder = root / time.strftime("%Y-%m-%d_%H-%M-%S")
    folder.mkdir(parents=True)
    stop = threading.Event()
    with WindowCapture() as capture:
        frame = capture.next_frame(timeout=5)
        height, width = frame.image.shape[:2]
        video = cv2.VideoWriter(
            str(folder / "video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (width, height)
        )
        if not video.isOpened():
            raise RuntimeError("Could not open the video file for writing.")
        start = time.perf_counter()
        watcher = threading.Thread(
            target=watch_buttons, args=(capture, start, stop, folder / "buttons.csv")
        )
        watcher.start()
        print(f"RECORDING {width}x{height} to {folder}", flush=True)
        written = missed = 0
        try:
            with open(folder / "frames.csv", "w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(["frame", "time", "left", "right"])
                while time.perf_counter() - start < seconds:
                    following = capture.next_frame(frame.index, timeout=5)
                    missed += following.index - frame.index - 1
                    frame = following
                    if not capture.is_foreground() or frame.image.shape[:2] != (height, width):
                        continue
                    video.write(frame.image)
                    writer.writerow(
                        [written, f"{frame.time - start:.4f}", int(pressed("left")), int(pressed("right"))]
                    )
                    file.flush()
                    written += 1
        except (KeyboardInterrupt, CaptureError) as error:
            print(f"Stopped early: {error or 'interrupted'}", flush=True)
        finally:
            stop.set()
            watcher.join()
            video.release()
    print(f"DONE {written} frames, {missed} missed", flush=True)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seconds", type=float, default=300)
    parser.add_argument("--output", type=Path, default=Path(__file__).parent / "recordings")
    arguments = parser.parse_args()
    record(arguments.seconds, arguments.output)
