"""Run the detection over a recording and print what it sees."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import cv2

from vision import find_hook, read_minigame


def main(folder: Path, output: Path) -> None:
    rows = list(csv.DictReader(open(folder / "frames.csv")))
    video = cv2.VideoCapture(str(folder / "video.mp4"))
    previous = None
    with open(output, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["time", "left", "state", "zone_left", "zone_right", "fish", "progress"])
        for row in rows:  # read in order: seeking in the video is not frame accurate
            ok, image = video.read()
            if not ok:
                break
            game = read_minigame(image)
            state = "minigame" if game else find_hook(image) or "none"
            if state != previous:
                print(f"{float(row['time']):8.2f} s  {state}", flush=True)
                previous = state
            values = [game.zone_left, game.zone_right, game.fish, game.progress] if game else [None] * 4
            writer.writerow([row["time"], row["left"], state, *values])


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
