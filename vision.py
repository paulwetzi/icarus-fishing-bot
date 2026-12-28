"""Read the fishing state from a frame of the game window.

All positions were measured at 2560x1440 and scale with the window height
around the horizontal centre of the image.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

REFERENCE_HEIGHT = 1440

# left, top, right, bottom at 2560x1440
WATER_BAR = (858, 975, 1789, 1016)
PROGRESS_BAR = (858, 947, 1789, 960)
PANEL_HEADER = (900, 893, 1650, 925)
HOOK_AREA = (640, 200, 1920, 1240)
ROD_KEYS = (2472, 1003, 2516, 1177)  # mouse and key symbols shown while holding the rod
ROD_MARGIN = 12
HEALTH_BAR = (38, 1290, 249, 1313)

ASSETS = Path(__file__).parent / "assets"
HOOK_DIAMETER = 34
# Water without a line scores up to 0.36 with the pale marker, but higher with
# the yellow one, which looks more like a plain blob.
HOOK_THRESHOLDS = {"waiting": 0.46, "bite": 0.52}
HOOK_SEARCH_SCALE = 0.5  # searching at half size is about ten times faster


@dataclass(frozen=True)
class Minigame:
    zone_left: float  # all values are fractions of the bar width, 0..1
    zone_right: float
    fish: float | None  # None if the fish could not be located in this frame
    progress: float

    @property
    def zone_center(self) -> float:
        return (self.zone_left + self.zone_right) / 2


def crop(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    height, width = image.shape[:2]
    scale = height / REFERENCE_HEIGHT
    left, top, right, bottom = box
    x0 = round(width / 2 + (left - 1280) * scale)
    x1 = round(width / 2 + (right - 1280) * scale)
    return image[round(top * scale) : round(bottom * scale), max(0, x0) : x1]


def _longest_run(flags: np.ndarray, bridge: int) -> tuple[int, int] | None:
    """Longest run of True values, ignoring gaps up to `bridge` wide."""
    positions = np.flatnonzero(flags)
    if positions.size == 0:
        return None
    breaks = np.flatnonzero(np.diff(positions) > bridge + 1)
    starts = np.concatenate(([0], breaks + 1))
    ends = np.concatenate((breaks, [positions.size - 1]))
    lengths = positions[ends] - positions[starts]
    best = int(lengths.argmax())
    return int(positions[starts[best]]), int(positions[ends[best]]) + 1


def read_minigame(image: np.ndarray) -> Minigame | None:
    """Return the state of the catch panel, or None if it is not on screen."""
    water = crop(image, WATER_BAR).astype(np.int16)
    if water.size == 0:
        return None
    blue, green, red = water[:, :, 0], water[:, :, 1], water[:, :, 2]
    is_water = (blue > 140) & (green > 110) & (blue >= green - 12) & (blue - red > 15)
    if is_water.mean() < 0.75:
        return None
    # The panel header is a flat dark teal; bright water or sky would not be.
    header = np.median(crop(image, PANEL_HEADER).reshape(-1, 3), axis=0)
    if not (header.max() < 110 and header[0] > header[2]):
        return None

    width = water.shape[1]
    # The catch zone is brightened as a whole. Light reflections are bright in the
    # entire bar, so compare the dark part of each column, not its average.
    dark_red = np.where(is_water, red, 999)
    dark_red.sort(axis=0)
    samples = is_water.sum(axis=0)
    column = dark_red[np.clip(samples // 5, 0, water.shape[0] - 1), np.arange(width)]
    in_zone = (column > 110) & (samples >= water.shape[0] * 0.2)
    zone = _longest_run(in_zone, bridge=round(width * 0.03))
    if zone is None or not 0.05 < (zone[1] - zone[0]) / width < 0.6:
        return None

    # White light reflections are not fish, so they are excluded by saturation.
    whitish = water.min(axis=2) > 170
    fish_columns = (~is_water & ~whitish).sum(axis=0).astype(np.float32)
    window = max(3, round(width * 0.045))
    density = np.convolve(fish_columns, np.ones(window), mode="same")
    fish = None
    if density.max() > 0.12 * window * water.shape[0]:
        center = int(density.argmax())
        left = max(0, center - window // 2)
        weights = fish_columns[left : center + window // 2 + 1]
        fish = float((left + (np.arange(weights.size) * weights).sum() / weights.sum()) / width)

    progress = crop(image, PROGRESS_BAR)
    filled = np.median(progress.max(axis=2), axis=0) > 120
    return Minigame(zone[0] / width, zone[1] / width, fish, float(filled.mean()))


@lru_cache(maxsize=8)
def _hook_template(name: str, height: int) -> np.ndarray:
    template = cv2.imread(str(ASSETS / f"hook_{name}.png"), cv2.IMREAD_GRAYSCALE)
    if template is None:
        raise FileNotFoundError(ASSETS / f"hook_{name}.png")
    scale = HOOK_SEARCH_SCALE * height / REFERENCE_HEIGHT
    return cv2.resize(template, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def find_marker(image: np.ndarray, area=HOOK_AREA) -> str | None:
    """Return "waiting" (pale marker), "bite" (yellow marker) or None.

    The shape finds the marker, the colour of its lines tells the state.
    """
    region = cv2.resize(
        crop(image, area),
        None,
        fx=HOOK_SEARCH_SCALE,
        fy=HOOK_SEARCH_SCALE,
        interpolation=cv2.INTER_AREA,
    )
    gray = region.max(axis=2)  # brightest channel: yellow and pale look alike
    best = (0.0, None)
    for name, threshold in HOOK_THRESHOLDS.items():
        template = _hook_template(name, image.shape[0])
        scores = cv2.matchTemplate(gray, template, cv2.TM_CCOEFF_NORMED)
        _, score, _, (x, y) = cv2.minMaxLoc(scores)
        if score < max(threshold, best[0]):
            continue
        height, width = template.shape
        patch = region[y : y + height, x : x + width]
        lines = patch[template >= np.percentile(template, 80)].astype(np.int16)
        blue, _, red = np.median(lines, axis=0)
        if name == ("bite" if red - blue > 60 else "waiting"):
            best = (score, name)
    return best[1]


def find_yellow_disc(image: np.ndarray, area=HOOK_AREA) -> bool:
    """Colour-only search for the bite marker, independent of the background."""
    region = crop(image, area)
    hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (17, 170, 70), (27, 255, 255))
    count, _, stats, _ = cv2.connectedComponentsWithStats(yellow)
    diameter = HOOK_DIAMETER * image.shape[0] / REFERENCE_HEIGHT
    for _, _, width, height, pixels in stats[1:count]:
        if (
            0.8 < width / height < 1.25
            and 0.75 * diameter < width < 1.35 * diameter
            and pixels > 0.6 * width * height
        ):
            return True
    return False


def find_hook(image: np.ndarray) -> str | None:
    """Return "waiting", "bite" or None."""
    return "bite" if find_yellow_disc(image) else find_marker(image)


@lru_cache(maxsize=2)
def _rod_template(height: int) -> np.ndarray:
    template = cv2.imread(str(ASSETS / "rod_keys.png"), cv2.IMREAD_GRAYSCALE)
    if template is None:
        raise FileNotFoundError(ASSETS / "rod_keys.png")
    scale = height / REFERENCE_HEIGHT
    return cv2.resize(template, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def holds_rod(image: np.ndarray) -> bool:
    """True if the rod is in hand and no menu covers the game.

    Scores are at least 0.95 with the rod and at most 0.6 with other tools or menus.
    """
    left, top, right, bottom = ROD_KEYS
    margin = ROD_MARGIN
    region = crop(image, (left - margin, top - margin, right + margin, bottom + margin))
    scores = cv2.matchTemplate(
        region.max(axis=2), _rod_template(image.shape[0]), cv2.TM_CCOEFF_NORMED
    )
    return float(scores.max()) > 0.8


def read_health(image: np.ndarray) -> float | None:
    """Filled fraction of the health bar, or None if the bar is not visible."""
    bar = crop(image, HEALTH_BAR).max(axis=2)
    # Dark digits lie on the bright filled part, so only look above and below them.
    rows = max(1, bar.shape[0] // 8)
    filled = np.median(np.vstack([bar[:rows], bar[-rows:]]), axis=0) > 150
    run = _longest_run(filled, bridge=2)
    if run is None or run[0] > 3:
        return None
    return run[1] / filled.size
