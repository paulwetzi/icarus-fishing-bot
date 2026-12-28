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
HOOK_AREA = (1080, 480, 1480, 1190)  # the line always lands near the centre
ROD_KEYS = (2472, 1003, 2516, 1177)  # mouse and key symbols shown while holding the rod
ROD_MARGIN = 12
HEALTH_BAR = (38, 1290, 249, 1313)

ASSETS = Path(__file__).parent / "assets"
HOOK_DIAMETER = 34
# Water without a line scores up to 0.36 with the pale marker, but higher with
# the yellow one, which looks more like a plain blob.
HOOK_THRESHOLDS = {"waiting": 0.46, "bite": 0.52}
HOOK_COLOR = (125, 178, 165)  # BGR of the pale marker, the same by day and night
HOOK_COLOR_SPREAD = 45
HOOK_SIZES = (1.0, 1.12, 1.06, 0.94)  # the marker shrinks and grows slightly
# With the line in the water scores are at least 0.52, without it at most 0.34.
HOOK_THRESHOLD = 0.43
BITE_THRESHOLD = 0.52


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


def _read_asset(name: str, flags: int) -> np.ndarray:
    image = cv2.imread(str(ASSETS / name), flags)
    if image is None:
        raise FileNotFoundError(ASSETS / name)
    return image


def _hook_likeness(image: np.ndarray) -> np.ndarray:
    """How close every pixel is to the colour of the pale marker, slightly blurred."""
    distance = cv2.absdiff(image, np.array((*HOOK_COLOR, 0), np.float64))
    squared = cv2.transform(cv2.multiply(distance, distance, dtype=cv2.CV_32F), np.ones((1, 3)))
    likeness = cv2.exp(squared / (-2 * HOOK_COLOR_SPREAD**2)) * 100
    return cv2.GaussianBlur(likeness, (0, 0), 0.8)


@lru_cache(maxsize=2)
def _waiting_templates(height: int) -> list[np.ndarray]:
    template = _hook_likeness(_read_asset("hook_waiting.png", cv2.IMREAD_COLOR))
    scale = height / REFERENCE_HEIGHT
    return [
        cv2.resize(template, None, fx=scale * size, fy=scale * size, interpolation=cv2.INTER_LINEAR)
        for size in HOOK_SIZES
    ]


def find_waiting_marker(image: np.ndarray) -> float:
    """Return how well the best spot matches the pale marker (0..1)."""
    likeness = _hook_likeness(crop(image, HOOK_AREA))
    squares = likeness * likeness
    best = 0.0
    for template in _waiting_templates(image.shape[0]):
        scores = cv2.matchTemplate(likeness, template, cv2.TM_CCOEFF_NORMED)
        height, width = template.shape
        rows, columns = scores.shape
        mean = cv2.boxFilter(likeness, -1, (width, height), anchor=(0, 0))[:rows, :columns]
        mean_square = cv2.boxFilter(squares, -1, (width, height), anchor=(0, 0))[:rows, :columns]
        contrast = np.sqrt(np.maximum(mean_square - mean * mean, 0))
        scores *= contrast / (contrast + 3)  # flat areas must not match by chance
        best = max(best, float(scores.max()))
        if best > HOOK_THRESHOLD:
            break  # found, the other sizes are not needed
    return best


@lru_cache(maxsize=2)
def _bite_template(height: int) -> np.ndarray:
    scale = height / REFERENCE_HEIGHT
    template = _read_asset("hook_bite.png", cv2.IMREAD_GRAYSCALE)
    return cv2.resize(template, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def find_bite_marker(image: np.ndarray) -> bool:
    region = crop(image, HOOK_AREA)
    template = _bite_template(image.shape[0])
    scores = cv2.matchTemplate(region.max(axis=2), template, cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(scores)
    if score < BITE_THRESHOLD:
        return False
    height, width = template.shape
    patch = region[y : y + height, x : x + width]
    lines = patch[template >= np.percentile(template, 80)].astype(np.int16)
    blue, _, red = np.median(lines, axis=0)
    return bool(red - blue > 60)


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
    if find_yellow_disc(image) or find_bite_marker(image):
        return "bite"
    return "waiting" if find_waiting_marker(image) > HOOK_THRESHOLD else None


@lru_cache(maxsize=2)
def _rod_template(height: int) -> np.ndarray:
    template = _read_asset("rod_keys.png", cv2.IMREAD_GRAYSCALE)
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
