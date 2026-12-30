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

ASSETS = Path(__file__).parent / "assets"
# The lines of the hook marker are opaque and always have the same colour. The
# yellow filling lets the water shine through, so it is no use for the detection.
HOOK_COLORS = {"waiting": (125, 178, 165), "bite": (30, 165, 232)}  # BGR
HOOK_COLOR_SPREAD = 45
HOOK_SIZES = (1.0, 1.12, 1.06, 0.94)  # the marker shrinks and grows slightly
# The bite marker scores at least 0.56, other things at most 0.35. The pale one
# scores 0.44 or more on most water, but can get lost on very bright water.
HOOK_THRESHOLD = 0.43
ROD_THRESHOLD = 0.8  # with the rod at least 0.96, otherwise at most 0.5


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


def _likeness(image: np.ndarray, color: tuple[int, int, int]) -> np.ndarray:
    """How close every pixel is to a colour (0..100), slightly blurred."""
    distance = cv2.absdiff(image, np.array((*color, 0), np.float64))
    squared = cv2.transform(cv2.multiply(distance, distance, dtype=cv2.CV_32F), np.ones((1, 3)))
    likeness = cv2.exp(squared / (-2 * HOOK_COLOR_SPREAD**2)) * 100
    return cv2.GaussianBlur(likeness, (0, 0), 0.8)


@lru_cache(maxsize=4)
def _hook_templates(kind: str, height: int) -> list[np.ndarray]:
    template = _likeness(_read_asset(f"hook_{kind}.png", cv2.IMREAD_COLOR), HOOK_COLORS[kind])
    scale = height / REFERENCE_HEIGHT
    interpolation = cv2.INTER_AREA if scale < 0.9 else cv2.INTER_LINEAR
    return [
        cv2.resize(template, None, fx=scale * size, fy=scale * size, interpolation=interpolation)
        for size in HOOK_SIZES
    ]


def hook_score(image: np.ndarray, kind: str) -> float:
    """Return how well the best spot matches the "waiting" or "bite" marker (0..1)."""
    likeness = _likeness(crop(image, HOOK_AREA), HOOK_COLORS[kind])
    if likeness.max() < 15:
        return 0.0  # the colour does not occur at all
    squares = likeness * likeness
    best = 0.0
    for template in _hook_templates(kind, image.shape[0]):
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


def find_hook(image: np.ndarray) -> str | None:
    """Return "waiting", "bite" or None."""
    for kind in ("bite", "waiting"):
        if hook_score(image, kind) > HOOK_THRESHOLD:
            return kind
    return None


@lru_cache(maxsize=2)
def _rod_template(height: int) -> tuple[np.ndarray, np.ndarray]:
    """The key symbols and a mask that leaves out the scenery between them."""
    asset = _read_asset("rod_keys.png", cv2.IMREAD_UNCHANGED)
    scale = height / REFERENCE_HEIGHT
    asset = cv2.resize(asset, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    mask = (asset[:, :, 3] > 250).astype(np.float32)
    return asset[:, :, :3].max(axis=2).astype(np.float32), mask


def rod_score(image: np.ndarray) -> float:
    """Return how well the key symbols of the rod match (0..1), whatever is behind them."""
    left, top, right, bottom = ROD_KEYS
    margin = ROD_MARGIN
    height, width = image.shape[:2]
    if width * 9 > height * 16:  # wider than 16:9: the symbols stay at the right edge
        image = image[:, width - height * 16 // 9 :]
    region = crop(image, (left - margin, top - margin, right + margin, bottom + margin))
    template, mask = _rod_template(image.shape[0])
    scores = cv2.matchTemplate(
        region.max(axis=2).astype(np.float32), template, cv2.TM_CCOEFF_NORMED, mask=mask
    )
    scores[~np.isfinite(scores) | (scores > 1.01)] = 0  # flat areas divide by zero
    return float(scores.max())
