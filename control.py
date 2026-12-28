"""Decide when to hold the mouse button in the catch minigame."""

from __future__ import annotations

from collections import deque

from vision import Minigame


class ZoneController:
    """Holding moves the zone right, releasing moves it left.

    The zone and the fish are both extrapolated by `lookahead` seconds, which
    covers the delay between a click and the zone reacting on screen.
    """

    def __init__(self, lookahead: float = 0.2, deadband: float = 0.008):
        self.lookahead = lookahead
        self.deadband = deadband
        self.holding = False
        self._was_holding = False
        self._resync_after = 0.0
        self._history: deque[tuple[float, float, float]] = deque(maxlen=5)

    def update(self, now: float, game: Minigame) -> bool:
        if game.fish is None:
            return self.holding
        self._history.append((now, game.zone_center, game.fish))
        start, zone_before, fish_before = self._history[0]
        elapsed = now - start
        zone_speed = (game.zone_center - zone_before) / elapsed if elapsed > 0 else 0.0
        fish_speed = (game.fish - fish_before) / elapsed if elapsed > 0 else 0.0
        error = (game.fish - game.zone_center) + (fish_speed - zone_speed) * self.lookahead
        if error > self.deadband:
            self.holding = True
        elif error < -self.deadband:
            self.holding = False
        return not self.holding if self._out_of_sync(now, zone_speed) else self.holding

    def _out_of_sync(self, now: float, zone_speed: float) -> bool:
        """True for one frame if the zone keeps moving against the button.

        The game can miss a press or release. It then needs a new one, so the
        caller flips the button for this frame and sets it right in the next.
        """
        wrong_way = zone_speed < -0.05 if self.holding else zone_speed > 0.05
        if not wrong_way or self.holding != self._was_holding:
            self._was_holding = self.holding
            self._resync_after = now + 0.25
            return False
        if now < self._resync_after:
            return False
        self._resync_after = now + 0.35
        return True
