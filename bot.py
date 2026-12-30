"""Icarus fishing bot: casts, hooks and reels in fish by watching the game window.

Hold the rod, look at the water and press F8 to start or stop. Ctrl+C quits.
Afterwards other windows can be used, as long as Icarus is not minimized.
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import sys
import time
import winsound
from pathlib import Path

import cv2

from capture import CaptureError, WindowCapture, find_game_window
from control import ZoneController
from mouse import Mouse
from vision import ROD_THRESHOLD, find_hook, read_minigame, rod_score

VK_F8 = 0x77
ERROR_ALREADY_EXISTS = 183

CAST_HOLD = 1.3  # s; shorter presses do not cast
CAST_TIMEOUT = 3.0  # s until the hook marker must be visible
MARKER_LOST = 5.0  # s without the pale marker before it counts as not visible
# 130 of 131 measured bites came 21 to 28 s after the cast.
BITE_TIMEOUT = 60.0  # s without a bite before casting again
UNSEEN_TIMEOUT = 35.0  # the same while the pale marker is not visible, so the line may be gone
CLICK = 0.12
HOOK_HOLD = 0.8  # s to hold while waiting for the minigame to open
HOOK_RETRY = 1.2
CONFIRM_CLICK = 1.9  # s after a catch; puts the fish away. A second click would be a failed throw
AFTER_CATCH = 2.7  # s until the next cast
AFTER_ESCAPE = 1.5
CANCEL_PAUSE = 0.8
RESUME_LOOK = 1.5  # s to look for a line in the water before casting again
ROD_BACK = 1.0  # s the rod must be visible again before fishing continues
ROD_AWAY_LIMIT = 60.0  # s without the rod until fishing ends
FRAME_TIMEOUT = 2.0  # s without a new image while the game is in front
MAX_FAILED_CASTS = 4
IDLE_POLL = 0.03  # s between looks at F8 while not fishing
WATCH_POLL = 3.0  # s between looks for the game window
MIN_GAME_WIDTH = 1000  # px; the loading window is smaller


class StopFishing(Exception):
    """Fishing has to end; the message tells the user why."""


class Fisher:
    """State machine. `step` gets every frame and only uses the frame times."""

    def __init__(self, mouse, log=print):
        self.mouse = mouse
        self.log = log
        self.caught = self.lost = self.failed_casts = 0
        self.state = "ready"
        self.since = 0.0
        self.last_marker = 0.0
        self.streak = 0
        self.progress = 0.0
        self.panel_gone = 0
        self.landed = False
        self.trace: list[tuple] = []  # course of the current minigame
        self.on_escape = lambda trace: None
        self.on_failed_cast = lambda image: None
        self.controller = ZoneController()

    def _enter(self, state: str, now: float) -> None:
        self.state, self.since, self.streak = state, now, 0

    def step(self, now: float, image) -> None:
        getattr(self, "_" + self.state)(now, image)

    def resume(self, now: float) -> None:
        """Continue after a pause; the line may or may not still be out."""
        self._enter("resuming", now)

    def _resuming(self, now: float, image) -> None:
        if now - self.since > RESUME_LOOK or read_minigame(image) or find_hook(image):
            self._enter("ready", now)

    def _ready(self, now: float, image) -> None:
        if read_minigame(image):
            self._start_minigame(now)
        elif find_hook(image):
            self.last_marker = now
            self._enter("waiting", now)
        else:
            self.log("Casting")
            self.mouse.set("left", True)
            self._enter("casting", now)

    def _casting(self, now: float, image) -> None:
        if now - self.since >= CAST_HOLD:
            self.mouse.set("left", False)
            self._enter("flying", now)

    def _flying(self, now: float, image) -> None:
        marker = find_hook(image)
        self.streak = self.streak + 1 if marker else 0
        if self.streak >= 3:
            self.failed_casts = 0
            self.last_marker = now
            self.log("Waiting for a bite")
            self._enter("waiting", now)
        elif now - self.since > CAST_TIMEOUT:
            # The pale marker is hard to see on bright water, the bite signal is not.
            self.log("Hook marker not visible, waiting for a bite anyway")
            self.last_marker = self.since
            self._enter("waiting", now)

    def _cast_failed(self, now: float, reason: str) -> None:
        self.failed_casts += 1
        self.log(f"Cast failed ({reason}), attempt {self.failed_casts} of {MAX_FAILED_CASTS}")
        if self.failed_casts >= MAX_FAILED_CASTS:
            raise StopFishing("casting failed repeatedly; check rod, water and inventory")
        self.mouse.set("right", True)
        self._enter("cancelling", now)

    def _cancelling(self, now: float, image) -> None:
        if now - self.since > CLICK:
            self.mouse.set("right", False)
        if now - self.since > CANCEL_PAUSE:
            self._enter("ready", now)

    def _waiting(self, now: float, image) -> None:
        marker = find_hook(image)
        if marker:
            self.last_marker = now
        self.streak = self.streak + 1 if marker == "bite" else 0
        if self.streak >= 2:
            self.log("Bite")
            self.mouse.set("left", True)
            self._enter("hooking", now)
        elif read_minigame(image):
            self._start_minigame(now)
            return
        visible = now - self.last_marker <= MARKER_LOST
        if self.state == "waiting" and now - self.since > (BITE_TIMEOUT if visible else UNSEEN_TIMEOUT):
            self.on_failed_cast(image)
            self._cast_failed(now, "no bite" if visible else "no bite and no hook marker")

    def _hooking(self, now: float, image) -> None:
        # Keep holding until the minigame is open. The game misses an earlier
        # release and then pushes the zone to the right all the time.
        if read_minigame(image):
            self._start_minigame(now)
        elif now - self.since > HOOK_HOLD:
            self.mouse.set("left", False)
        if self.state == "hooking" and now - self.since > HOOK_RETRY:
            self.last_marker = now
            self._enter("waiting", now)

    def _start_minigame(self, now: float) -> None:
        self.controller = ZoneController()
        self.trace = []
        self.controller.holding = "left" in self.mouse.held
        self.progress, self.panel_gone, self.failed_casts = 0.0, 0, 0
        self._enter("minigame", now)

    def _minigame(self, now: float, image) -> None:
        game = read_minigame(image)
        if game:
            self.panel_gone = 0
            self.progress = game.progress
            self.mouse.set("left", self.controller.update(now, game))
            held = int("left" in self.mouse.held)
            self.trace.append(
                (now - self.since, game.zone_left, game.zone_right, game.fish, game.progress, held)
            )
            return
        self.panel_gone += 1
        if self.panel_gone < 5:
            return
        self.mouse.set("left", False)
        self.landed = self.progress > 0.95
        if self.landed:
            self.caught += 1
        else:
            self.lost += 1
            self.on_escape(self.trace)
        result = "Caught" if self.landed else "Escaped"
        self.log(f"{result} after {now - self.since:.1f} s (caught {self.caught}, escaped {self.lost})")
        self._enter("landing", now)

    def _landing(self, now: float, image) -> None:
        elapsed = now - self.since
        if self.landed:
            self.mouse.set("left", 0 <= elapsed - CONFIRM_CLICK < CLICK)
        if elapsed > (AFTER_CATCH if self.landed else AFTER_ESCAPE):
            self._enter("ready", now)


def log(message: str) -> None:
    if sys.stdout:
        print(f"{time.strftime('%H:%M:%S')}  {message}", flush=True)


def beep(times: int) -> None:
    """One beep: switched on. Two beeps: switched off, for any reason."""
    for _ in range(times):
        winsound.Beep(900, 120)
        time.sleep(0.08)


def save_debug_image(image) -> None:
    folder = Path(__file__).parent / "debug"
    folder.mkdir(exist_ok=True)
    path = folder / f"{time.strftime('%Y-%m-%d_%H-%M-%S')}.png"
    cv2.imwrite(str(path), image)
    log(f"Saved the last image to {path}")


def save_trace(trace: list[tuple]) -> None:
    folder = Path(__file__).parent / "debug"
    folder.mkdir(exist_ok=True)
    path = folder / f"escaped_{time.strftime('%Y-%m-%d_%H-%M-%S')}.csv"
    with open(path, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["time", "zone_left", "zone_right", "fish", "progress", "held"])
        writer.writerows(trace)


class Session:
    """Starts, pauses, resumes and stops a Fisher."""

    def __init__(self, mouse, max_fish: int | None = None):
        self.mouse = mouse
        self.max_fish = max_fish
        self.fisher: Fisher | None = None
        self.paused = False
        self.last_image = 0.0
        self.rod_away_since: float | None = None
        self.rod_back_since: float | None = None

    def update(self, now: float, image, foreground: bool, toggled: bool) -> None:
        """Call for every frame, with image None if no new one arrived."""
        if self.fisher is None:
            if toggled and foreground:
                score = 0.0 if image is None else rod_score(image)
                if score <= ROD_THRESHOLD:
                    log(f"Not started: take the rod in hand and close all menus first (score {score:.2f}).")
                    beep(2)
                    return
                log("Started")
                beep(1)
                self.fisher = Fisher(self.mouse, log)
                self.fisher.on_escape = save_trace
                self.fisher.on_failed_cast = save_debug_image
                self.paused = False
                self.rod_away_since = None
                self.last_image = now
            return
        if toggled:
            self._stop("F8 pressed")
        elif image is None:
            if self.paused or now - self.last_image <= FRAME_TIMEOUT:
                return
            if foreground:
                self._stop("no new image from Icarus")
                return
            self._pause("Icarus shows no image, probably minimized")
        else:
            self.last_image = now
            if not self._rod_ready(now, image):
                return
            if not self.mouse.keep_active():
                return
            if self.paused:
                self.paused = False
                log("Continuing")
                self.fisher.resume(now)
            self._fish(now, image)

    def _pause(self, reason: str) -> None:
        """Pauses make no sound: beeps are only for switching on and off."""
        self.mouse.finish()
        if not self.paused:
            self.paused = True
            log(f"Paused: {reason}. Fishing continues by itself.")

    def _rod_ready(self, now: float, image) -> bool:
        """Never click into menus or with another tool in hand."""
        if rod_score(image) <= ROD_THRESHOLD:
            self.rod_back_since = None
            if self.rod_away_since is None:
                self.rod_away_since = now
                self._pause("a menu is open or the rod is not in hand")
            elif now - self.rod_away_since > ROD_AWAY_LIMIT:
                self._stop("the rod was away for a minute")
            return False
        if self.rod_away_since is None:
            return True
        if self.rod_back_since is None:
            self.rod_back_since = now
        if now - self.rod_back_since < ROD_BACK:
            return False
        self.rod_away_since = None
        return True

    def _fish(self, now: float, image) -> None:
        try:
            self.fisher.step(now, image)
            if self.max_fish and self.fisher.caught >= self.max_fish and self.fisher.state == "ready":
                raise StopFishing(f"{self.max_fish} fish caught")
        except StopFishing as reason:
            self._stop(str(reason))
            save_debug_image(image)

    def _stop(self, reason: str) -> None:
        self.mouse.finish()
        log(f"Stopped: {reason}. Caught {self.fisher.caught}, escaped {self.fisher.lost}.")
        self.fisher = None
        beep(2)


def f8_down() -> bool:
    return bool(ctypes.windll.user32.GetAsyncKeyState(VK_F8) & 0x8000)


def window_exists(hwnd: int) -> bool:
    return bool(ctypes.windll.user32.IsWindow(hwnd))


def only_instance() -> bool:
    """A named mutex disappears with its process, so it cannot be left behind."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateMutexW(None, False, "IcarusFishingBot")
    return ctypes.get_last_error() != ERROR_ALREADY_EXISTS


def run(max_fish: int | None = None, start: bool = False, hwnd: int | None = None) -> None:
    """Fish on F8 until the game window is closed."""
    f8_before = f8_down()
    with WindowCapture(hwnd) as capture:
        mouse = Mouse(capture.hwnd)
        session = Session(mouse, max_fish)
        log("Ready. Hold the rod, look at the water, then press F8 to start or stop.")
        try:
            while True:
                f8 = f8_down()
                toggled, f8_before = f8 and not f8_before, f8
                idle = session.fisher is None and not start
                if idle and not (toggled and capture.is_foreground()):
                    if not window_exists(capture.hwnd):
                        log("Icarus was closed.")
                        return
                    time.sleep(IDLE_POLL)  # no images are taken while the user just plays
                    continue
                capture.border_allowed = not idle
                try:
                    frame = capture.next_frame(timeout=1.0 if idle else 0.05)
                    now, image = frame.time, frame.image
                except CaptureError:
                    if not window_exists(capture.hwnd):
                        log("Icarus was closed.")
                        return
                    now, image = time.perf_counter(), None
                if start and image is not None:
                    start = False
                    session.update(now, image, True, True)
                    continue
                session.update(now, image, idle or capture.is_foreground(), toggled)
        finally:
            if window_exists(mouse.hwnd):
                mouse.finish()


def watch(max_fish: int | None = None) -> None:
    """Wait for Icarus, serve it until it is closed, then wait again."""
    log("Waiting for Icarus")
    while True:
        try:
            run(max_fish, hwnd=find_game_window(MIN_GAME_WIDTH))
            log("Waiting for Icarus")
        except CaptureError:
            pass  # not running yet, or still showing its small loading window
        time.sleep(WATCH_POLL)


def log_to_file() -> None:
    """Without a console window the messages would be lost."""
    folder = Path(__file__).parent / "debug"
    folder.mkdir(exist_ok=True)
    sys.stdout = sys.stderr = open(folder / "bot.log", "w", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--max-fish", type=int, help="stop after this many fish")
    parser.add_argument("--start", action="store_true", help="start at once, without F8")
    parser.add_argument("--watch", action="store_true", help="wait for Icarus and stay ready for its next start")
    options = parser.parse_args()
    if not only_instance():
        log("The bot is already running. Press F8 in Icarus to start fishing.")
        sys.exit()
    if sys.stdout is None:  # started with pythonw
        log_to_file()
    try:
        if options.watch:
            watch(options.max_fish)
        else:
            run(options.max_fish, options.start)
    except KeyboardInterrupt:
        log("Quit")
