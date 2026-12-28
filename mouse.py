"""Mouse buttons for the game window only.

The clicks are posted to the window as messages, so the real mouse stays free
and other windows never receive them. In the background the game ignores clicks
until it is told that it is active.
"""

from __future__ import annotations

import ctypes
import time
from ctypes import wintypes

WM_ACTIVATE = 0x0006
WM_ACTIVATEAPP = 0x001C
MESSAGES = {"left": (0x0201, 0x0202, 0x0001), "right": (0x0204, 0x0205, 0x0002)}  # down, up, flag
SWITCH_DELAY = 0.3  # s after a window switch, so Windows' own messages arrive first

user32 = ctypes.WinDLL("user32", use_last_error=True)
user32.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]


class Mouse:
    """Remembers what it holds, so everything can be released on any exit."""

    def __init__(self, hwnd: int):
        self.hwnd = hwnd
        self.held: set[str] = set()
        self._pretending = False  # the game was told it is active although it is not
        self._background_since: float | None = None

    def _post(self, message: int, wparam: int, lparam: int) -> None:
        if not user32.PostMessageW(self.hwnd, message, wparam, lparam):
            raise RuntimeError("Icarus does not accept messages (closed, or running as administrator?).")

    def _button(self, button: str, down: bool) -> None:
        rect = wintypes.RECT()
        user32.GetClientRect(self.hwnd, ctypes.byref(rect))
        position = (rect.bottom // 2) << 16 | (rect.right // 2)
        down_message, up_message, flag = MESSAGES[button]
        self._post(down_message if down else up_message, flag if down else 0, position)

    def _pretend_active(self, active: bool) -> None:
        self._post(WM_ACTIVATEAPP, int(active), 0)
        self._post(WM_ACTIVATE, int(active), 0)
        self._pretending = active

    def keep_active(self) -> bool:
        """Call for every frame while fishing: handles switching windows.

        Returns False for a moment after a switch, while clicks would be ignored.
        """
        if user32.GetForegroundWindow() == self.hwnd:
            if self._background_since is not None:
                self._release_stuck()
            self._pretending, self._background_since = False, None
            return True
        now = time.perf_counter()
        if self._background_since is None:
            self._background_since, self._pretending = now, False
        if not self._pretending and now - self._background_since > SWITCH_DELAY:
            self._pretend_active(True)
            for button in self.held:  # the switch made the game drop held buttons
                self._button(button, True)
            return False  # let the game handle the activation first
        return self._pretending

    def set(self, button: str, down: bool) -> None:
        if down == (button in self.held):
            return
        self._button(button, down)
        (self.held.add if down else self.held.discard)(button)

    def release_all(self) -> None:
        for button in list(self.held):
            self.set(button, False)

    def _release_stuck(self) -> None:
        """Send "up" for buttons the game may still believe to be pressed.

        A switch between windows can swallow a release. Menus then ignore clicks.
        """
        for button in MESSAGES:
            if button not in self.held:
                self._button(button, False)

    def finish(self) -> None:
        """Release everything and undo the pretended activation."""
        self.release_all()
        self._release_stuck()
        if self._pretending and user32.GetForegroundWindow() != self.hwnd:
            self._pretend_active(False)
        self._pretending, self._background_since = False, None
