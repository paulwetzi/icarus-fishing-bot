"""Live capture of the Icarus window (only that window, not the screen).

Two methods, because Windows 10 draws a yellow border around captured windows
that cannot be switched off:
- While Icarus is fully visible on the main monitor, its area is cut out of the
  desktop image (DXGI duplication, no border).
- While another window covers it, the window itself is captured (Windows Graphics
  Capture, with border).
PrintWindow is not an option: with the game in fullscreen it returns frozen images.
"""

from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes
from dataclasses import dataclass

import numpy as np
from windows_capture import DxgiDuplicationSession, WindowsCapture

GAME_EXE = "icarus-win64-shipping.exe"
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
DWMWA_EXTENDED_FRAME_BOUNDS = 9
DWMWA_CLOAKED = 14
GW_HWNDPREV = 3
GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x20  # click-through overlays
UNCOVERED_DELAY = 1.0  # s without cover before the border goes away again

user32 = ctypes.WinDLL("user32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
dwmapi = ctypes.WinDLL("dwmapi")

WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

user32.GetWindow.argtypes = [wintypes.HWND, wintypes.UINT]
user32.GetWindow.restype = wintypes.HWND
user32.GetWindowLongW.argtypes = [wintypes.HWND, ctypes.c_int]
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.IsIconic.argtypes = [wintypes.HWND]
user32.IsWindow.argtypes = [wintypes.HWND]
user32.EnumWindows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.GetForegroundWindow.restype = wintypes.HWND
user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]
user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
kernel32.OpenProcess.restype = wintypes.HANDLE
kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
kernel32.QueryFullProcessImageNameW.argtypes = [
    wintypes.HANDLE,
    wintypes.DWORD,
    wintypes.LPWSTR,
    ctypes.POINTER(wintypes.DWORD),
]
dwmapi.DwmGetWindowAttribute.argtypes = [
    wintypes.HWND,
    wintypes.DWORD,
    ctypes.c_void_p,
    wintypes.DWORD,
]

# Desktop duplication only works with per-monitor DPI awareness, version 2.
user32.SetProcessDpiAwarenessContext.argtypes = [ctypes.c_void_p]
user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))


class CaptureError(RuntimeError):
    pass


@dataclass(frozen=True)
class CapturedFrame:
    image: np.ndarray  # BGR, client area only
    index: int
    time: float  # time.perf_counter() on arrival


def _exe_name(hwnd: int) -> str:
    pid = wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not handle:
        return ""
    try:
        size = wintypes.DWORD(1024)
        buffer = ctypes.create_unicode_buffer(size.value)
        if not kernel32.QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            return ""
        return buffer.value.rsplit("\\", 1)[-1].lower()
    finally:
        kernel32.CloseHandle(handle)


def _client_size(hwnd: int) -> tuple[int, int]:
    rect = wintypes.RECT()
    user32.GetClientRect(hwnd, ctypes.byref(rect))
    return rect.right, rect.bottom


def find_game_window(min_width: int = 0) -> int:
    """Return the largest visible window of the game process.

    Matching the executable, not the title, avoids browser tabs about Icarus.
    """
    found: list[tuple[int, int]] = []

    def visit(hwnd, _):
        if user32.IsWindowVisible(hwnd) and _exe_name(hwnd) == GAME_EXE:
            width, height = _client_size(hwnd)
            if width >= min_width:
                found.append((width * height, hwnd))
        return True

    user32.EnumWindows(WNDENUMPROC(visit), 0)
    if not found:
        raise CaptureError("Icarus window not found. Is the game running?")
    return max(found)[1]


class BorderedCapture:
    """Keeps the newest frame of the game window available to other threads."""

    def __init__(self, hwnd: int | None = None):
        self.hwnd = hwnd or find_game_window()
        self._condition = threading.Condition()
        self._latest: CapturedFrame | None = None
        self._closed = False
        self._control = None

    def __enter__(self) -> "WindowCapture":
        capture = WindowsCapture(cursor_capture=False, window_hwnd=self.hwnd)

        @capture.event
        def on_frame_arrived(frame, control):
            image = self._client_area(frame.frame_buffer)[:, :, :3].copy()
            with self._condition:
                index = self._latest.index + 1 if self._latest else 0
                self._latest = CapturedFrame(image, index, time.perf_counter())
                self._condition.notify_all()

        @capture.event
        def on_closed():
            with self._condition:
                self._closed = True
                self._condition.notify_all()

        self._control = capture.start_free_threaded()
        return self

    def __exit__(self, *_) -> None:
        if self._control:
            self._control.stop()
            self._control = None

    def _client_area(self, image: np.ndarray) -> np.ndarray:
        """Cut off title bar and borders when the game runs in a window."""
        height, width = image.shape[:2]
        client_width, client_height = _client_size(self.hwnd)
        if (width, height) == (client_width, client_height):
            return image
        bounds = wintypes.RECT()
        origin = wintypes.POINT(0, 0)
        dwmapi.DwmGetWindowAttribute(
            self.hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(bounds), ctypes.sizeof(bounds)
        )
        user32.ClientToScreen(self.hwnd, ctypes.byref(origin))
        left = max(0, origin.x - bounds.left)
        top = max(0, origin.y - bounds.top)
        return image[top : top + client_height, left : left + client_width]

    def next_frame(self, after: int = -1, timeout: float = 2.0) -> CapturedFrame:
        """Wait for a frame newer than index `after`; skips frames that were missed."""

        def ready():
            return self._closed or (self._latest is not None and self._latest.index > after)

        with self._condition:
            arrived = self._condition.wait_for(ready, timeout)
            if self._closed:
                raise CaptureError("The Icarus window was closed.")
            if not arrived:
                raise CaptureError(
                    f"No new image from Icarus for {timeout:.0f} s. Is the window minimized?"
                )
            return self._latest


def _client_box(hwnd: int) -> tuple[int, int, int, int]:
    width, height = _client_size(hwnd)
    origin = wintypes.POINT(0, 0)
    user32.ClientToScreen(hwnd, ctypes.byref(origin))
    return origin.x, origin.y, origin.x + width, origin.y + height


def covering_window(hwnd: int) -> int | None:
    """Return a window that lies in front of `hwnd` and overlaps it, if any."""
    left, top, right, bottom = _client_box(hwnd)
    above = user32.GetWindow(hwnd, GW_HWNDPREV)
    while above:
        if user32.IsWindowVisible(above) and not user32.IsIconic(above):
            rect, cloaked = wintypes.RECT(), wintypes.DWORD()
            user32.GetWindowRect(above, ctypes.byref(rect))
            overlaps = (
                min(right, rect.right) - max(left, rect.left) > 1
                and min(bottom, rect.bottom) - max(top, rect.top) > 1
            )
            if overlaps and not user32.GetWindowLongW(above, GWL_EXSTYLE) & WS_EX_TRANSPARENT:
                dwmapi.DwmGetWindowAttribute(
                    above, DWMWA_CLOAKED, ctypes.byref(cloaked), ctypes.sizeof(cloaked)
                )
                if not cloaked.value:
                    return above
        above = user32.GetWindow(above, GW_HWNDPREV)
    return None


class WindowCapture:
    """Frames of the game window, without a border whenever that is possible."""

    def __init__(self, hwnd: int | None = None):
        self.hwnd = hwnd or find_game_window()
        self.border_allowed = True  # if False, a covered window simply gives no frames
        self._index = -1
        self._desktop: DxgiDuplicationSession | None = None
        self._bordered: BorderedCapture | None = None
        self._bordered_index = -1
        self._uncovered_since: float | None = None

    def __enter__(self) -> "WindowCapture":
        return self

    def __exit__(self, *_) -> None:
        self._close_bordered()
        self._desktop = None

    @property
    def has_border(self) -> bool:
        return self._bordered is not None

    def is_foreground(self) -> bool:
        return user32.GetForegroundWindow() == self.hwnd

    def next_frame(self, after: int = -1, timeout: float = 2.0) -> CapturedFrame:
        """Wait for a new frame. `after` is accepted for clarity; frames never repeat."""
        end = time.perf_counter() + timeout
        while True:
            if not user32.IsWindow(self.hwnd):
                raise CaptureError("The Icarus window was closed.")
            image = None if user32.IsIconic(self.hwnd) else self._try_grab()
            if image is not None:
                self._index += 1
                return CapturedFrame(image, self._index, time.perf_counter())
            if time.perf_counter() >= end:
                raise CaptureError("No new image from Icarus.")
            time.sleep(0.002)

    def _try_grab(self) -> np.ndarray | None:
        if not self._can_use_desktop():
            self._uncovered_since = None
            if self.border_allowed:
                return self._grab_bordered()
            self._close_bordered()
            return None
        if self._bordered:
            now = time.perf_counter()
            self._uncovered_since = self._uncovered_since or now
            if now - self._uncovered_since < UNCOVERED_DELAY:
                return self._grab_bordered()
            self._close_bordered()
        image = self._grab_desktop()
        # A window may have opened in front while the image was taken.
        return image if image is not None and self._can_use_desktop() else None

    def _can_use_desktop(self) -> bool:
        left, top, right, bottom = _client_box(self.hwnd)
        inside = (
            left >= 0
            and top >= 0
            and right <= user32.GetSystemMetrics(0)  # size of the main monitor
            and bottom <= user32.GetSystemMetrics(1)
        )
        return inside and covering_window(self.hwnd) is None

    def _grab_desktop(self) -> np.ndarray | None:
        try:
            if self._desktop is None:
                self._desktop = DxgiDuplicationSession()
            frame = self._desktop.acquire_frame(timeout_ms=20)
        except Exception:  # the library raises plain Exception; access is lost on mode switches and lock screens
            self._desktop = None
            time.sleep(0.1)
            return None
        if frame is None:
            return None
        left, top, right, bottom = _client_box(self.hwnd)
        image = frame.to_numpy()[top:bottom, left:right, :3]
        # The first image of a new session can be entirely black; the game never is.
        return image.copy() if image[::16, ::16].any() else None

    def _grab_bordered(self) -> np.ndarray | None:
        if self._bordered is None:
            self._bordered = BorderedCapture(self.hwnd).__enter__()
            self._bordered_index = -1
        try:
            frame = self._bordered.next_frame(self._bordered_index, timeout=0.05)
        except CaptureError:
            return None
        self._bordered_index = frame.index
        return frame.image

    def _close_bordered(self) -> None:
        if self._bordered:
            self._bordered.__exit__()
            self._bordered = None


def benchmark(seconds: float = 5.0) -> None:
    with WindowCapture() as capture:
        frame = capture.next_frame(timeout=5)
        first, start = frame.index, frame.time
        gaps, changed = [], 0
        while frame.time - start < seconds:
            following = capture.next_frame(frame.index)
            gaps.append((following.time - frame.time) * 1000)
            changed += not np.array_equal(following.image[::8, ::8], frame.image[::8, ::8])
            frame = following
        elapsed = frame.time - start
        gaps.sort()
        print(f"size={frame.image.shape[1]}x{frame.image.shape[0]} foreground={capture.is_foreground()} border={capture.has_border}")
        print(
            f"{(frame.index - first) / elapsed:.1f} frames/s, {changed / elapsed:.1f} changed/s, "
            f"gap median {gaps[len(gaps) // 2]:.1f} ms, p95 {gaps[int(len(gaps) * 0.95)]:.1f} ms"
        )


if __name__ == "__main__":
    benchmark()
