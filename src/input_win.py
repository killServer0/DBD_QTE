import ctypes
from ctypes import wintypes
import time
from pathlib import Path


def enable_dpi_awareness() -> None:
    """Make Win32 window and monitor coordinates match physical pixels."""
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


class VirtualInputError(RuntimeError):
    pass


INPUT_KEYBOARD = 1
KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008
VK_SPACE = 0x20
VK_F8 = 0x77
VK_F9 = 0x78

# Key names usable for --key. Values are Windows virtual-key codes.
KEY_NAMES = {
    "space": 0x20,
    "enter": 0x0D,
    "return": 0x0D,
    "tab": 0x09,
    "shift": 0x10,
    "ctrl": 0x11,
    "alt": 0x12,
    "esc": 0x1B,
    "backspace": 0x08,
    **{chr(c): c for c in range(ord("A"), ord("Z") + 1)},
    **{str(d): 0x30 + d for d in range(10)},
    "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73,
    "f5": 0x74, "f6": 0x75, "f7": 0x76, "f8": 0x77,
    "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B,
}


def resolve_key(name: str) -> int:
    """Map a user supplied key name to a virtual-key code."""
    key = (name or "").strip()
    if not key:
        raise ValueError("empty key name")
    lower = key.lower()
    if lower in KEY_NAMES:
        return KEY_NAMES[lower]
    if len(key) == 1:
        upper = key.upper()
        if upper in KEY_NAMES:
            return KEY_NAMES[upper]
    raise ValueError(f"unsupported key: {name}")


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(wintypes.ULONG)),
    ]


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(wintypes.ULONG)),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class INPUT_UNION(ctypes.Union):
    _fields_ = [("ki", KEYBDINPUT), ("mi", MOUSEINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", INPUT_UNION)]


_user32 = ctypes.WinDLL("user32", use_last_error=True)
_GetAsyncKeyState = _user32.GetAsyncKeyState
_GetAsyncKeyState.argtypes = [ctypes.c_int]
_GetAsyncKeyState.restype = ctypes.c_short
_GetForegroundWindow = _user32.GetForegroundWindow
_GetForegroundWindow.restype = wintypes.HWND
_GetWindowThreadProcessId = _user32.GetWindowThreadProcessId
_GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
_GetWindowThreadProcessId.restype = wintypes.DWORD
_SendInput = _user32.SendInput
_SendInput.argtypes = [wintypes.UINT, ctypes.POINTER(INPUT), ctypes.c_int]
_SendInput.restype = wintypes.UINT
_MapVirtualKeyW = _user32.MapVirtualKeyW
_MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
_MapVirtualKeyW.restype = wintypes.UINT

MAPVK_VK_TO_VSC = 0


# Window metadata helpers (no memory access, no injection).
_GetWindowRect = _user32.GetWindowRect
_GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]
_GetWindowRect.restype = wintypes.BOOL
_GetWindowTextLengthW = _user32.GetWindowTextLengthW
_GetWindowTextLengthW.argtypes = [wintypes.HWND]
_GetWindowTextLengthW.restype = ctypes.c_int
_GetWindowTextW = _user32.GetWindowTextW
_GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
_GetWindowTextW.restype = ctypes.c_int
_GetWindowThreadProcessId.restype = wintypes.DWORD
_OpenProcess = ctypes.windll.kernel32.OpenProcess
_OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
_OpenProcess.restype = wintypes.HANDLE
_QueryFullProcessImageNameW = ctypes.windll.kernel32.QueryFullProcessImageNameW
_QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR, ctypes.POINTER(wintypes.DWORD)]
_QueryFullProcessImageNameW.restype = wintypes.BOOL
_CloseHandle = ctypes.windll.kernel32.CloseHandle
_CloseHandle.argtypes = [wintypes.HANDLE]
_CloseHandle.restype = wintypes.BOOL
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000


def _foreground_process_name() -> str:
    hwnd = _GetForegroundWindow()
    pid = wintypes.DWORD()
    _GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    if not pid.value:
        return ""
    handle = _OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
    if not handle:
        return ""
    try:
        buffer = ctypes.create_unicode_buffer(32768)
        size = wintypes.DWORD(len(buffer))
        if not _QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
            return ""
        return Path(buffer.value).name
    finally:
        _CloseHandle(handle)


def is_down(vk: int) -> bool:
    return bool(_GetAsyncKeyState(vk) & 0x8000)


# Games using Raw Input / DirectInput may ignore virtual-key-only events.
# Sending the hardware scan code as well covers both input paths.
SCANCODE_MODE = True


def _scan_code(vk: int) -> int:
    return int(_MapVirtualKeyW(vk, MAPVK_VK_TO_VSC)) & 0xFF


def _send(vk: int, keyup: bool = False) -> None:
    extra = ctypes.pointer(wintypes.ULONG(0))
    flags = KEYEVENTF_KEYUP if keyup else 0
    wscan = 0
    wvk = vk
    if SCANCODE_MODE:
        code = _scan_code(vk)
        if code:
            wscan = code
            wvk = 0
            flags |= KEYEVENTF_SCANCODE
    inp = INPUT(type=INPUT_KEYBOARD, union=INPUT_UNION(ki=KEYBDINPUT(wvk, wscan, flags, 0, extra)))
    if _SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT)) != 1:
        raise VirtualInputError(f"SendInput failed: {ctypes.get_last_error()}")


def key_down(vk: int = VK_SPACE) -> None:
    _send(vk, keyup=False)


def key_up(vk: int = VK_SPACE) -> None:
    _send(vk, keyup=True)


def key_tap(vk: int = VK_SPACE, hold_ms: float = 18.0) -> None:
    """Blocking tap, kept for simple callers and tests."""
    if hold_ms < 0:
        raise ValueError("hold_ms must be >= 0")
    key_down(vk)
    try:
        if hold_ms:
            time.sleep(hold_ms / 1000.0)
    finally:
        key_up(vk)


class NonBlockingTap:
    """Press now, release later, without stalling the detection loop.

    A hard maximum hold time guarantees the key is never left down even if the
    main loop stalls or an unexpected exception skips the release path.
    """

    MAX_HOLD_S = 0.25

    def __init__(self, vk: int = VK_SPACE, hold_ms: float = 18.0) -> None:
        self.vk = vk
        self.hold_s = min(hold_ms / 1000.0, self.MAX_HOLD_S)
        self.release_at: float | None = None
        self.pressed_at: float | None = None
        self._held = False

    def press(self, now: float) -> None:
        if self._held:
            key_up(self.vk)
            self._held = False
        key_down(self.vk)
        self._held = True
        self.pressed_at = now
        self.release_at = now + self.hold_s

    def tick(self, now: float) -> None:
        if not self._held:
            return
        expired = self.release_at is not None and now >= self.release_at
        overrun = (self.pressed_at is not None
                   and now - self.pressed_at >= self.MAX_HOLD_S)
        if expired or overrun:
            key_up(self.vk)
            self._held = False
            self.release_at = None
            self.pressed_at = None

    def release(self) -> None:
        if self._held:
            key_up(self.vk)
            self._held = False
            self.release_at = None
            self.pressed_at = None


def foreground_pid() -> int:
    hwnd = _GetForegroundWindow()
    pid = wintypes.DWORD()
    _GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
    return int(pid.value)


def foreground_title() -> str:
    """Return the title of the current foreground window."""
    hwnd = _GetForegroundWindow()
    length = int(_GetWindowTextLengthW(hwnd))
    if length <= 0:
        return ""
    buffer = ctypes.create_unicode_buffer(length + 1)
    _GetWindowTextW(hwnd, buffer, length + 1)
    return buffer.value


def foreground_process_name() -> str:
    """Return the executable name of the current foreground window."""
    return _foreground_process_name()


def foreground_window_rect():
    """Return (left, top, right, bottom) of the focused window, or None."""
    hwnd = _GetForegroundWindow()
    if not hwnd:
        return None
    rect = wintypes.RECT()
    if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    return (int(rect.left), int(rect.top), int(rect.right), int(rect.bottom))


def game_window_rect(process_names=("DeadByDaylight-Win64-Shipping.exe",
                                     "DeadByDaylight.exe")):
    """Return (left, top, right, bottom) of the game's main window.

    Enumerates top-level windows, matches by process executable name, and
    picks the largest visible window. Returns None when the game is not
    running or has no visible window. This is more reliable than following
    the foreground window at startup: the assistant is usually launched from
    Explorer, so the foreground window is on the desktop monitor, not on the
    monitor the game occupies.
    """
    import os
    target = {n.lower() for n in process_names}
    EnumWindowsProc = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)
    results = []

    def _cb(hwnd, _lparam):
        if not _user32.IsWindowVisible(hwnd):
            return True
        pid = wintypes.DWORD()
        _GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if not pid.value:
            return True
        handle = _OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, int(pid.value))
        if not handle:
            return True
        try:
            buffer = ctypes.create_unicode_buffer(32768)
            size = wintypes.DWORD(len(buffer))
            if not _QueryFullProcessImageNameW(handle, 0, buffer, ctypes.byref(size)):
                return True
            exe = Path(buffer.value).name.lower()
            if exe not in target:
                return True
            # Skip cloaked/mini windows via zero-size check below.
            rect = wintypes.RECT()
            if not _user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return True
            width = rect.right - rect.left
            height = rect.bottom - rect.top
            if width < 200 or height < 200:
                return True
            results.append((width * height,
                            (int(rect.left), int(rect.top),
                             int(rect.right), int(rect.bottom))))
        finally:
            _CloseHandle(handle)
        return True

    _user32.EnumWindows(EnumWindowsProc(_cb), 0)
    if not results:
        return None
    results.sort(reverse=True)
    return results[0][1]


def monitor_for_window(monitors, rect):
    """Pick the mss monitor that contains the largest part of the window."""
    if not rect:
        return None
    left, top, right, bottom = rect
    best = None
    for index in range(1, len(monitors)):
        mon = monitors[index]
        ml, mt = mon["left"], mon["top"]
        mr, mb = ml + mon["width"], mt + mon["height"]
        overlap_w = max(0, min(right, mr) - max(left, ml))
        overlap_h = max(0, min(bottom, mb) - max(top, mt))
        area = overlap_w * overlap_h
        if area > 0 and (best is None or area > best[0]):
            best = (area, index)
    return None if best is None else best[1]


def is_allowed_foreground(process_names=(), title_markers=()) -> bool:
    """Check the focused window against local process and title allowlists."""
    process = foreground_process_name().lower()
    title = foreground_title().lower()
    process_ok = any(process == name.lower() for name in process_names)
    title_ok = any(marker.lower() in title for marker in title_markers)
    return process_ok or title_ok
