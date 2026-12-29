from __future__ import annotations

import ctypes
import threading
from ctypes import wintypes

from PIL import Image, ImageDraw
import pystray


APP_NAME = "DBD QTE"
# 显示在托盘气泡与右键菜单里的版本号。必须与 qte_clean.py 的 APP_VERSION
# 同步：两个文件各自独立维护（qte_clean.py 是检测器自身，这里是 UI）。
APP_VERSION = "v33"
MUTEX_NAME = r"Local\DBDQTE.Standalone.SingleInstance"
ERROR_ALREADY_EXISTS = 183


class TrayControl:
    """Thread-safe state shared by the detector and notification icon."""

    def __init__(self, version: str | None = None) -> None:
        self.stop_event = threading.Event()
        self.paused_event = threading.Event()
        self.icon: pystray.Icon | None = None
        self.error: str | None = None
        self.health: str = "运行中"
        self.qte_count = 0
        # Version shown in the tray bubble and menu. The caller (qte_clean.py)
        # passes its APP_VERSION so the two can never drift apart; the module
        # constant remains as a fallback for standalone use.
        self.version = version or APP_VERSION

    @property
    def paused(self) -> bool:
        return self.paused_event.is_set()

    def _title(self) -> str:
        state = "已暂停" if self.paused else self.health
        return f"{APP_NAME} {self.version} - {state} | 自动QTE {self.qte_count} 次"

    def _refresh_icon(self) -> None:
        icon = self.icon
        if icon is None:
            return
        icon.title = self._title()
        try:
            icon.update_menu()
        except Exception:
            pass

    def set_health(self, text: str) -> None:
        self.health = text
        self._refresh_icon()

    def record_qte(self) -> None:
        self.qte_count += 1
        self._refresh_icon()

    def toggle_paused(self) -> None:
        if self.paused_event.is_set():
            self.paused_event.clear()
        else:
            self.paused_event.set()
        self._refresh_icon()

    def refresh(self) -> None:
        self._refresh_icon()

    def request_stop(self) -> None:
        self.stop_event.set()
        icon = self.icon
        if icon is not None:
            try:
                icon.stop()
            except Exception:
                pass


def _make_image(paused: bool = False) -> Image.Image:
    image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    outline = (255, 190, 70, 255) if paused else (0, 210, 190, 255)
    draw.ellipse((4, 4, 60, 60), fill=(18, 22, 26, 255), outline=outline, width=4)
    if paused:
        draw.line((23, 21, 23, 43), fill=outline, width=7)
        draw.line((41, 21, 41, 43), fill=outline, width=7)
    else:
        draw.line((32, 32, 32, 12), fill=(245, 245, 245, 255), width=4)
        draw.ellipse((27, 27, 37, 37), fill=(0, 210, 190, 255))
    return image


def build_icon(control: TrayControl) -> pystray.Icon:
    version = control.version

    def status_text(item) -> str:
        return f"状态：{control.health}" if not control.paused else "状态：已暂停"

    def count_text(item) -> str:
        return f"自动 QTE：{control.qte_count} 次"

    def toggle(icon, item) -> None:
        control.toggle_paused()

    def quit_app(icon, item) -> None:
        control.request_stop()

    menu = pystray.Menu(
        pystray.MenuItem(lambda item: f"版本：{version}", None, enabled=False),
        pystray.MenuItem(status_text, None, enabled=False),
        pystray.MenuItem(count_text, None, enabled=False),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("暂停 / 恢复", toggle, default=True),
        pystray.Menu.SEPARATOR,
        pystray.MenuItem("退出", quit_app),
    )
    icon = pystray.Icon("DBDQTE", _make_image(control.paused), control._title(), menu)
    control.icon = icon
    return icon


def acquire_single_instance():
    """Return a mutex handle, or None if another instance is running."""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create_mutex = kernel32.CreateMutexW
    create_mutex.argtypes = [wintypes.LPVOID, wintypes.BOOL, wintypes.LPCWSTR]
    create_mutex.restype = wintypes.HANDLE
    handle = create_mutex(None, False, MUTEX_NAME)
    if not handle:
        return None
    if ctypes.get_last_error() == ERROR_ALREADY_EXISTS:
        kernel32.CloseHandle(handle)
        return None
    return handle


def release_single_instance(handle) -> None:
    if handle:
        ctypes.WinDLL("kernel32", use_last_error=True).CloseHandle(handle)


def show_already_running() -> None:
    ctypes.windll.user32.MessageBoxW(
        None,
        "DBD QTE 已经在运行。\n请查看右下角通知区域。",
        APP_NAME,
        0x00000040,
    )
