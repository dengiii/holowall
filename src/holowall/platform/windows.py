"""Windows desktop integration.

Rendering *behind the desktop icons* uses the well-known WorkerW technique:
sending the undocumented message 0x052C to Explorer's "Progman" window makes
it create a WorkerW window between the wallpaper and the icons. We parent our
OpenGL window to it.

Windows 11 24H2 changed the layout: the WorkerW and the icon view
(SHELLDLL_DefView) are now *children* of Progman. There we become a child of
Progman, slotted just below the icon view and above the WorkerW, and the
window has to be layered to show up.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
from ctypes import wintypes as wt
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger(__name__)

IS_WINDOWS = sys.platform == "win32"

# Window styles.
GWL_STYLE = -16
GWL_EXSTYLE = -20
WS_CHILD = 0x40000000
WS_POPUP = 0x80000000
WS_VISIBLE = 0x10000000
WS_CAPTION = 0x00C00000
WS_THICKFRAME = 0x00040000
WS_SYSMENU = 0x00080000
WS_MINIMIZEBOX = 0x00020000
WS_MAXIMIZEBOX = 0x00010000
WS_EX_LAYERED = 0x00080000
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_APPWINDOW = 0x00040000
WS_EX_NOACTIVATE = 0x08000000
LWA_ALPHA = 0x2

SWP_NOSIZE = 0x0001
SWP_NOMOVE = 0x0002
SWP_NOACTIVATE = 0x0010
SWP_FRAMECHANGED = 0x0020
SWP_SHOWWINDOW = 0x0040

SMTO_NORMAL = 0x0
SPI_GETDESKWALLPAPER = 0x0073
SPI_SETDESKWALLPAPER = 0x0014
MONITOR_DEFAULTTONEAREST = 2
DWMWA_EXTENDED_FRAME_BOUNDS = 9
ERROR_ALREADY_EXISTS = 183

# Windows that may be in the foreground without hiding the wallpaper.
_DESKTOP_CLASSES = {
    "Progman", "WorkerW", "Shell_TrayWnd", "Shell_SecondaryTrayWnd",
    "NotifyIconOverflowWindow", "TopLevelWindowForOverflowXamlIsland",
    "Windows.UI.Core.CoreWindow", "XamlExplorerHostIslandWindow",
}

if IS_WINDOWS:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    dwmapi = ctypes.WinDLL("dwmapi")

    LRESULT = ctypes.c_ssize_t
    LONG_PTR = ctypes.c_ssize_t
    WNDENUMPROC = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)

    def _sig(fn, restype, *argtypes):
        fn.restype = restype
        fn.argtypes = argtypes
        return fn

    FindWindowW = _sig(user32.FindWindowW, wt.HWND, wt.LPCWSTR, wt.LPCWSTR)
    FindWindowExW = _sig(user32.FindWindowExW, wt.HWND, wt.HWND, wt.HWND, wt.LPCWSTR, wt.LPCWSTR)
    SendMessageTimeoutW = _sig(user32.SendMessageTimeoutW, LRESULT, wt.HWND, wt.UINT, wt.WPARAM,
                               wt.LPARAM, wt.UINT, wt.UINT, ctypes.POINTER(ctypes.c_size_t))
    EnumWindows = _sig(user32.EnumWindows, wt.BOOL, WNDENUMPROC, wt.LPARAM)
    SetParent = _sig(user32.SetParent, wt.HWND, wt.HWND, wt.HWND)
    _get_long = getattr(user32, "GetWindowLongPtrW", None) or user32.GetWindowLongW
    _set_long = getattr(user32, "SetWindowLongPtrW", None) or user32.SetWindowLongW
    GetWindowLongPtrW = _sig(_get_long, LONG_PTR, wt.HWND, ctypes.c_int)
    SetWindowLongPtrW = _sig(_set_long, LONG_PTR, wt.HWND, ctypes.c_int, LONG_PTR)
    SetWindowPos = _sig(user32.SetWindowPos, wt.BOOL, wt.HWND, wt.HWND, ctypes.c_int, ctypes.c_int,
                        ctypes.c_int, ctypes.c_int, wt.UINT)
    SetLayeredWindowAttributes = _sig(user32.SetLayeredWindowAttributes, wt.BOOL, wt.HWND, wt.DWORD,
                                      wt.BYTE, wt.DWORD)
    ScreenToClient = _sig(user32.ScreenToClient, wt.BOOL, wt.HWND, ctypes.POINTER(wt.POINT))
    IsWindow = _sig(user32.IsWindow, wt.BOOL, wt.HWND)
    GetForegroundWindow = _sig(user32.GetForegroundWindow, wt.HWND)
    GetClassNameW = _sig(user32.GetClassNameW, ctypes.c_int, wt.HWND, wt.LPWSTR, ctypes.c_int)
    IsIconic = _sig(user32.IsIconic, wt.BOOL, wt.HWND)
    IsZoomed = _sig(user32.IsZoomed, wt.BOOL, wt.HWND)
    GetWindowRect = _sig(user32.GetWindowRect, wt.BOOL, wt.HWND, ctypes.POINTER(wt.RECT))
    MonitorFromWindow = _sig(user32.MonitorFromWindow, wt.HMONITOR, wt.HWND, wt.DWORD)
    MonitorFromPoint = _sig(user32.MonitorFromPoint, wt.HMONITOR, wt.POINT, wt.DWORD)
    GetCursorPos = _sig(user32.GetCursorPos, wt.BOOL, ctypes.POINTER(wt.POINT))
    SystemParametersInfoW = _sig(user32.SystemParametersInfoW, wt.BOOL, wt.UINT, wt.UINT, ctypes.c_void_p, wt.UINT)
    DwmGetWindowAttribute = _sig(dwmapi.DwmGetWindowAttribute, ctypes.c_long, wt.HWND, wt.DWORD,
                                 ctypes.c_void_p, wt.DWORD)
    CreateMutexW = _sig(kernel32.CreateMutexW, wt.HANDLE, ctypes.c_void_p, wt.BOOL, wt.LPCWSTR)


# ---------------------------------------------------------------------------
# Process setup
# ---------------------------------------------------------------------------

_mutex = None


def acquire_single_instance(name: str = "Local\\HoloWall.SingleInstance") -> bool:
    """False if another HoloWall is already running."""
    global _mutex
    if not IS_WINDOWS:
        return True
    _mutex = CreateMutexW(None, False, name)
    return ctypes.get_last_error() != ERROR_ALREADY_EXISTS


def enable_dpi_awareness() -> None:
    """Work in physical pixels on every monitor (GLFW does this too)."""
    if not IS_WINDOWS:
        return
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2
        user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except (AttributeError, OSError):
        pass


# ---------------------------------------------------------------------------
# Wallpaper host
# ---------------------------------------------------------------------------

@dataclass
class WallpaperHost:
    parent: int  # window we become a child of
    workerw: int | None
    defview: int | None
    raised_desktop: bool  # Windows 11 24H2+ layout

    def alive(self) -> bool:
        return bool(IsWindow(self.parent))


def _class_name(hwnd) -> str:
    buf = ctypes.create_unicode_buffer(256)
    GetClassNameW(hwnd, buf, 256)
    return buf.value


def find_wallpaper_host() -> WallpaperHost | None:
    progman = FindWindowW("Progman", None)
    if not progman:
        log.error("Progman window not found (is Explorer running?)")
        return None

    result = ctypes.c_size_t()
    # Ask Progman to spawn the WorkerW behind the icons (no-op if it exists).
    SendMessageTimeoutW(progman, 0x052C, 0xD, 0x1, SMTO_NORMAL, 1000, ctypes.byref(result))
    SendMessageTimeoutW(progman, 0x052C, 0, 0, SMTO_NORMAL, 1000, ctypes.byref(result))

    # Windows 11 24H2+: everything lives inside Progman.
    child_workerw = FindWindowExW(progman, None, "WorkerW", None)
    if child_workerw:
        defview = FindWindowExW(progman, None, "SHELLDLL_DefView", None)
        log.info("Desktop layout: Windows 11 24H2+ (WorkerW inside Progman)")
        return WallpaperHost(progman, child_workerw, defview, raised_desktop=True)

    # Older Windows: the WorkerW we want is the top-level window right after
    # the one that hosts the icons.
    found: list[int] = []

    @WNDENUMPROC
    def _enum(hwnd, _lparam):
        if FindWindowExW(hwnd, None, "SHELLDLL_DefView", None):
            w = FindWindowExW(None, hwnd, "WorkerW", None)
            if w:
                found.append(w)
        return True

    EnumWindows(_enum, 0)
    if found:
        log.info("Desktop layout: classic WorkerW")
        return WallpaperHost(found[0], found[0], None, raised_desktop=False)

    log.warning("No WorkerW found; drawing into Progman directly")
    return WallpaperHost(progman, None, None, raised_desktop=False)


def attach_to_desktop(hwnd: int, monitor_rect: tuple[int, int, int, int]) -> WallpaperHost | None:
    """Re-parent ``hwnd`` behind the desktop icons, covering ``monitor_rect``
    (x, y, width, height in virtual-screen pixels)."""
    host = find_wallpaper_host()
    if host is None:
        return None

    style = GetWindowLongPtrW(hwnd, GWL_STYLE) & 0xFFFFFFFF  # may come back sign-extended
    style &= ~(WS_POPUP | WS_CAPTION | WS_THICKFRAME | WS_SYSMENU | WS_MINIMIZEBOX | WS_MAXIMIZEBOX)
    style |= WS_CHILD | WS_VISIBLE
    SetWindowLongPtrW(hwnd, GWL_STYLE, style)

    ex = GetWindowLongPtrW(hwnd, GWL_EXSTYLE) & 0xFFFFFFFF
    ex &= ~WS_EX_APPWINDOW
    ex |= WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW
    if host.raised_desktop:
        ex |= WS_EX_LAYERED
    SetWindowLongPtrW(hwnd, GWL_EXSTYLE, ex)
    if host.raised_desktop:
        SetLayeredWindowAttributes(hwnd, 0, 255, LWA_ALPHA)

    SetParent(hwnd, host.parent)

    x, y, w, h = monitor_rect
    pt = wt.POINT(x, y)
    ScreenToClient(host.parent, ctypes.byref(pt))
    flags = SWP_NOACTIVATE | SWP_SHOWWINDOW | SWP_FRAMECHANGED
    insert_after = host.defview if host.raised_desktop and host.defview else None
    SetWindowPos(hwnd, insert_after, pt.x, pt.y, w, h, flags)
    if host.raised_desktop and host.workerw:
        # Keep Explorer's own wallpaper layer underneath us.
        SetWindowPos(host.workerw, hwnd, 0, 0, 0, 0, SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE)

    log.info("Attached to desktop at %s (client %d,%d)", monitor_rect, pt.x, pt.y)
    return host


def refresh_wallpaper() -> None:
    """Make Explorer repaint the normal wallpaper after we leave."""
    if not IS_WINDOWS:
        return
    buf = ctypes.create_unicode_buffer(520)
    if SystemParametersInfoW(SPI_GETDESKWALLPAPER, len(buf), buf, 0):
        SystemParametersInfoW(SPI_SETDESKWALLPAPER, 0, buf, 0)


def is_window(hwnd) -> bool:
    return bool(IS_WINDOWS and hwnd and IsWindow(hwnd))


# ---------------------------------------------------------------------------
# Is the desktop visible?
# ---------------------------------------------------------------------------

def _frame_rect(hwnd) -> wt.RECT:
    rect = wt.RECT()
    if DwmGetWindowAttribute(hwnd, DWMWA_EXTENDED_FRAME_BOUNDS, ctypes.byref(rect), ctypes.sizeof(rect)) != 0:
        GetWindowRect(hwnd, ctypes.byref(rect))
    return rect


def desktop_covered(monitor_rect: tuple[int, int, int, int], own_hwnd=None) -> bool:
    """True if the foreground window is maximised or fullscreen on our monitor."""
    if not IS_WINDOWS:
        return False
    fg = GetForegroundWindow()
    if not fg or fg == own_hwnd:
        return False
    if _class_name(fg) in _DESKTOP_CLASSES or IsIconic(fg):
        return False

    x, y, w, h = monitor_rect
    ours = MonitorFromPoint(wt.POINT(x + w // 2, y + h // 2), MONITOR_DEFAULTTONEAREST)
    if MonitorFromWindow(fg, MONITOR_DEFAULTTONEAREST) != ours:
        return False
    if IsZoomed(fg):
        return True
    r = _frame_rect(fg)
    return r.left <= x and r.top <= y and r.right >= x + w and r.bottom >= y + h


def cursor_position() -> tuple[int, int] | None:
    if not IS_WINDOWS:
        return None
    pt = wt.POINT()
    if GetCursorPos(ctypes.byref(pt)):
        return pt.x, pt.y
    return None


# ---------------------------------------------------------------------------
# Start with Windows
# ---------------------------------------------------------------------------

_RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"
_RUN_NAME = "HoloWall"


def startup_command() -> str:
    if getattr(sys, "frozen", False):  # PyInstaller build
        return f'"{sys.executable}"'
    exe = Path(sys.executable)
    pythonw = exe.with_name("pythonw.exe")
    return f'"{pythonw if pythonw.exists() else exe}" -m holowall'


def get_run_at_startup() -> bool:
    if not IS_WINDOWS:
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY) as key:
            winreg.QueryValueEx(key, _RUN_NAME)
            return True
    except OSError:
        return False


def set_run_at_startup(enabled: bool) -> None:
    if not IS_WINDOWS:
        return
    import winreg

    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
        if enabled:
            winreg.SetValueEx(key, _RUN_NAME, 0, winreg.REG_SZ, startup_command())
        else:
            try:
                winreg.DeleteValue(key, _RUN_NAME)
            except FileNotFoundError:
                pass


def open_path(path: str | os.PathLike) -> None:
    if IS_WINDOWS:
        os.startfile(str(path))  # type: ignore[attr-defined]
    else:
        import subprocess

        subprocess.Popen(["xdg-open", str(path)])
