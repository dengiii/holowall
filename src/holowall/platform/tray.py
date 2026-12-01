"""System tray icon. Menu actions are posted to the app's command queue,
because OpenGL work has to stay on the main thread."""

from __future__ import annotations

import logging
import threading
from typing import TYPE_CHECKING

from ..icon import make_icon
from ..render.scene import MODEL_EXTENSIONS
from . import windows

if TYPE_CHECKING:
    from ..app import App

log = logging.getLogger(__name__)


def ask_model_file() -> str | None:
    import tkinter as tk
    from tkinter import filedialog

    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        pattern = " ".join(f"*{ext}" for ext in MODEL_EXTENSIONS)
        path = filedialog.askopenfilename(
            title="Open a 3D model",
            filetypes=[("3D models", pattern), ("All files", "*.*")],
        )
    finally:
        root.destroy()
    return path or None


class Tray:
    def __init__(self, app: "App"):
        import pystray
        from pystray import Menu
        from pystray import MenuItem as Item

        self._app = app
        cfg = app.cfg
        post = app.post

        def open_model(icon, item):
            path = ask_model_file()
            if path:
                post("scene", path)

        menu = Menu(
            Item(lambda item: f"HoloWall - {app.status_text()}", None, enabled=False),
            Menu.SEPARATOR,
            Item("Pause", lambda: post("toggle_pause"), checked=lambda item: app.user_paused),
            Item("Tracking", Menu(
                Item("Webcam (eyes)", lambda: post("tracker", "face"),
                     checked=lambda item: cfg.tracker == "face", radio=True),
                Item("Mouse", lambda: post("tracker", "mouse"),
                     checked=lambda item: cfg.tracker == "mouse", radio=True),
                Menu.SEPARATOR,
                Item("Show camera", lambda: post("toggle_preview"),
                     checked=lambda item: app.preview_enabled(), enabled=lambda item: cfg.tracker == "face"),
                Item(lambda item: f"Calibrate (sit {cfg.calibration_distance_cm:g} cm from the screen)",
                     lambda: post("calibrate"), enabled=lambda item: cfg.tracker == "face"),
            )),
            Item("Scene", Menu(
                Item("Demo room", lambda: post("scene", "demo"),
                     checked=lambda item: cfg.scene == "demo", radio=True),
                Item("Open 3D model...", open_model,
                     checked=lambda item: cfg.scene != "demo", radio=True),
                Menu.SEPARATOR,
                Item("Show grid room", lambda: post("toggle_room"), checked=lambda item: cfg.show_room),
            )),
            Menu.SEPARATOR,
            Item("Start with Windows", lambda: post("toggle_startup"),
                 checked=lambda item: windows.get_run_at_startup(), visible=windows.IS_WINDOWS),
            Item("Settings file...", lambda: post("open_config")),
            Item("Quit", lambda: post("quit")),
        )
        self.icon = pystray.Icon("HoloWall", make_icon(64), "HoloWall", menu)
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self.icon.run, name="Tray", daemon=True)
        self._thread.start()

    def refresh(self) -> None:
        try:
            self.icon.update_menu()
        except Exception:  # not every backend supports it
            pass

    def notify(self, message: str, title: str = "HoloWall") -> None:
        try:
            self.icon.notify(message, title)
        except Exception:
            log.info("%s: %s", title, message)

    def stop(self) -> None:
        try:
            self.icon.stop()
        except Exception:
            pass
