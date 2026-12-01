"""User settings, stored as JSON next to the log file.

Windows: %APPDATA%\\HoloWall\\config.json
Other:   ~/.config/holowall/config.json
"""

from __future__ import annotations

import json
import logging
import os
import sys
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

APP_NAME = "HoloWall"

log = logging.getLogger(__name__)


def config_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
        return base / APP_NAME
    base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / APP_NAME.lower()


def config_path() -> Path:
    return config_dir() / "config.json"


@dataclass
class Config:
    # --- Tracking -----------------------------------------------------------
    # "face": webcam eye tracking. "mouse": the cursor stands in for your head
    # (handy without a webcam, and for testing).
    tracker: str = "face"
    camera_index: int = 0
    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 30
    # Horizontal field of view of the webcam. Most laptop webcams are 60-75.
    camera_hfov_deg: float = 65.0
    # Set to true if your camera driver already mirrors the picture.
    camera_mirrored: bool = False
    # Where the camera sits relative to the top-centre of the screen, in cm
    # (x to the right, y up). A typical laptop webcam is ~1 cm above the panel.
    camera_offset_cm: list[float] = field(default_factory=lambda: [0.0, 1.0])
    # Distance between your pupils. 63 mm is the adult average.
    ipd_mm: float = 63.0
    # Multiplier on the estimated distance; "Calibrate" in the tray sets it.
    depth_scale: float = 1.0
    # One Euro filter: lower min_cutoff = smoother when still,
    # higher beta = less lag when moving fast.
    smoothing_min_cutoff: float = 1.0
    smoothing_beta: float = 0.02
    # Where the virtual eye drifts back to when no face is visible (cm).
    rest_eye_cm: list[float] = field(default_factory=lambda: [0.0, 0.0, 60.0])
    # Distance used by the tray's "Calibrate" item (cm).
    calibration_distance_cm: float = 60.0

    # --- Display ------------------------------------------------------------
    monitor: int = 0  # 0 = primary monitor
    # Physical screen diagonal in inches. null = ask the OS (reads EDID).
    screen_diagonal_in: float | None = None
    fps_limit: int = 60
    msaa: int = 4
    # Stop rendering and release the webcam while a maximised or fullscreen
    # window hides the desktop.
    pause_when_covered: bool = True

    # --- Scene --------------------------------------------------------------
    # "demo" or a path to a .glb / .gltf / .obj / .stl / .ply / .off file.
    scene: str = "demo"
    show_room: bool = True
    # Depth of the virtual room behind the screen, as a fraction of its width.
    room_depth_ratio: float = 0.9
    grid_color: list[float] = field(default_factory=lambda: [0.25, 0.8, 1.0])
    # Turntable speed for loaded models (0 = still).
    model_spin_rpm: float = 0.6
    # How far a loaded model sticks out of the screen, as a fraction of its size.
    pop_out: float = 0.15

    @classmethod
    def load(cls, path: Path | None = None) -> "Config":
        path = path or config_path()
        cfg = cls()
        if path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                log.warning("Could not read %s (%s); using defaults", path, exc)
                return cfg
            known = {f.name for f in fields(cls)}
            for key, value in data.items():
                if key in known:
                    setattr(cfg, key, value)
                else:
                    log.warning("Ignoring unknown setting %r in %s", key, path)
        else:
            # Write the defaults so there is a file to edit.
            try:
                cfg.save(path)
            except OSError as exc:
                log.warning("Could not write default config to %s: %s", path, exc)
        return cfg

    def save(self, path: Path | None = None) -> None:
        path = path or config_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
