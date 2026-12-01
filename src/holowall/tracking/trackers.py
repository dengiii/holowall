"""Head trackers: produce the viewer's eye position in screen space (cm)."""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable

import cv2
import numpy as np

from ..config import Config
from .camera import Camera
from .detectors import FaceObservation, create_detector
from .filters import OneEuroFilter
from .geometry import CameraModel, eye_position_cm

log = logging.getLogger(__name__)

PREVIEW_WINDOW = "HoloWall - camera"


@dataclass(frozen=True)
class EyeSample:
    position_cm: np.ndarray | None  # smoothed eye position, None until first seen
    tracking: bool  # a face was found in the most recent frame
    last_seen: float  # time.monotonic() of the last detection


class Tracker:
    """Common interface. Subclasses fill in the details."""

    status: str = ""
    preview: bool = False

    def start(self) -> None: ...

    def stop(self) -> None: ...

    def set_paused(self, paused: bool) -> None: ...

    def sample(self) -> EyeSample:
        raise NotImplementedError

    def calibrate(self, distance_cm: float) -> float | None:
        """Make the current measured distance read as ``distance_cm``.

        Returns the new depth scale, or None if calibration is not possible.
        """
        return None


class FaceTracker(Tracker):
    """Webcam + face landmarks, running on a background thread."""

    def __init__(self, config: Config, screen_half_height_cm: float):
        self._cfg = config
        self._half_h = screen_half_height_cm
        self._lock = threading.Lock()
        self._sample = EyeSample(None, False, 0.0)
        self._z_raw: float | None = None
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._filter = OneEuroFilter(config.smoothing_min_cutoff, config.smoothing_beta)
        self._thread: threading.Thread | None = None
        self._preview_open = False
        self.preview = False
        self.status = "Starting"

    # --- control ------------------------------------------------------------
    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="FaceTracker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def set_paused(self, paused: bool) -> None:
        if paused:
            self._paused.set()
        else:
            self._paused.clear()

    def sample(self) -> EyeSample:
        with self._lock:
            return self._sample

    def calibrate(self, distance_cm: float) -> float | None:
        with self._lock:
            z_raw, tracking = self._z_raw, self._sample.tracking
        if not tracking or not z_raw:
            return None
        self._cfg.depth_scale = float(distance_cm / z_raw)
        log.info("Calibrated: depth_scale=%.3f (raw distance %.1f cm)", self._cfg.depth_scale, z_raw)
        return self._cfg.depth_scale

    # --- worker -------------------------------------------------------------
    def _run(self) -> None:
        try:
            detector = create_detector()
        except Exception:
            log.exception("No face detector available")
            self.status = "Face detector unavailable"
            return
        log.info("Face detector: %s", detector.name)

        cfg = self._cfg
        cam: Camera | None = None
        failures = 0
        retry_s = 2.0
        try:
            while not self._stop.is_set():
                if self._paused.is_set():
                    if cam is not None:
                        cam.release()
                        cam = None
                    self._close_preview()
                    self.status = "Paused"
                    self._stop.wait(0.2)
                    continue

                if cam is None:
                    cam = Camera(cfg.camera_index, cfg.camera_width, cfg.camera_height, cfg.camera_fps)
                    if not cam.open():
                        cam = None
                        if self.status != "Camera unavailable":
                            log.warning("Camera %d unavailable (in use, unplugged, or blocked in "
                                        "Windows camera privacy settings); retrying", cfg.camera_index)
                        self.status = "Camera unavailable"
                        self._stop.wait(retry_s)
                        retry_s = min(retry_s * 1.5, 15.0)
                        continue
                    failures = 0
                    retry_s = 2.0

                frame = cam.read()
                if frame is None:
                    failures += 1
                    if failures > 30:
                        log.warning("Camera stopped delivering frames; reopening")
                        cam.release()
                        cam = None
                    self._stop.wait(0.03)
                    continue
                failures = 0

                now = time.monotonic()
                obs = detector.detect(frame, now)
                self._update(obs, frame.shape[1], frame.shape[0], now)
                self._handle_preview(frame, obs)
        except Exception:
            log.exception("Face tracker crashed")
            self.status = "Tracker error (see log)"
        finally:
            if cam is not None:
                cam.release()
            self._close_preview()
            detector.close()

    def _update(self, obs: FaceObservation | None, width: int, height: int, now: float) -> None:
        if obs is None:
            with self._lock:
                s = self._sample
                self._sample = EyeSample(s.position_cm, False, s.last_seen)
            self.status = "Looking for a face"
            return

        cfg = self._cfg
        camera = CameraModel(width, height, cfg.camera_hfov_deg)
        pos, z_raw = eye_position_cm(
            obs.left_eye_px,
            obs.right_eye_px,
            camera,
            ipd_mm=cfg.ipd_mm,
            depth_scale=cfg.depth_scale,
            mirrored=cfg.camera_mirrored,
            camera_offset_cm=(cfg.camera_offset_cm[0], cfg.camera_offset_cm[1]),
            screen_half_height_cm=self._half_h,
        )
        with self._lock:
            # Don't smooth across a long gap: jump straight to the new face.
            if now - self._sample.last_seen > 0.5:
                self._filter.reset()
            smoothed = self._filter(pos, now)
            self._sample = EyeSample(smoothed, True, now)
            self._z_raw = z_raw
        self.status = "Tracking"

    # --- preview window -----------------------------------------------------
    def _handle_preview(self, frame: np.ndarray, obs: FaceObservation | None) -> None:
        if not self.preview:
            self._close_preview()
            return
        view = frame.copy()
        if obs is not None:
            if obs.points_px is not None:
                for x, y in obs.points_px[::2].astype(int):
                    cv2.circle(view, (int(x), int(y)), 1, (200, 200, 200), -1, cv2.LINE_AA)
            if obs.box is not None:
                x, y, w, h = obs.box
                cv2.rectangle(view, (x, y), (x + w, y + h), (255, 200, 0), 1, cv2.LINE_AA)
            for p in (obs.left_eye_px, obs.right_eye_px):
                cv2.circle(view, (int(p[0]), int(p[1])), 4, (0, 220, 255), -1, cv2.LINE_AA)
        s = self.sample()
        text = self.status
        if s.position_cm is not None:
            x, y, z = s.position_cm
            text += f"   eye x={x:+.1f} y={y:+.1f} z={z:.1f} cm"
        cv2.putText(view, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(view, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        # Show it mirrored, like a mirror, which is what people expect.
        cv2.imshow(PREVIEW_WINDOW, cv2.flip(view, 1))
        self._preview_open = True
        cv2.waitKey(1)
        try:
            if cv2.getWindowProperty(PREVIEW_WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                self.preview = False  # user closed it
        except cv2.error:
            self.preview = False

    def _close_preview(self) -> None:
        if self._preview_open:
            try:
                cv2.destroyWindow(PREVIEW_WINDOW)
                cv2.waitKey(1)
            except cv2.error:
                pass
            self._preview_open = False


class MouseTracker(Tracker):
    """The cursor stands in for the viewer's head. No camera needed.

    ``cursor_fn`` returns the cursor position normalised to [-1, 1] over the
    screen (x right, y up), or None if unknown.
    """

    def __init__(self, config: Config, half_w_cm: float, half_h_cm: float,
                 cursor_fn: Callable[[], tuple[float, float] | None]):
        self._cfg = config
        self._half_w = half_w_cm
        self._half_h = half_h_cm
        self._cursor_fn = cursor_fn
        self._filter = OneEuroFilter(min_cutoff=2.0, beta=0.05)
        self._last = EyeSample(None, False, 0.0)
        self.status = "Following the mouse"

    def sample(self) -> EyeSample:
        now = time.monotonic()
        nxy = self._cursor_fn()
        if nxy is None:
            return EyeSample(self._last.position_cm, False, self._last.last_seen)
        nx, ny = nxy
        rest = self._cfg.rest_eye_cm
        pos = np.array([nx * self._half_w * 1.5, ny * self._half_h * 1.5, rest[2]])
        self._last = EyeSample(self._filter(pos, now), True, now)
        return self._last


def create_tracker(config: Config, half_w_cm: float, half_h_cm: float,
                   cursor_fn: Callable[[], tuple[float, float] | None]) -> Tracker:
    if config.tracker == "mouse":
        return MouseTracker(config, half_w_cm, half_h_cm, cursor_fn)
    return FaceTracker(config, half_h_cm)
