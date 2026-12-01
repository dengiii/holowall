"""Webcam capture via OpenCV."""

from __future__ import annotations

import logging
import sys

import cv2
import numpy as np

log = logging.getLogger(__name__)

try:  # OpenCV prints a lot of noise while probing cameras; we log our own errors.
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
except AttributeError:
    pass


class Camera:
    def __init__(self, index: int = 0, width: int = 640, height: int = 480, fps: int = 30):
        self.index = index
        self.width = width
        self.height = height
        self.fps = fps
        self._cap: cv2.VideoCapture | None = None

    def open(self) -> bool:
        # DirectShow opens much faster than Media Foundation on most Windows
        # webcams; MSMF is the fallback.
        if sys.platform == "win32":
            apis = [cv2.CAP_DSHOW, cv2.CAP_MSMF]
        else:
            apis = [cv2.CAP_ANY]

        for api in apis:
            cap = cv2.VideoCapture(self.index, api)
            if not cap.isOpened():
                cap.release()
                continue
            # MJPG lets USB webcams deliver 30 fps at 640x480 and above.
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # always hand us the newest frame
            ok, frame = cap.read()
            if ok and frame is not None:
                self._cap = cap
                h, w = frame.shape[:2]
                log.info("Camera %d opened (api %d): %dx%d", self.index, api, w, h)
                return True
            cap.release()

        log.debug("Could not open camera %d", self.index)
        return False

    def read(self) -> np.ndarray | None:
        if self._cap is None:
            return None
        ok, frame = self._cap.read()
        return frame if ok else None

    def release(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
            log.info("Camera %d released", self.index)

    @property
    def is_open(self) -> bool:
        return self._cap is not None
