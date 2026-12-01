"""Face detectors that find the two eyes in a webcam frame.

MediaPipe Face Landmarker gives 478 landmarks including both irises, which is
what we want. If MediaPipe is missing or its model cannot be downloaded we
fall back to OpenCV's Haar cascade, which only gives a face box (coarser, but
it still works).
"""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import config_dir

log = logging.getLogger(__name__)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)

# MediaPipe face mesh indices.
IRIS_A = 468  # centre of one iris (468-472)
IRIS_B = 473  # centre of the other iris (473-477)
EYE_CORNERS_A = (33, 133)  # used when the model has no iris points
EYE_CORNERS_B = (362, 263)


@dataclass
class FaceObservation:
    left_eye_px: np.ndarray  # (x, y, z) in pixels
    right_eye_px: np.ndarray
    method: str
    points_px: np.ndarray | None = None  # extra points for the preview window
    box: tuple[int, int, int, int] | None = None


def model_path() -> Path:
    return config_dir() / "models" / "face_landmarker.task"


def ensure_model(path: Path | None = None, url: str = MODEL_URL) -> bytes:
    """Return the Face Landmarker model, downloading it on first run (~4 MB)."""
    path = path or model_path()
    if path.exists() and path.stat().st_size > 0:
        return path.read_bytes()

    log.info("Downloading face model from %s", url)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(url, timeout=30) as resp:
        data = resp.read()
    tmp.write_bytes(data)
    tmp.replace(path)
    log.info("Saved face model to %s (%d bytes)", path, len(data))
    return data


class MediaPipeDetector:
    name = "mediapipe"

    def __init__(self, model_bytes: bytes):
        from mediapipe.tasks.python import BaseOptions, vision

        # Passing the model as bytes avoids MediaPipe's trouble with
        # non-ASCII characters in Windows user folder paths.
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model_bytes),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)
        self._last_ts = -1

    def detect(self, frame_bgr: np.ndarray, t: float) -> FaceObservation | None:
        import mediapipe as mp

        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode needs strictly increasing timestamps.
        ts = max(self._last_ts + 1, int(t * 1000))
        self._last_ts = ts
        result = self._landmarker.detect_for_video(image, ts)
        if not result.face_landmarks:
            return None

        lms = result.face_landmarks[0]
        pts = np.array([(p.x * w, p.y * h, p.z * w) for p in lms], dtype=np.float64)

        if len(pts) > IRIS_B:
            a, b = pts[IRIS_A], pts[IRIS_B]
        else:
            a = pts[list(EYE_CORNERS_A)].mean(axis=0)
            b = pts[list(EYE_CORNERS_B)].mean(axis=0)

        # Image-left first, so "left" is consistent for the preview.
        left, right = (a, b) if a[0] <= b[0] else (b, a)
        return FaceObservation(left, right, self.name, points_px=pts[:, :2])

    def close(self) -> None:
        self._landmarker.close()


class HaarDetector:
    """Fallback: OpenCV face box, eyes placed at typical proportions."""

    name = "haar"

    def __init__(self):
        cascade = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
        self._cascade = cv2.CascadeClassifier(str(cascade))
        if self._cascade.empty():
            raise RuntimeError(f"Could not load {cascade}")

    def detect(self, frame_bgr: np.ndarray, t: float) -> FaceObservation | None:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        faces = self._cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(60, 60))
        if len(faces) == 0:
            return None
        x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
        eye_y = y + 0.38 * h
        left = np.array([x + 0.3 * w, eye_y, 0.0])
        right = np.array([x + 0.7 * w, eye_y, 0.0])
        return FaceObservation(left, right, self.name, box=(int(x), int(y), int(w), int(h)))

    def close(self) -> None:
        pass


def create_detector():
    """Best available detector: MediaPipe, else the Haar fallback."""
    try:
        model = ensure_model()
        return MediaPipeDetector(model)
    except Exception as exc:  # ImportError, network errors, bad model...
        log.warning("MediaPipe unavailable (%s); falling back to Haar face detection", exc)
        return HaarDetector()

