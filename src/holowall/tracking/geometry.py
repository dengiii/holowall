"""Turn 2D face landmarks into a 3D eye position in front of the screen.

Coordinate system used everywhere in HoloWall ("screen space", centimetres):
  origin  = centre of the screen
  +x      = right, as you look at the screen
  +y      = up
  +z      = out of the screen, towards you (the scene lives at z < 0)

Distance comes from the pinhole model: an object of real size S that spans
s pixels sits at Z = f * S / s, where f is the focal length in pixels. We use
the distance between the pupils (IPD), measured with MediaPipe's per-landmark
depth so that turning your head does not make you look further away.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraModel:
    width: int
    height: int
    hfov_deg: float

    @property
    def focal_px(self) -> float:
        return (self.width / 2.0) / math.tan(math.radians(self.hfov_deg) / 2.0)


def distance_from_ipd(ipd_px: float, camera: CameraModel, ipd_mm: float) -> float:
    """Camera-to-eyes distance in cm, from the pupil distance in pixels."""
    if ipd_px <= 1e-6:
        raise ValueError("ipd_px must be positive")
    return camera.focal_px * (ipd_mm / 10.0) / ipd_px


def eye_position_cm(
    left_eye_px: np.ndarray,
    right_eye_px: np.ndarray,
    camera: CameraModel,
    *,
    ipd_mm: float,
    depth_scale: float,
    mirrored: bool,
    camera_offset_cm: tuple[float, float],
    screen_half_height_cm: float,
) -> tuple[np.ndarray, float]:
    """Return (eye position in screen space, unscaled distance).

    ``left_eye_px``/``right_eye_px`` are (x, y, z) in pixels: x/y are image
    coordinates, z is MediaPipe's relative depth scaled like x. Only x/y are
    needed; z (if non-zero) makes the IPD measurement robust to head yaw.

    The unscaled distance is what calibration divides into.
    """
    left = np.asarray(left_eye_px, dtype=np.float64)
    right = np.asarray(right_eye_px, dtype=np.float64)

    ipd_px = float(np.linalg.norm(left - right))
    z_raw = distance_from_ipd(ipd_px, camera, ipd_mm)
    z = z_raw * depth_scale

    mid = (left[:2] + right[:2]) / 2.0
    f = camera.focal_px
    # Camera frame: x right in the image, y down in the image.
    x_cam = (mid[0] - camera.width / 2.0) * z / f
    y_cam = (mid[1] - camera.height / 2.0) * z / f

    # The camera looks at you, so your right is the image's left: flip x
    # unless the driver already mirrored the picture. Image y points down.
    x = x_cam if mirrored else -x_cam
    y = -y_cam

    # The camera sits above the top edge of the screen.
    x += camera_offset_cm[0]
    y += screen_half_height_cm + camera_offset_cm[1]

    return np.array([x, y, z], dtype=np.float64), z_raw
