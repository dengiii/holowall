"""Matrix helpers and the off-axis ("window") projection.

The trick behind the illusion: treat the monitor as a window. The camera sits
at the viewer's real eye position and the view frustum always passes exactly
through the four physical corners of the screen. As your head moves, the
frustum skews, and the scene behind the glass shifts with correct parallax.

All matrices are row-major numpy arrays acting on column vectors
(p' = M @ p). Upload with ``M.T`` for OpenGL.
"""

from __future__ import annotations

import math

import numpy as np


def frustum(left: float, right: float, bottom: float, top: float, near: float, far: float) -> np.ndarray:
    """Equivalent of glFrustum."""
    m = np.zeros((4, 4))
    m[0, 0] = 2.0 * near / (right - left)
    m[1, 1] = 2.0 * near / (top - bottom)
    m[0, 2] = (right + left) / (right - left)
    m[1, 2] = (top + bottom) / (top - bottom)
    m[2, 2] = -(far + near) / (far - near)
    m[2, 3] = -2.0 * far * near / (far - near)
    m[3, 2] = -1.0
    return m


def translation(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = (x, y, z)
    return m


def scaling(sx: float, sy: float | None = None, sz: float | None = None) -> np.ndarray:
    sy = sx if sy is None else sy
    sz = sx if sz is None else sz
    return np.diag([sx, sy, sz, 1.0])


def rotation(axis, angle: float) -> np.ndarray:
    """Rotation of ``angle`` radians about ``axis`` (Rodrigues)."""
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    x, y, z = axis
    c, s = math.cos(angle), math.sin(angle)
    C = 1.0 - c
    m = np.eye(4)
    m[:3, :3] = [
        [c + x * x * C, x * y * C - z * s, x * z * C + y * s],
        [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
        [z * x * C - y * s, z * y * C + x * s, c + z * z * C],
    ]
    return m


def off_axis(eye, half_w: float, half_h: float, near: float, far: float) -> tuple[np.ndarray, np.ndarray]:
    """Projection and view matrices for an eye looking through the screen.

    ``eye`` is in screen space (cm): origin at the screen centre, +z towards
    the viewer. The screen rectangle is [-half_w, half_w] x [-half_h, half_h]
    at z = 0.
    """
    ex, ey, ez = (float(v) for v in eye)
    ez = max(ez, 1e-3)
    s = near / ez
    left = (-half_w - ex) * s
    right = (half_w - ex) * s
    bottom = (-half_h - ey) * s
    top = (half_h - ey) * s
    proj = frustum(left, right, bottom, top, near, far)
    view = translation(-ex, -ey, -ez)
    return proj, view


def normal_matrix(model: np.ndarray) -> np.ndarray:
    return np.linalg.inv(model[:3, :3]).T


def gl_bytes(m: np.ndarray) -> bytes:
    """Column-major float32 bytes for a moderngl uniform."""
    return np.ascontiguousarray(m.T, dtype="f4").tobytes()
