import numpy as np
import pytest

from holowall.tracking.filters import OneEuroFilter
from holowall.tracking.geometry import CameraModel, distance_from_ipd, eye_position_cm

CAM = CameraModel(640, 480, 65.0)
KW = dict(ipd_mm=63.0, depth_scale=1.0, mirrored=False, camera_offset_cm=(0.0, 1.0), screen_half_height_cm=10.0)


def eyes_at(u, v, ipd_px):
    return np.array([u - ipd_px / 2, v, 0.0]), np.array([u + ipd_px / 2, v, 0.0])


def test_distance_round_trip():
    z = 55.0
    ipd_px = CAM.focal_px * 6.3 / z
    assert distance_from_ipd(ipd_px, CAM, 63.0) == pytest.approx(z)


def test_centred_face_is_straight_in_front_of_the_camera():
    ipd_px = CAM.focal_px * 6.3 / 60.0
    pos, z_raw = eye_position_cm(*eyes_at(320, 240, ipd_px), CAM, **KW)
    # The camera is 1 cm above the top edge of a 20 cm tall screen.
    assert pos == pytest.approx([0.0, 11.0, 60.0])
    assert z_raw == pytest.approx(60.0)


def test_moving_to_your_right_moves_the_eye_right():
    """You move right -> you appear on the left of a non-mirrored webcam image."""
    ipd_px = CAM.focal_px * 6.3 / 60.0
    pos, _ = eye_position_cm(*eyes_at(200, 240, ipd_px), CAM, **KW)
    assert pos[0] > 0
    mirrored, _ = eye_position_cm(*eyes_at(200, 240, ipd_px), CAM, **{**KW, "mirrored": True})
    assert mirrored[0] < 0


def test_lower_in_the_image_is_lower_in_front_of_the_screen():
    ipd_px = CAM.focal_px * 6.3 / 60.0
    pos, _ = eye_position_cm(*eyes_at(320, 400, ipd_px), CAM, **KW)
    assert pos[1] < 11.0


def test_head_yaw_does_not_change_distance_much():
    """With MediaPipe's per-point depth, a turned head keeps the same IPD."""
    z = 60.0
    ipd_px = CAM.focal_px * 6.3 / z
    yaw = np.radians(35)
    left = np.array([320 - ipd_px / 2 * np.cos(yaw), 240, -ipd_px / 2 * np.sin(yaw)])
    right = np.array([320 + ipd_px / 2 * np.cos(yaw), 240, ipd_px / 2 * np.sin(yaw)])
    pos, _ = eye_position_cm(left, right, CAM, **KW)
    assert pos[2] == pytest.approx(z, rel=1e-6)


def test_depth_scale_multiplies_distance():
    ipd_px = CAM.focal_px * 6.3 / 60.0
    pos, z_raw = eye_position_cm(*eyes_at(320, 240, ipd_px), CAM, **{**KW, "depth_scale": 1.2})
    assert pos[2] == pytest.approx(72.0)
    assert z_raw == pytest.approx(60.0)


def test_one_euro_filter_smooths_noise_and_follows_steps():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.02)
    raw, out = [], []
    for i in range(300):
        x = np.array([10.0, 0.0, 60.0]) + rng.normal(0, 0.5, 3)
        raw.append(x)
        out.append(f(x, i / 30))
    assert np.std(out[100:], axis=0).max() < 0.5 * np.std(raw[100:], axis=0).min()

    for i in range(300, 330):  # jump 20 cm and hold for a second
        y = f(np.array([30.0, 0.0, 60.0]), i / 30)
    assert y[0] == pytest.approx(30.0, abs=0.5)
