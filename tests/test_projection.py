import numpy as np
import pytest

from holowall.render.projection import off_axis, rotation


def project(proj, view, p):
    clip = proj @ view @ np.array([*p, 1.0])
    return clip[:3] / clip[3]


EYES = [(0, 0, 60), (-25, 8, 45), (30, -12, 80), (5, 40, 30)]


@pytest.mark.parametrize("eye", EYES)
def test_screen_corners_land_on_viewport_corners(eye):
    hw, hh = 17.0, 9.5
    proj, view = off_axis(eye, hw, hh, 1.0, 500.0)
    for sx in (-1, 1):
        for sy in (-1, 1):
            ndc = project(proj, view, (sx * hw, sy * hh, 0.0))
            assert ndc[:2] == pytest.approx((sx, sy), abs=1e-9)


@pytest.mark.parametrize("eye", EYES)
def test_points_on_the_glass_do_not_move_with_the_head(eye):
    """Anything drawn exactly on the screen plane stays put: the window rule."""
    hw, hh = 17.0, 9.5
    centred = off_axis((0, 0, 60), hw, hh, 1.0, 500.0)
    moved = off_axis(eye, hw, hh, 1.0, 500.0)
    for p in [(3.0, -2.0, 0.0), (-10.0, 7.5, 0.0)]:
        assert project(*moved, p)[:2] == pytest.approx(project(*centred, p)[:2], abs=1e-9)


def test_deep_points_shift_towards_the_eye():
    """Looking from the left, things far behind the glass appear further left."""
    hw, hh = 17.0, 9.5
    deep = (0.0, 0.0, -40.0)
    left = project(*off_axis((-20, 0, 60), hw, hh, 1.0, 500.0), deep)
    right = project(*off_axis((20, 0, 60), hw, hh, 1.0, 500.0), deep)
    assert left[0] < 0 < right[0]


def test_rotation_is_orthonormal():
    r = rotation((0.3, 1.0, -0.2), 1.234)[:3, :3]
    assert r @ r.T == pytest.approx(np.eye(3))
