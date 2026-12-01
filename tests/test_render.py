"""Renders real frames offscreen. Skipped where no OpenGL 3.3 context exists."""

import numpy as np
import pytest

from holowall.render import Room, build_demo_scene, render_offscreen


@pytest.fixture(scope="module")
def ctx():
    moderngl = pytest.importorskip("moderngl")
    try:
        c = moderngl.create_standalone_context(require=330)
    except Exception as exc:
        pytest.skip(f"no OpenGL context: {exc}")
    yield c
    c.release()


def test_demo_renders_and_parallax_changes_the_image(ctx):
    room = Room(17.25, 9.7, 31.0)
    scene = build_demo_scene(room)
    a = render_offscreen(scene, (-20, 0, 60), (320, 180), ctx=ctx)
    b = render_offscreen(scene, (20, 0, 60), (320, 180), ctx=ctx)
    assert a.shape == (180, 320, 3)
    assert a.std() > 10  # not a blank frame
    assert np.abs(a.astype(int) - b.astype(int)).mean() > 5  # moving your head changes the view


def test_without_room(ctx):
    room = Room(17.25, 9.7, 31.0)
    img = render_offscreen(build_demo_scene(room), (0, 0, 60), (160, 90), show_room=False, ctx=ctx)
    assert img.std() > 5
