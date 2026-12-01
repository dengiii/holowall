import numpy as np
import pytest

from holowall.config import Config
from holowall.render.scene import Room, build_demo_scene, build_model_scene, build_scene

ROOM = Room(17.25, 9.7, 31.0)


def test_demo_scene_stays_inside_the_room():
    scene = build_demo_scene(ROOM)
    assert len(scene.objects) >= 5
    for t in (0.0, 3.3, 10.0):
        for obj in scene.objects:
            c = obj.centre(t)
            assert abs(c[0]) < ROOM.half_w and abs(c[1]) < ROOM.half_h
            assert -ROOM.depth < c[2] < 0.5 * ROOM.depth
    assert 0 < len(scene.casters(0.0)) <= 16


def _world_points(scene, t):
    pts = []
    for obj in scene.objects:
        m = obj.matrix(t)
        p = np.c_[obj.mesh.positions, np.ones(len(obj.mesh.positions))] @ m.T
        pts.append(p[:, :3])
    return np.vstack(pts)


@pytest.mark.parametrize("suffix", [".glb", ".obj", ".stl"])
def test_models_are_fitted_into_the_room(tmp_path, suffix):
    trimesh = pytest.importorskip("trimesh")
    mesh = trimesh.creation.box(extents=(300.0, 120.0, 80.0))  # huge, in arbitrary units
    mesh.apply_translation((1000.0, -50.0, 20.0))
    mesh.visual.face_colors = (200, 30, 30, 255)
    path = tmp_path / f"model{suffix}"
    mesh.export(path)

    scene = build_model_scene(path, ROOM, spin_rpm=1.0, pop_out=0.15)
    front = -np.inf
    for t in np.linspace(0, 60, 13):  # a full turn
        pts = _world_points(scene, t)
        assert np.abs(pts[:, 0]).max() <= ROOM.half_w + 1e-6
        assert np.abs(pts[:, 1]).max() <= ROOM.half_h + 1e-6
        assert pts[:, 2].min() >= -ROOM.depth - 1e-6
        front = max(front, pts[:, 2].max())
    assert front > 0  # pokes out of the screen at some point in the turn


def test_still_model_uses_its_real_depth(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    path = tmp_path / "flat.stl"
    trimesh.creation.box(extents=(300.0, 120.0, 20.0)).export(path)
    scene = build_model_scene(path, ROOM, spin_rpm=0.0, pop_out=0.15)
    pts = _world_points(scene, 0.0)
    assert np.abs(pts[:, 0]).max() <= ROOM.half_w + 1e-6
    assert pts[:, 2].max() > 0  # a flat, still model still pokes out


def test_textured_gltf_keeps_its_texture(tmp_path):
    trimesh = pytest.importorskip("trimesh")
    from PIL import Image

    mesh = trimesh.creation.box()
    uv = np.random.default_rng(1).random((len(mesh.vertices), 2))
    img = Image.new("RGB", (8, 8), (10, 200, 30))
    mesh.visual = trimesh.visual.TextureVisuals(uv=uv, image=img)
    path = tmp_path / "tex.glb"
    mesh.export(path)

    scene = build_model_scene(path, ROOM)
    m = scene.objects[0].mesh
    assert m.texture is not None and m.uvs is not None
    assert tuple(m.texture[0, 0, :3]) == (10, 200, 30)


def test_bad_model_path_falls_back_to_demo(tmp_path):
    scene = build_scene(str(tmp_path / "missing.glb"), ROOM)
    assert scene.name == "Demo room"


def test_config_round_trip(tmp_path):
    path = tmp_path / "config.json"
    cfg = Config.load(path)  # writes defaults
    assert path.exists()
    cfg.depth_scale = 1.23
    cfg.save(path)
    assert Config.load(path).depth_scale == pytest.approx(1.23)
