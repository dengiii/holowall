"""Scenes: the built-in demo and arbitrary 3D models loaded from disk.

Everything is in screen space, in centimetres: the screen is the rectangle
[-half_w, half_w] x [-half_h, half_h] at z = 0, and the virtual room extends
behind it down to z = -depth. Anything with z > 0 floats in front of the glass.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from . import meshes as M
from .projection import normal_matrix, rotation, scaling, translation

log = logging.getLogger(__name__)

MODEL_EXTENSIONS = (".glb", ".gltf", ".obj", ".stl", ".ply", ".off", ".3mf", ".dae")


@dataclass(frozen=True)
class Room:
    half_w: float
    half_h: float
    depth: float


@dataclass(eq=False)
class SceneObject:
    mesh: M.MeshData
    position: np.ndarray
    local: np.ndarray = field(default_factory=lambda: np.eye(4))  # applied first
    spin_axis: tuple[float, float, float] = (0.0, 1.0, 0.0)
    spin_speed: float = 0.0  # rad/s
    wobble: float = 0.0  # rad, gentle rocking about y
    bob: float = 0.0  # cm, vertical float
    speed: float = 1.0  # rad/s for wobble and bob
    phase: float = 0.0
    string: bool = False  # tie it to the back wall
    shadow_radius: float = 0.0

    def centre(self, t: float) -> np.ndarray:
        return np.asarray(self.position, dtype=np.float64) + np.array(
            [0.0, self.bob * math.sin(t * self.speed + self.phase), 0.0])

    def matrix(self, t: float) -> np.ndarray:
        c = self.centre(t)
        m = translation(*c)
        if self.spin_speed:
            m = m @ rotation(self.spin_axis, self.spin_speed * t + self.phase)
        if self.wobble:
            m = m @ rotation((0, 1, 0), self.wobble * math.sin(t * self.speed * 0.7 + self.phase))
        return m @ self.local


@dataclass
class Scene:
    name: str
    room: Room
    objects: list[SceneObject]

    def casters(self, t: float) -> list[tuple[np.ndarray, float]]:
        return [(o.centre(t), o.shadow_radius) for o in self.objects if o.shadow_radius > 0]


# ---------------------------------------------------------------------------
# Demo scene: floating targets on strings, the classic head-tracking showcase.
# ---------------------------------------------------------------------------

def build_demo_scene(room: Room) -> Scene:
    hw, hh, d = room.half_w, room.half_h, room.depth
    unit = min(hw, hh)

    target_tex = M.bullseye_texture()
    target = M.cylinder(1.0, 0.12, 64, texture=target_tex, specular=0.25)
    sphere = M.uv_sphere(1.0)
    objs: list[SceneObject] = []

    def add(mesh, x, y, z, size, **kw):
        local = kw.pop("local", np.eye(4)) @ scaling(size)
        objs.append(SceneObject(mesh, np.array([x * hw, y * hh, z]), local=local, **kw))

    # Bullseye targets at three depths, facing the viewer.
    for i, (x, y, z) in enumerate([(-0.55, 0.36, -0.30 * d), (0.58, -0.30, -0.62 * d), (0.06, 0.52, -0.90 * d)]):
        r = 0.17 * unit
        add(target, x, y, z, r, wobble=0.25, bob=0.03 * unit, speed=0.8, phase=i * 2.1,
            string=True, shadow_radius=r)

    # Glossy spheres.
    for i, (x, y, z, col, r) in enumerate([
        (0.30, 0.16, -0.14 * d, "#26c6f9", 0.12),
        (-0.30, -0.50, -0.55 * d, "#ff3d9a", 0.13),
        (-0.76, 0.06, -0.78 * d, "#ffb300", 0.09),
    ]):
        mesh = M.MeshData(sphere.positions, sphere.normals, sphere.uvs, indices=sphere.indices,
                          base_color=M.hex_color(col), specular=0.9, shininess=96)
        add(mesh, x, y, z, r * unit, bob=0.05 * unit, speed=1.1, phase=1.3 + i,
            string=True, shadow_radius=r * unit)

    # A white crystal.
    ico = M.icosahedron(1.0, base_color=M.hex_color("#e8ecf4"), specular=0.7, shininess=64)
    add(ico, 0.72, 0.50, -0.42 * d, 0.11 * unit, spin_axis=(0.3, 1.0, 0.2), spin_speed=0.5,
        bob=0.04 * unit, speed=0.9, phase=0.4, string=True, shadow_radius=0.1 * unit)

    # A ring that floats out in front of the glass.
    ring = M.torus(1.0, 0.28, base_color=M.hex_color("#ffcf40"), specular=1.0, shininess=128)
    add(ring, -0.06, -0.10, 0.30 * unit, 0.20 * unit, spin_axis=(0.2, 1.0, 0.0), spin_speed=0.45,
        bob=0.05 * unit, speed=0.7, phase=2.0, shadow_radius=0.2 * unit)

    return Scene("Demo room", room, objs)


# ---------------------------------------------------------------------------
# Loading any model with trimesh.
# ---------------------------------------------------------------------------

def _linear_rgba(rgba_u8, srgb: bool) -> tuple[float, float, float, float]:
    c = np.asarray(rgba_u8, dtype=np.float64).ravel()[:4] / 255.0
    if len(c) == 3:
        c = np.append(c, 1.0)
    rgb = M.srgb_to_linear(c[:3]) if srgb else tuple(c[:3])
    return (*rgb, float(c[3]))


def _convert_mesh(mesh, transform: np.ndarray) -> M.MeshData:
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    verts = verts @ transform[:3, :3].T + transform[:3, 3]
    normals = np.asarray(mesh.vertex_normals, dtype=np.float64) @ normal_matrix(transform).T
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = normals / np.where(lengths > 0, lengths, 1.0)
    indices = np.asarray(mesh.faces, dtype=np.uint32).ravel()

    uvs = colors = texture = None
    base = (0.8, 0.8, 0.8, 1.0)
    visual = mesh.visual
    kind = getattr(visual, "kind", None)

    if kind == "texture":
        material = getattr(visual, "material", None)
        uv = getattr(visual, "uv", None)
        if uv is not None and len(uv) == len(verts):
            uvs = np.asarray(uv, dtype=np.float64)
        image = getattr(material, "baseColorTexture", None) or getattr(material, "image", None)
        if image is not None and uvs is not None:
            # trimesh gives OpenGL-style UVs (v up); images are stored top row first.
            texture = np.flipud(np.asarray(image.convert("RGBA"), dtype=np.uint8)).copy()
        factor = getattr(material, "baseColorFactor", None)  # glTF: already linear
        if factor is not None:
            base = _linear_rgba(factor, srgb=False)
        elif getattr(material, "diffuse", None) is not None:  # OBJ/MTL: sRGB
            base = _linear_rgba(material.diffuse, srgb=True)
        if texture is not None and factor is None:
            base = (1.0, 1.0, 1.0, base[3])
    elif kind in ("vertex", "face"):
        vc = np.asarray(visual.vertex_colors, dtype=np.float64) / 255.0
        if len(vc) == len(verts):
            rgb = np.where(vc[:, :3] <= 0.04045, vc[:, :3] / 12.92, ((vc[:, :3] + 0.055) / 1.055) ** 2.4)
            colors = np.hstack([rgb, vc[:, 3:4]])
            base = (1.0, 1.0, 1.0, 1.0)

    return M.MeshData(verts, normals, uvs, colors, indices, texture, base, specular=0.35, shininess=32)


def load_model_meshes(path: str | Path) -> list[M.MeshData]:
    import trimesh

    loaded = trimesh.load(str(path))
    scene = loaded if isinstance(loaded, trimesh.Scene) else trimesh.Scene(loaded)
    out = []
    for node in scene.graph.nodes_geometry:
        transform, geom_name = scene.graph[node]
        geom = scene.geometry.get(geom_name)
        if isinstance(geom, trimesh.Trimesh) and len(geom.faces):
            out.append(_convert_mesh(geom, np.asarray(transform, dtype=np.float64)))
    if not out:
        raise ValueError(f"No triangle meshes found in {path}")
    return out


def build_model_scene(path: str | Path, room: Room, spin_rpm: float = 0.6, pop_out: float = 0.15) -> Scene:
    """Load a model and fit it inside the room, slightly poking out of the screen."""
    meshes = load_model_meshes(path)
    allv = np.vstack([m.positions for m in meshes])
    lo, hi = allv.min(axis=0), allv.max(axis=0)
    centre = (lo + hi) / 2
    half_h = float(hi[1] - lo[1]) / 2 or 1.0
    if spin_rpm:
        # Fit by horizontal radius so the model never clips the walls as it spins.
        half_x = half_z = float(np.max(np.hypot(allv[:, 0] - centre[0], allv[:, 2] - centre[2]))) or 1.0
    else:
        half_x = float(hi[0] - lo[0]) / 2 or 1.0
        half_z = float(hi[2] - lo[2]) / 2 or 1.0
    s = min(0.78 * room.half_w / half_x, 0.78 * room.half_h / half_h, 0.45 * room.depth / half_z)
    radius = half_z * s
    centre_z = radius * (2 * pop_out - 1)  # front edge sits pop_out*depth in front of the glass

    local = scaling(s) @ translation(*(-centre))
    spin = spin_rpm * 2 * math.pi / 60
    objs = [
        SceneObject(m, np.array([0.0, 0.0, centre_z]), local=local, spin_speed=spin,
                    shadow_radius=0.0)
        for m in meshes
    ]
    objs[0].shadow_radius = 0.7 * min(radius, half_h * s)
    log.info("Loaded %s: %d meshes, %d vertices, scale %.3g", path, len(meshes),
             sum(m.vertex_count for m in meshes), s)
    return Scene(Path(path).name, room, objs)


def build_scene(spec: str, room: Room, spin_rpm: float = 0.6, pop_out: float = 0.15) -> Scene:
    if spec and spec != "demo":
        try:
            return build_model_scene(spec, room, spin_rpm, pop_out)
        except Exception:
            log.exception("Could not load %s; showing the demo scene instead", spec)
    return build_demo_scene(room)
