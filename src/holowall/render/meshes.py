"""CPU-side mesh data and procedural shapes."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def srgb_to_linear(rgb) -> tuple[float, ...]:
    c = np.asarray(rgb, dtype=np.float64)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return tuple(float(v) for v in lin)


def hex_color(h: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    """'#ff8800' -> linear RGBA."""
    h = h.lstrip("#")
    rgb = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return (*srgb_to_linear(rgb), alpha)


@dataclass(eq=False)  # identity hashing: used as a GPU cache key
class MeshData:
    positions: np.ndarray  # (N, 3)
    normals: np.ndarray  # (N, 3)
    uvs: np.ndarray | None = None  # (N, 2)
    colors: np.ndarray | None = None  # (N, 4) linear RGBA
    indices: np.ndarray | None = None  # (M,) triangle list
    texture: np.ndarray | None = None  # (H, W, 4) uint8, sRGB
    base_color: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)  # linear
    specular: float = 0.4
    shininess: float = 48.0
    emissive: float = 0.0

    @property
    def vertex_count(self) -> int:
        return len(self.positions)

    def interleaved(self) -> np.ndarray:
        """(N, 12) float32: position, normal, uv, colour."""
        n = self.vertex_count
        uv = self.uvs if self.uvs is not None else np.zeros((n, 2))
        col = self.colors if self.colors is not None else np.ones((n, 4))
        data = np.hstack([self.positions, self.normals, uv, col]).astype("f4")
        return np.ascontiguousarray(data)

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        return self.positions.min(axis=0), self.positions.max(axis=0)


# ---------------------------------------------------------------------------
# Shapes. All are centred on the origin.
# ---------------------------------------------------------------------------

def uv_sphere(radius: float = 1.0, segments: int = 48, rings: int = 24, **kw) -> MeshData:
    theta = np.linspace(0, math.pi, rings + 1)  # from +y down to -y
    phi = np.linspace(0, 2 * math.pi, segments + 1)
    t, p = np.meshgrid(theta, phi, indexing="ij")
    n = np.stack([np.sin(t) * np.cos(p), np.cos(t), -np.sin(t) * np.sin(p)], axis=-1).reshape(-1, 3)
    uv = np.stack([p / (2 * math.pi), 1 - t / math.pi], axis=-1).reshape(-1, 2)

    idx = []
    cols = segments + 1
    for r in range(rings):
        for s in range(segments):
            a = r * cols + s
            b = a + cols
            idx += [a, b, a + 1, a + 1, b, b + 1]
    return MeshData(n * radius, n, uv, indices=np.array(idx, dtype=np.uint32), **kw)


def torus(major: float = 1.0, minor: float = 0.35, segments: int = 72, sides: int = 28, **kw) -> MeshData:
    """Torus lying in the xy plane (hole facing +z)."""
    u = np.linspace(0, 2 * math.pi, segments + 1)
    v = np.linspace(0, 2 * math.pi, sides + 1)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    cx, cy = np.cos(uu), np.sin(uu)
    pos = np.stack([(major + minor * np.cos(vv)) * cx, (major + minor * np.cos(vv)) * cy, minor * np.sin(vv)], -1)
    nrm = np.stack([np.cos(vv) * cx, np.cos(vv) * cy, np.sin(vv)], -1)
    uv = np.stack([uu / (2 * math.pi), vv / (2 * math.pi)], -1)

    idx = []
    cols = sides + 1
    for i in range(segments):
        for j in range(sides):
            a = i * cols + j
            b = a + cols
            idx += [a, b, a + 1, a + 1, b, b + 1]
    return MeshData(pos.reshape(-1, 3), nrm.reshape(-1, 3), uv.reshape(-1, 2),
                    indices=np.array(idx, dtype=np.uint32), **kw)


def box(sx: float = 1.0, sy: float = 1.0, sz: float = 1.0, **kw) -> MeshData:
    hx, hy, hz = sx / 2, sy / 2, sz / 2
    faces = [  # normal, then the two in-plane axes
        ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
        ((-1, 0, 0), (0, 0, 1), (0, 1, 0)),
        ((0, 1, 0), (1, 0, 0), (0, 0, -1)),
        ((0, -1, 0), (1, 0, 0), (0, 0, 1)),
        ((0, 0, 1), (1, 0, 0), (0, 1, 0)),
        ((0, 0, -1), (-1, 0, 0), (0, 1, 0)),
    ]
    half = np.array([hx, hy, hz])
    pos, nrm, uv, idx = [], [], [], []
    for n, u, v in faces:
        n, u, v = (np.array(a, dtype=np.float64) for a in (n, u, v))
        base = len(pos)
        for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            pos.append((n + su * u + sv * v) * half)
            nrm.append(n)
            uv.append(((su + 1) / 2, (sv + 1) / 2))
        idx += [base, base + 1, base + 2, base, base + 2, base + 3]
    return MeshData(np.array(pos), np.array(nrm), np.array(uv), indices=np.array(idx, dtype=np.uint32), **kw)


def cylinder(radius: float = 1.0, height: float = 1.0, segments: int = 48, caps: bool = True, **kw) -> MeshData:
    """Cylinder along z, from -height/2 to +height/2.

    The +z cap is UV-mapped as a disc (u, v = 0.5 + 0.5 * (cos, sin)), so a
    square texture shows up as a round label. The side and back cap sample the
    texture's rim.
    """
    a = np.linspace(0, 2 * math.pi, segments + 1)
    c, s = np.cos(a), np.sin(a)
    h = height / 2
    rim_uv = (0.5 + 0.49 * c, 0.5 + 0.49 * s)
    pos, nrm, uv, idx = [], [], [], []

    # Side.
    for i in range(segments + 1):
        for z in (-h, h):
            pos.append((radius * c[i], radius * s[i], z))
            nrm.append((c[i], s[i], 0.0))
            uv.append((rim_uv[0][i], rim_uv[1][i]))
    for i in range(segments):
        k = 2 * i
        idx += [k, k + 2, k + 1, k + 1, k + 2, k + 3]

    if caps:
        for z, nz in ((h, 1.0), (-h, -1.0)):
            centre = len(pos)
            pos.append((0.0, 0.0, z))
            nrm.append((0.0, 0.0, nz))
            uv.append((0.5, 0.5) if nz > 0 else (rim_uv[0][0], rim_uv[1][0]))
            for i in range(segments + 1):
                pos.append((radius * c[i], radius * s[i], z))
                nrm.append((0.0, 0.0, nz))
                if nz > 0:
                    uv.append((0.5 + 0.5 * c[i], 0.5 + 0.5 * s[i]))
                else:
                    uv.append((rim_uv[0][i], rim_uv[1][i]))
            for i in range(segments):
                idx += [centre, centre + 1 + i, centre + 2 + i]

    return MeshData(np.array(pos), np.array(nrm), np.array(uv), indices=np.array(idx, dtype=np.uint32), **kw)


def icosahedron(radius: float = 1.0, **kw) -> MeshData:
    """Flat-shaded icosahedron."""
    g = (1 + math.sqrt(5)) / 2
    v = np.array([
        (-1, g, 0), (1, g, 0), (-1, -g, 0), (1, -g, 0),
        (0, -1, g), (0, 1, g), (0, -1, -g), (0, 1, -g),
        (g, 0, -1), (g, 0, 1), (-g, 0, -1), (-g, 0, 1),
    ], dtype=np.float64)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    f = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    pos, nrm = [], []
    for a, b, c in f:
        n = np.cross(v[b] - v[a], v[c] - v[a])
        n /= np.linalg.norm(n)
        for i in (a, b, c):
            pos.append(v[i] * radius)
            nrm.append(n)
    return MeshData(np.array(pos), np.array(nrm), **kw)


def bullseye_texture(size: int = 512, rings: int = 5,
                     colors=((222, 40, 52), (245, 245, 240))) -> np.ndarray:
    """Concentric target rings, outermost ring first colour. RGBA uint8."""
    y, x = np.mgrid[0:size, 0:size]
    r = np.hypot(x - (size - 1) / 2, y - (size - 1) / 2) / (size / 2)
    ring = np.clip((r * rings).astype(int), 0, rings - 1)
    outer_first = (rings - 1 - ring) % 2
    img = np.zeros((size, size, 4), dtype=np.uint8)
    img[..., 3] = 255
    for k, col in enumerate(colors):
        img[outer_first == k, :3] = col
    return img
