"""OpenGL renderer (moderngl)."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import moderngl
import numpy as np

from . import meshes as M
from .projection import gl_bytes, normal_matrix, off_axis, scaling, translation
from .scene import Room, Scene
from .shaders import MESH_FS, MESH_VS, ROOM_FS, ROOM_VS

log = logging.getLogger(__name__)

MAX_CASTERS = 16
GRID_SPACING_CM = 3.0
CLEAR_COLOR = (0.035, 0.04, 0.06)


@dataclass
class _GpuMesh:
    vao: moderngl.VertexArray
    buffers: list
    texture: moderngl.Texture | None

    def release(self) -> None:
        self.vao.release()
        for b in self.buffers:
            b.release()
        if self.texture is not None:
            self.texture.release()


def _set(prog: moderngl.Program, name: str, value) -> None:
    """Set a uniform if the compiler kept it."""
    u = prog.get(name, None)
    if u is None:
        return
    if isinstance(value, (bytes, bytearray)):
        u.write(value)
    else:
        u.value = value


class Renderer:
    def __init__(self, ctx: moderngl.Context, room: Room, *, show_room: bool = True,
                 grid_color=(0.25, 0.8, 1.0)):
        self.ctx = ctx
        self.mesh_prog = ctx.program(vertex_shader=MESH_VS, fragment_shader=MESH_FS)
        self.room_prog = ctx.program(vertex_shader=ROOM_VS, fragment_shader=ROOM_FS)
        self.show_room = show_room
        self.grid_color = M.srgb_to_linear(grid_color)
        self.light_dir = np.array([0.35, 0.8, 0.5]) / np.linalg.norm([0.35, 0.8, 0.5])
        self._white = ctx.texture((1, 1), 4, b"\xff\xff\xff\xff")
        self._gpu: dict[M.MeshData, _GpuMesh] = {}
        self._string = M.cylinder(1.0, 1.0, 10, caps=False, base_color=M.hex_color("#c9ced8"),
                                  specular=0.2, shininess=16)
        self._room_vao = None
        self._room_buf = None
        self.set_room(room)

    # --- resources ----------------------------------------------------------
    def set_room(self, room: Room) -> None:
        self.room = room
        hw, hh, d = room.half_w, room.half_h, room.depth
        quads = [  # four corners + inward normal
            ([(-hw, -hh, -d), (hw, -hh, -d), (hw, hh, -d), (-hw, hh, -d)], (0, 0, 1)),  # back
            ([(-hw, -hh, 0), (-hw, -hh, -d), (-hw, hh, -d), (-hw, hh, 0)], (1, 0, 0)),  # left
            ([(hw, -hh, -d), (hw, -hh, 0), (hw, hh, 0), (hw, hh, -d)], (-1, 0, 0)),  # right
            ([(-hw, -hh, 0), (hw, -hh, 0), (hw, -hh, -d), (-hw, -hh, -d)], (0, 1, 0)),  # floor
            ([(-hw, hh, -d), (hw, hh, -d), (hw, hh, 0), (-hw, hh, 0)], (0, -1, 0)),  # ceiling
        ]
        verts = []
        for corners, n in quads:
            for i in (0, 1, 2, 0, 2, 3):
                verts.append((*corners[i], *n))
        data = np.array(verts, dtype="f4")
        if self._room_vao is not None:
            self._room_vao.release()
            self._room_buf.release()
        self._room_buf = self.ctx.buffer(data.tobytes())
        self._room_vao = self.ctx.vertex_array(self.room_prog, [(self._room_buf, "3f 3f", "in_pos", "in_norm")])
        cells = [max(1, round(2 * hw / GRID_SPACING_CM)), max(1, round(2 * hh / GRID_SPACING_CM)),
                 max(1, round(d / GRID_SPACING_CM))]
        self._cells = tuple(float(c) for c in cells)

    def _gpu_mesh(self, mesh: M.MeshData) -> _GpuMesh:
        g = self._gpu.get(mesh)
        if g is not None:
            return g
        vbo = self.ctx.buffer(mesh.interleaved().tobytes())
        buffers = [vbo]
        ibo = None
        if mesh.indices is not None:
            ibo = self.ctx.buffer(np.ascontiguousarray(mesh.indices, dtype="u4").tobytes())
            buffers.append(ibo)
        vao = self.ctx.vertex_array(
            self.mesh_prog, [(vbo, "3f 3f 2f 4f", "in_pos", "in_norm", "in_uv", "in_col")],
            index_buffer=ibo, index_element_size=4)
        tex = None
        if mesh.texture is not None:
            img = np.ascontiguousarray(mesh.texture, dtype=np.uint8)
            tex = self.ctx.texture((img.shape[1], img.shape[0]), 4, img.tobytes())
            tex.build_mipmaps()
            tex.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR)
            tex.anisotropy = 8.0
        g = _GpuMesh(vao, buffers, tex)
        self._gpu[mesh] = g
        return g

    def forget_unused(self, scene: Scene) -> None:
        """Free GPU memory of meshes that are no longer in the scene."""
        keep = {o.mesh for o in scene.objects} | {self._string}
        for mesh in [m for m in self._gpu if m not in keep]:
            self._gpu.pop(mesh).release()

    # --- drawing ------------------------------------------------------------
    def render(self, scene: Scene, eye, t: float, viewport: tuple[int, int, int, int]) -> None:
        ctx = self.ctx
        ctx.viewport = viewport
        ctx.enable(moderngl.DEPTH_TEST)
        ctx.disable(moderngl.CULL_FACE)
        ctx.clear(*CLEAR_COLOR, 1.0)

        room = self.room
        eye = np.asarray(eye, dtype=np.float64)
        near = float(np.clip(eye[2] * 0.05, 0.3, 5.0))
        far = float(eye[2] + room.depth + 100.0)
        proj, view = off_axis(eye, room.half_w, room.half_h, near, far)
        proj_b, view_b = gl_bytes(proj), gl_bytes(view)

        casters = scene.casters(t)[:MAX_CASTERS]
        if self.show_room:
            p = self.room_prog
            _set(p, "u_proj", proj_b)
            _set(p, "u_view", view_b)
            _set(p, "u_half", (room.half_w, room.half_h))
            _set(p, "u_depth", room.depth)
            _set(p, "u_cells", self._cells)
            _set(p, "u_grid_color", tuple(self.grid_color))
            _set(p, "u_light_dir", tuple(self.light_dir))
            arr = np.zeros((MAX_CASTERS, 4), dtype="f4")
            for i, (c, r) in enumerate(casters):
                arr[i] = (*c, r)
            _set(p, "u_casters", arr.tobytes())
            _set(p, "u_ncasters", len(casters))
            self._room_vao.render(moderngl.TRIANGLES)

        p = self.mesh_prog
        _set(p, "u_proj", proj_b)
        _set(p, "u_view", view_b)
        _set(p, "u_light_dir", tuple(self.light_dir))
        _set(p, "u_eye", tuple(eye))
        _set(p, "u_depth", room.depth)
        _set(p, "u_rim_color", (0.35, 0.55, 0.75))
        _set(p, "u_tex", 0)

        for obj in scene.objects:
            self._draw(obj.mesh, obj.matrix(t), double_sided=not obj.string)
            if obj.string and self.show_room:
                c = obj.centre(t)
                length = c[2] + room.depth
                if length > 0:
                    m = translation(c[0], c[1], (c[2] - room.depth) / 2) @ scaling(0.06, 0.06, length)
                    self._draw(self._string, m, double_sided=False)

    def _draw(self, mesh: M.MeshData, model: np.ndarray, double_sided: bool) -> None:
        g = self._gpu_mesh(mesh)
        p = self.mesh_prog
        _set(p, "u_model", gl_bytes(model))
        _set(p, "u_normal", np.ascontiguousarray(normal_matrix(model).T, dtype="f4").tobytes())
        _set(p, "u_color", tuple(mesh.base_color))
        _set(p, "u_specular", mesh.specular)
        _set(p, "u_shininess", mesh.shininess)
        _set(p, "u_emissive", mesh.emissive)
        _set(p, "u_double_sided", double_sided)
        if g.texture is not None:
            g.texture.use(0)
            _set(p, "u_use_tex", True)
        else:
            self._white.use(0)
            _set(p, "u_use_tex", False)
        g.vao.render(moderngl.TRIANGLES)

    def release(self) -> None:
        for g in self._gpu.values():
            g.release()
        self._gpu.clear()
        if self._room_vao is not None:
            self._room_vao.release()
            self._room_buf.release()
        self._white.release()
        self.mesh_prog.release()
        self.room_prog.release()


def render_offscreen(scene: Scene, eye, size: tuple[int, int], t: float = 0.0, *, show_room: bool = True,
                     grid_color=(0.25, 0.8, 1.0), samples: int = 4, ctx: moderngl.Context | None = None) -> np.ndarray:
    """Render one frame without a window. Returns an (H, W, 3) uint8 image."""
    own = ctx is None
    if own:
        ctx = moderngl.create_standalone_context(require=330)
    w, h = size
    samples = min(samples, ctx.max_samples)
    msaa = ctx.framebuffer(color_attachments=[ctx.renderbuffer((w, h), samples=samples)],
                           depth_attachment=ctx.depth_renderbuffer((w, h), samples=samples))
    out = ctx.framebuffer(color_attachments=[ctx.renderbuffer((w, h))])
    renderer = Renderer(ctx, scene.room, show_room=show_room, grid_color=grid_color)
    try:
        msaa.use()
        renderer.render(scene, eye, t, (0, 0, w, h))
        ctx.copy_framebuffer(out, msaa)
        data = out.read(components=3, alignment=1)
        img = np.frombuffer(data, dtype=np.uint8).reshape(h, w, 3)[::-1].copy()
    finally:
        renderer.release()
        msaa.release()
        out.release()
        if own:
            ctx.release()
    return img
