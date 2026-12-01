"""HoloWall main loop: tracker -> eye position -> off-axis render -> desktop."""

from __future__ import annotations

import argparse
import logging
import logging.handlers
import math
import queue
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import __version__
from .config import Config, config_dir, config_path
from .platform import windows
from .render import Renderer, Room, Scene, build_demo_scene, build_model_scene, build_scene, render_offscreen
from .tracking import FaceTracker, Tracker, create_tracker

log = logging.getLogger("holowall")

MIN_EYE_DISTANCE_CM = 10.0
LOST_FACE_GRACE_S = 1.5


@dataclass
class Display:
    monitor: object  # GLFWmonitor
    rect: tuple[int, int, int, int]  # x, y, w, h in virtual-screen pixels
    size_cm: tuple[float, float]

    @property
    def cm_per_px(self) -> float:
        return self.size_cm[0] / self.rect[2]


def screen_size_cm(cfg: Config, px_w: int, px_h: int, physical_mm: tuple[int, int],
                   content_scale: float) -> tuple[float, float]:
    """Physical size of the monitor: settings, then EDID, then a DPI guess."""
    aspect_diag = math.hypot(px_w, px_h)
    if cfg.screen_diagonal_in:
        diag_cm = float(cfg.screen_diagonal_in) * 2.54
        return diag_cm * px_w / aspect_diag, diag_cm * px_h / aspect_diag

    w_mm, h_mm = physical_mm
    if w_mm > 0 and h_mm > 0:
        diag_in = math.hypot(w_mm, h_mm) / 25.4
        aspect_ok = abs((w_mm / h_mm) / (px_w / px_h) - 1.0) < 0.15
        if 10.0 <= diag_in <= 100.0 and aspect_ok:
            return w_mm / 10.0, h_mm / 10.0

    ppi = 96.0 * max(content_scale, 1.0)
    log.warning("Could not read the screen size; guessing %.0f ppi. Set screen_diagonal_in in %s",
                ppi, config_path())
    return px_w / ppi * 2.54, px_h / ppi * 2.54


def persist(cfg: Config, key: str, value) -> None:
    """Change one setting and save just that key (CLI overrides stay unsaved)."""
    setattr(cfg, key, value)
    disk = Config.load()
    setattr(disk, key, value)
    disk.save()


class App:
    def __init__(self, cfg: Config, *, wallpaper: bool, tray: bool = True):
        self.cfg = cfg
        self.wallpaper = wallpaper
        self.use_tray = tray
        self.user_paused = False
        self.covered = False
        self._commands: queue.Queue = queue.Queue()
        self._quit = False
        self.tracker: Tracker | None = None
        self.tray = None
        self.scene: Scene | None = None
        self.window = None
        self.display: Display | None = None
        self._eye = np.array(cfg.rest_eye_cm, dtype=np.float64)

    # --- called from other threads -----------------------------------------
    def post(self, command: str, arg=None) -> None:
        self._commands.put((command, arg))

    def status_text(self) -> str:
        if self.user_paused:
            return "paused"
        if self.covered:
            return "sleeping (desktop hidden)"
        return (self.tracker.status if self.tracker else "starting").lower()

    def preview_enabled(self) -> bool:
        return bool(self.tracker and self.tracker.preview)

    # --- lifecycle ------------------------------------------------------------
    def run(self) -> int:
        import glfw

        windows.enable_dpi_awareness()
        if not glfw.init():
            log.error("Could not initialise GLFW")
            return 1
        try:
            self.display = self._pick_display()
            room = self._room_for(self.display.size_cm)
            self.scene = build_scene(self.cfg.scene, room, self.cfg.model_spin_rpm, self.cfg.pop_out)
            self._start_tracker()
            self._start_tray()
            while not self._quit:
                rebuild = self._session()
                if not rebuild:
                    break
                log.info("Desktop window was lost (Explorer restarted?); re-attaching")
                time.sleep(2.0)
        finally:
            if self.tracker:
                self.tracker.stop()
            if self.tray:
                self.tray.stop()
            glfw.terminate()
            if self.wallpaper:
                windows.refresh_wallpaper()
        return 0

    def _pick_display(self) -> Display:
        import glfw

        monitors = glfw.get_monitors()
        idx = self.cfg.monitor if 0 <= self.cfg.monitor < len(monitors) else 0
        if idx != self.cfg.monitor:
            log.warning("Monitor %d not found; using the primary monitor", self.cfg.monitor)
        mon = monitors[idx]
        mode = glfw.get_video_mode(mon)
        x, y = glfw.get_monitor_pos(mon)
        w, h = mode.size.width, mode.size.height
        size = screen_size_cm(self.cfg, w, h, glfw.get_monitor_physical_size(mon),
                              glfw.get_monitor_content_scale(mon)[0])
        name = glfw.get_monitor_name(mon)
        if isinstance(name, bytes):
            name = name.decode("utf-8", "replace")
        log.info("Monitor %d '%s': %dx%d px at (%d,%d), %.1f x %.1f cm (%.1f\")",
                 idx, name, w, h, x, y, size[0], size[1],
                 math.hypot(*size) / 2.54)
        return Display(mon, (x, y, w, h), size)

    def _room_for(self, size_cm: tuple[float, float]) -> Room:
        w, h = size_cm
        return Room(w / 2, h / 2, self.cfg.room_depth_ratio * w)

    def _start_tracker(self) -> None:
        if self.tracker:
            self.tracker.stop()
        w, h = self.display.size_cm
        self.tracker = create_tracker(self.cfg, w / 2, h / 2, self._cursor_normalised)
        self.tracker.start()
        log.info("Tracker: %s", type(self.tracker).__name__)

    def _start_tray(self) -> None:
        if self.use_tray:
            try:
                from .platform.tray import Tray

                self.tray = Tray(self)
                self.tray.start()
            except Exception as exc:
                log.warning("No tray icon (%s). Close the window or press Esc to quit.", exc)
                self.tray = None
        if self.tray is None and self.wallpaper:
            # Without the tray there would be no way to control or quit the wallpaper.
            log.warning("Wallpaper mode needs the tray icon; opening a window instead")
            self.wallpaper = False

    def _cursor_normalised(self):
        """Cursor position in [-1, 1] over the screen (or window), y up."""
        import glfw

        if self.wallpaper:
            pos = windows.cursor_position()
            if pos is None:
                return None
            x, y, w, h = self.display.rect
            return (2 * (pos[0] - x) / w - 1, 1 - 2 * (pos[1] - y) / h)
        if self.window is None:
            return None
        cx, cy = glfw.get_cursor_pos(self.window)
        w, h = glfw.get_window_size(self.window)
        if w == 0 or h == 0:
            return None
        nx = float(np.clip(2 * cx / w - 1, -1.5, 1.5))
        ny = float(np.clip(1 - 2 * cy / h, -1.5, 1.5))
        return nx, ny

    # --- one window's lifetime ---------------------------------------------
    def _create_window(self):
        import glfw

        cfg = self.cfg
        x, y, w, h = self.display.rect
        glfw.default_window_hints()
        glfw.window_hint(glfw.CONTEXT_VERSION_MAJOR, 3)
        glfw.window_hint(glfw.CONTEXT_VERSION_MINOR, 3)
        glfw.window_hint(glfw.OPENGL_PROFILE, glfw.OPENGL_CORE_PROFILE)
        glfw.window_hint(glfw.OPENGL_FORWARD_COMPAT, True)
        glfw.window_hint(glfw.SAMPLES, max(0, int(cfg.msaa)))
        glfw.window_hint(glfw.VISIBLE, False)
        if self.wallpaper:
            glfw.window_hint(glfw.DECORATED, False)
            glfw.window_hint(glfw.FOCUS_ON_SHOW, False)
            glfw.window_hint(glfw.AUTO_ICONIFY, False)
            window = glfw.create_window(w, h, "HoloWall", None, None)
            if window:
                glfw.set_window_pos(window, x, y)
        else:
            ww, wh = min(1280, int(w * 0.7)), min(720, int(h * 0.7))
            window = glfw.create_window(ww, wh, "HoloWall", None, None)
            if window:
                glfw.set_window_pos(window, x + (w - ww) // 2, y + (h - wh) // 2)
        if not window:
            raise RuntimeError("Could not create an OpenGL 3.3 window")

        try:
            from .icon import make_icon

            glfw.set_window_icon(window, 1, [make_icon(48)])
        except Exception:
            pass
        glfw.make_context_current(window)
        glfw.swap_interval(1)
        return window

    def _session(self) -> bool:
        """Create the window and render until quit. True = rebuild requested."""
        import glfw
        import moderngl

        window = self._create_window()
        self.window = window
        hwnd = None
        host = None
        if self.wallpaper:
            hwnd = glfw.get_win32_window(window)
            host = windows.attach_to_desktop(hwnd, self.display.rect)
            if host is None:
                log.error("Could not attach to the desktop; showing a normal window instead")
                self.wallpaper = False
        glfw.show_window(window)

        ctx = moderngl.create_context()
        log.info("OpenGL: %s (%s)", ctx.info.get("GL_RENDERER"), ctx.info.get("GL_VERSION"))
        renderer = Renderer(ctx, self.scene.room, show_room=self.cfg.show_room, grid_color=self.cfg.grid_color)

        if not self.wallpaper:
            glfw.set_key_callback(window, self._on_key)
            self._fit_room_to_window(renderer)  # the window is smaller than the screen

        rebuild = False
        t0 = time.monotonic()
        last = t0
        next_cover_check = 0.0
        next_host_check = 0.0
        pending_resize_at = None
        fb_size = glfw.get_framebuffer_size(window)
        last_status = ""

        try:
            while not self._quit:
                if glfw.window_should_close(window):
                    self._quit = True
                    break
                self._drain_commands(renderer)

                now = time.monotonic()
                if self.wallpaper and now >= next_host_check:
                    next_host_check = now + 2.0
                    if not (host and host.alive() and windows.is_window(hwnd)):
                        rebuild = True
                        break

                if self.wallpaper and self.cfg.pause_when_covered and now >= next_cover_check:
                    next_cover_check = now + 0.5
                    self.covered = windows.desktop_covered(self.display.rect, hwnd)

                paused = self.user_paused or self.covered
                self.tracker.set_paused(paused)
                if self.tracker.status != last_status:
                    last_status = self.tracker.status
                    log.info("Tracker status: %s", last_status)
                    if self.tray:
                        self.tray.refresh()

                if paused:
                    glfw.wait_events_timeout(0.25)
                    last = time.monotonic()
                    continue

                # Windowed mode: the room follows the window's size.
                size = glfw.get_framebuffer_size(window)
                if size != fb_size:
                    fb_size = size
                    pending_resize_at = now + 0.25
                if pending_resize_at and now >= pending_resize_at and not self.wallpaper:
                    pending_resize_at = None
                    self._fit_room_to_window(renderer)

                dt = now - last
                last = now
                eye = self._update_eye(dt, now)
                if fb_size[0] > 0 and fb_size[1] > 0:
                    renderer.render(self.scene, eye, now - t0, (0, 0, fb_size[0], fb_size[1]))
                    glfw.swap_buffers(window)

                glfw.poll_events()
                budget = 1.0 / max(1, self.cfg.fps_limit) - (time.monotonic() - now)
                if budget > 0.001:
                    time.sleep(budget)
        finally:
            renderer.release()
            ctx.release()
            self.window = None
            glfw.destroy_window(window)
        return rebuild

    def _fit_room_to_window(self, renderer: Renderer) -> None:
        import glfw

        w, h = glfw.get_framebuffer_size(self.window)
        if w <= 0 or h <= 0:
            return
        cpp = self.display.cm_per_px
        room = self._room_for((w * cpp, h * cpp))
        if room != self.scene.room:
            self.scene = build_scene(self.cfg.scene, room, self.cfg.model_spin_rpm, self.cfg.pop_out)
            renderer.set_room(room)
            renderer.forget_unused(self.scene)

    def _window_offset_cm(self) -> np.ndarray:
        """Where the window's centre is relative to the screen's centre."""
        import glfw

        if self.wallpaper or self.window is None:
            return np.zeros(3)
        wx, wy = glfw.get_window_pos(self.window)
        ww, wh = glfw.get_window_size(self.window)
        x, y, w, h = self.display.rect
        cpp = self.display.cm_per_px
        dx = (wx + ww / 2) - (x + w / 2)
        dy = (wy + wh / 2) - (y + h / 2)
        return np.array([dx * cpp, -dy * cpp, 0.0])

    def _update_eye(self, dt: float, now: float) -> np.ndarray:
        s = self.tracker.sample()
        if s.position_cm is not None and (s.tracking or now - s.last_seen < LOST_FACE_GRACE_S):
            target, tau = np.asarray(s.position_cm), 0.03
        else:
            target, tau = np.asarray(self.cfg.rest_eye_cm, dtype=np.float64), 0.8
        if not isinstance(self.tracker, FaceTracker):
            tau = 0.02  # the mouse is already smooth; keep it snappy
        a = 1.0 - math.exp(-max(dt, 0.0) / tau)
        self._eye = self._eye + (target - self._eye) * a
        eye = self._eye - self._window_offset_cm()
        eye[2] = max(eye[2], MIN_EYE_DISTANCE_CM)
        return eye

    # --- commands -----------------------------------------------------------
    def _on_key(self, window, key, scancode, action, mods) -> None:
        import glfw

        if action != glfw.PRESS:
            return
        mapping = {
            glfw.KEY_ESCAPE: ("quit", None),
            glfw.KEY_SPACE: ("toggle_pause", None),
            glfw.KEY_C: ("calibrate", None),
            glfw.KEY_P: ("toggle_preview", None),
            glfw.KEY_R: ("toggle_room", None),
            glfw.KEY_M: ("tracker", "mouse" if self.cfg.tracker == "face" else "face"),
        }
        if key in mapping:
            self.post(*mapping[key])

    def _drain_commands(self, renderer: Renderer) -> None:
        while True:
            try:
                cmd, arg = self._commands.get_nowait()
            except queue.Empty:
                return
            try:
                self._handle(cmd, arg, renderer)
            except Exception:
                log.exception("Command %s failed", cmd)
            if self.tray:
                self.tray.refresh()

    def _notify(self, message: str) -> None:
        log.info(message)
        if self.tray:
            self.tray.notify(message)

    def _handle(self, cmd: str, arg, renderer: Renderer) -> None:
        cfg = self.cfg
        if cmd == "quit":
            self._quit = True
        elif cmd == "toggle_pause":
            self.user_paused = not self.user_paused
        elif cmd == "tracker":
            persist(cfg, "tracker", arg)
            self._start_tracker()
        elif cmd == "toggle_preview":
            if self.tracker:
                self.tracker.preview = not self.tracker.preview
        elif cmd == "calibrate":
            scale = self.tracker.calibrate(cfg.calibration_distance_cm) if self.tracker else None
            if scale is None:
                self._notify("Calibration needs the webcam to see your face.")
            else:
                persist(cfg, "depth_scale", scale)
                self._notify(f"Calibrated for {cfg.calibration_distance_cm:g} cm.")
        elif cmd == "scene":
            room = self.scene.room
            try:
                if arg == "demo":
                    scene = build_demo_scene(room)
                else:
                    scene = build_model_scene(arg, room, cfg.model_spin_rpm, cfg.pop_out)
            except Exception as exc:
                log.exception("Could not load %s", arg)
                self._notify(f"Could not open {Path(arg).name}: {exc}")
                return
            self.scene = scene
            renderer.forget_unused(scene)
            persist(cfg, "scene", arg)
        elif cmd == "toggle_room":
            persist(cfg, "show_room", not cfg.show_room)
            renderer.show_room = cfg.show_room
        elif cmd == "toggle_startup":
            windows.set_run_at_startup(not windows.get_run_at_startup())
        elif cmd == "open_config":
            windows.open_path(config_path())
        else:
            log.warning("Unknown command %s", cmd)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def setup_logging(debug: bool) -> None:
    root = logging.getLogger()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%H:%M:%S")
    try:
        config_dir().mkdir(parents=True, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(config_dir() / "holowall.log", maxBytes=1_000_000,
                                                  backupCount=1, encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    except OSError:
        pass
    if sys.stderr is not None:  # pythonw has no console
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        root.addHandler(sh)


def _parse_vec(text: str, n: int) -> tuple[float, ...]:
    parts = [float(p) for p in text.replace("x", ",").split(",")]
    if len(parts) != n:
        raise argparse.ArgumentTypeError(f"expected {n} numbers, got {text!r}")
    return tuple(parts)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="holowall",
        description="Head-tracked 3D wallpaper: your webcam follows your eyes and the desktop "
                    "becomes a window into a 3D scene.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument("--windowed", action="store_true", help="run in a normal window instead of as the wallpaper")
    p.add_argument("--mouse", action="store_true", help="use the mouse instead of the webcam (not saved)")
    p.add_argument("--scene", help='"demo" or a path to a .glb/.gltf/.obj/... model')
    p.add_argument("--monitor", type=int, help="monitor index (0 = primary)")
    p.add_argument("--camera", type=int, help="webcam index")
    p.add_argument("--preview", action="store_true", help="show the webcam view with tracking points")
    p.add_argument("--no-room", action="store_true", help="hide the grid room")
    p.add_argument("--no-tray", action="store_true", help="no system tray icon")
    p.add_argument("--debug", action="store_true", help="verbose logging")
    g = p.add_argument_group("still image (no window, no webcam)")
    g.add_argument("--still", metavar="PNG", help="render one frame to an image and exit")
    g.add_argument("--eye", type=lambda s: _parse_vec(s, 3), default=(0.0, 0.0, 60.0),
                   help="eye position in cm, e.g. --eye=-20,5,55 (default 0,0,60)")
    g.add_argument("--size", type=lambda s: _parse_vec(s, 2), default=(1920, 1080), help="pixels, e.g. 1920x1080")
    g.add_argument("--time", type=float, default=1.0, help="animation time in seconds")
    return p


def render_still(cfg: Config, args) -> int:
    from PIL import Image

    w, h = int(args.size[0]), int(args.size[1])
    diag = float(cfg.screen_diagonal_in or 15.6) * 2.54
    k = diag / math.hypot(w, h)
    room = Room(w * k / 2, h * k / 2, cfg.room_depth_ratio * w * k)
    scene = build_scene(cfg.scene, room, cfg.model_spin_rpm, cfg.pop_out)
    img = render_offscreen(scene, args.eye, (w, h), args.time, show_room=cfg.show_room,
                           grid_color=cfg.grid_color, samples=max(1, cfg.msaa))
    Image.fromarray(img).save(args.still)
    log.info("Wrote %s", args.still)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    setup_logging(args.debug)
    log.info("HoloWall %s", __version__)

    cfg = Config.load()
    if args.mouse:
        cfg.tracker = "mouse"
    if args.scene:
        cfg.scene = args.scene if args.scene == "demo" else str(Path(args.scene).expanduser().resolve())
    if args.monitor is not None:
        cfg.monitor = args.monitor
    if args.camera is not None:
        cfg.camera_index = args.camera
    if args.no_room:
        cfg.show_room = False

    if args.still:
        return render_still(cfg, args)

    wallpaper = windows.IS_WINDOWS and not args.windowed
    if not windows.IS_WINDOWS and not args.windowed:
        log.info("Wallpaper mode is Windows-only; opening a window instead")
    if wallpaper and not windows.acquire_single_instance():
        log.error("HoloWall is already running (look for it in the system tray)")
        return 1

    app = App(cfg, wallpaper=wallpaper, tray=not args.no_tray)
    if args.preview and cfg.tracker == "face":
        app.post("toggle_preview")
    try:
        return app.run()
    except KeyboardInterrupt:
        return 0
