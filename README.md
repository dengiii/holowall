# HoloWall

**Your desktop, but it's a window.** HoloWall uses your webcam to follow your eyes and renders a 3D scene as your Windows wallpaper, with the perspective locked to where your head is. Lean left and you see further around the right wall. Move closer and the room opens up. Objects hang behind the glass, and some float out in front of it.

![The same scene seen from the left, the centre and the right](docs/preview.png)

*The same frame seen from three head positions. On your monitor this changes smoothly as you move.*

> **Early version (0.1).** The tracking and rendering work and are tested, but the wallpaper mode (drawing behind the desktop icons) is new and hasn't been tried on many Windows builds yet. If something looks off, run `holowall-console --windowed` and open an issue with your Windows version and `%APPDATA%\HoloWall\holowall.log`.

> Tip: close one eye. With both eyes open, your stereo vision keeps telling your brain the screen is flat. With one eye closed, the illusion is very convincing.

## How it works

1. **Eye tracking.** MediaPipe Face Landmarker finds 478 face points, including the centres of both irises, in every webcam frame.
2. **Where are you?** The distance between your pupils (about 63 mm for most adults) tells HoloWall how far away you are, using the pinhole camera model. MediaPipe's per-point depth makes this hold up when you turn your head. Where the point between your eyes sits in the image gives left/right and up/down. A One Euro filter removes jitter without adding lag.
3. **Off-axis projection.** The monitor is treated as a real window of known physical size. Every frame, the virtual camera moves to your real eye position and its view frustum is skewed so that it passes exactly through the four corners of the screen. Anything on the glass stays put, and everything behind it shifts with correct parallax.
4. **Behind the icons.** On Windows, the OpenGL window is parented to the desktop's WorkerW layer (on Windows 11 24H2 and later, inside Progman, just under the icon view). It sits under your icons like a normal wallpaper.

## Requirements

- Windows 10 or 11
- A webcam (any built-in laptop camera works)
- A GPU with OpenGL 3.3 (anything from the last ten years)
- Python 3.11 or newer, 64-bit (3.12 recommended), unless you use a built `.exe`

## Install and run

```powershell
git clone https://github.com/dengiii/holowall.git
cd holowall
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install -e .

# Try it in a normal window first (press Esc to quit):
holowall-console --windowed --preview

# Then run it as your wallpaper (control it from the tray icon):
holowall
```

On first run HoloWall downloads the face model (about 4 MB) to `%APPDATA%\HoloWall\models`.

No webcam? `holowall --mouse` uses the mouse pointer as your head.

## Controls

**Tray icon** (wallpaper mode): pause, switch between webcam and mouse, show the camera view, calibrate, pick a scene or open your own 3D model, toggle the grid room, start with Windows, open the settings file, and quit.

**Keys** (windowed mode):

| Key | Action |
| --- | --- |
| `Esc` | Quit |
| `Space` | Pause |
| `C` | Calibrate distance |
| `P` | Show/hide the camera view |
| `R` | Show/hide the grid room |
| `M` | Switch between webcam and mouse |

HoloWall stops rendering and releases the webcam (the camera light goes off) while a maximised or fullscreen window covers the desktop.

## Getting the illusion right

The effect depends on HoloWall knowing real-world sizes:

1. **Screen size.** It reads this from the monitor (EDID). If the log says it had to guess, set `screen_diagonal_in` in the settings file (for example `15.6`).
2. **Distance.** Sit exactly 60 cm from the screen (measure it), look at the screen and choose **Calibrate** in the tray (or press `C` in windowed mode). This corrects for your pupil distance and your webcam's lens.
3. **Camera position.** `camera_offset_cm` is where the webcam sits relative to the top centre of the screen. The default `[0, 1]` (1 cm above the panel) fits most laptops. For a webcam clipped on top of a desktop monitor, try `[0, 2.5]`.

## Your own 3D scenes

Open any `.glb`, `.gltf`, `.obj`, `.stl`, `.ply`, `.off`, `.3mf` or `.dae` file from the tray (**Scene > Open 3D model...**) or with `--scene path\to\model.glb`. HoloWall scales and centres it inside the room, lets it poke slightly out of the screen, and turns it slowly (`model_spin_rpm`, `0` to keep it still). Base colours, vertex colours and base-colour textures are supported. glTF/GLB gives the best results.

## Settings

Settings live in `%APPDATA%\HoloWall\config.json` (open it from the tray). The log is in the same folder.

| Setting | Default | What it does |
| --- | --- | --- |
| `tracker` | `"face"` | `"face"` for the webcam, `"mouse"` for the pointer |
| `camera_index` | `0` | Which webcam to use |
| `camera_hfov_deg` | `65` | Horizontal field of view of the webcam |
| `camera_mirrored` | `false` | Set if your driver already mirrors the picture (left/right feel swapped) |
| `camera_offset_cm` | `[0, 1]` | Webcam position relative to the top centre of the screen |
| `ipd_mm` | `63` | Your pupil distance (calibration makes this less important) |
| `depth_scale` | `1.0` | Set by calibration |
| `smoothing_min_cutoff` / `smoothing_beta` | `1.0` / `0.02` | Lower cutoff = steadier; higher beta = less lag on fast moves |
| `monitor` | `0` | Which monitor to cover (0 = primary) |
| `screen_diagonal_in` | `null` | Physical screen size; `null` reads it from the monitor |
| `fps_limit` | `60` | Frame-rate cap |
| `pause_when_covered` | `true` | Sleep while a fullscreen or maximised window hides the desktop |
| `scene` | `"demo"` | `"demo"` or a path to a model |
| `show_room` | `true` | The grid room behind the glass |
| `room_depth_ratio` | `0.9` | Room depth as a fraction of the screen width |
| `grid_color` | `[0.25, 0.8, 1.0]` | Grid line colour (RGB, 0 to 1) |
| `pop_out` | `0.15` | How far models stick out of the screen |

## Build a standalone .exe

```powershell
.\scripts\build.ps1
```

This produces `dist\HoloWall\HoloWall.exe`, which runs without Python installed.

## Troubleshooting

- **The camera doesn't turn on.** Check *Settings > Privacy & security > Camera > Let desktop apps access your camera*, and close other apps that are using it. Try `camera_index: 1` if you have more than one camera.
- **Left and right feel swapped.** Flip `camera_mirrored`.
- **Things feel too deep or too shallow.** Calibrate (see above) and check `screen_diagonal_in`.
- **The wallpaper stays black or nothing shows.** Run `holowall-console --windowed` to check that rendering works, then look in `%APPDATA%\HoloWall\holowall.log`. Please open an issue with your Windows version (`winver`) and the log.
- **Render a still image without a window or webcam:** `holowall-console --still out.png --eye=-20,5,55`

## Development

```powershell
pip install -e ".[dev]"
pytest
```

```
src/holowall/
  app.py            main loop, CLI, commands
  config.py         settings file
  tracking/         webcam, face detection, eye position math, smoothing
  render/           off-axis projection, shaders, scenes, model loading
  platform/         Windows desktop layer, tray icon
```

## Roadmap

- Multi-monitor wallpaper (one window per screen, sharing one tracker)
- Scene packs: space, aquarium, city diorama
- Settings window instead of a JSON file
- Lower power use: render only when your head moves

## License

[MIT](LICENSE). The face model (MediaPipe Face Landmarker, Apache 2.0) is downloaded from Google on first run and is not part of this repository.
