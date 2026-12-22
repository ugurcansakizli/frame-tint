# Frame Tint (v2)

Software color passthrough for the **Valve Steam Frame**, running on-headset without root (with optional LAN PC GPU offload).

The Steam Frame's built-in passthrough cameras are monochrome. Frame Tint borrows the headset's front tracking camera buffers via a minimal SteamVR driver, predicts plausible colors with a neural colorization model, anchors those colors in 3D room direction using head tracking, follows moving objects with optical flow, and displays the live result as a room-pinned SteamVR overlay.

> **Safety:** this replaces your view of the room. If pictures stop arriving, the panel hides itself after a quarter of a second, but do not rely on it for walking around, stairs, or anything that can hurt you.

![Black and white camera pictures next to the color model's output, two examples](docs/images/model-only.jpg)

> **Status: experimental prototype (v2 rewrite).** Colors are plausible neural-network guesses, **not true colors**: walls, wood, and skin usually look natural, while unusual objects can shift hue, and fast-moving objects stay muted until the next color pass. Frame Tint is unofficial and not affiliated with Valve; SteamOS or SteamVR updates may break undocumented camera/overlay internals.

---

## What's New in v2

- **Modular Python architecture (`src/frametint/`):** Replaced the monolithic ~980-line `live_server.py` with clean modules for config, geometry, pluggable models, color ops, spatial memory, binary IPC, pipeline orchestration, and web UI (`src/server/live_server.py` remains as a thin compatibility entrypoint).
- **SLERP head-pose interpolation:** Replaced nearest-neighbor 100 Hz pose lookup with SO(3) quaternion SLERP + linear translation interpolation (`PoseBuffer`), removing angular quantization jumps during fast head turns.
- **Vulkan GPU composition (`compose.comp` + `FTR1`/`FTL1`):** `ftoverlay` runs a Vulkan compute shader on the headset's GPU that straightens the camera picture, sets its contrast, upsamples `ab`, converts `Lab -> sRGB`, and assembles side-by-side stereo directly into the overlay `VkImage`. The compiled shader is included, so no shader compiler is needed. Shared memory is now used for both mono and stereo modes.
- **Pluggable model backends (`FT_MODEL_TYPE`):** Auto-detects and supports `ddcolor`, `siggraph17` / `eccv16` (much faster pure-CNN alternative), and `rgb` (DeOldify / custom U-Net) ONNX models, plus seamless fallback to the optional PC CUDA helper (`FT_REMOTE`).
- **Resting models:** While everything in view already has a color (and nothing moves), the color and outline models look again only every 2 s instead of running without a break. A hand, or a new part of the room, wakes them at once.
- **Frame-delivery & stutter diagnostics (`FTD1`):** `ftoverlay` measures inter-frame gaps (`p95`, `max`), Vulkan/SteamVR submit latency, and invalid pose counts every 4 seconds and surfaces them in logs and the web status page.
- **Clean shutdown & C/C++ cleanup:** Tracks and terminates all `ftgrab`/`ftoverlay` child processes cleanly on `SIGINT`, `SIGTERM`, and dashboard Quit; removed dead pre-driver code from `ftgrab.c` and abandoned `FT_TINT` branches.

---

## Requirements

- Valve Steam Frame running SteamOS (`aarch64`) with SteamVR in `/opt/steamvr`.
- Factory calibration file `/persist/xrservice.json` (present on stock units).
- Internet access during install (Python packages in a local venv).
- Build tools: `g++`, `gcc`, `python3` (with `venv`), `curl`. `glslc` or `glslangValidator` only if you change `compose.comp`.

---

## Install

On the headset (Desktop Mode terminal or `ssh steamos@<headset>`):

```bash
git clone https://github.com/ugurcansakizli/frame-tint.git
cd frame-tint
bash install.sh --restart
```

*(Omit `--restart` if you prefer to restart SteamVR manually later.)* Everything installs inside your home directory (`~/.local/share/frametint`, `~/.local/bin`, `~/.config/frametint`)—no `sudo` required. The installer builds the camera driver, grabber, and Vulkan-accelerated overlay, registers and enables the driver in SteamVR, copies the models, and adds the **Frame Tint** launcher.

Put the headset on and launch **Frame Tint** from SteamVR's *Launch Program* list. Its SteamVR dashboard panel shows a web address such as `http://frame:8000/?key=...`: open it on your PC or phone to tweak models, vividness, white balance, contrast, and presets live. The browser remembers the key.

To uninstall everything: `bash uninstall.sh`.

---

## Usage

- **In-headset controls:**
  - Open the SteamVR dashboard and select **Frame Tint** to **Switch OFF/ON** (off pauses everything, cameras included, and cools the headset) or **Quit**.
  - Double-tap **View** on the left controller to toggle visibility while the dashboard is closed.
- **Web status & preview:** Open the address from the dashboard panel on a device in the same network to view live camera/color/display FPS, per-stage timings, delivery stutter diagnostics, and an MJPEG preview.
- **Who can see it:** the page shows your room, so other devices need the key (kept in `~/.config/frametint/web-key`; delete the file to get a new one), only private networks are answered, and other websites in your browser are refused. The connection is plain HTTP: on a network you do not trust, set `FT_BIND=127.0.0.1`.
- **Live tuning from the headset itself (no key needed):**
  ```bash
  curl "http://127.0.0.1:8000/set?vivid=2.0&balance=0.5&steady=0.25"
  ```
- **Config & logs:** `~/.config/frametint/frametint.conf` and `~/.local/state/frametint/frametint.log`.

---

## Settings (`~/.config/frametint/frametint.conf`)

| Setting | Description | Default |
|---|---|---|
| `FT_STEREO` | `1`: side-by-side stereo from both front cameras. `0`: mono flat panel from the right camera (less work) | `1` |
| `FT_RES` | Output width in pixels (`960` is near native camera detail; `640` is faster; rounded down to a multiple of 32) | `960` |
| `FT_SCALE` | Panel angular size (`1` = life-size, `0.5` = half-size) | `1` |
| `FT_ALPHA` | Panel opacity (`0..1`) | `1` |
| `FT_IPD` | Interpupillary distance in metres (used with `FT_STEREO=1`) | `0.063` |
| `FT_PIN` | `1`: pin panel to world pose of each camera frame; `0`: head-locked | `1` |
| `FT_GPU_COMPOSE` | `1`: finish the picture with the Vulkan compute shader in `ftoverlay`; `0`: on the CPU | `1` |
| `FT_GPU_RECTIFY` | `1`: also straighten the camera picture and set its contrast there | `1` |
| `FT_ADAPTIVE` / `FT_IDLE_EVERY` | `1`: let the models rest while nothing in view needs a color / seconds between looks while resting | `1` / `2` |
| `FT_STALL_MS` | Hide the panel when no new picture arrived for this long | `250` |
| `FT_WEB_KEY` / `FT_BIND` | Key for the web page (empty: made automatically, `off`: none) / address it listens on | auto / `0.0.0.0` |
| `FT_MODEL` | ONNX color model filename in `~/.local/share/frametint/models/` | `ddcolor-fast2-8bit-256.onnx` |
| `FT_MODEL_TYPE` | Model I/O adapter: `auto`, `ddcolor`, `siggraph17`, or `rgb` | `auto` |
| `FT_REMOTE` | Optional PC GPU server `<ip>:8765` (see [pc/README.md](pc/README.md)); falls back to headset model automatically | off |
| `FT_VIVID` | Chroma boost (`1` = raw model output, `tanh`-clamped) | `1.8` |
| `FT_BALANCE` | Global white-balance strength (`0..1`) | `0.6` |
| `FT_CONTRAST` | Photo-like brightness stretch + CLAHE (`0..1`) | `1` |
| `FT_MODEL_CONTRAST` | `1`: boost contrast before asking the headset color model. Makes it answer with no color at all much more often | `0` |
| `FT_STEADY` | Temporal IIR color smoothing (`0.05..1`; lower = steadier, motion still updates immediately) | `0.2` |
| `FT_SOLID` | `1`: preserve chroma when averaging colors inside patches/objects | `1` |
| `FT_OUTLINE_MIX` | `1`: one flat color per object outline, `0`: none. Not set: `1` for the headset model, `0.5` for a PC's better colors | by model |
| `FT_DEGRAIN` / `FT_SHARP` | `1`: 3×3 median denoise / full-res guided color upsampling | `0` / `0` |
| `FT_MEMORY` / `FT_SNAP` / `FT_THINGS` | `0` disables 360° color memory / watershed edge snapping / FastSAM object outlines | `1` / `1` / `1` |
| `FT_FOVEA` | `1`: eye-tracked high-detail color passes around gaze | `0` |
| `FT_FOVEA_DEG` / `FT_FOVEA_EVERY` | Gaze crop width in degrees / frequency (1 in N answers) | `60` / `2` |
| `FT_POSE_LAG` | Seconds between camera exposure and head-pose lookup (SLERP-interpolated) | `0.01` |
| `FT_CORES`, `FT_DISPLAY_CORES`, `FT_LEFT_CORES`, `FT_THINGS_CORES` | CPU core pinning (cores 0–1 slow, 2–7 fast) | `4,5,6,7` / `2` / `3` / `3` (`0,1` stereo) |

---

## Privacy: what installing this opens up

SteamOS does not let programs see the tracking cameras. Frame Tint's SteamVR driver lends them to one program, the installed `ftgrab`, as long as SteamVR runs. But `ftgrab` can be started by any program that runs as your user, and it writes the pictures to its output. So after installing, treat every program you run on the headset as able to see through its cameras. `bash uninstall.sh` and a SteamVR restart close this again.

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): system diagram, binary protocols, Vulkan compute path, and Python package layout.
- [models/README.md](models/README.md): shipped models, pluggable model adapters, and CPU/GPU model tradeoff guide.
- [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md): building, offline unit tests, diagnostics, and optimization roadmap.
- [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md): open headset/SteamVR quirks and measurements.
- [pc/README.md](pc/README.md): optional CUDA PC offload helper.
- [tools/README.md](tools/README.md): recording, benchmarking, and camera diagnostic utilities.

---

## Credits & License

- **Passthrough PiP for Steam Frame** by Sippbox (MIT; [github.com/Sippbox/frame-passthrough-pip](https://github.com/Sippbox/frame-passthrough-pip)): the `vrserver` dma-buf lender technique, overlay setup, and software dashboard canvas.
- **DDColor** (Apache-2.0), **FastSAM** (check license before redistribution—see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)), OpenCV, ONNX Runtime, NumPy, OpenVR SDK, Khronos Vulkan headers, stb, Atkinson Hyperlegible.

Licensed under [MIT](LICENSE).
