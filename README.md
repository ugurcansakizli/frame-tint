# Frame Tint (v2)

Software color passthrough for the **Valve Steam Frame**, running on-headset without root (with optional LAN PC GPU offload).

The Steam Frame's built-in passthrough cameras are monochrome. Frame Tint borrows the headset's front tracking camera buffers via a minimal SteamVR driver, predicts plausible colors with a neural colorization model, anchors those colors in 3D room direction using head tracking, follows moving objects with optical flow, and displays the live result as a room-pinned SteamVR overlay.

![Black and white camera pictures next to the color model's output, two examples](docs/images/model-only.jpg)

> **Status: experimental prototype (v2 rewrite).** Colors are plausible neural-network guesses, **not true colors**: walls, wood, and skin usually look natural, while unusual objects can shift hue, and fast-moving objects stay muted until the next color pass. Frame Tint is unofficial and not affiliated with Valve; SteamOS or SteamVR updates may break undocumented camera/overlay internals.

---

## What's New in v2

- **Modular Python architecture (`src/frametint/`):** Replaced the monolithic ~980-line `live_server.py` with clean modules for config, geometry, pluggable models, color ops, spatial memory, binary IPC, pipeline orchestration, and web UI (`src/server/live_server.py` remains as a thin compatibility entrypoint).
- **SLERP head-pose interpolation:** Replaced nearest-neighbor 100 Hz pose lookup with SO(3) quaternion SLERP + linear translation interpolation (`PoseBuffer`), removing angular quantization jumps during fast head turns.
- **Vulkan GPU composition (`compose.comp` + `FTL1`):** When built with `glslc` or `glslangValidator`, `ftoverlay` runs a Vulkan compute shader on the headset's GPU to upsample `ab`, convert `Lab -> sRGB`, and assemble side-by-side stereo directly into the overlay `VkImage`—cutting memory bandwidth by ~3.3x and offloading the CPU. Shared memory (`FTS1`/`FTL1`) is now used for both mono and stereo modes.
- **Pluggable model backends (`FT_MODEL_TYPE`):** Auto-detects and supports `ddcolor`, `siggraph17` / `eccv16` (much faster pure-CNN alternative), and `rgb` (DeOldify / custom U-Net) ONNX models, plus seamless fallback to the optional PC CUDA helper (`FT_REMOTE`).
- **Frame-delivery & stutter diagnostics (`FTD1`):** `ftoverlay` measures inter-frame gaps (`p95`, `max`), Vulkan/SteamVR submit latency, and invalid pose counts every 4 seconds and surfaces them in logs and the web status page.
- **Clean shutdown & C/C++ cleanup:** Tracks and terminates all `ftgrab`/`ftoverlay` child processes cleanly on `SIGINT`, `SIGTERM`, and dashboard Quit; removed dead pre-driver code from `ftgrab.c` and abandoned `FT_TINT` branches.

---

## Requirements

- Valve Steam Frame running SteamOS (`aarch64`) with SteamVR in `/opt/steamvr`.
- Factory calibration file `/persist/xrservice.json` (present on stock units).
- Internet access during install (Python packages in a local venv).
- Build tools: `g++`, `gcc`, `python3` (with `venv`), `curl`. Optional: `glslc` or `glslangValidator` to enable the Vulkan GPU Lab→sRGB compute shader.

---

## Install

On the headset (Desktop Mode terminal or `ssh steamos@<headset>`):

```bash
git clone https://github.com/ugurcansakizli/frame-tint.git
cd frame-tint
bash install.sh --restart
```

*(Omit `--restart` if you prefer to restart SteamVR manually later.)* Everything installs inside your home directory (`~/.local/share/frametint`, `~/.local/bin`, `~/.config/frametint`)—no `sudo` required. The installer builds the camera driver, grabber, and Vulkan-accelerated overlay, registers and enables the driver in SteamVR, copies the models, and adds the **Frame Tint** launcher.

Put the headset on, launch **Frame Tint** from SteamVR's *Launch Program* list, and open **`http://frame:8000`** (or `http://<headset-ip>:8000`) from your PC, phone, or in-headset browser to tweak models, vividness, white balance, contrast, and presets live!

To uninstall everything: `bash uninstall.sh`.

---

## Usage

- **In-headset controls:**
  - Open the SteamVR dashboard and select **Frame Tint** to **Switch OFF/ON** (hiding pauses all processing and cools the headset) or **Quit Frame Tint**.
  - Double-tap **View** on the left controller to toggle visibility while the dashboard is closed.
- **Web status & preview:** Open `http://<headset-ip>:8000` on any device on the same network to view live camera/color/display FPS, per-stage timings, delivery stutter diagnostics, and an MJPEG preview.
- **Live tuning (headset localhost only):**
  ```bash
  curl "http://127.0.0.1:8000/set?vivid=2.0&balance=0.5&steady=0.25"
  ```
- **Config & logs:** `~/.config/frametint/frametint.conf` and `~/.local/state/frametint/frametint.log`.

---

## Settings (`~/.config/frametint/frametint.conf`)

| Setting | Description | Default |
|---|---|---|
| `FT_STEREO` | `0`: mono flat panel from right camera (most reliable). `1`: side-by-side stereo from both front cameras (experimental) | `0` |
| `FT_RES` | Output width in pixels (`960` is near native camera detail; `640` is faster) | `960` |
| `FT_SCALE` | Panel angular size (`1` = life-size, `0.5` = half-size) | `1` |
| `FT_ALPHA` | Panel opacity (`0..1`) | `1` |
| `FT_IPD` | Interpupillary distance in metres (used with `FT_STEREO=1`) | `0.063` |
| `FT_PIN` | `1`: pin panel to world pose of each camera frame; `0`: head-locked | `1` |
| `FT_GPU_COMPOSE` | `1`: use Vulkan compute shader (`FTL1`) in `ftoverlay` when compiled in; `0`: CPU Lab→RGB | `1` |
| `FT_MODEL` | ONNX color model filename in `~/.local/share/frametint/models/` | `ddcolor-fast2-8bit-256.onnx` |
| `FT_MODEL_TYPE` | Model I/O adapter: `auto`, `ddcolor`, `siggraph17`, or `rgb` | `auto` |
| `FT_REMOTE` | Optional PC GPU server `<ip>:8765` (see [pc/README.md](pc/README.md)); falls back to headset model automatically | off |
| `FT_VIVID` | Chroma boost (`1` = raw model output, `tanh`-clamped) | `1.8` |
| `FT_BALANCE` | Global white-balance strength (`0..1`) | `0.6` |
| `FT_CONTRAST` | Photo-like brightness stretch + CLAHE (`0..1`) | `1` |
| `FT_MODEL_CONTRAST` | `1`: apply contrast stretch to color model input (reduces orange cast) | `1` |
| `FT_STEADY` | Temporal IIR color smoothing (`0.05..1`; lower = steadier, motion still updates immediately) | `0.2` |
| `FT_SOLID` | `1`: preserve chroma when averaging colors inside patches/objects | `1` |
| `FT_DEGRAIN` / `FT_SHARP` | `1`: 3×3 median denoise / full-res guided color upsampling | `0` / `0` |
| `FT_MEMORY` / `FT_SNAP` / `FT_THINGS` | `0` disables 360° color memory / watershed edge snapping / FastSAM object outlines | `1` / `1` / `1` |
| `FT_FOVEA` | `1`: eye-tracked high-detail color passes around gaze | `0` |
| `FT_FOVEA_DEG` / `FT_FOVEA_EVERY` | Gaze crop width in degrees / frequency (1 in N answers) | `60` / `2` |
| `FT_POSE_LAG` | Seconds between camera exposure and head-pose lookup (SLERP-interpolated) | `0.01` |
| `FT_CORES`, `FT_DISPLAY_CORES`, `FT_LEFT_CORES`, `FT_THINGS_CORES` | CPU core pinning (cores 0–1 slow, 2–7 fast) | `4,5,6,7` / `2` / `3` / `3` (`0,1` stereo) |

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
