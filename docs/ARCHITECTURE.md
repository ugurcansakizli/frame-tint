# Architecture (Frame Tint v2)

Frame Tint runs on the Valve Steam Frame (SteamOS, `aarch64`, Snapdragon 8 Gen 3: cores 0–1 efficiency, cores 2–7 performance) with optional LAN offload of the colorization model to a PC GPU.

## High-Level Data Flow

```text
XRService (Valve, owns cameras)                    vrserver (SteamVR)
  captures into V4L2 dma-bufs                        loads driver_frametint.so
           |                                                  |
           |  pidfd_getfd (allowed: vrserver is parent)       |
           |                                                  v
           |                                   /run/user/<uid>/frametint/cameras.sock
           v                                                  | (SCM_RIGHTS)
     [dma-bufs] <--------- dup fds --------- ftgrab (C) ------+  (1 process per camera)
                                               | "FTG1" + uint8 gray on stdout (~30 fps)
                                               v
                                  python -m frametint (src/frametint/)
                                  - PoseBuffer (100 Hz SLERP interpolation)
                                  - Colorizer thread (cores 4-7): ONNX or Remote PC
                                  - ColorMemory (360 deg equirectangular Lab map)
                                  - Outliner thread (core 3 / 0-1): FastSAM-s
                                  - Composer thread (core 2): follow + memory + snap + steady
                                  - LeftEye thread (core 3, stereo): DIS flow color transfer
                                               |
                                               | /dev/shm/frametint-view (3 ring slots)
                                               | + pipe header ("FTL1" Lab or "FTS1" RGBA)
                                               v
                                         ftoverlay (C++ / Vulkan)
                                         - Vulkan compute (compose.comp): Lab->sRGB + SBS
                                           (or Vulkan staging upload fallback for RGBA)
                                         - SteamVR overlay + dashboard UI + controller input
                                         - stdout (52-byte records): FTC1, FTP1, FTE1, FTA1,
                                           FTT1, FTQ1, FTD1 -> back to Python
```

---

## Codebase Layout

### Native Components (`src/`)

| Path | Role |
|---|---|
| `src/common/fd_protocol.hpp`, `fd_protocol_c.h` | Shared C++/C wire structs (`FT_MAGIC`, `BufferRequest`, `BufferReply`) for camera buffer lending. |
| `src/common/xrservice.hpp` | Finds `vrserver`'s `XRService` child, parses its open log for `/dev/video*` camera nodes, and queries V4L2 dma-buf fds. |
| `src/driver/driver_frametint.cpp` | Device-less SteamVR driver loaded into `vrserver`. Verifies peer UID (`SO_PEERCRED`) and `/proc/<pid>/exe == <root>/bin/ftgrab` before duplicating V4L2 dma-buf fds via `pidfd_getfd`. |
| `src/ftgrab/ftgrab.c` | Requests dma-buf fds from the driver, maps them `PROT_READ`, auto-detects true row stride, separates alternating long/short exposures, checks for torn frames, and streams `FTG1` gray frames. |
| `src/overlay/compose.comp` | GLSL 450 Vulkan compute shader that reads compact uint8 `L` + half-res `(a, b)` from the staging buffer, performs accurate D65 `Lab -> sRGB` conversion, and writes mono or IPD-shifted stereo SBS directly into the overlay `VkImage`. |
| `src/overlay/ftoverlay.cpp` | OpenVR `VRApplication_Background` app. Manages Vulkan ping-pong textures, optional compute pipeline, HMD pose & eye-gaze streaming, SteamVR dashboard panel, controller toggle, and 4-second frame-delivery diagnostics. |
| `src/overlay/canvas.*`, `dash_ui.hpp` | Anti-aliased software rasterizer (Atkinson Hyperlegible TrueType text) for the SteamVR dashboard panel. |

### Python Package (`src/frametint/`)

| Module | Role |
|---|---|
| `config.py` | Immutable `Config` dataclass (parsed from env/CLI) and thread-safe `TuneState` for live `/set` tuning. |
| `geometry.py` | Calibration loader (`/persist/xrservice.json`), Kannala-Brandt fisheye rectify maps, shared `rotation_homography()`, and `PoseBuffer` with quaternion SO(3) SLERP + linear translation interpolation. |
| `ipc.py` | Binary framing (`FTG1`, `FTV2`, `FTS1`, `FTL1`, and 52-byte overlay records) plus `ProcessManager` for clean child termination on `SIGINT`/`SIGTERM`/Quit. |
| `models/base.py` | `ColorizerBackend` and `SegmenterBackend` abstract interfaces. |
| `models/onnx_colorizer.py` | Pluggable ONNX Runtime colorizer supporting `ddcolor`, `siggraph17`, and `rgb` adapters with tensor-shape auto-detection. |
| `models/remote_colorizer.py` | Optional LAN PC offload client (`pc/colorize_server.py`) with automatic 5-second backoff and seamless fallback. |
| `models/fastsam.py` | `FastSAMSegmenter` (320×256 YOLOv8-seg ONNX). |
| `color_ops.py` | Contrast stretching + thread-local CLAHE, guided filter/upsampling, watershed `Regions`, object-level `paint_things`, `tanh` chroma boost, and head-compensated `SteadyFilter`. |
| `memory.py` | 1024×512 equirectangular `ColorMemory`, `ColorFollower` (homography + DIS flow), `ThingTracker`, and `FoveaPlanner`. |
| `pipeline.py` | `FrameTintPipeline` and `LeftEyeWorker` orchestrating all pinned threads and shared-memory ring slots. |
| `web.py` | Status dashboard (`/`), JSON metrics (`/stats`), localhost-only live tuning (`/set`), and MJPEG stream (`/stream`). |

---

## Binary Protocols

### `ftgrab` stdout (`FTG1`)
Repeated frames: 24-byte little-endian header `("FTG1", uint32 w, uint32 h, uint32 seq, double ts_monotonic)` followed by `w * h` uint8 grayscale bytes.

### `ftoverlay` stdin (little-endian)
- **`FTV2`**: `"FTV2"`, `uint32 w`, `uint32 h`, `uint32 pinned`, `float[12]` (3×4 HMD matrix), then `w * h * 4` RGBA bytes inline.
- **`FTS1`**: `"FTS1"`, `uint32 w`, `uint32 h`, `uint32 pinned`, `float[12]`, `uint32 slot` — RGBA bytes live in slot `slot` of `FT_SHM` (`/dev/shm/frametint-view`, 3 slots, stride `w * h * 4`).
- **`FTL1`** (v2 GPU compose): `"FTL1"`, `uint32 out_w`, `uint32 out_h`, `uint32 pinned`, `float[12]`, `uint32 slot`, `uint32 ab_w`, `uint32 ab_h`, `uint32 shift_flags` (`low16 = eye_shift`, `bit16 = stereo`), `float vivid`, `float pad`. Inside `FT_SHM[slot]`:
  - `right_L`: `eye_w * eye_h` uint8 bytes at offset `0`
  - `right_ab`: `ab_w * ab_h * 2` uint8 bytes (`clip(round(ab + 128), 0, 255)`) at offset `eye_w * eye_h`
  - If `stereo == 1`: `left_L` and `left_ab` follow immediately in the same layout.

### `ftoverlay` stdout (fixed 52-byte records, atomic on Linux pipes)
- **`FTC1`** + `uint32 caps`: emitted once at startup (`bit 0` = Vulkan GPU Lab→sRGB compute shader active).
- **`FTP1`** + `float[12]`: 3×4 standing-universe HMD pose (~100 Hz).
- **`FTE1`** + `float[3]`: eye-tracked foveation direction `(valid, x/-z, y/-z)` relative to head (~100 Hz when `gaze` enabled).
- **`FTA1`**: emitted after each frame is submitted to SteamVR (releases the SHM slot).
- **`FTT1`** + `float on`: `1.0` = ON, `0.0` = OFF (pauses all worker threads).
- **`FTQ1`**: Quit pressed in dashboard (triggers `ProcessManager.terminate_all()`).
- **`FTD1`** + `float[5]`: 4-second delivery diagnostics `(max_gap_ms, p95_gap_ms, avg_submit_ms, bad_poses, fps)`.

---

## Camera & Coordinate Conventions

- Front cameras in `/persist/xrservice.json`: index `0` = `slam_right`, index `1` = `slam_left` (1056×1024 Kannala-Brandt fisheye, ~106 mm baseline, ~30 Hz usable long-exposure frames).
- Rectified pixel `(u, v)` maps to head-space ray `((u - cx) / f, -(v - cy) / f, -1)`, and world direction `R @ d`.
- Left-camera orientation is computed as `axes(cad[0]) @ axes(cameras[1].extrinsics)` because `cad[1]` is ~3.3° off on the Steam Frame.
- With `VROverlayFlags_SideBySide_Parallel`, `FT_TEXEL` must be `1.0` (SteamVR halves the panel aspect internally).
