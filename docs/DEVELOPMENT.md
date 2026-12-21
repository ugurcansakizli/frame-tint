# Development Guide (Frame Tint v2)

## Building on the Steam Frame

```bash
bash scripts/build.sh          # builds build/driver_frametint.so, build/ftgrab, build/ftoverlay
bash install.sh                # builds, installs into ~/.local/share/frametint, registers driver
```

### Vulkan GPU Compose Shader (`compose.comp`)
`scripts/build.sh` automatically checks for `glslc` or `glslangValidator`.
- If found, it compiles `src/overlay/compose.comp` → `build/compose.spv` → `build/compose_spv.hpp` and compiles `ftoverlay` with `-DFT_HAS_VULKAN_COMPOSE`.
- If neither tool is installed, `ftoverlay` builds cleanly without the compute shader and uses the CPU Lab→RGB + Vulkan staging upload path (`FTS1`).

### Fast Iteration Loop
- **Python changes (`src/frametint/`):**
  ```bash
  cp -rf src/frametint ~/.local/share/frametint/lib/
  ```
- **C/C++ changes (`ftgrab`, `ftoverlay`):**
  ```bash
  bash scripts/build.sh && install -m 755 build/ftgrab build/ftoverlay ~/.local/share/frametint/bin/
  ```
- **Driver changes (`driver_frametint.cpp`):** Reinstall and restart `steamvr.service`.

Run interactively in a terminal (stop the launcher first with `~/.local/bin/frametint-stop`):

```bash
set -a && . ~/.config/frametint/frametint.conf && set +a
PYTHONPATH=~/.local/share/frametint/lib ~/.local/share/frametint/venv/bin/python -m frametint
```

---

## Running Offline Unit Tests (PC or Headset)

No headset, SteamVR, or GPU is required for the core unit tests (config parsing, SLERP pose interpolation, `PoseBuffer`, binary IPC protocols, and model auto-detection):

```bash
python3 -m unittest discover -s tests -v
```

You can also run the full Python pipeline off-headset with recorded frames via `--stdin`, `FT_OVERLAY=0`, `FT_GRAB=...`, and `FT_OVERLAY_CMD=...`.

---

## Diagnostics & Profiling

- **Web status page (`http://<headset-ip>:8000` or `/stats`):** Reports camera FPS, color answer FPS/ms, memory fill %, FastSAM count/ms, per-stage composer timings (`straighten`, `follow`, `memory`, `edges`, `vivid`, `steady`, `upsize`, `picture`, `panel`, `left eye`), head-pose FPS/age, and `ftoverlay` delivery diagnostics (`p95_gap_ms`, `max_gap_ms`, `submit_ms`, `bad_poses`).
- **Live tuning (headset localhost only):**
  ```bash
  curl "http://127.0.0.1:8000/set?vivid=1.6&steady=0.25&balance=0.5&fovea=1"
  ```

---

## Measured Baseline (Steam Frame, Snapdragon 8 Gen 3)

- Tracking cameras: ~30 usable long-exposure fps (left/right exposed within ~0.6 ms).
- DDColor-Tiny INT8 (256×256, 4 fast cores): ~200–240 ms (~3.5–4 answers/s).
- FastSAM-s: ~340 ms (1 fast core) / ~550 ms (2 slow cores).
- Display pipeline (CPU compose): ~24–28 fps at 640–960 wide; GPU compose (`FTL1`) eliminates CPU Lab→RGB, upscaling, and SBS copy overhead.

---

## Known Dead Ends (Avoid Retrying Without a New Angle)

- **ncnn + Vulkan on Steam Frame:** Crashed; **NPU access** is closed (reserved for eye tracking).
- **See-through color tint (`FT_TINT`):** Does not align with the headset's native monochrome passthrough (removed in v2).
- **`SetOverlayRaw` for main view:** Flickers; always use Vulkan `SetOverlayTexture`.
- **Small L1/L2 distilled student models (9.6k COCO images):** Collapse toward sepia; requires a much larger dataset + perceptual/adversarial/classification loss.

---

## Next Ideas

1. **Position-aware color memory:** Current 360° map is direction-only (parallax causes drift when walking). A coarse depth or multi-view voxel/surfel cache would improve stability while moving around a room.
2. **Gaze-prompted EdgeSAM:** Combine `FT_FOVEA=1` gaze coordinates with EdgeSAM (Apache-2.0, pure CNN) to segment the exact object you're looking at in <50 ms.
3. **Async double-buffered Vulkan fences in `ftoverlay`:** Replace per-frame `vkWaitForFences` with per-slot fences so frame N+1 can prepare while frame N's transfer/compute finishes.
