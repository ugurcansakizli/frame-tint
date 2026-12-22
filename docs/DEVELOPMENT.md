# Development Guide (Frame Tint v2)

## Building on the Steam Frame

```bash
bash scripts/build.sh          # builds build/driver_frametint.so, build/ftgrab, build/ftoverlay
bash install.sh                # builds, installs into ~/.local/share/frametint, registers driver
```

### Vulkan GPU Compose Shader (`compose.comp`)
The compiled shader is checked in as `src/overlay/compose_spv.hpp`, so building needs no shader compiler. If
`glslangValidator` or `glslc` is installed, `scripts/build.sh` refreshes that file: commit it together with `compose.comp`.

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

No headset, SteamVR, or GPU is required. `test_images.py` (picture, memory, timing, process, and pipeline code) needs NumPy and OpenCV and is skipped without them; the rest uses only the standard library:

```bash
python3 -m unittest discover -s tests -v
```

You can also run the full Python pipeline off-headset with recorded frames via `--stdin`, `FT_OVERLAY=0`, `FT_GRAB=...`, and `FT_OVERLAY_CMD=...`.

---

## Diagnostics & Profiling

- **Web status page (or `curl 127.0.0.1:8000/stats` on the headset):** Reports camera FPS, color answer FPS/ms, memory fill %, FastSAM count/ms, per-stage composer timings (`straighten`, `follow`, `memory`, `edges`, `steady`, `picture`, `panel`, `left wait`, `left eye`), head-pose FPS/age, and `ftoverlay` delivery diagnostics (`p95_gap_ms`, `max_gap_ms`, `submit_ms`, `swap_ms`, `bad_poses`).
- **Live tuning (on the headset; other devices need the key):**
  ```bash
  curl "http://127.0.0.1:8000/set?vivid=1.6&steady=0.25&balance=0.5&fovea=1"
  ```

---

## Measured Baseline (Steam Frame, Snapdragon 8 Gen 3)

- Tracking cameras: ~30 usable long-exposure fps (left/right exposed within ~0.6 ms).
- DDColor-Tiny INT8 (256×256, 4 fast cores): ~200–240 ms (~3.5–4 answers/s).
- FastSAM-s: ~340 ms (1 fast core) / ~550 ms (2 slow cores).
- Display pipeline (CPU compose): ~24–28 fps at 640–960 wide.

Not measured on a headset yet: snapping once per answer, `FTR1`, and the resting models. On a 2-core PC with a fake camera and
panel they cut display work per picture from 27 to 12 ms in stereo, and color answers in a still room from 4.3 to about 1 per second.

---

## Known Dead Ends (Avoid Retrying Without a New Angle)

- **ncnn + Vulkan on Steam Frame:** Crashed; **NPU access** is closed (reserved for eye tracking).
- **See-through color tint (`FT_TINT`):** Does not align with the headset's native monochrome passthrough (removed in v2).
- **`SetOverlayRaw` for main view:** Flickers; always use Vulkan `SetOverlayTexture`.
- **Small L1/L2 distilled student models (9.6k COCO images):** Collapse toward sepia; requires a much larger dataset + perceptual/adversarial/classification loss.

---

## Next Ideas

1. **Position-aware color memory:** Current 360° map is direction-only (parallax causes drift when walking). A coarse depth or multi-view voxel/surfel cache would improve stability while moving around a room.
2. **Gaze-prompted EdgeSAM:** Combine `FT_FOVEA=1` gaze coordinates with EdgeSAM (pure CNN; non-commercial license) to segment the exact object you're looking at in <50 ms.
3. **Two panels taking turns:** if `swap_ms` turns out to matter, prepare the next picture and place on a hidden second overlay, then switch which one is visible.
