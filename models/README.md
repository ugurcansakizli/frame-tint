# Models Guide (Frame Tint v2)

Both default models are included in `models/` (~108 MB total) and copied by `install.sh` to `~/.local/share/frametint/models/`. You can drop any compatible `.onnx` file into that folder and select it with `FT_MODEL=<filename>` (or hot-swap while running via `curl "http://127.0.0.1:8000/set?model=<filename>"`).

## Included Models (SHA-256)

```text
d79f8d3bd22ebbac5a7e29d9a5b864eaeb70103007f22cda6a8b8e08dea75c5e  ddcolor-fast2-8bit-256.onnx
760992e0111916c5ce99e5757295cd16e5082f9e4abf301cc03e62a16f067d59  fastsam-s.onnx
```

---

## Pluggable Colorizer Backends (`FT_MODEL_TYPE`)

In v2, `src/frametint/models/onnx_colorizer.py` supports three ONNX I/O conventions. With `FT_MODEL_TYPE=auto` (default), Frame Tint inspects the model's input and output tensor shapes automatically:

| `FT_MODEL_TYPE` | Input Tensor | Output Tensor | Compatible Models |
|---|---|---|---|
| `ddcolor` | `[1, 3, S, S]` float32 (`0..1` gray repeated 3×) | `[1, 2, h, w]` float32 CIE Lab `(a, b)` | `ddcolor-fast2-8bit-256.onnx`, `ddcolor-paper-tiny-int8.onnx`, `ddcolor-tiny-fp16.onnx` |
| `siggraph17` | `[1, 1, S, S]` float32 CIE Lab `L*` (`0..100`) | `[1, 2, h, w]` float32 CIE Lab `(a, b)` | Zhang et al. SIGGRAPH 17 / ECCV 16 ONNX exports |
| `rgb` | `[1, 3, S, S]` float32 (`0..1` gray repeated 3×) | `[1, 3, h, w]` float32 RGB (`0..1` or `0..255`) | DeOldify (ResNet-34/10), custom MobileNet U-Nets (auto-converted to Lab `a,b`) |

Brightness (`L`) is **never** taken from any colorization model—it always comes from the live full-resolution camera frame.

---

## Colorization Model Comparison & Recommendations

| Model | Architecture | On-Headset CPU Speed (4 fast cores) | Visual Quality | License | Best Use Case |
|---|---|---|---|---|---|
| **DDColor-Tiny INT8 (256×256)** *(shipped default)* | ConvNeXt-tiny + dual decoder (transformer queries) | ~200–240 ms (~3.5–4 fps) | High semantic accuracy, vibrant, low color bleeding | Apache-2.0 | **Best overall on-headset balance** when paired with Frame Tint's 360° color memory + optical flow |
| **DDColor-Tiny INT8 (512×512)** (e.g. `ddcolor-paper-tiny-int8.onnx`) | Same, higher spatial resolution | ~450–700 ms (~1.5–2 fps) | Sharper fine objects | Apache-2.0 | Better for static rooms; slower on moving hands (prefer `FT_FOVEA=1` at 256 instead) |
| **SIGGRAPH 17 / ECCV 16 (ONNX)** | Pure CNN (U-Net-like, no attention) | ~40–90 ms (~10–20 fps) | Muted/pastel tones, more edge bleeding (helped by `FT_SNAP=1` + `FT_VIVID`) | BSD-2-Clause | **Best for low heat / high update rate** on CPU when responsiveness beats realism |
| **DeOldify / MobileNetV2 U-Net** | Lightweight CNN encoder-decoder | ~30–80 ms | Artistic / variable; small custom students tend to collapse toward sepia without large datasets & perceptual loss | MIT / custom | Experimental; requires careful training loss (Lab classification or GAN/perceptual loss, not plain L1/L2) |
| **DDColor Large (`ddcolor_modelscope`) via `FT_REMOTE`** | ConvNeXt-Large + dual decoder (512×512 FP16 CUDA) | ~120 ms round-trip (~7.8 fps on RTX 4060) | **Best realism**, coolest headset | Apache-2.0 | **Best quality** when a CUDA PC is on the same Wi-Fi/hotspot (see `pc/README.md`) |

### Exporting Alternative Models to ONNX

- **DDColor-Tiny:** Export `ddcolor_paper_tiny` at `256×256` with `torch.onnx.export(..., opset_version=17)`, simplify with `onnxsim`, and apply dynamic/weight-only INT8 quantization (`onnxruntime.quantization.quantize_dynamic`) targeting `Conv`/`MatMul`.
- **SIGGRAPH 17:** Export from [richzhang/colorization](https://github.com/richzhang/colorization) (`siggraph17(pretrained=True)`), taking `[1, 1, 256, 256]` Lab `L` (`0..100`) and returning `[1, 2, 256, 256]` Lab `ab`. Drop the `.onnx` file in `models/` and Frame Tint will auto-detect `siggraph17`.

---

## Outline / Segmentation Models (`FT_THINGS_MODEL`)

Frame Tint uses an optional segmentation pass (`FT_THINGS=1`) so each object gets a consistent color instead of blotches.

| Model | Architecture | Paradigm | CPU Behavior | License | Notes |
|---|---|---|---|---|---|
| **FastSAM-s** *(shipped default)* | YOLOv8-seg CNN (11.8M params) | **Single-shot prompt-free** (segments whole frame in 1 pass) | ~340 ms (1 fast core) / ~550 ms (2 slow cores) | Check `THIRD_PARTY_NOTICES.md` (Ultralytics AGPL-3.0 / FastSAM Apache-2.0) | **Best fit for Frame Tint's full-frame outline pass** |
| **EdgeSAM** | Pure CNN / RepViT (9.6M params) | Prompt-based (point/box) | Outlining everything (up to 20 points, 384 px): about 3.5× the time of FastSAM-s on a PC (190 vs 54 ms), with the same color accuracy on 5 photos and their mirror images (error 20.5 vs 20.3); a single point: about the same time | **S-Lab License 1.0: non-commercial only** | Supported: make the files with `tools/export_edgesam.py`, then `FT_THINGS_MODEL=edgesam-encoder.onnx`. Not included because of its license |
| **MobileSAM** | TinyViT (9.7M params) | Prompt-based (point/box) | Slower than EdgeSAM on CPU due to ViT attention | Apache-2.0 | Standard SAM compatibility |

If you want a cooler headset or want to avoid FastSAM's licensing ambiguity, set `FT_THINGS=0` in `frametint.conf`—Frame Tint will still snap colors cleanly to image edges using its fast CPU watershed + guided filter pass.
