"""Pluggable ONNX Runtime colorizer supporting DDColor, SIGGRAPH17/ECCV16, and RGB models."""

from __future__ import annotations

import os
import time

from ..color_ops import stretch_contrast
from .base import ColorResult, ColorizerBackend


def detect_model_kind(in_shape, out_shape, explicit: str = "auto") -> str:
    """Infer adapter kind from ONNX tensor shapes when explicit == 'auto'."""
    if explicit and explicit != "auto":
        return explicit
    in_c = in_shape[1] if len(in_shape) >= 2 and isinstance(in_shape[1], int) else 3
    out_c = out_shape[1] if len(out_shape) >= 2 and isinstance(out_shape[1], int) else 2
    if in_c == 1 and out_c == 2:
        return "siggraph17"
    if out_c == 3:
        return "rgb"
    return "ddcolor"


class OnnxColorizer(ColorizerBackend):
    """Runs an ONNX colorization model on CPU via ONNX Runtime.

    Supported adapters (auto-detected from tensor shapes or set via FT_MODEL_TYPE):
      - ddcolor:    in [1,3,S,S] float32 [0..1]   -> out [1,2,h,w] Lab a,b
      - siggraph17: in [1,1,S,S] float32 L [0..100] -> out [1,2,h,w] Lab a,b
      - rgb:        in [1,3,S,S] float32 [0..1]   -> out [1,3,h,w] RGB [0..1] (converted to Lab a,b)
    """

    def __init__(self, path: str, threads: int = 4, model_type: str = "auto") -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, threads)
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        inp = self._sess.get_inputs()[0]
        out = self._sess.get_outputs()[0]
        self._input_name = inp.name
        self._size = int(inp.shape[2]) if len(inp.shape) >= 3 and isinstance(inp.shape[2], int) else 256
        self.kind = detect_model_kind(inp.shape, out.shape, model_type)
        self.name = f"{os.path.basename(path)} ({self.kind}, {self._size}x{self._size})"
        print(f"model ready: {self.name}", flush=True)

    def colorize(self, gray_u8, *, apply_contrast: bool = True) -> ColorResult:
        import cv2
        import numpy as np

        s = self._size
        x_u8 = cv2.resize(gray_u8, (s, s), interpolation=cv2.INTER_AREA)
        if apply_contrast:
            x_u8 = stretch_contrast(x_u8, 1.0)
        x_01 = x_u8.astype(np.float32) / 255.0

        t0 = time.perf_counter()
        if self.kind == "siggraph17":
            # Convert sRGB gray to CIE L* (0..100)
            L = cv2.cvtColor(cv2.cvtColor(x_u8, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[:, :, 0]
            ab = self._sess.run(None, {self._input_name: L[None, None, :, :].astype(np.float32)})[0][0]
        elif self.kind == "rgb":
            rgb = self._sess.run(None, {self._input_name: np.repeat(x_01[None, None], 3, axis=1)})[0][0]
            # Handle both [0..1] and [0..255] RGB outputs gracefully
            if float(rgb.max()) > 2.0:
                rgb = rgb / 255.0
            rgb_hwc = np.clip(rgb.transpose(1, 2, 0), 0.0, 1.0).astype(np.float32)
            lab = cv2.cvtColor(rgb_hwc, cv2.COLOR_RGB2Lab)
            ab = np.ascontiguousarray(lab[:, :, 1:3].transpose(2, 0, 1))
        else:  # ddcolor
            ab = self._sess.run(None, {self._input_name: np.repeat(x_01[None, None], 3, axis=1)})[0][0]
        ms = (time.perf_counter() - t0) * 1000.0

        gray_small = x_01 if ab.shape[1:] == (s, s) else cv2.resize(x_01, (ab.shape[2], ab.shape[1]), interpolation=cv2.INTER_AREA)
        return ColorResult(ab=ab.astype(np.float32, copy=False), gray_small=gray_small, ms=ms, source="local")
