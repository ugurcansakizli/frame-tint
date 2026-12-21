"""MNN Vulkan GPU / ARM82 FP16 backends loaded via libftmnn.so (ctypes)."""

from __future__ import annotations

import ctypes
import os
import time

from ..color_ops import stretch_contrast
from .base import ColorResult, ColorizerBackend, SegmenterBackend

_lib_cache = None


def _load_ftmnn(root: str):
    global _lib_cache
    if _lib_cache is not None:
        return _lib_cache
    candidates = [
        os.path.join(root, "lib", "libftmnn.so"),
        os.path.join(root, "bin", "libftmnn.so"),
        "libftmnn.so",
    ]
    for path in candidates:
        if os.path.exists(path):
            # Preload libMNN_Vulkan.so if beside libftmnn.so so MNN registers Vulkan backend
            d = os.path.dirname(os.path.abspath(path))
            for dep in ("libMNN.so", "libMNN_Vulkan.so"):
                dp = os.path.join(d, dep)
                if os.path.exists(dp):
                    ctypes.CDLL(dp, mode=ctypes.RTLD_GLOBAL)
            lib = ctypes.CDLL(path)
            lib.ftmnn_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
            lib.ftmnn_open.restype = ctypes.c_void_p
            lib.ftmnn_input_shape.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            lib.ftmnn_input_shape.restype = ctypes.c_int
            lib.ftmnn_output_shape.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            lib.ftmnn_output_shape.restype = ctypes.c_int
            lib.ftmnn_run_1.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
            ]
            lib.ftmnn_run_1.restype = ctypes.c_int
            lib.ftmnn_run_2.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
            ]
            lib.ftmnn_run_2.restype = ctypes.c_int
            lib.ftmnn_close.argtypes = [ctypes.c_void_p]
            _lib_cache = lib
            return lib
    raise FileNotFoundError("libftmnn.so not found")


def _shape(lib, fn, handle, *args) -> tuple[int, ...]:
    buf = (ctypes.c_int * 8)()
    n = fn(handle, *args, buf, 8)
    return tuple(int(buf[i]) for i in range(n))


class MnnColorizer(ColorizerBackend):
    """Runs pure-CNN .mnn colorizers (ECCV16, SIGGRAPH17) on Turnip Vulkan GPU or MNN FP16 CPU."""

    def __init__(self, path: str, root: str, *, use_vulkan: bool = True, threads: int = 4) -> None:
        import numpy as np

        self._lib = _load_ftmnn(root)
        backend = ctypes.c_int(0)
        self._h = self._lib.ftmnn_open(path.encode("utf-8"), int(use_vulkan), threads, ctypes.byref(backend))
        if not self._h:
            raise RuntimeError(f"ftmnn_open failed for {path}")
        self.in_shape = _shape(self._lib, self._lib.ftmnn_input_shape, self._h)
        self.out_shape = _shape(self._lib, self._lib.ftmnn_output_shape, self._h, 0)
        self._size = self.in_shape[2] if len(self.in_shape) >= 3 else 256
        self._in_c = self.in_shape[1] if len(self.in_shape) >= 2 else 1
        self._out_buf = np.empty(self.out_shape, dtype=np.float32)
        dev = "Vulkan GPU" if backend.value == 7 else f"MNN CPU-{threads}t"
        self.name = f"{os.path.basename(path)} ({dev}, {self._size}x{self._size})"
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
        if self._in_c == 1:
            L = cv2.cvtColor(cv2.cvtColor(x_u8, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[:, :, 0]
            inp = np.ascontiguousarray(L[None, None, :, :], dtype=np.float32)
        else:
            inp = np.ascontiguousarray(np.repeat(x_01[None, None], 3, axis=1), dtype=np.float32)

        rc = self._lib.ftmnn_run_1(
            self._h,
            inp.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            inp.size,
            self._out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._out_buf.size,
        )
        if rc != 0:
            raise RuntimeError(f"ftmnn_run_1 failed ({rc})")
        ms = (time.perf_counter() - t0) * 1000.0
        ab = self._out_buf[0].copy()
        gray_small = x_01 if ab.shape[1:] == (s, s) else cv2.resize(x_01, (ab.shape[2], ab.shape[1]), interpolation=cv2.INTER_AREA)
        return ColorResult(ab=ab, gray_small=gray_small, ms=ms, source="mnn")

    def __del__(self):
        if getattr(self, "_h", None):
            self._lib.ftmnn_close(self._h)
            self._h = None


class MnnFastSAMSegmenter(SegmenterBackend):
    """Runs FastSAM-s (.mnn) on Turnip Vulkan GPU (~17.6 ms) or MNN FP16 CPU (~22 ms)."""

    W, H, PAD = 320, 240, 8

    def __init__(self, path: str, root: str, *, use_vulkan: bool = True, threads: int = 2, conf: float = 0.35, iou: float = 0.6) -> None:
        import numpy as np

        self._lib = _load_ftmnn(root)
        backend = ctypes.c_int(0)
        self._h = self._lib.ftmnn_open(path.encode("utf-8"), int(use_vulkan), threads, ctypes.byref(backend))
        if not self._h:
            raise RuntimeError(f"ftmnn_open failed for {path}")
        self._s0 = _shape(self._lib, self._lib.ftmnn_output_shape, self._h, 0)
        self._s1 = _shape(self._lib, self._lib.ftmnn_output_shape, self._h, 1)
        self._out0 = np.empty(self._s0, dtype=np.float32)
        self._out1 = np.empty(self._s1, dtype=np.float32)
        self._buf = np.ascontiguousarray(np.full((1, 3, self.H + 2 * self.PAD, self.W), 114.0 / 255.0, np.float32))
        self._conf = conf
        self._iou = iou
        dev = "Vulkan GPU" if backend.value == 7 else f"MNN CPU-{threads}t"
        self.name = f"{os.path.basename(path)} ({dev})"
        print(f"outline model ready: {self.name}", flush=True)

    def masks(self, gray_u8) -> list:
        import cv2
        import numpy as np

        g = cv2.resize(gray_u8, (self.W, self.H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        self._buf[0, :, self.PAD : self.PAD + self.H, :] = g
        rc = self._lib.ftmnn_run_2(
            self._h,
            self._buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._buf.size,
            self._out0.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._out0.size,
            self._out1.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._out1.size,
        )
        if rc != 0:
            raise RuntimeError(f"ftmnn_run_2 failed ({rc})")

        # Identify which output is detections (3D: [1, 37, N]) vs prototypes (4D: [1, 32, H, W])
        det, proto = (self._out0, self._out1) if self._out0.ndim == 3 else (self._out1, self._out0)
        det = det[0].T
        det = det[det[:, 4] > self._conf]
        if len(det) == 0:
            return []
        boxes = np.stack([det[:, 0] - det[:, 2] / 2, det[:, 1] - det[:, 3] / 2, det[:, 2], det[:, 3]], 1)
        idx = np.array(cv2.dnn.NMSBoxes(boxes.tolist(), det[:, 4].tolist(), self._conf, self._iou)).reshape(-1)[:100]
        p = proto[0]
        logits = (det[idx, 5:] @ p.reshape(32, -1)).reshape(-1, p.shape[1], p.shape[2])
        m = 1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))
        out = []
        pad_q = self.PAD // 4
        h_q = self.H // 4
        for k, i in enumerate(idx):
            x0, y0, w, h = boxes[i] / 4.0
            mk = np.zeros(m.shape[1:], bool)
            ys, ye = int(max(y0, 0)), int(np.ceil(y0 + h))
            xs, xe = int(max(x0, 0)), int(np.ceil(x0 + w))
            mk[ys:ye, xs:xe] = m[k, ys:ye, xs:xe] > 0.5
            out.append(mk[pad_q : pad_q + h_q])
        return out

    def label_map(self, gray_u8, out_w: int, out_h: int, min_area: int = 40):
        import cv2
        import numpy as np

        raw_masks = self.masks(gray_u8)
        lab = np.zeros((out_h, out_w), np.int32)
        resized = [cv2.resize(m.astype(np.float32), (out_w, out_h), interpolation=cv2.INTER_LINEAR) > 0.5 for m in raw_masks]
        areas = [int(m.sum()) for m in resized]
        for n, i in enumerate(sorted(range(len(resized)), key=lambda j: -areas[j])):
            if areas[i] >= min_area:
                lab[resized[i]] = n + 1
        return lab, len(raw_masks)

    def __del__(self):
        if getattr(self, "_h", None):
            self._lib.ftmnn_close(self._h)
            self._h = None
