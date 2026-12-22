"""EdgeSAM outline segmenter (two ONNX files made by tools/export_edgesam.py). Weights: S-Lab License, non-commercial."""

from __future__ import annotations

import os

from .base import SegmenterBackend
from .fastsam import paint_labels


class EdgeSamSegmenter(SegmenterBackend):
    """Outlines everything in view by asking EdgeSAM what lies at a few points.

    EdgeSAM answers one question at a time ("which object is at this point?") and every point costs time, so it first asks
    on a coarse grid and then only in the middle of the largest areas that are still unexplained.
    """

    GRID = (4, 3)
    EXTRA = 8  # further points in unexplained areas
    MIN_STABLE = 0.85  # how little a mask may change when its threshold does
    MIN_QUALITY = 0.6  # the model's own estimate
    SAME = 0.8  # overlap (IoU) from which two masks are the same object

    def __init__(self, encoder_path: str, threads: int = 2) -> None:
        import numpy as np
        import onnxruntime as ort

        decoder_path = encoder_path.replace("-encoder", "-decoder")
        if decoder_path == encoder_path or not os.path.exists(decoder_path):
            raise FileNotFoundError(f"EdgeSAM needs both files, *-encoder.onnx and *-decoder.onnx (looked for {decoder_path})")
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, threads)
        so.log_severity_level = 3
        self._enc, self._dec = (ort.InferenceSession(p, so, providers=["CPUExecutionProvider"]) for p in (encoder_path, decoder_path))
        self._h, self._w = self._enc.get_inputs()[0].shape[2:]
        gx, gy = self.GRID
        x, y = np.meshgrid((np.arange(gx) + 0.5) / gx, (np.arange(gy) + 0.5) / gy)
        self._grid = np.stack([x, y], -1).reshape(-1, 2).astype(np.float32)
        self.name = os.path.basename(encoder_path)

    def _ask(self, features, points) -> list[tuple[float, object]]:
        """(score, boolean mask) of the best answer for each point that has a trustworthy one."""
        import numpy as np

        logits, quality = self._dec.run(None, {"features": features, "points": points})
        sure, maybe = (logits > 1.0).sum((2, 3)), (logits > -1.0).sum((2, 3))
        stable = sure / np.maximum(maybe, 1)
        score = np.where((stable >= self.MIN_STABLE) & (quality >= self.MIN_QUALITY) & (sure > 0), stable + quality, 0.0)
        best = score.argmax(1)
        return [(float(score[i, k]), logits[i, k] > 0.0) for i, k in enumerate(best) if score[i, k] > 0.0]

    def _unexplained(self, covered, n: int):
        """Centers of the n roomiest areas that no mask covers."""
        import cv2
        import numpy as np

        h, w = covered.shape
        room = cv2.distanceTransform(np.pad(~covered, 1).astype(np.uint8), cv2.DIST_L2, 3)[1:-1, 1:-1]
        out = []
        for _ in range(n):
            _, r, _, (x, y) = cv2.minMaxLoc(room)
            if r < 3.0:
                break
            out.append(((x + 0.5) / w, (y + 0.5) / h))
            cv2.circle(room, (x, y), int(max(r, 6.0) * 1.5), 0.0, -1)
        return np.array(out, np.float32).reshape(-1, 2)

    def masks(self, gray_u8) -> list:
        import cv2
        import numpy as np

        g = cv2.resize(gray_u8, (self._w, self._h), interpolation=cv2.INTER_AREA if gray_u8.shape[1] > self._w else cv2.INTER_LINEAR)
        features = self._enc.run(None, {"gray": g[None, None].astype(np.float32) / 255.0})[0]
        found = self._ask(features, self._grid)
        covered = np.zeros((self._h // 4, self._w // 4), bool)
        for _, m in found:
            covered |= m
        points = self._unexplained(covered, self.EXTRA)
        if len(points):
            found += self._ask(features, points)
        kept: list = []
        for _, m in sorted(found, key=lambda x: -x[0]):
            if all((m & k).sum() < self.SAME * (m | k).sum() for k in kept):
                kept.append(m)
        return kept

    def label_map(self, gray_u8, out_w: int, out_h: int):
        masks = self.masks(gray_u8)
        return paint_labels(masks, out_w, out_h), len(masks)
