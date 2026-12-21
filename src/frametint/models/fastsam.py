"""FastSAM-s ONNX outline segmenter implementing SegmenterBackend."""

from __future__ import annotations

import os

from .base import SegmenterBackend


class FastSAMSegmenter(SegmenterBackend):
    """Single-shot prompt-free segmentation using FastSAM-s (YOLOv8-seg ONNX)."""

    W, H, PAD = 320, 240, 8

    def __init__(self, path: str, threads: int = 2, conf: float = 0.25, iou: float = 0.7) -> None:
        import numpy as np
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, threads)
        so.log_severity_level = 3
        self._sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self._conf = conf
        self._iou = iou
        self._buf = np.full((1, 3, self.H + 2 * self.PAD, self.W), 114.0 / 255.0, np.float32)
        self.name = os.path.basename(path)

    def masks(self, gray_u8) -> list:
        import cv2
        import numpy as np

        g = cv2.resize(gray_u8, (self.W, self.H), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        self._buf[0, :, self.PAD : self.PAD + self.H, :] = g
        det, proto = self._sess.run(None, {"images": self._buf})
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
