"""Optional PC GPU offload colorizer client (talks to pc/colorize_server.py)."""

from __future__ import annotations

import http.client
import struct
import time

from .base import ColorResult, ColorizerBackend


class RemoteColorizer(ColorizerBackend):
    """Sends 512x512 grayscale JPEGs to a LAN PC running large DDColor on CUDA.

    Automatically backs off for 5 seconds on failure so the pipeline seamlessly falls back
    to the on-headset model.
    """

    def __init__(self, addr: str, timeout: float = 1.5, retry_backoff: float = 5.0) -> None:
        host, _, port = addr.rpartition(":")
        self.host = host or addr
        self.port = int(port or 8765)
        self.name = f"remote({self.host}:{self.port})"
        self._timeout = timeout
        self._retry_backoff = retry_backoff
        self._conn: http.client.HTTPConnection | None = None
        self._retry_at = 0.0
        self._ok = False
        self._said = False
        self.status_text = "connecting..."

    def colorize(self, gray_u8, *, apply_contrast: bool = True) -> ColorResult | None:
        import cv2
        import numpy as np

        if time.time() < self._retry_at:
            return None
        try:
            resized = cv2.resize(gray_u8, (512, 512), interpolation=cv2.INTER_AREA)
            ok, jpg = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                return None
            if self._conn is None:
                self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self._timeout)
            t0 = time.perf_counter()
            self._conn.request("POST", "/color", body=jpg.tobytes(), headers={"Content-Type": "image/jpeg"})
            resp = self._conn.getresponse()
            data = resp.read()
            if resp.status != 200 or data[:4] != b"FTC1":
                raise OSError(f"unexpected answer ({resp.status})")
            n, pc_ms = struct.unpack("<Hf", data[4:10])
            ab = np.frombuffer(data[10 : 10 + 2 * n * n], np.int8).reshape(2, n, n).astype(np.float32)
            rtt_ms = (time.perf_counter() - t0) * 1000.0
            self.status_text = f"PC: {rtt_ms:.0f} ms round trip ({pc_ms:.0f} ms on PC)"
            if not self._ok:
                print(f"colors now come from the PC at {self.host}:{self.port}", flush=True)
                self._ok = True
            gray_small = cv2.resize(gray_u8, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            return ColorResult(ab=ab, gray_small=gray_small, ms=rtt_ms, source="remote")
        except Exception as exc:
            if self._ok or not self._said:
                print(
                    f"PC colorizer at {self.host}:{self.port} not reachable ({type(exc).__name__}: {exc}); "
                    f"using headset model, retrying every {self._retry_backoff:.0f} s",
                    flush=True,
                )
            self._ok = False
            self._said = True
            self._retry_at = time.time() + self._retry_backoff
            self.status_text = "headset model (PC not reachable)"
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
            return None
