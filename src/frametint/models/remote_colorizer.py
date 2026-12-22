"""Optional PC GPU offload colorizer client (talks to pc/colorize_server.py)."""

from __future__ import annotations

import http.client
import struct
import threading
import time

from .base import ColorResult, ColorizerBackend


class RemoteColorizer(ColorizerBackend):
    """Sends 512x512 grayscale JPEGs to a LAN PC running large DDColor on CUDA.

    Returns None whenever the PC is not known to answer, and the pipeline then uses the headset model. Finding out
    whether the PC is back happens on a thread of its own, so a PC that is off costs the picture nothing.

    addr may list several addresses of the same PC (Wi-Fi, cable, the headset's own hotspot), separated by commas: the
    first that answers is used. Until one has answered they only ever get a blank picture.
    """

    def __init__(self, addr: str, timeout: float = 0.8, retry_every: float = 5.0) -> None:
        self._addresses = []
        for one in filter(None, (a.strip() for a in addr.split(","))):
            host, _, port = one.rpartition(":")
            self._addresses.append((host or one, int(port) if host and port else 8765))
        self.host, self.port = self._addresses[0]
        self.name = f"remote({addr})"
        self._timeout = timeout
        self._retry_every = retry_every
        self._conn: http.client.HTTPConnection | None = None
        self._up = False
        self._probing = False
        self._said = False
        self._lock = threading.Lock()
        self.status_text = "connecting..."

    def _ask(self, conn: http.client.HTTPConnection, gray_u8, apply_contrast: bool):
        import cv2
        import numpy as np

        resized = cv2.resize(gray_u8, (512, 512), interpolation=cv2.INTER_AREA)
        jpg = cv2.imencode(".jpg", resized, [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
        headers = {"Content-Type": "image/jpeg", "X-Contrast": "1" if apply_contrast else "0"}
        conn.request("POST", "/color", body=jpg.tobytes(), headers=headers)
        resp = conn.getresponse()
        data = resp.read()
        if resp.status != 200 or data[:4] != b"FTC1":
            raise OSError(f"unexpected answer ({resp.status})")
        n, pc_ms = struct.unpack("<Hf", data[4:10])
        return np.frombuffer(data[10 : 10 + 2 * n * n], np.int8).reshape(2, n, n).astype(np.float32), pc_ms

    def colorize(self, gray_u8, *, apply_contrast: bool = True) -> ColorResult | None:
        import cv2
        import numpy as np

        if not self._up:
            self._start_probe()
            return None
        try:
            if self._conn is None:
                self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self._timeout)
            t0 = time.perf_counter()
            ab, pc_ms = self._ask(self._conn, gray_u8, apply_contrast)
            rtt_ms = (time.perf_counter() - t0) * 1000.0
        except Exception as exc:
            self._up = False
            self._close()
            self._report(exc)
            self._start_probe()
            return None
        self.status_text = f"PC: {rtt_ms:.0f} ms round trip ({pc_ms:.0f} ms on PC)"
        n = ab.shape[1]
        gray_small = cv2.resize(gray_u8, (n, n), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        return ColorResult(ab=ab, gray_small=gray_small, ms=rtt_ms, source="remote")

    def _close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _report(self, exc: Exception) -> None:
        self.status_text = "headset model (PC not reachable)"
        if not self._said:
            self._said = True
            where = " or ".join(f"{h}:{p}" for h, p in self._addresses)
            print(
                f"PC colorizer at {where} not reachable ({type(exc).__name__}: {exc}); "
                f"using headset model, looking again every {self._retry_every:.0f} s",
                flush=True,
            )

    def _start_probe(self) -> None:
        with self._lock:
            if self._probing:
                return
            self._probing = True
        threading.Thread(target=self._probe_loop, daemon=True, name="pc_probe").start()

    def _probe_loop(self) -> None:
        import numpy as np

        blank = np.full((64, 64), 100, np.uint8)
        found = None
        while found is None:
            for host, port in self._addresses:
                conn = http.client.HTTPConnection(host, port, timeout=3.0)
                try:
                    self._ask(conn, blank, False)
                    found = (host, port)
                    break
                except Exception as exc:
                    error = exc
                finally:
                    conn.close()
            if found is None:
                self._report(error)
                time.sleep(self._retry_every)
        self.host, self.port = found
        print(f"colors now come from the PC at {self.host}:{self.port}", flush=True)
        self._said = False
        with self._lock:
            self._probing = False
            self._up = True
