"""Binary IPC protocols for ftgrab / ftoverlay and clean child process management."""

from __future__ import annotations

import os
import signal
import struct
import subprocess
import threading
from dataclasses import dataclass

# ftgrab -> Python: 24-byte header + w*h uint8 gray pixels
FTG1_MAGIC = b"FTG1"
FTG1_STRUCT = struct.Struct("<4sIIId")

# Python -> ftoverlay:
#   FTV2: RGBA bytes inline in pipe
#   FTS1: RGBA in shared memory slot
#   FTL1: Lab-in-SHM for Vulkan GPU composition (gray L + half-res Lab ab)
FTV2_MAGIC = b"FTV2"
FTS1_MAGIC = b"FTS1"
FTL1_MAGIC = b"FTL1"
FTV2_HDR = struct.Struct("<4sIII12f")
FTS1_HDR = struct.Struct("<4sIII12fI")
FTL1_HDR = struct.Struct("<4sIII12fIIIIff")

# ftoverlay -> Python: fixed 52-byte records
OVERLAY_REC_SIZE = 52
FTP1_MAGIC = b"FTP1"  # 12 floats: 3x4 HMD pose
FTE1_MAGIC = b"FTE1"  # 3 floats: valid, gx, gy
FTA1_MAGIC = b"FTA1"  # frame handed to SteamVR
FTT1_MAGIC = b"FTT1"  # 1 float: 1=on, 0=off
FTQ1_MAGIC = b"FTQ1"  # quit requested from dashboard
FTC1_MAGIC = b"FTC1"  # uint32 flags (bit 0 = gpu_compose available)
FTD1_MAGIC = b"FTD1"  # delivery diagnostics: 5 floats (max_gap_ms, p95_gap_ms, submit_ms, bad_poses, fps)
FTU1_MAGIC = b"FTU1"  # dashboard UI tune command: uint32 action, float value

CAP_GPU_COMPOSE = 1


def pack_ftv2(width: int, height: int, pinned: bool, pose12: bytes, rgba_bytes: bytes) -> bytes:
    return struct.pack("<4sIII", FTV2_MAGIC, width, height, int(pinned)) + pose12 + rgba_bytes


def pack_fts1(width: int, height: int, pinned: bool, pose12: bytes, slot: int) -> bytes:
    return struct.pack("<4sIII", FTS1_MAGIC, width, height, int(pinned)) + pose12 + struct.pack("<I", slot)


def pack_ftl1(
    width: int,
    height: int,
    pinned: bool,
    pose12: bytes,
    slot: int,
    ab_width: int,
    ab_height: int,
    eye_shift: int,
    stereo: bool,
    vivid: float = 1.0,
) -> bytes:
    """Pack header for GPU-composed Lab->RGB (+ optional SBS) frame in shared memory."""
    flags = 1 if stereo else 0
    return (
        struct.pack("<4sIII", FTL1_MAGIC, width, height, int(pinned))
        + pose12
        + struct.pack("<IIIIff", slot, ab_width, ab_height, (eye_shift & 0xFFFF) | (flags << 16), vivid, 0.0)
    )


def unpack_ftg1_header(data: bytes) -> tuple[int, int, int, float] | None:
    if len(data) != FTG1_STRUCT.size:
        return None
    magic, w, h, seq, ts = FTG1_STRUCT.unpack(data)
    if magic != FTG1_MAGIC or w == 0 or h == 0 or w * h > 4096 * 4096:
        return None
    return w, h, seq, ts


@dataclass
class OverlayRecord:
    kind: str
    pose: tuple[float, ...] | None = None
    gaze: tuple[bool, float, float] | None = None
    on: bool | None = None
    caps: int = 0
    diag: dict[str, float] | None = None
    tune: tuple[int, float] | None = None


def parse_overlay_record(rec: bytes) -> OverlayRecord | None:
    if len(rec) != OVERLAY_REC_SIZE:
        return None
    magic = rec[:4]
    if magic == FTP1_MAGIC:
        return OverlayRecord("pose", pose=struct.unpack_from("<12f", rec, 4))
    if magic == FTE1_MAGIC:
        ok, gx, gy = struct.unpack_from("<3f", rec, 4)
        return OverlayRecord("gaze", gaze=(ok > 0.5, gx, gy))
    if magic == FTA1_MAGIC:
        return OverlayRecord("ack")
    if magic == FTT1_MAGIC:
        val = struct.unpack_from("<f", rec, 4)[0]
        return OverlayRecord("toggle", on=(val != 0.0))
    if magic == FTQ1_MAGIC:
        return OverlayRecord("quit")
    if magic == FTC1_MAGIC:
        caps = struct.unpack_from("<I", rec, 4)[0]
        return OverlayRecord("caps", caps=caps)
    if magic == FTU1_MAGIC:
        action, val = struct.unpack_from("<If", rec, 4)
        return OverlayRecord("tune", tune=(action, val))
    if magic == FTD1_MAGIC:
        max_gap, p95_gap, submit_ms, bad_poses, fps = struct.unpack_from("<5f", rec, 4)
        return OverlayRecord(
            "diag",
            diag={
                "max_gap_ms": round(max_gap, 1),
                "p95_gap_ms": round(p95_gap, 1),
                "submit_ms": round(submit_ms, 2),
                "bad_poses": int(bad_poses),
                "fps": round(fps, 1),
            },
        )
    return None


class ProcessManager:
    """Tracks all spawned helper processes (ftgrab, ftoverlay) and terminates them cleanly."""

    def __init__(self) -> None:
        self._procs: list[subprocess.Popen] = []
        self._lock = threading.Lock()
        self.stop_event = threading.Event()

    def register(self, proc: subprocess.Popen) -> subprocess.Popen:
        with self._lock:
            self._procs.append(proc)
        return proc

    def terminate_all(self, timeout: float = 1.5) -> None:
        self.stop_event.set()
        with self._lock:
            procs = list(self._procs)
            self._procs.clear()
        for p in procs:
            try:
                if p.poll() is None:
                    p.terminate()
            except OSError:
                pass
        for p in procs:
            try:
                p.wait(timeout=timeout)
            except Exception:
                try:
                    p.kill()
                except OSError:
                    pass

    def install_signal_handlers(self) -> None:
        def _handler(signum, _frame):
            print(f"received signal {signum}: shutting down cleanly", flush=True)
            self.terminate_all()
            os._exit(0)

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                signal.signal(sig, _handler)
            except (ValueError, OSError):
                pass
