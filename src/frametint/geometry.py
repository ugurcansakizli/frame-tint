"""Camera calibration, rectification maps, homographies, and SLERP pose interpolation."""

from __future__ import annotations

import collections
import json
import math
import os
import statistics
import threading
from typing import Any, Sequence


def focal_length(width: int, view_deg: float) -> float:
    return width / 2.0 / math.tan(math.radians(view_deg / 2.0))


def load_calibration(extra_paths: Sequence[str] = ()) -> dict[str, Any]:
    paths = ("/persist/xrservice.json", *extra_paths)
    for path in paths:
        try:
            with open(path, "r", encoding="utf-8") as f:
                cal = json.load(f)
            print(f"lens calibration from {path}", flush=True)
            return cal
        except Exception as exc:
            print(f"could not use {path} - {type(exc).__name__}", flush=True)
    raise FileNotFoundError("no lens calibration found (/persist/xrservice.json)")


def _fisheye_maps(K, D, R, w: int, h: int, view_deg: float, halved: bool, grid: tuple[int, int] | None):
    """Rectify maps for a w x h picture.

    halved: the camera picture was shrunk to half size first (cheap antialiasing for small outputs).
    grid=(gw, gh): instead of one entry per pixel, float32 (gh, gw, 2) camera positions at gw x gh evenly spaced points
    from the picture's first pixel to one past its last; the GPU interpolates between them.
    """
    import cv2
    import numpy as np

    f = focal_length(w, view_deg)
    if halved:
        K = K.copy()
        K[:2] *= 0.5
        K[:2, 2] -= 0.25  # pixel centers: half-size pixel i covers full-size pixels 2i and 2i+1
    Kn = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]], np.float64)
    if grid is None:
        return cv2.fisheye.initUndistortRectifyMap(K, D, R, Kn, (w, h), cv2.CV_16SC2)
    gw, gh = grid
    Kn[0] *= (gw - 1) / w
    Kn[1] *= (gh - 1) / h
    mx, my = cv2.fisheye.initUndistortRectifyMap(K, D, R, Kn, (gw, gh), cv2.CV_32FC1)
    return np.dstack([mx, my]).astype(np.float32)


def make_right_maps(
    cal: dict[str, Any], camera_index: int, w: int, h: int, view_deg: float, *, halved: bool = False, grid=None
):
    """Build OpenCV fisheye undistort/rectify maps for the primary (right) camera."""
    import numpy as np

    cam = cal["cameras"][camera_index]
    kb = next(i for i in cam["intrinsics"] if i.get("cameraModel") == "kb")
    K = np.array([[kb["fx"], 0, kb["cx"]], [0, kb["fy"], kb["cy"]], [0, 0, 1]], np.float64)
    D = np.array([kb.get("k1", 0), kb.get("k2", 0), kb.get("k3", 0), kb.get("k4", 0)], np.float64)
    cad = cal["cad"]["cameras"][camera_index]
    x = np.array(cad["plus_x"], np.float64)
    z = np.array(cad["plus_z"], np.float64)
    x /= np.linalg.norm(x)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    C = np.stack([x, y, z], axis=1)
    V = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], np.float64).T
    return _fisheye_maps(K, D, (C.T @ V).T, w, h, view_deg, halved, grid)


def make_left_maps(
    cal: dict[str, Any], right_index: int, w: int, h: int, view_deg: float, *, halved: bool = False, grid=None
):
    """Build rectify maps for the left front camera (index 1) aligned with the right view.

    Uses cad[right] @ cameras[1].extrinsics because cad[1] is ~3.3 deg off on Steam Frame.
    """
    import numpy as np

    def _axes(obj):
        x = np.array(obj["plus_x"], np.float64)
        z = np.array(obj["plus_z"], np.float64)
        x /= np.linalg.norm(x)
        z /= np.linalg.norm(z)
        return np.stack([x, np.cross(z, x), z], axis=1)

    C1 = _axes(cal["cad"]["cameras"][right_index]) @ _axes(cal["cameras"][1]["extrinsics"])
    kb = next(i for i in cal["cameras"][1]["intrinsics"] if i.get("cameraModel") == "kb")
    K = np.array([[kb["fx"], 0, kb["cx"]], [0, kb["fy"], kb["cy"]], [0, 0, 1]], np.float64)
    D = np.array([kb.get("k1", 0), kb.get("k2", 0), kb.get("k3", 0), kb.get("k4", 0)], np.float64)
    return _fisheye_maps(K, D, np.diag([-1.0, -1.0, 1.0]) @ C1, w, h, view_deg, halved, grid)


class SmallView:
    """Straightened work-size picture straight from the camera: halve (cheap antialiasing), then remap."""

    def __init__(self, halved_maps) -> None:
        self._maps = halved_maps

    def __call__(self, raw):
        import cv2

        h, w = raw.shape
        return cv2.remap(cv2.resize(raw, (w // 2, h // 2), interpolation=cv2.INTER_AREA), *self._maps, cv2.INTER_LINEAR)


def rotation_homography(K, Ki, R_from, R_to):
    """Compute 3x3 image homography mapping pixels from view R_from to view R_to."""
    import numpy as np

    S = np.diag([1.0, -1.0, -1.0])
    return K @ S @ R_from.T @ R_to @ S @ Ki


# --- Pure-Python / NumPy-compatible SO(3) SLERP for smooth head-pose interpolation ---

def _mat_to_quat(R) -> tuple[float, float, float, float]:
    """Convert a 3x3 rotation matrix (list-of-lists or ndarray) to unit quaternion (w, x, y, z)."""
    r00, r01, r02 = float(R[0][0]), float(R[0][1]), float(R[0][2])
    r10, r11, r12 = float(R[1][0]), float(R[1][1]), float(R[1][2])
    r20, r21, r22 = float(R[2][0]), float(R[2][1]), float(R[2][2])
    tr = r00 + r11 + r22
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        w = 0.25 * s
        x = (r21 - r12) / s
        y = (r02 - r20) / s
        z = (r10 - r01) / s
    elif r00 > r11 and r00 > r22:
        s = math.sqrt(1.0 + r00 - r11 - r22) * 2.0
        w = (r21 - r12) / s
        x = 0.25 * s
        y = (r01 + r10) / s
        z = (r02 + r20) / s
    elif r11 > r22:
        s = math.sqrt(1.0 + r11 - r00 - r22) * 2.0
        w = (r02 - r20) / s
        x = (r01 + r10) / s
        y = 0.25 * s
        z = (r12 + r21) / s
    else:
        s = math.sqrt(1.0 + r22 - r00 - r11) * 2.0
        w = (r10 - r01) / s
        x = (r02 + r20) / s
        y = (r12 + r21) / s
        z = 0.25 * s
    n = math.sqrt(w * w + x * x + y * y + z * z)
    return (w / n, x / n, y / n, z / n)


def _quat_to_mat_rows(q: tuple[float, float, float, float]) -> list[list[float]]:
    w, x, y, z = q
    return [
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
        [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
        [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
    ]


def slerp_rotation(R0, R1, alpha: float):
    """Spherical linear interpolation between two 3x3 rotation matrices for alpha in [0, 1]."""
    q0 = _mat_to_quat(R0)
    q1 = _mat_to_quat(R1)
    dot = q0[0] * q1[0] + q0[1] * q1[1] + q0[2] * q1[2] + q0[3] * q1[3]
    if dot < 0.0:
        q1 = (-q1[0], -q1[1], -q1[2], -q1[3])
        dot = -dot
    if dot > 0.9995:
        q = tuple(q0[i] + alpha * (q1[i] - q0[i]) for i in range(4))
        n = math.sqrt(sum(c * c for c in q))
        q = tuple(c / n for c in q)
    else:
        theta_0 = math.acos(min(1.0, max(-1.0, dot)))
        sin_0 = math.sin(theta_0)
        s0 = math.sin((1.0 - alpha) * theta_0) / sin_0
        s1 = math.sin(alpha * theta_0) / sin_0
        q = tuple(s0 * q0[i] + s1 * q1[i] for i in range(4))
    rows = _quat_to_mat_rows(q)
    if hasattr(R0, "dtype"):
        import numpy as np
        return np.array(rows, dtype=R0.dtype)
    return rows


class FrameClock:
    """Turns a camera frame's own timestamp into "when it usually reaches us", without the arrival jitter.

    The camera and the head tracker are compared at (arrival time - FT_POSE_LAG). Arrival wobbles by several ms whenever
    another thread holds the interpreter, and at 200 deg/s each ms is 0.2 deg. The time from exposure to arrival is
    nearly constant, so its median is added to the exposure time instead. FT_POSE_LAG keeps its meaning, and it does not
    matter which clock the camera uses.
    """

    LATE = 0.1  # seconds

    def __init__(self, maxlen: int = 61) -> None:
        self._delay: collections.deque[float] = collections.deque(maxlen=maxlen)
        self._late = 0

    def arrival(self, ts: float, now: float) -> float | None:
        """Smoothed arrival time of a frame, or None if it sat in a queue so long that it should be dropped."""
        delay = now - ts
        if self._delay:
            usual = statistics.median(self._delay)
            if delay > usual + self.LATE:
                self._late += 1
                if self._late < 8:
                    return None
            if abs(delay - usual) > self.LATE:  # the camera restarted or its clock changed
                self._delay.clear()
        self._late = 0
        self._delay.append(delay)
        return ts + statistics.median(self._delay)


class PoseBuffer:
    """Thread-safe ring buffer of (timestamp, R_3x3, pos_3) with SLERP interpolation.

    Eliminates the 5 ms / ~1.8 deg angular quantization jump from nearest-sample lookup
    when turning the head quickly (up to ~370 deg/s).
    """

    def __init__(self, maxlen: int = 256, max_age: float = 0.25):
        self._buf: collections.deque[tuple[float, Any, Any]] = collections.deque(maxlen=maxlen)
        self._max_age = max_age
        self._lock = threading.Condition()

    def push(self, t: float, R, pos) -> None:
        with self._lock:
            self._buf.append((t, R, pos))
            self._lock.notify_all()

    def latest(self) -> tuple[float, Any, Any] | None:
        with self._lock:
            return self._buf[-1] if self._buf else None

    def sample_at(self, t: float, wait: float = 0.0) -> tuple[float, Any, Any] | None:
        """Return interpolated (t_effective, R, pos) at timestamp t, or None if stale.

        If poses are flowing but none as new as t has arrived yet, wait up to `wait` seconds for one.
        """
        with self._lock:
            if wait > 0.0 and self._buf and t - 0.05 < self._buf[-1][0] < t:
                self._lock.wait_for(lambda: self._buf[-1][0] >= t, timeout=wait)
            if not self._buf:
                return None
            items = list(self._buf)

        # Before oldest sample
        if t <= items[0][0]:
            t0, R0, p0 = items[0]
            return (t0, R0, p0) if (t0 - t) < self._max_age else None

        # After newest sample
        if t >= items[-1][0]:
            t1, R1, p1 = items[-1]
            return (t1, R1, p1) if (t - t1) < self._max_age else None

        # Binary search for bracketing pair items[lo-1].t <= t <= items[lo].t
        lo, hi = 0, len(items) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if items[mid][0] < t:
                lo = mid + 1
            else:
                hi = mid

        t0, R0, p0 = items[lo - 1]
        t1, R1, p1 = items[lo]
        dt = t1 - t0
        if dt <= 1e-6 or dt > self._max_age:
            chosen = items[lo - 1] if abs(t - t0) <= abs(t1 - t) else items[lo]
            return chosen if abs(chosen[0] - t) < self._max_age else None

        alpha = (t - t0) / dt
        R_interp = slerp_rotation(R0, R1, alpha)
        if hasattr(p0, "__sub__"):
            p_interp = p0 + (p1 - p0) * alpha
        else:
            p_interp = [p0[i] + (p1[i] - p0[i]) * alpha for i in range(3)]
        return (t, R_interp, p_interp)
