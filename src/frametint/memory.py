"""Spatial color memory, motion follower, object outline tracker, novelty gate, and eye-tracked fovea planner.

Everything here works at the "work" size (320x240): color pictures are (h, w, 2) float32 Lab a,b exactly as the model
answered them. White balance is applied later, when a picture is put together, so changing it shows at once.
"""

from __future__ import annotations

import math
import threading

from .color_ops import smoothstep
from .geometry import focal_length, rotation_homography


def _warp(img, H, w: int, h: int, *, nearest: bool = False):
    import cv2

    flags = (cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR) | cv2.WARP_INVERSE_MAP
    return cv2.warpPerspective(img, H, (w, h), flags=flags, borderMode=cv2.BORDER_CONSTANT if nearest else cv2.BORDER_REPLICATE)


class ColorMemory:
    """360-degree equirectangular map of Lab (a, b), brightness, and confidence."""

    W, H, CAP = 1024, 512, 12.0
    STEP = 2  # the map is read back at 1/STEP of the work size

    def __init__(self, pw: int, ph: int, vf: float) -> None:
        import numpy as np

        self.pw, self.ph, self.vf = pw, ph, vf
        lon = (np.arange(self.W, dtype=np.float32) + 0.5) / self.W * 2 * np.pi - np.pi
        lat = np.pi / 2 - (np.arange(self.H, dtype=np.float32) + 0.5) / self.H * np.pi
        lon, lat = np.meshgrid(lon, lat)
        self.dirs = np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), -np.cos(lat) * np.cos(lon)], -1).astype(np.float32)
        self.abl = np.zeros((self.H, self.W, 3), np.float32)
        self.w = np.zeros((self.H, self.W), np.float32)
        self.stale = np.zeros((self.H, self.W), bool)
        self.lock = threading.Lock()

        gw, gh = pw // self.STEP, ph // self.STEP
        u, v = np.meshgrid((np.arange(gw, dtype=np.float32) + 0.5) * self.STEP, (np.arange(gh, dtype=np.float32) + 0.5) * self.STEP)
        d = np.stack([(u - pw / 2) / vf, -(v - ph / 2) / vf, -np.ones_like(u)], -1)
        self.view_dirs = (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3).astype(np.float32)
        self.gshape = (gh, gw)

    def _project(self, dirs, R):
        """Work-size pixel positions of map directions in a view with head rotation R, and which are visible."""
        import numpy as np

        d = dirs @ R.astype(np.float32)
        zf = -d[..., 2]
        ok = zf > 0.3
        k = self.vf / np.where(ok, zf, 1.0)
        u = self.pw / 2 + k * d[..., 0]
        v = self.ph / 2 - k * d[..., 1]
        ok &= (u > 0) & (u < self.pw) & (v > 0) & (v < self.ph)
        return u, v, ok

    def _visible_box(self, R):
        """Rows and columns of the map that the view can touch (found on every 8th cell, then widened by one)."""
        import numpy as np

        n = 8
        ok = self._project(self.dirs[::n, ::n], R)[2]
        ys, xs = np.flatnonzero(ok.any(1)), np.flatnonzero(ok.any(0))
        if len(ys) == 0:
            return None
        wide = xs[-1] - xs[0] > self.W // n * 0.75  # wraps around the seam, or looks at a pole
        x0, x1 = (0, self.W) if wide else (max(xs[0] * n - n, 0), min(xs[-1] * n + n + 1, self.W))
        return max(ys[0] * n - n, 0), min(ys[-1] * n + n + 1, self.H), x0, x1

    def write(self, ab, gray, R, weight=None) -> None:
        import cv2
        import numpy as np

        box = self._visible_box(R)
        if box is None:
            return
        y0, y1, x0, x1 = box
        pw, ph = self.pw, self.ph
        u, v, ok = self._project(self.dirs[y0:y1, x0:x1], R)
        edge = np.minimum(np.minimum(u, pw - u) / (pw * 0.12), np.minimum(v, ph - v) / (ph * 0.12))
        e = np.where(ok, np.clip(edge - 0.25, 0, 1), 0).astype(np.float32)
        if weight is not None:
            e *= cv2.remap(weight.astype(np.float32), u - 0.5, v - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        src = np.dstack([ab, cv2.GaussianBlur(gray, (0, 0), 1.5).astype(np.float32)])
        new = cv2.remap(src, u - 0.5, v - 0.5, cv2.INTER_LINEAR)
        with self.lock:
            w = self.w[y0:y1, x0:x1]
            A = self.abl[y0:y1, x0:x1]
            stale = self.stale[y0:y1, x0:x1]
            replace = stale & (e > 0.3)  # colors from before a settings change: overwrite, do not average
            w[replace] = 0.0
            stale[replace] = False
            changed = smoothstep(np.abs(new[..., 2] - A[..., 2]), 20, 50) * (w > 0)
            w *= 1.0 - 0.8 * changed * (e > 0)
            alpha = e / (w + e + 1e-6)
            A += (new - A) * alpha[..., None]
            w += e
            np.minimum(w, self.CAP, out=w)

    def read(self, R):
        """(h, w, 2) colors, brightness and 0..1 confidence as seen with head rotation R, at 1/STEP work size."""
        import cv2
        import numpy as np

        dw = self.view_dirs @ R.T.astype(np.float32)
        lon = np.arctan2(dw[:, 0], -dw[:, 2])
        lat = np.arcsin(np.clip(dw[:, 1], -1.0, 1.0))
        px = ((lon / np.pi + 1.0) / 2.0 * self.W - 0.5).reshape(self.gshape).astype(np.float32)
        py = ((0.5 - lat / np.pi) * self.H - 0.5).reshape(self.gshape).astype(np.float32)
        with self.lock:
            a = cv2.remap(self.abl, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            c = cv2.remap(self.w, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        return a[..., :2], a[..., 2], np.minimum(c, 1.0)

    def forget(self) -> None:
        """Keep showing what is remembered, but let the next answer replace it instead of averaging with it."""
        with self.lock:
            self.stale[:] = self.w > 0

    def typical_color(self):
        """Median (a, b) of the remembered room, or None while too little is known.

        Judging the whole room rather than the current view keeps a red sofa from turning its surroundings green just
        because it fills the view.
        """
        import numpy as np

        rows = slice(self.H // 6, self.H - self.H // 6, 4)  # skip the poles, which the map stretches
        with self.lock:
            m = self.abl[rows, ::4].copy()
            ok = self.w[rows, ::4] > 0.5
        ok &= m[..., 2] > 8
        return np.median(m[ok][:, :2], axis=0).astype(np.float32) if ok.sum() > 200 else None

    def filled(self) -> float:
        return float((self.w > 0).mean())


class ColorFollower:
    """Warps the latest color answer onto the newest camera frame via homography + DIS flow."""

    def __init__(self, w: int, h: int, f: float) -> None:
        import cv2
        import numpy as np

        self.w, self.h = w, h
        self.K = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]], np.float64)
        self.Ki = np.linalg.inv(self.K)
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self._gx, self._gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        self._small = np.diag([4.0, 4.0, 1.0])
        self._ones = np.ones((h // 4, w // 4), np.uint8)
        self.ans = None

    def update(self, ab, gray, R) -> None:
        import numpy as np

        self.ans = (np.ascontiguousarray(ab, dtype=np.float32), gray, None if R is None else R.copy())

    def render(self, gray, R):
        """Colors for this frame, how badly they fit (0..255), and which pixels (1/4 size) the answer had in view."""
        import cv2
        import numpy as np

        ab, g0, R0 = self.ans
        inside = self._ones
        if R is not None and R0 is not None:
            H = rotation_homography(self.K, self.Ki, R0, R)
            ab = _warp(ab, H, self.w, self.h)
            g0 = _warp(g0, H, self.w, self.h)
            inside = _warp(self._ones, np.linalg.inv(self._small) @ H @ self._small, self.w // 4, self.h // 4, nearest=True)
        fl = self._dis.calc(gray, g0, None)
        mx, my = self._gx + fl[..., 0], self._gy + fl[..., 1]
        out = cv2.remap(ab, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        there = cv2.remap(g0, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return out, cv2.GaussianBlur(cv2.absdiff(there, gray), (0, 0), 3), inside > 0


class ThingTracker:
    """Carries FastSAM object outlines from the frame they were found in to another one via homography + DIS flow."""

    def __init__(self, w: int, h: int) -> None:
        import cv2
        import numpy as np

        self.w, self.h = w, h
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self._gx, self._gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        self.cur = None

    def update(self, lab, gray_small, R) -> None:
        self.cur = (lab, gray_small, None if R is None else R.copy())

    def carry(self, gray_small, K, Ki, R):
        """Outlines as they look in gray_small (int32 labels, 0 = none)."""
        import cv2
        import numpy as np

        lab, g0, R0 = self.cur  # read once: another thread may replace it at any moment
        lab = lab.astype(np.float32)
        if R is not None and R0 is not None:
            H = rotation_homography(K, Ki, R0, R)
            lab = _warp(lab, H, self.w, self.h, nearest=True)
            g0 = _warp(g0, H, self.w, self.h)
        fl = self._dis.calc(gray_small, g0, None)
        mx, my = self._gx + fl[..., 0], self._gy + fl[..., 1]
        out = cv2.remap(lab, mx, my, cv2.INTER_NEAREST).astype(np.int32)
        # Cut out newly appeared foreground objects (e.g. a hand/finger moving in front of a background)
        # so they fall back to live watershed edges instead of contaminating the background object's mask.
        g_warp = cv2.remap(g0, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        out[cv2.GaussianBlur(cv2.absdiff(g_warp, gray_small), (0, 0), 1.5) > 20] = 0
        return out


class NoveltyGate:
    """Lets a model rest while everything in view already has a color.

    The composer reports, frame by frame, which share of the view neither the last answer nor the color memory covers.
    Above `share` the model runs without a break, and for `settle` more answers after that (they average out its
    guesses). Otherwise it looks again only every `every` seconds.
    """

    def __init__(self, enabled: bool, every: float, share: float = 0.01, settle: int = 4) -> None:
        self.enabled, self.every, self.share, self.settle = enabled, every, share, settle
        self.novel = 1.0
        self._left = settle
        self._last = -math.inf

    def note(self, novel: float) -> None:
        self.novel = novel
        if novel > self.share:
            self._left = self.settle

    def poke(self) -> None:
        self._left = self.settle

    def ready(self, now: float) -> bool:
        return not self.enabled or self._left > 0 or now - self._last >= self.every

    def answered(self, now: float) -> None:
        self._left = max(0, self._left - 1)
        self._last = now

    @property
    def resting(self) -> bool:
        return self.enabled and self._left <= 0


class FoveaPlanner:
    """Computes gaze-centered high-detail crop rectangles and blends them into whole-view answers."""

    def __init__(self, mw: int, mh: int, pw: int, ph: int, view_deg: float, fovea_deg: float) -> None:
        import numpy as np

        self.mw, self.mh = mw, mh
        self.pw, self.ph = pw, ph
        self.mf = focal_length(mw, view_deg)
        vf = focal_length(pw, view_deg)
        self.K_pw = np.array([[vf, 0, pw / 2.0], [0, vf, ph / 2.0], [0, 0, 1.0]], np.float64)
        self.Ki_pw = np.linalg.inv(self.K_pw)
        self.fovea_deg = fovea_deg
        self.count = 0
        self.status = "no gaze yet"
        self.rect: list[int] | None = None
        self.ms = 0
        self.combine_ms = 0

    def crop_rect(self, R, gaze, latest_pose, now: float) -> tuple[int, int, int] | None:
        import numpy as np

        if gaze is None or not gaze[1] or now - gaze[0] > 0.3 or latest_pose is None:
            self.status = "no gaze: whole view only"
            return None
        d = np.array([gaze[2], gaze[3], -1.0], np.float64)
        d = R.T @ (latest_pose[1] @ (d / np.linalg.norm(d)))
        if d[2] > -0.2:
            self.status = "looking outside the picture"
            return None
        u = self.mw / 2.0 + self.mf * d[0] / -d[2]
        v = self.mh / 2.0 - self.mf * d[1] / -d[2]
        if not (0 <= u < self.mw and 0 <= v < self.mh):
            self.status = "looking outside the picture"
            return None
        side = int(min(self.mh, 2.0 * self.mf * math.tan(math.radians(self.fovea_deg / 2.0))))
        x0 = int(min(max(u - side / 2.0, 0), self.mw - side))
        y0 = int(min(max(v - side / 2.0, 0), self.mh - side))
        self.status = f"gaze area {self.fovea_deg:.0f} deg around ({u:.0f}, {v:.0f})"
        self.rect = [x0, y0, side]
        return x0, y0, side

    def combine(self, ab, rect: tuple[int, int, int], last_full, R):
        """Paste an answer (h, w, 2) for `rect` into the last whole-view answer, turned to R. Returns colors and mask."""
        import cv2
        import numpy as np

        full, R0 = last_full
        out = _warp(full, rotation_homography(self.K_pw, self.Ki_pw, R0, R), self.pw, self.ph)
        k = self.pw / self.mw
        x0, y0 = int(round(rect[0] * k)), int(round(rect[1] * k))
        sp = min(int(round(rect[2] * k)), self.pw - x0, self.ph - y0)
        patch = cv2.resize(ab, (sp, sp), interpolation=cv2.INTER_AREA if ab.shape[0] > sp else cv2.INTER_LINEAR)
        r = np.clip(np.minimum(np.arange(sp), sp - 1 - np.arange(sp)) / (0.2 * sp), 0.0, 1.0)
        r = r * r * (3.0 - 2.0 * r)
        mask = np.zeros((self.ph, self.pw), np.float32)
        mask[y0 : y0 + sp, x0 : x0 + sp] = np.minimum.outer(r, r)
        m = mask[y0 : y0 + sp, x0 : x0 + sp, None]
        out[y0 : y0 + sp, x0 : x0 + sp] = out[y0 : y0 + sp, x0 : x0 + sp] * (1.0 - m) + patch * m
        return out, mask
