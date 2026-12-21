"""Spatial color memory, motion follower, object outline tracker, and eye-tracked fovea planner."""

from __future__ import annotations

import math
import threading

from .color_ops import smoothstep
from .geometry import focal_length, rotation_homography


class ColorMemory:
    """360-degree equirectangular map of Lab (a, b), brightness, and confidence."""

    W, H, CAP = 1024, 512, 12.0

    def __init__(self, pw: int, ph: int, vf: float) -> None:
        import numpy as np

        self.pw, self.ph, self.vf = pw, ph, vf
        lon = (np.arange(self.W, dtype=np.float32) + 0.5) / self.W * 2 * np.pi - np.pi
        lat = np.pi / 2 - (np.arange(self.H, dtype=np.float32) + 0.5) / self.H * np.pi
        lon, lat = np.meshgrid(lon, lat)
        self.dirs = (
            np.stack([np.cos(lat) * np.sin(lon), np.sin(lat), -np.cos(lat) * np.cos(lon)], -1)
            .reshape(-1, 3)
            .astype(np.float32)
        )
        self.abl = np.zeros((self.H, self.W, 3), np.float32)
        self.w = np.zeros((self.H, self.W), np.float32)
        self.lock = threading.Lock()

        gw, gh = pw // 4, ph // 4
        u = (np.arange(gw, dtype=np.float32) + 0.5) * 4
        v = (np.arange(gh, dtype=np.float32) + 0.5) * 4
        u, v = np.meshgrid(u, v)
        d = np.stack([(u - pw / 2) / vf, -(v - ph / 2) / vf, -np.ones_like(u)], -1)
        self.view_dirs = (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3).astype(np.float32)
        self.gshape = (gh, gw)

    def write(self, ab, gray, R, weight=None) -> None:
        import cv2
        import numpy as np

        pw, ph, vf = self.pw, self.ph, self.vf
        dh = self.dirs @ R.astype(np.float32)
        zf = -dh[:, 2]
        ok = zf > 0.3
        zs = np.where(ok, zf, 1.0)
        u = pw / 2 + vf * dh[:, 0] / zs
        v = ph / 2 - vf * dh[:, 1] / zs
        ok &= (u > 0) & (u < pw) & (v > 0) & (v < ph)
        ok = ok.reshape(self.H, self.W)
        ys, xs = np.where(ok.any(1))[0], np.where(ok.any(0))[0]
        if len(ys) == 0:
            return
        x0, x1 = (0, self.W) if xs[-1] - xs[0] > self.W * 0.75 else (xs[0], xs[-1] + 1)
        y0, y1 = ys[0], ys[-1] + 1
        um = u.reshape(self.H, self.W)[y0:y1, x0:x1].astype(np.float32)
        vm = v.reshape(self.H, self.W)[y0:y1, x0:x1].astype(np.float32)
        okc = ok[y0:y1, x0:x1]
        edge = np.minimum(np.minimum(um, pw - um) / (pw * 0.12), np.minimum(vm, ph - vm) / (ph * 0.12))
        e = np.where(okc, np.clip(edge - 0.25, 0, 1), 0).astype(np.float32)
        if weight is not None:
            e *= cv2.remap(weight.astype(np.float32), um - 0.5, vm - 0.5, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        sx, sy = ab.shape[2] / pw, ab.shape[1] / ph
        g_blur = cv2.GaussianBlur(cv2.resize(gray, (ab.shape[2], ab.shape[1]), interpolation=cv2.INTER_AREA), (0, 0), 3).astype(np.float32)
        src = np.dstack([ab[0], ab[1], g_blur])
        new = cv2.remap(src, um * sx - 0.5, vm * sy - 0.5, cv2.INTER_LINEAR)
        with self.lock:
            w = self.w[y0:y1, x0:x1]
            A = self.abl[y0:y1, x0:x1]
            changed = smoothstep(np.abs(new[..., 2] - A[..., 2]), 20, 50) * (w > 0)
            w *= 1.0 - 0.8 * changed * (e > 0)
            alpha = e / (w + e + 1e-6)
            A += (new - A) * alpha[..., None]
            w += e
            np.minimum(w, self.CAP, out=w)

    def read(self, R):
        import cv2
        import numpy as np

        dw = self.view_dirs @ R.T.astype(np.float32)
        lon = np.arctan2(dw[:, 0], -dw[:, 2])
        lat = np.arcsin(np.clip(dw[:, 1], -1.0, 1.0))
        px = ((lon / np.pi + 1.0) / 2.0 * self.W - 0.5).reshape(self.gshape).astype(np.float32)
        py = ((0.5 - lat / np.pi) * self.H - 0.5).reshape(self.gshape).astype(np.float32)
        with self.lock:
            a = cv2.remap(self.abl, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
            c = cv2.remap(np.minimum(self.w, 1.0), px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        return a[..., :2].transpose(2, 0, 1), a[..., 2], c

    def filled(self) -> float:
        return float((self.w > 0).mean())


class ColorFollower:
    """Warps the latest color answer onto the newest camera frame via homography + DIS flow."""

    def __init__(self, pw: int, ph: int, vf: float, scale: int = 2) -> None:
        import cv2
        import numpy as np

        self.w, self.h = pw // scale, ph // scale
        f = vf / scale
        self.K = np.array([[f, 0, self.w / 2.0], [0, f, self.h / 2.0], [0, 0, 1.0]], np.float64)
        self.Ki = np.linalg.inv(self.K)
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self._gx, self._gy = np.meshgrid(np.arange(self.w, dtype=np.float32), np.arange(self.h, dtype=np.float32))
        self.ans = None

    def update(self, ab, gray, R) -> None:
        import cv2
        import numpy as np

        ab_s = np.ascontiguousarray(
            np.dstack([
                cv2.resize(ab[0], (self.w, self.h), interpolation=cv2.INTER_AREA),
                cv2.resize(ab[1], (self.w, self.h), interpolation=cv2.INTER_AREA),
            ])
        )
        g_s = cv2.resize(gray, (self.w, self.h), interpolation=cv2.INTER_AREA)
        self.ans = (ab_s, g_s, None if R is None else R.copy())

    def render(self, gray_small, R):
        import cv2

        ab, g0, R0 = self.ans
        if R is not None and R0 is not None:
            Hm = rotation_homography(self.K, self.Ki, R0, R)
            ab = cv2.warpPerspective(ab, Hm, (self.w, self.h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            g0 = cv2.warpPerspective(g0, Hm, (self.w, self.h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
        fl = self._dis.calc(gray_small, g0, None)
        mx, my = self._gx + fl[..., 0], self._gy + fl[..., 1]
        out = cv2.remap(ab, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        miss = cv2.GaussianBlur(
            cv2.absdiff(cv2.remap(g0, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), gray_small), (0, 0), 3
        )
        return out, miss


class ThingTracker:
    """Carries FastSAM object outlines forward across frames via homography + DIS flow."""

    def __init__(self, w: int, h: int) -> None:
        import cv2
        import numpy as np

        self.w, self.h = w, h
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self._gx, self._gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        self.cur = None

    def update(self, lab, gray_small, R) -> None:
        self.cur = (lab, gray_small, None if R is None else R.copy())

    def carry(self, gray_small, homography):
        import cv2
        import numpy as np

        lab, g0, _ = self.cur
        if homography is not None:
            lab = cv2.warpPerspective(
                lab.astype(np.float32), homography, (self.w, self.h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP
            ).astype(np.int32)
            g0 = cv2.warpPerspective(
                g0, homography, (self.w, self.h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
            )
        fl = self._dis.calc(gray_small, g0, None)
        mx, my = self._gx + fl[..., 0], self._gy + fl[..., 1]
        out = cv2.remap(lab.astype(np.float32), mx, my, cv2.INTER_NEAREST).astype(np.int32)
        # Cut out newly appeared foreground objects (e.g. a hand/finger moving in front of a background)
        # so they fall back to live watershed edges instead of contaminating the background object's mask.
        g_warp = cv2.remap(g0, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        diff = cv2.GaussianBlur(cv2.absdiff(g_warp, gray_small), (0, 0), 1.5)
        out[diff > 20] = 0
        return out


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
        import cv2
        import numpy as np

        full, R0 = last_full
        Hm = rotation_homography(self.K_pw, self.Ki_pw, R0, R)
        base = cv2.warpPerspective(
            np.ascontiguousarray(full.transpose(1, 2, 0)),
            Hm,
            (self.pw, self.ph),
            flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
            borderMode=cv2.BORDER_REPLICATE,
        )
        k = self.pw / self.mw
        x0, y0 = int(round(rect[0] * k)), int(round(rect[1] * k))
        sp = min(int(round(rect[2] * k)), self.pw - x0, self.ph - y0)
        patch = cv2.resize(np.ascontiguousarray(ab.transpose(1, 2, 0)), (sp, sp), interpolation=cv2.INTER_LINEAR)
        r = np.clip(np.minimum(np.arange(sp), sp - 1 - np.arange(sp)) / (0.2 * sp), 0.0, 1.0)
        r = r * r * (3.0 - 2.0 * r)
        mask = np.zeros((self.ph, self.pw), np.float32)
        mask[y0 : y0 + sp, x0 : x0 + sp] = np.minimum.outer(r, r)
        out = base.copy()
        m = mask[y0 : y0 + sp, x0 : x0 + sp, None]
        out[y0 : y0 + sp, x0 : x0 + sp] = base[y0 : y0 + sp, x0 : x0 + sp] * (1.0 - m) + patch * m
        return np.ascontiguousarray(out.transpose(2, 0, 1)), mask
