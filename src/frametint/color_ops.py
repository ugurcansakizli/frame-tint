"""Image processing, Lab conversion, contrast stretching, edge snapping, and temporal smoothing."""

from __future__ import annotations

import threading

from .geometry import rotation_homography

_clahe_tls = threading.local()
_lut_l8 = None


def get_l8_lut():
    """Lazy-initialized 256-entry uint8 lookup table mapping sRGB gray -> OpenCV 8-bit Lab L."""
    global _lut_l8
    if _lut_l8 is None:
        import cv2
        import numpy as np

        g = np.arange(256, dtype=np.uint8).reshape(1, 256)
        L = cv2.cvtColor(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR).astype(np.float32) / 255.0, cv2.COLOR_BGR2Lab)[:, :, 0]
        _lut_l8 = np.clip(np.round(L * 2.55), 0, 255).astype(np.uint8)
    return _lut_l8


def smoothstep(x, a: float, b: float):
    import numpy as np

    t = np.clip((x - a) / (b - a), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def keep_chroma(mean, strength):
    """Preserve average saturation when averaging differing colors (prevents muddy grey-brown)."""
    import numpy as np

    m = np.sqrt((mean * mean).sum(1)) + 1e-3
    return mean * np.minimum(strength / m, 2.0)[:, None]


def stretch_contrast(gray_u8, amount: float, levels: dict[str, float | None] | None = None):
    """Stretch flat tracking-camera grayscale to photo-like contrast + CLAHE."""
    import cv2
    import numpy as np

    v = gray_u8[::8, ::8] if gray_u8.size > 200_000 else gray_u8[::2, ::2]
    v = v[v > 4]  # ignore black rectified corners
    if v.size < 100:
        return gray_u8
    lo, hi = np.percentile(v, (1.0, 99.5))
    if levels is not None:
        levels["lo"] = float(lo) if levels["lo"] is None else levels["lo"] * 0.9 + float(lo) * 0.1
        levels["hi"] = float(hi) if levels["hi"] is None else levels["hi"] * 0.9 + float(hi) * 0.1
        lo, hi = levels["lo"], levels["hi"]
    x = np.arange(256, dtype=np.float32)
    lut = np.clip((x - lo) / max(hi - lo, 20.0) * 255.0, 0.0, 255.0).astype(np.uint8)
    out = cv2.LUT(gray_u8, lut)
    clahe = getattr(_clahe_tls, "clahe", None)
    if clahe is None:
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        _clahe_tls.clahe = clahe
    out = clahe.apply(out)
    return out if amount >= 1.0 else cv2.addWeighted(out, amount, gray_u8, 1.0 - amount, 0.0)


def apply_levels_lut(gray_u8, amount: float, lo: float | None, hi: float | None):
    """Fast contrast match for the stereo left eye (reuses right eye's smoothed lo/hi + matching CLAHE)."""
    if amount <= 0.0 or lo is None or hi is None:
        return gray_u8
    import cv2
    import numpy as np

    x = np.arange(256, dtype=np.float32)
    lut = np.clip((x - lo) / max(hi - lo, 20.0) * 255.0, 0.0, 255.0).astype(np.uint8)
    out = cv2.LUT(gray_u8, lut)
    clahe = getattr(_clahe_tls, "clahe", None)
    if clahe is None:
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        _clahe_tls.clahe = clahe
    out = clahe.apply(out)
    return out if amount >= 1.0 else cv2.addWeighted(out, amount, gray_u8, 1.0 - amount, 0.0)


def guided_filter(ab, gray, r: int = 10, eps: float = 0.004):
    """Edge-preserving guided filter for (h, w, 2) float32 Lab a,b using uint8 gray guide."""
    import cv2
    import numpy as np

    I = gray.astype(np.float32) / 255.0
    k = (2 * r + 1, 2 * r + 1)
    mI = cv2.blur(I, k)
    vI = cv2.blur(I * I, k) - mI * mI
    out = np.empty_like(ab)
    for c in range(2):
        p = ab[..., c]
        mp = cv2.blur(p, k)
        cov = cv2.blur(I * p, k) - mI * mp
        a = cov / (vI + eps)
        b = mp - a * mI
        out[..., c] = cv2.blur(a, k) * I + cv2.blur(b, k)
    return out


def guided_upsample(ab, gray_small, guide_full, r: int = 3, eps: float = 0.004):
    """Fit guided-filter coefficients at working resolution and apply at full resolution."""
    import cv2
    import numpy as np

    I = gray_small.astype(np.float32) / 255.0
    k = (2 * r + 1, 2 * r + 1)
    H, W = guide_full.shape
    mI = cv2.blur(I, k)
    vI = cv2.blur(I * I, k) - mI * mI
    A = np.empty_like(ab)
    B = np.empty_like(ab)
    for c in range(2):
        p = ab[..., c]
        mp = cv2.blur(p, k)
        cov = cv2.blur(I * p, k) - mI * mp
        a = cov / (vI + eps)
        A[..., c] = cv2.blur(a, k)
        B[..., c] = cv2.blur(mp - a * mI, k)
    Ig = (guide_full.astype(np.float32) / 255.0)[..., None]
    return cv2.resize(A, (W, H), interpolation=cv2.INTER_LINEAR) * Ig + cv2.resize(B, (W, H), interpolation=cv2.INTER_LINEAR)


def apply_vivid(ab_hw2, vivid: float):
    """Soft-saturating tanh chroma boost on (h, w, 2) float32 Lab a,b."""
    if vivid == 1.0:
        return ab_hw2
    import cv2
    import numpy as np

    ab = np.ascontiguousarray(ab_hw2, dtype=np.float32)
    c = cv2.magnitude(ab[..., 0], ab[..., 1]) + 1e-3
    return ab * (75.0 * np.tanh(vivid * c / 75.0) / c)[..., None]


def lab_to_bgr(gray_u8, ab_2hw):
    """Combine full-resolution uint8 gray and (2, H, W) float32 Lab a,b into BGR uint8."""
    import cv2
    import numpy as np

    h, w = gray_u8.shape
    lab8 = np.empty((h, w, 3), np.uint8)
    lab8[..., 0] = cv2.LUT(gray_u8, get_l8_lut())
    lab8[..., 1] = np.clip(ab_2hw[0] + 128.5, 0, 255)
    lab8[..., 2] = np.clip(ab_2hw[1] + 128.5, 0, 255)
    return cv2.cvtColor(lab8, cv2.COLOR_Lab2BGR)


class Regions:
    """Watershed superpixel patches that snap colors to image edges."""

    def __init__(self, w: int, h: int, step: int = 12) -> None:
        import numpy as np

        self.w, self.h = w, h
        ys, xs = np.mgrid[step // 2 : h : step, step // 2 : w : step]
        self.seeds = np.zeros((h, w), np.int32)
        self.seeds[ys, xs] = np.arange(1, ys.size + 1).reshape(ys.shape)
        self.n = ys.size + 1

    def labels(self, gray):
        import cv2

        g = cv2.GaussianBlur(gray, (0, 0), 1.2)
        m = self.seeds.copy()
        cv2.watershed(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR), m)
        m[m < 0] = 0
        return m

    def flatten(self, ab, gray, *, solid: bool = True):
        import cv2
        import numpy as np

        lab = self.labels(gray).ravel()
        cnt = np.bincount(lab, minlength=self.n).astype(np.float32) + 1e-6
        mean = np.stack([np.bincount(lab, weights=ab[..., c].ravel(), minlength=self.n) / cnt for c in range(2)], 1)
        if solid:
            chroma = np.bincount(lab, weights=cv2.magnitude(ab[..., 0], ab[..., 1]).ravel(), minlength=self.n) / cnt
            mean = keep_chroma(mean, chroma)
        return mean[lab].reshape(self.h, self.w, 2).astype(np.float32), lab.reshape(self.h, self.w)


def paint_things(ab, patch_lab, n_patch: int, thing_lab, *, solid: bool = True):
    """Assign each object outline a clean color using robust per-object median of its watershed patches.

    Using the median across patches prevents a small vivid foreground intruder (like a finger in front
    of a cloth) from hijacking the background object's color.
    """
    import cv2
    import numpy as np

    pl = patch_lab.ravel()
    tl = thing_lab.ravel()
    nt = int(tl.max()) + 1
    votes = np.bincount(pl.astype(np.int64) * nt + tl, minlength=n_patch * nt).reshape(n_patch, nt)
    owner = votes.argmax(1)
    share = votes[np.arange(n_patch), owner] / (votes.sum(1) + 1e-6)
    owner[share < 0.6] = 0

    cnt = np.bincount(pl, minlength=n_patch).astype(np.float32) + 1e-6
    pm = np.stack([np.bincount(pl, weights=ab[..., c].ravel(), minlength=n_patch) / cnt for c in range(2)], 1)
    if solid:
        pc = np.bincount(pl, weights=cv2.magnitude(ab[..., 0], ab[..., 1]).ravel(), minlength=n_patch) / cnt
        pm = keep_chroma(pm, pc)

    # Robust per-object median across owned patches (immune to foreground outliers like hands/fingers).
    tm = np.zeros((nt, 2), np.float32)
    for tid in range(1, nt):
        idx = np.flatnonzero(owner == tid)
        if idx.size > 0:
            tm[tid] = np.median(pm[idx], axis=0)

    # Subtle inter-object hue separation so adjacent objects remain visually distinct.
    if nt > 2:
        valid = np.flatnonzero(np.abs(tm[1:]).sum(1) > 0) + 1
        if valid.size > 1:
            scene_ab = tm[valid].mean(axis=0)
            tm[valid] = scene_ab + (tm[valid] - scene_ab) * 1.2

    col = np.where((owner > 0)[:, None], tm[owner], pm)
    return col[pl].reshape(ab.shape[0], ab.shape[1], 2).astype(np.float32)


class SteadyFilter:
    """Head-turn-compensated temporal IIR filter that suppresses color flicker on static regions."""

    def __init__(self) -> None:
        self._ab = None
        self._gray = None
        self._R = None

    def apply(self, fresh, gray_small, R, K, Ki, steady: float):
        if steady >= 1.0:
            self._ab = None
            return fresh
        import cv2
        import numpy as np

        fresh = np.ascontiguousarray(fresh, dtype=np.float32)
        if self._ab is not None and self._ab.shape == fresh.shape:
            Hm = rotation_homography(K, Ki, self._R, R) if (R is not None and self._R is not None) else None
            if Hm is None:
                pab, pg = self._ab, self._gray
            else:
                h, w = fresh.shape[:2]
                pab = cv2.warpPerspective(
                    self._ab, Hm, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
                )
                pg = cv2.warpPerspective(
                    self._gray, Hm, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE
                )
            moved = smoothstep(cv2.GaussianBlur(cv2.absdiff(pg, gray_small), (0, 0), 2).astype(np.float32), 12, 35)
            alpha = (steady + (1.0 - steady) * moved)[..., None]
            fresh = pab + (fresh - pab) * alpha
        self._ab = fresh.copy()
        self._gray = gray_small.copy()
        self._R = None if R is None else R.copy()
        return fresh
