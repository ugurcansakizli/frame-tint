"""Second eye: pairs left camera pictures with right ones and gives them the right eye's colors, on a core of its own."""

from __future__ import annotations

import collections
import threading
import time
from dataclasses import dataclass
from typing import Any

from .color_ops import apply_levels_lut, guided_filter, lab_to_bgr
from .geometry import SmallView, make_left_maps


class LeftFrames:
    """Recent left camera pictures, looked up by the right camera's timestamp."""

    SAME = 0.012  # exposed together (frames are 33 ms apart, both cameras expose within about 1 ms)
    USABLE = 0.045  # at most one frame off
    WAIT = 0.014
    DEAD = 0.1  # nothing for this long: the left camera has stopped, do not wait for it

    def __init__(self) -> None:
        self._q: collections.deque[tuple[float, Any]] = collections.deque(maxlen=8)
        self._cv = threading.Condition()
        self.mispairs = 0
        self.gap_ms = 0.0

    def push(self, ts: float, frame) -> None:
        with self._cv:
            self._q.append((ts, frame))
            self._cv.notify_all()

    def partner(self, ts: float):
        """The left picture that belongs to a right one, or None: a stale picture must never be shown to one eye only."""
        with self._cv:
            if not self._q or self._q[-1][0] < ts - self.DEAD:
                return None
            self._cv.wait_for(lambda: self._q[-1][0] > ts - self.SAME, timeout=self.WAIT)
            t, frame = min(self._q, key=lambda x: abs(x[0] - ts))
        gap = abs(t - ts)
        if gap >= self.SAME:
            self.mispairs += 1
        if gap >= self.USABLE:
            return None
        self.gap_ms = self.gap_ms * 0.9 + gap * 100.0
        return frame


@dataclass(frozen=True)
class LeftJob:
    raw: Any
    source: Any  # (colors, small gray) of the right eye's previous picture, or None
    need_gray: bool  # full-size gray wanted (not when the GPU straightens the picture)
    need_bgr: bool
    degrain: bool
    contrast: float
    levels: tuple[float | None, float | None]


@dataclass(frozen=True)
class LeftResult:
    gray: Any = None
    ab: Any = None
    bgr: Any = None


class LeftEyeWorker:
    """Warps the right eye's colors onto the left camera's picture."""

    def __init__(self, cal, cfg) -> None:
        import cv2
        import numpy as np

        self._size = (cfg.out_width, cfg.out_height)
        self._maps = make_left_maps(cal, cfg.camera_index, cfg.out_width, cfg.out_height, cfg.view_deg)
        w, h = cfg.work_width, cfg.work_height
        self._small = SmallView(make_left_maps(cal, cfg.camera_index, w, h, cfg.view_deg, halved=True))
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self._gx, self._gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
        self._cv = threading.Condition()
        self._job: tuple[int, LeftJob] | None = None
        self._asked = 0
        self._done: tuple[int, LeftResult | None] = (0, None)

    def ask(self, job: LeftJob) -> int:
        with self._cv:
            self._asked += 1
            self._job = (self._asked, job)
            self._cv.notify_all()
            return self._asked

    def wait(self, number: int, timeout: float = 0.15) -> LeftResult | None:
        """The answer to that very question, or None if it failed or is late."""
        with self._cv:
            self._cv.wait_for(lambda: self._done[0] >= number, timeout=timeout)
            return self._done[1] if self._done[0] == number else None

    def run(self, stop_event: threading.Event, tick) -> None:
        said = 0.0
        while not stop_event.is_set():
            with self._cv:
                self._cv.wait_for(lambda: self._job is not None or stop_event.is_set(), timeout=0.5)
                if self._job is None:
                    continue
                number, job = self._job
                self._job = None
            t0 = time.perf_counter()
            try:
                result = self._process(job)
                tick("left eye", t0)
            except Exception as exc:
                result = None
                if time.monotonic() - said > 5.0:
                    said = time.monotonic()
                    print(f"left eye problem: {type(exc).__name__}: {exc}", flush=True)
            with self._cv:
                self._done = (number, result)
                self._cv.notify_all()

    def _process(self, job: LeftJob) -> LeftResult:
        import cv2

        gray = None
        if job.need_gray:
            gray = cv2.remap(job.raw, *self._maps, cv2.INTER_LINEAR)
            if job.degrain:
                gray = cv2.medianBlur(gray, 3)
            gray = apply_levels_lut(gray, job.contrast, *job.levels)
        ab = None
        if job.source is not None:
            src_ab, src_gray = job.source
            here = self._small(job.raw)
            fl = self._dis.calc(here, src_gray, None)
            ab = cv2.remap(src_ab, self._gx + fl[..., 0], self._gy + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            ab = guided_filter(ab, here, 3, 0.002)
        bgr = None
        if job.need_bgr and gray is not None:
            if ab is None:
                bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            else:
                bgr = lab_to_bgr(gray, cv2.resize(ab, self._size, interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1))
        return LeftResult(gray, ab, bgr)
