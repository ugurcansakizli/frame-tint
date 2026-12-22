"""Main Frame Tint v2 pipeline orchestrating cameras, models, memory, composition, and overlay.

One thread per job, and no job may take the others down: every loop survives an error in one frame, reports it on the
status page, and carries on.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator

from .color_ops import (
    Regions,
    SteadyFilter,
    ToneCurves,
    apply_vivid,
    guided_filter,
    guided_upsample,
    lab_to_bgr,
    paint_things,
    smoothstep,
    stretch_contrast,
)
from .config import Config, TuneState
from .geometry import FrameClock, PoseBuffer, SmallView, focal_length, load_calibration, make_left_maps, make_right_maps
from .ipc import OverlayRecord, ProcessManager, pack_ftl1, pack_ftr1, pack_fts1, pack_ftv2, pad4, raw_eye_bytes, unpack_ftg1_header
from .memory import ColorFollower, ColorMemory, FoveaPlanner, NoveltyGate, ThingTracker
from .models import EdgeSamSegmenter, FastSAMSegmenter, MnnColorizer, MnnFastSAMSegmenter, OnnxColorizer, RemoteColorizer
from .overlay_link import OverlayLink
from .stereo import LeftEyeWorker, LeftFrames, LeftJob
from .web import list_color_models, load_web_key, make_http_server, save_tune_to_conf, web_url

CONF_DIR = os.path.expanduser("~/.config/frametint")


def _pin_cores(cores: set[int] | tuple[int, ...], all_cores: set[int], label: str) -> set[int]:
    try:
        mine = set(cores) & all_cores
        if mine:
            os.sched_setaffinity(0, mine)
        active = set(os.sched_getaffinity(0))
        print(f"{label} on cores {sorted(active)}", flush=True)
        return active
    except Exception as exc:
        print(f"could not pin {label} cores: {exc}", flush=True)
        return all_cores


@dataclass(frozen=True)
class Frame:
    """One picture of the right camera."""

    seq: int
    raw: Any
    ts: float  # camera clock
    when: float  # moment on our clock to look up the head pose for
    arrived: float


class FrameTintPipeline:
    """Coordinates camera readers, colorization, spatial memory, segmentation, and display."""

    TH = (10.0, 28.0)  # brightness difference at which a remembered color starts / stops being believed
    COLORLESS = 1.0  # mean |a|, |b| below which an answer counts as "no color at all"
    MISFIT = 30.0  # follower mismatch from which a pixel counts as "not colored yet"

    def __init__(self, cfg: Config, here: str = __file__) -> None:
        import cv2
        import numpy as np

        self.cfg = cfg
        self.here = os.path.dirname(os.path.abspath(here))
        self.tune = TuneState.from_config(cfg)
        self.procs = ProcessManager()
        self.models_dir = os.path.join(cfg.root, "models")
        cv2.setNumThreads(cfg.cv_threads)

        try:
            self.all_cores = set(os.sched_getaffinity(0))
        except Exception:
            self.all_cores = set(range(os.cpu_count() or 8))

        cal = load_calibration([os.path.join(self.here, "device_config.json")])
        ci, deg = cfg.camera_index, cfg.view_deg
        ow, oh, w, h = cfg.out_width, cfg.out_height, cfg.work_width, cfg.work_height
        self.model_maps = make_right_maps(cal, ci, cfg.model_width, cfg.model_height, deg)
        self.out_maps = make_right_maps(cal, ci, ow, oh, deg)
        self.small_view = SmallView(make_right_maps(cal, ci, w, h, deg, halved=True))
        grid = (ow // 8 + 1, oh // 8 + 1)
        self._grids = [make_right_maps(cal, ci, ow, oh, deg, grid=grid)]

        self.stereo = cfg.stereo and OverlayLink.available(cfg.overlay_cmd)
        self.left_worker: LeftEyeWorker | None = None
        self.left_frames = LeftFrames()
        if self.stereo:
            try:
                self.left_worker = LeftEyeWorker(cal, cfg)
                self._grids.append(make_left_maps(cal, ci, ow, oh, deg, grid=grid))
            except Exception as exc:
                print(f"stereo off: could not set up left camera ({type(exc).__name__}: {exc})", flush=True)
                self.stereo = False

        # Shared memory for both mono and stereo: avoids multi-MB pipe copies
        self.shm = None
        self._panel_w = 2 * ow if self.stereo else ow
        if cfg.use_overlay:
            try:
                self.shm = np.memmap(cfg.shm_path, dtype=np.uint8, mode="w+", shape=(OverlayLink.SLOTS, oh, self._panel_w, 4))
                self.shm[..., 3] = 255
            except Exception as exc:
                print(f"no shared memory ({type(exc).__name__}: {exc}); using pipe", flush=True)

        half_width = cfg.dist * np.tan(np.radians(deg / 2.0)) * cfg.scale
        self.eye_shift = int(round(cfg.ipd / 2.0 / (2.0 * half_width) * ow)) if self.stereo else 0

        vf = focal_length(w, deg)
        self.memory = ColorMemory(w, h, vf) if cfg.memory_enabled else None
        self.follower = ColorFollower(w, h, vf)
        self.fovea = FoveaPlanner(cfg.model_width, cfg.model_height, w, h, deg, cfg.fovea_deg)
        self.steady_filter = SteadyFilter()
        self.regions = Regions(w, h)
        self.tone = ToneCurves()
        self.things: ThingTracker | None = None
        self.remote = RemoteColorizer(cfg.remote_addr) if cfg.remote_addr else None
        self.gate = NoveltyGate(cfg.adaptive, cfg.idle_every)
        self.things_gate = NoveltyGate(cfg.adaptive, cfg.idle_every, settle=2)

        self.clock = FrameClock()
        self.poses = PoseBuffer(maxlen=256, max_age=0.25)
        self._stereo_src = None  # previous picture's colors and small gray, for the left eye
        self._levels: dict[str, float | None] = {"lo": None, "hi": None}
        self._cast = None  # (a, b) of a typical surface: what white balance removes
        self._gaze = None

        self._frame: Frame | None = None
        self._frame_cv = threading.Condition()
        self._paused = False
        self._problems: dict[str, str] = {}
        self._said: dict[str, float] = {}
        self._state: dict[str, Any] = {
            "answers": 0,
            "model_ms": 0.0,
            "model_name": cfg.model,
            "cam_fps": 0.0,
            "ans_fps": 0.0,
            "disp_fps": 0.0,
            "panel_fps": -1.0,
            "pose_fps": 0.0,
            "gaze_fps": 0.0,
            "pose_age": 0.0,
            "dropped": 0,
            "colorless": 0,
            "shown": 0,
            "things": -1,
            "things_ms": 0.0,
            "delivery": None,
            "path": "",
        }
        self._times: dict[str, float] = {}
        self._ctimes: dict[str, float] = {}

        # Browser MJPEG stream
        self._viewers = 0
        self._viewers_lock = threading.Lock()
        self._preview_cv = threading.Condition()
        self._preview_job = None
        self._jpeg_cv = threading.Condition()
        self._jpeg: bytes | None = None
        self._jpeg_n = 0

        self.web_key = load_web_key(cfg.web_key, os.path.join(CONF_DIR, "web-key"))
        self._exit: Callable[[int], Any] = os._exit
        self.link = self._make_link()

    # --- Bookkeeping ---

    def _tick(self, name: str, t0: float) -> float:
        now = time.perf_counter()
        ms = (now - t0) * 1000.0
        self._times[name] = ms if name not in self._times else self._times[name] * 0.9 + ms * 0.1
        return now

    def _ctick(self, name: str, t0: float) -> float:
        now = time.perf_counter()
        ms = (now - t0) * 1000.0
        self._ctimes[name] = ms if name not in self._ctimes else self._ctimes[name] * 0.8 + ms * 0.2
        return now

    def _trouble(self, where: str, exc: Exception | str) -> None:
        """Put a problem on the status page, and in the log at most every 5 s."""
        text = exc if isinstance(exc, str) else f"{type(exc).__name__}: {exc}"
        self._problems[where] = text
        now = time.monotonic()
        if now - self._said.get(where, -99.0) > 5.0:
            self._said[where] = now
            print(f"PROBLEM ({where}): {text}", flush=True)

    def _fine(self, where: str) -> None:
        self._problems.pop(where, None)

    def available(self) -> dict[str, bool]:
        return {"remote": self.remote is not None, "fovea": self.cfg.fovea_enabled}

    def add_viewer(self, delta: int) -> None:
        with self._viewers_lock:
            self._viewers = max(0, self._viewers + delta)

    def wait_jpeg(self, last_n: int, timeout: float = 5.0) -> tuple[bytes | None, int]:
        with self._jpeg_cv:
            fresh = self._jpeg_cv.wait_for(lambda: self._jpeg_n != last_n or self.procs.stop_event.is_set(), timeout=timeout)
            return (self._jpeg if fresh else None), self._jpeg_n

    def _wait_frame(self, last_seq: int, timeout: float = 0.1) -> Frame | None:
        """The newest camera frame if it is newer than last_seq."""
        with self._frame_cv:
            self._frame_cv.wait_for(lambda: self._frame is not None and self._frame.seq != last_seq, timeout=timeout)
            f = self._frame
        return f if f is not None and f.seq != last_seq else None

    def shutdown(self, why: str) -> None:
        print(f"{why}: shutting down Frame Tint", flush=True)
        self.procs.terminate_all()
        self._exit(0)

    # --- Camera readers ---

    def _camera_frames(self, cmd: tuple[str, ...], label: str) -> Iterator[tuple[float, Any]]:
        """(timestamp, picture) from a grabber for as long as we run; a grabber that stops is started again."""
        import numpy as np

        stop = self.procs.stop_event
        piped = self.cfg.stdin_mode and label == "camera"
        while not stop.is_set():
            why = "frame grabber stopped"
            try:
                if piped:
                    src = sys.stdin.buffer
                else:
                    proc = subprocess.Popen(list(cmd), stdout=subprocess.PIPE, cwd=self.here)
                    self.procs.register(proc, pausable=True)
                    src = proc.stdout
                    try:
                        import fcntl

                        fcntl.fcntl(src.fileno(), fcntl.F_SETPIPE_SZ, 1 << 20)  # a picture in 1-2 reads, not 17
                    except (OSError, AttributeError):
                        pass
                while not stop.is_set():
                    head = unpack_ftg1_header(src.read(24))
                    if head is None:
                        break
                    w, h, _seq, ts = head
                    buf = src.read(w * h)
                    if len(buf) < w * h:
                        break
                    self._fine(label)
                    yield ts, np.frombuffer(buf, np.uint8).reshape(h, w)
                if not piped:
                    proc.kill()
                    proc.wait()
                    src.close()
            except OSError as exc:
                why = f"could not start frame grabber: {exc}"
            if stop.is_set():
                return
            self._trouble(label, why if piped else f"{why}; trying again")
            if piped:
                return
            stop.wait(2.0)

    def _reader_loop(self) -> None:
        t0, n = time.monotonic(), 0
        seq = 0
        for ts, raw in self._camera_frames(self.cfg.grab_cmd, "camera"):
            now = time.monotonic()
            usual = self.clock.arrival(ts, now)
            if usual is None:
                self._state["dropped"] += 1
                continue
            seq += 1
            with self._frame_cv:
                self._frame = Frame(seq, raw, ts, usual - self.cfg.pose_lag, now)
                self._frame_cv.notify_all()
            n += 1
            if now - t0 >= 2.0:
                self._state["cam_fps"] = n / (now - t0)
                t0, n = now, 0

    def _reader_left_loop(self) -> None:
        for ts, raw in self._camera_frames(self.cfg.grab_left_cmd, "left camera"):
            self.left_frames.push(ts, raw)

    # --- Panel ---

    def _make_link(self) -> OverlayLink:
        import numpy as np

        cfg = self.cfg
        width = 2.0 * cfg.dist * np.tan(np.radians(cfg.view_deg / 2.0)) * cfg.scale
        cmd = (
            list(cfg.overlay_cmd)
            + [f"{width:.3f}", f"{cfg.dist:.3f}", f"{cfg.alpha:.3f}", "poses", "stamped"]
            + (["sbs"] if self.stereo else [])
            + (["gaze"] if cfg.fovea_enabled else [])
        )
        env = dict(os.environ, FT_TEXEL=cfg.texel_aspect, FT_WEB_URL=web_url(cfg.port, self.web_key))
        if self.shm is not None:
            env["FT_SHM"] = cfg.shm_path
        rest = (self.all_cores - set(cfg.model_cores) - set(cfg.display_cores)) or self.all_cores
        self._rate_acks = _Rate()
        self._rate_poses = _Rate()
        self._rate_gaze = _Rate()
        return OverlayLink(cmd, env, self.here, self.procs, self._on_overlay_record, self.shutdown, rest)

    def _on_overlay_record(self, rec: OverlayRecord) -> None:
        import numpy as np

        now = time.monotonic()
        if rec.kind == "pose":
            m = np.array(rec.pose, dtype=np.float64).reshape(3, 4)
            self.poses.push(now if rec.pose_time is None else rec.pose_time, m[:, :3], m[:, 3])
            self._state["pose_fps"] = self._rate_poses.count(now)
        elif rec.kind == "ack":
            self._state["panel_fps"] = self._rate_acks.count(now)
        elif rec.kind == "gaze":
            self._gaze = (now, *rec.gaze)
            if rec.gaze[0]:
                self._state["gaze_fps"] = self._rate_gaze.count(now)
        elif rec.kind == "quit":
            self.shutdown("Quit pressed in dashboard")
        elif rec.kind == "toggle":
            self.set_paused(not rec.on)
        elif rec.kind == "caps":
            self.set_paused(False)  # a new panel starts switched on
            print(f"overlay capabilities: gpu_compose={'ON' if rec.caps & 1 else 'OFF'}", flush=True)
        elif rec.kind == "diag":
            self._state["delivery"] = rec.diag
        elif rec.kind == "tune" and rec.tune is not None:
            try:
                self._handle_dash_tune(*rec.tune)
            except Exception as exc:
                self._trouble("dashboard", exc)

    def set_paused(self, on: bool) -> None:
        if on == self._paused:
            return
        self._paused = on
        self.procs.pause(on)
        if not on:
            self.gate.poke()
            self.things_gate.poke()
        print("Frame Tint is now", "PAUSED (hidden)" if on else "ON", flush=True)

    def _handle_dash_tune(self, action: int, val: float) -> None:
        numbers = {1: "vivid", 2: "balance", 3: "steady"}
        switches = {4: "remote", 5: "fovea", 6: "solid"}
        presets = {
            0: {"vivid": ["1.8"], "balance": ["0.75"], "steady": ["0.25"]},
            1: {"vivid": ["2.5"], "balance": ["0.65"], "steady": ["0.40"]},
            2: {"vivid": ["1.6"], "balance": ["0.90"], "steady": ["0.20"]},
        }
        if action in numbers:
            self.tune.apply_query({numbers[action]: [str(val)]}, self.models_dir)
        elif action in switches:
            self.tune.apply_query({switches[action]: ["1" if val > 0.5 else "0"]}, self.models_dir)
        elif action == 7:
            self.tune.apply_query(presets.get(int(round(val)), {}), self.models_dir)
        elif action == 8:
            files = list_color_models(self.models_dir)
            if files:
                cur = self.tune.snapshot()["model"]
                idx = files.index(cur) if cur in files else 0
                nxt = files[(idx + (1 if val >= 0 else -1)) % len(files)]
                self.tune.apply_query({"model": [nxt]}, self.models_dir)
                print(f"dashboard: switched model to {nxt}", flush=True)
        elif action == 9:
            save_tune_to_conf(self.tune.snapshot(), os.path.join(CONF_DIR, "frametint.conf"))
            print("dashboard: saved settings to frametint.conf", flush=True)

    # --- Color model ---

    def _load_model(self, name: str, threads: int):
        path = self.cfg.model_file(name, self.here)
        if path.endswith(".mnn"):
            return MnnColorizer(path, self.cfg.root, use_vulkan=self.cfg.model_vulkan, threads=threads)
        return OnnxColorizer(path, threads=threads, model_type=self.cfg.model_type)

    def _colorer_loop(self) -> None:
        active = _pin_cores(self.cfg.model_cores, self.all_cores, "color model")
        model = None
        loaded = refused = None
        settings = None
        last_seq = last_n = 0
        t0 = time.monotonic()
        self._last_full = None

        while not self.procs.stop_event.is_set():
            if self._paused:
                time.sleep(0.1)
                continue
            tune = self.tune.snapshot()
            try:
                if tune["model"] not in (loaded, refused):
                    try:
                        model = None  # free the old one first
                        model = self._load_model(tune["model"], max(1, len(active)))
                        loaded, refused = tune["model"], None
                        self._state["model_name"] = model.name
                        self._fine("color model")
                    except Exception as exc:
                        self._trouble("color model", f"could not load {tune['model']}: {exc}")
                        refused = tune["model"]
                        if loaded is not None:
                            self.tune.apply_query({"model": [loaded]}, self.models_dir)
                            loaded = None  # load it again
                if model is None:
                    time.sleep(0.2)
                    continue

                now = time.monotonic()
                chosen = (loaded, tune["model_contrast"], tune["remote"])
                if chosen != settings:  # answers will look different: replace the old ones, do not average with them
                    if settings is not None and self.memory is not None:
                        self.memory.forget()
                    settings = chosen
                    self.gate.poke()
                if not self.gate.ready(now):
                    time.sleep(0.02)
                    continue
                frame = self._wait_frame(last_seq)
                if frame is None:
                    continue
                last_seq = frame.seq
                self._answer(frame, model, tune)
                self.gate.answered(time.monotonic())
                self._fine("color model")
            except Exception as exc:
                self._trouble("color model", exc)
                time.sleep(0.5)

            now = time.monotonic()
            if now - t0 >= 4.0:
                n = self._state["answers"]
                self._state["ans_fps"] = (n - last_n) / (now - t0)
                t0, last_n = now, n

    def _answer(self, frame: Frame, model, tune: dict[str, Any]) -> None:
        """Color one camera frame and hand the result to the follower and the memory."""
        import cv2
        import numpy as np

        tc = time.perf_counter()
        pose = self.poses.sample_at(frame.when)
        R = None if pose is None else pose[1]
        g = cv2.remap(frame.raw, *self.model_maps, cv2.INTER_LINEAR)
        gs = self.small_view(frame.raw)
        n = self._state["answers"]
        rect = None
        if (
            self.cfg.fovea_enabled
            and tune["fovea"]
            and R is not None
            and self._last_full is not None
            and n % self.cfg.fovea_every == self.cfg.fovea_every - 1
        ):
            rect = self.fovea.crop_rect(R, self._gaze, self.poses.latest(), time.monotonic())
        view = g if rect is None else g[rect[1] : rect[1] + rect[2], rect[0] : rect[0] + rect[2]]

        res = None
        if self.remote is not None and tune["remote"]:
            res = self.remote.colorize(view)  # prepares the picture itself
        if res is None:
            res = self._ask_model(model, view, tune["model_contrast"])
        tc = self._ctick("model", tc)

        ab = np.ascontiguousarray(res.ab.transpose(1, 2, 0), dtype=np.float32)
        w, h = self.cfg.work_width, self.cfg.work_height
        weight = None
        if rect is None:
            colors = cv2.resize(ab, (w, h), interpolation=cv2.INTER_LINEAR)
            if R is not None:
                self._last_full = (colors, R.copy())
        else:
            tf = time.perf_counter()
            colors, mask = self.fovea.combine(ab, rect, self._last_full, R)
            weight = 0.3 + 1.7 * mask
            self.fovea.count += 1
            self.fovea.ms = round(res.ms)
            self.fovea.combine_ms = round((time.perf_counter() - tf) * 1000.0)
        # Snapping colors to edges here, once per answer, instead of in every displayed picture saves a third of the
        # display time, and patch borders that move with the sensor noise no longer flicker.
        if self.cfg.snap_enabled:
            mix = self.cfg.outline_mix
            if mix < 0.0:
                mix = 0.5 if res.source == "remote" else 1.0
            colors = self._snap(colors, gs, R, tune["solid"], mix)
        tc = self._ctick("edges", tc)

        if self.memory is not None and R is not None:
            self.memory.write(colors, gs, R, weight)
            tc = self._ctick("memory", tc)
        typical = self.memory.typical_color() if self.memory is not None else None
        if typical is None and rect is None:
            lit = gs[::4, ::4] > 8
            if lit.sum() > 100:
                typical = np.median(colors[::4, ::4][lit], axis=0)
        if typical is not None:
            typical = np.clip(typical, -25.0, 25.0).astype(np.float32)
            self._cast = typical if self._cast is None else self._cast * 0.7 + typical * 0.3

        self.follower.update(colors, gs, R)
        self._state["answers"] += 1
        self._state["model_ms"] = res.ms
        self._ctick("finish", tc)

    def _ask_model(self, model, view, contrast: bool):
        """The headset model's answer, asked a second way if the first one has no color in it.

        DDColor-tiny sometimes answers plain gray for a whole picture. A contrast boost beforehand causes that often (7-12
        of 29 test pictures, against 0-2 without), so it is off by default, and the other way usually works when one fails.
        """
        import numpy as np

        def chroma(res) -> float:
            return float(np.abs(res.ab).mean())

        res = model.colorize(view, apply_contrast=contrast)
        if chroma(res) < self.COLORLESS:
            other = model.colorize(view, apply_contrast=not contrast)
            self._state["colorless"] += 1
            if chroma(other) > chroma(res):
                return other
        return res

    def _snap(self, colors, gs, R, solid: bool, mix: float):
        """One color per object outline or image patch, so that colors end where things end."""
        import numpy as np

        th = self.things
        if th is None or th.cur is None:
            return self.regions.flatten(colors, gs, solid=solid)[0]
        labels = self.regions.labels(gs)
        outlines = th.carry(gs, self.follower.K, self.follower.Ki, R)
        return np.ascontiguousarray(paint_things(colors, labels, self.regions.n, outlines, solid=solid, mix=mix))

    # --- Object outlines (FastSAM) ---

    def _load_segmenter(self, threads: int):
        name = self.cfg.things_model
        if "edgesam" in name.lower():
            return EdgeSamSegmenter(self.cfg.model_file(name, self.here), threads=threads)
        # Prefer the MNN build of FastSAM when fastsam.mnn + libftmnn.so are present.
        mnn_path = self.cfg.model_file(name if name.endswith(".mnn") else "fastsam.mnn", self.here)
        if os.path.exists(mnn_path):
            try:
                return MnnFastSAMSegmenter(mnn_path, self.cfg.root, use_vulkan=self.cfg.things_vulkan, threads=threads)
            except Exception as exc:
                print(f"MNN outline model unavailable ({type(exc).__name__}: {exc}); falling back to ONNX", flush=True)
        return FastSAMSegmenter(self.cfg.model_file(name, self.here), threads=threads)

    def _outliner_loop(self) -> None:
        if not self.cfg.things_enabled or not self.cfg.snap_enabled:
            return
        active = _pin_cores(self.cfg.things_cores, self.all_cores, "outline model")
        try:
            seg = self._load_segmenter(max(1, len(active)))
        except Exception as exc:
            print(f"no outline model ({type(exc).__name__}: {exc}); colors follow edges only", flush=True)
            return

        tracker = ThingTracker(self.cfg.work_width, self.cfg.work_height)
        self.things = tracker
        last_seq = 0
        while not self.procs.stop_event.is_set():
            if self._paused or not self.things_gate.ready(time.monotonic()):
                time.sleep(0.05)
                continue
            frame = self._wait_frame(last_seq)
            if frame is None:
                continue
            last_seq = frame.seq
            t0 = time.perf_counter()
            try:
                gs = self.small_view(frame.raw)
                labels, n = seg.label_map(gs, tracker.w, tracker.h)
                pose = self.poses.sample_at(frame.when)
                tracker.update(labels, gs, None if pose is None else pose[1])
                self.things_gate.answered(time.monotonic())
                self._state["things"] = n
                self._fine("outline model")
            except Exception as exc:
                self._trouble("outline model", exc)
                time.sleep(1.0)
            dt = time.perf_counter() - t0
            self._state["things_ms"] = dt * 1000.0
            if self.cfg.things_every > dt:
                time.sleep(self.cfg.things_every - dt)

    # --- Display ---

    def _colors(self, gs, R, tune: dict[str, Any]):
        """(h, w, 2) float32 Lab a,b for a small gray picture seen with head rotation R."""
        import cv2
        import numpy as np

        w, h = self.cfg.work_width, self.cfg.work_height
        if self.follower.ans is None:
            return np.zeros((h, w, 2), np.float32)
        t0 = time.perf_counter()
        cast = 0.0 if self._cast is None else self._cast * tune["balance"]
        fresh, miss, inside = self.follower.render(gs, R)
        atten = 0.25 if tune["solid"] else 0.5
        fresh = (fresh - cast) * (1.0 - atten * smoothstep(miss.astype(np.float32), 30, 80))[..., None]
        known = inside & (miss[2::4, 2::4] < self.MISFIT)
        if not inside.all():
            # Just turned into view: the follower can only smear its last edge pixels there. Fade to gray instead.
            seen = cv2.GaussianBlur(cv2.erode(inside.astype(np.float32), None), (0, 0), 1.0, borderType=cv2.BORDER_REPLICATE)
            fresh *= cv2.resize(seen, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        t0 = self._tick("follow", t0)

        if self.memory is not None and R is not None:
            mab, mL, c = self.memory.read(R)
            mh, mw = mL.shape
            gq = cv2.GaussianBlur(cv2.resize(gs, (mw, mh), interpolation=cv2.INTER_AREA), (0, 0), 1.5).astype(np.float32)
            wm = c * (1.0 - smoothstep(np.abs(gq - mL), *self.TH))
            known |= wm[1::2, 1::2] > 0.5
            wm = cv2.resize(cv2.GaussianBlur(wm, (0, 0), 1.0), (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
            mab = cv2.resize(np.ascontiguousarray(mab), (w, h), interpolation=cv2.INTER_LINEAR) - cast
            fresh = mab * wm + fresh * (1.0 - wm)
            t0 = self._tick("memory", t0)
        novel = 1.0 - float(known.mean())
        self.gate.note(novel)
        self.things_gate.note(novel)

        fresh = np.ascontiguousarray(fresh, dtype=np.float32)
        if self.cfg.snap_enabled:
            fresh = guided_filter(fresh, gs, 2, 0.0008)
            t0 = self._tick("edges", t0)
        fresh = apply_vivid(fresh, tune["vivid"])
        if tune["steady"] < 1.0:
            fresh = self.steady_filter.apply(fresh, gs, R, self.follower.K, self.follower.Ki, tune["steady"])
        self._tick("steady", t0)
        return np.ascontiguousarray(fresh, dtype=np.float32)

    def _composer_loop(self) -> None:
        if OverlayLink.available(self.cfg.overlay_cmd):
            self.link.start()
            if self.stereo:
                threading.Thread(target=self._left_eye_thread, daemon=True, name="left_eye").start()
                threading.Thread(target=self._reader_left_loop, daemon=True, name="reader_left").start()
                print(
                    f"stereo enabled: each eye {self.cfg.out_width}x{self.cfg.out_height}, shift {self.eye_shift} px",
                    flush=True,
                )
        elif self.cfg.overlay_cmd:
            print("no in-headset panel (ftoverlay not built); browser preview only", flush=True)
        threading.Thread(target=self._preview_loop, daemon=True, name="preview").start()

        _pin_cores(self.cfg.display_cores, self.all_cores, "display")
        last_seq = 0
        rate = _Rate()
        while not self.procs.stop_event.is_set():
            if self._paused:
                time.sleep(0.05)
                continue
            frame = self._wait_frame(last_seq)
            if frame is None:
                continue
            last_seq = frame.seq
            try:
                self._compose(frame)
                self._fine("display")
            except Exception as exc:
                self._trouble("display", exc)
            now = time.monotonic()
            late = (now - frame.arrived) * 1000.0
            self._times["behind"] = late if "behind" not in self._times else self._times["behind"] * 0.9 + late * 0.1
            self._state["disp_fps"] = rate.count(now)
            self._state["shown"] += 1

    def _left_eye_thread(self) -> None:
        _pin_cores(self.cfg.left_cores, self.all_cores, "left eye")
        self.left_worker.run(self.procs.stop_event, self._tick)

    def _compose(self, frame: Frame) -> None:
        """Turn one camera frame into a picture for the panel (and the browser, if someone is looking)."""
        import cv2
        import numpy as np

        cfg, link = self.cfg, self.link
        tune = self.tune.snapshot()
        ow, oh, w, h = cfg.out_width, cfg.out_height, cfg.work_width, cfg.work_height
        cam = (frame.raw.shape[1], frame.raw.shape[0])
        grid = (self._grids[0].shape[1], self._grids[0].shape[0])
        eye_bytes = raw_eye_bytes((w, h), cam, grid)

        # Three ways to make the panel picture, fastest first
        gpu = link.gpu and cfg.gpu_compose and self.shm is not None and not tune["sharp"]
        fits = self.shm is not None and eye_bytes * (2 if self.stereo else 1) <= self.shm[0].size
        raw = gpu and link.gpu_raw and cfg.gpu_rectify and fits and not tune["degrain"]
        self._state["path"] = "GPU" if raw else "GPU colors only" if gpu else "CPU"

        raw_l = None
        if self.left_worker is not None:
            t0 = time.perf_counter()
            raw_l = self.left_frames.partner(frame.ts)
            self._tick("left wait", t0)
        ticket = 0
        if raw_l is not None:
            lv = (self._levels["lo"], self._levels["hi"])
            ticket = self.left_worker.ask(
                LeftJob(raw_l, self._stereo_src, not raw, not gpu, tune["degrain"], tune["contrast"], lv)
            )

        t_start = t0 = time.perf_counter()
        pose = self.poses.sample_at(frame.when, wait=0.004)
        if pose is not None:
            self._state["pose_age"] = self._state["pose_age"] * 0.9 + abs(frame.when - pose[0]) * 100.0
        gs = self.small_view(frame.raw)
        g_out = curves = None
        if raw:
            curves = self.tone.update(gs, tune["contrast"], self._levels)
        else:
            g_out = cv2.remap(frame.raw, *self.out_maps, cv2.INTER_LINEAR)
            if tune["degrain"]:
                g_out = cv2.medianBlur(g_out, 3)
            if tune["contrast"] > 0.0:
                g_out = stretch_contrast(g_out, tune["contrast"], self._levels)
        t0 = self._tick("straighten", t0)

        try:
            ab = self._colors(gs, None if pose is None else pose[1], tune)
            self._fine("colors")
        except Exception as exc:  # better a gray picture than none
            self._trouble("colors", exc)
            ab = np.zeros((h, w, 2), np.float32)
        self._stereo_src = (ab, gs)
        t0 = self._tick("colors", t0)

        bgr = None
        if link.connected and not gpu:
            bgr = self._finish(g_out, gs, ab, tune["sharp"])
            t0 = self._tick("picture", t0)
        if self._viewers > 0 and self._state["shown"] % 2 == 0:
            with self._preview_cv:
                if self._preview_job is None:  # still busy with the last one: skip
                    self._preview_job = (frame.raw, g_out, gs, ab, tune, bgr)
                    self._preview_cv.notify_all()

        if link.connected:
            slot = link.free_slot() if self.shm is not None else -1
            if slot >= 0 or self.shm is None:
                left = self.left_worker.wait(ticket) if raw_l is not None else None
                self._post(slot, raw, gpu, pose, frame.raw, raw_l, curves, g_out, ab, bgr, left, cam, grid)
        self._tick("panel", t0)
        self._tick("total", t_start)

    def _finish(self, g_out, gs, ab, sharp: bool):
        """Full-size BGR from full-size gray and small colors, on the CPU."""
        import cv2

        size = (g_out.shape[1], g_out.shape[0])
        full = guided_upsample(ab, gs, g_out) if sharp else cv2.resize(ab, size, interpolation=cv2.INTER_LINEAR)
        return lab_to_bgr(g_out, full.transpose(2, 0, 1))

    def _post(self, slot, raw, gpu, pose, raw_r, raw_l, curves, g_out, ab, bgr, left, cam, grid) -> None:
        import cv2
        import numpy as np

        cfg = self.cfg
        ow, oh = cfg.out_width, cfg.out_height
        pinned = cfg.pin_to_room and pose is not None
        pm = np.hstack([pose[1], pose[2][:, None]]) if pinned else np.zeros((3, 4))
        pose12 = pm.astype(np.float32).tobytes()
        ab_size = (ab.shape[1], ab.shape[0])

        def u8(x):
            return np.clip(x + 128.5, 0, 255).astype(np.uint8)

        if raw:
            flat = self.shm[slot].reshape(-1)
            eyes = [(self._grids[0], raw_r, ab)]
            if raw_l is not None:
                eyes.append((self._grids[1], raw_l, left.ab if left is not None and left.ab is not None else ab))
            at = 0
            for g, picture, colors in eyes:
                for part in (g.view(np.uint8), curves, picture):
                    flat[at : at + part.size] = part.reshape(-1)
                    at += part.size
                at = pad4(at)
                flat[at : at + colors.size] = u8(colors).reshape(-1)
                at = pad4(at + colors.size)
            mirror = self.stereo and raw_l is None
            msg = pack_ftr1(self._panel_w, oh, pinned, pose12, slot, ab_size, cam, grid, self.eye_shift, self.stereo, mirror)
        elif gpu:
            flat = self.shm[slot].reshape(-1)
            eyes = [(g_out, ab)]
            if self.stereo:
                ok = left is not None and left.gray is not None
                eyes.append((left.gray if ok else g_out, left.ab if ok and left.ab is not None else ab))
            at = 0
            for gray, colors in eyes:
                flat[at : at + gray.size] = gray.reshape(-1)
                at += gray.size
                flat[at : at + colors.size] = u8(colors).reshape(-1)
                at += colors.size
            msg = pack_ftl1(self._panel_w, oh, pinned, pose12, slot, *ab_size, self.eye_shift, self.stereo)
        else:
            if slot >= 0:
                buf = self.shm[slot]
            else:
                buf = np.zeros((oh, self._panel_w, 4), np.uint8)
                buf[..., 3] = 255
            if self.stereo:
                e = self.eye_shift
                other = left.bgr if left is not None and left.bgr is not None else bgr
                buf[..., :3] = 0  # the slot may hold another layout
                buf[..., 3] = 255
                buf[:, : ow - e] = cv2.cvtColor(other, cv2.COLOR_BGR2RGBA)[:, e:]
                buf[:, ow + e :] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)[:, : ow - e]
            else:
                buf[:] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA)
            if slot >= 0:
                msg = pack_fts1(self._panel_w, oh, pinned, pose12, slot)
            else:
                msg = pack_ftv2(self._panel_w, oh, pinned, pose12, buf.tobytes())
        self.link.post(msg, slot)

    def _preview_loop(self) -> None:
        """Browser pictures, made on a thread of their own so that watching them does not slow the headset's view."""
        import cv2

        while not self.procs.stop_event.is_set():
            with self._preview_cv:
                self._preview_cv.wait_for(lambda: self._preview_job is not None, timeout=0.5)
                job = self._preview_job
            if job is None:
                continue
            try:
                raw, g_out, gs, ab, tune, bgr = job
                if bgr is None:
                    if g_out is None:
                        g_out = cv2.remap(raw, *self.out_maps, cv2.INTER_LINEAR)
                        g_out = stretch_contrast(g_out, tune["contrast"], dict(self._levels))
                    bgr = self._finish(g_out, gs, ab, tune["sharp"])
                ok, jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    with self._jpeg_cv:
                        self._jpeg = jpg.tobytes()
                        self._jpeg_n += 1
                        self._jpeg_cv.notify_all()
            except Exception as exc:
                self._trouble("preview", exc)
            with self._preview_cv:
                self._preview_job = None

    # --- Status ---

    def stats_dict(self) -> dict[str, Any]:
        s = self._state
        T = dict(self._times)
        frame = self._frame
        panel_str = f"{s['panel_fps']:.0f}/s" if s["panel_fps"] >= 0 else "n/a"
        names = ("straighten", "follow", "memory", "edges", "steady", "picture", "panel", "left wait", "left eye")
        parts = ", ".join(f"{k} {T[k]:.1f}" for k in names if k in T)
        disp = (
            f"display {s['disp_fps']:.0f} fps made, {panel_str} to headset, {T.get('total', 0):.0f} ms ({parts}), "
            f"{T.get('behind', 0):.0f} ms behind; pose {s['pose_fps']:.0f}/s (off {s['pose_age']:.1f} ms)"
        )
        if self.stereo:
            disp += f"; stereo gap {self.left_frames.gap_ms:.1f} ms, {self.left_frames.mispairs} mispairs"
        if self.cfg.fovea_enabled:
            disp += f"; gaze {s['gaze_fps']:.0f}/s, {self.fovea.count} fovea ({self.fovea.status})"

        out: dict[str, Any] = {
            "model": s["model_name"],
            "gpu_compose": s["path"].startswith("GPU"),
            "path": s["path"],
            "paused": self._paused,
            "resting": self.gate.resting,
            "novel": round(self.gate.novel * 100, 1),
            "cam_fps": s["cam_fps"],
            "ans_fps": s["ans_fps"],
            "model_ms": s["model_ms"],
            "answers": s["answers"],
            "frames": frame.seq if frame else 0,
            "dropped": s["dropped"],
            "colorless": s["colorless"],
            "problem": "; ".join(f"{k}: {v}" for k, v in dict(self._problems).items()),
            "things": s["things"],
            "things_ms": s["things_ms"],
            "remote": self.remote.status_text if self.remote is not None else "off",
            "answer_ms": {k: round(v, 1) for k, v in dict(self._ctimes).items()},
            "memory": round(self.memory.filled() * 100) if self.memory is not None else -1,
            "age": time.monotonic() - frame.arrived if frame else -1,
            "disp": disp,
            "delivery": s["delivery"],
        }
        if self.cfg.fovea_enabled:
            out["fovea"] = {
                "n": self.fovea.count,
                "what": self.fovea.status,
                "rect": self.fovea.rect,
                "ms": self.fovea.ms,
                "combine_ms": self.fovea.combine_ms,
                "gaze_fps": round(s["gaze_fps"], 1),
            }
        return out

    def start_threads(self) -> None:
        for name, target in (
            ("reader", self._reader_loop),
            ("colorer", self._colorer_loop),
            ("composer", self._composer_loop),
            ("outliner", self._outliner_loop),
        ):
            threading.Thread(target=target, daemon=True, name=name).start()

    def run(self) -> None:
        self.procs.install_signal_handlers()
        rest = (self.all_cores - set(self.cfg.model_cores)) or self.all_cores
        _pin_cores(rest, self.all_cores, "helper threads")
        self.start_threads()

        server = None
        try:
            server = make_http_server(self, self.cfg.port, self.web_key, self.cfg.bind)
            print(f"status page: {web_url(self.cfg.port, self.web_key)}  (Ctrl+C to stop)", flush=True)
        except OSError as exc:
            print(f"no status page: port {self.cfg.port}: {exc}", flush=True)
        try:
            if server is not None:
                server.serve_forever()
            else:
                self.procs.stop_event.wait()
        except KeyboardInterrupt:
            print("stopped", flush=True)
        finally:
            self.procs.terminate_all()
            if server is not None:
                server.server_close()


class _Rate:
    """Events per second, refreshed every 2 s."""

    def __init__(self) -> None:
        self._t0 = time.monotonic()
        self._n = 0
        self._rate = 0.0

    def count(self, now: float) -> float:
        self._n += 1
        if now - self._t0 >= 2.0:
            self._rate = self._n / (now - self._t0)
            self._t0, self._n = now, 0
        return self._rate


def main(argv: list[str] | None = None) -> None:
    cfg = Config.from_env(argv=sys.argv[1:] if argv is None else argv)
    FrameTintPipeline(cfg).run()
