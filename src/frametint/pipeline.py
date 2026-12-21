"""Main Frame Tint v2 pipeline orchestrating cameras, models, memory, composition, and overlay."""

from __future__ import annotations

import collections
import os
import shutil
import subprocess
import sys
import threading
import time
from typing import Any

from .color_ops import (
    Regions,
    SteadyFilter,
    apply_levels_lut,
    apply_vivid,
    guided_filter,
    guided_upsample,
    lab_to_bgr,
    paint_things,
    smoothstep,
    stretch_contrast,
)
from .config import Config, TuneState
from .geometry import (
    PoseBuffer,
    focal_length,
    load_calibration,
    make_left_maps,
    make_right_maps,
    rotation_homography,
)
from .ipc import (
    CAP_GPU_COMPOSE,
    OVERLAY_REC_SIZE,
    ProcessManager,
    pack_ftl1,
    pack_fts1,
    pack_ftv2,
    parse_overlay_record,
    unpack_ftg1_header,
)
from .memory import ColorFollower, ColorMemory, FoveaPlanner, ThingTracker
from .models import FastSAMSegmenter, MnnColorizer, MnnFastSAMSegmenter, OnnxColorizer, RemoteColorizer
from .web import make_http_server, save_tune_to_conf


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


class LeftEyeWorker:
    """Rectifies the left camera and warps the right eye's previous colors onto it on its own core."""

    def __init__(self, left_maps, ow: int, oh: int, cores: tuple[int, ...], all_cores: set[int]) -> None:
        import cv2

        self._maps = left_maps
        self._ow, self._oh = ow, oh
        self._cores = cores
        self._all_cores = all_cores
        self._cv = threading.Condition()
        self._job = None
        self.done = threading.Event()
        self.result_bgr = None
        self.result_gray = None
        self.result_ab = None
        self._dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        self._grid = None

    def ask(self, raw_l, stereo_src, need_bgr: bool, degrain: bool, contrast: float, levels_snap: dict[str, float | None]) -> None:
        self.done.clear()
        with self._cv:
            self._job = (raw_l, stereo_src, need_bgr, degrain, contrast, levels_snap)
            self._cv.notify()

    def run(self, stop_event: threading.Event, tick_fn) -> None:
        _pin_cores(self._cores, self._all_cores, "left eye")
        while not stop_event.is_set():
            with self._cv:
                self._cv.wait_for(lambda: self._job is not None or stop_event.is_set(), timeout=0.5)
                if stop_event.is_set() or self._job is None:
                    continue
                raw_l, src, need_bgr, degrain, contrast, levels_snap = self._job
                self._job = None
            try:
                t0 = time.perf_counter()
                self._process(raw_l, src, need_bgr, degrain, contrast, levels_snap)
                tick_fn("left eye", t0)
            except Exception as exc:
                print(f"left eye problem: {type(exc).__name__}: {exc}", flush=True)
                self.result_bgr = None
                self.result_gray = None
                self.result_ab = None
            self.done.set()

    def _process(self, raw_l, src, need_bgr: bool, degrain: bool, contrast: float, levels_snap: dict[str, float | None]) -> None:
        import cv2
        import numpy as np

        lo = cv2.remap(raw_l, self._maps[0], self._maps[1], cv2.INTER_LINEAR)
        lo_flow = lo
        if degrain:
            lo = cv2.medianBlur(lo, 3)
        if contrast > 0.0:
            lo = apply_levels_lut(lo, contrast, levels_snap.get("lo"), levels_snap.get("hi"))
        self.result_gray = lo
        if src is None:
            self.result_ab = None
            self.result_bgr = cv2.cvtColor(lo, cv2.COLOR_GRAY2BGR) if need_bgr else None
            return
        ab, gs = src
        fh, fw = gs.shape
        if self._grid is None or self._grid[0].shape != gs.shape:
            self._grid = np.meshgrid(np.arange(fw, dtype=np.float32), np.arange(fh, dtype=np.float32))
        ls = cv2.resize(lo_flow, (fw, fh), interpolation=cv2.INTER_AREA)
        fl = self._dis.calc(ls, gs, None)
        ab_w = cv2.remap(ab, self._grid[0] + fl[..., 0], self._grid[1] + fl[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        ab_w = guided_filter(ab_w, ls, 3, 0.002)
        self.result_ab = ab_w
        if need_bgr:
            ab_full = cv2.resize(ab_w, (self._ow, self._oh), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1)
            self.result_bgr = lab_to_bgr(lo, ab_full)
        else:
            self.result_bgr = None


class FrameTintPipeline:
    """Coordinates camera readers, colorization, spatial memory, segmentation, and display."""

    TH = (10.0, 28.0)

    def __init__(self, cfg: Config, here: str = __file__) -> None:
        import cv2
        import numpy as np

        self.cfg = cfg
        self.here = os.path.dirname(os.path.abspath(here))
        self.tune = TuneState.from_config(cfg)
        self.procs = ProcessManager()
        cv2.setNumThreads(cfg.cv_threads)

        try:
            self.all_cores = set(os.sched_getaffinity(0))
        except Exception:
            self.all_cores = set(range(os.cpu_count() or 8))

        self.cal = load_calibration([os.path.join(self.here, "device_config.json")])
        self.model_maps = make_right_maps(self.cal, cfg.camera_index, cfg.model_width, cfg.model_height, cfg.view_deg)
        self.view_maps = make_right_maps(self.cal, cfg.camera_index, cfg.work_width, cfg.work_height, cfg.view_deg)
        self.out_maps = (
            self.view_maps
            if cfg.out_width == cfg.work_width
            else make_right_maps(self.cal, cfg.camera_index, cfg.out_width, cfg.out_height, cfg.view_deg)
        )

        self.stereo = cfg.stereo
        self.left_maps = None
        if self.stereo:
            try:
                self.left_maps = make_left_maps(self.cal, cfg.camera_index, cfg.out_width, cfg.out_height, cfg.view_deg)
            except Exception as exc:
                print(f"stereo off: could not set up left camera ({type(exc).__name__}: {exc})", flush=True)
                self.stereo = False

        # Shared memory (3 slots) for both mono and stereo — avoids multi-MB pipe copies!
        self.shm = None
        shm_w = 2 * cfg.out_width if self.stereo else cfg.out_width
        if cfg.use_overlay:
            try:
                self.shm = np.memmap(cfg.shm_path, dtype=np.uint8, mode="w+", shape=(3, cfg.out_height, shm_w, 4))
                self.shm[..., 3] = 255
            except Exception as exc:
                print(f"no shared memory ({type(exc).__name__}: {exc}); using pipe", flush=True)
                self.shm = None

        self.eye_shift = (
            int(round((cfg.ipd / 2.0) / (2.0 * cfg.dist * np.tan(np.radians(cfg.view_deg / 2.0)) * cfg.scale) * cfg.out_width))
            if self.stereo
            else 0
        )

        self.vf = focal_length(cfg.work_width, cfg.view_deg)
        self.memory = ColorMemory(cfg.work_width, cfg.work_height, self.vf) if cfg.memory_enabled else None
        self.follower = ColorFollower(cfg.work_width, cfg.work_height, self.vf)
        self.fovea = FoveaPlanner(cfg.model_width, cfg.model_height, cfg.work_width, cfg.work_height, cfg.view_deg, cfg.fovea_deg)
        self.steady_filter = SteadyFilter()
        self.regions = Regions(self.follower.w, self.follower.h)
        self.things: ThingTracker | None = None
        self.remote = RemoteColorizer(cfg.remote_addr) if cfg.remote_addr else None

        self.poses = PoseBuffer(maxlen=256, max_age=0.25)
        self._left_q: collections.deque = collections.deque(maxlen=8)
        self._left_lock = threading.Lock()
        self._stereo_src = None
        self._levels: dict[str, float | None] = {"lo": None, "hi": None}

        # Synchronized pipeline state & metrics
        self._lock = threading.Lock()
        self._state: dict[str, Any] = {
            "paused": False,
            "raw": None,
            "pose": None,
            "mem": False,
            "seq": 0,
            "frames": 0,
            "ab": None,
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
            "problem": "",
            "last": 0.0,
            "shown": 0,
            "things": -1,
            "things_ms": 0.0,
            "ts": 0.0,
            "mispairs": 0,
            "pair_ms": 0.0,
            "gaze": None,
            "gpu_compose": False,
            "delivery": None,
        }
        self._times: dict[str, float] = {}
        self._ctimes: dict[str, float] = {}

        # Ack tracking & browser MJPEG stream
        self._ack_cv = threading.Condition()
        self._ack_n = 0
        self._jpeg_cv = threading.Condition()
        self._jpeg: bytes | None = None
        self._jpeg_n = 0
        self._viewers = 0

        # Async memory writer
        self._mem_cv = threading.Condition()
        self._mem_job = None

    def _tick(self, name: str, t0: float) -> float:
        ms = (time.perf_counter() - t0) * 1000.0
        self._times[name] = ms if name not in self._times else self._times[name] * 0.9 + ms * 0.1
        return time.perf_counter()

    def _ctick(self, name: str, t0: float) -> float:
        ms = (time.perf_counter() - t0) * 1000.0
        self._ctimes[name] = ms if name not in self._ctimes else self._ctimes[name] * 0.8 + ms * 0.2
        return time.perf_counter()

    def add_viewer(self, delta: int) -> None:
        with self._lock:
            self._viewers = max(0, self._viewers + delta)

    def wait_jpeg(self, last_n: int, timeout: float = 5.0) -> tuple[bytes | None, int]:
        with self._jpeg_cv:
            self._jpeg_cv.wait_for(lambda: self._jpeg_n != last_n or self.procs.stop_event.is_set(), timeout=timeout)
            return self._jpeg, self._jpeg_n

    # --- Thread 1: Camera Readers ---

    def _reader_loop(self) -> None:
        import numpy as np

        if self.cfg.stdin_mode:
            src = sys.stdin.buffer
        else:
            try:
                proc = subprocess.Popen(list(self.cfg.grab_cmd), stdout=subprocess.PIPE, cwd=self.here)
                self.procs.register(proc)
                src = proc.stdout
            except Exception as exc:
                self._state["problem"] = f"could not start frame grabber: {exc}"
                return

        t0, n0 = time.time(), 0
        while not self.procs.stop_event.is_set():
            hd = src.read(24)
            parsed = unpack_ftg1_header(hd)
            if parsed is None:
                self._state["problem"] = "frame grabber stopped or sent unexpected data"
                return
            w, h, _seq, ts = parsed
            buf = src.read(w * h)
            if len(buf) < w * h:
                self._state["problem"] = "frame grabber stopped mid-frame"
                return
            now = time.time()
            target_t = now - self.cfg.pose_lag
            pose = self.poses.sample_at(target_t)
            pose_age_ms = (target_t - pose[0]) * 1000.0 if pose is not None else 250.0
            frame = np.frombuffer(buf, np.uint8).reshape(h, w)
            with self._lock:
                self._state["raw"] = frame
                self._state["ts"] = ts
                self._state["pose"] = pose
                self._state["pose_age"] = self._state["pose_age"] * 0.9 + 0.1 * pose_age_ms
                self._state["frames"] += 1
                self._state["seq"] = self._state["frames"]
                self._state["last"] = now
            n0 += 1
            if now - t0 >= 2.0:
                self._state["cam_fps"] = n0 / (now - t0)
                t0, n0 = now, 0

    def _reader_left_loop(self) -> None:
        import numpy as np

        while not self.procs.stop_event.is_set():
            try:
                proc = subprocess.Popen(list(self.cfg.grab_left_cmd), stdout=subprocess.PIPE, cwd=self.here)
                self.procs.register(proc)
                src = proc.stdout
            except Exception as exc:
                print(f"left camera: could not start grabber ({exc}); mirroring right eye", flush=True)
                return
            while not self.procs.stop_event.is_set():
                hd = src.read(24)
                parsed = unpack_ftg1_header(hd)
                if parsed is None:
                    break
                w, h, _seq, ts = parsed
                buf = src.read(w * h)
                if len(buf) < w * h:
                    break
                frame = np.frombuffer(buf, np.uint8).reshape(h, w)
                with self._left_lock:
                    self._left_q.append((ts, frame))
            if not self.procs.stop_event.is_set():
                print("left camera grabber stopped; retrying in 5 s", flush=True)
                time.sleep(5.0)

    def _left_partner(self, ts_r: float):
        give_up = time.time() + 0.014
        while not self.procs.stop_event.is_set():
            with self._left_lock:
                q = list(self._left_q)
            best = min(q, key=lambda x: abs(x[0] - ts_r)) if q else None
            if best is not None and abs(best[0] - ts_r) < 0.012:
                return best
            if (q and q[-1][0] > ts_r + 0.012) or time.time() > give_up:
                return best
            time.sleep(0.001)
        return None

    # --- Thread 2: Overlay Reader (poses, gaze, acks, toggle, quit, caps, diagnostics) ---

    def _overlay_reader_loop(self, ovl: subprocess.Popen) -> None:
        import numpy as np

        ack_w, ack_t = 0, time.time()
        pose_w, gaze_w, pose_t = 0, 0, time.time()
        while not self.procs.stop_event.is_set():
            raw = ovl.stdout.read(OVERLAY_REC_SIZE)
            if len(raw) < OVERLAY_REC_SIZE:
                return
            rec = parse_overlay_record(raw)
            if rec is None:
                continue
            now = time.time()
            if rec.kind == "ack":
                with self._ack_cv:
                    self._ack_n += 1
                    self._ack_cv.notify_all()
                ack_w += 1
                if now - ack_t >= 2.0:
                    self._state["panel_fps"] = ack_w / (now - ack_t)
                    ack_t, ack_w = now, 0
            elif rec.kind == "quit":
                print("Quit pressed in dashboard: shutting down Frame Tint cleanly", flush=True)
                self.procs.terminate_all()
                os._exit(0)
            elif rec.kind == "toggle":
                self._state["paused"] = not rec.on
                print("Frame Tint is now", "PAUSED (hidden)" if not rec.on else "ON", flush=True)
            elif rec.kind == "caps":
                gpu_ok = bool(rec.caps & CAP_GPU_COMPOSE) and self.cfg.gpu_compose and self.shm is not None
                self._state["gpu_compose"] = gpu_ok
                print(f"overlay capabilities: gpu_compose={'ON' if gpu_ok else 'OFF'}", flush=True)
            elif rec.kind == "diag":
                self._state["delivery"] = rec.diag
            elif rec.kind == "tune" and rec.tune is not None:
                self._handle_dash_tune(*rec.tune)
            elif rec.kind == "gaze":
                ok, gx, gy = rec.gaze
                self._state["gaze"] = (now, ok, gx, gy)
                if ok:
                    gaze_w += 1
            elif rec.kind == "pose":
                m = np.array(rec.pose, dtype=np.float64).reshape(3, 4)
                self.poses.push(now, m[:, :3], m[:, 3])
                pose_w += 1
                if now - pose_t >= 2.0:
                    dt = now - pose_t
                    self._state["pose_fps"] = pose_w / dt
                    self._state["gaze_fps"] = gaze_w / dt
                    pose_t, pose_w, gaze_w = now, 0, 0

    def _handle_dash_tune(self, action: int, val: float) -> None:
        models_dir = os.path.join(self.cfg.root, "models")
        conf_path = os.path.expanduser("~/.config/frametint/frametint.conf")
        if action == 1:
            self.tune.apply_query({"vivid": [str(val)]}, models_dir)
        elif action == 2:
            self.tune.apply_query({"balance": [str(val)]}, models_dir)
        elif action == 3:
            self.tune.apply_query({"steady": [str(val)]}, models_dir)
        elif action == 4:
            self.tune.apply_query({"remote": ["1" if val > 0.5 else "0"]}, models_dir)
        elif action == 5:
            self.tune.apply_query({"fovea": ["1" if val > 0.5 else "0"]}, models_dir)
        elif action == 6:
            self.tune.apply_query({"solid": ["1" if val > 0.5 else "0"]}, models_dir)
        elif action == 7:
            presets = {
                0: {"vivid": ["1.8"], "balance": ["0.75"], "steady": ["0.25"]},
                1: {"vivid": ["2.5"], "balance": ["0.65"], "steady": ["0.40"]},
                2: {"vivid": ["1.6"], "balance": ["0.90"], "steady": ["0.20"]},
            }
            p = presets.get(int(round(val)))
            if p:
                self.tune.apply_query(p, models_dir)
        elif action == 8 and os.path.isdir(models_dir):
            files = sorted(f for f in os.listdir(models_dir) if f.endswith((".onnx", ".mnn")) and "fastsam" not in f.lower())
            if files:
                cur = self.tune.snapshot()["model"]
                idx = files.index(cur) if cur in files else 0
                nxt = files[(idx + (1 if val >= 0 else -1)) % len(files)]
                self.tune.apply_query({"model": [nxt]}, models_dir)
                print(f"dashboard: switched model to {nxt}", flush=True)
        elif action == 9:
            try:
                save_tune_to_conf(self.tune.snapshot(), conf_path)
                print("dashboard: saved settings to frametint.conf", flush=True)
            except Exception as exc:
                print(f"dashboard: could not save config: {exc}", flush=True)

    # --- Thread 3: Colorizer & Memory Writer ---

    def _mem_writer_loop(self) -> None:
        while not self.procs.stop_event.is_set():
            with self._mem_cv:
                self._mem_cv.wait_for(lambda: self._mem_job is not None or self.procs.stop_event.is_set(), timeout=0.5)
                if self.procs.stop_event.is_set() or self._mem_job is None:
                    continue
                job, self._mem_job = self._mem_job, None
            t0 = time.perf_counter()
            self.memory.write(*job)
            self._ctick("memory", t0)

    def _colorer_loop(self) -> None:
        import cv2
        import numpy as np

        active = _pin_cores(self.cfg.model_cores, self.all_cores, "color model")
        threads = max(1, len(active))
        loaded_name: str | None = None
        local_model: OnnxColorizer | None = None
        last_seq = 0
        t0, n0 = time.time(), 0
        cast = None
        last_full = None
        n_ans = 0
        mem_thread_started = False

        while not self.procs.stop_event.is_set():
            if self._state["paused"]:
                time.sleep(0.1)
                continue

            tune = self.tune.snapshot()
            want_model = tune["model"]
            if want_model != loaded_name:
                try:
                    path = self.cfg.model_file(want_model, self.here)
                    if path.endswith(".mnn"):
                        local_model = MnnColorizer(path, self.cfg.root, use_vulkan=self.cfg.model_vulkan, threads=threads)
                    else:
                        local_model = OnnxColorizer(path, threads=threads, model_type=self.cfg.model_type)
                    loaded_name = want_model
                    self._state["model_name"] = local_model.name
                    cast = None
                except Exception as exc:
                    print(f"could not load model {want_model}: {exc}", flush=True)
                    if loaded_name is None:
                        self._state["problem"] = f"could not load color model {want_model}: {exc}"
                        return
                    self.tune.model = loaded_name
                    continue

            with self._lock:
                raw, seq, pose = self._state["raw"], self._state["seq"], self._state["pose"]
            if raw is None or seq == last_seq:
                time.sleep(0.005)
                continue
            last_seq = seq
            tc = time.perf_counter()

            g = cv2.remap(raw, self.model_maps[0], self.model_maps[1], cv2.INTER_LINEAR)
            rect = None
            if (
                self.cfg.fovea_enabled
                and tune["fovea"]
                and pose is not None
                and last_full is not None
                and n_ans % self.cfg.fovea_every == self.cfg.fovea_every - 1
            ):
                rect = self.fovea.crop_rect(pose[1], self._state["gaze"], self.poses.latest(), time.time())
            view = g if rect is None else g[rect[1] : rect[1] + rect[2], rect[0] : rect[0] + rect[2]]

            res = self.remote.colorize(view) if (self.remote is not None and tune["remote"]) else None
            if res is None:
                res = local_model.colorize(view, apply_contrast=tune["model_contrast"])

            ab, x_small, ms = res.ab, res.gray_small, res.ms
            n_ans += 1
            tc = self._ctick("model", tc)

            # White balance (smoothed & clamped median chroma removal on whole-view frames)
            if tune["balance"] > 0.0:
                ok = x_small[::4, ::4] > 0.03
                if rect is None and ok.sum() > 100:
                    med = np.clip(
                        np.array([np.median(ab[0][::4, ::4][ok]), np.median(ab[1][::4, ::4][ok])], np.float32),
                        -25.0,
                        25.0,
                    )
                    cast = med if cast is None else cast * 0.7 + med * 0.3
                if cast is not None:
                    ab = ab - (tune["balance"] * cast)[:, None, None]

            pw, ph = self.cfg.work_width, self.cfg.work_height
            gs = cv2.resize(g, (pw, ph), interpolation=cv2.INTER_AREA)
            weight = None
            if rect is None:
                small = np.stack([
                    cv2.resize(ab[0], (pw, ph), interpolation=cv2.INTER_AREA),
                    cv2.resize(ab[1], (pw, ph), interpolation=cv2.INTER_AREA),
                ])
                if pose is not None:
                    last_full = (small, pose[1].copy())
            else:
                tf = time.perf_counter()
                small, mask = self.fovea.combine(ab, rect, last_full, pose[1])
                weight = 0.3 + 1.7 * mask
                self.fovea.count += 1
                self.fovea.ms = round(ms)
                self.fovea.combine_ms = round((time.perf_counter() - tf) * 1000.0)
            tc = self._ctick("prepare", tc)

            if self.memory is not None and pose is not None:
                if not mem_thread_started:
                    mem_thread_started = True
                    threading.Thread(target=self._mem_writer_loop, daemon=True, name="mem_writer").start()
                with self._mem_cv:
                    self._mem_job = (small, gs, pose[1], weight)
                    self._mem_cv.notify()

            if rect is None or self.memory is None or pose is None:
                self.follower.update(small, gs, None if pose is None else pose[1])

            with self._lock:
                self._state["mem"] = self.memory is not None and pose is not None
                prev_ab = self._state["ab"]
                sm = self.cfg.answer_smooth
                self._state["ab"] = small if prev_ab is None else prev_ab * sm + small * (1.0 - sm)
                self._state["answers"] += 1
                self._state["model_ms"] = ms
            self._ctick("finish", tc)

            n0 += 1
            now = time.time()
            if now - t0 >= 4.0:
                self._state["ans_fps"] = n0 / (now - t0)
                t0, n0 = now, 0

    # --- Thread 4: Object Outliner (FastSAM) ---

    def _outliner_loop(self) -> None:
        import cv2

        if not self.cfg.things_enabled or not self.cfg.snap_enabled:
            return
        seg = None
        active = _pin_cores(self.cfg.things_cores, self.all_cores, "outline model")
        # Prefer MNN Vulkan FastSAM (~17.6 ms on Adreno 750 GPU) when fastsam.mnn + libftmnn.so are present.
        mnn_path = self.cfg.model_file(self.cfg.things_model if self.cfg.things_model.endswith(".mnn") else "fastsam.mnn", self.here)
        if os.path.exists(mnn_path):
            try:
                seg = MnnFastSAMSegmenter(mnn_path, self.cfg.root, use_vulkan=self.cfg.things_vulkan, threads=max(1, len(active)))
            except Exception as exc:
                print(f"MNN outline model unavailable ({type(exc).__name__}: {exc}); falling back to ONNX", flush=True)
        if seg is None:
            path = self.cfg.model_file(self.cfg.things_model, self.here)
            try:
                seg = FastSAMSegmenter(path, threads=max(1, len(active)))
            except Exception as exc:
                print(f"no outline model ({type(exc).__name__}: {exc}); colors follow edges only", flush=True)
                return

        tracker = ThingTracker(self.follower.w, self.follower.h)
        self.things = tracker
        last_seq = 0
        while not self.procs.stop_event.is_set():
            if self._state["paused"]:
                time.sleep(0.1)
                continue
            with self._lock:
                raw, seq, pose = self._state["raw"], self._state["seq"], self._state["pose"]
            if raw is None or seq == last_seq:
                time.sleep(0.01)
                continue
            last_seq = seq
            t0 = time.perf_counter()
            g = cv2.remap(raw, self.view_maps[0], self.view_maps[1], cv2.INTER_LINEAR)
            lab, n_things = seg.label_map(g, tracker.w, tracker.h)
            tracker.update(lab, cv2.resize(g, (tracker.w, tracker.h), interpolation=cv2.INTER_AREA), None if pose is None else pose[1])
            dt = time.perf_counter() - t0
            self._state["things"] = n_things
            self._state["things_ms"] = dt * 1000.0
            rem = self.cfg.things_every - dt
            if rem > 0:
                time.sleep(rem)

    # --- Thread 5: Overlay Sender & Composer ---

    def _start_overlay(self) -> subprocess.Popen | None:
        if not self.cfg.overlay_cmd:
            return None
        exe = self.cfg.overlay_cmd[0]
        if not (os.path.exists(exe) or shutil.which(exe)):
            print("no in-headset panel (ftoverlay not built); browser preview only", flush=True)
            return None
        import numpy as np

        width = 2.0 * self.cfg.dist * np.tan(np.radians(self.cfg.view_deg / 2.0)) * self.cfg.scale
        cmd = (
            list(self.cfg.overlay_cmd)
            + [f"{width:.3f}", f"{self.cfg.dist:.3f}", f"{self.cfg.alpha:.3f}", "poses"]
            + (["sbs"] if self.stereo else [])
            + (["gaze"] if self.cfg.fovea_enabled else [])
        )
        env = dict(os.environ, FT_TEXEL=self.cfg.texel_aspect)
        if self.shm is not None:
            env["FT_SHM"] = self.cfg.shm_path

        rest_cores = (self.all_cores - set(self.cfg.model_cores) - set(self.cfg.display_cores)) or self.all_cores

        def _preexec():
            try:
                os.sched_setaffinity(0, rest_cores)
            except Exception:
                pass

        try:
            ovl = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, cwd=self.here, env=env, preexec_fn=_preexec)
            self.procs.register(ovl)
            threading.Thread(target=self._overlay_reader_loop, args=(ovl,), daemon=True, name="overlay_reader").start()
            return ovl
        except Exception as exc:
            print(f"could not start in-headset panel: {exc}", flush=True)
            return None

    def _blend_colors(self, gray_work, R, tune: dict[str, Any], guide_out=None):
        """Return working-res (fh, fw, 2) float32 Lab a,b plus optional upsampled (2, OH, OW)."""
        import cv2
        import numpy as np

        t0 = time.perf_counter()
        gs = cv2.resize(gray_work, (self.follower.w, self.follower.h), interpolation=cv2.INTER_AREA)
        fresh, miss = self.follower.render(gs, R)
        atten = 0.25 if tune["solid"] else 0.5
        fresh = fresh * (1.0 - atten * smoothstep(miss.astype(np.float32), 30, 80))[..., None]
        t0 = self._tick("follow", t0)

        if self.memory is not None and self._state["mem"] and R is not None:
            mab, mL, c = self.memory.read(R)
            gq = cv2.GaussianBlur(cv2.resize(gs, (mL.shape[1], mL.shape[0]), interpolation=cv2.INTER_AREA), (0, 0), 1.5).astype(np.float32)
            wm = c * (1.0 - smoothstep(np.abs(gq - mL), self.TH[0], self.TH[1]))
            wm = cv2.resize(cv2.GaussianBlur(wm, (0, 0), 1.0), (self.follower.w, self.follower.h), interpolation=cv2.INTER_LINEAR)[..., None]
            mab = cv2.resize(np.ascontiguousarray(mab.transpose(1, 2, 0)), (self.follower.w, self.follower.h), interpolation=cv2.INTER_LINEAR)
            fresh = mab * wm + fresh * (1.0 - wm)
        t0 = self._tick("memory", t0)

        if self.cfg.snap_enabled:
            fresh = np.ascontiguousarray(fresh, dtype=np.float32)
            th = self.things
            if th is not None and th.cur is not None:
                pl = self.regions.labels(gs)
                R0 = th.cur[2]
                Hm = rotation_homography(self.follower.K, self.follower.Ki, R0, R) if (R is not None and R0 is not None) else None
                fresh = guided_filter(paint_things(fresh, pl, self.regions.n, th.carry(gs, Hm), solid=tune["solid"]), gs, 2, 0.0008)
            else:
                flat, _ = self.regions.flatten(fresh, gs, solid=tune["solid"])
                fresh = guided_filter(flat, gs, 3, 0.001)
        t0 = self._tick("edges", t0)

        fresh = apply_vivid(fresh, tune["vivid"])
        t0 = self._tick("vivid", t0)

        if tune["steady"] < 1.0:
            fresh = self.steady_filter.apply(fresh, gs, R, self.follower.K, self.follower.Ki, tune["steady"])
            t0 = self._tick("steady", t0)

        self._stereo_src = (np.ascontiguousarray(fresh, dtype=np.float32), gs)
        return fresh, gs, t0

    def _panel_sender_loop(self, box: dict[str, Any], box_cv: threading.Condition) -> None:
        while not self.procs.stop_event.is_set():
            with box_cv:
                box_cv.wait_for(lambda: box["msg"] is not None or box["ovl"] is None or self.procs.stop_event.is_set(), timeout=0.5)
                if self.procs.stop_event.is_set() or box["ovl"] is None:
                    return
                if box["msg"] is None:
                    continue
                msg, box["msg"] = box["msg"], None
                k, box["pend"] = box["pend"], -1
                if k >= 0:
                    box["flight"] = k
            try:
                n = self._ack_n
                box["ovl"].stdin.write(msg)
                box["ovl"].stdin.flush()
                if k >= 0:
                    with self._ack_cv:
                        self._ack_cv.wait_for(lambda: self._ack_n != n or self.procs.stop_event.is_set(), timeout=0.5)
            except (BrokenPipeError, OSError):
                print("in-headset panel stopped; continuing with browser preview", flush=True)
                box["ovl"] = None
                return

    def _composer_loop(self) -> None:
        import cv2
        import numpy as np

        ovl = self._start_overlay()
        box: dict[str, Any] = {"ovl": ovl, "msg": None, "pend": -1, "flight": -1}
        box_cv = threading.Condition()
        if ovl is not None:
            try:
                import fcntl
                fcntl.fcntl(ovl.stdin.fileno(), 1031, 1 << 20)
            except Exception:
                pass
            threading.Thread(target=self._panel_sender_loop, args=(box, box_cv), daemon=True, name="panel_sender").start()

        left_worker = None
        sbs_fallback = None
        if self.stereo and ovl is not None:
            left_worker = LeftEyeWorker(self.left_maps, self.cfg.out_width, self.cfg.out_height, self.cfg.left_cores, self.all_cores)
            threading.Thread(target=left_worker.run, args=(self.procs.stop_event, self._tick), daemon=True, name="left_eye").start()
            threading.Thread(target=self._reader_left_loop, daemon=True, name="reader_left").start()
            sbs_fallback = np.zeros((self.cfg.out_height, 2 * self.cfg.out_width, 4), np.uint8)
            sbs_fallback[..., 3] = 255
            print(f"stereo enabled: each eye {self.cfg.out_width}x{self.cfg.out_height}, shift {self.eye_shift} px", flush=True)

        _pin_cores(self.cfg.display_cores, self.all_cores, "display")
        ow, oh = self.cfg.out_width, self.cfg.out_height
        pw, ph = self.cfg.work_width, self.cfg.work_height
        last_seq = 0
        f0, fn = time.time(), 0

        while not self.procs.stop_event.is_set():
            if self._state["paused"]:
                time.sleep(0.1)
                continue
            with self._lock:
                raw = self._state["raw"]
                seq = self._state["seq"]
                ab_fallback = self._state["ab"]
                pose = self._state["pose"]
                arrived = self._state["last"]
                ts_r = self._state["ts"]
                viewers = self._viewers
                gpu_compose = self._state["gpu_compose"]
            if raw is None or seq == last_seq:
                time.sleep(0.003)
                continue
            last_seq = seq
            tune = self.tune.snapshot()
            use_gpu_path = gpu_compose and self.shm is not None and not tune["sharp"] and self.follower.ans is not None

            asked = False
            if left_worker is not None:
                pr = self._left_partner(ts_r)
                if pr is not None:
                    gap = abs(pr[0] - ts_r) * 1000.0
                    self._state["pair_ms"] = self._state["pair_ms"] * 0.9 + gap * 0.1
                    if gap >= 12.0:
                        self._state["mispairs"] += 1
                    left_worker.ask(pr[1], self._stereo_src, not use_gpu_path, tune["degrain"], tune["contrast"], dict(self._levels))
                    asked = True

            t_start = t0 = time.perf_counter()
            g = cv2.remap(raw, self.view_maps[0], self.view_maps[1], cv2.INTER_LINEAR)
            g_out = g if ow == pw else cv2.remap(raw, self.out_maps[0], self.out_maps[1], cv2.INTER_LINEAR)
            if tune["degrain"]:
                g_out = cv2.medianBlur(g_out, 3)
            if tune["contrast"] > 0.0:
                g_out = stretch_contrast(g_out, tune["contrast"], self._levels)
            t0 = self._tick("straighten", t0)

            fresh_ab = None
            ab_full = None
            if self.follower.ans is not None:
                fresh_ab, gs, t_after = self._blend_colors(g, None if pose is None else pose[1], tune, g_out)
                if not use_gpu_path or (viewers > 0 and (self._state["shown"] + 1) % 2 == 0):
                    if tune["sharp"]:
                        ab_full = guided_upsample(fresh_ab, gs, g_out).transpose(2, 0, 1)
                    else:
                        ab_full = cv2.resize(fresh_ab, (ow, oh), interpolation=cv2.INTER_LINEAR).transpose(2, 0, 1)
                self._tick("upsize", t_after)
            elif ab_fallback is not None:
                ab_full = np.stack([
                    cv2.resize(ab_fallback[0], (ow, oh), interpolation=cv2.INTER_LINEAR),
                    cv2.resize(ab_fallback[1], (ow, oh), interpolation=cv2.INTER_LINEAR),
                ])
            t0 = self._tick("colors", t0)

            out_bgr = None
            if not use_gpu_path or (viewers > 0 and (self._state["shown"] + 1) % 2 == 0):
                out_bgr = cv2.cvtColor(g_out, cv2.COLOR_GRAY2BGR) if ab_full is None else lab_to_bgr(g_out, ab_full)
            t0 = self._tick("picture", t0)

            ovl_now = box["ovl"]
            if ovl_now is not None:
                try:
                    pm = (
                        np.hstack([pose[1], pose[2][:, None]]).astype(np.float32)
                        if (self.cfg.pin_to_room and pose is not None)
                        else np.zeros((3, 4), np.float32)
                    )
                    pinned = self.cfg.pin_to_room and pose is not None
                    slot = -1
                    if self.shm is not None:
                        with box_cv:
                            slot = next(i for i in (0, 1, 2) if i != box["flight"] and i != box["pend"])

                    if use_gpu_path and slot >= 0:
                        # Compact FTL1 layout in SHM: L (uint8) + ab (uint8 +128) -> Vulkan compute shader
                        fh, fw = fresh_ab.shape[:2]
                        flat = self.shm[slot].ravel()
                        l_bytes = ow * oh
                        ab_bytes = fw * fh * 2
                        flat[:l_bytes] = g_out.ravel()
                        ab_u8 = np.clip(np.round(fresh_ab + 128.0), 0, 255).astype(np.uint8)
                        flat[l_bytes : l_bytes + ab_bytes] = ab_u8.ravel()
                        if left_worker is not None:
                            ok_l = asked and left_worker.done.wait(0.15) and left_worker.result_gray is not None
                            lg = left_worker.result_gray if ok_l else g_out
                            lab_l = left_worker.result_ab if (ok_l and left_worker.result_ab is not None) else fresh_ab
                            off = l_bytes + ab_bytes
                            flat[off : off + l_bytes] = lg.ravel()
                            flat[off + l_bytes : off + l_bytes + ab_bytes] = np.clip(np.round(lab_l + 128.0), 0, 255).astype(np.uint8).ravel()
                        out_w = 2 * ow if self.stereo else ow
                        msg = pack_ftl1(out_w, oh, pinned, pm.tobytes(), slot, fw, fh, self.eye_shift, self.stereo)
                    else:
                        if left_worker is not None:
                            lpic = left_worker.result_bgr if (asked and left_worker.done.wait(0.15)) else None
                            if lpic is None:
                                lpic = out_bgr
                            e = self.eye_shift
                            buf = self.shm[slot] if slot >= 0 else sbs_fallback
                            buf[:, : ow - e] = cv2.cvtColor(lpic, cv2.COLOR_BGR2RGBA)[:, e:]
                            buf[:, ow + e :] = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGBA)[:, : ow - e]
                            pic = buf
                        else:
                            rgba = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGBA)
                            if slot >= 0:
                                self.shm[slot][:] = rgba
                                pic = self.shm[slot]
                            else:
                                pic = rgba
                        if slot >= 0:
                            msg = pack_fts1(pic.shape[1], pic.shape[0], pinned, pm.tobytes(), slot)
                        else:
                            msg = pack_ftv2(pic.shape[1], pic.shape[0], pinned, pm.tobytes(), pic.tobytes())
                    with box_cv:
                        box["msg"] = msg
                        box["pend"] = slot
                        box_cv.notify()
                except Exception as exc:
                    print(f"could not prepare panel picture: {exc}", flush=True)

            self._tick("panel", t0)
            self._tick("total", t_start)
            late = (time.time() - arrived) * 1000.0
            self._times["behind"] = late if "behind" not in self._times else self._times["behind"] * 0.9 + late * 0.1
            fn += 1
            now = time.time()
            if now - f0 >= 2.0:
                self._state["disp_fps"] = fn / (now - f0)
                f0, fn = now, 0
            self._state["shown"] += 1

            if out_bgr is not None and viewers > 0 and self._state["shown"] % 2 == 0:
                ok, jpg = cv2.imencode(".jpg", out_bgr, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ok:
                    with self._jpeg_cv:
                        self._jpeg = jpg.tobytes()
                        self._jpeg_n += 1
                        self._jpeg_cv.notify_all()

    def stats_dict(self) -> dict[str, Any]:
        s = self._state
        T = dict(self._times)
        panel_str = f"{s['panel_fps']:.0f}/s" if s["panel_fps"] >= 0 else "n/a"
        parts = ", ".join(
            f"{k} {T[k]:.0f}"
            for k in ("straighten", "follow", "memory", "edges", "vivid", "steady", "upsize", "picture", "panel", "left eye")
            if k in T
        )
        disp = (
            f"display {s['disp_fps']:.0f} fps made, {panel_str} to headset, {T.get('total', 0):.0f} ms ({parts}), "
            f"{T.get('behind', 0):.0f} ms behind; pose {s['pose_fps']:.0f}/s (off {abs(s['pose_age']):.1f} ms)"
        )
        if self.stereo:
            disp += f"; stereo gap {s['pair_ms']:.1f} ms, {s['mispairs']} mispairs"
        if self.cfg.fovea_enabled:
            disp += f"; gaze {s['gaze_fps']:.0f}/s, {self.fovea.count} fovea ({self.fovea.status})"

        out: dict[str, Any] = {
            "model": s["model_name"],
            "gpu_compose": s["gpu_compose"],
            "cam_fps": s["cam_fps"],
            "ans_fps": s["ans_fps"],
            "model_ms": s["model_ms"],
            "answers": s["answers"],
            "frames": s["frames"],
            "problem": s["problem"],
            "things": s["things"],
            "things_ms": s["things_ms"],
            "remote": self.remote.status_text if self.remote is not None else "off",
            "answer_ms": {k: round(v) for k, v in self._ctimes.items()},
            "memory": round(self.memory.filled() * 100) if (self.memory is not None and s["mem"]) else -1,
            "age": time.time() - s["last"] if s["last"] else -1,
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

    def run(self) -> None:
        self.procs.install_signal_handlers()
        rest = (self.all_cores - set(self.cfg.model_cores)) or self.all_cores
        _pin_cores(rest, self.all_cores, "helper threads")

        for name, target in (
            ("reader", self._reader_loop),
            ("colorer", self._colorer_loop),
            ("composer", self._composer_loop),
            ("outliner", self._outliner_loop),
        ):
            threading.Thread(target=target, daemon=True, name=name).start()

        server = make_http_server(self, self.cfg.port)
        print(f"status page: http://<headset-ip>:{self.cfg.port}  (Ctrl+C to stop)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("stopped", flush=True)
        finally:
            self.procs.terminate_all()
            server.server_close()


def main(argv: list[str] | None = None) -> None:
    cfg = Config.from_env(argv=sys.argv[1:] if argv is None else argv)
    FrameTintPipeline(cfg).run()
