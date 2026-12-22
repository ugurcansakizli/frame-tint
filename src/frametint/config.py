"""Configuration and live-tunable parameters for Frame Tint."""

from __future__ import annotations

import os
import threading
from dataclasses import dataclass, field
from typing import Any, Mapping


def _parse_bool(val: str | None, default: bool) -> bool:
    if val is None:
        return default
    return val.strip().lower() not in ("0", "false", "off", "no", "")


def _parse_cores(val: str | None, default: str) -> tuple[int, ...]:
    raw = default if val is None else val
    return tuple(sorted(int(c.strip()) for c in raw.split(",") if c.strip()))


def default_root(here: str) -> str:
    """Resolve installation root (<ROOT>/bin, <ROOT>/models, etc.)."""
    env_home = os.environ.get("FT_HOME")
    if env_home:
        return env_home
    parent = os.path.dirname(os.path.dirname(os.path.abspath(here)))
    if os.path.isdir(os.path.join(parent, "bin")):
        return parent
    return os.path.expanduser("~/.local/share/frametint")


@dataclass(frozen=True)
class Config:
    """Immutable startup configuration parsed from environment / CLI."""

    root: str
    model: str = "ddcolor-fast2-8bit-256.onnx"
    model_type: str = "auto"  # auto | ddcolor | siggraph17 | rgb
    things_model: str = "fastsam-s.onnx"
    port: int = 8000
    stdin_mode: bool = False

    # Geometry & display
    camera_index: int = 0
    view_deg: float = 115.0
    model_width: int = 960
    model_height: int = 720
    work_width: int = 320  # colors are computed at this size; brightness always comes from the full picture
    work_height: int = 240
    out_width: int = 960
    out_height: int = 720
    scale: float = 1.0
    alpha: float = 1.0
    dist: float = 1.5
    ipd: float = 0.063
    pin_to_room: bool = True
    stereo: bool = True
    use_overlay: bool = True
    gpu_compose: bool = True  # Use Vulkan Lab->RGB shader in ftoverlay when available
    gpu_rectify: bool = True  # ...and straighten the camera picture and set its contrast there too
    model_vulkan: bool = True  # Use Turnip Vulkan GPU for .mnn colorizers (ECCV16 / SIGGRAPH17)
    things_vulkan: bool = False  # Keep FastSAM on MNN ARM82 FP16 CPU so it doesn't stall GPU colorizer/SteamVR

    # Features
    memory_enabled: bool = True
    snap_enabled: bool = True
    things_enabled: bool = True
    things_every: float = 0.2
    adaptive: bool = True  # let the models rest while everything in view already has a color
    idle_every: float = 2.0  # seconds between looks while resting
    pose_lag: float = 0.01  # Tuned from v1 recordings (was 0.02)
    fovea_enabled: bool = False
    fovea_deg: float = 60.0
    fovea_every: int = 2
    remote_addr: str = ""

    # Initial live-tunable values
    vivid: float = 1.8
    balance: float = 0.6
    contrast: float = 1.0
    model_contrast: bool = False
    steady: float = 0.2
    solid: bool = True
    degrain: bool = False
    sharp: bool = False
    outline_mix: float = -1.0  # 1 = one flat color per object, 0 = none; -1 = by model: 1 on the headset, 0.5 from a PC

    # CPU core affinity
    model_cores: tuple[int, ...] = (4, 5, 6, 7)
    display_cores: tuple[int, ...] = (2,)
    left_cores: tuple[int, ...] = (3,)
    things_cores: tuple[int, ...] = (3,)
    cv_threads: int = 1

    # Helper commands & shared memory
    grab_cmd: tuple[str, ...] = ()
    grab_left_cmd: tuple[str, ...] = ()
    overlay_cmd: tuple[str, ...] = ()
    shm_path: str = "/dev/shm/frametint-view"
    texel_aspect: str = "1"

    # Web page
    bind: str = "0.0.0.0"
    web_key: str = ""  # "" = make one, "off" = none

    def model_file(self, name: str, fallback_dir: str = "") -> str:
        if os.path.isabs(name):
            return name
        candidates = [os.path.join(self.root, "models", name)]
        if fallback_dir:
            candidates.append(os.path.join(fallback_dir, name))
        for path in candidates:
            if os.path.exists(path):
                return path
        return candidates[0]

    @classmethod
    def from_env(
        cls,
        env: Mapping[str, str] | None = None,
        argv: list[str] | None = None,
        here: str = __file__,
    ) -> "Config":
        e = os.environ if env is None else env
        args = [] if argv is None else argv

        root = e.get("FT_HOME") or default_root(here)
        cli_model = next((a for a in args if not a.startswith("--")), None)
        model = cli_model or e.get("FT_MODEL", "ddcolor-fast2-8bit-256.onnx")
        stdin_mode = "--stdin" in args

        use_overlay = _parse_bool(e.get("FT_OVERLAY"), True)
        stereo = _parse_bool(e.get("FT_STEREO"), True) and use_overlay

        res_raw = int(e.get("FT_RES", "960"))
        ow = max(640, (res_raw // 32) * 32)  # keeps the height a multiple of 8 too
        oh = ow * 3 // 4

        default_things_cores = "0,1" if stereo else "3"
        grab_default = f"{os.path.join(root, 'bin', 'ftgrab')} 0 0 . 1"
        grab_left_default = f"{os.path.join(root, 'bin', 'ftgrab')} 1 0 . 1"
        overlay_default = os.path.join(root, "bin", "ftoverlay")

        mnn_vk_global = e.get("FT_MNN_VULKAN")
        model_vulkan = _parse_bool(e.get("FT_MODEL_VULKAN", mnn_vk_global), True)
        things_vulkan = _parse_bool(e.get("FT_THINGS_VULKAN"), False)

        return cls(
            root=root,
            model=model,
            model_type=e.get("FT_MODEL_TYPE", "auto").strip().lower(),
            things_model=e.get("FT_THINGS_MODEL", "fastsam-s.onnx"),
            port=int(e.get("FT_PORT", "8000")),
            stdin_mode=stdin_mode,
            out_width=ow,
            out_height=oh,
            scale=float(e.get("FT_SCALE", "1.0")),
            alpha=float(e.get("FT_ALPHA", "1.0")),
            ipd=float(e.get("FT_IPD", "0.063")),
            pin_to_room=_parse_bool(e.get("FT_PIN"), True),
            stereo=stereo,
            use_overlay=use_overlay,
            gpu_compose=_parse_bool(e.get("FT_GPU_COMPOSE"), True),
            gpu_rectify=_parse_bool(e.get("FT_GPU_RECTIFY"), True),
            model_vulkan=model_vulkan,
            things_vulkan=things_vulkan,
            memory_enabled=_parse_bool(e.get("FT_MEMORY"), True),
            snap_enabled=_parse_bool(e.get("FT_SNAP"), True),
            things_enabled=_parse_bool(e.get("FT_THINGS"), True),
            things_every=float(e.get("FT_THINGS_EVERY", "0.2")),
            adaptive=_parse_bool(e.get("FT_ADAPTIVE"), True),
            idle_every=max(0.0, float(e.get("FT_IDLE_EVERY", "2"))),
            pose_lag=float(e.get("FT_POSE_LAG", "0.01")),
            fovea_enabled=_parse_bool(e.get("FT_FOVEA"), False) and use_overlay,
            fovea_deg=min(100.0, max(20.0, float(e.get("FT_FOVEA_DEG", "60")))),
            fovea_every=max(2, int(e.get("FT_FOVEA_EVERY", "2"))),
            remote_addr=e.get("FT_REMOTE", "").strip(),
            vivid=float(e.get("FT_VIVID", "1.8")),
            balance=float(e.get("FT_BALANCE", "0.6")),
            contrast=float(e.get("FT_CONTRAST", "1.0")),
            model_contrast=_parse_bool(e.get("FT_MODEL_CONTRAST"), False),
            steady=float(e.get("FT_STEADY", "0.2")),
            solid=_parse_bool(e.get("FT_SOLID"), True),
            degrain=_parse_bool(e.get("FT_DEGRAIN"), False),
            sharp=_parse_bool(e.get("FT_SHARP"), False),
            outline_mix=min(1.0, float(e.get("FT_OUTLINE_MIX", "-1"))),
            model_cores=_parse_cores(e.get("FT_CORES"), "4,5,6,7"),
            display_cores=_parse_cores(e.get("FT_DISPLAY_CORES"), "2"),
            left_cores=_parse_cores(e.get("FT_LEFT_CORES"), "3") if stereo else (),
            things_cores=_parse_cores(e.get("FT_THINGS_CORES"), default_things_cores),
            cv_threads=int(e.get("FT_CV_THREADS", "1")),
            grab_cmd=tuple(e.get("FT_GRAB", grab_default).split()),
            grab_left_cmd=tuple(e.get("FT_GRAB_LEFT", grab_left_default).split()),
            overlay_cmd=tuple(e.get("FT_OVERLAY_CMD", overlay_default).split()) if use_overlay else (),
            texel_aspect=e.get("FT_TEXEL", "1"),
            bind=e.get("FT_BIND", "0.0.0.0").strip(),
            web_key=e.get("FT_WEB_KEY", "").strip(),
        )


@dataclass
class TuneState:
    """Thread-safe runtime-tunable settings (updatable via /set)."""

    vivid: float = 1.8
    balance: float = 0.6
    contrast: float = 1.0
    steady: float = 0.2
    sharp: bool = False
    degrain: bool = False
    model_contrast: bool = False
    solid: bool = True
    fovea: bool = False
    remote: bool = False
    model: str = "ddcolor-fast2-8bit-256.onnx"
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @classmethod
    def from_config(cls, cfg: Config) -> "TuneState":
        return cls(
            vivid=cfg.vivid,
            balance=cfg.balance,
            contrast=cfg.contrast,
            steady=cfg.steady,
            sharp=cfg.sharp,
            degrain=cfg.degrain,
            model_contrast=cfg.model_contrast,
            solid=cfg.solid,
            fovea=cfg.fovea_enabled,
            remote=bool(cfg.remote_addr),
            model=cfg.model,
        )

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "vivid": self.vivid,
                "balance": self.balance,
                "contrast": self.contrast,
                "steady": self.steady,
                "sharp": self.sharp,
                "degrain": self.degrain,
                "model_contrast": self.model_contrast,
                "solid": self.solid,
                "fovea": self.fovea,
                "remote": self.remote,
                "model": self.model,
            }

    def apply_query(self, params: Mapping[str, list[str]], models_dir: str) -> dict[str, Any]:
        """Apply {name: [value]}. Raises ValueError, changing nothing, if a number cannot be read."""
        for k in ("vivid", "balance", "contrast", "steady"):
            if params.get(k):
                float(params[k][0])
        with self._lock:
            for k, vals in params.items():
                if not vals:
                    continue
                v = vals[0]
                if k == "vivid":
                    self.vivid = min(4.0, max(0.5, float(v)))
                elif k in ("balance", "contrast"):
                    setattr(self, k, min(1.0, max(0.0, float(v))))
                elif k == "steady":
                    self.steady = min(1.0, max(0.05, float(v)))
                elif k in ("sharp", "solid", "degrain", "model_contrast", "fovea", "remote"):
                    setattr(self, k, v.lower() not in ("0", "false", "off"))
                elif (
                    k == "model"
                    and os.path.basename(v) == v
                    and v.endswith((".onnx", ".mnn"))
                    and os.path.exists(os.path.join(models_dir, v))
                ):
                    self.model = v
        return self.snapshot()
