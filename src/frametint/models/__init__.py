"""Pluggable model backends for Frame Tint."""

from .base import ColorResult, ColorizerBackend, SegmenterBackend
from .edgesam import EdgeSamSegmenter
from .fastsam import FastSAMSegmenter
from .mnn_backend import MnnColorizer, MnnFastSAMSegmenter
from .onnx_colorizer import OnnxColorizer, detect_model_kind
from .remote_colorizer import RemoteColorizer

__all__ = [
    "ColorResult",
    "ColorizerBackend",
    "SegmenterBackend",
    "OnnxColorizer",
    "MnnColorizer",
    "MnnFastSAMSegmenter",
    "RemoteColorizer",
    "EdgeSamSegmenter",
    "FastSAMSegmenter",
    "detect_model_kind",
]
