"""Abstract interfaces and metadata for pluggable colorization and segmentation models."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ColorResult:
    """Output of a single colorization pass."""

    ab: Any  # float32 ndarray of shape (2, h, w) in CIE Lab a,b units (~ -128..127)
    gray_small: Any  # float32 ndarray of shape (h, w) in 0..1 for white-balance masking
    ms: float
    source: str = "local"


class ColorizerBackend(ABC):
    """Interface for any neural colorization backend (local ONNX or remote PC)."""

    name: str = "unknown"

    @abstractmethod
    def colorize(self, gray_u8, *, apply_contrast: bool = True) -> ColorResult | None:
        """Predict Lab a,b channels from a uint8 grayscale image."""


class SegmenterBackend(ABC):
    """Interface for any object/outline segmentation backend."""

    name: str = "unknown"

    @abstractmethod
    def label_map(self, gray_u8, out_w: int, out_h: int) -> tuple[Any, int]:
        """Return (int32 label map of shape (out_h, out_w), number_of_objects)."""
