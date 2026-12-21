"""Compatibility shim re-exporting FastSAMSegmenter from frametint.models.fastsam."""

from frametint.models.fastsam import FastSAMSegmenter as Segmenter

__all__ = ["Segmenter"]
