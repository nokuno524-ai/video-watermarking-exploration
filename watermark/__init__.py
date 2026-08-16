"""
Video Watermarking Exploration Package

This package provides tools for embedding and extracting watermarks
using Adaptive Multi-Band DCT with Perceptual Masking.
"""

from .config import WatermarkConfig
from .embedding import embed_watermark
from .extraction import extract_watermark
from .video import embed_video, extract_video

__all__ = [
    "WatermarkConfig",
    "embed_watermark",
    "extract_watermark",
    "embed_video",
    "extract_video"
]
