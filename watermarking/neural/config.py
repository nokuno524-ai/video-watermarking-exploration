from dataclasses import dataclass
from typing import Tuple

@dataclass
class NeuralWatermarkConfig:
    """Configuration for Neural Video Watermarking (HiDDeN-style)."""
    image_size: int = 128
    channels: int = 1 # Gray scale for prototype, or 3 for RGB. Keeping 1 to match existing frame structure mostly. Let's use 1 for grayscale.
    payload_size: int = 64 # bits

    # Model architecture parameters
    encoder_channels: int = 64
    encoder_blocks: int = 4
    decoder_channels: int = 64
    decoder_blocks: int = 4

    # Attack parameters for differentiable layers
    noise_std: float = 0.05
    scale_range: Tuple[float, float] = (0.8, 1.2)
    rotate_range: Tuple[float, float] = (-10.0, 10.0)

    # Training parameters (if applicable for simulation)
    batch_size: int = 16
    learning_rate: float = 1e-3
    epochs: int = 5
