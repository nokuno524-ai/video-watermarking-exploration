from dataclasses import dataclass
from typing import List, Tuple

@dataclass
class WatermarkConfig:
    """Configuration for adaptive multi-band DCT watermarking."""
    block_size: int = 8
    # Zigzag indices to consider for mid-frequency band (0-63)
    # Using mid-frequencies balances imperceptibility and robustness
    mid_freq_indices: Tuple[int, ...] = (
        14, 15, 27, 28, 42, 43, 57, 58,
        16, 26, 29, 41, 44, 56, 59,
        25, 30, 40, 45, 55, 60,
        31, 39, 46, 54, 61,
        38, 47, 53, 62,
        48, 52, 63
    ) # Just some mid-high frequency indices. Will refine in embedding logic.

    # Actually standard zig-zag for 8x8:
    # 0, 1, 5, 6, 14, 15, 27, 28
    # 2, 4, 7, 13, 16, 26, 29, 42
    # 3, 8, 12, 17, 25, 30, 41, 43
    # 9, 11, 18, 24, 31, 40, 44, 53
    # 10, 19, 23, 32, 39, 45, 52, 54
    # 20, 22, 33, 38, 46, 51, 55, 60
    # 21, 34, 37, 47, 50, 56, 59, 61
    # 35, 36, 48, 49, 57, 58, 62, 63

    # Let's define the standard zigzag order
    zigzag_order: Tuple[Tuple[int, int], ...] = (
        (0,0), (0,1), (1,0), (2,0), (1,1), (0,2), (0,3), (1,2),
        (2,1), (3,0), (4,0), (3,1), (2,2), (1,3), (0,4), (0,5),
        (1,4), (2,3), (3,2), (4,1), (5,0), (6,0), (5,1), (4,2),
        (3,3), (2,4), (1,5), (0,6), (0,7), (1,6), (2,5), (3,4),
        (4,3), (5,2), (6,1), (7,0), (7,1), (6,2), (5,3), (4,4),
        (3,5), (2,6), (1,7), (2,7), (3,6), (4,5), (5,4), (6,3),
        (7,2), (7,3), (6,4), (5,5), (4,6), (3,7), (4,7), (5,6),
        (6,5), (7,4), (7,5), (6,6), (5,7), (6,7), (7,6), (7,7)
    )

    alpha_base: float = 20.0  # Base embedding strength
    jnd_threshold: float = 10.0 # Variance threshold for JND
    capacity_per_frame: int = 128
    pn_sequence_seed: int = 42
