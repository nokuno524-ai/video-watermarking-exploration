import numpy as np
from typing import Tuple, List
from .config import WatermarkConfig
from .transforms import perform_dct, perform_idct

from typing import Union

def calculate_block_variance(image: np.ndarray, block_size: int = 8) -> np.ndarray:
    r"""
    Calculate variance of each block to identify texture vs smooth regions.

    Variance $\sigma^2 = \frac{1}{N} \sum_{i=1}^{N} (x_i - \mu)^2$
    Higher variance indicates texture, lower indicates smooth regions.

    Args:
        image: Single channel image (uint8 or float)
        block_size: Size of the blocks (default 8)

    Returns:
        np.ndarray: 2D array of block variances
    """
    h, w = image.shape
    h_blocks = h // block_size
    w_blocks = w // block_size
    blocks = image[:h_blocks * block_size, :w_blocks * block_size]
    blocks_reshaped = blocks.reshape(h_blocks, block_size, w_blocks, block_size)
    return np.var(blocks_reshaped, axis=(1, 3))

def get_adaptive_alpha(variance: Union[float, np.ndarray], config: WatermarkConfig) -> Union[float, np.ndarray]:
    """
    Compute JND-based embedding strength based on block variance.

    Implements a simple perceptual masking model where regions with higher
    variance can hide stronger signals (larger $\alpha$).

    Args:
        variance: Block variance (scalar or numpy array)
        config: WatermarkConfig object

    Returns:
        Union[float, np.ndarray]: Adaptive embedding strength $\alpha$
    """
    return np.where(variance > config.jnd_threshold * 2, config.alpha_base * 1.5,
                    np.where(variance > config.jnd_threshold, config.alpha_base * 1.0, config.alpha_base * 0.5))

def generate_pn_sequence(seed: int, length: int) -> np.ndarray:
    r"""
    Generate Pseudo-Random Noise sequence for spreading.

    Generates a sequence $P \in \{-1, 1\}^L$ to spread the watermark bits,
    increasing security and robustness.

    Args:
        seed: Random seed for reproducibility
        length: Length of the sequence

    Returns:
        np.ndarray: 1D array of values in {-1, 1}
    """
    np.random.seed(seed)
    return np.random.choice([-1, 1], size=length)

def embed_watermark(image: np.ndarray, payload: np.ndarray, config: WatermarkConfig) -> np.ndarray:
    r"""
    Embed a binary payload into the image using adaptive multi-band DCT.

    For a bit $b \in \{0, 1\}$, it is mapped to $b' \in \{-1, 1\}$.
    For a pair of DCT coefficients $(C_1, C_2)$ and a PN sequence element $p \in \{-1, 1\}$,
    the embedding ensures that $C_1 - C_2$ correlates with $b' \cdot p \cdot \alpha$,
    where $\alpha$ is the adaptive embedding strength.

    Args:
        image: Single channel image (uint8)
        payload: 1D numpy array of bits (0 or 1)
        config: WatermarkConfig object

    Returns:
        np.ndarray: Watermarked image
    """
    assert len(payload) <= config.capacity_per_frame, "Payload exceeds capacity"

    h, w = image.shape
    block_size = config.block_size

    # Pad image if necessary to full blocks
    h_pad = (block_size - h % block_size) % block_size
    w_pad = (block_size - w % block_size) % block_size

    if h_pad > 0 or w_pad > 0:
        working_img = np.pad(image, ((0, h_pad), (0, w_pad)), mode='edge')
    else:
        working_img = image.copy()

    h_blocks = working_img.shape[0] // block_size
    w_blocks = working_img.shape[1] // block_size

    variances = calculate_block_variance(working_img, block_size)
    alpha = get_adaptive_alpha(variances, config)

    # Perform DCT
    dct_img = perform_dct(working_img, block_size)

    # Reshape to block format
    dct_blocks = dct_img.reshape(h_blocks, block_size, w_blocks, block_size).transpose(0, 2, 1, 3)

    # Generate PN Sequence to spread the payload.
    pn_seq = generate_pn_sequence(config.pn_sequence_seed, len(config.mid_freq_indices) // 2)

    total_blocks = h_blocks * w_blocks
    blocks_per_bit = max(1, total_blocks // len(payload))

    # Expand payload to block level
    payload_indices = np.arange(total_blocks) // blocks_per_bit
    valid_mask = payload_indices < len(payload)

    b_flat = np.zeros(total_blocks, dtype=np.float32)
    valid_payload_idx = payload_indices[valid_mask]
    b_flat[valid_mask] = np.where(payload[valid_payload_idx] == 1, 1.0, -1.0)

    b = b_flat.reshape(h_blocks, w_blocks)
    valid_2d = valid_mask.reshape(h_blocks, w_blocks)

    num_pairs = len(config.mid_freq_indices) // 2

    # Vectorized embedding across all blocks
    for k in range(num_pairs):
        apply_mask = valid_2d & ~((variances < config.jnd_threshold) & (k > num_pairs // 2))

        idx1 = config.mid_freq_indices[2*k]
        idx2 = config.mid_freq_indices[2*k + 1]

        # Map 1D zigzag index to 2D coordinates
        r1, c1 = config.zigzag_order[idx1]
        r2, c2 = config.zigzag_order[idx2]

        v1 = dct_blocks[:, :, r1, c1]
        v2 = dct_blocks[:, :, r2, c2]

        current_diff = v1 - v2

        cond1 = (b * pn_seq[k] > 0) & (current_diff < alpha)
        cond2 = (b * pn_seq[k] < 0) & (current_diff > -alpha)

        diff_needed = np.zeros_like(current_diff)
        diff_needed[cond1] = alpha[cond1] - current_diff[cond1]
        diff_needed[cond2] = current_diff[cond2] + alpha[cond2]

        add_v1 = np.where(apply_mask, np.where(cond1, diff_needed / 2, np.where(cond2, -diff_needed / 2, 0)), 0)
        add_v2 = np.where(apply_mask, np.where(cond1, -diff_needed / 2, np.where(cond2, diff_needed / 2, 0)), 0)

        dct_blocks[:, :, r1, c1] += add_v1
        dct_blocks[:, :, r2, c2] += add_v2

    # Reconstruct the modified DCT image
    dct_img_mod = dct_blocks.transpose(0, 2, 1, 3).reshape(working_img.shape)

    # Perform IDCT
    watermarked_padded = perform_idct(dct_img_mod, block_size)

    # Crop back
    return watermarked_padded[:h, :w]
