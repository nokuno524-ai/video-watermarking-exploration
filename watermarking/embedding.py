import numpy as np
from typing import Tuple, List
from .config import WatermarkConfig
from .transforms import perform_dct, perform_idct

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
    variances = np.zeros((h // block_size, w // block_size))
    for i in range(0, h - h % block_size, block_size):
        for j in range(0, w - w % block_size, block_size):
            block = image[i:i+block_size, j:j+block_size]
            variances[i//block_size, j//block_size] = np.var(block)
    return variances

def get_adaptive_alpha(variance: float, config: WatermarkConfig) -> float:
    """
    Compute JND-based embedding strength based on block variance.

    Implements a simple perceptual masking model where regions with higher
    variance can hide stronger signals (larger $\alpha$).

    Args:
        variance: Block variance
        config: WatermarkConfig object

    Returns:
        float: Adaptive embedding strength $\alpha$
    """
    if variance > config.jnd_threshold * 2:
        return config.alpha_base * 1.5  # High variance (texture) -> stronger embedding
    elif variance > config.jnd_threshold:
        return config.alpha_base * 1.0  # Medium variance
    else:
        return config.alpha_base * 0.5  # Low variance (smooth) -> weaker embedding to avoid artifacts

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

    # Calculate variances on original spatial image
    h_blocks = h // block_size
    w_blocks = w // block_size

    # Pad image if necessary to full blocks
    h_pad = (block_size - h % block_size) % block_size
    w_pad = (block_size - w % block_size) % block_size

    if h_pad > 0 or w_pad > 0:
        working_img = np.pad(image, ((0, h_pad), (0, w_pad)), mode='edge')
    else:
        working_img = image.copy()

    variances = calculate_block_variance(working_img, block_size)

    # Perform DCT
    dct_img = perform_dct(working_img, block_size)

    # Generate PN Sequence to spread the payload.
    pn_seq = generate_pn_sequence(config.pn_sequence_seed, len(config.mid_freq_indices) // 2)

    # Simple strategy: Embed one bit per block if possible, up to payload size.
    # We will modify pairs of DCT coefficients in the selected band.
    total_blocks = h_blocks * w_blocks
    blocks_per_bit = max(1, total_blocks // len(payload))

    payload_idx = 0
    block_idx = 0

    for i in range(h_blocks):
        for j in range(w_blocks):
            if payload_idx >= len(payload):
                break

            bit = payload[payload_idx]
            # Convert bit from {0, 1} to {-1, 1}
            b = 1 if bit == 1 else -1

            # Get block variance and adaptive alpha
            var = variances[i, j]
            alpha = get_adaptive_alpha(var, config)

            # Extract block
            row_start = i * block_size
            col_start = j * block_size
            block_dct = dct_img[row_start:row_start+block_size, col_start:col_start+block_size]

            # Embed in mid frequency band
            # We'll use coefficient pairs to encode the bit + PN sequence
            # If b * pn_k > 0, we want coef1 > coef2 + alpha
            # If b * pn_k < 0, we want coef1 < coef2 - alpha

            num_pairs = len(config.mid_freq_indices) // 2

            for k in range(num_pairs):
                # Adaptive selection: skip highest frequencies if variance is low
                if var < config.jnd_threshold and k > num_pairs // 2:
                    continue

                idx1 = config.mid_freq_indices[2*k]
                idx2 = config.mid_freq_indices[2*k + 1]

                # Map 1D zigzag index to 2D coordinates
                r1, c1 = config.zigzag_order[idx1]
                r2, c2 = config.zigzag_order[idx2]

                v1 = block_dct[r1, c1]
                v2 = block_dct[r2, c2]

                target_diff = b * pn_seq[k] * alpha
                current_diff = v1 - v2

                # Modify if it doesn't satisfy the condition strongly enough
                if b * pn_seq[k] > 0:
                    if current_diff < alpha:
                        diff_needed = alpha - current_diff
                        block_dct[r1, c1] += diff_needed / 2
                        block_dct[r2, c2] -= diff_needed / 2
                else:
                    if current_diff > -alpha:
                        diff_needed = current_diff - (-alpha)
                        block_dct[r1, c1] -= diff_needed / 2
                        block_dct[r2, c2] += diff_needed / 2

            # Put modified block back
            dct_img[row_start:row_start+block_size, col_start:col_start+block_size] = block_dct

            block_idx += 1
            if block_idx % blocks_per_bit == 0:
                payload_idx += 1

    # Perform IDCT
    watermarked_padded = perform_idct(dct_img, block_size)

    # Crop back
    return watermarked_padded[:h, :w]
