import numpy as np
from typing import Tuple, List
from .config import WatermarkConfig
from .transforms import perform_dct, perform_idct, get_blocks, put_blocks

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
    blocks = get_blocks(image, block_size)

    variances = np.var(blocks, axis=(2, 3))
    return variances

def get_adaptive_alpha(variance: np.ndarray, config: WatermarkConfig) -> np.ndarray:
    """
    Compute JND-based embedding strength based on block variance.

    Implements a simple perceptual masking model where regions with higher
    variance can hide stronger signals (larger $\alpha$).

    Args:
        variance: Block variances array
        config: WatermarkConfig object

    Returns:
        np.ndarray: Adaptive embedding strength $\alpha$ array
    """
    alpha = np.full_like(variance, config.alpha_base * 0.5)
    alpha[variance > config.jnd_threshold] = config.alpha_base * 1.0
    alpha[variance > config.jnd_threshold * 2] = config.alpha_base * 1.5
    return alpha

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

    h_pad_img, w_pad_img = working_img.shape
    h_blocks = h_pad_img // block_size
    w_blocks = w_pad_img // block_size
    total_blocks = h_blocks * w_blocks

    variances = calculate_block_variance(working_img, block_size)
    alphas = get_adaptive_alpha(variances, config)

    # Perform DCT
    dct_img = perform_dct(working_img, block_size)
    dct_blocks = get_blocks(dct_img, block_size)

    # Generate PN Sequence
    num_pairs = len(config.mid_freq_indices) // 2
    pn_seq = generate_pn_sequence(config.pn_sequence_seed, num_pairs)

    blocks_per_bit = max(1, total_blocks // len(payload))

    # Flatten blocks to iterate easily, though we will vectorize across blocks for a single bit
    dct_blocks_flat = dct_blocks.reshape(total_blocks, block_size, block_size)
    alphas_flat = alphas.reshape(total_blocks)
    variances_flat = variances.reshape(total_blocks)

    r1s = [config.zigzag_order[config.mid_freq_indices[2*k]][0] for k in range(num_pairs)]
    c1s = [config.zigzag_order[config.mid_freq_indices[2*k]][1] for k in range(num_pairs)]
    r2s = [config.zigzag_order[config.mid_freq_indices[2*k+1]][0] for k in range(num_pairs)]
    c2s = [config.zigzag_order[config.mid_freq_indices[2*k+1]][1] for k in range(num_pairs)]

    r1s = np.array(r1s)
    c1s = np.array(c1s)
    r2s = np.array(r2s)
    c2s = np.array(c2s)

    for p_idx, bit in enumerate(payload):
        b = 1 if bit == 1 else -1

        start_block = p_idx * blocks_per_bit
        end_block = min((p_idx + 1) * blocks_per_bit, total_blocks)

        if start_block >= total_blocks:
            break

        block_alpha = alphas_flat[start_block:end_block] # shape (B,)
        block_var = variances_flat[start_block:end_block] # shape (B,)

        v1 = dct_blocks_flat[start_block:end_block, r1s, c1s] # shape (B, K)
        v2 = dct_blocks_flat[start_block:end_block, r2s, c2s] # shape (B, K)

        current_diff = v1 - v2
        target_sign = b * pn_seq # shape (K,)

        # Broadcasting: target_sign is (K,), block_alpha is (B, 1)
        # We want to modify if target_sign > 0 and current_diff < alpha
        # or if target_sign < 0 and current_diff > -alpha

        alpha_2d = block_alpha[:, np.newaxis] # (B, 1)

        # Valid pairs mask based on variance
        valid_pairs = np.ones((end_block - start_block, num_pairs), dtype=bool)
        low_var_mask = block_var < config.jnd_threshold
        valid_pairs[low_var_mask, num_pairs//2:] = False

        diff_needed = np.zeros_like(current_diff)

        pos_mask = (target_sign > 0) & (current_diff < alpha_2d) & valid_pairs
        neg_mask = (target_sign < 0) & (current_diff > -alpha_2d) & valid_pairs

        diff_needed[pos_mask] = np.broadcast_to(alpha_2d, current_diff.shape)[pos_mask] - current_diff[pos_mask]
        diff_needed[neg_mask] = current_diff[neg_mask] + np.broadcast_to(alpha_2d, current_diff.shape)[neg_mask]

        v1_add = np.zeros_like(v1)
        v2_add = np.zeros_like(v2)

        v1_add[pos_mask] = diff_needed[pos_mask] / 2
        v2_add[pos_mask] = -diff_needed[pos_mask] / 2

        v1_add[neg_mask] = -diff_needed[neg_mask] / 2
        v2_add[neg_mask] = diff_needed[neg_mask] / 2

        np.add.at(dct_blocks_flat[start_block:end_block], (slice(None), r1s, c1s), v1_add)
        np.add.at(dct_blocks_flat[start_block:end_block], (slice(None), r2s, c2s), v2_add)

    dct_blocks = dct_blocks_flat.reshape(h_blocks, w_blocks, block_size, block_size)
    dct_img_mod = put_blocks(dct_blocks, h_pad_img, w_pad_img, block_size)

    # Perform IDCT
    watermarked_padded = perform_idct(dct_img_mod, block_size)

    # Crop back
    return watermarked_padded[:h, :w]
