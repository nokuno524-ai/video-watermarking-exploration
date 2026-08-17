import numpy as np
from .config import WatermarkConfig
from .transforms import perform_dct
from .embedding import calculate_block_variance, generate_pn_sequence

def extract_watermark(image: np.ndarray, payload_size: int, config: WatermarkConfig) -> np.ndarray:
    r"""
    Extract a binary payload from the watermarked image blindly.

    The extraction relies on the sign of the accumulated differences:
    $\text{vote} = \sum_{k} (C_1^{(k)} - C_2^{(k)}) \cdot p_k$
    If $\text{vote} > 0$, the extracted bit is 1, otherwise 0.

    Args:
        image: Single channel watermarked image (uint8)
        payload_size: Number of bits to extract
        config: WatermarkConfig object

    Returns:
        np.ndarray: Extracted 1D numpy array of bits (0 or 1)
    """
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

    # Perform DCT
    dct_img = perform_dct(working_img, block_size)
    dct_blocks = dct_img.reshape(h_blocks, block_size, w_blocks, block_size).transpose(0, 2, 1, 3)

    # Generate PN Sequence
    pn_seq = generate_pn_sequence(config.pn_sequence_seed, len(config.mid_freq_indices) // 2)

    total_blocks = h_blocks * w_blocks
    blocks_per_bit = max(1, total_blocks // payload_size)

    num_pairs = len(config.mid_freq_indices) // 2

    votes = np.zeros((h_blocks, w_blocks))

    # Vectorized vote collection across all blocks
    for k in range(num_pairs):
        apply_mask = ~((variances < config.jnd_threshold) & (k > num_pairs // 2))

        idx1 = config.mid_freq_indices[2*k]
        idx2 = config.mid_freq_indices[2*k + 1]

        r1, c1 = config.zigzag_order[idx1]
        r2, c2 = config.zigzag_order[idx2]

        v1 = dct_blocks[:, :, r1, c1]
        v2 = dct_blocks[:, :, r2, c2]

        diff = v1 - v2
        votes += np.where(apply_mask, diff * pn_seq[k], 0)

    # Map block votes back to payload bits
    valid_blocks = min(payload_size * blocks_per_bit, h_blocks * w_blocks)
    flat_votes = votes.flatten()[:valid_blocks]

    # Sum votes for each bit chunk
    bit_votes = flat_votes.reshape(-1, blocks_per_bit).sum(axis=1)

    extracted = (bit_votes > 0).astype(np.uint8)

    # Pad to payload size if total valid blocks weren't enough
    if len(extracted) < payload_size:
        extracted = np.pad(extracted, (0, payload_size - len(extracted)), constant_values=0)
    elif len(extracted) > payload_size:
        extracted = extracted[:payload_size]

    return extracted
