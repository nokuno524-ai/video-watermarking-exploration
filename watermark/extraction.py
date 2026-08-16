import numpy as np
from .config import WatermarkConfig
from .transforms import perform_dct, get_blocks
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

    h_pad_img, w_pad_img = working_img.shape
    h_blocks = h_pad_img // block_size
    w_blocks = w_pad_img // block_size
    total_blocks = h_blocks * w_blocks

    variances = calculate_block_variance(working_img, block_size)

    # Perform DCT
    dct_img = perform_dct(working_img, block_size)
    dct_blocks = get_blocks(dct_img, block_size)

    # Generate PN Sequence
    num_pairs = len(config.mid_freq_indices) // 2
    pn_seq = generate_pn_sequence(config.pn_sequence_seed, num_pairs)

    blocks_per_bit = max(1, total_blocks // payload_size)

    dct_blocks_flat = dct_blocks.reshape(total_blocks, block_size, block_size)
    variances_flat = variances.reshape(total_blocks)

    r1s = [config.zigzag_order[config.mid_freq_indices[2*k]][0] for k in range(num_pairs)]
    c1s = [config.zigzag_order[config.mid_freq_indices[2*k]][1] for k in range(num_pairs)]
    r2s = [config.zigzag_order[config.mid_freq_indices[2*k+1]][0] for k in range(num_pairs)]
    c2s = [config.zigzag_order[config.mid_freq_indices[2*k+1]][1] for k in range(num_pairs)]

    r1s = np.array(r1s)
    c1s = np.array(c1s)
    r2s = np.array(r2s)
    c2s = np.array(c2s)

    v1 = dct_blocks_flat[:, r1s, c1s] # (total_blocks, num_pairs)
    v2 = dct_blocks_flat[:, r2s, c2s] # (total_blocks, num_pairs)

    current_diff = v1 - v2
    votes = current_diff * pn_seq # (total_blocks, num_pairs)

    # Valid pairs mask based on variance
    valid_pairs = np.ones((total_blocks, num_pairs), dtype=bool)
    low_var_mask = variances_flat < config.jnd_threshold
    valid_pairs[low_var_mask, num_pairs//2:] = False

    votes[~valid_pairs] = 0.0

    block_votes = np.sum(votes, axis=1) # (total_blocks,)

    extracted_bits = []
    for p_idx in range(payload_size):
        start_block = p_idx * blocks_per_bit
        end_block = min((p_idx + 1) * blocks_per_bit, total_blocks)

        if start_block >= total_blocks:
            extracted_bits.append(0)
            continue

        bit_vote = np.sum(block_votes[start_block:end_block])
        extracted_bits.append(1 if bit_vote > 0 else 0)

    return np.array(extracted_bits, dtype=np.uint8)

def detect_watermark(image: np.ndarray, config: WatermarkConfig) -> float:
    """
    Detect the presence of a watermark in an image.

    This operates by extracting a full capacity payload and measuring
    the raw confidence (mean of absolute votes). A higher mean absolute vote
    indicates the presence of the structured PN sequence and embedding.

    Args:
        image: Single channel image
        config: WatermarkConfig object

    Returns:
        float: Detection score (higher is more likely to be watermarked)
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

    h_pad_img, w_pad_img = working_img.shape
    h_blocks = h_pad_img // block_size
    w_blocks = w_pad_img // block_size
    total_blocks = h_blocks * w_blocks

    variances = calculate_block_variance(working_img, block_size)
    dct_img = perform_dct(working_img, block_size)
    dct_blocks = get_blocks(dct_img, block_size)

    num_pairs = len(config.mid_freq_indices) // 2
    pn_seq = generate_pn_sequence(config.pn_sequence_seed, num_pairs)

    dct_blocks_flat = dct_blocks.reshape(total_blocks, block_size, block_size)
    variances_flat = variances.reshape(total_blocks)

    r1s = np.array([config.zigzag_order[config.mid_freq_indices[2*k]][0] for k in range(num_pairs)])
    c1s = np.array([config.zigzag_order[config.mid_freq_indices[2*k]][1] for k in range(num_pairs)])
    r2s = np.array([config.zigzag_order[config.mid_freq_indices[2*k+1]][0] for k in range(num_pairs)])
    c2s = np.array([config.zigzag_order[config.mid_freq_indices[2*k+1]][1] for k in range(num_pairs)])

    v1 = dct_blocks_flat[:, r1s, c1s]
    v2 = dct_blocks_flat[:, r2s, c2s]

    current_diff = v1 - v2
    votes = current_diff * pn_seq

    valid_pairs = np.ones((total_blocks, num_pairs), dtype=bool)
    low_var_mask = variances_flat < config.jnd_threshold
    valid_pairs[low_var_mask, num_pairs//2:] = False

    votes[~valid_pairs] = 0.0

    # We look at the magnitude of the block votes
    # In a watermarked image, the PN sequence correlation will push the mean vote magnitude up
    block_votes = np.sum(votes, axis=1)

    # For a completely unwatermarked image, the expected absolute block vote is lower
    # We take the mean of absolute block votes
    return float(np.mean(np.abs(block_votes)))
