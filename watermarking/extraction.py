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

    # Generate PN Sequence
    pn_seq = generate_pn_sequence(config.pn_sequence_seed, len(config.mid_freq_indices) // 2)

    total_blocks = h_blocks * w_blocks
    blocks_per_bit = max(1, total_blocks // payload_size)

    extracted_bits = []

    payload_idx = 0
    block_idx = 0

    current_bit_votes = 0.0

    for i in range(h_blocks):
        for j in range(w_blocks):
            if payload_idx >= payload_size:
                break

            var = variances[i, j]

            row_start = i * block_size
            col_start = j * block_size
            block_dct = dct_img[row_start:row_start+block_size, col_start:col_start+block_size]

            num_pairs = len(config.mid_freq_indices) // 2

            for k in range(num_pairs):
                if var < config.jnd_threshold and k > num_pairs // 2:
                    continue

                idx1 = config.mid_freq_indices[2*k]
                idx2 = config.mid_freq_indices[2*k + 1]

                r1, c1 = config.zigzag_order[idx1]
                r2, c2 = config.zigzag_order[idx2]

                v1 = block_dct[r1, c1]
                v2 = block_dct[r2, c2]

                current_diff = v1 - v2

                # If original bit was 1, b=1, so b*pn_seq[k] > 0 means diff > 0 if pn_seq=1, diff < 0 if pn_seq=-1
                # Thus diff * pn_seq correlates positively with b.
                # So we accumulate diff * pn_seq[k].
                current_bit_votes += current_diff * pn_seq[k]

            block_idx += 1
            if block_idx % blocks_per_bit == 0:
                # Decide the bit based on accumulated votes
                extracted_bits.append(1 if current_bit_votes > 0 else 0)
                current_bit_votes = 0.0
                payload_idx += 1

    # If the image was too small to contain all bits (should not happen with proper sizing)
    while len(extracted_bits) < payload_size:
        extracted_bits.append(0)

    return np.array(extracted_bits, dtype=np.uint8)
