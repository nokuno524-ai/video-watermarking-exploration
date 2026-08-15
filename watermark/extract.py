import numpy as np
from typing import Tuple
from watermark.dct import block_dct2
from watermark.embed import get_mid_freq_indices

def extract(image: np.ndarray, key: int, n_bits: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract a binary watermark from the image.

    Args:
        image (np.ndarray): 2D watermarked image array.
        key (int): Random seed used for embedding.
        n_bits (int): Number of bits to extract.

    Returns:
        Tuple[np.ndarray, np.ndarray]:
            - Extracted bits as a 1D binary numpy array.
            - Per-bit confidence (correlation score).
    """
    img = image.astype(np.float32)
    H, W = img.shape

    pad_h = (8 - H % 8) % 8
    pad_w = (8 - W % 8) % 8
    if pad_h > 0 or pad_w > 0:
        img = np.pad(img, ((0, pad_h), (0, pad_w)), mode='reflect')

    pad_H, pad_W = img.shape

    dct_img = block_dct2(img)
    blocks = dct_img.reshape(pad_H // 8, 8, pad_W // 8, 8).transpose(0, 2, 1, 3)
    num_blocks_h, num_blocks_w = blocks.shape[:2]
    total_blocks = num_blocks_h * num_blocks_w

    blocks_per_bit = total_blocks // n_bits
    if blocks_per_bit == 0:
        raise ValueError("Image too small to extract the watermark.")

    rng = np.random.default_rng(key)
    mid_freqs = get_mid_freq_indices()
    num_freqs = len(mid_freqs)

    pn_seq = rng.choice([-1, 1], size=(n_bits, blocks_per_bit, num_freqs))
    flat_blocks = blocks.reshape(total_blocks, 8, 8)

    extracted_bits = np.zeros(n_bits, dtype=int)
    confidences = np.zeros(n_bits, dtype=float)

    block_idx = 0
    for i in range(n_bits):
        correlation = 0.0
        for j in range(blocks_per_bit):
            block = flat_blocks[block_idx]
            for k, (r, c) in enumerate(mid_freqs):
                correlation += block[r, c] * pn_seq[i, j, k]
            block_idx += 1

        confidences[i] = correlation
        extracted_bits[i] = 1 if correlation > 0 else 0

    return extracted_bits, confidences
