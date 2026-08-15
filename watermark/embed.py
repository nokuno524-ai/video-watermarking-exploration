import numpy as np
from typing import Tuple
from watermark.dct import block_dct2, block_idct2

def get_mid_freq_indices() -> list[Tuple[int, int]]:
    """
    Returns indices for mid-frequency DCT coefficients in zigzag order.
    """
    # A standard 8x8 zigzag order (flattened indices)
    zigzag = [
        (0,0),
        (0,1), (1,0),
        (2,0), (1,1), (0,2),
        (0,3), (1,2), (2,1), (3,0),
        (4,0), (3,1), (2,2), (1,3), (0,4),
        (0,5), (1,4), (2,3), (3,2), (4,1), (5,0),
        (6,0), (5,1), (4,2), (3,3), (2,4), (1,5), (0,6),
        (0,7), (1,6), (2,5), (3,4), (4,3), (5,2), (6,1), (7,0),
        (7,1), (6,2), (5,3), (4,4), (3,5), (2,6), (1,7),
        (2,7), (3,6), (4,5), (5,4), (6,3), (7,2),
        (7,3), (6,4), (5,5), (4,6), (3,7),
        (4,7), (5,6), (6,5), (7,4),
        (7,5), (6,6), (5,7),
        (6,7), (7,6),
        (7,7)
    ]
    # Selecting 12 mid-frequency indices
    return zigzag[10:22]

def embed(image: np.ndarray, bits: np.ndarray, key: int) -> np.ndarray:
    """
    Embed a binary watermark into the image using DCT and spread spectrum.

    Args:
        image (np.ndarray): 2D image array. If dimensions are not multiples of 8, they will be cropped or padded.
        bits (np.ndarray): 1D binary array of watermark bits.
        key (int): Random seed for PN sequence generation.

    Returns:
        np.ndarray: The watermarked image.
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

    n_bits = len(bits)
    blocks_per_bit = total_blocks // n_bits
    if blocks_per_bit == 0:
        raise ValueError("Image too small to embed the watermark.")

    bipolar_bits = np.where(bits > 0, 1, -1)

    rng = np.random.default_rng(key)
    mid_freqs = get_mid_freq_indices()
    num_freqs = len(mid_freqs)

    pn_seq = rng.choice([-1, 1], size=(n_bits, blocks_per_bit, num_freqs))
    flat_blocks = blocks.reshape(total_blocks, 8, 8)

    # We want robust rotation. The spread spectrum is pseudo-random over blocks.
    # We should increase alpha, but to keep PSNR >= 38 dB, we have a budget.
    # We can distribute embedding more evenly.
    alpha_base = 2.8

    # Instead of full image pseudo-random assignment, we use block variance
    block_idx = 0
    for i in range(n_bits):
        for j in range(blocks_per_bit):
            block = flat_blocks[block_idx]

            # Simple perceptual masking: variance of the block
            ac_coeffs = block.flatten()[1:]
            variance = np.var(ac_coeffs)

            # Higher alpha for higher variance
            alpha = alpha_base * (1.0 + 0.002 * variance)
            alpha = np.clip(alpha, 1.0, 12.0)

            # Robustness: repeat the bit across mid freqs
            for k, (r, c) in enumerate(mid_freqs):
                block[r, c] += alpha * bipolar_bits[i] * pn_seq[i, j, k]

            block_idx += 1

    blocks = flat_blocks.reshape(num_blocks_h, num_blocks_w, 8, 8)
    dct_img_mod = blocks.transpose(0, 2, 1, 3).reshape(pad_H, pad_W)

    watermarked = block_idct2(dct_img_mod)
    watermarked = watermarked[:H, :W]

    return np.clip(watermarked, 0, 255)
