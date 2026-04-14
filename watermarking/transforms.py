import cv2
import numpy as np

def perform_dct(image: np.ndarray, block_size: int = 8) -> np.ndarray:
    r"""
    Perform block-wise 2D Discrete Cosine Transform on an image.

    The 2D DCT converts spatial image blocks into frequency domain coefficients.
    $F(u,v) = \frac{2}{N} C(u) C(v) \sum_{x=0}^{N-1} \sum_{y=0}^{N-1} f(x,y) \cos\left[\frac{(2x+1)u\pi}{2N}\right] \cos\left[\frac{(2y+1)v\pi}{2N}\right]$

    Args:
        image: 2D numpy array representing the image (or single channel)
               Must have dimensions that are multiples of block_size.
        block_size: Size of the blocks (default 8)

    Returns:
        np.ndarray: DCT transformed image of the same shape
    """
    h, w = image.shape
    if h % block_size != 0 or w % block_size != 0:
        raise ValueError(f"Image dimensions must be multiples of block_size {block_size}")

    dct_image = np.zeros_like(image, dtype=np.float32)

    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            block = image[i:i+block_size, j:j+block_size]
            # Convert to float32 and shift to center around 0
            block_float = np.float32(block) - 128.0
            dct_image[i:i+block_size, j:j+block_size] = cv2.dct(block_float)

    return dct_image

def perform_idct(dct_image: np.ndarray, block_size: int = 8) -> np.ndarray:
    r"""
    Perform block-wise 2D Inverse Discrete Cosine Transform on a DCT image.

    Reconstructs the spatial image from frequency coefficients.
    $f(x,y) = \frac{2}{N} \sum_{u=0}^{N-1} \sum_{v=0}^{N-1} C(u) C(v) F(u,v) \cos\left[\frac{(2x+1)u\pi}{2N}\right] \cos\left[\frac{(2y+1)v\pi}{2N}\right]$

    Args:
        dct_image: 2D numpy array of DCT coefficients
                   Must have dimensions that are multiples of block_size.
        block_size: Size of the blocks (default 8)

    Returns:
        np.ndarray: Reconstructed image (uint8)
    """
    h, w = dct_image.shape
    if h % block_size != 0 or w % block_size != 0:
        raise ValueError(f"DCT image dimensions must be multiples of block_size {block_size}")

    reconstructed = np.zeros_like(dct_image, dtype=np.float32)

    for i in range(0, h, block_size):
        for j in range(0, w, block_size):
            block = dct_image[i:i+block_size, j:j+block_size]
            idct_block = cv2.idct(block)
            reconstructed[i:i+block_size, j:j+block_size] = idct_block + 128.0

    return np.clip(np.round(reconstructed), 0, 255).astype(np.uint8)
