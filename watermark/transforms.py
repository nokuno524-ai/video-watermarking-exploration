import numpy as np

def make_dct_matrix(N: int) -> np.ndarray:
    """Creates the 1D DCT transformation matrix."""
    D = np.zeros((N, N), dtype=np.float32)
    for u in range(N):
        for x in range(N):
            alpha = np.sqrt(1/N) if u == 0 else np.sqrt(2/N)
            D[u, x] = alpha * np.cos((2 * x + 1) * u * np.pi / (2 * N))
    return D

def get_blocks(image: np.ndarray, block_size: int) -> np.ndarray:
    """Reshape an image into blocks of shape (h_blocks, w_blocks, block_size, block_size)."""
    h, w = image.shape
    return image.reshape(h // block_size, block_size, w // block_size, block_size).transpose(0, 2, 1, 3)

def put_blocks(blocks: np.ndarray, h: int, w: int, block_size: int) -> np.ndarray:
    """Reconstruct an image from blocks of shape (h_blocks, w_blocks, block_size, block_size)."""
    return blocks.transpose(0, 2, 1, 3).reshape(h, w)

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

    D = make_dct_matrix(block_size)
    blocks = get_blocks(image, block_size).astype(np.float32) - 128.0

    # 2D DCT: D @ X @ D.T
    dct_blocks = np.matmul(D, np.matmul(blocks, D.T))
    return put_blocks(dct_blocks, h, w, block_size)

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

    D = make_dct_matrix(block_size)
    dct_blocks = get_blocks(dct_image, block_size)

    # 2D IDCT: D.T @ X @ D
    idct_blocks = np.matmul(D.T, np.matmul(dct_blocks, D))
    reconstructed = put_blocks(idct_blocks, h, w, block_size) + 128.0

    return np.clip(np.round(reconstructed), 0, 255).astype(np.uint8)
