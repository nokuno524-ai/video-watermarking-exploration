import numpy as np

def get_dct_matrix(N: int = 8) -> np.ndarray:
    """
    Generate an N x N DCT-II transformation matrix.

    Args:
        N (int): The size of the DCT block. Default is 8.

    Returns:
        np.ndarray: An N x N orthogonal matrix representing the 1D DCT-II.
    """
    C = np.zeros((N, N))
    for k in range(N):
        for n in range(N):
            if k == 0:
                C[k, n] = 1 / np.sqrt(N)
            else:
                C[k, n] = np.sqrt(2 / N) * np.cos(np.pi * k * (2 * n + 1) / (2 * N))
    return C

def block_dct2(image: np.ndarray) -> np.ndarray:
    """
    Perform a block-wise 2D DCT-II on an image using 8x8 blocks.

    Args:
        image (np.ndarray): 2D numpy array representing the image. Its dimensions should be multiples of 8.

    Returns:
        np.ndarray: The DCT transformed image of the same shape.
    """
    H, W = image.shape
    assert H % 8 == 0 and W % 8 == 0, "Image dimensions must be multiples of 8."

    C = get_dct_matrix(8)

    # Reshape into blocks: shape (H//8, W//8, 8, 8)
    blocks = image.reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3)

    # Apply DCT to all blocks: C * block * C^T
    # We can do this with matrix multiplication broadcasting
    dct_blocks = C @ blocks @ C.T

    # Reassemble back to original shape
    return dct_blocks.transpose(0, 2, 1, 3).reshape(H, W)

def block_idct2(image: np.ndarray) -> np.ndarray:
    """
    Perform a block-wise 2D IDCT (DCT-III) on an image using 8x8 blocks.

    Args:
        image (np.ndarray): 2D numpy array representing the DCT coefficients. Its dimensions should be multiples of 8.

    Returns:
        np.ndarray: The inverse DCT transformed image of the same shape.
    """
    H, W = image.shape
    assert H % 8 == 0 and W % 8 == 0, "Image dimensions must be multiples of 8."

    C = get_dct_matrix(8)

    # Reshape into blocks: shape (H//8, W//8, 8, 8)
    blocks = image.reshape(H // 8, 8, W // 8, 8).transpose(0, 2, 1, 3)

    # Apply IDCT to all blocks: C^T * block * C
    idct_blocks = C.T @ blocks @ C

    # Reassemble back to original shape
    return idct_blocks.transpose(0, 2, 1, 3).reshape(H, W)
