import numpy as np
import pytest
from watermarking.transforms import perform_dct, perform_idct

def test_dct_idct_roundtrip():
    """Test that DCT followed by IDCT restores the original image closely."""
    np.random.seed(42)
    # Create random image, size multiple of 8
    image = np.random.randint(0, 256, (64, 64), dtype=np.uint8)

    dct_img = perform_dct(image, block_size=8)
    reconstructed = perform_idct(dct_img, block_size=8)

    # Calculate Mean Squared Error
    mse = np.mean((image.astype(np.float32) - reconstructed.astype(np.float32)) ** 2)

    # The reconstruction should be very close to the original
    assert mse < 1.0

def test_dct_idct_padding():
    """Test DCT/IDCT with dimensions that are not multiples of block_size raises ValueError."""
    np.random.seed(42)
    # Create random image, size NOT multiple of 8
    image = np.random.randint(0, 256, (60, 62), dtype=np.uint8)

    with pytest.raises(ValueError):
        perform_dct(image, block_size=8)
