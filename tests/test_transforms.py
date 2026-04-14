import numpy as np
import pytest
from watermarking.transforms import perform_dct, perform_idct

def test_dct_idct_perfect_reconstruction():
    # Test that IDCT(DCT(image)) == image exactly due to rounding fix
    np.random.seed(42)
    img = np.random.randint(0, 256, (32, 32), dtype=np.uint8)

    dct = perform_dct(img)
    rec = perform_idct(dct)

    assert np.array_equal(img, rec), "IDCT should perfectly reconstruct original DCT input"

def test_invalid_block_size():
    img = np.random.randint(0, 256, (15, 15), dtype=np.uint8)

    with pytest.raises(ValueError):
        perform_dct(img, block_size=8)

    dct_invalid = np.zeros((15, 15), dtype=np.float32)
    with pytest.raises(ValueError):
        perform_idct(dct_invalid, block_size=8)

def test_different_block_sizes():
    np.random.seed(42)
    img = np.random.randint(0, 256, (16, 16), dtype=np.uint8)

    for bs in [4, 8, 16]:
        dct = perform_dct(img, block_size=bs)
        rec = perform_idct(dct, block_size=bs)
        assert np.array_equal(img, rec), f"Reconstruction failed for block_size={bs}"
