import numpy as np
import pytest
from watermarking.evaluation import calculate_psnr, calculate_ssim, calculate_ber

@pytest.fixture
def dummy_images():
    np.random.seed(42)
    img1 = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
    img2 = img1.copy()
    img2[0:10, 0:10] = 0 # slight modification
    return img1, img2

def test_calculate_psnr(dummy_images):
    img1, img2 = dummy_images

    # PSNR of image with itself should be inf
    assert calculate_psnr(img1, img1) == float('inf')

    # PSNR of image with slight modification should be finite and high
    psnr = calculate_psnr(img1, img2)
    assert 20 < psnr < 100

def test_calculate_ssim(dummy_images):
    img1, img2 = dummy_images

    # SSIM of image with itself should be 1.0
    assert abs(calculate_ssim(img1, img1) - 1.0) < 1e-5

    # SSIM of image with slight modification should be < 1.0
    ssim_val = calculate_ssim(img1, img2)
    assert 0.8 < ssim_val < 1.0

def test_calculate_ber():
    payload1 = np.array([0, 1, 0, 1, 1, 0, 0, 1])
    payload2 = np.array([0, 1, 0, 0, 1, 0, 0, 1]) # 1 bit error

    assert calculate_ber(payload1, payload1) == 0.0
    assert calculate_ber(payload1, payload2) == 1.0 / 8.0

    with pytest.raises(ValueError):
        calculate_ber(payload1, np.array([0, 1]))
