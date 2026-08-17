import numpy as np
import pytest
from watermarking.evaluation import calculate_psnr, calculate_ssim, calculate_ber, calculate_sequence_psnr, calculate_sequence_ssim

def test_calculate_psnr():
    original = np.zeros((10, 10), dtype=np.uint8)
    compressed = np.ones((10, 10), dtype=np.uint8)
    # MSE is 1. PSNR = 20 * log10(255 / sqrt(1)) = 20 * log10(255) approx 48.13
    psnr = calculate_psnr(original, compressed)
    assert 48.0 < psnr < 48.2

    # Same image should return inf
    assert calculate_psnr(original, original) == float('inf')

def test_calculate_ssim():
    original = np.zeros((10, 10), dtype=np.uint8)
    assert calculate_ssim(original, original) == 1.0

def test_calculate_ber():
    original = np.array([0, 1, 0, 1], dtype=np.uint8)
    extracted = np.array([0, 1, 1, 1], dtype=np.uint8)
    # 1 error out of 4 bits -> 0.25
    assert calculate_ber(original, extracted) == 0.25

    with pytest.raises(ValueError):
        calculate_ber(original, np.array([0, 1]))

def test_calculate_sequence_metrics():
    original = np.zeros((10, 10), dtype=np.uint8)
    compressed = np.ones((10, 10), dtype=np.uint8)

    seq_psnr = calculate_sequence_psnr([original, original], [compressed, compressed])
    assert 48.0 < seq_psnr < 48.2

    seq_ssim = calculate_sequence_ssim([original, original], [original, original])
    assert seq_ssim == 1.0
