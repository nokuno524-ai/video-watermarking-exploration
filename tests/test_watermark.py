import numpy as np
import pytest
from watermarking.config import WatermarkConfig
from watermarking.embedding import embed_watermark, calculate_block_variance
from watermarking.extraction import extract_watermark

def test_embed_extract_known_payload():
    config = WatermarkConfig(capacity_per_frame=64)
    np.random.seed(42)
    # Create image of 128x128
    image = np.random.randint(0, 256, (128, 128), dtype=np.uint8)

    # 64 bit payload
    payload = np.random.choice([0, 1], size=64)

    watermarked = embed_watermark(image, payload, config)
    extracted = extract_watermark(watermarked, len(payload), config)

    assert len(payload) == len(extracted)
    np.testing.assert_array_equal(payload, extracted)

def test_embed_exceed_capacity():
    config = WatermarkConfig(capacity_per_frame=16)
    image = np.zeros((64, 64), dtype=np.uint8)
    payload = np.random.choice([0, 1], size=32)

    with pytest.raises(AssertionError):
        embed_watermark(image, payload, config)

def test_calculate_block_variance():
    image = np.zeros((16, 16), dtype=np.uint8)
    # Block 1 is all 0s, var = 0
    # Block 2 is checkerboard, var should be > 0
    image[0:8, 8:16] = np.random.randint(0, 256, (8, 8), dtype=np.uint8)

    variances = calculate_block_variance(image, 8)
    assert variances.shape == (2, 2)
    assert variances[0, 0] == 0
    assert variances[0, 1] > 0
    assert variances[1, 0] == 0
    assert variances[1, 1] == 0

def generate_procedural_frame(size: int = 128, seed: int = 42) -> np.ndarray:
    np.random.seed(seed)
    # Base gradient (smooth region)
    x = np.linspace(0, 255, size)
    y = np.linspace(0, 255, size)
    xv, yv = np.meshgrid(x, y)
    base_img = ((xv + yv) / 2).astype(np.uint8)

    # Texture regions (high variance)
    texture_mask = np.random.rand(size, size) > 0.5
    texture = np.random.randint(0, 100, (size, size), dtype=np.uint8)
    import cv2
    base_img = np.where(texture_mask, cv2.add(base_img, texture), base_img)
    return base_img

def test_embed_extract_procedural_smoke():
    config = WatermarkConfig(capacity_per_frame=64)
    image = generate_procedural_frame(size=128, seed=42)

    np.random.seed(123)
    payload = np.random.choice([0, 1], size=64).astype(np.uint8)

    watermarked = embed_watermark(image, payload, config)
    extracted = extract_watermark(watermarked, len(payload), config)

    assert len(payload) == len(extracted)
    np.testing.assert_array_equal(payload, extracted)

def test_embed_extract_jpeg_smoke():
    config = WatermarkConfig(capacity_per_frame=64, alpha_base=30.0)
    image = generate_procedural_frame(size=256, seed=10)

    np.random.seed(99)
    payload = np.random.choice([0, 1], size=64).astype(np.uint8)

    watermarked = embed_watermark(image, payload, config)

    from watermarking.attacks import attack_jpeg
    attacked = attack_jpeg(watermarked, quality=90)

    extracted = extract_watermark(attacked, len(payload), config)

    # We expect a perfect or near-perfect extraction for light JPEG
    from watermarking.evaluation import calculate_ber
    ber = calculate_ber(payload, extracted)
    assert ber == 0.0, f"Expected 0.0 BER on light JPEG, got {ber}"
