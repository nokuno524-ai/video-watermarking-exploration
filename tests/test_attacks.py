import numpy as np
import pytest
from watermarking.config import WatermarkConfig
from watermarking.embedding import embed_watermark
from watermarking.extraction import extract_watermark
from watermarking.evaluation import calculate_ber
from watermarking.attacks import (
    attack_jpeg,
    attack_scale,
    attack_crop,
    attack_rotate,
    attack_gaussian_noise,
    attack_frame_dropping
)

@pytest.fixture
def base_setup():
    np.random.seed(42)
    config = WatermarkConfig(capacity_per_frame=64, alpha_base=30.0) # slightly stronger alpha for attack robustness
    # Create an image that isn't just noise, but has some smooth/texture regions
    img = np.zeros((256, 256), dtype=np.uint8)
    for i in range(256):
        for j in range(256):
            img[i, j] = int(128 + 50 * np.sin(i / 10.0) + 50 * np.cos(j / 10.0))

    payload = np.random.randint(0, 2, 64, dtype=np.uint8)
    watermarked = embed_watermark(img, payload, config)
    return config, payload, watermarked

def test_attack_jpeg(base_setup):
    config, payload, watermarked = base_setup

    attacked = attack_jpeg(watermarked, quality=80)
    extracted = extract_watermark(attacked, len(payload), config)

    ber = calculate_ber(payload, extracted)
    # JPEG Q=80 should be fairly robust
    assert ber < 0.1, f"High BER for JPEG attack: {ber}"

def test_attack_scale(base_setup):
    config, payload, watermarked = base_setup

    attacked = attack_scale(watermarked, scale_factor=0.8)
    extracted = extract_watermark(attacked, len(payload), config)

    ber = calculate_ber(payload, extracted)
    # Scaling can shift blocks a bit, but should still be somewhat recoverable
    assert ber < 0.2, f"High BER for Scale attack: {ber}"

def test_attack_crop(base_setup):
    config, payload, watermarked = base_setup

    # Crop out 20% of the image (keep 80%)
    attacked = attack_crop(watermarked, crop_ratio=0.8)
    extracted = extract_watermark(attacked, len(payload), config)

    ber = calculate_ber(payload, extracted)
    assert ber < 0.2, f"High BER for Crop attack: {ber}"

def test_attack_gaussian_noise(base_setup):
    config, payload, watermarked = base_setup

    attacked = attack_gaussian_noise(watermarked, sigma=5.0)
    extracted = extract_watermark(attacked, len(payload), config)

    ber = calculate_ber(payload, extracted)
    assert ber < 0.1, f"High BER for Gaussian Noise attack: {ber}"

def test_attack_rotate(base_setup):
    config, payload, watermarked = base_setup

    attacked = attack_rotate(watermarked, angle=2.0)
    extracted = extract_watermark(attacked, len(payload), config)

    ber = calculate_ber(payload, extracted)
    # Rotation is tricky for block DCT, expect higher BER but shouldn't be completely random (0.5)
    assert ber < 0.35, f"High BER for Rotate attack: {ber}"

def test_attack_frame_dropping():
    frames = [np.zeros((10, 10)) for _ in range(10)]
    frames[0] = np.ones((10, 10))

    attacked_frames = attack_frame_dropping(frames, drop_ratio=0.2)
    assert len(attacked_frames) == 10
