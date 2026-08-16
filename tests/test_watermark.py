import numpy as np
import pytest
from watermark.config import WatermarkConfig
from watermark.embedding import embed_watermark
from watermark.extraction import extract_watermark, detect_watermark
from watermark.attacks import attack_gaussian_noise, attack_jpeg, attack_brightness

@pytest.fixture
def config():
    return WatermarkConfig(capacity_per_frame=64)

@pytest.fixture
def test_image():
    np.random.seed(42)
    return np.random.randint(0, 256, (256, 256), dtype=np.uint8)

@pytest.fixture
def synthetic_pattern():
    img = np.zeros((256, 256), dtype=np.uint8)
    img[::16, ::16] = 255
    return img

def test_roundtrip_clean(test_image, config):
    np.random.seed(123)
    payload = np.random.randint(0, 2, 64, dtype=np.uint8)

    watermarked = embed_watermark(test_image, payload, config)
    extracted = extract_watermark(watermarked, 64, config)

    np.testing.assert_array_equal(payload, extracted)

def test_roundtrip_synthetic(synthetic_pattern, config):
    np.random.seed(123)
    payload = np.random.randint(0, 2, 64, dtype=np.uint8)

    watermarked = embed_watermark(synthetic_pattern, payload, config)
    extracted = extract_watermark(watermarked, 64, config)

    np.testing.assert_array_equal(payload, extracted)

def test_detect_clean(test_image, config):
    np.random.seed(123)
    payload = np.random.randint(0, 2, 64, dtype=np.uint8)

    clean_score = detect_watermark(test_image, config)

    watermarked = embed_watermark(test_image, payload, config)
    watermarked_score = detect_watermark(watermarked, config)

    assert watermarked_score > clean_score + 50
    assert watermarked_score > 20.0

@pytest.mark.parametrize("attack_func, param", [
    (attack_gaussian_noise, 5),
    (attack_jpeg, 90),
    (attack_brightness, 20)
])
def test_robustness_light_attacks(test_image, config, attack_func, param):
    np.random.seed(123)
    payload = np.random.randint(0, 2, 64, dtype=np.uint8)

    watermarked = embed_watermark(test_image, payload, config)
    attacked = attack_func(watermarked, param)

    extracted = extract_watermark(attacked, 64, config)

    # Allow at most 1 bit error for light attacks
    errors = np.sum(payload != extracted)
    assert errors <= 1
