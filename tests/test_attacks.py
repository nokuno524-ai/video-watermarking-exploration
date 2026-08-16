import numpy as np
import pytest
from watermark.attacks import (
    attack_jpeg, attack_scale, attack_crop,
    attack_rotate, attack_gaussian_noise,
    attack_brightness, attack_contrast,
    attack_frame_dropping
)

@pytest.fixture
def dummy_image():
    np.random.seed(42)
    return np.random.randint(0, 256, (128, 128), dtype=np.uint8)

@pytest.mark.parametrize("quality", [90, 50, 10])
def test_attack_jpeg(dummy_image, quality):
    attacked = attack_jpeg(dummy_image, quality)
    assert attacked.shape == dummy_image.shape
    assert attacked.dtype == np.uint8

@pytest.mark.parametrize("scale", [0.5, 1.5])
def test_attack_scale(dummy_image, scale):
    attacked = attack_scale(dummy_image, scale)
    assert attacked.shape == dummy_image.shape
    assert attacked.dtype == np.uint8

@pytest.mark.parametrize("ratio", [0.1, 0.5])
def test_attack_crop(dummy_image, ratio):
    attacked = attack_crop(dummy_image, ratio)
    assert attacked.shape == dummy_image.shape
    assert attacked.dtype == np.uint8

@pytest.mark.parametrize("angle", [5.0, -10.0])
def test_attack_rotate(dummy_image, angle):
    attacked = attack_rotate(dummy_image, angle)
    assert attacked.shape == dummy_image.shape
    assert attacked.dtype == np.uint8

@pytest.mark.parametrize("sigma", [5, 20])
def test_attack_gaussian_noise(dummy_image, sigma):
    attacked = attack_gaussian_noise(dummy_image, sigma)
    assert attacked.shape == dummy_image.shape
    assert attacked.dtype == np.uint8

@pytest.mark.parametrize("shift", [50, -50])
def test_attack_brightness(dummy_image, shift):
    attacked = attack_brightness(dummy_image, shift)
    assert attacked.shape == dummy_image.shape
    assert attacked.dtype == np.uint8

@pytest.mark.parametrize("factor", [0.5, 1.5])
def test_attack_contrast(dummy_image, factor):
    attacked = attack_contrast(dummy_image, factor)
    assert attacked.shape == dummy_image.shape
    assert attacked.dtype == np.uint8

def test_attack_frame_dropping(dummy_image):
    frames = [dummy_image] * 10
    attacked = attack_frame_dropping(frames, 0.2)
    assert len(attacked) == 10
    for f in attacked:
        assert f.shape == dummy_image.shape
