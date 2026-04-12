import numpy as np
import pytest
from watermarking.attacks import (
    attack_jpeg, attack_scale, attack_crop,
    attack_rotate, attack_gaussian_noise, attack_frame_dropping
)

@pytest.fixture
def dummy_image():
    np.random.seed(42)
    return np.random.randint(0, 256, (128, 128), dtype=np.uint8)

def test_attack_jpeg(dummy_image):
    attacked = attack_jpeg(dummy_image, 50)
    assert attacked.shape == dummy_image.shape
    assert attacked.dtype == np.uint8

def test_attack_scale(dummy_image):
    attacked = attack_scale(dummy_image, 0.5)
    assert attacked.shape == dummy_image.shape

def test_attack_crop(dummy_image):
    attacked = attack_crop(dummy_image, 0.5)
    assert attacked.shape == dummy_image.shape
    # Check that outer region is zeroed
    assert np.all(attacked[0:10, :] == 0)

def test_attack_rotate(dummy_image):
    attacked = attack_rotate(dummy_image, 5.0)
    assert attacked.shape == dummy_image.shape

def test_attack_gaussian_noise(dummy_image):
    attacked = attack_gaussian_noise(dummy_image, 10.0)
    assert attacked.shape == dummy_image.shape
    assert attacked.dtype == np.uint8
    # Should not be exactly equal
    assert not np.array_equal(dummy_image, attacked)

def test_attack_frame_dropping():
    np.random.seed(42)
    frames = [np.random.randint(0, 256, (64, 64), dtype=np.uint8) for _ in range(10)]
    attacked_frames = attack_frame_dropping(frames, 0.2)
    assert len(attacked_frames) == 10

    # We should have dropped ~2 frames, which means some frames are identical
    identical_count = sum(1 for i in range(1, 10) if np.array_equal(attacked_frames[i], attacked_frames[i-1]))
    # or some frames are zeroes
    zero_count = sum(1 for i in range(10) if np.all(attacked_frames[i] == 0))

    assert identical_count > 0 or zero_count > 0
