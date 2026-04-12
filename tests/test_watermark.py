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
