import numpy as np
import pytest
from watermarking.config import WatermarkConfig
from watermarking.embedding import (
    calculate_block_variance,
    get_adaptive_alpha,
    generate_pn_sequence,
    embed_watermark
)

def test_calculate_block_variance():
    img = np.zeros((16, 16), dtype=np.uint8)
    img[:8, :8] = 100
    img[8:, 8:] = 200

    # Block 0,0 has variance 0 (all 100)
    # Block 1,1 has variance 0 (all 200)
    # But wait, variances are calculated on 8x8 blocks, so they should all be 0
    variances = calculate_block_variance(img, block_size=8)
    assert variances.shape == (2, 2)
    assert np.all(variances == 0)

    # Let's make a block with non-zero variance
    img[0, 0] = 50
    variances = calculate_block_variance(img, block_size=8)
    assert variances[0, 0] > 0
    assert variances[0, 1] == 0

def test_get_adaptive_alpha():
    config = WatermarkConfig(alpha_base=20.0, jnd_threshold=10.0)

    # High variance
    assert get_adaptive_alpha(25.0, config) == 30.0

    # Medium variance
    assert get_adaptive_alpha(15.0, config) == 20.0

    # Low variance
    assert get_adaptive_alpha(5.0, config) == 10.0

def test_generate_pn_sequence():
    seq1 = generate_pn_sequence(seed=42, length=16)
    seq2 = generate_pn_sequence(seed=42, length=16)
    seq3 = generate_pn_sequence(seed=43, length=16)

    assert len(seq1) == 16
    assert np.all(np.isin(seq1, [-1, 1]))
    assert np.array_equal(seq1, seq2)
    assert not np.array_equal(seq1, seq3)

def test_embed_watermark_capacity_exceeded():
    config = WatermarkConfig(capacity_per_frame=10)
    img = np.zeros((32, 32), dtype=np.uint8)
    payload = np.zeros(20, dtype=np.uint8)

    with pytest.raises(AssertionError):
        embed_watermark(img, payload, config)

def test_embed_watermark_runs():
    config = WatermarkConfig(capacity_per_frame=128)
    img = np.random.randint(0, 256, (64, 64), dtype=np.uint8)
    payload = np.random.randint(0, 2, 64, dtype=np.uint8)

    watermarked = embed_watermark(img, payload, config)
    assert watermarked.shape == img.shape
    # Ensure it's not identical (watermark was embedded)
    assert not np.array_equal(img, watermarked)
