import numpy as np
from watermarking.config import WatermarkConfig
from watermarking.embedding import embed_watermark
from watermarking.extraction import extract_watermark
from watermarking.evaluation import calculate_ber

def test_embed_extract_pipeline():
    np.random.seed(42)
    config = WatermarkConfig(capacity_per_frame=128)

    # Create a random image (like a flat patch with some noise)
    img = np.random.randint(100, 150, (256, 256), dtype=np.uint8)

    # Generate random payload
    payload = np.random.randint(0, 2, 128, dtype=np.uint8)

    # Embed
    watermarked = embed_watermark(img, payload, config)

    # Extract
    extracted_payload = extract_watermark(watermarked, len(payload), config)

    # Check BER
    ber = calculate_ber(payload, extracted_payload)
    assert ber == 0.0, f"Extraction failed with BER: {ber}"

def test_embed_extract_small_payload():
    np.random.seed(42)
    config = WatermarkConfig(capacity_per_frame=128)

    img = np.random.randint(0, 256, (128, 128), dtype=np.uint8)
    payload = np.random.randint(0, 2, 16, dtype=np.uint8)

    watermarked = embed_watermark(img, payload, config)
    extracted_payload = extract_watermark(watermarked, len(payload), config)

    ber = calculate_ber(payload, extracted_payload)
    assert ber == 0.0, f"Extraction failed with BER: {ber}"
