import os
import cv2
import numpy as np
import pytest
from watermarking.config import WatermarkConfig
from watermarking.video import embed_video, extract_video
from watermarking.evaluation import calculate_ber

def create_dummy_video(path: str, frames: int = 5, width: int = 128, height: int = 128):
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(path, fourcc, 10.0, (width, height), isColor=True)

    np.random.seed(42)
    for i in range(frames):
        # Create some structured pattern so compression doesn't destroy everything
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        for y in range(height):
            for x in range(width):
                val = int(128 + 50 * np.sin(y / 5.0) + 50 * np.cos(x / 5.0))
                frame[y, x] = [val, val, val]

        out.write(frame)
    out.release()

def test_video_pipeline(tmp_path):
    input_video = str(tmp_path / "input.mp4")
    output_video = str(tmp_path / "output.mp4")

    # Create a short dummy video
    create_dummy_video(input_video, frames=3)

    config = WatermarkConfig(capacity_per_frame=32, alpha_base=40.0)
    payload = np.random.randint(0, 2, 32, dtype=np.uint8)

    # Embed
    embed_video(input_video, output_video, payload, config)
    assert os.path.exists(output_video)

    # Extract (extract_video uses majority voting over multiple frames)
    # Even with video compression (MP4V), it should be somewhat robust
    extracted = extract_video(output_video, len(payload), config, num_frames=3)

    ber = calculate_ber(payload, extracted)
    # Depending on OpenCV's built-in MP4 compression, BER might not be 0, but should be < 0.2
    assert ber < 0.2, f"Video extraction failed with high BER: {ber}"

def test_extract_video_invalid_path():
    config = WatermarkConfig()
    with pytest.raises(ValueError):
        extract_video("non_existent.mp4", 10, config)
