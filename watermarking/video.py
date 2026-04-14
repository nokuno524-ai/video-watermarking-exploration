import cv2
import numpy as np
import os
from typing import List, Tuple
from .config import WatermarkConfig
from .embedding import embed_watermark
from .extraction import extract_watermark

def embed_video(input_path: str, output_path: str, payload: np.ndarray, config: WatermarkConfig) -> None:
    """
    Embed a watermark into a video file frame by frame.

    Reads a video, converts each frame to YUV, embeds the watermark into the Y channel,
    and writes out the video using MP4V codec.

    Args:
        input_path: Path to input video
        output_path: Path to output watermarked video
        payload: Binary payload to embed
        config: Configuration object
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {input_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Use MP4V codec for standard mp4
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height), isColor=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert to YUV (we only watermark the Y/luminance channel)
        yuv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
        y_channel = yuv_frame[:, :, 0]

        # Embed watermark
        watermarked_y = embed_watermark(y_channel, payload, config)

        # Put back into frame
        yuv_frame[:, :, 0] = watermarked_y
        watermarked_bgr = cv2.cvtColor(yuv_frame, cv2.COLOR_YUV2BGR)

        out.write(watermarked_bgr)

    cap.release()
    out.release()

def extract_video(input_path: str, payload_size: int, config: WatermarkConfig, num_frames: int = 10) -> np.ndarray:
    """
    Extract a watermark from a video.

    Extracts the payload from multiple frames and averages the votes
    for better robustness.

    Args:
        input_path: Path to watermarked video
        payload_size: Expected size of the payload
        config: Configuration object
        num_frames: Number of frames to sample and average

    Returns:
        np.ndarray: Extracted binary payload
    """
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {input_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Select frames evenly spaced
    if total_frames > 0:
        step = max(1, total_frames // num_frames)
        frame_indices = list(range(0, total_frames, step))[:num_frames]
    else:
        # Fallback if frame count is unavailable
        frame_indices = list(range(num_frames))

    extracted_payloads = []

    current_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if current_idx in frame_indices:
            yuv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2YUV)
            y_channel = yuv_frame[:, :, 0]

            payload = extract_watermark(y_channel, payload_size, config)
            extracted_payloads.append(payload)

        current_idx += 1
        if len(extracted_payloads) >= num_frames:
            break

    cap.release()

    if not extracted_payloads:
        raise ValueError("Could not read any frames from video")

    # Majority voting across frames
    stacked = np.stack(extracted_payloads)
    summed = np.sum(stacked, axis=0)
    final_payload = (summed > (len(extracted_payloads) / 2)).astype(np.uint8)

    return final_payload
