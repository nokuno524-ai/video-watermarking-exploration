import cv2
import numpy as np
from typing import List

def attack_jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    """
    Apply JPEG compression attack.

    This simulates standard JPEG lossy compression, which quantizes DCT coefficients.
    Formula essentially applies: DCT -> Quantize(Q) -> Dequantize(Q) -> IDCT

    Args:
        image: Single channel image (uint8)
        quality: JPEG compression quality (1-100)

    Returns:
        np.ndarray: Compressed image
    """
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    result, encimg = cv2.imencode('.jpg', image, encode_param)
    if not result:
        return image
    decimg = cv2.imdecode(encimg, cv2.IMREAD_GRAYSCALE)
    return decimg

def attack_scale(image: np.ndarray, scale_factor: float) -> np.ndarray:
    r"""
    Apply scaling attack, restoring to original size.

    Simulates geometric scaling (downsampling/upsampling).
    $I_{scaled}(x, y) = I(\lfloor x / s \rfloor, \lfloor y / s \rfloor)$

    Args:
        image: Single channel image (uint8)
        scale_factor: Scaling factor (>0)

    Returns:
        np.ndarray: Scaled and restored image
    """
    h, w = image.shape
    new_h, new_w = int(h * scale_factor), int(w * scale_factor)
    scaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    restored = cv2.resize(scaled, (w, h), interpolation=cv2.INTER_CUBIC)
    return restored

def attack_crop(image: np.ndarray, crop_ratio: float, random_seed: int = None, center: bool = True) -> np.ndarray:
    """
    Apply cropping attack, padding the missing area with zeros.

    Simulates malicious cropping by keeping only a region of the image.

    Args:
        image: Single channel image (uint8)
        crop_ratio: Ratio of original size to keep (0 to 1)
        random_seed: Random seed for cropping position (if not center)
        center: Whether to crop from the center (default True)

    Returns:
        np.ndarray: Cropped and padded image
    """
    h, w = image.shape
    crop_h, crop_w = int(h * crop_ratio), int(w * crop_ratio)

    if center:
        start_y = (h - crop_h) // 2
        start_x = (w - crop_w) // 2
    else:
        if random_seed is not None:
            np.random.seed(random_seed)
        start_y = np.random.randint(0, h - crop_h + 1) if h > crop_h else 0
        start_x = np.random.randint(0, w - crop_w + 1) if w > crop_w else 0

    cropped = np.zeros_like(image)
    cropped[start_y:start_y+crop_h, start_x:start_x+crop_w] = image[start_y:start_y+crop_h, start_x:start_x+crop_w]
    return cropped

def attack_rotate(image: np.ndarray, angle: float) -> np.ndarray:
    """
    Apply rotation attack, then rotate back.

    Simulates geometric rotation.

    Args:
        image: Single channel image (uint8)
        angle: Rotation angle in degrees

    Returns:
        np.ndarray: Rotated and restored image
    """
    h, w = image.shape
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # Rotate back to attempt extraction
    matrix_inv = cv2.getRotationMatrix2D(center, -angle, 1.0)
    restored = cv2.warpAffine(rotated, matrix_inv, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return restored

def attack_gaussian_noise(image: np.ndarray, sigma: float, random_seed: int = None) -> np.ndarray:
    r"""
    Apply Gaussian noise attack.

    Adds zero-mean Gaussian noise to the image:
    $I_{noisy} = I + \mathcal{N}(0, \sigma^2)$

    Args:
        image: Single channel image (uint8)
        sigma: Standard deviation of the Gaussian noise
        random_seed: Random seed for noise generation

    Returns:
        np.ndarray: Noisy image
    """
    if random_seed is not None:
        np.random.seed(random_seed)
    noise = np.random.normal(0, sigma, image.shape)
    noisy_image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy_image

def attack_reencode(image: np.ndarray, codec: str = 'mp4v', temp_file: str = "temp_reencode.mp4") -> np.ndarray:
    """
    Simulate video re-encoding attack.
    Saves the image to a video file, then reads it back.

    Args:
        image: Single channel image (uint8)
        codec: FourCC codec code
        temp_file: Temporary file name

    Returns:
        np.ndarray: Re-encoded image
    """
    import os
    h, w = image.shape

    # We must replicate the channel to 3 channels as VideoWriter expects color if isColor=True
    # OpenCV's mp4v often struggles with grayscale output without specific setups.
    img_color = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    fourcc = cv2.VideoWriter_fourcc(*codec)
    out = cv2.VideoWriter(temp_file, fourcc, 30.0, (w, h), isColor=True)
    if not out.isOpened():
        return image

    out.write(img_color)
    out.release()

    cap = cv2.VideoCapture(temp_file)
    if not cap.isOpened():
        if os.path.exists(temp_file):
            os.remove(temp_file)
        return image

    ret, frame = cap.read()
    cap.release()

    if os.path.exists(temp_file):
        os.remove(temp_file)

    if ret:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return image

def attack_frame_dropping(frames: List[np.ndarray], drop_ratio: float) -> List[np.ndarray]:
    """
    Apply frame dropping attack on a list of frames.

    Simulates temporal synchronization loss by dropping frames
    and duplicating the previous frame.

    Args:
        frames: List of video frames
        drop_ratio: Ratio of frames to drop (0 to 1)

    Returns:
        List[np.ndarray]: Attacked frame list of same length
    """
    num_frames = len(frames)
    num_drop = int(num_frames * drop_ratio)

    indices_to_drop = np.random.choice(num_frames, num_drop, replace=False)

    attacked_frames = []
    for i in range(num_frames):
        if i not in indices_to_drop:
            attacked_frames.append(frames[i].copy())
        else:
            # Replicate previous frame or append zero frame
            if len(attacked_frames) > 0:
                attacked_frames.append(attacked_frames[-1].copy())
            else:
                attacked_frames.append(np.zeros_like(frames[i]))

    return attacked_frames
