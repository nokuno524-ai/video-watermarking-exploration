import cv2
import numpy as np

def attack_jpeg(image: np.ndarray, quality: int) -> np.ndarray:
    """Apply JPEG compression attack."""
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    result, encimg = cv2.imencode('.jpg', image, encode_param)
    if not result:
        return image
    decimg = cv2.imdecode(encimg, cv2.IMREAD_GRAYSCALE)
    return decimg

def attack_scale(image: np.ndarray, scale_factor: float) -> np.ndarray:
    """Apply scaling attack, restoring to original size."""
    h, w = image.shape
    new_h, new_w = int(h * scale_factor), int(w * scale_factor)
    scaled = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    restored = cv2.resize(scaled, (w, h), interpolation=cv2.INTER_CUBIC)
    return restored

def attack_crop(image: np.ndarray, crop_ratio: float) -> np.ndarray:
    """Apply cropping attack, padding the missing area with zeros."""
    h, w = image.shape
    crop_h, crop_w = int(h * crop_ratio), int(w * crop_ratio)

    start_y = (h - crop_h) // 2
    start_x = (w - crop_w) // 2

    cropped = np.zeros_like(image)
    cropped[start_y:start_y+crop_h, start_x:start_x+crop_w] = image[start_y:start_y+crop_h, start_x:start_x+crop_w]
    return cropped

def attack_rotate(image: np.ndarray, angle: float) -> np.ndarray:
    """Apply rotation attack, then rotate back."""
    h, w = image.shape
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)

    # Rotate back to attempt extraction
    matrix_inv = cv2.getRotationMatrix2D(center, -angle, 1.0)
    restored = cv2.warpAffine(rotated, matrix_inv, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return restored

def attack_gaussian_noise(image: np.ndarray, sigma: float) -> np.ndarray:
    """Apply Gaussian noise attack."""
    noise = np.random.normal(0, sigma, image.shape)
    noisy_image = np.clip(image.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    return noisy_image

def attack_frame_dropping(frames: list, drop_ratio: float) -> list:
    """Apply frame dropping attack on a list of frames."""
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
