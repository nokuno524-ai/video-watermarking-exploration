import numpy as np
from skimage.metrics import structural_similarity as ssim
import cv2

def calculate_psnr(original: np.ndarray, compressed: np.ndarray) -> float:
    """Calculate Peak Signal-to-Noise Ratio (PSNR) between two images."""
    mse = np.mean((original.astype(np.float64) - compressed.astype(np.float64)) ** 2)
    if mse == 0:
        return float('inf')
    max_pixel = 255.0
    psnr = 20 * np.log10(max_pixel / np.sqrt(mse))
    return float(psnr)

def calculate_ssim(original: np.ndarray, compressed: np.ndarray) -> float:
    """Calculate Structural Similarity Index (SSIM) between two images."""
    return float(ssim(original, compressed, data_range=255))

def calculate_ber(original_payload: np.ndarray, extracted_payload: np.ndarray) -> float:
    """Calculate Bit Error Rate (BER) between original and extracted payload."""
    if len(original_payload) != len(extracted_payload):
        raise ValueError("Payload lengths must match")
    errors = np.sum(original_payload != extracted_payload)
    return float(errors) / len(original_payload)
