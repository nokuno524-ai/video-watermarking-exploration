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

def calculate_sequence_psnr(originals: list[np.ndarray], compresseds: list[np.ndarray]) -> float:
    """Calculate average PSNR over a sequence of frames."""
    if not originals or len(originals) != len(compresseds):
        raise ValueError("Originals and compresseds must be equal length lists")
    psnrs = [calculate_psnr(o, c) for o, c in zip(originals, compresseds)]
    valid_psnrs = [p for p in psnrs if p != float('inf')]
    if not valid_psnrs:
        return float('inf')
    return float(np.mean(valid_psnrs))

def calculate_sequence_ssim(originals: list[np.ndarray], compresseds: list[np.ndarray]) -> float:
    """Calculate average SSIM over a sequence of frames."""
    if not originals or len(originals) != len(compresseds):
        raise ValueError("Originals and compresseds must be equal length lists")
    return float(np.mean([calculate_ssim(o, c) for o, c in zip(originals, compresseds)]))

def calculate_ber(original_payload: np.ndarray, extracted_payload: np.ndarray) -> float:
    """Calculate Bit Error Rate (BER) between original and extracted payload."""
    if len(original_payload) != len(extracted_payload):
        raise ValueError("Payload lengths must match")
    errors = np.sum(original_payload != extracted_payload)
    return float(errors) / len(original_payload)
