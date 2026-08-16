import numpy as np
import cv2
from watermark.config import WatermarkConfig
from watermark.embedding import embed_watermark
from watermark.extraction import extract_watermark, detect_watermark
from watermark.evaluation import calculate_psnr, calculate_ber
from watermark.attacks import (
    attack_jpeg, attack_scale, attack_crop,
    attack_rotate, attack_gaussian_noise,
    attack_brightness, attack_contrast
)

def run_benchmark():
    config = WatermarkConfig()

    # Create a test image (e.g., random noise simulating a frame or some gradient)
    np.random.seed(42)
    # 512x512 image
    base_img = np.linspace(0, 255, 512 * 512, dtype=np.uint8).reshape(512, 512)
    # Add some texture to it to trigger variance adaptations
    texture = np.random.randint(0, 50, (512, 512), dtype=np.uint8)
    img = cv2.add(base_img, texture)

    payload = np.random.choice([0, 1], size=config.capacity_per_frame)

    # Embed
    watermarked = embed_watermark(img, payload, config)

    # Base extraction without attack
    extracted_base = extract_watermark(watermarked, len(payload), config)
    base_psnr = calculate_psnr(img, watermarked)
    base_ber = calculate_ber(payload, extracted_base)

    attacks = [
        ("No Attack", lambda x: x),
        ("JPEG QF=90", lambda x: attack_jpeg(x, 90)),
        ("JPEG QF=70", lambda x: attack_jpeg(x, 70)),
        ("JPEG QF=50", lambda x: attack_jpeg(x, 50)),
        ("JPEG QF=30", lambda x: attack_jpeg(x, 30)),
        ("JPEG QF=10", lambda x: attack_jpeg(x, 10)),
        ("Scale 50%", lambda x: attack_scale(x, 0.5)),
        ("Scale 150%", lambda x: attack_scale(x, 1.5)),
        ("Crop 10%", lambda x: attack_crop(x, 0.1)),
        ("Crop 25%", lambda x: attack_crop(x, 0.25)),
        ("Crop 50%", lambda x: attack_crop(x, 0.5)),
        ("Rotate 5°", lambda x: attack_rotate(x, 5.0)),
        ("Rotate -5°", lambda x: attack_rotate(x, -5.0)),
        ("Gaussian Noise σ=5", lambda x: attack_gaussian_noise(x, 5)),
        ("Gaussian Noise σ=10", lambda x: attack_gaussian_noise(x, 10)),
        ("Gaussian Noise σ=20", lambda x: attack_gaussian_noise(x, 20)),
        ("Brightness +50", lambda x: attack_brightness(x, 50)),
        ("Brightness -50", lambda x: attack_brightness(x, -50)),
        ("Contrast 1.5x", lambda x: attack_contrast(x, 1.5)),
        ("Contrast 0.5x", lambda x: attack_contrast(x, 0.5)),
    ]

    print("| Attack | PSNR (dB) | BER (%) | Detect Score |")
    print("|---|---|---|---|")

    for name, attack_func in attacks:
        attacked = attack_func(watermarked)
        extracted = extract_watermark(attacked, len(payload), config)

        psnr = calculate_psnr(img, attacked)
        ber = calculate_ber(payload, extracted)
        detect_score = detect_watermark(attacked, config)

        psnr_str = f"{psnr:.2f}" if psnr != float('inf') else "inf"
        print(f"| {name} | {psnr_str} | {ber * 100:.2f}% | {detect_score:.2f} |")

    # Frame dropping benchmark requires video frames
    from watermark.attacks import attack_frame_dropping

    # Let's generate a sequence of 10 identical frames (with slightly different noise)
    frames = []
    for _ in range(10):
        noise = np.random.randint(0, 5, (512, 512), dtype=np.uint8)
        frames.append(cv2.add(img, noise))

    watermarked_frames = [embed_watermark(f, payload, config) for f in frames]

    drop_attacks = [
        ("Frame Drop 10%", 0.10),
        ("Frame Drop 25%", 0.25)
    ]

    for name, ratio in drop_attacks:
        attacked_frames = attack_frame_dropping(watermarked_frames, ratio)
        # Extract from the first frame of the attacked sequence
        extracted = extract_watermark(attacked_frames[0], len(payload), config)
        ber = calculate_ber(payload, extracted)
        detect_score = detect_watermark(attacked_frames[0], config)
        print(f"| {name} | N/A | {ber * 100:.2f}% | {detect_score:.2f} |")

if __name__ == "__main__":
    run_benchmark()
