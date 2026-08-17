import os
import json
import subprocess
import numpy as np
import cv2
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime
from watermarking.config import WatermarkConfig
from watermarking.embedding import embed_watermark
from watermarking.extraction import extract_watermark
from watermarking.evaluation import calculate_psnr, calculate_ber, calculate_ssim, calculate_sequence_psnr, calculate_sequence_ssim
from sklearn.metrics import roc_curve, auc
from watermarking.attacks import (
    attack_jpeg, attack_scale, attack_crop,
    attack_rotate, attack_gaussian_noise, attack_reencode
)

def get_git_sha():
    try:
        sha = subprocess.check_output(['git', 'rev-parse', 'HEAD']).decode('ascii').strip()
        return sha
    except Exception:
        return "unknown"

def generate_procedural_frame(size: int = 512, seed: int = 42) -> np.ndarray:
    np.random.seed(seed)

    # Base gradient (smooth region)
    x = np.linspace(0, 255, size)
    y = np.linspace(0, 255, size)
    xv, yv = np.meshgrid(x, y)
    base_img = ((xv + yv) / 2).astype(np.uint8)

    # Texture regions (high variance)
    texture_mask = np.random.rand(size, size) > 0.5
    texture = np.random.randint(0, 100, (size, size), dtype=np.uint8)
    base_img = np.where(texture_mask, cv2.add(base_img, texture), base_img)

    # Shape overlay (edges)
    cv2.circle(base_img, (size//4, size//4), size//8, 255, -1)
    cv2.rectangle(base_img, (size//2, size//2), (size*3//4, size*3//4), 0, -1)

    return base_img

def evaluate_attack(attack_func, watermarked_img, payload, config, orig_img):
    attacked = attack_func(watermarked_img)
    extracted = extract_watermark(attacked, len(payload), config)

    psnr = calculate_psnr(orig_img, attacked)
    ssim_val = calculate_ssim(orig_img, attacked)
    ber = calculate_ber(payload, extracted)

    # Calculate Detection Rate (ROC/AUC based on bit matching threshold)
    # This simulates a detector evaluating match score vs a random sequence
    match_score = np.sum(extracted == payload) / len(payload)

    # For AUC we generate fake random payloads for negative samples
    y_true = []
    y_scores = []

    # 1 True positive sample
    y_true.append(1)
    y_scores.append(match_score)

    # Generate negative samples (random payloads extracted from same image)
    for _ in range(20):
        random_p = np.random.choice([0, 1], size=len(payload)).astype(np.uint8)
        neg_score = np.sum(extracted == random_p) / len(payload)
        y_true.append(0)
        y_scores.append(neg_score)

    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)

    return psnr, ssim_val, ber, roc_auc

def run_benchmark():
    os.makedirs('results', exist_ok=True)
    git_sha = get_git_sha()

    seed = 42
    np.random.seed(seed)
    img_size = 512

    img = generate_procedural_frame(size=img_size, seed=seed)

    config = WatermarkConfig(capacity_per_frame=128)
    payload = np.random.choice([0, 1], size=config.capacity_per_frame).astype(np.uint8)

    watermarked = embed_watermark(img, payload, config)

    attacks = []

    # JPEG Sweep
    for q in [95, 90, 70, 50, 30, 10]:
        attacks.append((f"JPEG QF={q}", lambda x, q=q: attack_jpeg(x, q)))

    # Scaling Sweep
    for s in [0.25, 0.5, 0.75, 1.25, 1.5, 2.0]:
        attacks.append((f"Scale {int(s*100)}%", lambda x, s=s: attack_scale(x, s)))

    # Crop Sweep (Random vs Center)
    for c in [0.75, 0.5, 0.25]:
        attacks.append((f"Crop Center {int(c*100)}%", lambda x, c=c: attack_crop(x, c, center=True)))
        attacks.append((f"Crop Random {int(c*100)}%", lambda x, c=c: attack_crop(x, c, random_seed=seed, center=False)))

    # Rotation Sweep
    for r in [-15, -5, 5, 15]:
        attacks.append((f"Rotate {r}°", lambda x, r=r: attack_rotate(x, r)))

    # Noise Sweep
    for n in [5, 10, 20, 30]:
        attacks.append((f"Gaussian Noise σ={n}", lambda x, n=n: attack_gaussian_noise(x, n, random_seed=seed)))

    # Re-encode Sweep
    for codec in ['mp4v', 'avc1']:
        attacks.append((f"Re-encode {codec}", lambda x, c=codec: attack_reencode(x, codec=c)))

    results = []

    # No Attack Base
    base_psnr, base_ssim, base_ber, base_auc = evaluate_attack(lambda x: x, watermarked, payload, config, img)
    results.append({
        'Attack': 'No Attack',
        'PSNR': base_psnr,
        'SSIM': base_ssim,
        'BER': base_ber * 100,
        'AUC': base_auc
    })

    for name, attack_func in attacks:
        psnr, ssim_val, ber, roc_auc = evaluate_attack(attack_func, watermarked, payload, config, img)
        results.append({
            'Attack': name,
            'PSNR': psnr,
            'SSIM': ssim_val,
            'BER': ber * 100,
            'AUC': roc_auc
        })

    # Video Sequence Dropping Attack (Simulates Temporal Extraction)
    from watermarking.attacks import attack_frame_dropping

    # Generate 10 similar frames to simulate video
    frames = [generate_procedural_frame(size=img_size, seed=seed+i) for i in range(10)]
    wm_frames = [embed_watermark(f, payload, config) for f in frames]

    drop_ratios = [0.10, 0.25]
    for drop in drop_ratios:
        att_frames = attack_frame_dropping(wm_frames, drop)

        # We test extraction from first frame to match original code structure,
        # normally we'd temporal vote across all, but we stick to frame level for simplicity in benchmark loop.
        ext_seq = extract_watermark(att_frames[0], len(payload), config)
        seq_psnr = calculate_sequence_psnr(frames, att_frames)
        seq_ssim = calculate_sequence_ssim(frames, att_frames)
        seq_ber = calculate_ber(payload, ext_seq)

        # Calculate AUC
        y_true = [1] + [0]*20
        match = np.sum(ext_seq == payload)/len(payload)
        y_scores = [match] + [np.sum(ext_seq == np.random.choice([0, 1], len(payload)))/len(payload) for _ in range(20)]
        fpr, tpr, _ = roc_curve(y_true, y_scores)
        seq_auc = auc(fpr, tpr)

        results.append({
            'Attack': f'Frame Drop {int(drop*100)}%',
            'PSNR': seq_psnr,
            'SSIM': seq_ssim,
            'BER': seq_ber * 100,
            'AUC': seq_auc
        })

    df = pd.DataFrame(results)

    # Print Markdown Table
    print("| Attack | PSNR (dB) | SSIM | BER (%) | AUC |")
    print("|---|---|---|---|---|")
    for _, row in df.iterrows():
        psnr_str = f"{row['PSNR']:.2f}" if row['PSNR'] != float('inf') else "inf"
        print(f"| {row['Attack']} | {psnr_str} | {row['SSIM']:.4f} | {row['BER']:.2f}% | {row['AUC']:.4f} |")

    # Alpha Sweep for Capacity vs Robustness
    alpha_sweeps = [10.0, 20.0, 30.0, 40.0, 50.0]
    capacities = [64, 128, 256]

    sweep_results = []
    for c in capacities:
        for a in alpha_sweeps:
            cfg = WatermarkConfig(capacity_per_frame=c, alpha_base=a)
            p = np.random.choice([0, 1], size=c).astype(np.uint8)
            wm = embed_watermark(img, p, cfg)

            base_psnr = calculate_psnr(img, wm)

            # Test robustness against a standard attack (JPEG 50)
            att = attack_jpeg(wm, 50)
            ext = extract_watermark(att, len(p), cfg)
            ber = calculate_ber(p, ext)

            sweep_results.append({
                'Capacity': c,
                'Alpha': a,
                'PSNR': base_psnr,
                'BER_JPEG50': ber * 100
            })

    sweep_df = pd.DataFrame(sweep_results)

    import matplotlib.pyplot as plt
    plt.figure(figsize=(10, 6))
    for c in capacities:
        sub_df = sweep_df[sweep_df['Capacity'] == c]
        plt.plot(sub_df['PSNR'], sub_df['BER_JPEG50'], marker='o', label=f'Capacity {c} bits')

    plt.xlabel('PSNR (Quality)')
    plt.ylabel('BER (%) under JPEG QF=50 (Robustness)')
    plt.title('Quality vs Robustness Tradeoff')
    plt.legend()
    plt.grid(True)
    plot_path = os.path.join('results', 'tradeoff_curve.png')
    plt.savefig(plot_path)
    plt.close()

    # Save outputs
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    metadata = {
        'git_sha': git_sha,
        'seed': seed,
        'image_size': img_size,
        'timestamp': timestamp,
        'config': {
            'alpha_base': config.alpha_base,
            'capacity': config.capacity_per_frame,
            'jnd_threshold': config.jnd_threshold,
            'block_size': config.block_size
        }
    }

    with open(os.path.join('results', 'metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=4)

    df.to_csv(os.path.join('results', 'benchmark_results.csv'), index=False)
    sweep_df.to_csv(os.path.join('results', 'sweep_results.csv'), index=False)

    print(f"\nResults and plots saved to results/ directory. (Git SHA: {git_sha})")

if __name__ == "__main__":
    run_benchmark()
