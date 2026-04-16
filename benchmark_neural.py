import torch
import pandas as pd
import matplotlib.pyplot as plt
import os

from watermarking.neural.config import NeuralWatermarkConfig
from watermarking.neural.model import HiDDeNNetwork, DifferentiableNoise, DifferentiableJPEG, DifferentiableScale, DifferentiableRotate
from watermarking.neural.utils import generate_random_payload, create_dummy_image, calculate_ber_tensor
from watermarking.evaluation import calculate_psnr # we might need to adapt this for torch or convert back

def evaluate_attack(model, img, payload, attack_layer, name):
    model.eval()
    attack_layer.eval() # for things like scale we want deterministic if possible, or we run it in training mode to simulate random attack
    # We want to force the attack layer to apply its transform even if we are in eval mode usually.
    # So we can manually set training=True for the attack layer, but eval for encoder/decoder.

    model.encoder.eval()
    model.decoder.eval()
    attack_layer.train() # force attack to run

    with torch.no_grad():
        watermarked_img = model.encoder(img, payload)
        attacked_img = attack_layer(watermarked_img)
        extracted_logits = model.decoder(attacked_img)

    ber = calculate_ber_tensor(payload, extracted_logits)

    # Calculate PSNR
    img_np = (img.squeeze(0).squeeze(0).cpu().numpy() * 255).clip(0, 255).astype('uint8')
    wm_np = (watermarked_img.squeeze(0).squeeze(0).cpu().numpy() * 255).clip(0, 255).astype('uint8')
    att_np = (attacked_img.squeeze(0).squeeze(0).cpu().numpy() * 255).clip(0, 255).astype('uint8')

    psnr = calculate_psnr(img_np, wm_np)
    # also we might care about psnr after attack, but standard benchmark measures against watermarked image quality.

    return {"Attack": name, "PSNR (dB)": psnr, "BER (%)": ber * 100}

def run_neural_benchmark():
    config = NeuralWatermarkConfig()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = HiDDeNNetwork(config).to(device)
    # Instead of training, we use randomly initialized weights which gives BER ~ 50%.
    # But let's just show the script runs and generates plots.
    # To get realistic numbers, we would need to load a pretrained model.
    # Since we are building a prototype module, testing the pipeline is the primary goal.

    img = create_dummy_image(1, config.channels, config.image_size).to(device)
    payload = generate_random_payload(1, config.payload_size).to(device)

    attacks = [
        ("No Attack", torch.nn.Identity()),
        ("Gaussian Noise std=0.02", DifferentiableNoise(0.02)),
        ("Gaussian Noise std=0.1", DifferentiableNoise(0.1)),
        ("JPEG QF~80 (approx)", DifferentiableJPEG(80)),
        ("JPEG QF~50 (approx)", DifferentiableJPEG(50)),
        ("Scale 0.5x", DifferentiableScale((0.5, 0.5))),
        ("Scale 1.5x", DifferentiableScale((1.5, 1.5))),
        ("Rotate 5 deg", DifferentiableRotate((5.0, 5.0))),
        ("Rotate -5 deg", DifferentiableRotate((-5.0, -5.0))),
    ]

    results = []
    print("Running neural benchmark...")
    for name, layer in attacks:
        res = evaluate_attack(model, img, payload, layer, name)
        results.append(res)
        print(f"{name}: PSNR={res['PSNR (dB)']:.2f}, BER={res['BER (%)']:.2f}%")

    df = pd.DataFrame(results)

    # Save CSV
    df.to_csv("neural_benchmark_results.csv", index=False)
    print("Saved neural_benchmark_results.csv")

    # Generate Plot
    plt.figure(figsize=(10, 6))
    plt.barh(df["Attack"], df["BER (%)"], color='skyblue')
    plt.xlabel('Bit Error Rate (%)')
    plt.title('Neural Watermarking Robustness Evaluation (Untrained/Random Init)')
    plt.gca().invert_yaxis()  # reverse order so first is at top
    plt.tight_layout()
    plt.savefig("neural_benchmark_ber.png")
    print("Saved neural_benchmark_ber.png")

if __name__ == "__main__":
    run_neural_benchmark()
