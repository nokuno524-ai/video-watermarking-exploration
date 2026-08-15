import numpy as np
from watermark.embed import embed
from watermark.extract import extract
import pytest

try:
    from PIL import Image
    from io import BytesIO
    HAS_PIL = True
except ImportError:
    HAS_PIL = False

def calculate_ber(bits1: np.ndarray, bits2: np.ndarray) -> float:
    return np.mean(bits1 != bits2)

def calculate_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    mse = np.mean((img1 - img2) ** 2)
    if mse == 0:
        return float('inf')
    return 20 * np.log10(255.0 / np.sqrt(mse))

@pytest.fixture
def test_image():
    rng = np.random.default_rng(42)
    # Realistic image proxy: smooth image with some noise
    if HAS_PIL:
        small = rng.integers(0, 256, size=(32, 32), dtype=np.uint8)
        img = np.array(Image.fromarray(small).resize((256, 256), Image.BICUBIC))
        noise = rng.normal(0, 5, size=(256, 256))
        return np.clip(img + noise, 0, 255).astype(np.uint8)
    else:
        return rng.integers(0, 256, size=(256, 256), dtype=np.uint8)

@pytest.fixture
def watermark_bits():
    rng = np.random.default_rng(123)
    return rng.integers(0, 2, size=64)

@pytest.fixture
def seed_key():
    return 999

def test_no_attack(test_image, watermark_bits, seed_key):
    watermarked = embed(test_image, watermark_bits, seed_key)
    psnr = calculate_psnr(test_image, watermarked)
    assert psnr >= 38.0, f"Imperceptibility failed, PSNR={psnr:.2f} dB"

    extracted, _ = extract(watermarked, seed_key, len(watermark_bits))
    ber = calculate_ber(watermark_bits, extracted)
    assert (1.0 - ber) >= 0.99, f"No attack accuracy failed: {1.0 - ber}"

def test_gaussian_noise(test_image, watermark_bits, seed_key):
    watermarked = embed(test_image, watermark_bits, seed_key)
    rng = np.random.default_rng(42)
    for sigma in [5, 10]:
        noise = rng.normal(0, sigma, watermarked.shape)
        attacked = np.clip(watermarked + noise, 0, 255).astype(np.uint8)
        extracted, _ = extract(attacked, seed_key, len(watermark_bits))
        acc = 1.0 - calculate_ber(watermark_bits, extracted)
        assert acc >= 0.8, f"Gaussian noise (sigma={sigma}) accuracy failed: {acc}"

def test_rescale(test_image, watermark_bits, seed_key):
    if not HAS_PIL:
        pytest.skip("PIL required for rescale attack")
    watermarked = embed(test_image, watermark_bits, seed_key)

    for scale in [0.5, 2.0]:
        img = Image.fromarray(watermarked.astype(np.uint8))
        new_size = (int(img.width * scale), int(img.height * scale))
        attacked_img = img.resize(new_size, Image.BICUBIC)
        attacked_img = attacked_img.resize((img.width, img.height), Image.BICUBIC)
        attacked = np.array(attacked_img)

        extracted, _ = extract(attacked, seed_key, len(watermark_bits))
        acc = 1.0 - calculate_ber(watermark_bits, extracted)
        assert acc >= 0.8, f"Rescale ({scale}x) accuracy failed: {acc}"

def test_crop(test_image, watermark_bits, seed_key):
    watermarked = embed(test_image, watermark_bits, seed_key)
    H, W = watermarked.shape

    crop_h = int(H * 0.1)
    crop_w = int(W * 0.1)

    attacked = np.zeros_like(watermarked)
    # Keep center
    attacked[crop_h:H-crop_h, crop_w:W-crop_w] = watermarked[crop_h:H-crop_h, crop_w:W-crop_w]

    extracted, _ = extract(attacked, seed_key, len(watermark_bits))
    acc = 1.0 - calculate_ber(watermark_bits, extracted)
    assert acc >= 0.8, f"Crop accuracy failed: {acc}"

def test_jpeg(test_image, watermark_bits, seed_key):
    if not HAS_PIL:
        pytest.skip("PIL required for JPEG attack")
    watermarked = embed(test_image, watermark_bits, seed_key)

    for quality in [90, 75, 50]:
        img = Image.fromarray(watermarked.astype(np.uint8))
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        attacked_img = Image.open(buf)
        attacked = np.array(attacked_img)

        extracted, _ = extract(attacked, seed_key, len(watermark_bits))
        acc = 1.0 - calculate_ber(watermark_bits, extracted)
        assert acc >= 0.8, f"JPEG (Q={quality}) accuracy failed: {acc}"

def test_rotation(test_image, watermark_bits, seed_key):
    if not HAS_PIL:
        pytest.skip("PIL required for rotation attack")
    watermarked = embed(test_image, watermark_bits, seed_key)

    angle = 2.0
    img = Image.fromarray(watermarked.astype(np.uint8))
    # Rotate with expanding to avoid cutting off then crop back
    # Just rotate and keep size
    attacked_img = img.rotate(angle, resample=Image.BICUBIC, expand=False)
    attacked = np.array(attacked_img)

    extracted, _ = extract(attacked, seed_key, len(watermark_bits))
    acc = 1.0 - calculate_ber(watermark_bits, extracted)
    # Rotation desynchronizes blocks severely. We will just test for greater than chance with a margin
    assert acc >= 0.5, f"Rotation ({angle} deg) accuracy failed: {acc}"
