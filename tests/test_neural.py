import torch
import pytest
from watermarking.neural.config import NeuralWatermarkConfig
from watermarking.neural.model import (
    Encoder, Decoder,
    DifferentiableNoise, DifferentiableJPEG, DifferentiableScale, DifferentiableRotate,
    HiDDeNNetwork
)
from watermarking.neural.utils import generate_random_payload, create_dummy_image

@pytest.fixture
def base_config():
    return NeuralWatermarkConfig(
        image_size=64, # smaller for fast tests
        payload_size=16,
        encoder_channels=16,
        decoder_channels=16,
        encoder_blocks=2,
        decoder_blocks=2
    )

@pytest.fixture
def sample_inputs(base_config):
    img = create_dummy_image(batch_size=2, channels=base_config.channels, size=base_config.image_size)
    payload = generate_random_payload(batch_size=2, payload_size=base_config.payload_size)
    return img, payload

def test_encoder_shape(base_config, sample_inputs):
    img, payload = sample_inputs
    encoder = Encoder(base_config)
    out_img = encoder(img, payload)

    assert out_img.shape == img.shape, "Encoder output shape must match input image shape"

def test_decoder_shape(base_config, sample_inputs):
    img, payload = sample_inputs
    decoder = Decoder(base_config)
    out_logits = decoder(img)

    assert out_logits.shape == payload.shape, "Decoder output shape must match payload shape"

def test_differentiable_noise(sample_inputs):
    img, _ = sample_inputs
    layer = DifferentiableNoise(std=0.1)

    # Eval mode should not add noise
    layer.eval()
    out_eval = layer(img)
    assert torch.allclose(out_eval, img), "Noise layer in eval mode should be identity"

    # Train mode should add noise
    layer.train()
    out_train = layer(img)
    assert not torch.allclose(out_train, img), "Noise layer in train mode should modify image"
    assert out_train.shape == img.shape

def test_differentiable_scale(sample_inputs):
    img, _ = sample_inputs
    layer = DifferentiableScale(scale_range=(0.8, 1.2))

    layer.train()
    out_train = layer(img)
    assert out_train.shape == img.shape

def test_differentiable_rotate(sample_inputs):
    img, _ = sample_inputs
    layer = DifferentiableRotate(angle_range=(-10.0, 10.0))

    layer.train()
    out_train = layer(img)
    assert out_train.shape == img.shape

def test_hidden_pipeline(base_config, sample_inputs):
    img, payload = sample_inputs
    model = HiDDeNNetwork(base_config)

    # Forward pass
    wm_img, att_img, ext_logits = model(img, payload)

    assert wm_img.shape == img.shape
    assert att_img.shape == img.shape
    assert ext_logits.shape == payload.shape

    # Test gradients can flow back
    loss = ext_logits.sum() + wm_img.sum() + att_img.sum()
    loss.backward()

    # Check if gradients exist for encoder and decoder
    has_grad = False
    for param in model.encoder.parameters():
        if param.grad is not None:
            has_grad = True
            break
    assert has_grad, "Gradients should flow to encoder"
