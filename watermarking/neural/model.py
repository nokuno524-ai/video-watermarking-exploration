import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple

class ConvBNRelu(nn.Module):
    """Convolution + BatchNorm + ReLU block"""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.bn(self.conv(x)))

class Encoder(nn.Module):
    """
    Encoder network that takes an image and a payload and embeds the payload into the image.
    Follows HiDDeN-style architecture.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config

        # Initial convolution for the image
        self.image_conv = ConvBNRelu(config.channels, config.encoder_channels)

        # Embedding for payload
        # Linear layer to map payload size to a larger spatial tensor
        self.payload_linear = nn.Linear(config.payload_size, config.encoder_channels * config.image_size * config.image_size)

        # Convolutions for combined image and payload
        layers = []
        for _ in range(config.encoder_blocks):
            layers.append(ConvBNRelu(config.encoder_channels * 2, config.encoder_channels * 2))
        self.conv_blocks = nn.Sequential(*layers)

        # Final convolution to output an image of same channels as input
        self.final_conv = nn.Conv2d(config.encoder_channels * 2, config.channels, kernel_size=3, padding=1)

    def forward(self, image: torch.Tensor, payload: torch.Tensor) -> torch.Tensor:
        """
        image: (B, C, H, W)
        payload: (B, payload_size)
        """
        B, C, H, W = image.size()

        # Process image
        img_features = self.image_conv(image) # (B, encoder_channels, H, W)

        # Process payload
        p = self.payload_linear(payload)
        p = p.view(B, self.config.encoder_channels, H, W)

        # Concatenate
        combined = torch.cat([img_features, p], dim=1) # (B, 2*encoder_channels, H, W)

        # Forward through blocks
        features = self.conv_blocks(combined)

        # Output residuals and add to original image
        residual = self.final_conv(features)

        # Assuming image is normalized [0, 1] or [-1, 1], we can use a small scale or just add
        # Tanh keeps residual bounded. Then we can clamp or let training figure it out.
        # Simple addition for now. We will clip the final output in the pipeline to valid range if needed,
        # but typical HiDDeN uses an unbounded addition or a scaled addition.
        watermarked_image = image + residual

        return watermarked_image

class Decoder(nn.Module):
    """
    Decoder network that extracts the payload from a watermarked/attacked image.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config

        layers = []
        in_ch = config.channels
        out_ch = config.decoder_channels

        # Initial conv
        layers.append(ConvBNRelu(in_ch, out_ch))

        # Spatial downsampling to condense information
        # Let's say image is 128x128
        # We can use strided convolutions

        for _ in range(config.decoder_blocks):
            layers.append(ConvBNRelu(out_ch, out_ch, stride=2))
            # 128 -> 64 -> 32 -> 16 -> 8

        self.conv_blocks = nn.Sequential(*layers)

        # Output size calculation
        final_size = config.image_size // (2 ** config.decoder_blocks)
        flattened_size = out_ch * final_size * final_size

        self.linear = nn.Linear(flattened_size, config.payload_size)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """
        image: (B, C, H, W)
        Returns: logits of size (B, payload_size)
        """
        B = image.size(0)
        features = self.conv_blocks(image)
        features = features.view(B, -1)
        logits = self.linear(features)
        return logits

class DifferentiableNoise(nn.Module):
    def __init__(self, std: float):
        super().__init__()
        self.std = std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.std > 0 and self.training:
            noise = torch.randn_like(x) * self.std
            return x + noise
        return x

class DifferentiableJPEG(nn.Module):
    """
    Differentiable simulation of JPEG compression.
    True JPEG is non-differentiable. A common differentiable approximation is
    to apply blurring and quantization-like noise.
    For this prototype, we'll use a simple low-pass filter (blur) + noise
    to simulate the loss of high-frequency detail.
    """
    def __init__(self, quality: int = 50):
        super().__init__()
        # Simulate lower quality with more blur
        kernel_size = 5 if quality < 80 else 3
        sigma = 1.5 if quality < 80 else 0.5

        # Create a Gaussian kernel
        x = torch.arange(kernel_size).float() - kernel_size // 2
        gauss = torch.exp(-x**2 / (2 * sigma**2))
        gauss = gauss / gauss.sum()
        self.kernel2d = (gauss.unsqueeze(1) @ gauss.unsqueeze(0)).unsqueeze(0).unsqueeze(0)
        self.padding = kernel_size // 2

        self.noise = DifferentiableNoise(std=0.02) # Extra compression artifacts

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.size()
        # Apply blur per channel
        kernel = self.kernel2d.to(x.device).repeat(C, 1, 1, 1)
        blurred = F.conv2d(x, kernel, padding=self.padding, groups=C)
        return self.noise(blurred)

class DifferentiableScale(nn.Module):
    """Differentiable scaling attack."""
    def __init__(self, scale_range: Tuple[float, float]):
        super().__init__()
        self.scale_range = scale_range

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x

        B, C, H, W = x.size()

        # Sample random scale factors
        scale = torch.empty(B).uniform_(self.scale_range[0], self.scale_range[1]).to(x.device)

        # Create affine matrices
        # [s, 0, 0]
        # [0, s, 0]
        theta = torch.zeros(B, 2, 3, device=x.device)
        theta[:, 0, 0] = scale
        theta[:, 1, 1] = scale

        # The grid needs the inverse scale if we are simulating the image being scaled.
        # Wait, if theta is [s, 0, 0], grid_sample maps output coords to input coords by multiplying with theta.
        # So output_coord * s = input_coord => it zooms IN (crops).
        # We want to randomly scale. Just using random uniform scale is fine.

        grid = F.affine_grid(theta, x.size(), align_corners=False)
        scaled_x = F.grid_sample(x, grid, align_corners=False, padding_mode='reflection')
        return scaled_x

class DifferentiableRotate(nn.Module):
    """Differentiable rotation attack."""
    def __init__(self, angle_range: Tuple[float, float]):
        super().__init__()
        self.angle_range = angle_range

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x

        B, C, H, W = x.size()
        angles_deg = torch.empty(B).uniform_(self.angle_range[0], self.angle_range[1]).to(x.device)
        angles_rad = angles_deg * math.pi / 180.0

        cos_a = torch.cos(angles_rad)
        sin_a = torch.sin(angles_rad)

        theta = torch.zeros(B, 2, 3, device=x.device)
        theta[:, 0, 0] = cos_a
        theta[:, 0, 1] = -sin_a
        theta[:, 1, 0] = sin_a
        theta[:, 1, 1] = cos_a

        grid = F.affine_grid(theta, x.size(), align_corners=False)
        rotated_x = F.grid_sample(x, grid, align_corners=False, padding_mode='reflection')
        return rotated_x

class AttackLayer(nn.Module):
    """Combined attack layer that applies a random attack from a list."""
    def __init__(self, config):
        super().__init__()
        self.attacks = nn.ModuleList([
            DifferentiableNoise(config.noise_std),
            DifferentiableJPEG(quality=50),
            DifferentiableScale(config.scale_range),
            DifferentiableRotate(config.rotate_range)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # In a real training scenario, you might apply a mix of attacks or a random single attack.
        # For this prototype, we'll apply a sequence or randomly pick one.
        # Let's apply identity during inference, and a random attack during training.
        if not self.training:
            return x

        # Randomly choose one attack
        idx = torch.randint(0, len(self.attacks), (1,)).item()
        return self.attacks[idx](x)

class HiDDeNNetwork(nn.Module):
    """
    End-to-end network combining Encoder, AttackLayer, and Decoder.
    """
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.encoder = Encoder(config)
        self.attack = AttackLayer(config)
        self.decoder = Decoder(config)

    def forward(self, image: torch.Tensor, payload: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns: watermarked_image, attacked_image, extracted_payload_logits
        """
        watermarked_image = self.encoder(image, payload)
        attacked_image = self.attack(watermarked_image)
        extracted_payload_logits = self.decoder(attacked_image)

        return watermarked_image, attacked_image, extracted_payload_logits
