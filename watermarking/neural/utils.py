import torch
import numpy as np

def generate_random_payload(batch_size: int, payload_size: int) -> torch.Tensor:
    """Generate random binary payload {0, 1}."""
    return torch.randint(0, 2, (batch_size, payload_size), dtype=torch.float32)

def calculate_ber_tensor(payload_true: torch.Tensor, payload_extracted_logits: torch.Tensor) -> float:
    """Calculate Bit Error Rate for batched tensors."""
    predictions = (payload_extracted_logits > 0.0).float()
    errors = (predictions != payload_true).float()
    return errors.mean().item()

def create_dummy_image(batch_size: int, channels: int, size: int) -> torch.Tensor:
    """Create random dummy images for testing/benchmarking."""
    # Simulating normalized image tensors [-1, 1] or [0, 1]. Let's use [0, 1] for simplicity.
    return torch.rand(batch_size, channels, size, size, dtype=torch.float32)
