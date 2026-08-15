# Video Watermarking Project

This repository serves as a research foundation for video watermarking. The current implementation is a minimal, robust image-domain watermark, focusing on frequency-domain operations.

## Current Implementation

We implemented a robust image watermarking technique using the Discrete Cosine Transform (DCT).

### Method Description

1.  **Transform:** The image is divided into 8x8 blocks, and each block is transformed using a vectorized DCT-II.
2.  **Embedding:** A 64-bit watermark sequence is spread across the blocks. For each bit, we use a pseudo-random noise (PN) sequence (values of -1 or 1) generated from a fixed seed. The bits are modulated using bipolar signaling ($w_i \in \{-1, 1\}$).
    The embedding targets 12 mid-frequency coefficients per block (selected via zigzag scanning) to balance imperceptibility and robustness.
    The embedding equation is:
    $$C_{k, n}' = C_{k, n} + \alpha \cdot w_i \cdot p_{k, n}$$
    where $C_{k, n}$ is the original DCT coefficient, $\alpha$ is the embedding strength, $w_i$ is the watermark bit, and $p_{k, n}$ is the PN sequence value.
3.  **Perceptual Masking:** The embedding strength $\alpha$ is adaptive, based on the variance of the AC coefficients within each 8x8 block. Blocks with higher variance (more texture) allow for a stronger watermark without perceptible artifacts (a simple Just Noticeable Difference (JND) heuristic).
4.  **Extraction:** The watermark is extracted by taking the DCT of the watermarked image and correlating the mid-frequency coefficients with the same PN sequence. The sign of the correlation determines the extracted bit.

### Robustness Results

The following bit accuracy targets were achieved on a standard 256x256 test image, maintaining a PSNR of 38.17 dB:

| Attack | Bit Accuracy |
| :--- | :--- |
| No Attack | 100.00% |
| Gaussian Noise (σ=5) | 100.00% |
| Gaussian Noise (σ=10) | 100.00% |
| Rescale (0.5x) | 100.00% |
| Rescale (2.0x) | 100.00% |
| Crop (10%) | 87.50% |
| JPEG (Q=90) | 100.00% |
| JPEG (Q=75) | 100.00% |
| JPEG (Q=50) | 100.00% |
| Rotation (2.0°) | 51.56% |

### Limitations vs. Planned Adaptive Multi-band DCT

*   **Fixed Frequency Selection:** Currently, the mid-frequency band is hardcoded (indices 10 to 21 in zigzag order). The planned multi-band design will dynamically select optimal frequency bands based on local block characteristics.
*   **Simple Perceptual Masking:** The current variance-based JND heuristic is basic. A complete multi-band design would incorporate more sophisticated human visual system (HVS) models to better hide the watermark in complex textures and edges.
*   **Desynchronization Sensitivity:** As seen with the 2.0° rotation attack, the block-based spread spectrum approach is vulnerable to desynchronization. Advanced methods often require synchronization templates or invariant domains (like log-polar mapping) to survive geometric transformations.
*   **Image-Domain Only:** The implementation operates on still images, lacking temporal domain exploitation.

### Next Steps Toward Video

1.  **Temporal Embedding:** Extend the spatial block-based DCT to a 3D DCT to leverage temporal redundancy and ensure watermark consistency across frames, reducing flickering artifacts.
2.  **Motion Vectors:** For compressed video domains (e.g., H.264/HEVC), explore embedding the watermark into motion vectors to avoid full decoding and re-encoding pipelines.
3.  **Temporal Synchronization:** Implement mechanisms to resist frame dropping, insertion, and variable frame rates, which are unique attacks in the video domain.
