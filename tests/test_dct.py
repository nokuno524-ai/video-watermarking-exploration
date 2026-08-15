import numpy as np
from watermark.dct import block_dct2, block_idct2

def test_dct_orthonormality():
    """Test that DCT followed by IDCT recovers the original image."""
    image = np.random.rand(64, 64) * 255
    dct = block_dct2(image)
    rec = block_idct2(dct)

    # Check max error is tiny
    max_err = np.max(np.abs(image - rec))
    assert max_err < 1e-6, f"DCT not orthonormal, max error: {max_err}"

def test_dct_energy_compaction():
    """Test energy compaction on a smooth gradient."""
    x = np.linspace(0, 255, 64)
    y = np.linspace(0, 255, 64)
    X, Y = np.meshgrid(x, y)
    gradient = X + Y

    dct = block_dct2(gradient)

    # Reshape into blocks to check energy
    blocks = dct.reshape(8, 8, 8, 8).transpose(0, 2, 1, 3)

    # Check the first block
    block0 = blocks[0, 0]

    # DC component should have most of the energy
    dc_energy = block0[0, 0]**2
    total_energy = np.sum(block0**2)

    # Relaxed slightly, gradient will have some energy in AC
    assert dc_energy / total_energy > 0.8, "Energy not compacted in DC component"
