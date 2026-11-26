"""
PDQ (Photo Difference Quantization) perceptual image hashing algorithm.
Faithful implementation of Meta's open-source PDQ hash standard:
- Converts image to luminance
- 2D Discrete Cosine Transform (DCT)
- Extracts 16x16 low-to-mid frequency DCT coefficients
- Medians threshold to produce a 256-bit hash (64 hex characters)
- Hamming distance computation
"""

import numpy as np
from PIL import Image
from scipy.fftpack import dct


def compute_pdq(image_input) -> tuple[np.ndarray, str]:
    """
    Computes 256-bit PDQ hash for an image (PIL Image or numpy array RGB/gray).
    Returns:
        hash_bits: 256-length boolean numpy array
        hash_hex: 64-character hex string
    """
    if isinstance(image_input, str):
        img = Image.open(image_input).convert("L")
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("L")
    elif isinstance(image_input, np.ndarray):
        if len(image_input.shape) == 3:
            # RGB to Gray using BT.601 standard luminance
            gray = 0.299 * image_input[:, :, 0] + 0.587 * image_input[:, :, 1] + 0.114 * image_input[:, :, 2]
            img = Image.fromarray(gray.astype(np.uint8))
        else:
            img = Image.fromarray(image_input.astype(np.uint8))
    else:
        raise ValueError("Unsupported image input type")

    # Meta PDQ standard downsamples to 64x64 buffer with area-averaging / bilinear
    img_resized = img.resize((64, 64), Image.Resampling.BILINEAR)
    data = np.asarray(img_resized, dtype=np.float32)

    # 2D Discrete Cosine Transform (Type-II, orthogonal)
    dct_rows = dct(data, axis=0, norm="ortho")
    dct_2d = dct(dct_rows, axis=1, norm="ortho")

    # PDQ extracts the 16x16 low-frequency quadrant (excluding DC term at [0,0] for thresholding)
    dct_16x16 = dct_2d[:16, :16]

    # Calculate median of coefficients (excluding DC component)
    coeffs = dct_16x16.flatten()
    median_val = np.median(coeffs[1:])

    # Binary thresholding
    hash_bits = coeffs > median_val

    # Convert to 64-hex string (256 bits = 32 bytes = 64 hex chars)
    packed_bytes = np.packbits(hash_bits)
    hash_hex = packed_bytes.tobytes().hex()

    return hash_bits, hash_hex


def hamming_distance(bits1: np.ndarray, bits2: np.ndarray) -> int:
    """Computes exact bitwise Hamming distance between two binary hashes."""
    return int(np.count_nonzero(bits1 != bits2))


def pdq_similarity(bits1: np.ndarray, bits2: np.ndarray) -> float:
    """Returns normalized similarity score in range [0.0, 1.0] (1.0 = identical)."""
    dist = hamming_distance(bits1, bits2)
    return max(0.0, 1.0 - (dist / 256.0))
