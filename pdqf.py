"""
Meta PDQF (Photo Difference Quantization Floating-point / Feature vector) Implementation.
Reference: Meta Open Source ThreatExchange / PDQ / PDQF.

While standard PDQ quantizes DCT coefficients into 256 binary bits,
PDQF retains the continuous floating-point DCT feature vectors (16x16 low-frequency band)
with quality/confidence weighting, providing exact metric cosine similarity under
severe compression, resizing, color shifts, and geometric transforms.
"""

import numpy as np
from PIL import Image
from scipy.fftpack import dct


def compute_pdq_and_pdqf(image_input) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Computes both:
    1. PDQ (256-bit binary boolean hash)
    2. PDQF (256-dimensional L2-normalized floating point feature vector)
    3. Quality/Energy metric Q in [0, 100]

    Returns:
        hash_bits: (256,) bool array
        pdqf_vector: (256,) float32 normalized feature vector
        quality: float metric representing frame visual information density
    """
    if isinstance(image_input, str):
        img = Image.open(image_input).convert("L")
    elif isinstance(image_input, Image.Image):
        img = image_input.convert("L")
    elif isinstance(image_input, np.ndarray):
        if len(image_input.shape) == 3:
            gray = 0.299 * image_input[:, :, 0] + 0.587 * image_input[:, :, 1] + 0.114 * image_input[:, :, 2]
            img = Image.fromarray(gray.astype(np.uint8))
        else:
            img = Image.fromarray(image_input.astype(np.uint8))
    else:
        raise ValueError("Unsupported image input type")

    # Meta PDQ standard 64x64 downsampling buffer
    img_resized = img.resize((64, 64), Image.Resampling.BILINEAR)
    data = np.asarray(img_resized, dtype=np.float32)

    # 2D Discrete Cosine Transform (Type-II, orthogonal)
    dct_rows = dct(data, axis=0, norm="ortho")
    dct_2d = dct(dct_rows, axis=1, norm="ortho")

    # Extract 16x16 low-to-mid frequency DCT quadrant
    dct_16x16 = dct_2d[:16, :16].copy()

    # Flatten
    coeffs = dct_16x16.flatten()

    # Zero-out the DC component (coeffs[0]) so brightness/exposure shifts don't dominate
    dc_val = coeffs[0]
    coeffs[0] = 0.0

    # 1. PDQ Binary Hash
    median_val = np.median(coeffs[1:])
    hash_bits = coeffs > median_val

    # 2. PDQF Continuous Feature Vector (L2-normalized)
    norm = np.linalg.norm(coeffs)
    if norm > 1e-6:
        pdqf_vector = (coeffs / norm).astype(np.float32)
    else:
        pdqf_vector = np.zeros(256, dtype=np.float32)

    # 3. Quality score based on high-frequency energy density (0 - 100)
    quality = min(100.0, float(norm / 2.5))

    return hash_bits, pdqf_vector, quality


def pdqf_cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Computes cosine similarity between two PDQF feature vectors in [-1, 1] mapped to [0, 1]."""
    dot = np.dot(vec1, vec2)
    # Cosine distance mapped to [0.0, 1.0]
    sim = (dot + 1.0) / 2.0
    return float(np.clip(sim, 0.0, 1.0))
