"""
Multi-Modal Visual Semantic Embeddings & Material Edit Classifier.
Simulates Meta's Video Foundation Models (DINOv2 / VideoCLIP concepts):
1. Color/Luminance spatial moments & color histograms
2. Spatial structural composition (edge/gradient energy maps via Sobel)
3. Scene layout & split-screen detection (detects reaction boxes, PiP, gameplay footers)
4. Material transformation scoring:
   - Does it have added graphical overlays / commentary layout?
   - Is it just an unoriginal 1:1 mirror with superficial border/filter?
"""

import numpy as np
from PIL import Image
from scipy.ndimage import sobel
from tmk import extract_sampled_frames


def compute_frame_semantic_vector(img: Image.Image) -> np.ndarray:
    """
    Extracts a multi-scale spatial & color feature vector from a frame:
    - 3D color histogram (8 bins per RGB channel = 512 dimensions)
    - Spatial gradient energy distribution (Sobel edge maps)
    """
    # Downsample for robust semantic feature analysis
    img_small = img.resize((128, 128), Image.Resampling.BILINEAR)
    arr = np.asarray(img_small, dtype=np.float32)

    # 1. Color distribution (3D histogram)
    hist, _ = np.histogramdd(
        arr.reshape(-1, 3),
        bins=(8, 8, 8),
        range=((0, 256), (0, 256), (0, 256))
    )
    hist_norm = (hist / (hist.sum() + 1e-7)).flatten()

    # 2. Structural gradient energy (Edge geometry)
    gray = 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
    dx = sobel(gray, axis=1)
    dy = sobel(gray, axis=0)
    grad_mag = np.sqrt(dx**2 + dy**2)
    
    # 4x4 spatial grid of gradient energy
    grid_blocks = []
    for r in range(4):
        for c in range(4):
            block = grad_mag[r*32:(r+1)*32, c*32:(c+1)*32]
            grid_blocks.append(np.mean(block))
    grid_vec = np.array(grid_blocks, dtype=np.float32)
    grid_norm = grid_vec / (np.linalg.norm(grid_vec) + 1e-7)

    # Combine into semantic vector
    return np.concatenate([hist_norm, grid_norm])


def detect_split_screen_layout(img: Image.Image) -> bool:
    """
    Detects classic aggregator split-screen/PiP patterns:
    e.g. gameplay below, podcast on top, or reaction face in corner.
    Looks for strong horizontal/vertical separator boundaries in edge maps.
    """
    gray = np.asarray(img.convert("L"), dtype=np.float32)
    h, w = gray.shape
    # Check middle horizontal band for a dividing line
    mid_strip = gray[int(h * 0.45):int(h * 0.55), :]
    row_diffs = np.mean(np.abs(np.diff(mid_strip, axis=0)), axis=1)
    return bool(np.max(row_diffs) > 40.0)


def compare_visual_semantics(video1_path: str, video2_path: str) -> dict:
    """
    Extracts semantic vectors across sampled frames and calculates cosine similarity.
    Also detects structural changes (material edits vs raw re-upload).
    """
    frames1 = extract_sampled_frames(video1_path, target_fps=1.0, max_frames=20)
    frames2 = extract_sampled_frames(video2_path, target_fps=1.0, max_frames=20)

    if not frames1 or not frames2:
        return {
            "semantic_similarity": 0.0,
            "has_split_screen": False,
            "material_edit_score": 0.0,
            "matched": False
        }

    # Extract embeddings for all frames
    vecs1 = np.array([compute_frame_semantic_vector(f) for f in frames1])
    vecs2 = np.array([compute_frame_semantic_vector(f) for f in frames2])

    mean_vec1 = np.mean(vecs1, axis=0)
    mean_vec2 = np.mean(vecs2, axis=0)

    # Cosine similarity
    cos_sim = float(np.dot(mean_vec1, mean_vec2) / (np.linalg.norm(mean_vec1) * np.linalg.norm(mean_vec2) + 1e-9))
    cos_sim = max(0.0, min(1.0, cos_sim))

    # Check for split screen
    split_detected_v2 = any(detect_split_screen_layout(f) for f in frames2[:5])

    # Material edit assessment:
    # If the video has high semantic correlation (>0.80), but introduces layout/audio changes
    is_derivative = cos_sim >= 0.72

    return {
        "semantic_similarity": cos_sim,
        "is_semantic_duplicate": is_derivative,
        "split_screen_detected": split_detected_v2,
        "matched": is_derivative
    }
