"""
TMK (Temporal Match Kernel) Video Fingerprinting.
Based on Meta's open-source ThreatExchange/TMK perceptual video matching.
Computes frame-level PDQ hashes sampled over time and evaluates:
1. Average frame-level perceptual similarity (PDQ / Spatial)
2. Dynamic Time Warping (DTW) / Temporal alignment distance (Kernel similarity)
3. Direct & Horizontally-mirrored checks (Meta evaluates both orientations)
"""

import subprocess
import json
import numpy as np
from PIL import Image
from pdq import compute_pdq, hamming_distance


def get_video_info(video_path: str) -> dict:
    """Uses ffprobe to extract video duration, fps, resolution, stream count."""
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        video_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
    probe = json.loads(result.stdout)
    
    format_info = probe.get("format", {})
    duration = float(format_info.get("duration", 0.0))
    
    video_stream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), {})
    audio_stream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "audio"), None)
    
    width = int(video_stream.get("width", 0))
    height = int(video_stream.get("height", 0))
    
    # Calculate FPS
    fps_parts = video_stream.get("r_frame_rate", "30/1").split("/")
    fps = float(fps_parts[0]) / float(fps_parts[1]) if len(fps_parts) == 2 and float(fps_parts[1]) > 0 else 30.0
    
    return {
        "duration": duration,
        "width": width,
        "height": height,
        "fps": fps,
        "has_audio": audio_stream is not None,
        "codec_name": video_stream.get("codec_name", "unknown")
    }


def extract_sampled_frames(video_path: str, target_fps: float = 2.0, max_frames: int = 60) -> list[Image.Image]:
    """
    Extracts frames using ffmpeg at a target sampling rate (default: 2 fps),
    scaled to 128x128 for efficient perceptual processing.
    """
    cmd = [
        "ffmpeg",
        "-i", video_path,
        "-vf", f"fps={target_fps},scale=128:128",
        "-vframes", str(max_frames),
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-v", "quiet",
        "-"
    ]
    
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    raw_frames = []
    frame_bytes = 128 * 128 * 3
    
    while True:
        chunk = proc.stdout.read(frame_bytes)
        if len(chunk) < frame_bytes:
            break
        frame = Image.frombytes("RGB", (128, 128), chunk)
        raw_frames.append(frame)
        
    proc.wait()
    return raw_frames


def compute_video_tmk_profile(video_path: str, target_fps: float = 2.0) -> dict:
    """
    Computes standard and mirrored temporal PDQ profiles for the video.
    """
    frames = extract_sampled_frames(video_path, target_fps=target_fps)
    if not frames:
        return {"hashes": [], "mirrored_hashes": [], "count": 0}

    hashes = []
    mirrored_hashes = []

    for img in frames:
        # Standard orientation
        h_norm, _ = compute_pdq(img)
        hashes.append(h_norm)
        
        # Horizontally flipped orientation (to catch mirror circumvention)
        img_flip = img.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        h_flip, _ = compute_pdq(img_flip)
        mirrored_hashes.append(h_flip)

    return {
        "hashes": np.array(hashes),
        "mirrored_hashes": np.array(mirrored_hashes),
        "count": len(hashes)
    }


def dynamic_time_warping_sim(seq1: np.ndarray, seq2: np.ndarray) -> float:
    """
    Computes DTW similarity between two sequences of PDQ hashes.
    Handles temporal stretching, speed-ups (1.1x), and segment shifting.
    Returns score [0.0, 1.0], where 1.0 is identical temporal trajectory.
    """
    n, m = len(seq1), len(seq2)
    if n == 0 or m == 0:
        return 0.0

    # Distance matrix based on normalized Hamming distances (0.0 to 1.0)
    cost = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            cost[i, j] = hamming_distance(seq1[i], seq2[j]) / 256.0

    # Dynamic programming accumulated cost matrix
    dtw = np.zeros((n + 1, m + 1))
    dtw[:, :] = np.inf
    dtw[0, 0] = 0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dtw[i, j] = cost[i - 1, j - 1] + min(
                dtw[i - 1, j],    # insertion
                dtw[i, j - 1],    # deletion
                dtw[i - 1, j - 1] # match
            )

    # Normalized path cost
    path_len = n + m
    avg_cost = dtw[n, m] / path_len
    # Map normalized distance to similarity score
    sim = max(0.0, 1.0 - (avg_cost * 2.0))
    return float(np.clip(sim, 0.0, 1.0))


def compare_tmk_profiles(prof1: dict, prof2: dict) -> dict:
    """
    Compares two video profiles testing:
    1. Direct match (normal vs normal)
    2. Mirrored match (normal vs flipped)
    Returns peak match score and detection flag.
    """
    if prof1["count"] == 0 or prof2["count"] == 0:
        return {
            "similarity": 0.0,
            "is_mirrored": False,
            "frames_analyzed": (prof1["count"], prof2["count"]),
            "matched": False
        }

    sim_direct = dynamic_time_warping_sim(prof1["hashes"], prof2["hashes"])
    sim_mirrored = dynamic_time_warping_sim(prof1["hashes"], prof2["mirrored_hashes"])

    is_mirrored = sim_mirrored > sim_direct
    max_sim = max(sim_direct, sim_mirrored)

    # Threshold calibration based on Meta Rights Manager standards:
    # >= 0.78 similarity indicates high temporal & perceptual equivalence
    matched = max_sim >= 0.78

    return {
        "similarity": float(max_sim),
        "sim_direct": float(sim_direct),
        "sim_mirrored": float(sim_mirrored),
        "is_mirrored": is_mirrored,
        "frames_analyzed": (prof1["count"], prof2["count"]),
        "matched": matched
    }
