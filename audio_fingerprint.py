"""
Audio Fingerprinting via Spectral Constellation Peak Hashing.
Mirrors Meta's Rights Manager & Shazam-style acoustic landmark hashing:
1. Extracts audio via ffmpeg (resampled to 16kHz mono PCM).
2. Computes Short-Time Fourier Transform (STFT) spectrogram.
3. Finds local spectral energy peaks (maximum frequency constellations).
4. Generates combinatorial peak-pair hashes (f1, f2, dt).
5. Matches hashes across time-offsets (temporal coherence score).
"""

import subprocess
import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter


def extract_audio_pcm(video_path: str, sample_rate: int = 16000) -> tuple[np.ndarray | None, int]:
    """
    Extracts audio stream as raw 16-bit signed integer mono PCM at 16kHz.
    Returns (numpy_array, sample_rate) or (None, sample_rate) if no audio track exists.
    """
    cmd = [
        "ffmpeg",
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", str(sample_rate),
        "-ac", "1",
        "-f", "s16le",
        "-v", "quiet",
        "-"
    ]

    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or len(proc.stdout) == 0:
        return None, sample_rate

    audio_data = np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32)
    return audio_data, sample_rate


def get_spectral_peaks(audio: np.ndarray, sample_rate: int = 16000) -> list[tuple[int, int]]:
    """
    Computes spectrogram and identifies prominent local spectral peaks.
    Returns list of (time_idx, freq_bin).
    """
    # Spectrogram parameters
    nperseg = 1024
    noverlap = 512
    freqs, times, Sxx = signal.spectrogram(audio, fs=sample_rate, nperseg=nperseg, noverlap=noverlap)

    # Convert to log scale (dB)
    Sxx_db = 10 * np.log10(np.maximum(Sxx, 1e-10))

    # 2D local maximum filter (size 7 frequency bins x 15 time frames)
    footprint = np.ones((7, 15), dtype=bool)
    local_max = maximum_filter(Sxx_db, footprint=footprint) == Sxx_db

    # Energy threshold: only consider peaks well above the median noise floor
    threshold = np.median(Sxx_db) + 15.0
    detected_peaks = local_max & (Sxx_db > threshold)

    peak_coords = np.argwhere(detected_peaks) # rows: freq, cols: time
    # Return as list of (time_idx, freq_idx)
    return [(int(c[1]), int(c[0])) for c in peak_coords]


def generate_fingerprint_hashes(peaks: list[tuple[int, int]], fan_value: int = 10) -> list[tuple[int, int]]:
    """
    Generates combinatorial landmark hashes:
    For each anchor peak, pairs with subsequent peaks in a forward time window.
    Hash = (freq1 << 16) | (freq2 << 8) | delta_t
    Returns list of (hash_int, anchor_time_idx).
    """
    # Sort peaks chronologically
    peaks.sort(key=lambda x: x[0])
    hashes = []

    for i in range(len(peaks)):
        for j in range(1, fan_value):
            if (i + j) < len(peaks):
                t1, f1 = peaks[i]
                t2, f2 = peaks[i + j]
                dt = t2 - t1
                if 1 <= dt <= 100:  # within ~1.5 to 3 seconds forward
                    # 32-bit compact hash integer
                    h = ((f1 & 0xFF) << 16) | ((f2 & 0xFF) << 8) | (dt & 0xFF)
                    hashes.append((h, t1))
    return hashes


def compare_audio_fingerprints(video1_path: str, video2_path: str) -> dict:
    """
    Compares two videos for audio spectral identity (Rights Manager simulation).
    Returns similarity score [0.0, 1.0], matching peak count, and boolean verdict.
    """
    audio1, sr1 = extract_audio_pcm(video1_path)
    audio2, sr2 = extract_audio_pcm(video2_path)

    if audio1 is None and audio2 is None:
        return {
            "similarity": 0.0,
            "status": "BOTH_MUTED",
            "matched": False,
            "details": "Neither video has an audio stream."
        }
    if audio1 is None or audio2 is None:
        return {
            "similarity": 0.0,
            "status": "ONE_MUTED",
            "matched": False,
            "details": "One of the videos is completely muted or has no audio."
        }

    peaks1 = get_spectral_peaks(audio1, sr1)
    peaks2 = get_spectral_peaks(audio2, sr2)

    if len(peaks1) < 5 or len(peaks2) < 5:
        # Fallback to normalized cross-correlation of low-pass envelope
        return {
            "similarity": 0.0,
            "status": "INSUFFICIENT_PEAKS",
            "matched": False,
            "details": "Audio tracks lack enough dynamic spectral structure."
        }

    hashes1 = generate_fingerprint_hashes(peaks1)
    hashes2 = generate_fingerprint_hashes(peaks2)

    # Build lookup table for hashes1: hash -> list of t1
    htable = {}
    for h, t1 in hashes1:
        htable.setdefault(h, []).append(t1)

    # Match against hashes2 and record time offset differences
    offset_histogram = {}
    matched_hash_count = 0

    for h, t2 in hashes2:
        if h in htable:
            matched_hash_count += 1
            for t1 in htable[h]:
                offset = t1 - t2
                offset_histogram[offset] = offset_histogram.get(offset, 0) + 1

    # In Rights Manager / Content ID, a real match produces a sharp spike in offset histogram
    peak_offset_votes = max(offset_histogram.values()) if offset_histogram else 0
    total_min_hashes = min(len(hashes1), len(hashes2)) or 1

    # Ratio of coherent time-aligned hashes
    coherence_ratio = peak_offset_votes / float(total_min_hashes)
    raw_sim = min(1.0, coherence_ratio * 4.0)

    # A peak cluster of >= 15 aligned landmark points indicates acoustic identity
    matched = peak_offset_votes >= 15 or raw_sim >= 0.25

    return {
        "similarity": float(raw_sim),
        "peak_offset_votes": peak_offset_votes,
        "matched_hashes": matched_hash_count,
        "matched": matched,
        "status": "MATCHED" if matched else "NO_AUDIO_MATCH",
        "details": f"{peak_offset_votes} coherent landmark matches aligned."
    }
