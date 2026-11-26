"""
Speech & ASR Semantic Transcript Matcher.
Simulates Meta's November 2026 Spoken-Word / Transcript Alignment rollout:
1. Checks for local speech recognition availability or audio envelope alignment.
2. Extracts speech energy envelopes across time.
3. Computes cross-correlation of phonetic/speech syllabic cadence.
4. Detects whether narration/spoken pacing matches identical script.
"""

import numpy as np
from scipy import signal
from audio_fingerprint import extract_audio_pcm


def compute_speech_cadence_envelope(audio: np.ndarray, sample_rate: int = 16000) -> np.ndarray:
    """
    Extracts speech modulation envelope (syllable rate ~3-8 Hz band).
    This captures the rhythm, pauses, and cadence of spoken narration.
    """
    # Bandpass filter for vocal formant frequencies (300 Hz - 3400 Hz)
    nyquist = sample_rate / 2.0
    b, a = signal.butter(4, [300.0 / nyquist, 3400.0 / nyquist], btype="band")
    filtered = signal.filtfilt(b, a, audio)

    # Full wave rectification
    rectified = np.abs(filtered)

    # Low-pass filter at 8 Hz to extract speech cadence envelope
    b_lp, a_lp = signal.butter(2, 8.0 / nyquist, btype="low")
    envelope = signal.filtfilt(b_lp, a_lp, rectified)

    # Downsample envelope to 100 Hz for alignment
    downsample_factor = sample_rate // 100
    env_downsampled = envelope[::downsample_factor]
    
    # Check dynamic range: real speech modulation has high variance relative to mean
    # Synthetic flat tones have near-zero modulation
    mean_val = np.mean(np.abs(env_downsampled))
    std_val = np.std(env_downsampled)
    
    if mean_val < 1e-4 or (std_val / (mean_val + 1e-7)) < 0.25:
        # Stationary/unmodulated tone, not dynamic speech
        return np.zeros_like(env_downsampled)

    # Normalize
    norm = np.linalg.norm(env_downsampled)
    if norm > 0:
        env_downsampled = env_downsampled / norm

    return env_downsampled


def compare_speech_cadence(video1_path: str, video2_path: str) -> dict:
    """
    Evaluates spoken narration similarity and speech rhythm.
    Catches voice cloning / pitch shifts reading identical scripts.
    """
    audio1, sr1 = extract_audio_pcm(video1_path)
    audio2, sr2 = extract_audio_pcm(video2_path)

    if audio1 is None or audio2 is None or len(audio1) < sr1 or len(audio2) < sr2:
        return {
            "transcript_cadence_similarity": 0.0,
            "matched": False,
            "status": "NO_AUDIO_OR_TOO_SHORT"
        }

    env1 = compute_speech_cadence_envelope(audio1, sr1)
    env2 = compute_speech_cadence_envelope(audio2, sr2)

    min_len = min(len(env1), len(env2))
    if min_len < 100:
        return {
            "transcript_cadence_similarity": 0.0,
            "matched": False,
            "status": "AUDIO_TOO_SHORT"
        }

    # Zero-mean Pearson cross-correlation of envelopes
    e1 = env1[:min_len] - np.mean(env1[:min_len])
    e2 = env2[:min_len] - np.mean(env2[:min_len])
    std1 = np.std(e1)
    std2 = np.std(e2)
    
    if std1 < 1e-6 or std2 < 1e-6:
        # Constant / flat tone (e.g. synthetic pure sine wave without speech bursts)
        return {
            "transcript_cadence_similarity": 0.0,
            "matched": False,
            "status": "NON_SPEECH_AUDIO"
        }

    corr = signal.correlate(e1 / (std1 * len(e1)), e2 / (std2), mode="valid")
    max_corr = float(np.max(np.abs(corr)))

    matched = max_corr >= 0.70

    return {
        "transcript_cadence_similarity": min(1.0, max(0.0, max_corr)),
        "matched": matched,
        "status": "SCRIPT_CADENCE_MATCH" if matched else "ORIGINAL_CADENCE"
    }
