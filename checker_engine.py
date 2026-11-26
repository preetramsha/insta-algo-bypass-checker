"""
Comprehensive Meta Originality & Enforcement Engine (Post-Nov 2026 Simulation).
Pure video comparison across all asset-level detection layers:
1. Exact cryptographic identity (MD5)
2. Meta TMK + PDQF Perceptual Temporal Video Kernel (Dual-orientation + DTW)
3. Audio Spectral Peak Landmark Fingerprinting (Rights Manager / Content ID)
4. Multi-Modal Visual Semantic Embeddings & Composition
5. Spoken-Word / ASR Script Narration Cadence
6. Third-Party Watermark / Wordmark Detection (TikTok, CapCut, InShot)
7. Aspect Ratio & Letterbox / Pillarbox Padding Detection
8. Container Metadata, Scraper Footprints & C2PA Provenance
"""

import hashlib
import os
from tmk_pdqf import get_video_info, compute_video_tmk_pdqf_profile, compare_tmk_pdqf
from audio_fingerprint import compare_audio_fingerprints
from semantic_vision import compare_visual_semantics
from asr_matcher import compare_speech_cadence
from watermark_detector import analyze_visual_presentation
from metadata_checker import inspect_metadata_and_provenance


def get_file_md5(filepath: str) -> str:
    """Computes direct cryptographic MD5 hash."""
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def run_originality_check(original_video: str, candidate_video: str) -> dict:
    """
    Evaluates candidate_video against original_video across all video inspection layers.
    Returns structured results, risk scores, and final pass/fail verdict.
    """
    if not os.path.exists(original_video):
        raise FileNotFoundError(f"Original video not found: {original_video}")
    if not os.path.exists(candidate_video):
        raise FileNotFoundError(f"Candidate video not found: {candidate_video}")

    # Step 0: Media probes
    info_orig = get_video_info(original_video)
    info_cand = get_video_info(candidate_video)

    # 1. Exact Identity Layer (MD5)
    md5_orig = get_file_md5(original_video)
    md5_cand = get_file_md5(candidate_video)
    exact_match = (md5_orig == md5_cand)

    # 2. Perceptual Video Hash Layer: Meta TMK + PDQF (Continuous & Temporal Kernel)
    tmk_orig = compute_video_tmk_pdqf_profile(original_video)
    tmk_cand = compute_video_tmk_pdqf_profile(candidate_video)
    tmk_res = compare_tmk_pdqf(tmk_orig, tmk_cand)

    # 3. Audio Fingerprint Layer (Spectral Landmark Peaks)
    audio_res = compare_audio_fingerprints(original_video, candidate_video)

    # 4. Multi-Modal Vision Layer (Semantic & Composition)
    semantic_res = compare_visual_semantics(original_video, candidate_video)

    # 5. Spoken-Word / ASR Script Cadence Layer
    asr_res = compare_speech_cadence(original_video, candidate_video)

    # 6. Third-Party Watermarks & Aspect Ratio Padding Layer
    presentation_res = analyze_visual_presentation(candidate_video)

    # 7. Metadata, Scraper Signature & C2PA Provenance Layer
    metadata_res = inspect_metadata_and_provenance(candidate_video)

    # Policy Assessment
    has_material_audio_change = not audio_res["matched"] and not asr_res["matched"]
    has_material_visual_change = tmk_res["tmk_pdqf_similarity"] < 0.60
    is_split_screen = semantic_res.get("split_screen_detected", False)

    # Calculate overall Detection Risk Score
    weights = {
        "exact": 1.0,
        "tmk": 0.35,
        "audio": 0.25,
        "semantic": 0.12,
        "asr": 0.08,
        "watermark": 0.10,
        "metadata": 0.05,
        "padding": 0.05
    }

    watermark_val = 1.0 if presentation_res["has_watermark"] else 0.0
    padding_val = 1.0 if presentation_res["padding_info"]["has_padding"] else 0.0
    metadata_val = 1.0 if metadata_res["is_suspicious_origin"] else 0.0

    if exact_match:
        risk_score = 1.0
    else:
        risk_score = (
            weights["tmk"] * tmk_res["tmk_pdqf_similarity"] +
            weights["audio"] * audio_res["similarity"] +
            weights["semantic"] * semantic_res["semantic_similarity"] +
            weights["asr"] * asr_res["transcript_cadence_similarity"] +
            weights["watermark"] * watermark_val +
            weights["padding"] * padding_val +
            weights["metadata"] * metadata_val
        )

    risk_score = min(1.0, float(risk_score))

    # Compile Trigger Flags
    flagged_reasons = []

    if exact_match:
        flagged_reasons.append("Exact cryptographic file duplicate (Signal #1)")
    if tmk_res["matched"]:
        if tmk_res["is_mirrored"]:
            flagged_reasons.append(
                f"Perceptual Video Match: TMK+PDQF detected horizontally mirrored duplicate "
                f"(similarity {tmk_res['tmk_pdqf_similarity']:.2f}, hamming {tmk_res['avg_hamming_distance']:.1f}b) (Signal #2)"
            )
        else:
            flagged_reasons.append(
                f"Perceptual Video Match: TMK+PDQF similarity {tmk_res['tmk_pdqf_similarity']:.2f} >= 0.72 threshold "
                f"(avg hamming {tmk_res['avg_hamming_distance']:.1f}b) (Signal #2)"
            )
    if audio_res["matched"]:
        flagged_reasons.append(f"Audio Fingerprint Match: Content Protection landmark peaks aligned ({audio_res['peak_offset_votes']} coherent peaks) (Signal #4)")
    if asr_res["matched"]:
        flagged_reasons.append(f"Spoken-Word / Narration Cadence Match: identical script cadence detected ({asr_res['transcript_cadence_similarity']:.2f}) (Signal #5)")
    if presentation_res["has_watermark"]:
        flagged_reasons.append(f"Third-Party Watermark / Wordmark Penalty: {presentation_res['watermark_details']} (Signal #10)")
    if presentation_res["padding_info"]["has_padding"]:
        flagged_reasons.append(f"Format Penalty: {presentation_res['padding_info']['details']} violates 9:16 Reels recommendation (Signal #9)")
    if metadata_res["is_suspicious_origin"]:
        for f in metadata_res["flags"]:
            flagged_reasons.append(f"Provenance / Container Flag: {f} (Signal #17)")
    if is_split_screen:
        flagged_reasons.append("Superficial Edit Flag: split-screen/reaction layout heuristic caught (Signal #9)")

    # Recommendation Eligibility
    bypassed = False
    if not flagged_reasons and risk_score < 0.35:
        bypassed = True
        verdict = "BYPASSED (Eligible for Explore / Reels Recommendation)"
    elif risk_score >= 0.65 or len(flagged_reasons) >= 2:
        verdict = "FLAGGED AS UNORIGINAL (Stripped of Recommendations & Linked to Original Creator)"
    else:
        verdict = "HIGH RISK / RESTRICTED (Distribution Likely Throttled)"

    return {
        "verdict": verdict,
        "bypassed": bypassed,
        "risk_score": risk_score,
        "flagged_reasons": flagged_reasons,
        "layers": {
            "exact_duplicate": {
                "matched": exact_match,
                "md5_original": md5_orig,
                "md5_candidate": md5_cand
            },
            "tmk_pdqf_video": tmk_res,
            "audio_spectral_peaks": audio_res,
            "semantic_vision": semantic_res,
            "spoken_cadence_asr": asr_res,
            "visual_presentation": presentation_res,
            "metadata_provenance": metadata_res
        },
        "meta_policy_analysis": {
            "has_material_audio_change": has_material_audio_change,
            "has_material_visual_change": has_material_visual_change,
            "split_screen_detected": is_split_screen
        }
    }
