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

    # Evidence grades, so a similarity number is never presented as a platform verdict.
    #   match        - this layer's own threshold fired (strong evidence of reuse)
    #   partial      - above noise, below threshold (ambiguous)
    #   coincidence  - measurable similarity that is not evidence of reuse
    #   penalty      - policy/format penalty (eligibility), not originality
    #   clear        - nothing found
    #   insufficient - input unusable for this layer (muted, no frames, too short)

    def _grade(matched: bool, score: float, partial_floor: float) -> str:
        if matched:
            return "match"
        if score >= partial_floor:
            return "partial"
        return "coincidence"

    meta_level = metadata_res.get("suspicion_level", "none")

    watermark_grade = "penalty" if presentation_res["has_watermark"] else "clear"
    padding_grade = "penalty" if presentation_res["padding_info"]["has_padding"] else "clear"
    if exact_match:
        metadata_grade = "penalty"
    else:
        metadata_grade = "penalty" if meta_level == "strong" else "clear"
    if meta_level == "weak" and not exact_match:
        metadata_grade = "partial"

    audio_status = audio_res.get("status", "")
    asr_status = asr_res.get("status", "")

    evidence = {
        "exact_duplicate": {
            "grade": "match" if exact_match else "clear",
            "note": (
                "Byte-identical file; every hash-based dedup system flags this."
                if exact_match
                else "Different bytes. Says nothing about perceived similarity."
            ),
        },
        "tmk_pdqf_video": {
            "grade": _grade(tmk_res["matched"], tmk_res["tmk_pdqf_similarity"], 0.45),
            "note": (
                "Perceptual video reuse (mirror-aware). Strongest visual originality signal."
                if tmk_res["matched"]
                else "Below the perceptual threshold; the frames are not the same footage."
            ),
        },
        "audio_spectral_peaks": {
            "grade": (
                "insufficient"
                if audio_status in ("BOTH_MUTED", "ONE_MUTED", "INSUFFICIENT_PEAKS")
                else _grade(
                    audio_res["matched"],
                    audio_res["similarity"] if audio_res["similarity"] else 0.0,
                    0.10,
                )
            ),
            "note": (
                "Same audio track. On Instagram, reusing audio is normal (licensed catalogue, "
                "attribution) — a rights claim is required before this becomes an enforcement trigger."
                if audio_res["matched"]
                else "No coherent landmark overlap beyond chance alignment."
            ),
        },
        "semantic_vision": {
            "grade": _grade(semantic_res["matched"], semantic_res["semantic_similarity"], 0.55),
            "note": (
                "Scene/palette/edge similarity only. Two unrelated clips in the same environment "
                "routinely land here, so treat it as supporting evidence."
                if semantic_res["matched"]
                else "Colour and composition diverge."
            ),
        },
        "spoken_cadence_asr": {
            "grade": (
                "insufficient"
                if asr_status in ("NO_AUDIO_OR_TOO_SHORT", "AUDIO_TOO_SHORT", "NON_SPEECH_AUDIO")
                else _grade(
                    asr_res["matched"],
                    asr_res["transcript_cadence_similarity"],
                    0.45,
                )
            ),
            "note": (
                "Same spoken cadence. Suggests a re-read script or a dubbed re-upload."
                if asr_res["matched"]
                else "Speech rhythm does not align."
            ),
        },
        "visual_presentation": {
            "grade": watermark_grade,
            "note": (
                "Static overlay detected. This affects recommendation eligibility at most; "
                "it does not block, remove or demonetise the post."
                if watermark_grade == "penalty"
                else "Clean margins, no persistent logo."
            ),
        },
        "aspect_ratio_padding": {
            "grade": padding_grade,
            "note": (
                "Letterbox/pillarbox framing. Formatting downrank only — not an originality signal."
                if padding_grade == "penalty"
                else "Native 9:16 edge-to-edge framing."
            ),
        },
        "metadata_provenance": {
            "grade": metadata_grade,
            "note": {
                "strong": "Automation/scraper muxer fingerprint in the container tags.",
                "weak": "No device headers or capture timestamp: consistent with a re-download, "
                        "but also with a plain desktop export.",
                "none": "No scraper fingerprint found.",
            }[meta_level],
        },
    }

    # Policy Assessment
    has_material_audio_change = not audio_res["matched"] and not asr_res["matched"]
    has_material_visual_change = tmk_res["tmk_pdqf_similarity"] < 0.60
    is_split_screen = semantic_res.get("split_screen_detected", False)

    # Weighted similarity index against the supplied original (0.0 - 1.0).
    # Layers 6 (watermark) and 7 (padding) are deliberately low priority: they
    # describe recommendation eligibility, not originality, so they barely move
    # the index. They are still reported as penalties/flags.
    weights = {
        "exact": 1.0,
        "tmk": 0.35,
        "audio": 0.25,
        "semantic": 0.12,
        "asr": 0.08,
        "watermark": 0.02,
        "metadata": 0.05,
        "padding": 0.02
    }

    watermark_val = 1.0 if presentation_res["has_watermark"] else 0.0
    padding_val = 1.0 if presentation_res["padding_info"]["has_padding"] else 0.0
    metadata_val = {"strong": 1.0, "weak": 0.5}.get(meta_level, 0.0)

    if exact_match:
        similarity_index = 1.0
    else:
        similarity_index = (
            weights["tmk"] * tmk_res["tmk_pdqf_similarity"] +
            weights["audio"] * audio_res["similarity"] +
            weights["semantic"] * semantic_res["semantic_similarity"] +
            weights["asr"] * asr_res["transcript_cadence_similarity"] +
            weights["watermark"] * watermark_val +
            weights["padding"] * padding_val +
            weights["metadata"] * metadata_val
        )

    similarity_index = min(1.0, float(similarity_index))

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
    if meta_level != "none":
        for f in metadata_res["flags"]:
            flagged_reasons.append(f"Provenance / Container Flag ({meta_level}): {f} (Signal #17)")
    if is_split_screen:
        flagged_reasons.append("Superficial Edit Flag: split-screen/reaction layout heuristic caught (Signal #9)")

    # Verdict wording describes evidence overlap, not a prediction of platform action.
    if not flagged_reasons and similarity_index < 0.35:
        verdict_code = "low_overlap"
        verdict = "LOW SIGNAL OVERLAP (no strong originality signal against the supplied original)"
    elif similarity_index >= 0.65 or len(flagged_reasons) >= 2:
        verdict_code = "strong_overlap"
        verdict = "STRONG SIGNAL OVERLAP (multiple originality signals match the supplied original)"
    else:
        verdict_code = "mixed"
        verdict = "MIXED EVIDENCE (partial overlap, not enough for a duplicate call)"

    # Legacy alias kept for existing scripts: True only in the low-overlap case.
    bypassed = verdict_code == "low_overlap"

    return {
        "verdict": verdict,
        "verdict_code": verdict_code,
        "bypassed": bypassed,
        "risk_score": similarity_index,
        "similarity_index": similarity_index,
        "flagged_reasons": flagged_reasons,
        "evidence": evidence,
        "interpretation": {
            "similarity_index": similarity_index,
            "scale": "0.0-1.0 weighted similarity to the supplied original; not a probability",
            "independent_flags": len(flagged_reasons),
            "platform_action_predicted": False,
            "disclaimer": (
                "Measures asset-to-asset similarity for two local files. It does not model "
                "Instagram's reference corpus, rights claims, or account-level enforcement, "
                "so it cannot predict what the platform will do with an upload."
            ),
        },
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
