"""
Metadata & C2PA Provenance Inspector (Signal #10, #16, #17).
Inspects container metadata, stream tags, encoder fingerprints, C2PA manifests,
and detects tell-tale signs of web scrapers (yt-dlp, snaptik, tikmate, lavf)
vs native camera capture devices (iOS AVFoundation, Android MediaCodec).
"""

import subprocess
import json
import os


KNOWN_SCRAPER_TAGS = [
    "lavf", "ffmpeg", "libavformat", "handbrake", "snaptik", "tikmate",
    "ssstik", "ytdl", "yt-dlp", "pytube", "streamrip", "online-convert"
]

NATIVE_CAMERA_CONTAINER_TAGS = [
    "com.apple.quicktime", "isom", "mp42", "caep", "qt  ", "niko", "canon", "sony"
]


def inspect_metadata_and_provenance(video_path: str) -> dict:
    """
    Extracts container metadata, codec tags, encoder signatures, and checks for:
    - Scraper signatures (yt-dlp, ffmpeg/Lavf default muxers)
    - Absence of creation timestamps / camera hardware tags
    - C2PA / CAI manifest signatures
    - AI-generated metadata tags
    """
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        video_path
    ]
    try:
        res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, check=True)
        probe = json.loads(res.stdout)
    except Exception as e:
        return {
            "status": "ERROR",
            "flags": [f"Could not read metadata: {e}"],
            "is_suspicious_origin": True,
            "suspicion_level": "strong",
            "c2pa_detected": False,
            "encoder": "Unknown"
        }

    fmt = probe.get("format", {})
    tags = fmt.get("tags", {})
    tags_lower = {k.lower(): str(v).lower() for k, v in tags.items()}

    # Check encoder / handler
    encoder = tags_lower.get("encoder", "")
    major_brand = tags_lower.get("major_brand", "")
    compatible_brands = tags_lower.get("compatible_brands", "")
    creation_time = tags_lower.get("creation_time", "")

    flags = []
    scraper_fingerprint = False

    # 1. Scraper / Automation muxer signature
    for scraper_sig in KNOWN_SCRAPER_TAGS:
        if scraper_sig in encoder or any(scraper_sig in v for v in tags_lower.values()):
            flags.append(f"Automation/Scraper muxer footprint detected: '{scraper_sig}' in container tags")
            scraper_fingerprint = True
            break

    # 2. Check for missing device capture metadata
    # Real camera captures from iPhones/Android typically contain capture timestamps, location/make tags
    has_device_metadata = False
    for k in tags_lower:
        if any(dev in k for dev in ["make", "model", "software", "android", "apple", "quicktime"]):
            has_device_metadata = True
            break

    missing_device_provenance = not has_device_metadata and not creation_time
    if missing_device_provenance:
        flags.append("Missing camera capture timestamps / device provenance headers (characteristic of web re-downloads)")

    # 3. Check for C2PA / Content Credentials in raw bytes
    c2pa_detected = False
    ai_generated_tag = False
    try:
        with open(video_path, "rb") as f:
            # Read first 1MB and last 512KB for container atoms
            header = f.read(1024 * 1024)
            f.seek(0, os.SEEK_END)
            size = f.tell()
            f.seek(max(0, size - 512 * 1024))
            tail = f.read()

        combined_bytes = header + tail
        if b"c2pa" in combined_bytes or b"cai" in combined_bytes:
            c2pa_detected = True
        if b"ai_generated" in combined_bytes or b"synthesized" in combined_bytes:
            ai_generated_tag = True
            flags.append("AI generation marker detected in container atom stream")
    except Exception:
        pass

    # "strong" = automation fingerprint, "weak" = only the absence of device provenance,
    # "none" = nothing suspicious. Only these two levels affect the similarity index.
    if scraper_fingerprint:
        suspicion_level = "strong"
    elif missing_device_provenance:
        suspicion_level = "weak"
    else:
        suspicion_level = "none"

    is_suspicious_origin = suspicion_level != "none"

    return {
        "encoder": encoder or "Not specified",
        "major_brand": major_brand,
        "creation_time": creation_time or "Missing",
        "has_device_metadata": has_device_metadata,
        "is_suspicious_origin": is_suspicious_origin,
        "suspicion_level": suspicion_level,
        "c2pa_detected": c2pa_detected,
        "ai_generated_tag": ai_generated_tag,
        "flags": flags,
        "matched": is_suspicious_origin,
        "scoring_note": (
            "C2PA presence and AI markers are reported for transparency but do not affect the "
            "similarity index; only a scraper fingerprint (strong) or missing device provenance "
            "(weak) does."
        )
    }
