"""
Third-Party Watermark, UI Overlay, and Pillarbox/Black-bar Detector.
Signals #9, #10:
- Watermark detection: Scans the four corners and bottom margin where TikTok, CapCut,
  InShot, or Reels logos reside. Analyzes static high-contrast edge regions across frames.
- Format / Quality penalty: Detects letterboxing (black bars on top/bottom) or
  pillarboxing (black/blurred bars on sides) which violate 9:16 Reels native recommendations.
"""

import numpy as np
from PIL import Image
from scipy.ndimage import sobel
from tmk_pdqf import extract_sampled_frames


def detect_watermark_in_rois(frames: list[Image.Image]) -> tuple[bool, float, str]:
    """
    Examines regions of interest (ROIs) across multiple frames:
    - Top-left, Top-right, Bottom-left, Bottom-right corners (watermark spots)
    - Bottom 15% (CapCut / TikTok username overlay spots)

    A watermark presents as a spatially persistent, high-contrast static element
    that remains unchanged while the background video changes behind it.
    """
    if len(frames) < 3:
        return False, 0.0, "Insufficient frames to analyze watermark persistence"

    # Convert frames to gray arrays
    gray_frames = [np.asarray(f.convert("L"), dtype=np.float32) for f in frames]
    h, w = gray_frames[0].shape

    # Define Regions of Interest (normalized coordinates)
    rois = {
        "top_right": (0, int(h * 0.22), int(w * 0.65), w),
        "bottom_right": (int(h * 0.78), h, int(w * 0.65), w),
        "top_left": (0, int(h * 0.22), 0, int(w * 0.35)),
        "bottom_left": (int(h * 0.78), h, 0, int(w * 0.35)),
        "bottom_center": (int(h * 0.82), h, int(w * 0.25), int(w * 0.75))
    }

    max_persistence = 0.0
    detected_roi = ""

    for name, (y1, y2, x1, x2) in rois.items():
        # Compute gradient (edge) maps in this ROI across frames
        roi_edges = []
        for g in gray_frames:
            crop = g[y1:y2, x1:x2]
            dx = sobel(crop, axis=1)
            dy = sobel(crop, axis=0)
            edge_mag = np.sqrt(dx**2 + dy**2)
            roi_edges.append(edge_mag)

        # Measure edge density
        avg_edge_density = np.mean([np.mean(e > 25.0) for e in roi_edges])
        
        # If there are notable edges, check temporal persistence (variance across time)
        if avg_edge_density > 0.04:  # contains graphic or text
            stacked = np.stack(roi_edges, axis=0)
            # Low temporal variance with high mean edges indicates a static graphic/watermark
            mean_edge = np.mean(stacked, axis=0)
            std_edge = np.std(stacked, axis=0)
            
            # Static score: ratio of invariant edges
            invariant_pixels = np.count_nonzero((mean_edge > 30.0) & (std_edge < 15.0))
            total_pixels = (y2 - y1) * (x2 - x1)
            persistence_ratio = invariant_pixels / float(total_pixels)

            if persistence_ratio > max_persistence:
                max_persistence = persistence_ratio
                detected_roi = name

    # Calibrated threshold: persistent overlay of >= 0.025 (2.5% of corner area)
    has_watermark = max_persistence >= 0.025
    details = f"Static overlay signature in {detected_roi} ({max_persistence*100:.1f}% density)" if has_watermark else "Clean margins, no persistent logo detected"

    return has_watermark, float(max_persistence), details


def detect_aspect_ratio_and_padding(frames: list[Image.Image]) -> dict:
    """
    Checks if the video is natively 9:16 vertical or has artificial letterbox / pillarbox padding.
    Instagram recommendations heavily penalize horizontal/letterboxed content in Reels feed.
    """
    if not frames:
        return {"has_padding": False, "padding_type": "NONE", "aspect_ratio_status": "UNKNOWN"}

    first_frame = frames[0]
    gray = np.asarray(first_frame.convert("L"), dtype=np.float32)
    h, w = gray.shape

    # Check top/bottom horizontal black bands (letterboxing)
    top_band = gray[:int(h * 0.15), :]
    bottom_band = gray[int(h * 0.85):, :]
    
    top_black = np.mean(top_band) < 15.0 and np.std(top_band) < 5.0
    bottom_black = np.mean(bottom_band) < 15.0 and np.std(bottom_band) < 5.0

    # Check side pillarbox bands
    left_band = gray[:, :int(w * 0.15)]
    right_band = gray[:, int(w * 0.85):]

    left_black = np.mean(left_band) < 15.0 and np.std(left_band) < 5.0
    right_black = np.mean(right_band) < 15.0 and np.std(right_band) < 5.0

    has_padding = False
    padding_type = "NONE"

    if top_black and bottom_black:
        has_padding = True
        padding_type = "LETTERBOX_TOP_BOTTOM"
    elif left_black and right_black:
        has_padding = True
        padding_type = "PILLARBOX_SIDES"

    return {
        "has_padding": has_padding,
        "padding_type": padding_type,
        "aspect_ratio_score": 0.0 if not has_padding else 1.0,
        "details": f"Detected {padding_type}" if has_padding else "Full frame 9:16 edge-to-edge coverage"
    }


def analyze_visual_presentation(video_path: str) -> dict:
    """
    Combines watermark analysis and aspect ratio formatting check.
    """
    frames = extract_sampled_frames(video_path, target_fps=1.0, max_frames=15)
    
    has_wm, wm_score, wm_details = detect_watermark_in_rois(frames)
    padding_info = detect_aspect_ratio_and_padding(frames)

    matched = has_wm or padding_info["has_padding"]

    return {
        "has_watermark": has_wm,
        "watermark_score": wm_score,
        "watermark_details": wm_details,
        "padding_info": padding_info,
        "matched": matched
    }
