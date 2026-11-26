# Instagram Originality & Enforcement Algorithm Checker (Post-Nov 2026 Engine)

A diagnostic tool designed strictly for **video-to-video originality and bypass checking**. It compares two video files (`ORIGINAL_VIDEO` vs `CANDIDATE_VIDEO`) across all 8 asset-level detection layers enforced by Meta.

---

## The 8 Detection Layers Covered

| # | Signal / Layer | Mechanism | Platform Policy Action |
|---|---|---|---|
| **1** | **Exact Duplicate (MD5)** | Cryptographic file byte-hash identity | Immediate duplicate flag |
| **2** | **TMK + PDQF (Video Kernel)** | Meta-style 256-D continuous DCT feature vectors + diagonal temporal kernel + dual-orientation mirror check | Content Protection / Rights Manager visual match |
| **3** | **Audio Spectral Landmarks** | STFT 2D spectrogram peak constellations & coherent time-lag voting | Rights Manager audio match (music + spoken dialogue) |
| **4** | **Visual Semantic Embeddings** | 3D color histograms + Sobel edge geometry | Multi-modal ViT / DINOv2 scene similarity |
| **5** | **Spoken-Word / ASR Cadence** | Formant filtering (300-3400 Hz) & syllabic modulation envelope cross-correlation | ASR transcript & narrative alignment |
| **6** | **Third-Party Watermarks** | Corner & bottom ROI temporal variance scans (TikTok, CapCut, InShot logos) | Recommendation eligibility stripped (Mosseri policy) |
| **7** | **Aspect Ratio & Padding** | Frame boundary black-bar analysis (Letterbox / Pillarbox) | Formatting downranking (violates 9:16 Reels standard) |
| **8** | **Container & Provenance (C2PA)**| Container atom parsing, scraper footprints (`lavf`, `yt-dlp`), camera capture headers | Provenance validation |

> 📘 **How each check is implemented, the exact thresholds, the risk formula, and the JSON schema are documented in [`HOW_IT_WORKS.md`](HOW_IT_WORKS.md).**

---

## Setup (uv)

This is a [uv](https://docs.astral.sh/uv/) project — Python 3.12 is pinned in `.python-version`, dependencies live in `pyproject.toml`, and `uv.lock` pins the resolved versions.

```bash
# Install Python 3.12 + all dependencies into .venv
uv sync
```

`uv run` auto-syncs on every invocation, so `uv sync` is optional after the first run. `ffmpeg`/`ffprobe` must be on `PATH` (used for frame and audio extraction).

```bash
# Lint (no extra install needed)
uvx ruff check .
```

## How to Launch

### 1. Desktop GUI (Double-Click)
* Double-click **`launch_checker.vbs`** in Windows Explorer. It launches the clean dark-mode GUI silently without keeping a black terminal window open.
* Select your original video, select your edited candidate video, and click **Run Multi-Layer Video Bypass Check**.
* Each result row has a **`⧉` copy button** on the right (copies that row as `Layer | Metric | Threshold | Status | Evidence`), and rows are colour-coded by result: red = flagged, green = cleared, amber = format penalty.
* After a check finishes, the **`⧉ Copy JSON`** button in the verdict card copies the full result payload (same engine shape as `--json-out`, plus a `gui_report` block mirroring the screen).

### 2. Command Line / Headless Automation
```bash
cd insta-algo-bypass-checker

# Interactive CLI check:
uv run python main.py <ORIGINAL_VIDEO> <CANDIDATE_VIDEO>

# JSON output for automated scripting/pipelines:
uv run python main.py <ORIGINAL_VIDEO> <CANDIDATE_VIDEO> --json-out
```

### 3. Calibration (optional)

Thresholds ship as heuristics. To check them against real outcomes, label pairs in a JSONL file
and run:

```bash
uv run python calibrate.py calibration_pairs.example.jsonl
uv run python calibrate.py pairs.jsonl --json-out > calibration.json
```

Each line needs `platform_action: true|false` (did Instagram restrict/de-rank that candidate?),
plus either `original` + `candidate` paths (with `--run`) or a saved `result` payload from
`--json-out` / the GUI's Copy JSON.

## Reading the Result

The report measures **asset-to-asset similarity**, not a platform outcome. Instagram's reference
corpus, rights claims and account history are not visible to this tool, so verdicts are worded as
evidence overlap:

| `verdict_code` | Meaning |
|---|---|
| `low_overlap` | No signal fired and the similarity index is below 0.35 |
| `mixed` | Partial overlap — not enough for a duplicate call |
| `strong_overlap` | Index ≥ 0.65 **or** at least two independent signals fired |

The **similarity index** (0–100%) is a weighted overlap with the supplied original, *not* a
probability and not a prediction of enforcement. Each layer also carries an **evidence grade**:
`match` (threshold fired), `partial` (above noise, below threshold), `coincidence` (measurable but
not evidence of reuse), `penalty` (watermark/padding/format — eligibility only), `clear`, or
`insufficient` (muted, non-speech, no frames). Audio reuse alone is normal and licensed on
Instagram; the evidence note says so explicitly.

`risk_score` and `bypassed` remain in the JSON as legacy aliases for `similarity_index` and
`verdict_code == "low_overlap"`.
