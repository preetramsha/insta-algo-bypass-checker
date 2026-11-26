# How It Works — Deep Dive

This document explains, layer by layer, **what this tool measures, how each measurement is
implemented, and how the final verdict is computed**. It is written for anyone reading the code
on GitHub: every number, threshold and formula below maps to a constant you can find in the
repository.

---

## 1. What this tool is (and is not)

`insta-algo-bypass-checker` compares two local video files — an **original** and a **candidate
edit** — and reports how close the candidate still is to the original across the signal families
that modern originality/dedup systems use: file identity, perceptual video hashing, audio
fingerprinting, visual semantics, speech cadence, third-party watermarks, framing, and container
provenance.

What it is:

- A **local, offline** diagnostic. No network calls, no uploads, no accounts. Your videos never
  leave the machine.
- A **self-contained reference implementation**: PDQ/PDQF hashing, TMK-style temporal matching,
  constellation audio hashing, and provenance inspection are all written from scratch in this
  repo (only `numpy`, `scipy`, `Pillow`, `click`, `rich` are used).
- **Deterministic**: the same two files always produce the same scores.

What it is not:

- It is **not** Meta's proprietary stack, and it does not reproduce Meta's exact scores. The
  layers are faithful *architectural* simulations of publicly documented techniques (PDQ/PDQF,
  TMK, Rights Manager-style audio landmarks, content credentials), calibrated to plausible
  thresholds. A "CLEARED" here means "this signal found no strong evidence of reuse", not
  "Instagram will definitely distribute your Reel".
- It cannot see account-level or behavioural signals (watch time, follower graph, posting
  history, engagement) — only asset-level similarity.

---

## 2. Requirements and entry points

| Requirement | Why |
|---|---|
| Python ≥ 3.12 | pinned in `.python-version`; dependencies resolved by `uv` |
| `ffmpeg` + `ffprobe` on `PATH` | frame/audio extraction and container probing — the only non-Python dependency |
| Windows (GUI only) | the Tkinter GUI is the desktop front-end; the CLI is portable |

Two front-ends, **one engine**:

```
uv run python main.py <ORIGINAL> <CANDIDATE> [--json-out]   # terminal report / JSON
uv run python gui.py                                        # desktop GUI (same results)
```

Both call `checker_engine.run_originality_check(original, candidate)` and receive the same
dictionary. The GUI additionally renders per-row copy buttons (`⧉`) and colours each row by its
result status (red = flagged, green = cleared, amber = format penalty). Once a check finishes,
the **`⧉ Copy JSON`** button in the verdict card copies the complete result payload (identical in
shape to `--json-out`) to the clipboard, so a GUI run can be pasted straight into a ticket, issue
or script.

---

## 3. Architecture

```
                     ┌───────────────────────────┐
  main.py (click) ──►│                           │
                     │  checker_engine.py        │
  gui.py (tkinter)──►│  run_originality_check()  │
                     └─────────────┬─────────────┘
                                   │
     ┌──────────────┬──────────────┼───────────────┬─────────────────┬──────────────────┐
     ▼              ▼              ▼               ▼                 ▼                  ▼
 tmk_pdqf.py   audio_          semantic_     asr_matcher.py   watermark_        metadata_
 (PDQ/PDQF +   fingerprint.py  vision.py     (speech cadence) detector.py       checker.py
  TMK kernel)  (landmarks)     (colour+edge)                   (logos+padding)   (C2PA/tags)
     │              │              │               │                 │                  │
     └──────────────┴──────────────┴───────────────┴─────────────────┴──────────────────┘
                                   │
                         shared helpers: pdq.py, pdqf.py,
                         tmk.py (frame sampler), ffmpeg/ffprobe subprocesses
```

| File | Role |
|---|---|
| `checker_engine.py` | orchestrates all layers, computes weighted risk, builds verdict + trigger list |
| `tmk_pdqf.py` | frame sampling, PDQ/PDQF profiles, TMK temporal kernel, mirror check |
| `pdq.py`, `pdqf.py` | 256-bit binary hash and 256-D continuous DCT descriptor |
| `audio_fingerprint.py` | STFT spectral peaks, combinatorial hashing, offset-histogram matching |
| `semantic_vision.py` | 528-D colour+edge frame descriptor, cosine similarity, split-screen heuristic |
| `asr_matcher.py` | speech-band envelope extraction and cadence cross-correlation |
| `watermark_detector.py` | static-overlay persistence in corner ROIs; letterbox/pillarbox test |
| `metadata_checker.py` | container tags, scraper/encoder footprints, C2PA byte scan |
| `tmk.py` | legacy/alternate PDQ-DTW module; only its frame sampler is used by other layers |
| `main.py` / `gui.py` | terminal and desktop front-ends |

**Frame sampling caps** (important for long videos — only the first N seconds are sampled):

| Layer | Rate | Max frames | Coverage |
|---|---|---|---|
| TMK + PDQF | 2 fps | 60 | first ~30 s |
| Visual semantics | 1 fps | 20 | first ~20 s |
| Watermarks / framing | 1 fps | 15 | first ~15 s |
| Audio fingerprint | — | whole track | full duration (PCM decoded) |

Frames are extracted by `ffmpeg ... -vf fps=R,scale=128:128 -f rawvideo -pix_fmt rgb24 -` and
read as a raw byte stream; nothing is written to disk.

---

## 4. The scoring model

Each layer produces a similarity (or a binary penalty). They are combined into a single
**Detection Risk Index** in `[0, 1]`:

```
risk = 0.35·TMK + 0.25·audio + 0.12·semantic + 0.08·ASR
     + 0.10·watermark + 0.05·padding + 0.05·provenance
```

| Component | Weight | Value fed into the formula |
|---|---|---|
| TMK + PDQF similarity | 0.35 | continuous score `[0,1]` |
| Audio fingerprint similarity | 0.25 | continuous score `[0,1]` |
| Visual semantic similarity | 0.12 | cosine similarity `[0,1]` |
| Speech cadence similarity | 0.08 | correlation `[0,1]` |
| Third-party watermark | 0.10 | `1.0` if detected, else `0.0` |
| Letterbox/pillarbox padding | 0.05 | `1.0` if detected, else `0.0` |
| Suspicious provenance | 0.05 | `1.0` if detected, else `0.0` |

Special case: if the files are **byte-identical (MD5 match)**, `risk` is forced to `1.0`.
Weights sum to exactly `1.0`, so a candidate that trips every signal reaches `1.0`.

### Verdict bands

```python
bypassed = (no trigger flags) and (risk < 0.35)
flagged  = (risk >= 0.65) or (len(flags) >= 2)
otherwise: HIGH RISK / RESTRICTED
```

| Verdict | Condition |
|---|---|
| `BYPASSED (Eligible for Explore / Reels Recommendation)` | zero trigger flags **and** risk < 0.35 |
| `FLAGGED AS UNORIGINAL (Stripped of Recommendations & Linked to Original Creator)` | risk ≥ 0.65 **or** ≥ 2 trigger flags |
| `HIGH RISK / RESTRICTED (Distribution Likely Throttled)` | everything in between |

Note the asymmetry: two independent flags are enough to flag a candidate even if the weighted
risk stays low, because a single strong match (e.g. audio) plus a formatting penalty is a much
worse sign than a mild similarity everywhere.

### Worked example (bundled test files)

`test_orig.mp4` → `test_transformed.mp4` reports 35.6% risk. The arithmetic:

| Component | Value | Weighted |
|---|---|---|
| TMK + PDQF | 0.33 | 0.1155 |
| Audio | 0.01 | 0.0025 |
| Semantic | 0.74 | 0.0888 |
| ASR | 0.00 | 0.0000 |
| Watermark | 1.00 (logo found) | 0.1000 |
| Padding | 0.00 | 0.0000 |
| Provenance | 1.00 (`lavf` muxer) | 0.0500 |
| **Total** | | **≈ 0.3568 → 35.6%** |

Flags fired: watermark (1) + provenance (1) = 2 → verdict `FLAGGED`.

---

## 5. Layer 1 — Exact duplicate (MD5)

**Simulates:** byte-level duplicate detection / hash blocklists.

**Implementation** (`checker_engine.get_file_md5`): streams the file in 64 KiB chunks into
`hashlib.md5()` and compares the hex digests. Any container-level byte change (re-encode, tag
edit, remux) breaks the match — which is exactly why the remaining layers exist.

**Report:** `Different` / `Identical`, threshold `N/A`.

**Note:** a crypto hash is a blunt instrument here; use `--json-out` if you want the raw digests
(`layers.exact_duplicate.md5_original` / `md5_candidate`).

---

## 6. Layer 2 — TMK + PDQF perceptual video kernel

**Simulates:** Meta/ThreatExchange-style perceptual video matching (PDQ image hash + temporal
kernel), including the mirror-detection pass.

### 6.1 PDQ — 256-bit perceptual image hash (`pdq.py`, `pdqf.py`)

For each sampled frame:

1. Convert to luminance with BT.601 weights (`0.299R + 0.587G + 0.114B`).
2. Resize to **64×64** bilinear.
3. Apply an orthogonal **2-D DCT-II** (separable, `scipy.fftpack.dct`).
4. Keep the **16×16 low-frequency quadrant** → 256 coefficients.
5. Threshold each coefficient against the median of the AC coefficients (`coeffs[1:]`) →
   256 bits. The result is packed into 32 bytes / 64 hex characters.

Distance between two hashes is the **Hamming distance** (0–256 bits).

### 6.2 PDQF — continuous descriptor (`pdqf.py`)

Same DCT path, but instead of quantising, the DC term is zeroed (so exposure changes do not
dominate) and the 256 coefficients are **L2-normalised** into a unit vector. The cosine
similarity between two such vectors is just their dot product — robust to compression and mild
colour shifts in a way the binary hash is not. A quality value `min(100, ‖coeffs‖ / 2.5)` is
also produced as an information-density proxy.

> Two implementations exist for historical reasons: `pdq.py` (used by the legacy `tmk.py` DTW
> module) and `pdqf.py` (used by the active pipeline, which returns both the binary hash and the
> float vector in one pass).

### 6.3 Frames and orientation

`compute_video_tmk_pdqf_profile` samples at **2 fps, up to 60 frames**, and computes PDQ + PDQF
for **both the frame and its horizontal flip**. Meta evaluates mirrored uploads too, so a
mirrored re-upload cannot slip past by flipping pixels.

### 6.4 Temporal Match Kernel (`compute_tmk_kernel_score`)

Given the two sequences of unit PDQF vectors (`N₁ × 256`, `N₂ × 256`):

1. `S = V₁ · V₂ᵀ` → an `N₁ × N₂` cosine-similarity matrix.
2. For every diagonal of `S` with at least 3 elements (i.e. every possible time offset), take
   `mean(max(0, s))` and keep the best value → `diag_score`. This rewards a coherent run of
   frames matching in the same order, not isolated look-alike frames.
3. Compute bidirectional coverage: for each frame in A its best match in B, and vice versa,
   averaged → `coverage`.
4. `score = 0.70 · diag_score + 0.30 · coverage`
5. `peak = max(S)` (single best frame pair) is reported separately.

The whole thing is executed twice — normal vs normal, and normal vs **flipped** — and
`is_mirrored` records which orientation wins. `final = max(normal, flipped)`.

### 6.5 Verdict for this layer

```python
matched = final_score >= 0.72 or avg_hamming <= 42   # ~16% of 256 bits
confidence = "HIGH" if score >= 0.85 else "MEDIUM" if matched else "LOW"
```

`avg_hamming` is the mean per-frame Hamming distance on the winning orientation.

**Report:** `0.33 (Flip: True, 129.6b)` → score 0.33, mirrored match won, mean 129.6 differing
bits. NaN-safe: if either video yields no frames, the layer returns score 0, Hamming 256,
`confidence: NONE`.

**Limitations:** the kernel scans time offsets but not *speed* warps; `tmk.py` contains a proper
DTW implementation (`dynamic_time_warping_sim`) that is kept for reference but not used by the
engine. There is no scale-invariant interest region, so aggressive crops will reduce the score
more than a production system would.

---

## 7. Layer 3 — Audio spectral landmarks

**Simulates:** Rights Manager / Content-ID-style acoustic fingerprinting (Shazam-family).

**Pipeline** (`audio_fingerprint.compare_audio_fingerprints`):

1. `ffmpeg -vn -acodec pcm_s16le -ar 16000 -ac 1 -f s16le -` → mono 16 kHz PCM in memory.
2. STFT via `scipy.signal.spectrogram` (`nperseg=1024`, `noverlap=512` → 32 ms hop).
3. Convert to dB; find **local maxima** with a 7×15 `maximum_filter` footprint; keep peaks above
   `median + 15 dB`.
4. Build **combinatorial landmarks**: each anchor peak is paired with the next 9 peaks
   (`fan_value=10`) that occur 1–100 STFT frames later (≈ up to 3.2 s). Each pair becomes a
   24-bit-ish integer `((f1 & 0xFF) << 16) | ((f2 & 0xFF) << 8) | dt`.
5. Index the first video's hashes; for every hash shared with the second video, vote for the time
   offset `t₁ − t₂`. A genuine reuse produces a **sharp spike** in this offset histogram even
   when the audio is shifted or partially trimmed.
6. Score:

```python
coherence_ratio = peak_offset_votes / min(len(hashes1), len(hashes2))
similarity      = min(1.0, coherence_ratio * 4.0)
matched         = peak_offset_votes >= 15 or similarity >= 0.25
```

Edge cases are explicit: both silent → `BOTH_MUTED`, one silent → `ONE_MUTED`, fewer than 5
peaks in either track → `INSUFFICIENT_PEAKS`. None of these are treated as a match.

**Report:** `0.01 (1 coherent landmark matches aligned.)`, threshold `>= 0.25 (15)`.

**Limitations:** frequency is folded into 8 bits, so bins ≥ 256 alias onto lower bins; the
15-vote floor is tuned for short clips and will under-score heavily remixed audio with only a
short shared segment.

---

## 8. Layer 4 — Visual semantic embeddings

**Simulates:** multimodal embedding similarity (DINOv2/VideoCLIP-style "is this the same scene?")
— implemented with compact hand-crafted descriptors so the project stays dependency-free.

**Descriptor** (`compute_frame_semantic_vector`), per frame:

- 128×128 RGB → **8×8×8 3-D colour histogram** (512 bins, L1-normalised) → global palette and
  scene colour distribution.
- Sobel gradient magnitude → **4×4 grid of mean edge energy** (16 values, L2-normalised) →
  composition / layout signature.
- Concatenated: **528-dimensional vector** per frame.

`compare_visual_semantics` samples **1 fps, up to 20 frames**, averages the descriptors per video,
and takes the **cosine similarity** of the two mean vectors. `matched` (reported as
`is_semantic_duplicate`) is `similarity >= 0.72`.

A separate **split-screen heuristic** checks the middle horizontal band (45–55 % height) for a
hard row-to-row intensity jump (`max row diff > 40`) in the candidate's first 5 frames; if found
it adds the "superficial edit / reaction layout" trigger.

**Report:** `0.74`, threshold `>= 0.72`.

**Limitations:** colour + edge statistics are not semantic in the neural sense. They are strong
for scene/palette continuity and weak for "same subject, different set". They also react to
colour grading, so a heavily LUT-graded edit scores lower than a plain re-upload.

---

## 9. Layer 5 — Spoken-word / ASR cadence

**Simulates:** transcript/cadence alignment — catching a re-read script or a voice-changed dub.
There is **no speech-to-text model** here; the layer compares the *rhythm* of speech.

**Pipeline** (`asr_matcher.compare_speech_cadence`):

1. Reuse the 16 kHz mono PCM from the audio layer.
2. 4th-order Butterworth **band-pass 300–3400 Hz** (telephone speech band) → `filtfilt`.
3. Full-wave rectify, then 2nd-order low-pass at **8 Hz** → syllabic modulation envelope, i.e.
   the syllable/pause rhythm.
4. Downsample to 100 Hz, reject stationary audio (if `std/mean < 0.25` it is a tone, not speech →
   zero envelope).
5. Zero-mean, unit-normalised **Pearson-style cross-correlation** over the overlapping length;
   take `max |corr|`.
6. `matched = max_corr >= 0.70`.

**Report:** `0.00`, threshold `>= 0.70`. If either file has no audio or is under ~1 s of samples,
the layer short-circuits to `NO_AUDIO_OR_TOO_SHORT`.

**Limitations:** because it is an envelope, it also fires on music with strong rhythmic
structure; it cannot distinguish "same words, different voice" from "same instrumental beat".

---

## 10. Layer 6 — Third-party watermarks and wordmarks

**Simulates:** recommendation-eligibility penalties for visible TikTok / CapCut / InShot / other
platform branding baked into the pixels.

**Pipeline** (`watermark_detector.detect_watermark_in_rois`), candidate video only, 1 fps up to
15 frames, each converted to grayscale:

1. Five ROIs (fractions of frame size):

   | ROI | Vertical | Horizontal |
   |---|---|---|
   | `top_left` | 0–22 % | 0–35 % |
   | `top_right` | 0–22 % | 65–100 % |
   | `bottom_left` | 78–100 % | 0–35 % |
   | `bottom_right` | 78–100 % | 65–100 % |
   | `bottom_center` | 82–100 % | 25–75 % |

2. Per frame and ROI, compute a **Sobel edge magnitude** map.
3. Gate: average edge density (`fraction of pixels > 25`) must exceed **0.04**, otherwise the ROI
   is considered empty.
4. **Temporal persistence**: a pixel is "invariant" when its mean edge over time is `> 30` while
   its standard deviation is `< 15`. That is the signature of a logo: crisp, motionless, present
   while the video moves behind it.
5. `persistence_ratio = invariant_pixels / ROI_area`, take the maximum across ROIs.
6. `has_watermark = persistence_ratio >= 0.025` (2.5 % of the ROI).

**Report:** `Static overlay signature in top_left (13.6% density)`, threshold `Corner ROI`.

**Limitations:** it is a persistence detector, not OCR — it cannot tell TikTok from CapCut, and a
permanently burned-in caption or channel bug will also trip it. A semi-transparent logo that
fades in and out may fall below the threshold.

---

## 11. Layer 7 — Aspect ratio and padding

**Simulates:** the formatting penalty for letterboxed 16:9 content pushed into a 9:16 Reels feed.

**Implementation** (`detect_aspect_ratio_and_padding`), **first sampled frame only**:

- Top and bottom 15 % bands are "black" if `mean < 15` and `std < 5`.
- Left and right 15 % bands are tested the same way.
- Both horizontal bands black → `LETTERBOX_TOP_BOTTOM`; both vertical bands black →
  `PILLARBOX_SIDES`; otherwise `NONE` (reported as "Full frame 9:16 edge-to-edge coverage").

**Report:** `PENALTY` / `CLEARED`, threshold `9:16 Full`. This layer is the only one that renders
**amber** in the GUI, because it is a formatting penalty rather than an originality match.

**Limitations:** a genuine night scene with dark borders can false-positive; conversely a blurred
rather than black pillarbox is not detected.

---

## 12. Layer 8 — Container metadata and provenance

**Simulates:** provenance validation — is this a native capture, or a re-download/automation
artifact? It also looks for Content Credentials (C2PA).

**Pipeline** (`metadata_checker.inspect_metadata_and_provenance`), candidate video only:

1. `ffprobe -show_format -show_streams` → container and stream tags (lower-cased).
2. **Scraper/automation fingerprint:** if any of
   `lavf, ffmpeg, libavformat, handbrake, snaptik, tikmate, ssstik, ytdl, yt-dlp, pytube,
   streamrip, online-convert`
   appears in the `encoder` tag or any tag value → suspicious origin.
3. **Device provenance:** presence of any tag key containing `make, model, software, android,
   apple, quicktime`. If neither a device tag nor a `creation_time` exists, a flag noting
   "characteristic of web re-downloads" is recorded.
4. **Credential / AI byte scan:** the first 1 MiB and last 512 KiB of the file are searched for
   `c2pa` / `cai` (Content Credentials present) and `ai_generated` / `synthesized` (generative
   marker). Results are reported as `c2pa_detected` / `ai_generated_tag`.
5. `matched = is_suspicious_origin` (i.e. step 2).

**Report:** `Scraper Tag Detected` / `Encoder: …`, threshold `Native Tags`.

**Behaviour worth knowing:** the "missing capture timestamps" note is appended to the layer's
`flags` list, but suspicion itself is only raised by a scraper fingerprint — so that note surfaces
in the trigger list only when a scraper tag is *also* present. The C2PA/AI findings are reported
in the JSON but do not currently affect the risk score. `NATIVE_CAMERA_CONTAINER_TAGS` is defined
for future use and not yet consulted.

**Limitations:** metadata is trivially editable; a cleaned remux with no tags and no device
headers simply looks "not suspicious" rather than "native".

---

## 13. Reading the output

### Terminal / GUI table

| Column | Meaning |
|---|---|
| Detection Signal / Layer | the 8 rows above |
| Measured Similarity / Evidence | score, plus per-layer evidence (mirror flag, Hamming bits, peak votes, ROI, encoder) |
| Meta Threshold | the calibrated cut-off used by that layer |
| Result Status | `CLEARED`, `FLAGGED`, `MATCHED (Flag)`, `PENALTY` |

Trigger lines follow the verdict panel and list every reason that fired, e.g.:

```
• Perceptual Video Match: TMK+PDQF detected horizontally mirrored duplicate (similarity 1.00, hamming 3.7b) (Signal #2)
• Third-Party Watermark / Wordmark Penalty: Static overlay signature in bottom_center (68.4% density) (Signal #10)
```

(The `Signal #N` suffixes are an internal, finer-grained checklist that the eight public layers
map onto; they are labels, not extra scoring terms.)

### JSON shape (`--json-out`)

```jsonc
{
  "verdict": "...", "bypassed": false, "risk_score": 0.3563,
  "flagged_reasons": ["..."],
  "layers": {
    "exact_duplicate":      { "matched": false, "md5_original": "...", "md5_candidate": "..." },
    "tmk_pdqf_video":       { "tmk_pdqf_similarity": 0.33, "peak_frame_similarity": ...,
                              "score_normal": ..., "score_flipped": ...,
                              "avg_hamming_distance": 129.6, "is_mirrored": true,
                              "matched": false, "confidence": "LOW", "frames_compared": [60, 60] },
    "audio_spectral_peaks": { "similarity": 0.01, "peak_offset_votes": 1, "matched_hashes": ...,
                              "matched": false, "status": "NO_AUDIO_MATCH", "details": "..." },
    "semantic_vision":      { "semantic_similarity": 0.74, "is_semantic_duplicate": true,
                              "split_screen_detected": false, "matched": true },
    "spoken_cadence_asr":   { "transcript_cadence_similarity": 0.0, "matched": false, "status": "..." },
    "visual_presentation":  { "has_watermark": true, "watermark_score": 0.136,
                              "watermark_details": "...", "padding_info": { ... }, "matched": true },
    "metadata_provenance":  { "encoder": "Lavf...", "is_suspicious_origin": true,
                              "c2pa_detected": false, "ai_generated_tag": false, "flags": [ ... ] }
  },
  "meta_policy_analysis": {
    "has_material_audio_change": true,     // neither audio nor cadence matched
    "has_material_visual_change": true,    // TMK similarity < 0.60
    "split_screen_detected": false
  }
}
```

`meta_policy_analysis` is descriptive only — it is printed in JSON for transparency but does not
alter the verdict.

---

## 14. Tuning guide

All knobs are module-level constants or literal thresholds in one function each:

| What | Value | Where |
|---|---|---|
| Risk weights | 0.35 / 0.25 / 0.12 / 0.08 / 0.10 / 0.05 / 0.05 | `checker_engine.run_originality_check` |
| Verdict bands | 0.35 bypass, 0.65 flag, ≥2 flags | same |
| TMK pass | 0.72 score or ≤42 bits | `tmk_pdqf.compare_tmk_pdqf` |
| Frame sampling | 2 fps / 60 frames | `tmk_pdqf.compute_video_tmk_pdqf_profile` |
| Audio pass | ≥15 votes or ≥0.25 similarity | `audio_fingerprint.compare_audio_fingerprints` |
| Audio peak gate | median + 15 dB, 7×15 local max | `get_spectral_peaks` |
| Semantic pass | cosine ≥ 0.72 | `semantic_vision.compare_visual_semantics` |
| ASR pass | correlation ≥ 0.70 | `asr_matcher.compare_speech_cadence` |
| Watermark pass | persistence ≥ 2.5 % of ROI | `watermark_detector.detect_watermark_in_rois` |
| Padding bands | 15 % margins, mean < 15, std < 5 | `detect_aspect_ratio_and_padding` |
| Scraper signatures | tag list | `metadata_checker.KNOWN_SCRAPER_TAGS` |

Because the weights sum to 1.0, changing them is safe as long as they still sum to 1.0 —
otherwise the risk scale stops being a percentage.

---

## 15. Known limitations (by design)

- **Sampling caps** mean a 3-minute video is judged mostly on its first 15–30 seconds.
- **`tmk.py` is legacy.** It offers a DTW-based comparison and a `0.78` threshold, but the engine
  uses `tmk_pdqf.py`; only `extract_sampled_frames` is shared.
- **No true semantic model.** Colour/edge descriptors approximate scene similarity.
- **No speech recognition.** The ASR layer measures cadence, not words.
- **No OCR on watermarks.** Persistence of static high-contrast edges is the whole signal.
- **Provenance is advisory.** Tag absence is not evidence of a native capture.
- **Thresholds are calibrated heuristics**, tuned on the bundled 3–7 second samples, not on a
  large labelled corpus.
- **Windows clipboard nuance:** the GUI's `⧉` copy uses the Tk clipboard, which is owned by the
  app while it runs.

---

## 16. Typical workflows

```powershell
# Quick sanity check while editing
uv run python main.py original.mp4 candidate.mp4

# Batch/CI: one JSON per candidate pair
uv run python main.py original.mp4 candidate.mp4 --json-out > report.json

# Interactive desktop use, per-row copy of any result line
uv run python gui.py
```

The author's intended use is answering one question: *"after my edit, which detection layer can
still link this upload back to the original?"* — the trigger list is the actionable part of the
report; the risk percentage is a summary of it.
