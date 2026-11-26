"""
Calibration harness for the similarity thresholds.

The engine's cut-offs (0.72 TMK, 0.25 audio, 0.72 semantic, 0.70 cadence, 0.35/0.65 risk)
are heuristics. This script turns them into measurable numbers by scoring labelled pairs:

    uv run python calibrate.py pairs.jsonl
    uv run python calibrate.py pairs.jsonl --json-out > calibration.json

Input: one JSON object per line (JSONL). Either point at the two files …

    {"original": "a.mp4", "candidate": "b.mp4", "platform_action": true}

… or supply a previously exported engine payload (from `--json-out` / the GUI's Copy JSON)
to calibrate without re-running ffmpeg:

    {"platform_action": false, "result": {"similarity_index": 0.31, "layers": { ... }}}

`platform_action` is the ground truth for *that pair*: true if the platform restricted /
de-ranked the candidate, false if it distributed it normally. Rows with a null or missing
label are skipped. The script only reports how well the current scores separate the two
classes on your data; it cannot invent labels.
"""

import argparse
import json
import sys

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from checker_engine import run_originality_check

console = Console()

SIGNAL_DISPLAY = {
    "tmk_pdqf_similarity": "TMK + PDQF",
    "audio_similarity": "Audio",
    "semantic_similarity": "Semantic",
    "cadence_similarity": "Cadence",
    "similarity_index": "Index",
}

# name -> (extractor, built-in threshold)
SIGNALS = {
    "tmk_pdqf_similarity": (
        lambda r: r["layers"]["tmk_pdqf_video"]["tmk_pdqf_similarity"], 0.72
    ),
    "audio_similarity": (
        lambda r: r["layers"]["audio_spectral_peaks"]["similarity"], 0.25
    ),
    "semantic_similarity": (
        lambda r: r["layers"]["semantic_vision"]["semantic_similarity"], 0.72
    ),
    "cadence_similarity": (
        lambda r: r["layers"]["spoken_cadence_asr"]["transcript_cadence_similarity"], 0.70
    ),
    "similarity_index": (
        lambda r: r.get("similarity_index", r.get("risk_score", 0.0)), 0.65
    ),
}


def load_pairs(path: str, run_missing: bool) -> tuple[list[dict], int, int]:
    """Returns (labelled_pairs, skipped_unlabelled, synthesised_results)."""
    pairs, skipped, synthesised = [], 0, 0
    # utf-8-sig tolerates files written by Windows editors that add a BOM.
    with open(path, "r", encoding="utf-8-sig") as fh:
        for line_no, line in enumerate(fh, 1):
            line = line.strip()
            if not line or line.startswith("//"):
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SystemExit(f"{path}:{line_no}: invalid JSON ({exc})")

            if row.get("platform_action") not in (True, False):
                skipped += 1
                continue

            result = row.get("result")
            if result is None:
                original, candidate = row.get("original"), row.get("candidate")
                if not original or not candidate:
                    raise SystemExit(
                        f"{path}:{line_no}: needs either a `result` payload or "
                        f"`original` + `candidate` paths"
                    )
                if not run_missing:
                    raise SystemExit(
                        f"{path}:{line_no}: no `result` payload. Re-run with --run to analyse "
                        f"the media, or paste each pair's --json-out payload into the row."
                    )
                result = run_originality_check(original, candidate)
                synthesised += 1

            pairs.append({"label": bool(row["platform_action"]), "result": result})
    return pairs, skipped, synthesised


def scores_for(pairs: list[dict]) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    for name, (extract, _threshold) in SIGNALS.items():
        values = []
        for pair in pairs:
            try:
                values.append(float(extract(pair["result"])))
            except (KeyError, TypeError):
                values.append(0.0)
        out[name] = values
    return out


def confusion(scores: list[float], labels: list[bool], threshold: float) -> dict:
    tp = fp = tn = fn = 0
    for score, label in zip(scores, labels):
        predicted = score >= threshold
        if predicted and label:
            tp += 1
        elif predicted and not label:
            fp += 1
        elif not predicted and label:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = (tp + tn) / max(1, len(labels))
    return {
        "threshold": round(threshold, 3),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy,
    }


def sweep(scores: list[float], labels: list[bool]) -> tuple[dict, list[dict]]:
    curve = [confusion(scores, labels, t / 100) for t in range(5, 96, 5)]
    best = max(curve, key=lambda row: (row["f1"], row["accuracy"]))
    return best, curve


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate detection thresholds against labelled pairs.")
    parser.add_argument("pairs", help="JSONL file of labelled pairs (see module docstring)")
    parser.add_argument("--run", action="store_true", help="analyse media when a row has no `result` payload")
    parser.add_argument("--json-out", action="store_true", help="emit machine-readable JSON instead of tables")
    args = parser.parse_args()

    pairs, skipped, synthesised = load_pairs(args.pairs, args.run)
    if not pairs:
        console.print(
            Panel(
                f"[red]No labelled pairs found in {args.pairs}[/red]\n\n"
                "Each line needs `platform_action: true|false`. Example:\n"
                '[dim]{"original": "a.mp4", "candidate": "b.mp4", "platform_action": true}[/dim]\n\n'
                "Without ground truth there is nothing to calibrate against.",
                title="Calibration",
                border_style="red",
            )
        )
        return 1

    labels = [pair["label"] for pair in pairs]
    scores = scores_for(pairs)
    positives = sum(labels)

    report: dict = {
        "pairs": len(pairs),
        "positives": positives,
        "negatives": len(pairs) - positives,
        "skipped_unlabelled": skipped,
        "analysed_with_ffmpeg": synthesised,
        "signals": {},
    }

    for name, (extract, builtin) in SIGNALS.items():
        values = scores[name]
        best, curve = sweep(values, labels)
        current = confusion(values, labels, builtin)
        report["signals"][name] = {
            "builtin_threshold": builtin,
            "at_builtin": current,
            "best_f1": best,
            "curve": curve,
        }

    verdict_predictions = [pair["result"].get("verdict_code") == "strong_overlap" for pair in pairs]
    tp = sum(1 for p, l in zip(verdict_predictions, labels) if p and l)
    fp = sum(1 for p, l in zip(verdict_predictions, labels) if p and not l)
    fn = sum(1 for p, l in zip(verdict_predictions, labels) if not p and l)
    tn = sum(1 for p, l in zip(verdict_predictions, labels) if not p and not l)
    report["current_verdict_rule"] = {
        "description": "verdict_code == strong_overlap",
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "accuracy": (tp + tn) / len(pairs),
    }

    if args.json_out:
        print(json.dumps(report, indent=2, default=str))
        return 0

    table = Table(title="Threshold calibration", header_style="bold magenta")
    table.add_column("Signal", style="cyan", width=10, no_wrap=True)
    table.add_column("Built-in", justify="right", width=8, no_wrap=True)
    table.add_column("Precision", justify="right", width=9, no_wrap=True)
    table.add_column("Recall", justify="right", width=7, no_wrap=True)
    table.add_column("F1", justify="right", width=5, no_wrap=True)
    table.add_column("Best F1", justify="right", width=7, no_wrap=True)
    table.add_column("Best thr.", justify="right", width=9, no_wrap=True)

    for name, data in report["signals"].items():
        builtin = data["at_builtin"]
        best = data["best_f1"]
        table.add_row(
            SIGNAL_DISPLAY.get(name, name),
            f"{data['builtin_threshold']:.2f}",
            f"{builtin['precision']:.2f}",
            f"{builtin['recall']:.2f}",
            f"{builtin['f1']:.2f}",
            f"{best['f1']:.2f}",
            f"{best['threshold']:.2f}",
        )

    console.print(table)
    console.print(
        Panel(
            f"Labelled pairs: [bold]{len(pairs)}[/bold] "
            f"({positives} restricted / {len(pairs) - positives} distributed)"
            + (f"\nSkipped unlabelled rows: {skipped}" if skipped else "")
            + (f"\nAnalysed with ffmpeg: {synthesised}" if synthesised else "")
            + f"\n\nCurrent verdict rule (strong_overlap): precision "
              f"{report['current_verdict_rule']['precision']:.2f}, "
              f"recall {report['current_verdict_rule']['recall']:.2f}, "
              f"accuracy {report['current_verdict_rule']['accuracy']:.2f}"
            + ("\n\n[dim]Fewer than ~30 labelled pairs makes these numbers unstable. "
               "Treat them as a sanity check, not proof.[/dim]" if len(pairs) < 30 else ""),
            title="Summary",
            border_style="cyan",
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
