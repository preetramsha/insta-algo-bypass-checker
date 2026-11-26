"""
CLI and High-Precision Diagnostic Report Generator for Instagram Originality Checker.
Direct Video-to-Video Inspection Suite (All 8 Layers).
"""

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn
from checker_engine import run_originality_check

console = Console()


@click.command()
@click.argument("original_video", type=click.Path(exists=True))
@click.argument("candidate_video", type=click.Path(exists=True))
@click.option("--json-out", is_flag=True, help="Output raw JSON results for scripting")
def main(original_video: str, candidate_video: str, json_out: bool):
    """
    Simulates Instagram's post-Nov 2026 Originality & Enforcement Stack (All 8 Layers).
    Compares ORIGINAL_VIDEO vs CANDIDATE_VIDEO across:
    1. Exact Cryptographic Hash (MD5)
    2. Meta TMK + PDQF Perceptual Temporal Video Kernel
    3. Audio Spectral Peak Landmarks (Rights Manager)
    4. Multi-Modal Visual Semantic Embeddings
    5. Spoken-Word / Narration Cadence (ASR)
    6. Third-Party Watermarks & Wordmarks (TikTok, CapCut)
    7. Aspect Ratio & Padding (Letterbox / Pillarbox)
    8. Container Metadata & Provenance (C2PA, Scraper Tags)
    """
    if not json_out:
        console.print(Panel.fit(
            "[bold cyan]Instagram Originality & Enforcement Video Checker[/bold cyan]\n"
            "[dim]Comparing Videos Across All 8 Signals (TMK+PDQF, Rights Manager, Watermarks, C2PA, ASR)[/dim]",
            border_style="cyan"
        ))

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True
    ) as progress:
        task = progress.add_task("[yellow]Running 8-layer multi-modal inspection...", total=None)
        results = run_originality_check(original_video, candidate_video)
        progress.remove_task(task)

    if json_out:
        import json
        print(json.dumps(results, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        return

    # Render Terminal Report
    similarity = results["similarity_index"]
    verdict_code = results["verdict_code"]
    risk_color = {"strong_overlap": "red", "mixed": "yellow"}.get(verdict_code, "green")

    evidence_labels = {
        "match": ("match", "bold red"),
        "partial": ("partial", "yellow"),
        "penalty": ("penalty", "magenta"),
        "coincidence": ("no overlap", "dim"),
        "clear": ("clear", "green"),
        "insufficient": ("n/a", "dim"),
    }

    def evidence_cell(key: str) -> str:
        grade = results["evidence"][key]["grade"]
        label, style = evidence_labels.get(grade, (grade, "white"))
        return f"[{style}]{label}[/{style}]"

    summary_table = Table(title="8-Layer Signal Matrix", show_header=True, header_style="bold magenta")
    summary_table.add_column("Layer / Signal", style="cyan", width=28)
    summary_table.add_column("Similarity / Metric", justify="center", width=24)
    summary_table.add_column("Threshold", justify="center", width=13)
    summary_table.add_column("Result", justify="center", width=12)
    summary_table.add_column("Evidence", justify="center", width=13)

    # 1. Exact MD5
    m_exact = results["layers"]["exact_duplicate"]["matched"]
    summary_table.add_row(
        "1. Exact Duplicate (MD5)",
        "Identical" if m_exact else "Different",
        "N/A",
        "[red]MATCHED[/red]" if m_exact else "[green]CLEARED[/green]",
        evidence_cell("exact_duplicate")
    )

    # 2. TMK + PDQF Video
    tmk = results["layers"]["tmk_pdqf_video"]
    tmk_val = f"{tmk['tmk_pdqf_similarity']:.2f} (Flip: {tmk['is_mirrored']}, {tmk['avg_hamming_distance']:.1f}b)"
    summary_table.add_row(
        "2. TMK + PDQF Video Kernel",
        tmk_val,
        ">= 0.72",
        "[red]MATCH[/red]" if tmk["matched"] else "[green]CLEARED[/green]",
        evidence_cell("tmk_pdqf_video")
    )

    # 3. Audio Spectral Peaks
    audio = results["layers"]["audio_spectral_peaks"]
    aud_val = f"{audio['similarity']:.2f} ({audio['details']})"
    summary_table.add_row(
        "3. Audio Fingerprint (Peaks)",
        aud_val,
        ">= 0.25",
        "[red]MATCH[/red]" if audio["matched"] else "[green]CLEARED[/green]",
        evidence_cell("audio_spectral_peaks")
    )

    # 4. Semantic Vision
    sem = results["layers"]["semantic_vision"]
    sem_val = f"{sem['semantic_similarity']:.2f}"
    summary_table.add_row(
        "4. Visual Semantic Embeddings",
        sem_val,
        ">= 0.72",
        "[red]MATCH[/red]" if sem["matched"] else "[green]CLEARED[/green]",
        evidence_cell("semantic_vision")
    )

    # 5. ASR Narration Cadence
    asr = results["layers"]["spoken_cadence_asr"]
    asr_val = f"{asr['transcript_cadence_similarity']:.2f}"
    summary_table.add_row(
        "5. Spoken-Word / ASR Cadence",
        asr_val,
        ">= 0.70",
        "[red]MATCH[/red]" if asr["matched"] else "[green]CLEARED[/green]",
        evidence_cell("spoken_cadence_asr")
    )

    # 6. Watermarks
    wm = results["layers"]["visual_presentation"]
    wm_val = wm["watermark_details"]
    summary_table.add_row(
        "6. Watermark / Wordmark",
        wm_val[:26],
        "Corner ROI",
        "[red]FLAGGED[/red]" if wm["has_watermark"] else "[green]CLEARED[/green]",
        evidence_cell("visual_presentation")
    )

    # 7. Aspect Ratio / Padding
    pad = wm["padding_info"]
    pad_val = pad["padding_type"]
    summary_table.add_row(
        "7. Aspect Ratio / Padding",
        pad_val,
        "9:16 Full",
        "[yellow]PENALTY[/yellow]" if pad["has_padding"] else "[green]CLEARED[/green]",
        evidence_cell("aspect_ratio_padding")
    )

    # 8. Metadata / Scraper
    meta = results["layers"]["metadata_provenance"]
    meta_level = meta.get("suspicion_level", "none")
    meta_val = meta["encoder"][:20] if meta_level == "none" else f"Provenance: {meta_level}"
    summary_table.add_row(
        "8. Provenance & Container",
        meta_val,
        "Native Tags",
        "[red]FLAGGED[/red]" if meta_level == "strong" else "[yellow]NOTED[/yellow]" if meta_level == "weak" else "[green]CLEARED[/green]",
        evidence_cell("metadata_provenance")
    )

    console.print(summary_table)

    # Similarity + evidence panel (deliberately not framed as a platform verdict)
    verdict_text = (
        f"[bold {risk_color}]{results['verdict']}[/bold {risk_color}]\n"
        f"Similarity index: [bold {risk_color}]{similarity*100:.1f}%[/bold {risk_color}] "
        f"| Independent signals: [bold]{len(results['flagged_reasons'])}[/bold]\n"
        "[dim]Similarity is weighted overlap with the supplied original, not a probability and "
        "not a prediction of Instagram enforcement.[/dim]\n\n"
    )

    if results["flagged_reasons"]:
        verdict_text += "[bold red]Signals that fired:[/bold red]\n"
        for reason in results["flagged_reasons"]:
            verdict_text += f"  • [red]{reason}[/red]\n"
    else:
        verdict_text += "[bold green]No signal exceeded its threshold.[/bold green]\n"

    console.print(Panel(verdict_text, title="Asset Similarity Assessment", border_style=risk_color))


if __name__ == "__main__":
    main()
