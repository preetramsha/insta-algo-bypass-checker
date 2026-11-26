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
    risk_score = results["risk_score"]
    risk_color = "red" if risk_score >= 0.65 else "yellow" if risk_score >= 0.35 else "green"

    summary_table = Table(title="8-Layer Detection Matrix", show_header=True, header_style="bold magenta")
    summary_table.add_column("Layer / Signal", style="cyan", width=30)
    summary_table.add_column("Similarity / Metric", justify="center", width=26)
    summary_table.add_column("Threshold", justify="center", width=12)
    summary_table.add_column("Result", justify="center", width=14)

    # 1. Exact MD5
    m_exact = results["layers"]["exact_duplicate"]["matched"]
    summary_table.add_row(
        "1. Exact Duplicate (MD5)",
        "Identical" if m_exact else "Different",
        "N/A",
        "[red]MATCHED[/red]" if m_exact else "[green]CLEARED[/green]"
    )

    # 2. TMK + PDQF Video
    tmk = results["layers"]["tmk_pdqf_video"]
    tmk_val = f"{tmk['tmk_pdqf_similarity']:.2f} (Flip: {tmk['is_mirrored']}, {tmk['avg_hamming_distance']:.1f}b)"
    summary_table.add_row(
        "2. TMK + PDQF Video Kernel",
        tmk_val,
        ">= 0.72",
        "[red]FLAGGED[/red]" if tmk["matched"] else "[green]CLEARED[/green]"
    )

    # 3. Audio Spectral Peaks
    audio = results["layers"]["audio_spectral_peaks"]
    aud_val = f"{audio['similarity']:.2f} ({audio['details']})"
    summary_table.add_row(
        "3. Audio Fingerprint (Peaks)",
        aud_val,
        ">= 0.25",
        "[red]FLAGGED[/red]" if audio["matched"] else "[green]CLEARED[/green]"
    )

    # 4. Semantic Vision
    sem = results["layers"]["semantic_vision"]
    sem_val = f"{sem['semantic_similarity']:.2f}"
    summary_table.add_row(
        "4. Visual Semantic Embeddings",
        sem_val,
        ">= 0.72",
        "[red]FLAGGED[/red]" if sem["matched"] else "[green]CLEARED[/green]"
    )

    # 5. ASR Narration Cadence
    asr = results["layers"]["spoken_cadence_asr"]
    asr_val = f"{asr['transcript_cadence_similarity']:.2f}"
    summary_table.add_row(
        "5. Spoken-Word / ASR Cadence",
        asr_val,
        ">= 0.70",
        "[red]FLAGGED[/red]" if asr["matched"] else "[green]CLEARED[/green]"
    )

    # 6. Watermarks
    wm = results["layers"]["visual_presentation"]
    wm_val = wm["watermark_details"]
    summary_table.add_row(
        "6. Watermark / Wordmark",
        wm_val[:26],
        "Corner ROI",
        "[red]FLAGGED[/red]" if wm["has_watermark"] else "[green]CLEARED[/green]"
    )

    # 7. Aspect Ratio / Padding
    pad = wm["padding_info"]
    pad_val = pad["padding_type"]
    summary_table.add_row(
        "7. Aspect Ratio / Padding",
        pad_val,
        "9:16 Full",
        "[red]PENALTY[/red]" if pad["has_padding"] else "[green]CLEARED[/green]"
    )

    # 8. Metadata / Scraper
    meta = results["layers"]["metadata_provenance"]
    meta_val = meta["encoder"][:20] if not meta["is_suspicious_origin"] else "Scraper/Lavf Tag"
    summary_table.add_row(
        "8. Provenance & Container",
        meta_val,
        "Native Tags",
        "[red]FLAGGED[/red]" if meta["is_suspicious_origin"] else "[green]CLEARED[/green]"
    )

    console.print(summary_table)

    # Policy Assessment Panel
    verdict_text = (
        f"[bold {risk_color}]VERDICT: {results['verdict']}[/bold {risk_color}]\n"
        f"Overall Detection Risk Index: [bold {risk_color}]{risk_score*100:.1f}%[/bold {risk_color}]\n\n"
    )

    if results["flagged_reasons"]:
        verdict_text += "[bold red]Active Enforcement Triggers:[/bold red]\n"
        for reason in results["flagged_reasons"]:
            verdict_text += f"  • [red]{reason}[/red]\n"
    else:
        verdict_text += "[bold green]No algorithmic triggers fired. Candidate qualifies as a transformative edit.[/bold green]\n"

    console.print(Panel(verdict_text, title="Meta Algorithm Enforcement Assessment", border_style=risk_color))


if __name__ == "__main__":
    main()
