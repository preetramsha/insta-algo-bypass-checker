"""
Tkinter GUI for Instagram Originality & Enforcement Algorithm Checker.
Dedicated Video-to-Video Multi-Layer Inspection Tool.
"""

import sys
import os
import json
import threading
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from checker_engine import run_originality_check


def json_default(value):
    """Serialise numpy scalars (bool_/float32/…) and anything exotic for JSON export."""
    if hasattr(value, "item"):
        return value.item()
    return str(value)


EVIDENCE_LABELS = {
    "match": "MATCH",
    "partial": "PARTIAL",
    "penalty": "PENALTY",
    "coincidence": "NO OVERLAP",
    "clear": "CLEAR",
    "insufficient": "N/A",
}


def evidence_label(grade: str) -> str:
    return EVIDENCE_LABELS.get(grade, grade.upper())


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Instagram Algorithm Bypass Checker (Video Inspector)")
        self.geometry("960x760")
        self.minsize(880, 680)

        # Dark theme palette
        self.bg_color = "#121418"
        self.card_bg = "#1B1F27"
        self.card_border = "#2A313D"
        self.accent_blue = "#2563EB"
        self.accent_hover = "#1D4ED8"
        self.text_main = "#F3F4F6"
        self.text_dim = "#9CA3AF"
        self.danger_color = "#EF4444"
        self.warning_color = "#F59E0B"
        self.success_color = "#10B981"

        self.configure(bg=self.bg_color)
        self.setup_styles()
        self.build_ui()

    def setup_styles(self):
        style = ttk.Style(self)
        style.theme_use("clam")

        style.configure(".", background=self.bg_color, foreground=self.text_main)
        style.configure("TLabel", background=self.bg_color, foreground=self.text_main, font=("Segoe UI", 10))
        style.configure("Sub.TLabel", foreground=self.text_dim, font=("Segoe UI", 9))
        style.configure("Header.TLabel", font=("Segoe UI", 16, "bold"), foreground=self.text_main)

        style.configure(
            "Primary.TButton",
            font=("Segoe UI", 11, "bold"),
            background=self.accent_blue,
            foreground="#FFFFFF",
            padding=8,
            borderwidth=0
        )
        style.map("Primary.TButton", background=[("active", self.accent_hover)])

        style.configure(
            "Secondary.TButton",
            font=("Segoe UI", 9),
            background=self.card_border,
            foreground=self.text_main,
            padding=5,
            borderwidth=0
        )
        style.map("Secondary.TButton", background=[("active", "#3B4554")])

        style.configure(
            "Treeview",
            background=self.card_bg,
            foreground=self.text_main,
            fieldbackground=self.card_bg,
            rowheight=30,
            font=("Segoe UI", 9),
            borderwidth=0
        )
        style.configure(
            "Treeview.Heading",
            background="#252B37",
            foreground="#FFFFFF",
            font=("Segoe UI", 9, "bold"),
            relief="flat",
            padding=6
        )
        style.map("Treeview.Heading", background=[("active", "#2D3442")])

    def build_ui(self):
        container = tk.Frame(self, bg=self.bg_color, padx=22, pady=18)
        container.pack(fill=tk.BOTH, expand=True)

        # Header
        header_frame = tk.Frame(container, bg=self.bg_color)
        header_frame.pack(fill=tk.X, pady=(0, 14))
        
        lbl_title = ttk.Label(header_frame, text="Instagram Originality & Enforcement Video Checker", style="Header.TLabel")
        lbl_title.pack(anchor="w")

        lbl_subtitle = ttk.Label(
            header_frame,
            text="Simulating Meta's Full Detection Stack: TMK+PDQF, Rights Manager Audio, Watermarks, C2PA, ASR Cadence, Aspect Ratio",
            style="Sub.TLabel"
        )
        lbl_subtitle.pack(anchor="w", pady=(2, 0))

        # Input Card
        input_card = tk.LabelFrame(
            container,
            text=" Video Selection ",
            bg=self.card_bg,
            fg="#60A5FA",
            font=("Segoe UI", 10, "bold"),
            relief="groove",
            bd=1,
            padx=16,
            pady=12
        )
        input_card.pack(fill=tk.X, pady=(0, 12))

        # Row 1: Original Video
        row1 = tk.Frame(input_card, bg=self.card_bg)
        row1.pack(fill=tk.X, pady=4)
        tk.Label(row1, text="Original Video:", font=("Segoe UI", 9, "bold"), bg=self.card_bg, fg=self.text_main, width=15, anchor="w").pack(side=tk.LEFT)
        self.entry_orig = tk.Entry(row1, font=("Segoe UI", 9), bg="#0F1115", fg=self.text_main, insertbackground="#FFF", relief="flat", bd=4)
        self.entry_orig.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 8))
        btn_browse_orig = ttk.Button(row1, text="Browse...", style="Secondary.TButton", command=self.browse_original)
        btn_browse_orig.pack(side=tk.RIGHT)

        # Row 2: Candidate Video
        row2 = tk.Frame(input_card, bg=self.card_bg)
        row2.pack(fill=tk.X, pady=(6, 4))
        tk.Label(row2, text="Candidate / Edit:", font=("Segoe UI", 9, "bold"), bg=self.card_bg, fg=self.text_main, width=15, anchor="w").pack(side=tk.LEFT)
        self.entry_cand = tk.Entry(row2, font=("Segoe UI", 9), bg="#0F1115", fg=self.text_main, insertbackground="#FFF", relief="flat", bd=4)
        self.entry_cand.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(4, 8))
        btn_browse_cand = ttk.Button(row2, text="Browse...", style="Secondary.TButton", command=self.browse_candidate)
        btn_browse_cand.pack(side=tk.RIGHT)

        # Action Button & Progress
        action_frame = tk.Frame(container, bg=self.bg_color)
        action_frame.pack(fill=tk.X, pady=(0, 12))

        self.btn_run = ttk.Button(
            action_frame,
            text="▶ Run Multi-Layer Video Bypass Check",
            style="Primary.TButton",
            command=self.start_analysis_thread
        )
        self.btn_run.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 10))
        self.prog_bar = ttk.Progressbar(action_frame, mode="indeterminate", length=160)

        # Result Summary Card
        self.summary_card = tk.Frame(container, bg=self.card_bg, relief="groove", bd=1, padx=16, pady=12)
        self.summary_card.pack(fill=tk.X, pady=(0, 12))

        summary_row = tk.Frame(self.summary_card, bg=self.card_bg)
        summary_row.pack(fill=tk.X)

        summary_text = tk.Frame(summary_row, bg=self.card_bg)
        summary_text.pack(side=tk.LEFT, anchor="w", fill=tk.X, expand=True)

        self.lbl_verdict = tk.Label(
            summary_text,
            text="READY FOR ANALYSIS",
            font=("Segoe UI", 12, "bold"),
            bg=self.card_bg,
            fg=self.text_dim
        )
        self.lbl_verdict.pack(anchor="w")

        self.lbl_risk = tk.Label(
            summary_text,
            text="Select the original video and your candidate video to test if it bypasses Meta's detection filters.",
            font=("Segoe UI", 9),
            bg=self.card_bg,
            fg=self.text_dim
        )
        self.lbl_risk.pack(anchor="w", pady=(2, 0))

        # Copies the full JSON payload of the most recent check (same shape as `--json-out`),
        # plus the on-screen report (verdict, risk summary, table rows, triggers, files).
        self.last_result = None
        self.last_files = None
        self.last_verdict_title = ""
        self.btn_copy_json = ttk.Button(
            summary_row,
            text="⧉ Copy JSON",
            style="Secondary.TButton",
            command=self.copy_json_result,
            state=tk.DISABLED
        )
        self.btn_copy_json.pack(side=tk.RIGHT, anchor="ne", padx=(12, 0))

        # Layers Table
        table_frame = tk.Frame(container, bg=self.bg_color)
        table_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))

        columns = ("layer", "metric", "threshold", "status", "evidence", "copy")
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", selectmode="none")
        self.tree.heading("layer", text="Detection Signal / Layer")
        self.tree.heading("metric", text="Measured Similarity / Evidence")
        self.tree.heading("threshold", text="Meta Threshold")
        self.tree.heading("status", text="Result Status")
        self.tree.heading("evidence", text="Evidence")
        self.tree.heading("copy", text="Copy")

        self.tree.column("layer", width=235, minwidth=180, anchor="w", stretch=False)
        self.tree.column("metric", width=280, minwidth=160, anchor="w", stretch=True)
        self.tree.column("threshold", width=108, minwidth=90, anchor="center", stretch=False)
        self.tree.column("status", width=112, minwidth=96, anchor="center", stretch=False)
        self.tree.column("evidence", width=94, minwidth=80, anchor="center", stretch=False)
        self.tree.column("copy", width=46, minwidth=40, anchor="center", stretch=False)

        # Row text colour follows the result status: flagged = red, cleared = green.
        self.tree.tag_configure("flag", foreground=self.danger_color)
        self.tree.tag_configure("clear", foreground=self.success_color)
        self.tree.tag_configure("warn", foreground=self.warning_color)

        self.tree.bind("<Button-1>", self.on_tree_click)
        self.tree.bind("<Motion>", self.on_tree_motion)
        self.tree.bind("<Leave>", lambda _e: self.tree.configure(cursor=""))

        self.tree.pack(fill=tk.BOTH, expand=True)

        # Triggers / Policy Log Box
        self.log_box = tk.Text(
            container,
            height=4,
            bg="#0F1115",
            fg=self.text_main,
            font=("Consolas", 9),
            relief="flat",
            padx=10,
            pady=8
        )
        self.log_box.pack(fill=tk.X)
        self.log_box.insert(tk.END, "Engine ready. Choose two videos to compare.")
        self.log_box.configure(state=tk.DISABLED)

    def on_tree_motion(self, event):
        over_copy = self.tree.identify_column(event.x) == "#6" and self.tree.identify_row(event.y)
        self.tree.configure(cursor="hand2" if over_copy else "")

    def on_tree_click(self, event):
        if self.tree.identify_column(event.x) != "#6":
            return
        item = self.tree.identify_row(event.y)
        if item:
            self.copy_tree_row(item)

    def copy_tree_row(self, item):
        values = list(self.tree.item(item, "values"))
        if len(values) < 5:
            return
        layer, metric, threshold, status, evidence = values[:5]
        self.clipboard_clear()
        self.clipboard_append(
            f"{layer} | {metric} | Threshold: {threshold} | {status} | Evidence: {evidence}"
        )
        self.update_idletasks()
        self.tree.item(item, values=values[:5] + ["✓"])
        self.after(1100, lambda: self.tree.exists(item) and self.tree.item(item, values=values))

    def get_table_rows(self):
        """Return the visible detection matrix as plain records (copy-marker column excluded)."""
        rows = []
        for item in self.tree.get_children():
            values = list(self.tree.item(item, "values"))
            if len(values) < 5:
                continue
            rows.append({
                "layer": values[0],
                "metric": values[1],
                "threshold": values[2],
                "status": values[3],
                "evidence": values[4],
            })
        return rows

    def copy_json_result(self):
        if self.last_result is None:
            return
        # Ship the raw engine payload plus everything shown on screen: verdict, similarity
        # summary, detection matrix rows, triggers, and the compared file paths.
        payload = dict(self.last_result)
        payload["gui_report"] = {
            "verdict": self.last_verdict_title or self.last_result.get("verdict", ""),
            "verdict_code": self.last_result.get("verdict_code", ""),
            "risk_summary": self.lbl_risk.cget("text"),
            "similarity_index_percent": round(self.last_result.get("similarity_index", 0.0) * 100, 1),
            "overall_detection_risk_percent": round(self.last_result.get("similarity_index", 0.0) * 100, 1),
            "independent_signals": len(self.last_result.get("flagged_reasons", [])),
            "platform_action_predicted": False,
            "active_triggers": list(self.last_result.get("flagged_reasons", [])),
            "detection_matrix": self.get_table_rows(),
            "source_files": {
                "original": self.last_files[0] if self.last_files else "",
                "candidate": self.last_files[1] if self.last_files else "",
            },
        }
        text = json.dumps(payload, indent=2, default=json_default)
        self.clipboard_clear()
        self.clipboard_append(text)
        self.update_idletasks()
        self.btn_copy_json.configure(text="✓ Copied Report")
        self.after(1500, lambda: self.btn_copy_json.winfo_exists() and self.btn_copy_json.configure(text="⧉ Copy JSON"))

    def browse_original(self):
        f = filedialog.askopenfilename(
            title="Select Original Video",
            filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv *.webm"), ("All files", "*.*")]
        )
        if f:
            self.entry_orig.delete(0, tk.END)
            self.entry_orig.insert(0, f)

    def browse_candidate(self):
        f = filedialog.askopenfilename(
            title="Select Candidate / Edited Video",
            filetypes=[("Video files", "*.mp4 *.mov *.avi *.mkv *.webm"), ("All files", "*.*")]
        )
        if f:
            self.entry_cand.delete(0, tk.END)
            self.entry_cand.insert(0, f)

    def log(self, text: str):
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.delete("1.0", tk.END)
        self.log_box.insert(tk.END, text)
        self.log_box.configure(state=tk.DISABLED)

    def start_analysis_thread(self):
        v1 = self.entry_orig.get().strip()
        v2 = self.entry_cand.get().strip()

        if not v1 or not os.path.exists(v1):
            messagebox.showerror("Error", "Please select a valid Original Video file.")
            return
        if not v2 or not os.path.exists(v2):
            messagebox.showerror("Error", "Please select a valid Candidate Video file.")
            return

        self.btn_run.configure(state=tk.DISABLED)
        self.prog_bar.pack(side=tk.RIGHT, padx=(4, 0))
        self.prog_bar.start(10)
        self.last_result = None
        self.last_files = (v1, v2)
        self.btn_copy_json.configure(state=tk.DISABLED)
        self.lbl_verdict.configure(text="ANALYZING VIDEOS ACROSS ALL DETECTION LAYERS...", fg="#60A5FA")
        self.lbl_risk.configure(text="Evaluating TMK+PDQF, audio spectral peaks, watermark invariance, and ASR cadence...")
        self.log("Running video probes and perceptual matching pipelines...")

        thread = threading.Thread(target=self._run_worker, args=(v1, v2), daemon=True)
        thread.start()

    def _run_worker(self, v1: str, v2: str):
        try:
            res = run_originality_check(v1, v2)
            self.after(0, self._render_results, res)
        except Exception as e:
            self.after(0, self._handle_error, str(e))

    def _handle_error(self, err_msg: str):
        self.prog_bar.stop()
        self.prog_bar.pack_forget()
        self.btn_run.configure(state=tk.NORMAL)
        self.lbl_verdict.configure(text="ANALYSIS FAILED", fg=self.danger_color)
        self.lbl_risk.configure(text=f"Error: {err_msg}")
        self.log(f"Error: {err_msg}")

    def _render_results(self, res: dict):
        self.prog_bar.stop()
        self.prog_bar.pack_forget()
        self.btn_run.configure(state=tk.NORMAL)
        self.last_result = res
        self.btn_copy_json.configure(state=tk.NORMAL, text="⧉ Copy JSON")

        # Clear table
        for item in self.tree.get_children():
            self.tree.delete(item)

        # 1. Exact MD5
        m_exact = res["layers"]["exact_duplicate"]["matched"]
        self.tree.insert("", tk.END, values=(
            "1. Exact Duplicate (MD5)",
            "Identical" if m_exact else "Different",
            "N/A",
            "MATCHED (Flag)" if m_exact else "CLEARED",
            evidence_label(res["evidence"]["exact_duplicate"]["grade"]),
            "⧉"
        ), tags=("flag" if m_exact else "clear",))

        # 2. TMK + PDQF
        tmk = res["layers"]["tmk_pdqf_video"]
        tmk_val = f"{tmk['tmk_pdqf_similarity']:.2f} (Flip: {tmk['is_mirrored']}, {tmk['avg_hamming_distance']:.1f}b)"
        self.tree.insert("", tk.END, values=(
            "2. TMK + PDQF Video Kernel",
            tmk_val,
            ">= 0.72",
            "MATCHED" if tmk["matched"] else "CLEARED",
            evidence_label(res["evidence"]["tmk_pdqf_video"]["grade"]),
            "⧉"
        ), tags=("flag" if tmk["matched"] else "clear",))

        # 3. Audio Spectral Peaks
        aud = res["layers"]["audio_spectral_peaks"]
        aud_val = f"{aud['similarity']:.2f} ({aud['details']})"
        self.tree.insert("", tk.END, values=(
            "3. Audio Fingerprint (Peaks)",
            aud_val,
            ">= 0.25 (15)",
            "MATCHED" if aud["matched"] else "CLEARED",
            evidence_label(res["evidence"]["audio_spectral_peaks"]["grade"]),
            "⧉"
        ), tags=("flag" if aud["matched"] else "clear",))

        # 4. Visual Semantics
        sem = res["layers"]["semantic_vision"]
        sem_val = f"{sem['semantic_similarity']:.2f}"
        self.tree.insert("", tk.END, values=(
            "4. Visual Semantic Embeddings",
            sem_val,
            ">= 0.72",
            "MATCHED" if sem["matched"] else "CLEARED",
            evidence_label(res["evidence"]["semantic_vision"]["grade"]),
            "⧉"
        ), tags=("flag" if sem["matched"] else "clear",))

        # 5. ASR Narration Cadence
        asr = res["layers"]["spoken_cadence_asr"]
        asr_val = f"{asr['transcript_cadence_similarity']:.2f}"
        self.tree.insert("", tk.END, values=(
            "5. Spoken-Word / ASR Cadence",
            asr_val,
            ">= 0.70",
            "MATCHED" if asr["matched"] else "CLEARED",
            evidence_label(res["evidence"]["spoken_cadence_asr"]["grade"]),
            "⧉"
        ), tags=("flag" if asr["matched"] else "clear",))

        # 6. Watermarks
        wm = res["layers"]["visual_presentation"]
        self.tree.insert("", tk.END, values=(
            "6. Third-Party Watermarks",
            wm["watermark_details"],
            "Corner ROI",
            "FLAGGED" if wm["has_watermark"] else "CLEARED",
            evidence_label(res["evidence"]["visual_presentation"]["grade"]),
            "⧉"
        ), tags=("flag" if wm["has_watermark"] else "clear",))

        # 7. Aspect Ratio & Padding
        pad = wm["padding_info"]
        self.tree.insert("", tk.END, values=(
            "7. Aspect Ratio & Padding",
            pad["details"],
            "9:16 Full",
            "PENALTY" if pad["has_padding"] else "CLEARED",
            evidence_label(res["evidence"]["aspect_ratio_padding"]["grade"]),
            "⧉"
        ), tags=("warn" if pad["has_padding"] else "clear",))

        # 8. Provenance / Container
        meta = res["layers"]["metadata_provenance"]
        meta_level = meta.get("suspicion_level", "none")
        if meta_level == "strong":
            meta_status, meta_tag = "Scraper Tag Detected", "flag"
        elif meta_level == "weak":
            meta_status, meta_tag = "No Device Provenance", "warn"
        else:
            meta_status, meta_tag = f"Encoder: {meta['encoder'][:20]}", "clear"
        self.tree.insert("", tk.END, values=(
            "8. Provenance & Container",
            meta_status,
            "Native Tags",
            {"strong": "FLAGGED", "weak": "NOTED", "none": "CLEARED"}[meta_level],
            evidence_label(res["evidence"]["metadata_provenance"]["grade"]),
            "⧉"
        ), tags=(meta_tag,))

        # Header summary: evidence overlap, not a platform prediction
        similarity = res["similarity_index"]
        verdict_code = res["verdict_code"]
        v_color = {
            "strong_overlap": self.danger_color,
            "mixed": self.warning_color,
        }.get(verdict_code, self.success_color)
        v_title = res["verdict"]
        self.last_verdict_title = v_title

        self.lbl_verdict.configure(text=v_title, fg=v_color)
        self.lbl_risk.configure(
            text=f"Similarity index: {similarity * 100:.1f}% (not a probability)  |  "
                 f"Independent signals: {len(res['flagged_reasons'])}"
        )

        # Triggers text
        if res["flagged_reasons"]:
            log_text = "Signals that fired:\n" + "\n".join([f"  • {r}" for r in res["flagged_reasons"]])
        else:
            log_text = "No signal exceeded its threshold against the supplied original."
        self.log(log_text)


if __name__ == "__main__":
    app = App()
    app.mainloop()
