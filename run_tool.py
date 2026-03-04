#!/usr/bin/env python3
# ===========================================================
# 🧬 Tissue-Aware RNA-seq Normalization Tool — CLI Entry Point
# ===========================================================
#
# USAGE:
#   python run_tool.py --input data.csv --output results/
#   python run_tool.py --input data.csv --output results/ --confidence 0.90
#   python run_tool.py --input https://server.edu/expr.parquet --output results/
#
# INPUT:
#   CSV / TSV / CSV.GZ / Parquet / HDF5
#   Rows = genes (Ensembl IDs), Columns = samples, Values = TPM/FPKM/counts
#
# OUTPUT (in --output directory):
#   normalized_expression.csv   — QSmooth-normalized matrix
#   tissue_predictions.csv      — Per-sample tissue + confidence
#   qc_metrics.json             — Quality control statistics
#   density_plot.png            — Before vs after normalization
#   pca_plot.png                — PCA colored by tissue
#   run_log.txt                 — Timestamped execution log
#   results.zip                 — All outputs bundled
# ===========================================================

import argparse
import sys
import os
import json
import time
import logging
from pathlib import Path
from datetime import datetime

# ── Ensure project root is on sys.path ────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

# ── Internal imports ──────────────────────────────────────
from inference import TissueAwareInference


# ===========================================================
# 🎨  CLI Banner
# ===========================================================
BANNER = r"""
╔══════════════════════════════════════════════════════════════╗
║  🧬  Tissue-Aware RNA-seq Normalization Tool                ║
║  ─────────────────────────────────────────────────────────   ║
║  Predict tissue identity  ·  QSmooth normalization          ║
║  Biological validation    ·  Publication-ready outputs      ║
╚══════════════════════════════════════════════════════════════╝
"""


# ===========================================================
# 📋  Argument Parser
# ===========================================================
def build_parser():
    parser = argparse.ArgumentParser(
        prog="run_tool",
        description="Tissue-Aware RNA-seq Normalization Tool — "
                    "Predicts tissue identity from expression data and "
                    "applies QSmooth normalization with biological validation.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
EXAMPLES
  Basic run:
    python run_tool.py --input my_data.csv --output results/

  With custom confidence threshold:
    python run_tool.py --input my_data.csv --output results/ --confidence 0.90

  From URL:
    python run_tool.py --input https://server.edu/expr.parquet --output results/

  Skip QSmooth (prediction only):
    python run_tool.py --input my_data.csv --output results/ --skip-qsmooth

  Verbose mode:
    python run_tool.py --input my_data.csv --output results/ -v
        """
    )

    # ── Required ──────────────────────────────────────────
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Path or URL to RNA-seq expression matrix. "
             "Formats: CSV, TSV, CSV.GZ, Parquet, HDF5. "
             "Rows = genes (Ensembl IDs), Columns = samples."
    )

    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Output directory for results. Created if it doesn't exist."
    )

    # ── Optional ──────────────────────────────────────────
    parser.add_argument(
        "--confidence", "-c",
        type=float,
        default=0.95,
        help="Confidence threshold for tissue grouping (default: 0.95). "
             "Samples below this are marked UNCERTAIN."
    )

    parser.add_argument(
        "--skip-qsmooth",
        action="store_true",
        default=False,
        help="Skip QSmooth normalization (useful for prediction-only mode "
             "or when R/qsmooth is not installed)."
    )

    parser.add_argument(
        "--skip-plots",
        action="store_true",
        default=False,
        help="Skip generating plots (faster, no matplotlib dependency)."
    )

    parser.add_argument(
        "--zip",
        action="store_true",
        default=False,
        help="Bundle all outputs into a single ZIP file."
    )

    parser.add_argument(
        "-v", "--verbose",
        action="store_true",
        default=False,
        help="Enable verbose / debug logging."
    )

    return parser


# ===========================================================
# 📊  Progress Reporter (CLI)
# ===========================================================
class CLIProgressReporter:
    """Pretty progress output for the terminal."""

    STAGES = {
        0.05: ("📂", "Loading expression matrix"),
        0.15: ("🔍", "Detecting normalization type"),
        0.25: ("🔄", "Applying transformation (log/scale)"),
        0.35: ("📐", "Scaling expression values"),
        0.50: ("🧠", "Predicting tissue identity"),
        0.65: ("🔗", "Building QSmooth tissue groups"),
        0.80: ("⚙️ ", "Running QSmooth normalization (R engine)"),
        0.90: ("📊", "Computing QC metrics"),
        1.00: ("✅", "Pipeline completed"),
    }

    def __init__(self):
        self.start_time = time.time()

    def __call__(self, progress: float, message: str):
        elapsed = time.time() - self.start_time
        bar_len = 30
        filled = int(bar_len * progress)
        bar = "█" * filled + "░" * (bar_len - filled)
        pct = int(progress * 100)

        icon = "🔄"
        for threshold, (stage_icon, _) in self.STAGES.items():
            if abs(progress - threshold) < 0.01:
                icon = stage_icon
                break

        print(
            f"\r  {icon} [{bar}] {pct:3d}%  {message:<45s}  ({elapsed:.1f}s)",
            end="", flush=True
        )

        if progress >= 1.0:
            print()  # newline at completion


# ===========================================================
# 💾  Output Writer
# ===========================================================
def save_outputs(result, output_dir, skip_plots=False, create_zip=False):
    """Save all pipeline outputs to the output directory."""

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    saved_files = []

    # ── 1. Normalized expression ──────────────────────────
    norm_path = out / "normalized_expression.csv"
    result["normalized"].to_csv(norm_path)
    saved_files.append(norm_path)
    print(f"  💾  Normalized matrix   → {norm_path}")

    # ── 2. Tissue predictions ─────────────────────────────
    pred_path = out / "tissue_predictions.csv"
    result["predictions"].to_csv(pred_path)
    saved_files.append(pred_path)
    print(f"  💾  Tissue predictions  → {pred_path}")

    # ── 3. QC metrics ─────────────────────────────────────
    qc_path = out / "qc_metrics.json"
    with open(qc_path, "w") as f:
        json.dump(result["qc"], f, indent=2)
    saved_files.append(qc_path)
    print(f"  💾  QC metrics          → {qc_path}")

    # ── 4. Plots ──────────────────────────────────────────
    if not skip_plots:
        try:
            import matplotlib
            matplotlib.use("Agg")  # non-interactive backend
            import matplotlib.pyplot as plt
            from utils.qc import plot_density, compute_pca

            # Density plot
            density_path = out / "density_plot.png"
            fig = plot_density(result["raw"], result["normalized"])
            fig.savefig(density_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            saved_files.append(density_path)
            print(f"  📊  Density plot        → {density_path}")

            # PCA plot
            pca_path = out / "pca_plot.png"
            pca_df = compute_pca(result["normalized"])
            pca_df["tissue"] = result["predictions"]["tissue"]

            fig, ax = plt.subplots(figsize=(8, 6))
            for tissue in pca_df["tissue"].unique():
                sub = pca_df[pca_df["tissue"] == tissue]
                ax.scatter(sub["PC1"], sub["PC2"], label=tissue, alpha=0.7, s=40)
            ax.set_xlabel("PC1", fontsize=12)
            ax.set_ylabel("PC2", fontsize=12)
            ax.set_title("PCA — Tissue-Aware Normalized Expression", fontsize=14)
            ax.legend(fontsize=8, loc="best")
            ax.grid(True, alpha=0.3)
            fig.savefig(pca_path, dpi=150, bbox_inches="tight")
            plt.close(fig)
            saved_files.append(pca_path)
            print(f"  📊  PCA plot            → {pca_path}")

        except ImportError:
            print("  ⚠️   matplotlib not available — skipping plots")

    # ── 5. Run log ────────────────────────────────────────
    log_path = out / "run_log.txt"
    with open(log_path, "w") as f:
        f.write(f"Tissue-Aware RNA-seq Normalization Tool\n")
        f.write(f"{'=' * 50}\n")
        f.write(f"Timestamp     : {datetime.now().isoformat()}\n")
        f.write(f"Samples       : {result['normalized'].shape[0]}\n")
        f.write(f"Genes         : {result['normalized'].shape[1]}\n")
        f.write(f"Tissues found : {result['predictions']['tissue'].nunique()}\n")
        f.write(f"Tissue list   : {', '.join(result['predictions']['tissue'].unique())}\n")
        f.write(f"\nQC Metrics:\n")
        for k, v in result["qc"].items():
            f.write(f"  {k}: {v}\n")
    saved_files.append(log_path)
    print(f"  📝  Run log             → {log_path}")

    # ── 6. ZIP bundle ─────────────────────────────────────
    if create_zip:
        import zipfile
        zip_path = out / "results.zip"
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            for fpath in saved_files:
                zf.write(fpath, fpath.name)
        print(f"  📦  ZIP archive         → {zip_path}")

    return saved_files


# ===========================================================
# 🧬  Print Results Summary
# ===========================================================
def print_summary(result):
    """Print a human-readable summary of the pipeline results."""

    preds = result["predictions"]
    qc = result["qc"]

    print()
    print("  ╔══════════════════════════════════════════════╗")
    print("  ║           📊  RESULTS SUMMARY               ║")
    print("  ╠══════════════════════════════════════════════╣")
    print(f"  ║  Samples processed      : {qc['n_samples']:<18}║")
    print(f"  ║  Genes retained         : {qc['n_genes']:<18}║")
    print(f"  ║  Tissues detected       : {preds['tissue'].nunique():<18}║")
    print(f"  ║  Mean confidence        : {preds['confidence'].mean():<18.4f}║")
    print(f"  ║  Raw mean expression    : {qc['raw_mean_expression']:<18.4f}║")
    print(f"  ║  Norm mean expression   : {qc['norm_mean_expression']:<18.4f}║")
    print(f"  ║  Raw gene variance      : {qc['mean_raw_gene_variance']:<18.4f}║")
    print(f"  ║  Norm gene variance     : {qc['mean_norm_gene_variance']:<18.4f}║")
    print("  ╚══════════════════════════════════════════════╝")
    print()

    # Tissue breakdown
    tissue_counts = preds["tissue"].value_counts()
    print("  🧬 Tissue Breakdown:")
    print("  " + "─" * 40)
    for tissue, count in tissue_counts.items():
        mean_conf = preds[preds["tissue"] == tissue]["confidence"].mean()
        bar = "▓" * min(int(count / len(preds) * 30), 30)
        print(f"    {tissue:<20s}  {count:>4d} samples  "
              f"(conf: {mean_conf:.3f})  {bar}")
    print()


# ===========================================================
# 🚀  MAIN
# ===========================================================
def main():
    parser = build_parser()
    args = parser.parse_args()

    # ── Setup logging ─────────────────────────────────────
    log_level = logging.DEBUG if args.verbose else logging.WARNING
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )

    # ── Banner ────────────────────────────────────────────
    print(BANNER)

    # ── Validate input ────────────────────────────────────
    input_source = args.input
    if not input_source.startswith("http"):
        input_path = Path(input_source)
        if not input_path.exists():
            print(f"  ❌  Input file not found: {input_path}")
            sys.exit(1)
        print(f"  📂  Input file  : {input_path.resolve()}")
        print(f"  📂  File size   : {input_path.stat().st_size / 1024:.1f} KB")
    else:
        print(f"  🌐  Input URL   : {input_source}")

    print(f"  📁  Output dir  : {Path(args.output).resolve()}")
    print(f"  🎯  Confidence  : {args.confidence}")
    print(f"  ⚙️   QSmooth    : {'SKIP' if args.skip_qsmooth else 'ENABLED'}")
    print(f"  📊  Plots       : {'SKIP' if args.skip_plots else 'ENABLED'}")
    print()

    # ── Run inference ─────────────────────────────────────
    engine = TissueAwareInference(
        confidence_threshold=args.confidence,
        skip_qsmooth=args.skip_qsmooth
    )

    reporter = CLIProgressReporter()

    print("  🔬 Running pipeline...\n")
    start = time.time()

    try:
        result = engine.run(input_source, progress_callback=reporter)
    except Exception as e:
        print(f"\n\n  ❌  Pipeline failed: {e}")
        if args.verbose:
            import traceback
            traceback.print_exc()
        sys.exit(1)

    elapsed = time.time() - start
    print(f"\n  ⏱️  Total time: {elapsed:.1f} seconds\n")

    # ── Summary ───────────────────────────────────────────
    print_summary(result)

    # ── Save outputs ──────────────────────────────────────
    print("  💾 Saving outputs...\n")
    save_outputs(
        result,
        output_dir=args.output,
        skip_plots=args.skip_plots,
        create_zip=args.zip
    )

    # ── Done ──────────────────────────────────────────────
    print()
    print("  ╔══════════════════════════════════════════════╗")
    print("  ║   ✅  ALL DONE — Results saved successfully  ║")
    print("  ╚══════════════════════════════════════════════╝")
    print()


if __name__ == "__main__":
    main()
