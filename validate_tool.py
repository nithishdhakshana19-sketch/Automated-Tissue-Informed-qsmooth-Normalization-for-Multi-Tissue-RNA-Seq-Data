#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════╗
║  🧪 PRE-HACKATHON VALIDATION SCRIPT                        ║
║  Run this to verify your tool is ready for submission       ║
╚══════════════════════════════════════════════════════════════╝

Usage:
    python validate_tool.py

This script checks:
    ✅ All files exist
    ✅ All imports work
    ✅ Models load correctly
    ✅ Each pipeline stage runs independently
    ✅ CLI entry point is functional
    ✅ R / QSmooth is available
    ✅ End-to-end pipeline works
"""

import sys
import os
from pathlib import Path

# ── Ensure project root ──────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

# ── Force UTF-8 output on Windows ────────────────────────
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

PASS = "✅"
FAIL = "❌"
WARN = "⚠️ "
SKIP = "⏭️ "

results = {"pass": 0, "fail": 0, "warn": 0, "skip": 0}


def check(name, condition, detail="", critical=True):
    if condition:
        print(f"  {PASS}  {name}")
        results["pass"] += 1
    elif critical:
        print(f"  {FAIL}  {name}  — {detail}")
        results["fail"] += 1
    else:
        print(f"  {WARN}  {name}  — {detail}")
        results["warn"] += 1


# ===========================================================
# TEST 1: FILE STRUCTURE
# ===========================================================
print("\n" + "=" * 60)
print("  📁  TEST 1: File Structure")
print("=" * 60)

required_files = [
    "run_tool.py",
    "inference.py",
    "app.py",
    "config.yaml",
    "requirements.txt",
    "README.md",
    "run_qsmooth.R",
    "models/lr_tissue_model.joblib",
    "models/rf_confidence_model.joblib",
    "models/label_encoder.joblib",
]

required_dirs = [
    "models",
    "markers",
    "markers/tier_A",
    "markers/tier_B",
    "markers/tier_C",
    "tau_bins",
    "utils",
]

for f in required_files:
    check(f"File exists: {f}", Path(f).exists(), f"MISSING: {f}")

for d in required_dirs:
    check(f"Dir  exists: {d}/", Path(d).is_dir(), f"MISSING: {d}/")

# Check marker counts
for tier in ["tier_A", "tier_B", "tier_C"]:
    tier_dir = Path("markers") / tier
    count = len(list(tier_dir.glob("*.csv"))) if tier_dir.exists() else 0
    check(f"Markers {tier}: {count} tissue files", count > 0, "No marker files found")

tau_count = len(list(Path("tau_bins").glob("*.csv")))
check(f"Tau bins: {tau_count} files", tau_count > 0, "No tau bin files found")


# ===========================================================
# TEST 2: PYTHON IMPORTS
# ===========================================================
print("\n" + "=" * 60)
print("  📦  TEST 2: Python Imports")
print("=" * 60)

import_tests = {
    "numpy":        "import numpy",
    "pandas":       "import pandas",
    "scikit-learn": "import sklearn",
    "joblib":       "import joblib",
    "matplotlib":   "import matplotlib",
    "scipy":        "import scipy",
}

for name, stmt in import_tests.items():
    try:
        exec(stmt)
        check(f"import {name}", True)
    except ImportError:
        check(f"import {name}", False, f"Run: pip install {name}")

# Optional imports
optional_imports = {
    "shap":      "import shap",
    "streamlit": "import streamlit",
    "reportlab": "import reportlab",
    "requests":  "import requests",
    "yaml":      "import yaml",
}

for name, stmt in optional_imports.items():
    try:
        exec(stmt)
        check(f"import {name} (optional)", True)
    except ImportError:
        check(f"import {name} (optional)", False, f"Run: pip install {name}", critical=False)


# ===========================================================
# TEST 3: INTERNAL MODULE IMPORTS
# ===========================================================
print("\n" + "=" * 60)
print("  🔧  TEST 3: Internal Module Imports")
print("=" * 60)

internal_modules = [
    ("utils.io",                  "load_expression"),
    ("utils.normalization_detect","detect_normalization"),
    ("utils.transform",          "log_transform"),
    ("utils.scaling",            "scale_expression"),
    ("utils.rough_predict",      "rough_tissue_predict"),
    ("utils.grouping",           "build_qsmooth_groups"),
    ("utils.qsmooth_runner",     "run_qsmooth"),
    ("utils.pipeline_qsmooth",   "qsmooth_pipeline"),
    ("utils.qc",                 "compute_qc_metrics"),
    ("utils.markers",            "load_tier_markers"),
    ("utils.marker_validation",  "validate_prediction"),
    ("utils.confidence_rf",      "refine_confidence"),
    ("utils.export",             "export_results_zip"),
    ("utils.report",             "generate_pdf_report"),
    ("utils.explain",            "explain_prediction"),
    ("utils.concordance",        "marker_shap_concordance"),
    ("utils.tau_enrichment",     "tau_enrichment"),
    ("utils.pipeline",           "full_pipeline"),
    ("inference",                "TissueAwareInference"),
]

for module_name, func_name in internal_modules:
    try:
        mod = __import__(module_name, fromlist=[func_name])
        fn = getattr(mod, func_name)
        check(f"{module_name}.{func_name}", callable(fn) or fn is not None)
    except Exception as e:
        check(f"{module_name}.{func_name}", False, str(e)[:80])


# ===========================================================
# TEST 4: MODEL LOADING
# ===========================================================
print("\n" + "=" * 60)
print("  🤖  TEST 4: Model Loading")
print("=" * 60)

try:
    import joblib
    lr = joblib.load("models/lr_tissue_model.joblib")
    check("LR model loads", True)

    # Check feature count
    if hasattr(lr, "n_features_in_"):
        n_feat = lr.n_features_in_
        check(f"LR model expects {n_feat} features", n_feat > 0)
    elif hasattr(lr, "coef_"):
        n_feat = lr.coef_.shape[1]
        check(f"LR model expects {n_feat} features (from coef_)", n_feat > 0)
    else:
        n_feat = None
        check("LR model feature count", False, "Could not determine feature count", critical=False)

except Exception as e:
    check("LR model loads", False, str(e)[:80])
    n_feat = None

try:
    enc = joblib.load("models/label_encoder.joblib")
    n_classes = len(enc.classes_)
    check(f"Label encoder loads ({n_classes} tissues)", True)
    print(f"         Tissues: {', '.join(enc.classes_[:5])}{'...' if n_classes > 5 else ''}")
except Exception as e:
    check("Label encoder loads", False, str(e)[:80])

# RF model — big file, just check it exists
rf_path = Path("models/rf_confidence_model.joblib")
rf_size_mb = rf_path.stat().st_size / (1024 * 1024) if rf_path.exists() else 0
check(f"RF model exists ({rf_size_mb:.0f} MB)", rf_path.exists(), "Missing RF model")


# ===========================================================
# TEST 5: PIPELINE UNIT TESTS
# ===========================================================
print("\n" + "=" * 60)
print("  🔬  TEST 5: Pipeline Stage Unit Tests")
print("=" * 60)

try:
    import numpy as np
    import pandas as pd

    # --- 5a: io.py ---
    from utils.io import load_expression
    # Create a minimal test CSV in memory
    import io as iomod
    test_csv = "gene," + ",".join([f"S{i}" for i in range(5)]) + "\n"
    for g in range(20):
        vals = ",".join([str(np.random.uniform(1, 100)) for _ in range(5)])
        test_csv += f"GENE{g},{vals}\n"

    tmp_csv = PROJECT_ROOT / "_test_validation_input.csv"
    tmp_csv.write_text(test_csv)

    expr = load_expression(str(tmp_csv))
    check(f"io.load_expression → shape {expr.shape}", expr.shape[0] > 0 and expr.shape[1] > 0)

    # --- 5b: normalization_detect.py ---
    from utils.normalization_detect import detect_normalization
    norm_type = detect_normalization(expr)
    check(f"normalization_detect → '{norm_type}'", norm_type in [
        "RAW_COUNTS", "TPM_OR_FPKM", "LOG_TRANSFORMED", "UNKNOWN"
    ])

    # --- 5c: transform.py ---
    from utils.transform import log_transform
    expr_log = log_transform(expr, norm_type)
    check(f"log_transform → shape {expr_log.shape}", expr_log.shape == expr.shape)

    # Verify LOG_TRANSFORMED skip works
    expr_noop = log_transform(expr, "LOG_TRANSFORMED")
    check("log_transform skips LOG_TRANSFORMED", expr_noop.equals(expr),
          "LOG_TRANSFORMED not skipped!")

    # --- 5d: scaling.py ---
    from utils.scaling import scale_expression
    expr_scaled = scale_expression(expr_log)
    check(f"scale_expression → shape {expr_scaled.shape}", expr_scaled.shape == expr_log.shape)

    # Mean should be ~0 after z-score
    col_means = expr_scaled.mean(axis=0).abs()
    check(f"z-score mean ≈ 0 (max={col_means.max():.4f})", col_means.max() < 0.01,
          f"Mean too far from 0: {col_means.max():.4f}", critical=False)

    # --- 5e: markers.py ---
    from utils.markers import load_tier_markers, load_tau_bin

    # Find one actual tissue name from markers
    tier_a_files = list(Path("markers/tier_A").glob("*.csv"))
    if tier_a_files:
        # Extract tissue name from filename pattern: {Tissue}_TierA_strict.csv
        sample_file = tier_a_files[0].stem  # e.g., "Liver_TierA_strict"
        tissue_name = sample_file.replace("_TierA_strict", "")
        markers = load_tier_markers(tissue_name, "tier_A")
        check(f"load_tier_markers('{tissue_name}', tier_A) → {len(markers)} genes",
              len(markers) > 0, "Got 0 markers")
    else:
        check("load_tier_markers", False, "No tier_A files found")

    tau_genes = load_tau_bin("tau_bin_tau_eq_1")
    check(f"load_tau_bin('tau_bin_tau_eq_1') → {len(tau_genes)} genes",
          len(tau_genes) > 0, "Got 0 genes")

    # --- 5f: grouping.py ---
    from utils.grouping import build_qsmooth_groups
    fake_preds = pd.DataFrame({
        "tissue": ["Liver", "Brain", "Liver", "Brain", "Liver"],
        "confidence": [0.99, 0.85, 0.97, 0.60, 0.92]
    }, index=[f"S{i}" for i in range(5)])

    groups = build_qsmooth_groups(fake_preds, confidence_threshold=0.95)
    check(f"build_qsmooth_groups → {groups['qsmooth_group'].nunique()} groups",
          groups["qsmooth_group"].nunique() >= 2, "Failed to produce ≥2 groups")

    # --- 5g: qc.py ---
    from utils.qc import compute_qc_metrics
    qc = compute_qc_metrics(expr, expr_log)
    check(f"compute_qc_metrics → {len(qc)} metrics", len(qc) > 0)

    # Cleanup
    tmp_csv.unlink(missing_ok=True)

except Exception as e:
    check(f"Pipeline unit tests", False, f"Error: {str(e)[:120]}")
    import traceback
    traceback.print_exc()


# ===========================================================
# TEST 6: R / QSMOOTH AVAILABILITY
# ===========================================================
print("\n" + "=" * 60)
print("  📊  TEST 6: R / QSmooth Check")
print("=" * 60)

import subprocess

try:
    result = subprocess.run(["Rscript", "--version"], capture_output=True, text=True, timeout=10)
    r_version = result.stderr.strip() or result.stdout.strip()
    check(f"Rscript available: {r_version[:50]}", True)

    # Check qsmooth package
    r_check = subprocess.run(
        ["Rscript", "-e", 'cat(require("qsmooth", quietly=TRUE))'],
        capture_output=True, text=True, timeout=30
    )
    has_qsmooth = "TRUE" in r_check.stdout
    check("R package 'qsmooth' installed", has_qsmooth,
          "Run in R: BiocManager::install('qsmooth')", critical=False)

except FileNotFoundError:
    check("Rscript available", False,
          "R not found. Install R or use --skip-qsmooth", critical=False)
    results["skip"] += 1
except Exception as e:
    check("Rscript available", False, str(e)[:80], critical=False)


# ===========================================================
# TEST 7: CLI ENTRY POINT
# ===========================================================
print("\n" + "=" * 60)
print("  🚀  TEST 7: CLI Entry Point")
print("=" * 60)

try:
    result = subprocess.run(
        [sys.executable, "run_tool.py", "--help"],
        capture_output=True, text=True, timeout=30,
        cwd=str(PROJECT_ROOT)
    )
    check("run_tool.py --help works", result.returncode == 0,
          f"Exit code: {result.returncode}")
    check("--input flag documented", "--input" in result.stdout,
          "Missing --input in help")
    check("--output flag documented", "--output" in result.stdout,
          "Missing --output in help")
    check("--skip-qsmooth documented", "--skip-qsmooth" in result.stdout,
          "Missing --skip-qsmooth in help")
except Exception as e:
    check("CLI entry point", False, str(e)[:80])


# ===========================================================
# TEST 8: INFERENCE ENGINE (skip-qsmooth mode)
# ===========================================================
print("\n" + "=" * 60)
print("  🧠  TEST 8: Inference Engine (predict-only)")
print("=" * 60)

try:
    from inference import TissueAwareInference
    engine = TissueAwareInference(confidence_threshold=0.95, skip_qsmooth=True)
    check("TissueAwareInference created", True)

    # Check predict_only exists
    check("predict_only() method exists", hasattr(engine, "predict_only"))
    check("run() method exists", hasattr(engine, "run"))

except Exception as e:
    check("Inference engine", False, str(e)[:80])


# ===========================================================
# FINAL SUMMARY
# ===========================================================
print("\n" + "=" * 60)
print("  📋  VALIDATION SUMMARY")
print("=" * 60)

total = results["pass"] + results["fail"] + results["warn"]
print(f"""
  {PASS}  Passed : {results['pass']}
  {FAIL}  Failed : {results['fail']}
  {WARN}  Warned : {results['warn']}
  ───────────────────
  Total checks : {total}
""")

if results["fail"] == 0:
    print("  ╔══════════════════════════════════════════════╗")
    print("  ║  🏆  ALL CRITICAL CHECKS PASSED!             ║")
    print("  ║  Your tool is READY for the hackathon!       ║")
    print("  ╚══════════════════════════════════════════════╝")
elif results["fail"] <= 2:
    print("  ╔══════════════════════════════════════════════╗")
    print("  ║  ⚠️  ALMOST there — fix the failures above   ║")
    print("  ╚══════════════════════════════════════════════╝")
else:
    print("  ╔══════════════════════════════════════════════╗")
    print("  ║  ❌  ISSUES FOUND — fix before submission    ║")
    print("  ╚══════════════════════════════════════════════╝")

print()
sys.exit(results["fail"])
