#!/usr/bin/env python3
# ===========================================================
# 🧬 Tissue-Aware Inference Engine
# ===========================================================
#
# Standalone inference class — no Streamlit dependency.
# Used by both run_tool.py (CLI) and app.py (Streamlit).
#
# This is the CORE ENGINE. It wraps the existing pipeline
# modules without modifying any research logic.
# ===========================================================

import tempfile
import logging
from pathlib import Path

import pandas as pd
import numpy as np

from utils.io import load_expression
from utils.normalization_detect import detect_normalization
from utils.transform import log_transform
from utils.scaling import scale_expression
from utils.rough_predict import rough_tissue_predict
from utils.grouping import build_qsmooth_groups
from utils.pipeline_qsmooth import qsmooth_pipeline
from utils.qc import compute_qc_metrics

logger = logging.getLogger(__name__)


class TissueAwareInference:
    """
    Tissue-Aware RNA-seq Normalization — Inference Engine.

    This class provides a clean, reusable interface to run the
    full normalization pipeline:

        1. Load & validate expression matrix
        2. Detect normalization type (RAW / TPM / LOG)
        3. Log-transform & scale
        4. Predict tissue identity (Logistic Regression)
        5. Build QSmooth grouping
        6. Apply QSmooth normalization (R engine)
        7. Compute QC metrics

    Parameters
    ----------
    confidence_threshold : float
        Minimum prediction confidence for tissue assignment.
        Samples below this are grouped as UNCERTAIN. (default: 0.95)

    skip_qsmooth : bool
        If True, skip the QSmooth normalization step.
        Useful for prediction-only mode or when R is not installed.
        (default: False)

    Usage
    -----
    >>> engine = TissueAwareInference(confidence_threshold=0.95)
    >>> result = engine.run("my_data.csv")
    >>> result["predictions"]     # tissue + confidence per sample
    >>> result["normalized"]      # QSmooth-normalized matrix
    >>> result["qc"]              # QC metrics dict
    """

    def __init__(self, confidence_threshold=0.95, skip_qsmooth=False):
        self.confidence_threshold = confidence_threshold
        self.skip_qsmooth = skip_qsmooth

    # ───────────────────────────────────────────────────────
    # 🚀  Main entry point
    # ───────────────────────────────────────────────────────
    def run(self, source, progress_callback=None):
        """
        Run the full tissue-aware normalization pipeline.

        Parameters
        ----------
        source : str or file-like
            Path, URL, or file-like object for the expression matrix.
        progress_callback : callable, optional
            Function(progress_float, message_str) for reporting.

        Returns
        -------
        dict with keys:
            raw          — original expression DataFrame
            normalized   — QSmooth-normalized DataFrame
            predictions  — tissue + confidence DataFrame
            qc           — dict of QC metrics
            metadata     — dict with pipeline metadata
        """

        def update(p, msg):
            logger.info(f"[{p*100:.0f}%] {msg}")
            if progress_callback is not None:
                progress_callback(p, msg)

        # ── Step 1: Load ──────────────────────────────────
        update(0.05, "Loading expression matrix")
        expr = load_expression(source)
        logger.info(f"Loaded matrix: {expr.shape[0]} samples × {expr.shape[1]} genes")

        # ── Step 2: Detect normalization ──────────────────
        update(0.15, "Detecting normalization type")
        norm_type = detect_normalization(expr)
        logger.info(f"Detected normalization: {norm_type}")

        # ── Step 3: Transform ─────────────────────────────
        update(0.25, "Applying transformation (log/scale)")
        expr_transformed = log_transform(expr, norm_type)

        # ── Step 4: Scale ─────────────────────────────────
        update(0.35, "Scaling expression values")
        expr_scaled = scale_expression(expr_transformed)

        # ── Step 5: Predict tissue ────────────────────────
        update(0.50, "Predicting tissue identity")
        predictions = rough_tissue_predict(expr_scaled)
        logger.info(
            f"Predicted {predictions['tissue'].nunique()} tissues, "
            f"mean confidence: {predictions['confidence'].mean():.3f}"
        )

        # ── Step 6: QSmooth groups ────────────────────────
        update(0.65, "Building QSmooth tissue groups")
        qsmooth_groups = build_qsmooth_groups(
            predictions,
            confidence_threshold=self.confidence_threshold
        )

        # ── Step 7: QSmooth normalization ─────────────────
        if self.skip_qsmooth:
            update(0.80, "Skipping QSmooth (prediction-only mode)")
            expr_normalized = expr_transformed  # pass through
            logger.info("QSmooth skipped — returning transformed expression")
        else:
            update(0.80, "Running QSmooth normalization (R engine)")
            with tempfile.TemporaryDirectory() as tmp:
                expr_path = f"{tmp}/expr.csv"
                group_path = f"{tmp}/groups.csv"
                out_path = f"{tmp}/qsmooth_out.csv"

                expr_transformed.to_csv(expr_path)
                qsmooth_groups.to_csv(group_path, index=False)

                expr_normalized = qsmooth_pipeline(
                    expr_path, group_path, out_path
                )
            logger.info("QSmooth normalization complete")

        # ── Step 8: QC ────────────────────────────────────
        update(0.90, "Computing QC metrics")
        qc = compute_qc_metrics(expr_transformed, expr_normalized)

        # ── Done ──────────────────────────────────────────
        update(1.00, "Pipeline completed")

        return {
            "raw": expr_transformed,
            "normalized": expr_normalized,
            "predictions": predictions,
            "qc": qc,
            "metadata": {
                "norm_type_detected": norm_type,
                "confidence_threshold": self.confidence_threshold,
                "qsmooth_applied": not self.skip_qsmooth,
                "n_samples": expr_normalized.shape[0],
                "n_genes": expr_normalized.shape[1],
                "tissues_found": list(predictions["tissue"].unique()),
            }
        }

    # ───────────────────────────────────────────────────────
    # 🔬  Convenience: prediction only
    # ───────────────────────────────────────────────────────
    def predict_only(self, source):
        """
        Quick prediction mode — no QSmooth, no QC.

        Returns DataFrame with tissue + confidence per sample.
        """
        expr = load_expression(source)
        norm_type = detect_normalization(expr)
        expr = log_transform(expr, norm_type)
        expr_scaled = scale_expression(expr)
        return rough_tissue_predict(expr_scaled)
