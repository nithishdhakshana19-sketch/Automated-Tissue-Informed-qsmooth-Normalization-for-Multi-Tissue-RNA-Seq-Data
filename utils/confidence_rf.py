import joblib
import pandas as pd
from pathlib import Path

# ── Resolve model path relative to project root ──────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RF_MODEL_PATH = PROJECT_ROOT / "models" / "rf_confidence_model.joblib"

# Lazy-loaded model (not at import time — avoids loading 757MB unnecessarily)
_rf_model = None


def _get_model():
    """Load the RF confidence model on first use (lazy loading)."""
    global _rf_model
    if _rf_model is None:
        _rf_model = joblib.load(RF_MODEL_PATH)
    return _rf_model


def refine_confidence(expr_qsmooth):
    """
    Re-score confidence using the Random Forest model
    after QSmooth normalization.

    Parameters
    ----------
    expr_qsmooth : DataFrame (samples × genes)
        QSmooth-normalized expression matrix

    Returns
    -------
    numpy array of confidence scores (one per sample)
    """
    rf = _get_model()
    probs = rf.predict_proba(expr_qsmooth.values)
    confidence = probs.max(axis=1)

    return confidence
