import joblib
import pandas as pd
from pathlib import Path

# ── Resolve paths relative to project root ────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"

# ── Lazy-loaded model cache ───────────────────────────────
_model_cache = {}


def load_models():
    """
    Load all 3 models (with caching).
    Returns: (lr_model, rf_model, label_encoder)
    """
    if "all" not in _model_cache:
        lr_model = joblib.load(MODEL_DIR / "lr_tissue_model.joblib")
        rf_model = joblib.load(MODEL_DIR / "rf_confidence_model.joblib")
        encoder = joblib.load(MODEL_DIR / "label_encoder.joblib")
        _model_cache["all"] = (lr_model, rf_model, encoder)
    return _model_cache["all"]


def _load_prediction_models():
    """
    Load ONLY the models needed for tissue prediction (LR + encoder).
    Avoids loading the 757MB RF model when it's not needed.
    """
    if "predict" not in _model_cache:
        lr_model = joblib.load(MODEL_DIR / "lr_tissue_model.joblib")
        encoder = joblib.load(MODEL_DIR / "label_encoder.joblib")
        _model_cache["predict"] = (lr_model, encoder)
    return _model_cache["predict"]


def rough_tissue_predict(expr_scaled):
    """
    Predict tissue identity using Logistic Regression.

    Parameters
    ----------
    expr_scaled : DataFrame (samples × genes)
        Z-score scaled expression matrix

    Returns
    -------
    DataFrame with columns: tissue, confidence
        Indexed by sample_id
    """
    lr_model, encoder = _load_prediction_models()

    # ── Feature Alignment ─────────────────────────────────────
    # Scikit-learn models trained on DataFrames require exact 
    # feature names and order.
    if hasattr(lr_model, "feature_names_in_"):
        expected_features = lr_model.feature_names_in_
        
        # Identify missing features
        current_features = expr_scaled.columns
        missing_features = [f for f in expected_features if f not in current_features]
        
        # Add missing features as zeros (minimal impact if many match)
        if missing_features:
            # Create a zero DataFrame for missing features to avoid one-by-one assignment
            zeros = pd.DataFrame(0.0, index=expr_scaled.index, columns=missing_features)
            expr_scaled = pd.concat([expr_scaled, zeros], axis=1)
            
        # Subset and reorder to match training set exactly
        expr_scaled = expr_scaled[expected_features]
    # ──────────────────────────────────────────────────────────

    probs = lr_model.predict_proba(expr_scaled.values)
    pred_ids = probs.argmax(axis=1)

    return pd.DataFrame({
        "sample_id": expr_scaled.index,
        "tissue": encoder.inverse_transform(pred_ids),
        "confidence": probs.max(axis=1)
    }).set_index("sample_id")
