import pandas as pd
import numpy as np

def build_qsmooth_groups(preds, confidence_threshold=0.95):
    """
    Robust QSmooth grouping.
    Always produces ≥2 groups.
    Index-safe.
    """

    # Ensure sample_id exists
    if "sample_id" not in preds.columns:
        df = preds.copy()
        df["sample_id"] = df.index.astype(str)
    else:
        df = preds.copy()

    # STEP 1 — Tissue-aware grouping
    df["qsmooth_group"] = np.where(
        df["confidence"] >= confidence_threshold,
        df["tissue"],
        "UNCERTAIN"
    )

    # STEP 2 — Confidence-based fallback
    if df["qsmooth_group"].nunique() < 2:
        try:
            df["qsmooth_group"] = pd.qcut(
                df["confidence"],
                q=2,
                labels=["LOW_CONF", "HIGH_CONF"],
                duplicates="drop"
            )
        except Exception:
            pass

    # STEP 3 — Absolute fallback (index split)
    if df["qsmooth_group"].nunique() < 2:
        mid = len(df) // 2
        df["qsmooth_group"] = (
            ["GROUP_A"] * mid + ["GROUP_B"] * (len(df) - mid)
        )

    return df[["sample_id", "qsmooth_group"]]
