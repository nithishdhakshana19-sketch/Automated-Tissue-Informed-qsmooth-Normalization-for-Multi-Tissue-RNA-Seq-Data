# utils/normalization_detect.py

import numpy as np
import pandas as pd


def detect_normalization(expr: pd.DataFrame):
    """
    Detect whether expression matrix is:
    - RAW COUNTS
    - TPM
    - FPKM
    - LOG-TRANSFORMED

    Returns a string label.
    """

    values = expr.values.flatten()

    # Remove zeros for analysis
    values = values[values > 0]

    if len(values) == 0:
        return "UNKNOWN"

    max_val = np.max(values)
    mean_val = np.mean(values)

    # Heuristics (biologically grounded)
    if max_val > 1e4:
        return "RAW_COUNTS"

    if max_val < 50 and mean_val < 10:
        return "TPM_OR_FPKM"

    if max_val < 20 and mean_val < 5:
        return "LOG_TRANSFORMED"

    return "UNKNOWN"
