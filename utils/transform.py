import numpy as np
import pandas as pd

def log_transform(expr: pd.DataFrame, norm_type: str):
    """
    Apply log transform only if data is not already log-scaled.

    Parameters
    ----------
    expr : DataFrame (samples × genes)
    norm_type : str ('count', 'tpm', 'fpkm', 'log')

    Returns
    -------
    DataFrame
    """

    if norm_type == "LOG_TRANSFORMED":
        return expr

    # Protect against zeros
    expr = expr.clip(lower=1e-6)

    return np.log2(expr + 1)
