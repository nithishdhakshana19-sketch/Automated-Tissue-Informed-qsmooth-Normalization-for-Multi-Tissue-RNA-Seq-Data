import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

def scale_expression(expr: pd.DataFrame) -> pd.DataFrame:
    """
    Z-score scaling across genes (feature-wise scaling).
    Input: samples × genes
    Output: samples × genes (scaled)
    """

    scaler = StandardScaler(with_mean=True, with_std=True)

    scaled = scaler.fit_transform(expr.values)

    return pd.DataFrame(
        scaled,
        index=expr.index,
        columns=expr.columns
    )
