# utils/io.py
import pandas as pd
import numpy as np
import io
import gzip
import requests


# --------------------------------------------------
# Custom Error
# --------------------------------------------------
class InputFormatError(Exception):
    """Raised when RNA-seq input format is invalid."""
    pass


# --------------------------------------------------
# Public API
# --------------------------------------------------
def load_expression(source):
    """
    Universal RNA-seq expression loader.

    Accepts:
    - Streamlit uploaded file
    - Local file path
    - URL (http/https)
    - CSV / TSV / CSV.GZ / PARQUET / HDF5

    Returns:
    - DataFrame (samples × genes)
    """

    df = _read_source(source)
    df = _sanitize_expression(df)
    return df


# --------------------------------------------------
# INTERNAL: READ INPUT
# --------------------------------------------------
def _read_source(source):

    # ----------------------------
    # Streamlit uploaded file
    # ----------------------------
    if hasattr(source, "read"):
        name = source.name.lower()

        if name.endswith(".parquet"):
            return pd.read_parquet(source)

        if name.endswith(".h5") or name.endswith(".hdf5"):
            return pd.read_hdf(source)

        if name.endswith(".gz"):
            return pd.read_csv(source, compression="gzip", index_col=0)

        return pd.read_csv(source, index_col=0)

    # ----------------------------
    # URL
    # ----------------------------
    if isinstance(source, str) and source.startswith("http"):
        if source.endswith(".parquet"):
            return pd.read_parquet(source)

        response = requests.get(source)
        response.raise_for_status()

        return pd.read_csv(
            io.StringIO(response.text),
            index_col=0
        )

    # ----------------------------
    # Local file path
    # ----------------------------
    if isinstance(source, str):

        if source.endswith(".parquet"):
            return pd.read_parquet(source)

        if source.endswith(".h5") or source.endswith(".hdf5"):
            return pd.read_hdf(source)

        if source.endswith(".gz"):
            return pd.read_csv(source, compression="gzip", index_col=0)

        # CSV / TSV fallback
        try:
            return pd.read_csv(source, index_col=0)
        except Exception:
            try:
                return pd.read_csv(source, sep="\t", index_col=0)
            except Exception:
                raise InputFormatError(
                    "❌ Unable to read file. Supported formats: CSV, TSV, CSV.GZ, PARQUET, HDF5."
                )

    raise InputFormatError("❌ Invalid input source provided.")


# --------------------------------------------------
# INTERNAL: CLEAN & VALIDATE
# --------------------------------------------------
def _sanitize_expression(df):

    if df is None or df.empty:
        raise InputFormatError("❌ Uploaded file is empty.")

    # Keep numeric only
    df = df.select_dtypes(include=[np.number])

    if df.shape[1] == 0:
        raise InputFormatError("❌ No numeric expression values found.")

    # Drop all-zero rows
    df = df.loc[df.sum(axis=1) > 0]

    if df.shape[0] == 0:
        raise InputFormatError("❌ All genes have zero expression.")

    # Handle duplicate genes
    if df.index.duplicated().any():
        df = df.groupby(df.index).mean()

    # Orientation detection
    # Genes >> samples in RNA-seq
    if df.shape[0] < df.shape[1]:
        df = df.T

    # Replace NaNs
    if df.isnull().any().any():
        df = df.fillna(0)

    # Validate finite values
    if not np.isfinite(df.values).all():
        raise InputFormatError("❌ Non-finite values detected.")

    return df
