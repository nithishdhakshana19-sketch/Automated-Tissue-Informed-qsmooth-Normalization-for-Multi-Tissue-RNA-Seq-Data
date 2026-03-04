import pandas as pd
from pathlib import Path
from utils.qsmooth_runner import run_qsmooth

def qsmooth_pipeline(expr_csv, group_csv, out_csv):
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(exist_ok=True, parents=True)

    # 🔴 CRITICAL FIX: transpose before QSmooth
    expr = pd.read_csv(expr_csv, index_col=0)

    # Python: samples × genes
    # R-QSmooth: genes × samples
    expr = expr.T

    expr.to_csv(expr_csv)

    # Run R-based QSmooth
    run_qsmooth(expr_csv, group_csv, out_csv)

    # Load output
    df = pd.read_csv(out_csv, index_col=0)

    # Convert back to samples × genes
    df = df.T

    return df
