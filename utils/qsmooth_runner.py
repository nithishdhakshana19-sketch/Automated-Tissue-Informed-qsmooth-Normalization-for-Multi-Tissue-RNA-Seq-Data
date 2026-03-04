import subprocess
from pathlib import Path

# Absolute path to R script
R_SCRIPT = Path(__file__).resolve().parent.parent / "run_qsmooth.R"

def run_qsmooth(expr_csv, group_csv, out_csv):
    """
    Run QSmooth via Rscript

    Parameters
    ----------
    expr_csv : str or Path
        Expression matrix CSV
    group_csv : str or Path
        Sample grouping CSV
    out_csv : str or Path
        Output normalized CSV
    """

    cmd = [
        "Rscript",
        str(R_SCRIPT),
        str(expr_csv),
        str(group_csv),
        str(out_csv)
    ]

    subprocess.run(cmd, check=True)
