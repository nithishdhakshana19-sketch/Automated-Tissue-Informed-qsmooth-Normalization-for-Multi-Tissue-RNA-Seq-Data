# utils/markers.py
import pandas as pd
from pathlib import Path

# ── Resolve paths relative to project root ────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
MARKER_DIR = PROJECT_ROOT / "markers"
TAU_BIN_DIR = PROJECT_ROOT / "tau_bins"


def load_tier_markers(tissue, tier):
    """
    Load marker gene IDs for a given tissue and tier.

    Marker files are plain text (one Ensembl ID per line, NO header).
    File naming: {tissue}_{tier_label}_strict.csv
    """
    path = MARKER_DIR / tier / f"{tissue}.csv"
    if not path.exists():
        # Try with tier label suffix pattern (e.g., Liver_TierA_strict.csv)
        tier_label = tier.replace("tier_", "Tier").replace("_", "")
        # Search for matching file
        tier_dir = MARKER_DIR / tier
        if tier_dir.exists():
            matches = list(tier_dir.glob(f"{tissue}_*_strict.csv"))
            if matches:
                path = matches[0]
            else:
                return set()
        else:
            return set()

    # Marker files have NO header — one Ensembl ID per line
    try:
        df = pd.read_csv(path, header=None, names=["ensembl_id"])
        return set(df["ensembl_id"].dropna().astype(str))
    except Exception:
        return set()


def load_tau_bin(bin_name):
    """
    Load tau bin gene IDs.

    Tau bin files have a header row with columns:
    Name, Description, tau, tissue_of_max_median, max_median, fold_to_second

    Gene IDs are in the 'Name' column.
    """
    path = TAU_BIN_DIR / f"{bin_name}.csv"
    if not path.exists():
        return set()

    try:
        df = pd.read_csv(path)
        return set(df["Name"].dropna().astype(str))
    except Exception:
        return set()
