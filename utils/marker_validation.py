# utils/marker_validation.py
from utils.markers import load_tier_markers, load_tau_bin

def validate_prediction(sample_expr, tissue):
    report = {}

    for tier in ["tier_A", "tier_B", "tier_C"]:
        genes = load_tier_markers(tissue, tier)
        overlap = genes.intersection(sample_expr.index)
        report[f"{tier}_overlap"] = len(overlap)

    for tau_bin in [
        "tau_bin_tau_0p79_0p70",
        "tau_bin_tau_0p89_0p80",
        "tau_bin_tau_0p94_0p90",
        "tau_bin_tau_0p99_0p95",
        "tau_bin_tau_eq_1"
    ]:
        genes = load_tau_bin(tau_bin)
        report[tau_bin] = len(genes.intersection(sample_expr.index))

    return report
