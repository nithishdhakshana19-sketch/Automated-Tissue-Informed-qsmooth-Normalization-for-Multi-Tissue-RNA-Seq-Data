# utils/tau_enrichment.py
from utils.markers import load_tau_bin

def tau_enrichment(expr_genes, bins):
    results = {}

    for bin_name in bins:
        tau_genes = load_tau_bin(bin_name)
        overlap = expr_genes & tau_genes
        results[bin_name] = len(overlap)

    return results
