# utils/concordance.py
def marker_shap_concordance(shap_genes, marker_genes):
    if not shap_genes:
        return 0.0
    overlap = shap_genes & marker_genes
    return round(len(overlap) / len(shap_genes), 3)
