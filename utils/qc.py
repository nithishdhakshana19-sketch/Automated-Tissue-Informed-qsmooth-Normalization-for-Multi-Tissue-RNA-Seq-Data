import numpy as np
import pandas as pd
from sklearn.decomposition import PCA


def compute_qc_metrics(raw_expr, norm_expr):
    """
    Compute numeric QC statistics.
    """

    return {
        "n_samples": raw_expr.shape[0],
        "n_genes": raw_expr.shape[1],

        "raw_zero_fraction": float((raw_expr == 0).sum().sum() / raw_expr.size),
        "norm_zero_fraction": float((norm_expr == 0).sum().sum() / norm_expr.size),

        "raw_mean_expression": float(raw_expr.values.mean()),
        "norm_mean_expression": float(norm_expr.values.mean()),

        "raw_std_expression": float(raw_expr.values.std()),
        "norm_std_expression": float(norm_expr.values.std()),

        "mean_raw_gene_variance": float(raw_expr.var(axis=0).mean()),
        "mean_norm_gene_variance": float(norm_expr.var(axis=0).mean()),
    }


# ---------------------------------------------------
# 🧠 PCA COMPUTATION (NEW)
# ---------------------------------------------------
def compute_pca(expr, n_components=2):
    """
    Compute PCA coordinates.
    Returns DataFrame with PC1, PC2.
    """

    pca = PCA(n_components=n_components)
    coords = pca.fit_transform(expr)

    return pd.DataFrame(
        coords,
        index=expr.index,
        columns=[f"PC{i+1}" for i in range(n_components)]
    )

# ---------------------------------------------------
# 📊 DENSITY PLOT (Before vs After QSmooth)
# ---------------------------------------------------
import matplotlib.pyplot as plt

def plot_density(raw_expr, norm_expr, n_genes=1000):
    """
    Plot expression density before vs after normalization
    """

    genes = raw_expr.columns[:min(n_genes, raw_expr.shape[1])]

    raw_vals = raw_expr[genes].values.flatten()
    norm_vals = norm_expr[genes].values.flatten()

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.hist(raw_vals, bins=100, density=True, alpha=0.5, label="Raw")
    ax.hist(norm_vals, bins=100, density=True, alpha=0.5, label="QSmooth")

    ax.set_title("Expression Density (Before vs After QSmooth)")
    ax.set_xlabel("Expression")
    ax.set_ylabel("Density")
    ax.legend()

    return fig


# ---------------------------------------------------
# 🧬 MARKER-ONLY PCA (Tier A / B / C)
# ---------------------------------------------------
def compute_marker_pca(expr, marker_genes, n_components=2):
    """
    PCA using only marker genes
    """

    genes = [g for g in marker_genes if g in expr.columns]

    if len(genes) < 5:
        return None

    sub_expr = expr[genes]

    pca = PCA(n_components=n_components)
    coords = pca.fit_transform(sub_expr)

    return pd.DataFrame(
        coords,
        index=expr.index,
        columns=[f"PC{i+1}" for i in range(n_components)]
    )

