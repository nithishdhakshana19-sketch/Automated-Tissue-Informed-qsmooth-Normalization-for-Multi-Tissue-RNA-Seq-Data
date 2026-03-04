import tempfile

from utils.io import load_expression
from utils.normalization_detect import detect_normalization
from utils.transform import log_transform
from utils.scaling import scale_expression
from utils.rough_predict import rough_tissue_predict
from utils.grouping import build_qsmooth_groups
from utils.pipeline_qsmooth import qsmooth_pipeline
from utils.qc import compute_qc_metrics


def full_pipeline(source, progress_callback=None):
    """
    MASTER PIPELINE with progress reporting

    Parameters
    ----------
    source : file-like / path / URL
        RNA-seq expression matrix
    progress_callback : callable, optional
        Function(progress_float, message)

    Returns
    -------
    dict with keys:
        raw
        normalized
        predictions
        qc
    """

    def update(p, msg):
        if progress_callback is not None:
            progress_callback(p, msg)

    # --------------------------------------------------
    update(0.05, "Loading expression matrix")
    expr = load_expression(source)

    # --------------------------------------------------
    update(0.15, "Detecting normalization type")
    norm_type = detect_normalization(expr)

    # --------------------------------------------------
    update(0.25, "Applying transformation (log/scale)")
    expr = log_transform(expr, norm_type)

    # --------------------------------------------------
    update(0.35, "Scaling expression values")
    expr_scaled = scale_expression(expr)

    # --------------------------------------------------
    update(0.50, "Predicting tissue identity")
    preds = rough_tissue_predict(expr_scaled)

    # --------------------------------------------------
    update(0.65, "Building QSmooth tissue groups")
    qsmooth_groups = build_qsmooth_groups(
        preds,
        confidence_threshold=0.95
    )

    # --------------------------------------------------
    update(0.80, "Running QSmooth normalization (R engine)")
    with tempfile.TemporaryDirectory() as tmp:
        expr_path = f"{tmp}/expr.csv"
        group_path = f"{tmp}/groups.csv"
        out_path = f"{tmp}/qsmooth_out.csv"

        expr.to_csv(expr_path)
        qsmooth_groups.to_csv(group_path, index=False)

        expr_qsmooth = qsmooth_pipeline(
            expr_path,
            group_path,
            out_path
        )

    # --------------------------------------------------
    update(0.90, "Computing QC metrics")
    qc = compute_qc_metrics(expr, expr_qsmooth)

    # --------------------------------------------------
    update(1.00, "Pipeline completed")

    return {
        "raw": expr,
        "normalized": expr_qsmooth,
        "predictions": preds,
        "qc": qc
    }
