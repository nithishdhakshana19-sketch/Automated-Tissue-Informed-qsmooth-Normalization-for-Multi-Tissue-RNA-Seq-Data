import zipfile
from pathlib import Path
import json

def export_results_zip(
    zip_path,
    normalized_df,
    predictions_df,
    qc_metrics,
    figure_paths=None,
    pdf_path=None
):
    """
    Bundle all pipeline outputs into a single ZIP file.

    Parameters
    ----------
    zip_path : str or Path
        Output ZIP file path
    normalized_df : DataFrame
        QSmooth-normalized expression matrix
    predictions_df : DataFrame
        Tissue predictions with confidence
    qc_metrics : dict
        Quality control metrics
    figure_paths : list of str/Path, optional
        Paths to figure image files
    pdf_path : str or Path, optional
        Path to PDF report file
    """
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:

        # Core outputs
        z.writestr(
            "normalized_expression.csv",
            normalized_df.to_csv()
        )

        z.writestr(
            "tissue_predictions.csv",
            predictions_df.to_csv()
        )

        z.writestr(
            "qc_metrics.json",
            json.dumps(qc_metrics, indent=2)
        )

        # Figures
        if figure_paths:
            for fig in figure_paths:
                fig = Path(fig)
                if fig.exists():
                    z.write(fig, f"figures/{fig.name}")

        # PDF report
        if pdf_path is not None:
            pdf_path = Path(pdf_path)
            if pdf_path.exists():
                z.write(pdf_path, f"report/{pdf_path.name}")
