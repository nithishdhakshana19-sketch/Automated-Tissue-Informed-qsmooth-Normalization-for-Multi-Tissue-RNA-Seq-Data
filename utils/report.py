# utils/report.py
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.pagesizes import A4
from pathlib import Path

def generate_pdf_report(out_path=None, figures=None, summary_text=None,
                        pdf_path=None, summary_lines=None):
    """
    Generate a PDF report with summary text and figures.

    Parameters
    ----------
    out_path : str or Path
        Output PDF file path (primary parameter name)
    pdf_path : str or Path
        Alias for out_path (backward compat with app.py)
    figures : list of str/Path
        Paths to figure images
    summary_text : list of str
        Lines of summary text (primary parameter name)
    summary_lines : list of str
        Alias for summary_text (backward compat with app.py)
    """
    # Handle parameter aliases
    final_path = pdf_path if out_path is None else out_path
    final_text = summary_lines if summary_text is None else summary_text

    if final_path is None:
        raise ValueError("Must provide out_path or pdf_path")
    if final_text is None:
        final_text = []
    if figures is None:
        figures = []

    doc = SimpleDocTemplate(str(final_path), pagesize=A4)
    styles = getSampleStyleSheet()
    story = []

    story.append(Paragraph("<b>Tissue-Aware RNA-seq Normalization Report</b>", styles["Title"]))
    story.append(Spacer(1, 12))

    for line in final_text:
        story.append(Paragraph(line, styles["Normal"]))
        story.append(Spacer(1, 8))

    for fig_path in figures:
        fig_path = Path(fig_path)
        if fig_path.exists():
            story.append(Spacer(1, 20))
            story.append(Image(str(fig_path), width=400, height=300))

    doc.build(story)
