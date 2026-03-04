# ==================================================
# 🧬 Tissue-Aware RNA-seq Normalization Tool
# SwissDock-Inspired Clean Design
# ==================================================

import os
import sys
import streamlit as st
import pandas as pd
import shap
import matplotlib.pyplot as plt
import tempfile
from pathlib import Path

# ── Ensure project root is CWD ──
PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

# ==================================================
# PAGE CONFIG
# ==================================================
st.set_page_config(
    page_title="Tissue-Aware RNA-seq Normalization",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ==================================================
# 🎨 SWISSDOCK-INSPIRED DESIGN SYSTEM
# ==================================================
st.markdown("""
<style>
    * {
        margin: 0;
        padding: 0;
        box-sizing: border-box;
    }
    
    html, body {
        font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
        background: #ffffff;
        color: #000000;
        line-height: 1.6;
    }
    
    /* Remove all padding/margins */
    .main .block-container {
        padding-top: 0 !important;
        padding-bottom: 1rem;
        max-width: 1200px;
    }
    
    /* Hide default sidebar */
    [data-testid="stSidebar"] {
        display: none;
    }
    
    /* ============================================
       NAVIGATION BAR - SwissDock Style
       ============================================ */
    .nav-container {
        background: #ffffff;
        border-bottom: 1px solid #e0e0e0;
        margin-bottom: 1rem;
    }
    
    .nav-header {
        padding: 1rem 2rem;
        border-bottom: 1px solid #e0e0e0;
    }
    
    .nav-title {
        font-size: 1.5rem;
        font-weight: bold;
        color: #000000;
    }
    
    .nav-subtitle {
        font-size: 0.875rem;
        color: #666666;
        margin-top: 0.25rem;
    }
    
    .nav-buttons-row {
        display: flex;
        justify-content: center;
        padding: 0.5rem 0;
        background: #fafafa;
    }
    
    /* Navigation buttons styling */
    .stButton > button[key^="nav_"] {
        background: #ffffff !important;
        border: none !important;
        border-right: 1px solid #e0e0e0 !important;
        box-shadow: none !important;
        padding: 0.75rem 1.5rem !important;
        font-size: 0.875rem !important;
        font-weight: normal !important;
        color: #000000 !important;
        white-space: pre-line !important;
        line-height: 1.4 !important;
        height: auto !important;
        min-height: 70px !important;
        display: flex !important;
        flex-direction: column !important;
        align-items: center !important;
        justify-content: center !important;
        transition: background-color 0.2s !important;
        border-radius: 0 !important;
        gap: 0.25rem !important;
    }
    
    .stButton > button[key^="nav_"]:hover {
        background: #f5f5f5 !important;
    }
    
    /* Active nav button - red background */
    button[key="nav_Upload"]:focus,
    button[key="nav_Summary"]:focus,
    button[key="nav_QC & Validation"]:focus,
    button[key="nav_Biological Explanation"]:focus,
    button[key="nav_Report & Export"]:focus {
        background: #d32f2f !important;
        color: white !important;
    }
    
    /* Remove border from last button */
    div[data-testid="column"]:last-child .stButton > button[key^="nav_"] {
        border-right: none !important;
    }
    
    /* Hide radio button */
    div[data-testid="stRadio"] {
        display: none;
    }
    
    /* ============================================
       TYPOGRAPHY - Reduced Sizes
       ============================================ */
    h1 {
        font-size: 1.5rem;
        font-weight: bold;
        color: #000000;
        margin-bottom: 1rem;
        margin-top: 1.5rem;
    }
    
    h2 {
        font-size: 1.25rem;
        font-weight: bold;
        color: #000000;
        margin-top: 1.5rem;
        margin-bottom: 0.75rem;
        padding-bottom: 0.5rem;
        border-bottom: 1px solid #e0e0e0;
    }
    
    h3 {
        font-size: 1.1rem;
        font-weight: bold;
        color: #000000;
        margin-top: 1rem;
        margin-bottom: 0.5rem;
    }
    
    p, li {
        color: #333333;
        font-size: 0.95rem;
        line-height: 1.6;
    }
    
    /* ============================================
       CONTENT SECTIONS - Clean Layout
       ============================================ */
    .content-section {
        margin-bottom: 2rem;
        padding: 0;
    }
    
    /* ============================================
       METRICS - Simple Style
       ============================================ */
    [data-testid="stMetricContainer"] {
        background: #ffffff;
        padding: 1rem;
        border: 1px solid #e0e0e0;
    }
    
    [data-testid="stMetricLabel"] {
        font-size: 0.875rem;
        font-weight: normal;
        color: #666666;
    }
    
    [data-testid="stMetricValue"] {
        font-size: 1.75rem;
        font-weight: bold;
        color: #d32f2f;
        margin-top: 0.25rem;
    }
    
    /* ============================================
       BUTTONS - Red Primary
       ============================================ */
    .stButton > button:not([key^="nav_"]) {
        background: #d32f2f;
        color: white;
        border: none;
        padding: 0.5rem 1.5rem;
        font-weight: normal;
        font-size: 0.95rem;
        border-radius: 4px;
        cursor: pointer;
    }
    
    .stButton > button:not([key^="nav_"]):hover {
        background: #b71c1c;
    }
    
    .stDownloadButton > button {
        background: #d32f2f;
    }
    
    .stDownloadButton > button:hover {
        background: #b71c1c;
    }
    
    /* ============================================
       INPUTS - Clean Style
       ============================================ */
    .stTextInput > div > div > input,
    .stSelectbox > div > div > select {
        background: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 4px;
        padding: 0.5rem;
        font-size: 0.95rem;
        color: #000000;
    }
    
    .stTextInput > div > div > input:focus,
    .stSelectbox > div > div > select:focus {
        border-color: #d32f2f;
        outline: none;
    }
    
    [data-testid="stFileUploader"] {
        background: #ffffff;
        border: 1px dashed #e0e0e0;
        border-radius: 4px;
        padding: 1.5rem;
    }
    
    [data-testid="stFileUploader"]:hover {
        border-color: #d32f2f;
    }
    
    /* ============================================
       TABLES - Clean Style
       ============================================ */
    .stDataFrame {
        border: 1px solid #e0e0e0;
    }
    
    .stDataFrame thead tr th {
        background: #fafafa;
        color: #000000;
        font-weight: bold;
        padding: 0.75rem;
        text-align: left;
        border-bottom: 1px solid #e0e0e0;
        font-size: 0.875rem;
    }
    
    .stDataFrame tbody tr:hover {
        background: #f5f5f5;
    }
    
    .stDataFrame tbody tr td {
        padding: 0.75rem;
        border-bottom: 1px solid #f0f0f0;
        color: #333333;
    }
    
    /* ============================================
       EXPANDERS - Clean Style
       ============================================ */
    .streamlit-expanderHeader {
        background: #ffffff;
        border: 1px solid #e0e0e0;
        border-radius: 4px;
        padding: 0.75rem 1rem;
        font-weight: bold;
        color: #000000;
        font-size: 1rem;
    }
    
    .streamlit-expanderHeader:hover {
        background: #fafafa;
    }
    
    .streamlit-expanderContent {
        background: #ffffff;
        border: 1px solid #e0e0e0;
        border-top: none;
        border-radius: 0 0 4px 4px;
        padding: 1rem;
    }
    
    /* ============================================
       ALERTS - Red Border Left
       ============================================ */
    .stAlert {
        border-left: 4px solid #d32f2f;
        border-top: 1px solid #e0e0e0;
        padding: 1rem 1.5rem;
        background: #ffffff;
    }
    
    /* ============================================
       PROGRESS & SPINNER
       ============================================ */
    .stProgress > div > div > div {
        background: #d32f2f;
    }
    
    .stSpinner > div {
        border-color: #d32f2f;
        border-top-color: transparent;
    }
    
    /* ============================================
       JSON DISPLAY
       ============================================ */
    .stJson {
        background: #fafafa;
        border: 1px solid #e0e0e0;
        border-radius: 4px;
        padding: 1rem;
        font-family: 'Courier New', monospace;
        font-size: 0.875rem;
    }
</style>
""", unsafe_allow_html=True)

# ==================================================
# INTERNAL IMPORTS
# ==================================================
from utils.pipeline import full_pipeline
from utils.explain import explain_prediction
from utils.rough_predict import load_models
from utils.qc import compute_pca, plot_density
from utils.markers import load_tier_markers
from utils.concordance import marker_shap_concordance
from utils.report import generate_pdf_report
from utils.export import export_results_zip

# ==================================================
# CUSTOM NAVIGATION BAR
# ==================================================
def render_navbar():
    """Render SwissDock-style navigation bar"""
    
    # Header
    st.markdown("""
    <div class="nav-container">
        <div class="nav-header">
            <div class="nav-title">Tissue-Aware RNA-seq Normalization Tool</div>
            <div class="nav-subtitle">Predict tissue identity and apply QSmooth normalization</div>
        </div>
        <div class="nav-buttons-row">
    """, unsafe_allow_html=True)
    
    # Navigation buttons
    nav_items = [
        {"id": "Upload", "label": "Upload", "icon": "📤"},
        {"id": "Summary", "label": "Summary", "icon": "📊"},
        {"id": "QC & Validation", "label": "QC", "icon": "✓"},
        {"id": "Biological Explanation", "label": "Explain", "icon": "🔬"},
        {"id": "Report & Export", "label": "Export", "icon": "📦"}
    ]
    
    cols = st.columns(len(nav_items))
    clicked_section = None
    
    for idx, item in enumerate(nav_items):
        with cols[idx]:
            button_text = f"{item['icon']}\n{item['label']}"
            if st.button(button_text, key=f"nav_{item['id']}", width='stretch'):
                clicked_section = item["id"]
    
    st.markdown('</div></div>', unsafe_allow_html=True)
    
    return clicked_section

# Initialize section
if 'current_section' not in st.session_state:
    st.session_state.current_section = "Upload"

# Render navigation
clicked = render_navbar()
if clicked:
    st.session_state.current_section = clicked
    st.rerun()

# Section selection (hidden but functional)
section = st.radio(
    "Navigation Section",
    ["Upload", "Summary", "QC & Validation", "Biological Explanation", "Report & Export"],
    index=["Upload", "Summary", "QC & Validation", "Biological Explanation", "Report & Export"].index(st.session_state.current_section) if st.session_state.current_section in ["Upload", "Summary", "QC & Validation", "Biological Explanation", "Report & Export"] else 0,
    label_visibility="collapsed",
    key="section_selector"
)

st.session_state.current_section = section

# ==================================================
# LOAD MODELS (ONCE)
# ==================================================
@st.cache_resource
def load_all_models():
    return load_models()

lr_model, rf_model, label_encoder = load_all_models()

# ==================================================
# UI SECTIONS
# ==================================================
def show_upload_ui():
    st.markdown("""
    <div class="content-section">
        <h1>1 - Submit RNA-seq Expression Matrix</h1>
        <p style="margin-bottom: 1rem;">
            <em>Don't know where to start?</em> Upload your expression matrix file (CSV, Parquet, or H5 format) 
            or provide a URL to your dataset.
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Upload local expression matrix",
        type=["csv", "csv.gz", "parquet", "h5"],
        help="Select a local file. Supported formats: CSV, CSV.GZ, Parquet, H5"
    )

    st.markdown("""
    <p style="margin: 0.5rem 0; color: #666; font-style: italic;">. . . or upload a CSV file, Parquet file, or H5 file</p>
    """, unsafe_allow_html=True)

    url = st.text_input(
        "Or paste dataset URL",
        placeholder="https://myserver.edu/rnaseq_expression.parquet",
        help="Enter a direct URL to your expression matrix file"
    )

    st.markdown("""
    <p style="margin-top: 1rem; color: #666; font-size: 0.9rem;">
        Please provide a file containing expression data with genes as rows and samples as columns, 
        or samples as rows and genes as columns. The tool will auto-detect the orientation.
    </p>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div style="border-left: 4px solid #d32f2f; border-top: 1px solid #e0e0e0; padding: 1rem 1.5rem; margin-top: 1.5rem; background: #ffffff;">
        <p style="margin-bottom: 0.5rem; font-weight: bold;">Data handling policy</p>
        <ul style="margin-left: 1.5rem; line-height: 1.8; color: #333;">
            <li>Large files should be uploaded via URL for optimal performance</li>
            <li>No data is stored permanently on our servers</li>
            <li>Secure in-memory processing only</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

    if uploaded_file:
        return uploaded_file
    if url.strip():
        return url
    return None


def show_summary(result):
    st.markdown("""
    <div class="content-section">
        <h1>2 - Dataset Summary</h1>
    </div>
    """, unsafe_allow_html=True)
    
    c1, c2, c3 = st.columns(3)
    
    with c1:
        st.metric("Samples", f"{result['normalized'].shape[0]:,}")
    
    with c2:
        st.metric("Genes", f"{result['normalized'].shape[1]:,}")
    
    with c3:
        unique_tissues = result["predictions"]["tissue"].nunique()
        st.metric("Tissue Types", unique_tissues)

    st.markdown("""
    <hr style="border: none; height: 1px; background: #e0e0e0; margin: 1.5rem 0;">
    <h2>Tissue Predictions</h2>
    """, unsafe_allow_html=True)
    
    st.dataframe(result["predictions"], width='stretch')


def show_qc(result):
    st.markdown("""
    <div class="content-section">
        <h1>3 - Quality Control & Validation</h1>
    </div>
    """, unsafe_allow_html=True)
    
    with st.expander("QC Metrics", expanded=True):
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Mean Raw Variance", f"{result['qc']['mean_raw_gene_variance']:.4f}")
        
        with col2:
            st.metric("Mean Normalized Variance", f"{result['qc']['mean_norm_gene_variance']:.4f}")
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("**Full QC Metrics:**", unsafe_allow_html=True)
        st.json(result["qc"])

    st.markdown("""
    <hr style="border: none; height: 1px; background: #e0e0e0; margin: 1.5rem 0;">
    """, unsafe_allow_html=True)

    with st.expander("Expression Density (Raw vs Normalized)", expanded=False):
        fig = plot_density(result["raw"], result["normalized"])
        st.pyplot(fig)

    st.markdown("""
    <hr style="border: none; height: 1px; background: #e0e0e0; margin: 1.5rem 0;">
    """, unsafe_allow_html=True)

    with st.expander("PCA Visualization (All Genes)", expanded=False):
        pca_df = compute_pca(result["normalized"])
        pca_df["tissue"] = result["predictions"]["tissue"]

        fig, ax = plt.subplots(figsize=(10, 8))
        for t in pca_df["tissue"].unique():
            sub = pca_df[pca_df["tissue"] == t]
            ax.scatter(sub["PC1"], sub["PC2"], label=t, alpha=0.7, s=50)

        ax.set_xlabel("PC1", fontsize=12, fontweight=600)
        ax.set_ylabel("PC2", fontsize=12, fontweight=600)
        ax.legend(fontsize=9, frameon=True)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)


def show_explainability(result):
    st.markdown("""
    <div class="content-section">
        <h1>4 - Biological Explainability</h1>
    </div>
    """, unsafe_allow_html=True)
    
    sample_id = st.selectbox(
        "Select sample",
        result["normalized"].index,
        help="Choose a sample to analyze its tissue prediction"
    )

    if st.button("Explain Prediction"):
        try:
            with st.spinner("Analyzing sample prediction..."):
                expr = result["normalized"].loc[sample_id]
                pred = result["predictions"].loc[sample_id]

                explain_df, summary = explain_prediction(
                    model=rf_model,
                    sample_expr=expr,
                    tissue=pred["tissue"]
                )

                st.markdown("""
                <hr style="border: none; height: 1px; background: #e0e0e0; margin: 1.5rem 0;">
                <h2>Explanation Summary</h2>
                """, unsafe_allow_html=True)
                st.json(summary)

                st.markdown("""
                <hr style="border: none; height: 1px; background: #e0e0e0; margin: 1.5rem 0;">
                <h2>Top Contributing Genes</h2>
                """, unsafe_allow_html=True)
                st.dataframe(explain_df, width='stretch')

                marker_set = load_tier_markers(pred["tissue"], "tier_A")
                shap_genes = set(explain_df["gene"].head(20))
                score = marker_shap_concordance(shap_genes, marker_set)
                
                col1, col2 = st.columns(2)
                with col1:
                    st.metric("Marker–SHAP Concordance", f"{score:.3f}")
                
                with col2:
                    st.metric("Predicted Tissue", pred["tissue"], delta=f"Confidence: {pred['confidence']:.2f}")

                st.markdown("""
                <hr style="border: none; height: 1px; background: #e0e0e0; margin: 1.5rem 0;">
                <h2>SHAP Feature Importance</h2>
                """, unsafe_allow_html=True)
                
                shap_exp = shap.Explanation(
                    values=explain_df["shap_value"].values,
                    data=explain_df["expression"].values,
                    feature_names=explain_df["gene"].values
                )
                st.pyplot(shap.plots.bar(shap_exp, show=False))
        except Exception as e:
            st.error(f"Error generating explanation: {str(e)}")
            st.info("Please ensure the model and data are properly loaded.")


def show_export(result):
    st.markdown("""
    <div class="content-section">
        <h1>5 - Report & Export</h1>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.download_button(
            "Download CSV",
            result["normalized"].to_csv().encode(),
            file_name="qsmooth_normalized.csv",
            width='stretch'
        )

    with col2:
        if st.button("Generate PDF", width='stretch'):
            with tempfile.TemporaryDirectory() as tmp:
                pdf_path = Path(tmp) / "RNAseq_Report.pdf"
                generate_pdf_report(
                    out_path=pdf_path,
                    figures=[],
                    summary_text=[
                        f"Samples: {result['normalized'].shape[0]}",
                        f"Genes: {result['normalized'].shape[1]}"
                    ]
                )
                st.download_button(
                    "Download PDF",
                    data=open(pdf_path, "rb").read(),
                    file_name="RNAseq_Report.pdf",
                    width='stretch'
                )

    with col3:
        if st.button("Generate ZIP", width='stretch'):
            with tempfile.TemporaryDirectory() as tmp:
                zip_path = Path(tmp) / "RNAseq_Results.zip"
                export_results_zip(
                    zip_path=zip_path,
                    normalized_df=result["normalized"],
                    predictions_df=result["predictions"],
                    qc_metrics=result["qc"],
                    figure_paths=[],
                    pdf_path=None
                )
                st.download_button(
                    "Download ZIP",
                    data=open(zip_path, "rb").read(),
                    file_name="RNAseq_TissueAware_Results.zip",
                    width='stretch'
                )

# ==================================================
# 🚀 MAIN CONTROLLER
# ==================================================
result = st.session_state.get("result")

if section == "Upload":
    source = show_upload_ui()

    if source:
        progress_bar = st.progress(0)
        status_text = st.empty()

        def progress_callback(p, msg):
            progress_bar.progress(int(p * 100))
            status_text.text(msg)

        with st.spinner("Processing RNA-seq dataset..."):
            result = full_pipeline(source, progress_callback=progress_callback)
            st.session_state["result"] = result
            st.session_state.pop("pdf_bytes", None)
            st.session_state.pop("zip_bytes", None)

        progress_bar.empty()
        status_text.empty()
        st.markdown("""
        <div style="border-left: 4px solid #d32f2f; border-top: 1px solid #e0e0e0; padding: 1rem 1.5rem; background: #ffffff;">
            <p style="margin: 0; font-weight: bold;">Pipeline completed successfully!</p>
            <p style="margin-top: 0.5rem; margin-bottom: 0; color: #666;">
                Navigate to other sections to explore your results.
            </p>
        </div>
        """, unsafe_allow_html=True)

elif result is not None:
    if section == "Summary":
        show_summary(result)
    elif section == "QC & Validation":
        show_qc(result)
    elif section == "Biological Explanation":
        show_explainability(result)
    elif section == "Report & Export":
        show_export(result)
else:
    st.markdown("""
    <div style="text-align: center; padding: 3rem 2rem; color: #666;">
        <p style="font-size: 1.1rem;">Upload a dataset to begin.</p>
    </div>
    """, unsafe_allow_html=True)
