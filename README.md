# 🧬 Tissue-Aware RNA-seq Normalization Tool

> **Predict tissue identity** from bulk RNA-seq expression data and apply **QSmooth normalization** with biological validation using tiered marker genes.

---

## 📋 Overview

This tool converts a raw RNA-seq expression matrix (TPM/FPKM/counts) into a tissue-aware, QSmooth-normalized dataset with:

- **Automatic tissue prediction** using a trained Logistic Regression classifier
- **Confidence scoring** via Random Forest ensemble
- **QSmooth normalization** grouped by predicted tissue identity
- **Quality control metrics** (variance reduction, zero fractions, PCA)
- **Biological validation** with tiered marker genes (Tier A/B/C) and tau-specificity bins

---

## 🏗️ Project Structure

```
RNAseq_TissueAware_Tool/
│
├── run_tool.py              ← 🚀 CLI entry point (START HERE)
├── inference.py             ← 🧠 Core inference engine
├── app.py                   ← ☁️  Streamlit web UI
├── config.yaml              ← ⚙️  Configuration
├── requirements.txt         ← 📦 Python dependencies
├── run_qsmooth.R            ← 📊 R script for QSmooth
│
├── models/                  ← 🤖 Trained models
│   ├── lr_tissue_model.joblib
│   ├── rf_confidence_model.joblib
│   └── label_encoder.joblib
│
├── markers/                 ← 🧬 Tiered marker gene sets
│   ├── tier_A/              (54 tissues)
│   ├── tier_B/              (54 tissues)
│   └── tier_C/              (54 tissues)
│
├── tau_bins/                ← 📐 Tissue-specificity bins
│   ├── tau_bin_tau_eq_1.csv
│   ├── tau_bin_tau_0p99_0p95.csv
│   ├── tau_bin_tau_0p94_0p90.csv
│   ├── tau_bin_tau_0p89_0p80.csv
│   └── tau_bin_tau_0p79_0p70.csv
│
└── utils/                   ← 🔧 Pipeline modules
    ├── io.py                   (load & validate input)
    ├── normalization_detect.py (detect RAW/TPM/LOG)
    ├── transform.py            (log2 transform)
    ├── scaling.py              (z-score scaling)
    ├── rough_predict.py        (tissue prediction)
    ├── confidence_rf.py        (confidence refinement)
    ├── grouping.py             (QSmooth group builder)
    ├── qsmooth_runner.py       (R subprocess)
    ├── pipeline_qsmooth.py     (QSmooth orchestration)
    ├── pipeline.py             (full pipeline)
    ├── qc.py                   (QC metrics & PCA)
    ├── markers.py              (marker gene loader)
    ├── marker_validation.py    (tier overlap validation)
    ├── tau_enrichment.py       (tau bin enrichment)
    ├── explain.py              (SHAP explainability)
    ├── concordance.py          (SHAP–marker concordance)
    ├── report.py               (PDF report generator)
    └── export.py               (ZIP bundler)
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

**R dependency** (required for QSmooth normalization):
```r
# In R console:
if (!require("BiocManager")) install.packages("BiocManager")
BiocManager::install("qsmooth")
```

### 2. Run via Command Line

```bash
# Basic run
python run_tool.py --input your_data.csv --output results/

# With custom confidence threshold
python run_tool.py --input your_data.csv --output results/ --confidence 0.90

# Prediction only (skip QSmooth — no R needed)
python run_tool.py --input your_data.csv --output results/ --skip-qsmooth

# From URL
python run_tool.py --input https://server.edu/expr.parquet --output results/

# Full bundle with ZIP
python run_tool.py --input your_data.csv --output results/ --zip -v
```

### 3. Run via Streamlit (Web UI)

```bash
streamlit run app.py
```

---

## 📥 Input Format

Your input file should be:

| Requirement          | Details                                    |
|----------------------|--------------------------------------------|
| **Format**           | CSV, TSV, CSV.GZ, Parquet, or HDF5         |
| **Rows**             | Genes (Ensembl IDs, e.g., `ENSG00000...`)  |
| **Columns**          | Samples                                    |
| **Values**           | TPM, FPKM, or raw counts                   |
| **Index column**     | First column = gene IDs                    |
| **Missing values**   | Auto-filled with 0                         |

**Example:**

```csv
,Sample_1,Sample_2,Sample_3
ENSG00000000003,15.23,22.41,8.77
ENSG00000000005,0.00,1.23,0.45
ENSG00000000419,88.12,91.34,76.55
```

> **Note:** The tool auto-detects orientation and transposes if needed (genes >> samples).

---

## 📤 Output Files

| File                          | Description                                |
|-------------------------------|--------------------------------------------|
| `normalized_expression.csv`   | QSmooth-normalized expression matrix       |
| `tissue_predictions.csv`      | Predicted tissue + confidence per sample   |
| `qc_metrics.json`             | Quality control statistics                 |
| `density_plot.png`            | Expression density before vs after QSmooth |
| `pca_plot.png`                | PCA plot colored by predicted tissue       |
| `run_log.txt`                 | Timestamped execution log                  |
| `results.zip`                 | All outputs bundled (with `--zip`)         |

---

## 🔬 Pipeline Stages

```
Input (TPM.csv)
    │
    ▼
┌───────────────────────┐
│  1. Load & Validate   │   Auto-detect format, clean NaNs, orient matrix
└───────────┬───────────┘
            ▼
┌───────────────────────┐
│  2. Detect Norm Type  │   RAW_COUNTS / TPM_OR_FPKM / LOG_TRANSFORMED
└───────────┬───────────┘
            ▼
┌───────────────────────┐
│  3. Log Transform     │   log2(x + 1) if not already log-scaled
└───────────┬───────────┘
            ▼
┌───────────────────────┐
│  4. Z-Score Scaling   │   Feature-wise standard scaling
└───────────┬───────────┘
            ▼
┌───────────────────────┐
│  5. Tissue Prediction │   LR classifier → tissue + confidence
└───────────┬───────────┘
            ▼
┌───────────────────────┐
│  6. QSmooth Grouping  │   High-confidence → tissue group, else UNCERTAIN
└───────────┬───────────┘
            ▼
┌───────────────────────┐
│  7. QSmooth (R)       │   Quantile normalization within tissue groups
└───────────┬───────────┘
            ▼
┌───────────────────────┐
│  8. QC Metrics        │   Variance reduction, zero fractions, PCA
└───────────┬───────────┘
            ▼
     Output Directory
```

---

## ⚙️ CLI Options

| Flag              | Default | Description                              |
|-------------------|---------|------------------------------------------|
| `--input` / `-i`  | —       | **(Required)** Input file path or URL    |
| `--output` / `-o` | —       | **(Required)** Output directory          |
| `--confidence`    | `0.95`  | Tissue grouping confidence threshold     |
| `--skip-qsmooth`  | `false` | Skip QSmooth (prediction-only mode)      |
| `--skip-plots`    | `false` | Skip plot generation                     |
| `--zip`           | `false` | Bundle outputs into ZIP                  |
| `-v` / `--verbose`| `false` | Enable debug logging                     |

---

## 🧬 Programmatic Usage

```python
from inference import TissueAwareInference

# Initialize engine
engine = TissueAwareInference(confidence_threshold=0.95)

# Full pipeline
result = engine.run("my_data.csv")

# Access results
print(result["predictions"])       # tissue + confidence
print(result["normalized"].head()) # normalized expression
print(result["qc"])                # QC metrics

# Quick prediction only (no QSmooth)
predictions = engine.predict_only("my_data.csv")
```

---

## 📜 License

This tool is part of ongoing bioinformatics research. Please cite appropriately if used in publications.

---

## 👤 Author

**Nithiyanandam M**
Tissue-Aware RNA-seq Normalization Project
