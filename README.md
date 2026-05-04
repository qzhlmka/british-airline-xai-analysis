# British Airways Reviews — Aspect-Based XAI Analysis

An end-to-end NLP + Explainable AI pipeline that analyses ~3,700 British Airways customer reviews across six service aspects using LIME, SHAP, and an attention mechanism.

---

## Project Structure

```
BA_XAI_Analysis/
├── ba_xai_analysis.py       # Local CPU script (run directly with Python)
├── ba_xai_analysis.ipynb    # Google Colab notebook (run cell by cell)
├── data/
│   └── BA_AirlineReviews.csv   ← place your dataset here (not committed)
├── outputs/                 # Generated plots and CSV (auto-created on run)
│   ├── ba_eda_plots.png
│   ├── ba_lime_plots.png
│   ├── ba_shap_plots.png
│   ├── ba_shap_crossaspect_heatmap.png
│   ├── ba_attention_plots.png
│   ├── ba_aspect_summary.csv
│   └── ba_rating_scatter.png
├── requirements.txt
└── README.md
```

---

## Pipeline Overview

| Section | Description |
|---------|-------------|
| 1 | Data loading & cleaning (missing values, deduplication, type coercion) |
| 2 | Exploratory data analysis (rating distributions, correlations, word frequencies) |
| 3 | NLTK text preprocessing (tokenisation, stopword removal, lemmatisation) |
| 4 | TF-IDF + Logistic Regression classifier per aspect (binary: good/poor) |
| 5 | **LIME** — local word-level explanations per aspect (3 examples each) |
| 6 | **SHAP** — global feature importance via coefficient-based method |
| 7 | **Attention** — lightweight PyTorch model with 6 learnable aspect queries |
| 8 | Summary CSV + OverallRating vs aspect scatter plots |

### Aspects analysed
- SeatComfort
- CabinStaffService
- Food&Beverages
- InflightEntertainment
- ValueForMoney
- Wifi&Connectivity

---

## Setup

### Option A — Run locally

```bash
pip install -r requirements.txt
```

Place `BA_AirlineReviews.csv` inside the `data/` folder, then:

```bash
python ba_xai_analysis.py
```

Runs in ~40 seconds on a standard CPU. All outputs saved to `outputs/`.

### Option B — Google Colab

1. Upload `ba_xai_analysis.ipynb` to [colab.research.google.com](https://colab.research.google.com)
2. Upload `BA_AirlineReviews.csv` when prompted (or mount Google Drive)
3. Run all cells top to bottom

---

## Output Files

| File | Contents |
|------|----------|
| `ba_eda_plots.png` | EDA dashboard (8 subplots) |
| `ba_lime_plots.png` | LIME word-weight bar charts per aspect |
| `ba_shap_plots.png` | SHAP global feature importance per aspect |
| `ba_shap_crossaspect_heatmap.png` | Top-50 words × all aspects heatmap |
| `ba_attention_plots.png` | Aspect-query attention heatmaps (5 examples) |
| `ba_aspect_summary.csv` | F1 scores + top SHAP words per aspect |
| `ba_rating_scatter.png` | OverallRating vs each aspect scatter plots |

---

## Requirements

- Python 3.9+
- See `requirements.txt` for full dependency list
