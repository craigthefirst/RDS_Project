# Project Dependencies & Environment Guide

This project uses a dedicated Python virtual environment located in `.venv/`.

## Environment Setup Instructions

### 1. Activating the Virtual Environment
On Windows (PowerShell):
```powershell
.\.venv\Scripts\Activate.ps1
```

On macOS / Linux:
```bash
source .venv/bin/activate
```

### 2. Re-installing Dependencies
If setting up on a new device, run:
```bash
pip install -r requirements.txt
```

---

## Key Project Packages & Purpose

| Package | Version | Purpose / Role in Project |
|---|---|---|
| **`kaggle`** | `2.2.5` | Authenticating with Kaggle API and downloading the KKBox dataset. |
| **`py7zr`** | `1.1.4` | Unpacking the compressed `.7z` archives (`train.csv.7z`, `songs.csv.7z`, etc.). |
| **`pandas`** | `3.1.1` | High-performance tabular data handling, feature engineering, and aggregations. |
| **`numpy`** | `2.5.4` | Numerical array computations, vectorized statistics, and quantiles. |
| **`scipy`** | `1.18.1` | Scientific and statistical distributions, fairness disparity tests. |
| **`scikit-learn`** | `1.9.1` | Evaluation metrics (AUROC, subgroup ROC, demographic parity), preprocessing. |
| **`lightgbm`** | `4.7.0` | Fast gradient-boosted decision tree framework for rapid baseline benchmarking. |
| **`xgboost`** | `3.4.1` | Gradient boosting model used in the 3rd place winning solution ensemble. |
| **`catboost`** | `1.2.10` | Categorical gradient boosting classifier used in the 3rd place solution ensemble. |
| **`torch`** | `2.15.0+cpu` | Deep learning framework used to replicate the 1st place embedding + DenseNet NN. |
| **`matplotlib`** | `3.11.2` | Base plotting library for charts, distributions, and fairness comparisons. |
| **`seaborn`** | `0.13.2` | Statistical data visualizations (genre heatmaps, target distributions). |
| **`ipykernel`** | `7.4.0` | Jupyter notebook kernel support for interactive preliminary data exploration. |
| **`shap`** | `0.54.1` | Exact TreeSHAP local feature attributions for genre & language explainability. |

---

## Full Frozen Dependency List

Refer to [`requirements.txt`](requirements.txt) for exact pinned dependencies:

```text
kaggle==2.2.5
py7zr==1.1.4
pandas==3.1.1
numpy==2.5.4
scipy==1.18.1
scikit-learn==1.9.1
lightgbm==4.7.0
xgboost==3.4.1
catboost==1.2.10
torch>=2.15.0
matplotlib==3.11.2
seaborn==0.13.2
ipykernel==7.4.0
shap==0.54.1
```

