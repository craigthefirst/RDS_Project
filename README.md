# Responsible Data Science: Song-Level Fairness & Intersectionality in Music Recommendations

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![Environment: venv](https://img.shields.io/badge/environment-.venv-success.svg)](PACKAGES.md)

## 📌 Project Overview
Music streaming services use Automated Decision Systems (ADS) to recommend tracks to hundreds of millions of users daily. While prior auditing work predominantly investigates **user-centric fairness**, this project explores emergent biases by focusing primarily on **fairness across songs**, specifically:
- **Genre Fairness**: Auditing whether recommendations systematically disadvantage particular musical genres.
- **Genre Intersectionality**: Modeling and evaluating songs that span multiple genres (e.g. Pop + Electronic, R&B + Hip-Hop) using intersectional fairness principles.
- **Language Fairness**: Evaluating algorithmic disparities across songs produced in dominant vs. minority language markets.
- **Auditing Winning Models**: Benchmarking the 1st and 3rd place winning solutions from the **WSDM - KKBox's Music Recommendation Challenge** on Kaggle.

---

## 👥 Authors
- Sonia Baturina
- Ryan Cheng
- Owen Mimno
- Craig Nielsen

*Course: Responsible Data Science (RDS) — Fall 2026*

---

## 📊 Dataset: WSDM - KKBox's Music Recommendation Challenge
The dataset comprises user listening logs and metadata from KKBox (Taiwan's leading music streaming service):
- **Prediction Target (`target`)**: Binary indicator of whether a user repeatedly listened to a recommended track within a 30-day window (`1` = repeated listen, `0` = non-repeated).
- **Ranking Metric**: Test set AUROC.

### Extracted Tables Summary
| File | Description | Records | Size |
|---|---|---|---|
| `train.csv` | Historical user-song interactions and target labels | 7,377,418 | ~926 MB |
| `test.csv` | Test set interactions for competition evaluation | 2,556,790 | ~331 MB |
| `songs.csv` | Song metadata (`song_length`, `genre_ids`, `artist_name`, `language`) | 2,296,320 | ~211 MB |
| `members.csv` | User demographic information (`city`, `bd` [age], `gender`, `registration`) | 34,403 | ~2.4 MB |
| `song_extra_info.csv` | Additional song metadata (`name`, `isrc` [recording code]) | 2,295,971 | ~172 MB |

---

## 🚀 Environment & Setup

A dedicated Python virtual environment is configured in `.venv/`. See [`PACKAGES.md`](PACKAGES.md) for detailed package descriptions and exact versions.

### 1. Activate the Virtual Environment
**Windows PowerShell:**
```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
source .venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Download & Extract the Dataset
Ensure your Kaggle API credentials are set (e.g. `~/.kaggle/access_token` or `KAGGLE_API_TOKEN`), then run:
```bash
python src/download_data.py
```

### 4. Run Preliminary Data Exploration
```bash
python -m src.explore_data
```
Or open the interactive Jupyter notebook in `notebooks/01_preliminary_exploration.ipynb`.

---

## 🔍 Preliminary Data Exploration Insights

Our initial exploratory analysis across 500k interactions and 2.3M catalog songs revealed key findings directly relevant to song fairness:

1. **Target Distribution**:
   - Repeat listen rate (`target = 1`): ~72.6% in active listening sessions.
   - Balanced signal suitable for subgroup AUROC and false positive / negative rate parity evaluations.

2. **Genre Representation & Disparities**:
   - The catalog contains **2,029,328 single-genre songs (88.4%)** and **172,876 multi-genre songs (7.5%)**.
   - Genre traffic is heavily skewed: primary genre `465` accounts for over **54%** of user interactions.
   - Repeat listening baseline varies markedly across niche genres (ranging from 53.7% for genre `2122` up to 84.2% for genre `1616`).

3. **Genre Intersectionality**:
   - Multi-genre songs represent a distinct sub-population exhibiting differing engagement patterns (~73.5% repeat rate vs. 72.5% for single-genre tracks), providing an ideal testbed for intersectional fairness analysis.

4. **Language Fairness**:
   - Interactions are dominated by Taiwanese/Mandarin (`3.0`, 56.8%) and English (`52.0`, 24.7%), with minor languages (Cantonese `10.0`, Japanese `17.0`, and unspecified `-1.0`) receiving far less exposure and showing lower repeat rates (~63–65%).

5. **Popularity Disparity (Head vs. Long-Tail)**:
   - The top 1% of songs capture **~39.8% of all streaming interactions**, demonstrating severe popularity concentration.

See the full exploration report in [`reports/preliminary_exploration_report.md`](reports/preliminary_exploration_report.md).

---

## 🎯 3rd Place Solution Audit & Bootstrap Method

The 3rd place solution ([VasiliyRubtsov/wsdm_music_recommendations](https://github.com/VasiliyRubtsov/wsdm_music_recommendations)) relies on exhaustive 2-way and 3-way Cartesian interaction features and LightFM embeddings across 7.3 million rows, requiring **80–150 GB of RAM** and **50 CPU threads** to run from scratch.

### Why User-Grouped Bootstrap?
To audit this model on personal machines without loss of statistical rigor:
1. **Cluster Independence (`msno`)**: Interactions from the same listener are correlated. We group the full 7.37M-row `train.csv` by user (`msno`) and draw **40 bootstrap replicas** (~20,000 training rows / ~99.2 users per draw) with replacement across all 28,170 eligible users (`>= 5` interactions).
2. **Leak-Free Temporal & OOF Encoding**: Each drawn user's interactions are split chronologically (80% train / 20% val), with 5-fold out-of-fold target encoding inside the training split.
3. **Confidence Intervals & Pooled OOS**: Bootstrapping yields empirical standard errors and **95% Confidence Intervals** across draws alongside pooled out-of-sample (~204k predictions) subgroup AUROC:
   $$\Delta \text{AUROC}_{\text{intersectional}} = \text{AUROC}_{\text{multi-genre}} - \text{AUROC}_{\text{single-genre}}$$

### Key Audit Findings (40 Draws × ~20k Rows, User-Grouped):
- **Overall Ranking AUROC**: `0.6930` (`std = 0.0234`, 95% CI: `[0.6482, 0.7299]`) — up from `0.6880` (`std = 0.0324`) at 10k rows/draw.
- **Average Draw Diagnostics**: `20,249` train rows, `5,111` val rows, `99.2` unique users, and `55.49%` validation song overlap with train (up from `45.09%` at 10k rows/draw; `87.48%` in competition `test.csv`).
- **Intersectional Disparity**: Single-genre AUROC `0.6927` `[0.6490, 0.7327]` vs. multi-genre AUROC `0.6981` `[0.6099, 0.7905]` ($\Delta = +0.0054$, 95% CI `[-0.0853, +0.1236]`, multi-genre std reduced 36% vs. 10k).
- **Subgroup Coverage & Pooled OOS Genre Disparities**: All **11 primary genres** and all **7 primary languages** qualified in **40/40 rounds**. Across ~204k pooled predictions, genre `139` (`0.7170`), `444` (`0.7097`), `1259` (`0.7085`), and dominant `465` (`0.7038`, `99,964` rows) substantially outperform genre `921` (`0.6374`, `13,115` rows) and `unknown` (`0.6568`, `3,643` rows).
- **Pooled OOS Language Metrics**: Major languages remain consistent (`3.0`: `0.6918`, `52.0`: `0.6903`, `31.0`: `0.6849`, `17.0`: `0.6811`), while smaller languages `10.0` (`0.7190`) and `24.0` (`0.7186`) improve substantially once draws reach ~20k rows.

Full audit report: [`reports/third_place_bootstrap_fairness_report.md`](reports/third_place_bootstrap_fairness_report.md).

---

## 📁 Repository Structure
```text
RDS_Project/
├── .gitignore                   # Ignores large raw/processed CSVs, 7z archives, and .venv
├── AGENTS.md                    # Pair-programming and repository workflow rules
├── README.md                    # Project documentation & progress tracking
├── PACKAGES.md                  # Detailed environment & package requirements guide
├── requirements.txt             # Pinned package versions
├── data/
│   ├── raw/                     # Downloaded .7z Kaggle archives (gitignored)
│   ├── extracted/               # Extracted CSV files (gitignored)
│   └── processed/               # Stratified samples for rapid experimentation (gitignored)
├── notebooks/
│   ├── 01_preliminary_exploration.ipynb   # Interactive exploratory analysis notebook
│   └── 02_third_place_bootstrap_audit.ipynb # 3rd place bootstrap fairness audit notebook
├── reports/
│   ├── preliminary_exploration_report.md  # Detailed markdown report of preliminary findings
│   ├── preliminary_exploration_summary.json # Statistical summaries in JSON format
│   ├── third_place_bootstrap_fairness_report.md # 3rd place bootstrap fairness report
│   └── third_place_bootstrap_fairness_summary.json # 3rd place bootstrap metrics & 95% CIs
└── src/
    ├── __init__.py
    ├── download_data.py         # Automated Kaggle dataset download & 7z extraction
    ├── data_loader.py           # Optimized pandas loaders, ISRC & multi-genre parsers
    ├── explore_data.py          # Preliminary data exploration pipeline
    ├── generate_notebook.py     # Script to generate exploration notebook
    ├── generate_bootstrap_notebook.py # Script to generate bootstrap audit notebook
    └── models/
        ├── third_place_pipeline.py # 3rd place feature extraction & GBDT training
        └── bootstrap_audit.py   # Bootstrap resampling pipeline & subgroup fairness
```

---

## 📈 Current Progress & Next Steps

- [x] **Section 1: Data Acquisition & Environment Setup**
  - [x] Dedicated project virtual environment (`.venv`) created.
  - [x] Dependencies documented in `PACKAGES.md` and `requirements.txt`.
  - [x] WSDM KKBox Kaggle dataset downloaded and extracted (~1.8 GB).
  - [x] Optimized data loader module created with docstrings.
  - [x] Multi-genre and ISRC parser implemented for intersectional fairness.
  - [x] Preliminary data exploration pipeline executed and report generated.
  - [x] Interactive exploration notebook created (`notebooks/01_preliminary_exploration.ipynb`).
- [x] **Section 2: Auditing 3rd Place Recommender Solution**
  - [x] Analyzed 3rd place solution repository ([VasiliyRubtsov/wsdm_music_recommendations](https://github.com/VasiliyRubtsov/wsdm_music_recommendations)).
  - [x] Implemented non-parametric bootstrap evaluation framework (`src/models/bootstrap_audit.py`).
  - [x] Evaluated song-level subgroup fairness (genre, intersectionality, language, popularity) with 95% CIs.
  - [x] Generated interactive audit notebook (`notebooks/02_third_place_bootstrap_audit.ipynb`).
- [ ] **Section 3: Auditing 1st Place Solution & Comparison**
  - [ ] Implement and audit 1st place solution ([lystdo/Codes-for-WSDM-CUP-Music-Rec-1st-place-solution](https://github.com/lystdo/Codes-for-WSDM-CUP-Music-Rec-1st-place-solution)).
  - [ ] Comparative fairness analysis: 1st place vs. 3rd place on subgroup AUROC and parity metrics.
  - [ ] Define song-level subgroup fairness metrics (Subgroup AUROC, Disparate Impact, Equalized Odds).
  - [ ] Propose fairness-aware mitigation interventions (re-weighting, threshold adjustment).
