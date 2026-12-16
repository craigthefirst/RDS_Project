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

## 🏆 1st Place vs. 3rd Place Comparative Fairness Audit

The 1st place solution ([lystdo/Codes-for-WSDM-CUP-Music-Rec-1st-place-solution](https://github.com/lystdo/Codes-for-WSDM-CUP-Music-Rec-1st-place-solution)) decomposes `genre_ids` into `first_genre_id`, `second_genre_id`, `third_genre_id`, extracts ISRC country/year (`cc`, `yy`), computes user–song and user–artist truncated SVD factors, conditional user/song preference probabilities, sequential `before_`/`after_` listening context, and ensembles **LightGBM (0.6) + Embedding/DenseNet NN (0.4)**.

We ran a **40-draw paired user-grouped bootstrap audit** (`~20,000` train rows/draw) evaluating `1st_lgb`, `1st_nn` (PyTorch), `1st_ensemble`, and `3rd_place` on identical user draws:

- **Overall Ranking AUROC**:
  - `1st_ensemble`: **`0.7098 ± 0.0219`** (beats `3rd_place` `0.6940 ± 0.0239`, paired $\Delta = +0.0159$ `[−0.0022, +0.0350]`).
  - `1st_lgb`: **`0.7080 ± 0.0238`** | `1st_nn`: **`0.6845 ± 0.0199`**.
- **Null Handling Policy**: Zero mean/median imputation — unseen 3rd-place target-encoded groups use the original `-1.0` sentinel, continuous features in LightGBM preserve native `NaN`s, and the PyTorch NN pairs `StandardScaler` (fitted on valid entries) with post-scaling `0.0` sentinels and binary missingness flags (`NULLABLE_NN_CONT_COLS`).
- **Genre Fairness**: `1st_ensemble` lifts disadvantaged genre `921` (Soundtrack / OST, `13,115` OOS rows) by **`+0.0250`** (`0.6452 -> 0.6664`), though `921` still lags dominant `465` (Pop, `0.7169`) by `0.0505` AUROC. On sparse genre `958` (Classical), `1st_nn` (`0.6222`) lags `1st_lgb` (`0.7063`).
- **Intersectional Gap (Multi − Single)**: Near zero across models (`+0.0044` in `1st_ensemble`, `+0.0044` in `3rd_place`, `+0.0014` in `1st_nn`).
- **Popularity & Language**: `1st_ensemble` gains slightly more on Head songs (`+0.0189`) than Long-Tail songs (`+0.0148`), and elevates Japanese (`17.0`) by **`+0.0246`** (`0.6816 -> 0.7158`).
- **Saved Row-Level Test Predictions**: All `204,457` held-out test rows across the 40 paired draws (including `y_true`, `pred_1st_lgb`, `pred_1st_nn`, `pred_1st_ens`, `pred_3rd`, `genre_ids`, `primary_genre`, `is_multigenre`, `language`, `language_name`, `primary_genre_name`, `genre_names`, `song_train_count`, `is_head_song`, `source_type`, `weight`) are persisted in [`reports/paired_test_predictions.csv.gz`](reports/paired_test_predictions.csv.gz) (`12.62 MB`, loads in `<0.3s`) for instant downstream fairness analysis without re-training.

Full comparative report: [`reports/first_vs_third_place_fairness_report.md`](reports/first_vs_third_place_fairness_report.md).

---

## 🏷️ Semantic Recovery of Genre & Language IDs

Because KKBox anonymized `language` and `genre_ids`, [`src/semantics.py`](src/semantics.py) empirically recovers human-readable labels using ISRC country codes (`song_extra_info.csv`), Unicode title script distributions, and artist rosters (`songs.csv`):

- **Languages**: `3.0` → **Mandarin**, `52.0` → **English**, `31.0` → **Korean**, `17.0` → **Japanese**, `10.0` → **Taiwanese Hokkien** (`TW` ISRCs, Jody Jiang), `24.0` → **Cantonese** (`HK` ISRCs, Eason Chan / Beyond), `-1.0` → **Instrumental / Unspecified**, `59.0` → **SEA Regional Chinese**, `45.0` → **Thai**.
- **Key Genres**: `465` → **Pop**, `458` → **Mandopop**, `921` → **Soundtrack / OST** (`Various Artists` compilations — explaining why `921` consistently lags in artist-driven collaborative filtering), `1609` → **Electronic / Dance**, `444` → **K-Pop**, `1259` → **Hip-Hop / Rap**, `2022` → **Rock**, `359` → **Alternative / Indie**, `139` → **R&B / Soul**, `2122` → **Jazz / Easy Listening**, `786` → **New Age / Instrumental**, `958` → **Classical**, `437` → **J-Pop**, `451` → **Cantopop**, `2157` → **Taiwanese Hokkien Pop**, `1011` → **Country**.

Full evidence table: [`reports/semantic_id_mapping.md`](reports/semantic_id_mapping.md).

---

## 📁 Repository Structure
```text
RDS_Project/
├── .gitignore                   # Ignores large raw/processed CSVs, 7z archives, external/, and .venv
├── AGENTS.md                    # Pair-programming and repository workflow rules
├── PART2.md                     # Part 2 analysis: data collection, feature profiling, and system outputs
├── README.md                    # Project documentation & progress tracking
├── PACKAGES.md                  # Detailed environment & package requirements guide
├── requirements.txt             # Pinned package versions
├── data/
│   ├── raw/                     # Downloaded .7z Kaggle archives (gitignored)
│   ├── extracted/               # Extracted CSV files (gitignored)
│   └── processed/               # Stratified 100k sample + 40 saved bootstrap test feature splits (`bootstrap_test_set/`)
├── models/
│   └── bootstrap_draws/         # Saved 40-draw weights (`lgb_1st.joblib`, `nn_1st.pt`, `lgb_3rd.joblib`)
├── notebooks/
│   ├── 01_preliminary_exploration.ipynb    # Interactive exploratory analysis notebook
│   ├── 02_third_place_bootstrap_audit.ipynb # 3rd place bootstrap fairness audit notebook
│   ├── 03_first_vs_third_place_fairness.ipynb # 1st vs. 3rd place comparative audit notebook
│   ├── 04_shap_language_genre_explanations.ipynb # Executed bootstrap TreeSHAP language & genre attribution report
│   ├── 05_conformal_quantile_efficiency.ipynb # Executed Mondrian conformal prediction & quantile efficiency audit
│   ├── 06_subpopulation_accuracy_metrics.ipynb # Executed AUROC & Recall audit across languages & genres (both models)
│   ├── 07_fairness_selection_rate_fnr.ipynb   # Executed Selection Rate & False-Negative Rate fairness parity audit
│   ├── 08_feature_types_and_missingness.ipynb # Feature data type corrections & missing-value audit tables
│   └── 09_final_report_deliverables.ipynb    # Consolidated notebook generating ONLY Table 1 & Figures 1–9 from the Final Report
├── reports/
│   ├── preliminary_exploration_report.md
│   ├── preliminary_exploration_summary.json
│   ├── third_place_bootstrap_fairness_report.md
│   ├── third_place_bootstrap_fairness_summary.json
│   ├── first_vs_third_place_fairness_report.md
│   ├── first_vs_third_place_fairness_summary.json
│   ├── paired_test_predictions.csv.gz     # 204,457 row-level paired test predictions (12.62 MB)
│   ├── shap_test_explainability_summary.json      # Unlabeled test.csv TreeSHAP sums (100k rows)
│   ├── shap_bootstrap_explainability_summary.json # 40-draw AUROC-aligned TreeSHAP + 95% CIs (204,457 rows)
│   ├── conformal_quantile_efficiency_summary.json # 100-split user-disjoint Mondrian conformal audit (alpha=0.10)
│   ├── subpopulation_accuracy_summary.json # 40-draw subpopulation AUROC, Recall, Precision & FPR (both models)
│   ├── fairness_parity_summary.json     # 40-draw Selection Rate, FNR, FPR, Disparate Impact & EO parity gaps
│   ├── feature_types_and_missingness_report.md   # Consolidated deduplicated feature types & missing counts
│   ├── feature_types_and_missingness_overleaf.tex # Copy-paste Overleaf LaTeX booktabs table
│   ├── feature_types_and_missingness_summary.json # Machine-readable schema verification & missing-value stats
│   ├── semantic_id_mapping.md             # Empirical semantic labels for genre & language IDs
│   └── semantic_id_mapping.json           # Structured semantic evidence (ISRCs, artists, scripts)
└── src/
    ├── __init__.py
    ├── download_data.py         # Automated Kaggle dataset download & 7z extraction
    ├── data_loader.py           # Optimized & strictly-typed pandas loaders, ISRC & multi-genre parsers
    ├── explore_data.py          # Preliminary data exploration pipeline
    ├── feature_schema_audit.py  # Schema verification, float-to-int corrections & missingness audit
    ├── semantics.py             # Genre & language ID semantic decoder and evidence builder
    └── models/
        ├── __init__.py
        ├── first_place_pipeline.py # 1st place SVD, ISRC, sequence features, LGB & PyTorch NN
        ├── first_place_audit.py    # Paired 1st vs. 3rd place user-grouped bootstrap audit
        ├── third_place_pipeline.py # 3rd place feature extraction & GBDT training
        ├── bootstrap_audit.py      # User-grouped bootstrap resampling & subgroup fairness
        ├── shap_explainability.py  # Exact TreeSHAP attributions grouped by semantic language & genre
        ├── conformal_audit.py      # Group-conditional split conformal quantiles & efficiency metrics
        ├── subpopulation_accuracy_audit.py # Subpopulation AUROC, Recall, Precision, Accuracy & FPR audit
        └── fairness_parity_audit.py # Selection Rate (Demographic Parity) & FNR (Equal Opportunity) audit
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
  - [x] Interactive exploration notebook created (`notebooks/01_preliminary_exploration.ipynb`) with correlation matrices, semantic language/genre distributions, and 100% self-sufficient Google Colab compatibility.
- [x] **Section 2: Auditing 3rd Place Recommender Solution**
  - [x] Analyzed 3rd place solution repository ([VasiliyRubtsov/wsdm_music_recommendations](https://github.com/VasiliyRubtsov/wsdm_music_recommendations)).
  - [x] Implemented non-parametric bootstrap evaluation framework (`src/models/bootstrap_audit.py`).
  - [x] Evaluated song-level subgroup fairness (genre, intersectionality, language, popularity) with 95% CIs.
  - [x] Generated interactive audit notebook (`notebooks/02_third_place_bootstrap_audit.ipynb`).
- [x] **Section 3: Auditing 1st Place Solution & Comparison**
  - [x] Implemented 1st place LightGBM, PyTorch Embedding + DenseNet NN, and 0.6/0.4 ensemble (`src/models/first_place_pipeline.py`).
  - [x] Executed 40-draw paired user-grouped bootstrap comparison (`src/models/first_place_audit.py`).
  - [x] Generated comparative report (`reports/first_vs_third_place_fairness_report.md`) and notebook (`notebooks/03_first_vs_third_place_fairness.ipynb`).
- [x] **Part 2 Deliverable: ADS Data Profiling, Feature Statistics & Output Analysis**
  - [x] Authored comprehensive Part 2 report (`PART2.md`).
  - [x] Documented KKBox data source, collection timeframe, observation unit, and 30-day repeat-listening target.
  - [x] Formatted tabular feature profiles across all 5 tables (`train.csv`, `test.csv`, `songs.csv`, `members.csv`, `song_extra_info.csv`) including nulls, sentinels, and value distributions.
  - [x] Computed pairwise Pearson correlations and Cramér's V associations with target, identifying playback context and temporal drift.
  - [x] Analyzed continuous probability system outputs ($\hat{p} \in [0, 1]$), empirical distributions, ensembling effects, and ranking vs. thresholded interpretations.
- [x] **Section 4A: Local Shapley (TreeSHAP) Explainability for Language & Genre**
  - [x] Implemented exact TreeSHAP explainability pipeline (`src/models/shap_explainability.py`) across both unlabeled `test.csv` (`100k` rows) and the exact **40-draw user-grouped AUROC bootstrap** (`seed=42`, `204,457` OOS rows).
  - [x] Persisted all 40 bootstrap draws' model weights (`models/bootstrap_draws/round_01..40/` for `1st_lgb`, `1st_nn`, `3rd_place`) and featurized test sets (`data/processed/bootstrap_test_set/round_01..40/`) to eliminate cold-start retraining.
  - [x] Verified exact Shapley additivity (`max_additivity_error <= 2.93e-14`), checkpoint reload parity (`<= 5.9e-8`), and 95% bootstrap confidence intervals across semantic languages and genres.
  - [x] Converted all primary SHAP visualizations (triptychs, `1st_lgb` vs. `3rd_place` model comparisons, component decompositions, intersectionality, scatter alignment, and global feature swings) directly into Option 3 probability units (percentage points & cumulative expected repeat-listen shifts) in executed notebook [`notebooks/04_shap_language_genre_explanations.ipynb`](notebooks/04_shap_language_genre_explanations.ipynb).
- [x] **Section 4B: Group-Conditional Conformal Quantiles & Uncertainty Efficiency (`alpha = 0.10`)**
  - [x] Implemented Design A (100 user-disjoint 50/50 Cal/Test splits over `191,317` deduplicated OOS pairs spanning `3,714` users) in [`src/models/conformal_audit.py`](src/models/conformal_audit.py).
  - [x] Computed group-conditional (Mondrian) finite-sample conformal quantiles across Languages, Top 16 Primary Genres, and Single vs. Multi-Genre intersectionality for all 4 models (`1st_ensemble`, `1st_lgb`, `1st_nn`, `3rd_place`), verifying ~90% conditional coverage vs. Global conformal under-coverage.
  - [x] Measured quantile efficiency (`mean set size / empirical coverage`, alongside singleton rate, ambiguity rate, and subgroup AUROC alignment) in [`reports/conformal_quantile_efficiency_summary.json`](reports/conformal_quantile_efficiency_summary.json) and executed notebook [`notebooks/05_conformal_quantile_efficiency.ipynb`](notebooks/05_conformal_quantile_efficiency.ipynb).
- [ ] **Section 4C: Subpopulation Accuracy, Fairness Parity Metrics & Mitigation Interventions**
  - [x] Evaluated subpopulation AUROC, Recall (`t = 0.50`), Precision, Accuracy, and FPR across Languages and Top 16 Primary Genres for both `1st_ensemble` and `3rd_place` over the 40 paired user-grouped bootstrap draws (`204,457` weighted OOS rows) in [`src/models/subpopulation_accuracy_audit.py`](src/models/subpopulation_accuracy_audit.py), [`reports/subpopulation_accuracy_summary.json`](reports/subpopulation_accuracy_summary.json), and executed notebook [`notebooks/06_subpopulation_accuracy_metrics.ipynb`](notebooks/06_subpopulation_accuracy_metrics.ipynb).
  - [x] Evaluated Selection Rate (Demographic Parity ratio vs. 0.80 rule), Selection-to-Base-Rate calibration gaps, and False-Negative Rate (`Equal Opportunity` & `FNR/FPR` disparities) across Languages and Top 16 Primary Genres for both `1st_ensemble` and `3rd_place` in [`src/models/fairness_parity_audit.py`](src/models/fairness_parity_audit.py), [`reports/fairness_parity_summary.json`](reports/fairness_parity_summary.json), and executed notebook [`notebooks/07_fairness_selection_rate_fnr.ipynb`](notebooks/07_fairness_selection_rate_fnr.ipynb).
  - [x] Audited and corrected inaccurate feature data types (`float64 -> Int16/Int32/Int8`, `int64 -> datetime64[us]`, `object -> boolean`, leaving strings as `str` and integer category codes as integers) and exported deduplicated feature type/missingness tables + Overleaf LaTeX output in [`src/data_loader.py`](src/data_loader.py), [`src/feature_schema_audit.py`](src/feature_schema_audit.py), [`reports/feature_types_and_missingness_overleaf.tex`](reports/feature_types_and_missingness_overleaf.tex), and [`notebooks/08_feature_types_and_missingness.ipynb`](notebooks/08_feature_types_and_missingness.ipynb).
  - [x] Compiled standalone executed final deliverables notebook [`notebooks/09_final_report_deliverables.ipynb`](notebooks/09_final_report_deliverables.ipynb) reproducing exclusively `Figure 1`, `Table 1`, and `Figures 2–9` of the RDS Final Report, with self-contained Google Colab badge and lossless fallback support.
  - [ ] Propose and benchmark fairness-aware mitigation interventions (re-weighting, threshold adjustment).
