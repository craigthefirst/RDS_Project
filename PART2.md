# Part 2: Data Collection, Input Feature Profiling, and System Output Analysis

This report answers Part 2 (questions **a**, **b**, and **c**) for the Automated Decision System (ADS) audited in this repository: music repeat-listening recommendation models built on the **WSDM – KKBox's Music Recommendation Challenge** dataset (specifically the 1st-place LightGBM + PyTorch Neural Network ensemble and the 3rd-place LightGBM pipeline).

---

## a. Data Description, Collection, and Selection

### Platform and Source Context
The data used by this ADS was collected from **KKBOX**, one of Asia's leading music streaming platforms, offering a catalog of **over 30 million songs** primarily serving listeners across Asia's pop music library (including Taiwan, Hong Kong, Japan, and Southeast Asia).

### Collection and Selection Criteria
The dataset is structured across five relational CSV tables linking anonymized user identities (`msno`), track identifiers (`song_id`), listening contexts, user demographics, and song metadata:

1. **Observation Unit (`train.csv` and `test.csv`)**: Each row represents the **first observable listening event** recorded for a unique `(msno, song_id)` user–song pair during the data collection period. Repeated plays of the same song by the same user are aggregated into the binary label rather than emitted as duplicate interaction rows.
2. **Collection Window**: Listening events and metadata span a chronological collection window ending on **February 28, 2017** (with `train.csv` and `test.csv` selected from **2016-09-01 to 2017-02-28**).
3. **Chronological Train–Test Split**: Rather than using a random split, the dataset was split **chronologically**:
   - **`train.csv` (7,377,418 rows)**: Captures earlier first-listening events across **30,755 unique users** and **359,966 unique songs**.
   - **`test.csv` (2,556,790 rows)**: Captures subsequent first-listening events across **25,131 unique users** and **224,753 unique songs**. Because the split is temporal, new users and new tracks enter in the test period: **85.48%** of `test.csv` users and **73.36%** of `test.csv` songs also appear in `train.csv`, leaving a substantial cold-start population (**14.52%** unseen users and **26.64%** unseen songs).
4. **Target Definition**: The target variable (`target` $\in \{0, 1\}$) is defined using a **30-day forward repeat-listening window**:
   - `1`: The user triggered at least one recurring listening event for that same song within **30 days** after their first observable listening event.
   - `0`: No recurring listening event for that song was observed within the 30-day window.
5. **Relational Metadata Selection**: Catalog metadata (`songs.csv`, `song_extra_info.csv`) and subscriber records (`members.csv`) are joined via `song_id` and `msno`. Notably, `songs.csv` (`2,296,320` tracks) and `song_extra_info.csv` (`2,295,971` tracks) contain a much broader subset of KKBox's catalog than the songs actually streamed in `train.csv` (`359,966`) and `test.csv` (`224,753`), while `members.csv` covers `34,403` registered accounts.

---

## b. Input Feature Profiling, Distributions, Missingness, and Correlations

All profiling statistics below were computed directly across the full tables in `data/` (`train.csv`, `test.csv`, `songs.csv`, `members.csv`, `song_extra_info.csv`), with pairwise numerical correlations and categorical associations computed on a 200,000-row sample of joined training interactions.

### 1. Interaction Tables (`train.csv` & `test.csv`)

*Dimensions*: `train.csv` has **7,377,418 rows × 6 columns**; `test.csv` has **2,556,790 rows × 6 columns**.

| Feature | Data Type | Nulls (`train.csv`) | Nulls (`test.csv`) | Cardinality / Distribution Summary |
| :--- | :--- | :--- | :--- | :--- |
| `id` | Integer (`int64`) | *N/A* (not in train) | `0` (0.00%) | Test-only sequential row identifier from `0` to `2,556,789` (preserves chronological ordering). |
| `msno` | String (hashed ID) | `0` (0.00%) | `0` (0.00%) | `30,755` unique in train; `25,131` in test (`85.48%` overlap with train). Top train users: `MXIMDXO0...` (`5,819`, `0.08%`), `o+5RNlS...` (`5,537`, `0.08%`), `FGtllVq...` (`5,511`, `0.07%`). |
| `song_id` | String (hashed ID) | `0` (0.00%) | `0` (0.00%) | `359,966` unique in train; `224,753` in test (`73.36%` overlap with train). Top train songs: `reXuGcE...` (`13,973`, `0.19%`), `T86YHdD...` (`13,293`, `0.18%`), `wBTWuHb...` (`13,079`, `0.18%`). |
| `source_system_tab` | Categorical String | `24,849` (**0.34%**) | `8,442` (**0.33%**) | `8` unique categories in train. Top train: `my library` (`3,684,730`, `49.95%`), `discover` (`2,179,252`, `29.54%`), `search` (`623,286`, `8.45%`), `radio` (`476,701`, `6.46%`), `listen with` (`212,266`, `2.88%`), `explore` (`167,949`, `2.28%`), `notification` (`6,185`, `0.08%`). In test, `my library` drops to `39.87%` while `discover` (`34.07%`) and `search` (`10.86%`) grow. |
| `source_screen_name` | Categorical String | `414,804` (**5.62%**) | `162,883` (**6.37%**) | `20` unique screens in train. Top train: `Local playlist more` (`3,228,202`, `43.76%`), `Online playlist more` (`1,294,689`, `17.55%`), `Radio` (`474,467`, `6.43%`), `Album more` (`420,156`, `5.70%`), `Search` (`298,487`, `4.05%`), `Artist more` (`252,429`, `3.42%`). In test: `Local playlist more` drops to `33.05%` and `Online playlist more` rises to `20.72%`. |
| `source_type` | Categorical String | `21,539` (**0.29%**) | `7,297` (**0.29%**) | `12` unique entry types in train. Top train: `local-library` (`2,261,399`, `30.65%`), `online-playlist` (`1,967,924`, `26.67%`), `local-playlist` (`1,079,503`, `14.63%`), `radio` (`483,109`, `6.55%`), `album` (`477,344`, `6.47%`), `top-hits-for-artist` (`423,614`, `5.74%`). In test: `online-playlist` (`30.29%`) overtakes `local-library` (`22.78%`). |
| `target` *(label)* | Binary Integer (`{0, 1}`) | `0` (0.00%) | *N/A* (ground-truth withheld in Kaggle test; recovered only on internal validation splits) | Near-balanced in `train.csv`: **`1`: `3,714,656` (`50.35%`)**, **`0`: `3,662,762` (`49.65%`)**. |

---

### 2. Song Metadata (`songs.csv` & `song_extra_info.csv`)

*Dimensions*: `songs.csv` has **2,296,320 rows × 7 columns**; `song_extra_info.csv` has **2,295,971 rows × 3 columns**.

| Table & Feature | Data Type | Missing / Null Count (%) | Cardinality / Value Distribution & Anomalies |
| :--- | :--- | :--- | :--- |
| `songs.song_id` | String | `0` (0.00%) | `2,296,320` unique songs (primary key). |
| `songs.song_length` | Integer (ms) | `0` (0.00%) | Right-skewed with extreme outliers: mean = **`246,993.49` ms** (~`4.11` min), std = **`160,920.02` ms**. Quantiles: min = **`185` ms**, 1% = `47,573` ms, 25% = `183,600` ms, median (50%) = **`226,627` ms**, 75% = `277,269` ms, 99% = `719,911` ms, max = **`12,173,850` ms** (~`3.38` hours, e.g., DJ mixes/audiobooks/podcasts). |
| `songs.genre_ids` | Pipe-delimited String (`"465\|458"`) | `94,116` (**4.10%**) | `1,045` unique genre combinations. Single-genre tracks: `2,029,328` (**88.37%**); multi-genre tracks (`2` to `8` genres): `172,876` (**7.53%**); unassigned/null: `94,116` (**4.10%**). Numeric IDs map semantically via ISRC/unicode analysis (see [semantic_id_mapping.md](file:///C:/Users/niels/Documents/GitHub/RDS_Project/reports/semantic_id_mapping.md)). |
| `songs.artist_name` | String | `0` (0.00%) | `222,363` unique artists. Top: `Various Artists` (**6.35%**), `ECHO MUSIC` (**0.49%**). High cardinality with mixed scripts (Latin, CJK, Hangul, Kana). |
| `songs.composer` | String | `1,071,358` (**46.66%**) | `329,822` unique composer strings; heavily missing for non-mainstream or instrumental catalog tracks. |
| `songs.lyricist` | String | `1,945,306` (**84.71%**) | `110,924` unique lyricist strings; structurally absent for most tracks (especially instrumental and non-East-Asian catalog releases). |
| `songs.language` | Float Numeric Code | `1` (**0.00%**) | `10` distinct numeric codes. Distribution across catalog: **`52.0` (English)**: `58.21%`; **`-1.0` (Instrumental / Unspecified)**: `27.85%`; **`3.0` (Mandarin)**: `4.63%`; **`17.0` (Japanese)**: `4.03%`; **`24.0` (Cantonese)**: `1.82%`; **`31.0` (Korean)**: `1.71%`; **`10.0` (Taiwanese Hokkien)**: `0.67%` (plus minority codes `59.0`, `38.0`, `45.0`). Note that `52.0` dominates the *catalog*, whereas East Asian languages (Mandarin/Cantonese/Japanese/Korean) make up a much larger share of actual *streams*. |
| `song_extra_info.song_id` | String | `0` (0.00%) | `2,295,971` unique songs (`349` songs present in `songs.csv` lack an entry in `song_extra_info.csv`). |
| `song_extra_info.name` | String | `3` (**0.00%**) | `1,168,979` unique song titles (duplicate names reflect remixes, live versions, and covers across releases). |
| `song_extra_info.isrc` | String (12-char ISRC) | `136,548` (**5.95%**) | `1,806,825` unique 12-character International Standard Recording Codes (`CC-XXX-YY-NNNNN`), encoding registration country (`CC`), registrant (`XXX`), and 2-digit release year (`YY`). |

---

### 3. User Metadata (`members.csv`)

*Dimensions*: `members.csv` has **34,403 rows × 7 columns**.

| Feature | Data Type | Explicit Nulls (%) | Sentinel / Invalid Values (%) | Value Distribution |
| :--- | :--- | :--- | :--- | :--- |
| `msno` | String (hashed ID) | `0` (0.00%) | `0` (0.00%) | `34,403` unique user accounts (`train.csv` + `test.csv` union). |
| `city` | Categorical Integer (`1..21`) | `0` (0.00%) | City `1` serves as an anonymized/default bucket | Heavily concentrated in **`city 1` (`56.52%`)**, followed by **`city 13` (`9.87%`)** and **`city 5` (`7.66%`)**. |
| `bd` *(age)* | Integer | `0` (0.00%) | **`<= 0`: `19,935` (`57.95%`)**; **`> 100`: `14` (`0.04%`)** | Unreported age is encoded as **`0`** (sentinel) rather than `NaN`, alongside extreme erroneous outliers (`< 0` or `> 100`). Across valid ages (**`1..100`**, `n = 14,454`): mean = **`28.94`**, median = **`27.0`**, std = **`9.51`**, IQR = **`22.0`–`34.0`**. |
| `gender` | Categorical String | `19,902` (**57.85%**) | — | Heavily correlated in missingness with `bd <= 0` (~57.9% unsubmitted demographic profiles). Among populated records: **`male`: `7,405` (`21.52%` overall)**, **`female`: `7,096` (`20.63%` overall)** — near 51/49 split among disclosed users. |
| `registered_via` | Categorical Integer | `0` (0.00%) | `0` (0.00%) | Registration channel codes: **`4` (`33.11%`)**, **`7` (`27.42%`)**, **`9` (`25.08%`)**, **`3` (`14.18%`)**, plus minor channels. |
| `registration_init_time` | Integer (`YYYYMMDD`) | `0` (0.00%) | `0` (0.00%) | Min = **`20040326`** (2004-03-26), median = **`20150902`** (2015-09-02), max = **`20170228`** (2017-02-28). |
| `expiration_date` | Integer (`YYYYMMDD`) | `0` (0.00%) | Early epoch outlier `19700101` | Min = **`19700101`** (1970-01-01 sentinel/corrupted date), median = **`20170909`** (2017-09-09), max = **`20201017`** (2020-10-17). |

> **Preprocessing Note (Nulls vs. Sentinels):** Consistent with our repository's auditing policy, original model pipelines retain native `NaN` values for GBDT split-direction learning (LightGBM) and replace missing continuous values with explicit **`-1.0` or post-scaling `0.0` sentinel indicators paired with binary missingness flags** for the PyTorch Neural Network rather than applying mean/median imputation, preserving structural missingness signals (such as users with undisclosed `bd`/`gender`).

---

### 4. Pairwise Correlations and Feature Associations

Linear (Pearson $r$) and categorical (Cramér's $V$) relationships with `target` reveal that **playback context** and **chronological position** dominate raw song metadata:

#### Continuous / Engineered Features — Pearson $r$ with `target`
| Feature | Pearson $r$ with `target` | Interpretation |
| :--- | :--- | :--- |
| `row_time_pct` | **`-0.1897`** | **Strongest continuous signal (temporal drift):** Repeat probability declines systematically along the timeline of `train.csv` (see profiling below). |
| `song_pop_log` | **`+0.1628`** | **Popularity bias:** Frequently streamed songs exhibit substantially higher 30-day repeat-listening rates. |
| `isrc_year` | **`+0.0680`** | More recently released tracks (higher ISRC registration year) show modestly higher repeat listening. |
| `user_act_log` | **`+0.0416`** | Higher overall user streaming activity mildly increases song repeat probability. |
| `bd_valid` | **`-0.0365`** | Validated user age shows a weak negative linear correlation with repeat listening. |
| `membership_days` | **`+0.0158`** | Longer tenure (`expiration_date` $-$ `registration_init_time`) has a negligible positive linear correlation. |
| `genre_count` | **`-0.0062`** | Number of genre tags per track is linearly uncorrelated with repeat listening. |
| `is_multigenre` | **`-0.0014`** | Multi-genre status alone shows virtually zero linear correlation with target. |
| `song_length` | **`+0.0010`** | Track duration has virtually zero linear correlation with 30-day repeat listening. |

#### Categorical Features — Cramér's $V$ Association with `target`
| Categorical Feature | Cramér's $V$ | Interpretation |
| :--- | :--- | :--- |
| `source_screen_name` | **`0.2693`** | **Strongest overall feature:** UI screen where playback starts strongly separates intentional vs. passive listening. |
| `source_type` | **`0.2692`** | Matches `source_screen_name` in predictive strength (library/playlist vs. radio). |
| `source_system_tab` | **`0.2503`** | Navigation tab explains major behavioral differences: e.g., **`my library` streams repeat at `61.97%`**, whereas **`radio` streams repeat at only `22.27%`**. |
| `language` | **`0.0715`** | Moderate demographic/market affinity differences across language groups. |
| `registered_via` | **`0.0363`** | Weak association with acquisition channel. |

---

### 5. Additional Input Profiling: Temporal Drift & Catalog vs. Consumption Skew

1. **Severe Chronological Label & Context Shift**: Because `target` requires observing a repeat play within 30 days, and events near the end of `train.csv` precede a regime shift into `test.csv`, the empirical repeat rate drops sharply over time—from **`67.87%` in the first million rows** of `train.csv` down to **`34.07%` in the final million rows** (`r = -0.1897` with `row_time_pct`). Concurrently, the test period exhibits a behavioral shift away from `my library` (`49.95%` in train vs. `39.87%` in test) and `local-library` (`30.65%` vs. `22.78%`) toward discovery/online streaming (`discover`: `29.54%` $\to$ `34.07%`; `online-playlist`: `26.67%` $\to$ `30.29%`).
2. **Co-occurring Demographic Missingness**: Approximately **57.85%–57.95%** of `members.csv` accounts omit *both* `gender` (`NaN`) and valid `bd` (`<= 0`). Rather than missing completely at random (MCAR), this reflects opt-out registration flows (including default `city = 1`, which covers `56.52%` of users).
3. **Cold-Start Discrepancy Between Metadata and Streams**: Over **2.29M** songs exist in `songs.csv` (`58.21%` English), yet only **359,966** appear in `train.csv` and **224,753** in `test.csv`, with **`26.64%` of unique test songs** and **`14.52%` of unique test users** unseen during training. Consequently, tree/neural models cannot rely purely on collaborative-filtering ID memorization and instead depend heavily on historical behavioral priors (`source_type`, artist/song popularity, language, and temporal ordering).

---

## c. System Output and Interpretation

### Output Type
Both the 1st-place and 3rd-place ADS architectures produce a **continuous predicted probability score** $\hat{p}_i \in [0, 1]$ (saved in logit-transformed form during training via binary cross-entropy / log-loss optimization and mapped through the logistic sigmoid function $\sigma(z) = \frac{1}{1 + e^{-z}}$), rather than a hard binary class label.

Specifically, for a first-time user–song interaction $(u, s, c)$ in context $c$, the output estimates:
$$\hat{p}_i = \hat{P}\big(y_i = 1 \mid u, s, c\big) = \hat{P}(\text{user } u \text{ will replay song } s \text{ within 30 days})$$

In the 1st-place ensemble (`src/models/first_place_pipeline.py`), the final output is a weighted blend of two continuous probability estimators:
- `pred_1st_lgb`: Gradient-boosted decision tree probability estimate.
- `pred_1st_nn`: PyTorch deep neural network (embeddings + dense MLP) probability estimate.
- `pred_1st_ens`: Blended ensemble score combining `pred_1st_lgb` and `pred_1st_nn`.

### Empirical Output Distribution (Test Audit Set)
Across the **204,457** paired user-grouped test audit rows in [paired_test_predictions.csv.gz](file:///C:/Users/niels/Documents/GitHub/RDS_Project/reports/paired_test_predictions.csv.gz) (40 paired user-grouped bootstrap draws, where empirical `y_true` mean = **`0.3945`**, std = **`0.4887`**):

| Model Output Column | Mean | Std Dev | Min | 25th Pct | Median (50th) | 75th Pct | Max |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `pred_1st_lgb` | `0.4259` | `0.2554` | `0.0104` | `0.2055` | `0.3912` | `0.6253` | `0.9951` |
| `pred_1st_nn` | `0.4275` | `0.2609` | `0.0034` | `0.2032` | `0.3887` | `0.6315` | `0.9981` |
| `pred_1st_ens` | `0.4265` | `0.2427` | `0.0116` | `0.2216` | `0.3972` | `0.6081` | `0.9935` |
| `pred_3rd` | `0.4434` | `0.2641` | `0.0044` | `0.2201` | `0.4129` | `0.6494` | `0.9989` |

*Key Distributional Observations:*
1. **Mean Calibration Offset**: Because training positives (`50.35%`) exceed later-period test positives (`39.45%` in the paired test audit slice), all models exhibit a slight upward baseline shift (means `0.4259`–`0.4434` vs. true rate `0.3945`).
2. **Variance Reduction from Ensembling**: Blending LightGBM and the Neural Network (`pred_1st_ens`) pulls extreme predictions slightly toward the center, lowering standard deviation (`0.2427` vs. `0.2554` / `0.2609` individually, and `0.2641` for `pred_3rd`).

### How We Interpret the Output
1. **As a Ranking Score (Primary Evaluation Metric — AUROC)**: In the WSDM challenge and in recommender-system candidate ranking, exact calibration matters less than **pairwise rank ordering**. The system uses Area Under the ROC Curve (**AUROC**), which measures the probability that a randomly chosen true repeat-listen pair ($y=1$) receives a strictly higher score $\hat{p}$ than a randomly chosen non-repeat pair ($y=0$). In a streaming UI (e.g., *Discover* or *Daily Mix*), tracks with the highest $\hat{p}$ are ranked at the top of a user's recommendation carousel.
2. **As a Calibrated Risk / Engagement Probability (Thresholded Decisioning)**: When converted into discrete product actions—such as auto-queueing a track, pinning it to a playlist, or computing false-positive / false-negative parity in fairness audits—a decision threshold $\tau$ (commonly $\tau = 0.5$, or a top-$k$ percentile cutoff) maps $\hat{p}_i \ge \tau \to 1$. Because $\hat{p}_i$ drifts slightly upward relative to later-window base rates (`~0.427` vs. `0.3945`), downstream thresholding or fairness disparity audits must account for both **rank discrimination** (AUROC) and **thresholded error rates / calibration across demographic and linguistic subgroups**.

