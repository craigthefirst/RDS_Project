# 3rd Place Solution: User-Grouped Bootstrap Fairness Audit Report

## 1. Executive Summary & Sampling Diagnostics
- **Model Audited**: 3rd Place Solution (Vasiliy Rubtsov, WSDM KKBox Music Challenge).
- **Audit Method**: User-Clustered Bootstrap (`msno` grouping) with **40 draws**, targeting **~20,000 training rows per draw**.
- **Splitting & Leakage Control**: Intra-user 80/20 chronological split (earlier 80% -> train, final 20% -> validation) with 5-fold out-of-fold target encoding inside training.
- **Average Draw Composition**: 20,249 train rows, 5,111 val rows, 99.2 unique users per draw.
- **Validation Song Overlap with Train**: 55.49% of val interactions (compared to 87.48% in real competition `test.csv`).

## 2. Core Model Performance & Intersectional Fairness

| Metric | Mean AUROC | Std Dev | 95% Empirical CI | Valid Rounds |
|---|---|---|---|---|
| **Overall Ranking (AUROC)** | 0.6930 | 0.0234 | [0.6482, 0.7299] | 40/40 |
| **Single-Genre Songs AUROC** | 0.6927 | 0.0248 | [0.6490, 0.7327] | 40/40 |
| **Multi-Genre Songs AUROC** | 0.6981 | 0.0524 | [0.6099, 0.7905] | 40/40 |
| **Intersectional Disparity (Δ)** | +0.0054 | 0.0598 | [-0.0853, +0.1236] | 40/40 |
| **Head Songs AUROC** | 0.6823 | 0.0293 | [0.6154, 0.7259] | 40/40 |
| **Long-Tail Songs AUROC** | 0.6912 | 0.0261 | [0.6430, 0.7474] | 40/40 |

## 3. Subgroup Fairness Across Musical Genres (Per-Round 95% CI)

| Primary Genre ID | Mean AUROC | Std Dev | 95% Bootstrap CI | Evaluated Rounds |
|---|---|---|---|---|
| `1259` | 0.7024 | 0.0817 | [0.5688, 0.8180] | 40/40 |
| `139` | 0.6993 | 0.0924 | [0.5218, 0.8419] | 40/40 |
| `1609` | 0.6887 | 0.0549 | [0.5556, 0.7723] | 40/40 |
| `2022` | 0.6790 | 0.0841 | [0.5237, 0.8194] | 40/40 |
| `359` | 0.6958 | 0.0935 | [0.4962, 0.8264] | 40/40 |
| `444` | 0.7029 | 0.0759 | [0.5253, 0.8147] | 40/40 |
| `451` | 0.6968 | 0.1239 | [0.4567, 0.9161] | 40/40 |
| `458` | 0.6762 | 0.0333 | [0.6091, 0.7297] | 40/40 |
| `465` | 0.7020 | 0.0312 | [0.6414, 0.7574] | 40/40 |
| `921` | 0.6385 | 0.0588 | [0.5246, 0.7312] | 40/40 |
| `unknown` | 0.6583 | 0.0949 | [0.4498, 0.8055] | 40/40 |
| `437` | 0.6908 | 0.1132 | [0.4367, 0.8997] | 35/40 |
| `786` | 0.6542 | 0.1871 | [0.2929, 0.9159] | 35/40 |
| `2122` | 0.6333 | 0.1828 | [0.2473, 0.9225] | 32/40 |
| `1616` | 0.6167 | 0.1302 | [0.4180, 0.8487] | 31/40 |
| `958` | 0.6819 | 0.1818 | [0.3918, 0.9295] | 31/40 |
| `2157` | 0.6628 | 0.1294 | [0.4645, 0.9473] | 21/40 |
| `1011` | 0.6463 | 0.1518 | [0.4241, 0.9255] | 16/40 |
| `726` | 0.7229 | 0.1521 | [0.5139, 0.9547] | 9/40 |

## 4. Subgroup Fairness Across Song Languages (Per-Round 95% CI)

| Language Code | Mean AUROC | Std Dev | 95% Bootstrap CI | Evaluated Rounds |
|---|---|---|---|---|
| `-1.0` | 0.6903 | 0.0907 | [0.5482, 0.8410] | 40/40 |
| `10.0` | 0.7050 | 0.0996 | [0.5187, 0.9029] | 40/40 |
| `17.0` | 0.6833 | 0.1053 | [0.4288, 0.8256] | 40/40 |
| `24.0` | 0.7252 | 0.1118 | [0.5058, 0.9083] | 40/40 |
| `3.0` | 0.6899 | 0.0309 | [0.6315, 0.7466] | 40/40 |
| `31.0` | 0.6835 | 0.0545 | [0.5765, 0.7999] | 40/40 |
| `52.0` | 0.6871 | 0.0440 | [0.6066, 0.7433] | 40/40 |

## 5. Pooled Out-of-Sample Subgroup AUROC (Across All 40 Draws)
Pooling validation predictions across all draws allows evaluation of lower-frequency genres and languages:

### Top Genres (Pooled OOS)
| Primary Genre ID | Pooled AUROC | Pooled OOS Rows |
|---|---|---|
| `465` | 0.7038 | 99,964 |
| `458` | 0.6767 | 36,302 |
| `921` | 0.6374 | 13,115 |
| `1609` | 0.6866 | 9,480 |
| `444` | 0.7097 | 8,275 |
| `1259` | 0.7085 | 5,807 |
| `2022` | 0.6847 | 5,104 |
| `unknown` | 0.6568 | 3,643 |
| `359` | 0.6899 | 3,362 |
| `139` | 0.7170 | 2,492 |
| `2122` | 0.7001 | 2,202 |
| `786` | 0.7029 | 1,869 |
| `437` | 0.6996 | 1,776 |
| `958` | 0.7021 | 1,766 |
| `451` | 0.6935 | 1,547 |

### Song Languages (Pooled OOS)
| Language Code | Pooled AUROC | Pooled OOS Rows |
|---|---|---|
| `3.0` | 0.6918 | 110,945 |
| `52.0` | 0.6903 | 50,317 |
| `31.0` | 0.6849 | 20,063 |
| `-1.0` | 0.6973 | 8,739 |
| `17.0` | 0.6811 | 6,694 |
| `10.0` | 0.7190 | 5,334 |
| `24.0` | 0.7186 | 2,143 |
| `59.0` | 0.7997 | 164 |