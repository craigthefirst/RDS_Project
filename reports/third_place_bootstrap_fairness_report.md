# 3rd Place Solution: User-Grouped Bootstrap Fairness Audit Report

## 1. Executive Summary & Sampling Diagnostics
- **Model Audited**: 3rd Place Solution (Vasiliy Rubtsov, WSDM KKBox Music Challenge).
- **Audit Method**: User-Clustered Bootstrap (`msno` grouping) with **50 draws**, targeting **~10,000 training rows per draw**.
- **Splitting & Leakage Control**: Intra-user 80/20 chronological split (earlier 80% -> train, final 20% -> validation) with 5-fold out-of-fold target encoding inside training.
- **Average Draw Composition**: 10,278 train rows, 2,595 val rows, 50.6 unique users per draw.
- **Validation Song Overlap with Train**: 45.09% of val interactions (compared to 87.48% in real competition `test.csv`).

## 2. Core Model Performance & Intersectional Fairness

| Metric | Mean AUROC | Std Dev | 95% Empirical CI | Valid Rounds |
|---|---|---|---|---|
| **Overall Ranking (AUROC)** | 0.6880 | 0.0324 | [0.6291, 0.7404] | 50/50 |
| **Single-Genre Songs AUROC** | 0.6876 | 0.0327 | [0.6279, 0.7399] | 50/50 |
| **Multi-Genre Songs AUROC** | 0.6943 | 0.0821 | [0.5415, 0.8456] | 50/50 |
| **Intersectional Disparity (Δ)** | +0.0066 | 0.0777 | [-0.1364, +0.1699] | 50/50 |
| **Head Songs AUROC** | 0.6827 | 0.0492 | [0.6016, 0.7646] | 50/50 |
| **Long-Tail Songs AUROC** | 0.6822 | 0.0341 | [0.6189, 0.7451] | 50/50 |

## 3. Subgroup Fairness Across Musical Genres (Per-Round 95% CI)

| Primary Genre ID | Mean AUROC | Std Dev | 95% Bootstrap CI | Evaluated Rounds |
|---|---|---|---|---|
| `1259` | 0.6838 | 0.0977 | [0.5248, 0.8382] | 50/50 |
| `1609` | 0.6756 | 0.0873 | [0.5340, 0.8393] | 50/50 |
| `2022` | 0.6763 | 0.1128 | [0.4651, 0.8566] | 50/50 |
| `444` | 0.6871 | 0.0942 | [0.4727, 0.8096] | 50/50 |
| `458` | 0.6704 | 0.0665 | [0.5018, 0.7847] | 50/50 |
| `465` | 0.6988 | 0.0456 | [0.6180, 0.7713] | 50/50 |
| `921` | 0.6418 | 0.0795 | [0.5022, 0.7640] | 50/50 |
| `unknown` | 0.6481 | 0.1064 | [0.4734, 0.8253] | 50/50 |
| `359` | 0.6765 | 0.1477 | [0.4267, 0.9063] | 48/50 |
| `139` | 0.6747 | 0.1544 | [0.3888, 0.9672] | 45/50 |
| `2122` | 0.6907 | 0.2251 | [0.1787, 0.9807] | 20/50 |
| `437` | 0.6965 | 0.1619 | [0.4151, 0.9362] | 20/50 |
| `786` | 0.6592 | 0.1972 | [0.2710, 0.9700] | 20/50 |
| `451` | 0.6346 | 0.1613 | [0.4158, 0.9871] | 19/50 |
| `958` | 0.5591 | 0.2760 | [0.0326, 0.9468] | 19/50 |
| `2157` | 0.6023 | 0.1560 | [0.4063, 0.8828] | 10/50 |

## 4. Subgroup Fairness Across Song Languages (Per-Round 95% CI)

| Language Code | Mean AUROC | Std Dev | 95% Bootstrap CI | Evaluated Rounds |
|---|---|---|---|---|
| `-1.0` | 0.6717 | 0.1445 | [0.3579, 0.9085] | 50/50 |
| `10.0` | 0.6937 | 0.1381 | [0.4301, 0.9622] | 50/50 |
| `3.0` | 0.6828 | 0.0539 | [0.5635, 0.7725] | 50/50 |
| `31.0` | 0.6804 | 0.0712 | [0.5616, 0.8207] | 50/50 |
| `52.0` | 0.6837 | 0.0516 | [0.6057, 0.7816] | 50/50 |
| `17.0` | 0.7046 | 0.1121 | [0.4937, 0.8944] | 49/50 |
| `24.0` | 0.6843 | 0.1658 | [0.3571, 0.9773] | 30/50 |

## 5. Pooled Out-of-Sample Subgroup AUROC (Across All 50 Draws)
Pooling validation predictions across all draws allows evaluation of lower-frequency genres and languages:

### Top Genres (Pooled OOS)
| Primary Genre ID | Pooled AUROC | Pooled OOS Rows |
|---|---|---|
| `465` | 0.7013 | 62,936 |
| `458` | 0.6682 | 23,095 |
| `921` | 0.6359 | 8,517 |
| `1609` | 0.6808 | 6,221 |
| `444` | 0.6939 | 5,195 |
| `1259` | 0.6784 | 3,648 |
| `2022` | 0.7032 | 3,232 |
| `unknown` | 0.6414 | 2,443 |
| `359` | 0.6738 | 2,038 |
| `139` | 0.6931 | 1,592 |
| `958` | 0.7393 | 1,291 |
| `2122` | 0.7326 | 1,283 |
| `786` | 0.7200 | 1,153 |
| `437` | 0.6677 | 1,060 |
| `451` | 0.6785 | 953 |

### Song Languages (Pooled OOS)
| Language Code | Pooled AUROC | Pooled OOS Rows |
|---|---|---|
| `3.0` | 0.6842 | 70,380 |
| `52.0` | 0.6879 | 31,748 |
| `31.0` | 0.6821 | 12,866 |
| `-1.0` | 0.6987 | 5,721 |
| `17.0` | 0.6887 | 4,048 |
| `10.0` | 0.6901 | 3,509 |
| `24.0` | 0.6803 | 1,298 |
| `59.0` | 0.7292 | 120 |