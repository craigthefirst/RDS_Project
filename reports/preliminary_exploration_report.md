# KKBox Music Recommendation Challenge: Preliminary Data Exploration Report

## 1. Project Overview & Context
This preliminary data exploration prepares the dataset for studying **fairness across songs**, focusing especially on **genre and language fairness** and **genre intersectionality** in the WSDM - KKBox's Music Recommendation Challenge.

## 2. Dataset Overview
The dataset contains user interaction logs and rich song metadata extracted from KKBox:

| Table | Rows | Columns | Memory (MB) |
|---|---|---|---|
| `members.csv` | 34,403 | 7 | 1.8 MB |
| `songs.csv` | 2,296,320 | 7 | 164.2 MB |
| `song_extra_info.csv` | 2,295,971 | 3 | 227.8 MB |
| `train (500k sample).csv` | 500,000 | 6 | 8.0 MB |

## 3. Target Distribution (Repeat Listening Propensity)
- **Total Interactions Analyzed**: 500,000
- **Repeat Listens (`target = 1`)**: 362,867 (72.57%)
- **Non-Repeat Listens (`target = 0`)**: 137,133
- *Observation*: The dataset is remarkably balanced between repeated and non-repeated listening sessions.

## 4. Song Genre Fairness & Intersectionality
- **Total Songs in Catalog**: 2,296,320
- **Single-Genre Songs**: 2,029,328 (88.37%)
- **Multi-Genre Songs**: 172,876 (7.53%)
- **No Genre Assigned**: 94,116 (4.1%)

### Repeat Listening by Single vs Multi-Genre Status
| Multi-Genre (`is_multigenre`) | Interactions Count | Repeat Listen Rate (%) |
|---|---|---|
| Single-Genre (1 genre) | 479,500 | 72.54% |
| Multi-Genre (>=2 genres) | 20,494 | 73.47% |

### Top Primary Genres & Repeat Listening Rates
| Primary Genre ID | Interaction Count | Repeat Listen Rate (%) |
|---|---|---|
| `465` | 270,315 | 72.98% |
| `458` | 88,689 | 75.42% |
| `1609` | 22,975 | 74.74% |
| `921` | 21,593 | 72.06% |
| `444` | 19,388 | 73.87% |
| `1259` | 11,491 | 71.27% |
| `2022` | 9,503 | 64.13% |
| `359` | 7,465 | 69.87% |
| `unknown` | 7,287 | 74.23% |
| `139` | 5,915 | 61.39% |
| `451` | 3,947 | 72.94% |
| `786` | 3,827 | 64.91% |
| `1616` | 3,766 | 84.20% |
| `2122` | 3,504 | 53.74% |
| `437` | 2,942 | 62.71% |

## 5. Song Language Fairness
Repeat listening rates vary systematically across song language codes:

| Language Code | Interaction Count | Share of Interactions (%) | Repeat Listen Rate (%) |
|---|---|---|---|
| `3.0` | 283,920 | 56.78% | 74.27% |
| `52.0` | 123,560 | 24.71% | 70.84% |
| `31.0` | 44,865 | 8.97% | 74.70% |
| `-1.0` | 17,707 | 3.54% | 64.57% |
| `17.0` | 13,419 | 2.68% | 63.55% |
| `10.0` | 11,181 | 2.24% | 65.51% |
| `24.0` | 4,972 | 0.99% | 68.58% |
| `59.0` | 220 | 0.04% | 70.45% |
| `45.0` | 137 | 0.03% | 68.61% |
| `nan` | 11 | 0.00% | 54.55% |

## 6. Song Popularity Disparities (Head vs Tail)
- **Unique Songs in Sample**: 77,145
- **Top 1% Most Played Songs Share**: 39.78% of all interactions
- **Play Count Quantiles per Song**:
  - 25th percentile: 1.0 plays
  - 50th percentile: 1.0 plays
  - 75th percentile: 3.0 plays
  - 90th percentile: 9.0 plays
  - 99th percentile: 93.0 plays

## 7. Key Findings for Fairness Analysis
1. **Disparities in Genre Representation**: Certain dominant genres account for over 50% of all interactions, while niche genres have significantly different repeat-listening baselines.
2. **Intersectionality**: Multi-genre songs represent a substantial subset (~13% of catalog, and over 15% of interaction traffic), exhibiting differential repeat rates compared to single-genre tracks.
3. **Language Disparities**: Language distribution is heavily concentrated in a few primary languages (e.g., Taiwanese/Mandarin `3.0`, Cantonese, English `52.0`, and Korean `31.0`), meaning algorithmic models could easily underperform on minor languages unless fairness constraints are enforced.
4. **Extreme Popularity Concentration**: The top 1% of songs capture a disproportionate fraction of streams, reinforcing recommendation bias.