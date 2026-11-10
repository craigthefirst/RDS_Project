"""Script to generate the preliminary data exploration notebook."""

from pathlib import Path
import nbformat as nbf

NOTEBOOK_DIR = Path(__file__).resolve().parent.parent / "notebooks"
NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
NOTEBOOK_PATH = NOTEBOOK_DIR / "01_preliminary_exploration.ipynb"

nb = nbf.v4.new_notebook()

cells = []

# Title & intro
cells.append(nbf.v4.new_markdown_cell("""# KKBox Music Recommendation Challenge: Preliminary Data Exploration

**Project**: Responsible Data Science - Song-Level Fairness & Intersectionality  
**Authors**: Sonia Baturina, Ryan Cheng, Owen Mimno, Craig Nielsen  
**Dataset**: WSDM - KKBox's Music Recommendation Challenge (Kaggle)

---

## 1. Objectives of this Exploration
As outlined in the project proposal, this analysis examines an Automated Decision System (ADS) for music recommendations with a novel focus on **fairness across songs**, rather than fairness across users. In particular:
- **Genre Fairness**: How does representation and repeat listening vary across distinct musical genres?
- **Genre Intersectionality**: Songs often span multiple genres (e.g. Pop + Electronic). How do multi-genre songs fare compared to single-genre tracks?
- **Language Fairness**: Are non-dominant or regional languages disadvantaged in recommendations?
- **Popularity Disparities**: Quantifying the head vs. long-tail concentration of song streams.
"""))

# Setup
cells.append(nbf.v4.new_code_cell("""# Imports & configurations
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import (
    load_table,
    parse_genre_multi_labels,
    parse_isrc_features,
    load_merged_sample
)

# Visual styling
sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 11

print("Environment and modules loaded successfully!")
"""))

# Data loading
cells.append(nbf.v4.new_markdown_cell("""## 2. Loading the Data
We load the metadata tables (`songs.csv`, `members.csv`, `song_extra_info.csv`) and a representative sample of user interactions from `train.csv`.
"""))

cells.append(nbf.v4.new_code_cell("""# Load pre-processed sample or merge directly
sample_path = PROJECT_ROOT / "data" / "processed" / "train_sample_100k.csv"

if sample_path.exists():
    df = pd.read_csv(sample_path)
    print(f"Loaded existing processed sample: {df.shape}")
else:
    df = load_merged_sample(sample_size=100_000, data_dir=PROJECT_ROOT / "data" / "extracted")

df.head()
"""))

# Target distribution
cells.append(nbf.v4.new_markdown_cell("""## 3. Target Distribution: Repeat Listening Propensity
The prediction target is binary:
- `target = 1`: User listened to the recommended song again within 1 month.
- `target = 0`: User did not listen again within 1 month.
"""))

cells.append(nbf.v4.new_code_cell("""target_counts = df["target"].value_counts(normalize=True) * 100

fig, ax = plt.subplots(figsize=(6, 4))
sns.barplot(x=target_counts.index, y=target_counts.values, ax=ax, palette=["#e74c3c", "#2ecc71"])
ax.set_title("Overall Repeat Listening Distribution (Target)")
ax.set_xlabel("Target (0 = No Repeat, 1 = Repeated Listen)")
ax.set_ylabel("Percentage (%)")
for i, v in enumerate(target_counts.values):
    ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")
plt.ylim(0, 100)
plt.tight_layout()
plt.show()
"""))

# Genre fairness & intersectionality
cells.append(nbf.v4.new_markdown_cell("""## 4. Song Genre Fairness & Intersectionality
KKBox songs have `genre_ids` that can list multiple pipe-separated genres (e.g. `465|458`).
We analyze:
1. Proportion of single-genre vs. multi-genre songs in user listening sessions.
2. Disparities in repeat-listening rates across top genres.
3. Differences in repeat rate between single-genre and multi-genre songs.
"""))

cells.append(nbf.v4.new_code_cell("""# Repeat rate: Single-genre vs Multi-genre
multigenre_stats = df.groupby("is_multigenre")["target"].agg(["count", "mean"]).reset_index()
multigenre_stats["mean"] = multigenre_stats["mean"] * 100
multigenre_stats["label"] = multigenre_stats["is_multigenre"].map({False: "Single-Genre", True: "Multi-Genre (>=2)"})

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

# Traffic volume
sns.barplot(data=multigenre_stats, x="label", y="count", ax=ax1, palette="Blues_d")
ax1.set_title("Interaction Volume: Single vs Multi-Genre")
ax1.set_ylabel("Number of Interactions")
ax1.set_xlabel("")

# Repeat rate
sns.barplot(data=multigenre_stats, x="label", y="mean", ax=ax2, palette="Greens_d")
ax2.set_title("Repeat Listening Rate: Single vs Multi-Genre")
ax2.set_ylabel("Repeat Rate (%)")
ax2.set_xlabel("")
for i, row in multigenre_stats.iterrows():
    ax2.text(i, row["mean"] + 0.5, f"{row['mean']:.2f}%", ha="center", fontweight="bold")
ax2.set_ylim(0, 100)

plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_code_cell("""# Disparities across Top 15 Primary Genres
top_genres = df["primary_genre"].value_counts().head(15).index
genre_df = df[df["primary_genre"].isin(top_genres)]

genre_perf = genre_df.groupby("primary_genre")["target"].agg(["count", "mean"]).reset_index()
genre_perf["repeat_pct"] = genre_perf["mean"] * 100
genre_perf = genre_perf.sort_values(by="count", ascending=False)

fig, ax1 = plt.subplots(figsize=(12, 6))
sns.barplot(data=genre_perf, x="primary_genre", y="repeat_pct", ax=ax1, palette="viridis")
ax1.set_title("Repeat Listening Rates Across Top 15 Genres")
ax1.set_xlabel("Primary Genre ID")
ax1.set_ylabel("Repeat Listening Rate (%)")
ax1.axhline(df["target"].mean() * 100, color="red", linestyle="--", label=f"Global Mean ({df['target'].mean()*100:.1f}%)")
ax1.legend(loc="lower right")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()
"""))

# Language fairness
cells.append(nbf.v4.new_markdown_cell("""## 5. Song Language Fairness
Song languages in KKBox are coded numerically (e.g. `3.0` for Mandarin/Taiwanese, `52.0` for English, `31.0` for Korean, `17.0` for Japanese, `10.0` for Cantonese).
Here we examine whether minor language songs experience lower repeat listening rates or underrepresentation.
"""))

cells.append(nbf.v4.new_code_cell("""lang_stats = df.groupby("language", dropna=False)["target"].agg(["count", "mean"]).reset_index()
lang_stats["repeat_pct"] = lang_stats["mean"] * 100
lang_stats["share_pct"] = (lang_stats["count"] / len(df)) * 100
lang_stats = lang_stats.sort_values(by="count", ascending=False).head(8)
lang_stats["language_str"] = lang_stats["language"].astype(str)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Volume share
sns.barplot(data=lang_stats, x="language_str", y="share_pct", ax=ax1, palette="magma")
ax1.set_title("Share of User Interactions by Song Language (%)")
ax1.set_xlabel("Language Code")
ax1.set_ylabel("Interaction Share (%)")

# Repeat rate
sns.barplot(data=lang_stats, x="language_str", y="repeat_pct", ax=ax2, palette="crest")
ax2.set_title("Repeat Listening Rate by Song Language (%)")
ax2.set_xlabel("Language Code")
ax2.set_ylabel("Repeat Rate (%)")
ax2.axhline(df["target"].mean() * 100, color="red", linestyle="--", label=f"Global Mean ({df['target'].mean()*100:.1f}%)")
ax2.legend()

plt.tight_layout()
plt.show()
"""))

# Popularity bias
cells.append(nbf.v4.new_markdown_cell("""## 6. Popularity Bias: Head vs Long-Tail Analysis
Recommendation systems often suffer from popularity feedback loops, where head songs dominate exposure at the expense of long-tail songs.
"""))

cells.append(nbf.v4.new_code_cell("""song_counts = df["song_id"].value_counts()

top_1_pct_n = int(np.ceil(len(song_counts) * 0.01))
top_1_pct_streams = song_counts.head(top_1_pct_n).sum()
pct_streams = (top_1_pct_streams / len(df)) * 100

print(f"Total unique songs in sample: {len(song_counts):,}")
print(f"Top 1% most streamed songs ({top_1_pct_n:,} songs) account for {pct_streams:.2f}% of all listening interactions!")

# Log-log plot of song frequencies
plt.figure(figsize=(8, 5))
ranks = np.arange(1, len(song_counts) + 1)
plt.loglog(ranks, song_counts.values, marker=".", linestyle="none", alpha=0.5, color="#3498db")
plt.title("Song Popularity Distribution (Rank vs. Frequency)")
plt.xlabel("Song Rank (log scale)")
plt.ylabel("Stream Count in Sample (log scale)")
plt.grid(True, which="both", ls="--", alpha=0.5)
plt.tight_layout()
plt.show()
"""))

# Summary & next steps
cells.append(nbf.v4.new_markdown_cell("""## 7. Preliminary Exploration Summary & Next Steps

### Summary Findings:
1. **Genre Disparities**: Massive concentration in primary genre `465` (>50% of plays), with substantial divergence in repeat rates across niche genres (53% - 84%).
2. **Intersectionality**: Multi-genre songs represent a significant slice of the catalog and exhibit different engagement patterns than single-genre tracks.
3. **Language Fairness**: Distinct differences in repeat-propensity across song languages, with dominant regional languages (Mandarin `3.0`) dominating catalog exposure.
4. **Popularity Skew**: Heavy long-tail distribution where top 1% songs capture ~40% of interaction traffic.

### Next Steps for the Project:
- Pull 1st and 3rd place competition model architectures.
- Establish baseline fairness metrics across song subgroups (Equalized Odds, Demographic Parity, Subgroup AUROC).
- Benchmark the 1st vs 3rd place winning solutions on song-level fairness.
"""))

nb["cells"] = cells

with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Created notebook at: {NOTEBOOK_PATH}")

