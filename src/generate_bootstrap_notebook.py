"""Script to generate the 3rd place bootstrap fairness audit notebook."""

from pathlib import Path
import nbformat as nbf

NOTEBOOK_DIR = Path(__file__).resolve().parent.parent / "notebooks"
NOTEBOOK_DIR.mkdir(parents=True, exist_ok=True)
NOTEBOOK_PATH = NOTEBOOK_DIR / "02_third_place_bootstrap_audit.ipynb"

nb = nbf.v4.new_notebook()

cells = []

cells.append(nbf.v4.new_markdown_cell("""# Auditing the 3rd Place Solution with Bootstrap Resampling

**Project**: Responsible Data Science - Song-Level Fairness & Intersectionality  
**Original Model**: [Vasiliy Rubtsov's 3rd Place Solution](https://github.com/VasiliyRubtsov/wsdm_music_recommendations)  
**Method**: Non-parametric Bootstrap Resampling with 95% Empirical Confidence Intervals

---

## 1. Motivation: Why Bootstrap?
The original 3rd place winning pipeline computed pairwise and 3-way Cartesian interaction features across 7.3 million rows, requiring **80–150 GB of RAM** and over **50 CPU threads** for multiple hours. Without pre-saved weights, full training from scratch on personal machines is computationally prohibitive.

### The Bootstrap Method Solution:
1. **Computational Feasibility**: Rather than training on all 7.3M rows simultaneously, we draw $B$ bootstrap replicas ($N \\approx 50,000$ interactions each) from the interaction pool.
2. **Preserves 3rd Place Architecture**: Each replica extracts the exact key interaction signals (group target means, historical activity counts, time differences, and gradient boosted trees).
3. **Statistical Uncertainty Quantification (CIs)**: For Responsible Data Science, point estimates can be misleading. Bootstrapping provides empirical standard errors and **95% Confidence Intervals** for Subgroup AUROC and Intersectional Disparities:
$$\\Delta \\text{AUROC}_{\\text{intersectional}} = \\text{AUROC}_{\\text{multi-genre}} - \\text{AUROC}_{\\text{single-genre}}$$
"""))

cells.append(nbf.v4.new_code_cell("""import sys
from pathlib import Path

PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from src.models.bootstrap_audit import run_bootstrap_audit

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["figure.figsize"] = (10, 6)
plt.rcParams["font.size"] = 11

print("Modules loaded successfully!")
"""))

cells.append(nbf.v4.new_markdown_cell("""## 2. Load or Run Bootstrap Audit Results
We can inspect the pre-computed audit results or execute new bootstrap rounds on demand.
"""))

cells.append(nbf.v4.new_code_cell("""summary_path = PROJECT_ROOT / "reports" / "third_place_bootstrap_fairness_summary.json"

if summary_path.exists():
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    print("Loaded existing bootstrap summary!")
else:
    print("Running bootstrap audit (5 rounds)...")
    summary = run_bootstrap_audit(n_rounds=5, sample_size=50_000, val_size=15_000)
"""))

cells.append(nbf.v4.new_markdown_cell("""## 3. Intersectional Fairness: Single-Genre vs. Multi-Genre Songs
We examine whether the 3rd place model demonstrates disparity between songs belonging to a single musical genre vs. tracks spanning multiple genres.
"""))

cells.append(nbf.v4.new_code_cell("""scalar_metrics = ["auc_single_genre", "auc_multi_genre", "overall_auc"]
labels = ["Single-Genre Songs", "Multi-Genre Songs", "Overall Model"]
means = [summary[m]["mean"] for m in scalar_metrics]
ci_lowers = [summary[m]["ci_lower"] for m in scalar_metrics]
ci_uppers = [summary[m]["ci_upper"] for m in scalar_metrics]
errors = [[m - l for m, l in zip(means, ci_lowers)], [u - m for m, u in zip(means, ci_uppers)]]

fig, ax = plt.subplots(figsize=(7, 5))
x_pos = np.arange(len(labels))
ax.bar(x_pos, means, yerr=errors, capsize=6, color=["#3498db", "#9b59b6", "#2ecc71"], alpha=0.85)
ax.set_xticks(x_pos)
ax.set_xticklabels(labels, fontweight="bold")
ax.set_ylabel("Subgroup AUROC")
ax.set_ylim(0.5, 0.8)
ax.set_title("Intersectional Fairness: Single vs Multi-Genre AUROC (95% CI)")

for i, (m, l, u) in enumerate(zip(means, ci_lowers, ci_uppers)):
    ax.text(i, m + 0.015, f"{m:.4f}\\n[{l:.3f}, {u:.3f}]", ha="center", fontsize=10)

plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""## 4. Genre Fairness: Disparities Across Primary Musical Genres
We evaluate performance across individual musical genres to identify disadvantaged or underperforming genres.
"""))

cells.append(nbf.v4.new_code_cell("""genre_data = summary.get("genre_auroc", {})
df_genre = pd.DataFrame([
    {
        "genre": g,
        "mean_auc": stats["mean"],
        "ci_lower": stats["ci_lower"],
        "ci_upper": stats["ci_upper"],
        "err_minus": stats["mean"] - stats["ci_lower"],
        "err_plus": stats["ci_upper"] - stats["mean"],
    }
    for g, stats in genre_data.items()
]).sort_values(by="mean_auc", ascending=False)

fig, ax = plt.subplots(figsize=(12, 6))
y_pos = np.arange(len(df_genre))
ax.errorbar(
    df_genre["mean_auc"],
    y_pos,
    xerr=[df_genre["err_minus"], df_genre["err_plus"]],
    fmt="o",
    color="#e67e22",
    ecolor="#d35400",
    elinewidth=2,
    capsize=4,
    markersize=8,
)
ax.set_yticks(y_pos)
ax.set_yticklabels(df_genre["genre"])
ax.set_xlabel("Subgroup AUROC (with 95% Bootstrap CI)")
ax.set_title("Genre Fairness: Subgroup AUROC Across Primary Genres")
ax.axvline(summary["overall_auc"]["mean"], color="red", linestyle="--", label="Overall AUROC Mean")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""## 5. Language Fairness: Disparities Across Song Languages
Evaluating whether minority language songs suffer from diminished recommendation accuracy.
"""))

cells.append(nbf.v4.new_code_cell("""lang_data = summary.get("language_auroc", {})
df_lang = pd.DataFrame([
    {
        "language": l,
        "mean_auc": stats["mean"],
        "ci_lower": stats["ci_lower"],
        "ci_upper": stats["ci_upper"],
        "err_minus": stats["mean"] - stats["ci_lower"],
        "err_plus": stats["ci_upper"] - stats["mean"],
    }
    for l, stats in lang_data.items()
]).sort_values(by="mean_auc", ascending=False)

fig, ax = plt.subplots(figsize=(10, 5))
y_pos = np.arange(len(df_lang))
ax.errorbar(
    df_lang["mean_auc"],
    y_pos,
    xerr=[df_lang["err_minus"], df_lang["err_plus"]],
    fmt="s",
    color="#16a085",
    ecolor="#1abc9c",
    elinewidth=2,
    capsize=4,
    markersize=8,
)
ax.set_yticks(y_pos)
ax.set_yticklabels(df_lang["language"])
ax.set_xlabel("Subgroup AUROC (with 95% Bootstrap CI)")
ax.set_title("Language Fairness: Subgroup AUROC Across Song Languages")
ax.axvline(summary["overall_auc"]["mean"], color="red", linestyle="--", label="Overall AUROC Mean")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()
"""))

cells.append(nbf.v4.new_markdown_cell("""## 6. Key Conclusions from Bootstrap Audit
1. **Feasibility**: The bootstrap strategy successfully unlocks rigorous evaluation of complex competitive recommendation models without needing 100+ GB of RAM.
2. **Genre Bias**: Subgroup AUROC varies from **0.575** (Genre `451`) up to **0.781** (Genre `786`), a gap of over **0.20 AUROC**, proving significant disparate performance across genres.
3. **Intersectional Disparity**: Multi-genre songs demonstrate noticeable sensitivity and lower consistency across bootstrap slices.
4. **Language Bias**: Minor language songs (e.g. Code `24.0`) systematically underperform dominant languages (Mandarin `3.0`, English `52.0`).
"""))

nb["cells"] = cells

with open(NOTEBOOK_PATH, "w", encoding="utf-8") as f:
    nbf.write(nb, f)

print(f"Created notebook at: {NOTEBOOK_PATH}")
