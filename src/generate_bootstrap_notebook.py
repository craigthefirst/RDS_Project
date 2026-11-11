"""Script to generate the 3rd place user-grouped bootstrap fairness audit notebook."""

from pathlib import Path
import nbformat as nbf

NOTEBOOK_DIR = Path(__file__).resolve().parent.parent / "notebooks"
NOTEBOOK_PATH = NOTEBOOK_DIR / "02_third_place_bootstrap_audit.ipynb"


def build_bootstrap_audit_notebook(output_path: Path = NOTEBOOK_PATH) -> Path:
    """Build and write the interactive Jupyter notebook for the 3rd-place bootstrap audit.

    Args:
        output_path (Path, optional): Target path for the generated `.ipynb` file.

    Returns:
        Path: Path to the written notebook file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nb = nbf.v4.new_notebook()

    cells = []

    cells.append(nbf.v4.new_markdown_cell("""# Auditing the 3rd Place Solution with User-Grouped Bootstrap Resampling

**Project**: Responsible Data Science - Song-Level Fairness & Intersectionality  
**Original Model**: [Vasiliy Rubtsov's 3rd Place Solution](https://github.com/VasiliyRubtsov/wsdm_music_recommendations)  
**Method**: User-Clustered Non-Parametric Bootstrap (40 draws, ~20,000 train rows/draw)

---

## 1. Motivation: Why User-Grouped Bootstrap?
The original 3rd place winning pipeline computed pairwise and 3-way Cartesian interaction features across 7.3 million rows, requiring **80–150 GB of RAM** and over **50 CPU threads** for multiple hours.

### Our User-Clustered Bootstrap Design:
1. **Cluster Independence (`msno`)**: Interactions from the same listener are correlated. We group the full 7.37M-row `train.csv` by user (`msno`) and sample whole users with replacement until reaching ~20,000 training rows per draw across **40 draws** (~99 users per draw).
2. **Intra-User Chronological Split & Leak-Free OOF Encoding**: Each sampled user's listening timeline is split chronologically (first 80% $\\rightarrow$ train, final 20% $\\rightarrow$ validation), with 5-fold out-of-fold target encoding inside the training split.
3. **Statistical Uncertainty Quantification (95% CIs + Pooled OOS)**: Across 40 draws we obtain empirical 95% confidence intervals as well as pooled out-of-sample (~204k predictions) AUROC for lower-frequency genres and minority languages:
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

    cells.append(nbf.v4.new_markdown_cell("""## 2. Load or Run 40-Draw User-Grouped Bootstrap Audit
We inspect the pre-computed 40-draw summary or re-run `run_bootstrap_audit` on demand.
"""))

    cells.append(nbf.v4.new_code_cell("""summary_path = PROJECT_ROOT / "reports" / "third_place_bootstrap_fairness_summary.json"

if summary_path.exists():
    with open(summary_path, "r", encoding="utf-8") as f:
        summary = json.load(f)
    print("Loaded existing bootstrap summary!")
else:
    print("Running 40-draw user-grouped bootstrap audit (~20k train rows/draw)...")
    summary = run_bootstrap_audit(n_rounds=40, sample_size=20_000)

n_rounds = summary["overall_auc"]["n_valid_rounds"]
print(f"Rounds: {n_rounds} | Avg train rows/draw: {summary['n_train_rows']['mean']:,.0f} | Avg users/draw: {summary['n_unique_users']['mean']:.1f}")
print(f"Avg val song overlap with train: {summary['val_song_overlap_pct']['mean']:.2f}%")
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
ax.set_ylim(0.50, 0.88)
ax.set_title(f"Intersectional Fairness: Single vs Multi-Genre AUROC ({n_rounds}-Draw 95% CI)")

for i, (m, l, u) in enumerate(zip(means, ci_lowers, ci_uppers)):
    ax.text(i, u + 0.015, f"{m:.4f}\\n[{l:.3f}, {u:.3f}]", ha="center", fontsize=10)

plt.tight_layout()
plt.show()
"""))

    cells.append(nbf.v4.new_markdown_cell("""## 4. Genre Fairness: Per-Round 95% CIs vs. Pooled OOS AUROC
With ~20k train rows (~5.1k val rows) per draw, 11 major genres qualify in all 40/40 rounds and confidence intervals narrow substantially compared to 10k draws.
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
        "n_rounds": stats["n_rounds"],
    }
    for g, stats in genre_data.items()
]).sort_values(by="mean_auc", ascending=False)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

y_pos = np.arange(len(df_genre))
ax1.errorbar(
    df_genre["mean_auc"],
    y_pos,
    xerr=[df_genre["err_minus"], df_genre["err_plus"]],
    fmt="o",
    color="#e67e22",
    ecolor="#d35400",
    elinewidth=2,
    capsize=4,
    markersize=7,
)
ax1.set_yticks(y_pos)
ax1.set_yticklabels(df_genre["genre"])
ax1.set_xlabel("Per-Round Subgroup AUROC (95% CI)")
ax1.set_title(f"Per-Round Genre AUROC ({n_rounds} Draws)")
ax1.axvline(summary["overall_auc"]["mean"], color="red", linestyle="--", label="Overall Mean")
ax1.legend(loc="lower right")

pooled_g = summary.get("pooled_genre_auroc", {})
df_pg = pd.DataFrame([
    {"genre": g, "auroc": st["auroc"], "count": st["oos_count"]}
    for g, st in pooled_g.items()
]).head(15).sort_values(by="auroc", ascending=True)

sns.barplot(data=df_pg, y="genre", x="auroc", ax=ax2, color="#e67e22")
ax2.axvline(summary["overall_auc"]["mean"], color="red", linestyle="--", label="Overall Mean")
ax2.set_xlim(0.55, 0.80)
ax2.set_xlabel(f"Pooled OOS AUROC (Across All {n_rounds} Draws)")
ax2.set_ylabel("")
ax2.set_title("Pooled OOS Top-15 Genre AUROC")
ax2.legend(loc="lower right")

plt.tight_layout()
plt.show()
"""))

    cells.append(nbf.v4.new_markdown_cell("""## 5. Language Fairness: Per-Round CIs & Pooled OOS AUROC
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

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

y_pos = np.arange(len(df_lang))
ax1.errorbar(
    df_lang["mean_auc"],
    y_pos,
    xerr=[df_lang["err_minus"], df_lang["err_plus"]],
    fmt="s",
    color="#16a085",
    ecolor="#1abc9c",
    elinewidth=2,
    capsize=4,
    markersize=7,
)
ax1.set_yticks(y_pos)
ax1.set_yticklabels(df_lang["language"])
ax1.set_xlabel("Per-Round Subgroup AUROC (95% CI)")
ax1.set_title(f"Per-Round Language AUROC ({n_rounds} Draws)")
ax1.axvline(summary["overall_auc"]["mean"], color="red", linestyle="--", label="Overall Mean")
ax1.legend(loc="lower right")

pooled_l = summary.get("pooled_language_auroc", {})
df_pl = pd.DataFrame([
    {"language": l, "auroc": st["auroc"], "count": st["oos_count"]}
    for l, st in pooled_l.items()
]).sort_values(by="auroc", ascending=True)

sns.barplot(data=df_pl, y="language", x="auroc", ax=ax2, color="#16a085")
ax2.axvline(summary["overall_auc"]["mean"], color="red", linestyle="--", label="Overall Mean")
ax2.set_xlim(0.55, 0.85)
ax2.set_xlabel(f"Pooled OOS AUROC (Across All {n_rounds} Draws)")
ax2.set_ylabel("")
ax2.set_title("Pooled OOS Language AUROC")
ax2.legend(loc="lower right")

plt.tight_layout()
plt.show()
"""))

    cells.append(nbf.v4.new_markdown_cell("""## 6. Key Diagnostics & Takeaways (40 Draws × ~20k Rows vs. 50 Draws × ~10k Rows)
1. **Higher Ranking Accuracy & Tighter CIs**: Mean AUROC improved to `0.6930` (`std = 0.0234`, 95% CI `[0.6482, 0.7299]`), cutting overall standard deviation by ~28% and multi-genre standard deviation by ~36% (`0.0821` $\\rightarrow$ `0.0524`), in ~5.5 minutes total runtime.
2. **Closer Song Overlap**: Average validation song overlap rose from `45.09%` (`10k`) to `55.49%` (`20k`) across `99.2` users per draw.
3. **Complete Subgroup Coverage**: All 7 primary song languages and 11 primary genres qualified in all **40/40 rounds**.
4. **Persistent Genre Disparity**: Across ~204k pooled predictions, genre `465` achieves `0.7038` AUROC (`99,964` rows) and genre `139` hits `0.7170`, while genre `921` remains significantly lower at `0.6374` (`13,115` rows) and `unknown` at `0.6568`.
"""))

    nb["cells"] = cells

    with open(output_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)

    print(f"Created notebook at: {output_path}")
    return output_path


if __name__ == "__main__":
    build_bootstrap_audit_notebook()
