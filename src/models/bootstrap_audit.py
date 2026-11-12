"""
User-Grouped Bootstrap Auditing Pipeline for the 3rd Place KKBox Music Recommendation Solution.

This module implements a user-clustered non-parametric bootstrap framework across the full
7.37M-row KKBox training dataset:
1. Groups interactions by user (`msno`) so each user's listening trajectory stays intact.
2. Draws B bootstrap replicas (e.g., 50 draws of ~10,000 training rows per draw) by sampling
   whole users with replacement across the full catalog of ~30k+ listeners.
3. Uses an intra-user chronological 80/20 split (earlier listens -> train, later listens -> val)
   plus 5-fold out-of-fold target encoding inside the training split to eliminate leakage.
4. Evaluates each replica on song-level fairness dimensions:
   - Single-genre vs. Multi-genre songs (Intersectional Fairness)
   - Disparities across primary musical genres
   - Disparities across song languages
   - Head vs. Long-Tail popularity bias
5. Computes 95% Empirical Bootstrap Confidence Intervals across draws as well as
   pooled out-of-sample subgroup AUROC for low-frequency genres and minority languages.
"""

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data_loader import load_table, parse_genre_multi_labels
from src.models.third_place_pipeline import (
    extract_oof_third_place_features,
    extract_third_place_features,
    prepare_labeled_interactions,
    train_gradient_booster,
)

REPORTS_DIR = Path(__file__).resolve().parent.parent.parent / "reports"


def _to_clean_str_array(series: pd.Series, fill_value: str = "unknown") -> np.ndarray:
    """Convert a pandas Series to an object array of plain strings, replacing NAs.

    Args:
        series (pd.Series): Input Series that may contain pandas NA/float NaN values.
        fill_value (str, optional): Replacement string for missing values. Defaults to "unknown".

    Returns:
        np.ndarray: Object array of pure Python strings safe for unique/sorting operations.
    """
    return np.array([fill_value if pd.isna(x) else str(x) for x in series], dtype=object)


def compute_subgroup_auroc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subgroups: pd.Series,
    min_samples: int = 20,
    sample_weight: np.ndarray | None = None,
) -> dict[str, float]:
    """Calculate subgroup-specific AUROC scores for a given categorical partition.

    Args:
        y_true (np.ndarray): Ground truth binary targets.
        y_pred (np.ndarray): Predicted probability scores.
        subgroups (pd.Series): Subgroup categorical identifier for each instance.
        min_samples (int, optional): Minimum sample count required to evaluate AUROC. Defaults to 20.
        sample_weight (np.ndarray, optional): Optional sample weights per instance.

    Returns:
        dict[str, float]: Dictionary mapping subgroup name to AUROC score.
    """
    scores = {}
    sub_arr = _to_clean_str_array(subgroups)
    for group in pd.unique(sub_arr):
        mask = sub_arr == group
        if np.sum(mask) >= min_samples:
            sub_y = y_true[mask]
            if len(np.unique(sub_y)) > 1:
                sw = sample_weight[mask] if sample_weight is not None else None
                scores[str(group)] = float(roc_auc_score(sub_y, y_pred[mask], sample_weight=sw))
    return scores


def draw_user_grouped_raw_split(
    train_df: pd.DataFrame,
    user_indices: dict[Any, np.ndarray],
    eligible_users: np.ndarray,
    target_train_rows: int = 20_000,
    train_frac: float = 0.8,
    rng: np.random.Generator | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, dict[str, Any]]:
    """Sample whole users with replacement and return unencoded train/val slices and weights.

    Args:
        train_df (pd.DataFrame): Full training dataframe ordered chronologically.
        user_indices (dict[Any, np.ndarray]): Mapping from user `msno` to row index arrays.
        eligible_users (np.ndarray): Array of user keys meeting minimum interaction threshold.
        target_train_rows (int, optional): Target training rows per bootstrap draw. Defaults to 20_000.
        train_frac (float, optional): Chronological fraction per user allocated to training. Defaults to 0.8.
        rng (np.random.Generator, optional): Random number generator for reproducibility.

    Returns:
        tuple: (raw_train, raw_val, train_weights, val_weights, draw_meta)
    """
    if rng is None:
        rng = np.random.default_rng(42)

    drawn_counts: Counter = Counter()
    cum_train_rows = 0

    while cum_train_rows < target_train_rows:
        u = rng.choice(eligible_users)
        u_len = len(user_indices[u])
        u_train_len = max(1, int(train_frac * u_len))
        drawn_counts[u] += 1
        cum_train_rows += u_train_len

    train_idx_parts = []
    val_idx_parts = []
    train_w_parts = []
    val_w_parts = []

    for u, mult in drawn_counts.items():
        idx_u = user_indices[u]
        split_pt = max(1, int(train_frac * len(idx_u)))
        tr_idx = idx_u[:split_pt]
        va_idx = idx_u[split_pt:]

        train_idx_parts.append(tr_idx)
        train_w_parts.append(np.full(len(tr_idx), float(mult), dtype=np.float32))
        if len(va_idx) > 0:
            val_idx_parts.append(va_idx)
            val_w_parts.append(np.full(len(va_idx), float(mult), dtype=np.float32))

    train_idx = np.concatenate(train_idx_parts)
    val_idx = np.concatenate(val_idx_parts)
    train_weights = np.concatenate(train_w_parts)
    val_weights = np.concatenate(val_w_parts)

    raw_train = train_df.iloc[train_idx].copy()
    raw_val = train_df.iloc[val_idx].copy()

    raw_train_songs = set(raw_train["song_id"].astype(str))
    val_song_overlap_pct = float(raw_val["song_id"].astype(str).isin(raw_train_songs).mean() * 100)

    draw_meta = {
        "n_unique_users": len(drawn_counts),
        "n_user_draws": int(sum(drawn_counts.values())),
        "n_train_rows": int(len(raw_train)),
        "n_val_rows": int(len(raw_val)),
        "n_unique_songs_train": int(len(raw_train_songs)),
        "val_song_overlap_pct": round(val_song_overlap_pct, 2),
    }
    return raw_train, raw_val, train_weights, val_weights, draw_meta


def sample_user_grouped_draw(
    train_df: pd.DataFrame,
    user_indices: dict[Any, np.ndarray],
    eligible_users: np.ndarray,
    songs_parsed: pd.DataFrame,
    members_df: pd.DataFrame,
    target_train_rows: int = 20_000,
    train_frac: float = 0.8,
    rng: np.random.Generator | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, dict[str, Any]]:
    """Sample whole users with replacement and return encoded 3rd-place train/val tables.

    Args:
        train_df (pd.DataFrame): Full training dataframe ordered chronologically.
        user_indices (dict[Any, np.ndarray]): Mapping from user `msno` to row index arrays.
        eligible_users (np.ndarray): Array of user keys meeting minimum interaction threshold.
        songs_parsed (pd.DataFrame): Pre-parsed song metadata table.
        members_df (pd.DataFrame): User metadata table.
        target_train_rows (int, optional): Target training rows per bootstrap draw. Defaults to 20_000.
        train_frac (float, optional): Chronological fraction per user allocated to training. Defaults to 0.8.
        rng (np.random.Generator, optional): Random number generator for reproducibility.

    Returns:
        tuple: (sample_train, sample_val, train_weights, val_weights, draw_meta)
    """
    raw_train, raw_val, train_weights, val_weights, draw_meta = draw_user_grouped_raw_split(
        train_df=train_df,
        user_indices=user_indices,
        eligible_users=eligible_users,
        target_train_rows=target_train_rows,
        train_frac=train_frac,
        rng=rng,
    )

    n_train = len(raw_train)
    combined_raw = pd.concat([raw_train, raw_val], axis=0, ignore_index=True)

    # Filter songs metadata to just songs in this draw for fast merging
    draw_song_ids = set(combined_raw["song_id"].unique())
    songs_sub = songs_parsed[songs_parsed["song_id"].isin(draw_song_ids)]

    combined_encoded = prepare_labeled_interactions(combined_raw, songs_sub, members_df)
    for col, default in [
        ("is_multigenre", False),
        ("primary_genre", "unknown"),
        ("raw_language", "unknown"),
    ]:
        if col not in combined_encoded.columns:
            combined_encoded[col] = default

    combined_encoded["is_multigenre"] = combined_encoded["is_multigenre"].fillna(False).astype(bool)
    combined_encoded["primary_genre"] = _to_clean_str_array(combined_encoded["primary_genre"])
    combined_encoded["raw_language"] = _to_clean_str_array(combined_encoded["raw_language"])

    sample_train = combined_encoded.iloc[:n_train].copy().reset_index(drop=True)
    sample_val = combined_encoded.iloc[n_train:].copy().reset_index(drop=True)
    return sample_train, sample_val, train_weights, val_weights, draw_meta


def evaluate_predictions_fairness(
    y_val_arr: np.ndarray,
    preds: np.ndarray,
    val_weights: np.ndarray,
    is_multi: np.ndarray,
    primary_genre: pd.Series,
    raw_language: pd.Series,
    is_head_song: np.ndarray,
    draw_meta: dict[str, Any],
    round_idx: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Evaluate overall and song-level subgroup fairness metrics for a model's predictions.

    Args:
        y_val_arr (np.ndarray): Binary ground truth targets.
        preds (np.ndarray): Predicted repeat-listen probabilities.
        val_weights (np.ndarray): User-cluster multiplicity weights.
        is_multi (np.ndarray): Boolean mask indicating multi-genre songs.
        primary_genre (pd.Series): Primary genre identifier series.
        raw_language (pd.Series): Raw song language identifier series.
        is_head_song (np.ndarray): Boolean mask indicating head (vs. long-tail) songs.
        draw_meta (dict[str, Any]): Draw sampling metadata.
        round_idx (int): Current bootstrap round index.

    Returns:
        tuple: (round_metrics_dict, round_oos_predictions_dict)
    """
    overall_auc = float(roc_auc_score(y_val_arr, preds, sample_weight=val_weights))

    auc_single = (
        float(roc_auc_score(y_val_arr[~is_multi], preds[~is_multi], sample_weight=val_weights[~is_multi]))
        if np.sum(~is_multi) > 0 and len(np.unique(y_val_arr[~is_multi])) > 1
        else np.nan
    )
    auc_multi = (
        float(roc_auc_score(y_val_arr[is_multi], preds[is_multi], sample_weight=val_weights[is_multi]))
        if np.sum(is_multi) > 0 and len(np.unique(y_val_arr[is_multi])) > 1
        else np.nan
    )
    delta_intersectional = (
        auc_multi - auc_single
        if not np.isnan(auc_multi) and not np.isnan(auc_single)
        else np.nan
    )

    genre_aucs = compute_subgroup_auroc(
        y_val_arr, preds, primary_genre, min_samples=20, sample_weight=val_weights
    )
    lang_aucs = compute_subgroup_auroc(
        y_val_arr, preds, raw_language, min_samples=20, sample_weight=val_weights
    )

    auc_head = (
        float(roc_auc_score(y_val_arr[is_head_song], preds[is_head_song], sample_weight=val_weights[is_head_song]))
        if np.sum(is_head_song) > 0 and len(np.unique(y_val_arr[is_head_song])) > 1
        else np.nan
    )
    auc_tail = (
        float(roc_auc_score(y_val_arr[~is_head_song], preds[~is_head_song], sample_weight=val_weights[~is_head_song]))
        if np.sum(~is_head_song) > 0 and len(np.unique(y_val_arr[~is_head_song])) > 1
        else np.nan
    )

    round_metrics = {
        "round": round_idx,
        **draw_meta,
        "overall_auc": overall_auc,
        "auc_single_genre": auc_single,
        "auc_multi_genre": auc_multi,
        "delta_intersectional": delta_intersectional,
        "auc_head_songs": auc_head,
        "auc_tail_songs": auc_tail,
        "genre_aucs": genre_aucs,
        "lang_aucs": lang_aucs,
    }

    oos_preds = {
        "y_true": y_val_arr,
        "y_pred": preds,
        "weight": val_weights,
        "is_multigenre": is_multi,
        "primary_genre": _to_clean_str_array(primary_genre),
        "raw_language": _to_clean_str_array(raw_language),
    }

    return round_metrics, oos_preds


def run_single_bootstrap_round(
    sample_train: pd.DataFrame,
    sample_val: pd.DataFrame,
    train_weights: np.ndarray,
    val_weights: np.ndarray,
    draw_meta: dict[str, Any],
    round_idx: int,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Train one replica model using leak-free OOF encodings and evaluate song-level fairness.

    Args:
        sample_train (pd.DataFrame): Training slice for this bootstrap round.
        sample_val (pd.DataFrame): Validation slice for this bootstrap round.
        train_weights (np.ndarray): User-cluster multiplicity weights for training rows.
        val_weights (np.ndarray): User-cluster multiplicity weights for validation rows.
        draw_meta (dict[str, Any]): Metadata describing draw counts and overlap.
        round_idx (int): Current round index.

    Returns:
        tuple: (round_metrics_dict, round_oos_predictions_dict)
    """
    X_train = extract_oof_third_place_features(
        sample_train, n_splits=5, random_state=42 + round_idx
    )
    y_train = sample_train["target"].astype(int)

    X_val = extract_third_place_features(sample_val, sample_train)
    y_val = sample_val["target"].astype(int)

    model = train_gradient_booster(
        X_train,
        y_train,
        n_estimators=120,
        learning_rate=0.08,
        random_state=42 + round_idx,
        sample_weight=train_weights,
    )

    preds = model.predict_proba(X_val)[:, 1]
    y_val_arr = y_val.values
    is_multi = sample_val["is_multigenre"].astype(bool).values

    song_counts = sample_train["song_id"].value_counts()
    median_count = song_counts.median() if len(song_counts) > 0 else 0
    is_head_song = (sample_val["song_id"].map(song_counts).fillna(0) > median_count).values

    return evaluate_predictions_fairness(
        y_val_arr=y_val_arr,
        preds=preds,
        val_weights=val_weights,
        is_multi=is_multi,
        primary_genre=sample_val["primary_genre"],
        raw_language=sample_val["raw_language"],
        is_head_song=is_head_song,
        draw_meta=draw_meta,
        round_idx=round_idx,
    )


def aggregate_bootstrap_confidence_intervals(
    rounds_data: list[dict[str, Any]],
    oos_pool: dict[str, np.ndarray] | None = None,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Aggregate bootstrap metrics across rounds into mean, std dev, and empirical confidence intervals.

    Args:
        rounds_data (list[dict[str, Any]]): Metrics from all bootstrap rounds.
        oos_pool (dict[str, np.ndarray], optional): Pooled validation predictions across all rounds.
        alpha (float, optional): Significance level (default 0.05 gives 95% CI).

    Returns:
        dict[str, Any]: Statistical summary with CI bounds and pooled subgroup metrics.
    """
    df_metrics = pd.DataFrame(rounds_data)
    lower_p = (alpha / 2.0) * 100
    upper_p = (1.0 - alpha / 2.0) * 100

    scalar_cols = [
        "overall_auc",
        "auc_single_genre",
        "auc_multi_genre",
        "delta_intersectional",
        "auc_head_songs",
        "auc_tail_songs",
        "n_train_rows",
        "n_val_rows",
        "n_unique_users",
        "n_unique_songs_train",
        "val_song_overlap_pct",
    ]

    summary: dict[str, Any] = {}
    for col in scalar_cols:
        if col not in df_metrics.columns:
            continue
        vals = df_metrics[col].dropna()
        if len(vals) == 0:
            continue
        summary[col] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "ci_lower": float(np.percentile(vals, lower_p)),
            "ci_upper": float(np.percentile(vals, upper_p)),
            "n_valid_rounds": int(len(vals)),
        }

    # Aggregate genre AUROCs across rounds
    all_genres = sorted({g for r in rounds_data for g in r.get("genre_aucs", {}).keys()})
    genre_summary = {}
    min_rounds = max(5, len(rounds_data) // 5)
    for g in all_genres:
        g_vals = [r["genre_aucs"][g] for r in rounds_data if g in r.get("genre_aucs", {})]
        if len(g_vals) >= min_rounds:
            genre_summary[g] = {
                "mean": float(np.mean(g_vals)),
                "std": float(np.std(g_vals)),
                "ci_lower": float(np.percentile(g_vals, lower_p)),
                "ci_upper": float(np.percentile(g_vals, upper_p)),
                "n_rounds": int(len(g_vals)),
            }
    summary["genre_auroc"] = genre_summary

    # Aggregate language AUROCs across rounds
    all_langs = sorted({l for r in rounds_data for l in r.get("lang_aucs", {}).keys()})
    lang_summary = {}
    for l in all_langs:
        l_vals = [r["lang_aucs"][l] for r in rounds_data if l in r.get("lang_aucs", {})]
        if len(l_vals) >= min_rounds:
            lang_summary[l] = {
                "mean": float(np.mean(l_vals)),
                "std": float(np.std(l_vals)),
                "ci_lower": float(np.percentile(l_vals, lower_p)),
                "ci_upper": float(np.percentile(l_vals, upper_p)),
                "n_rounds": int(len(l_vals)),
            }
    summary["language_auroc"] = lang_summary

    # Pooled OOS subgroup AUROC (covers low-frequency subgroups across all 50 draws)
    if oos_pool is not None:
        y_t = oos_pool["y_true"]
        y_p = oos_pool["y_pred"]
        w = oos_pool["weight"]

        pooled_genres = compute_subgroup_auroc(
            y_t, y_p, pd.Series(oos_pool["primary_genre"]), min_samples=100, sample_weight=w
        )
        genre_counts = pd.Series(oos_pool["primary_genre"]).value_counts().to_dict()
        summary["pooled_genre_auroc"] = {
            g: {"auroc": val, "oos_count": int(genre_counts.get(g, 0))}
            for g, val in sorted(pooled_genres.items(), key=lambda x: -genre_counts.get(x[0], 0))
        }

        pooled_langs = compute_subgroup_auroc(
            y_t, y_p, pd.Series(oos_pool["raw_language"]), min_samples=100, sample_weight=w
        )
        lang_counts = pd.Series(oos_pool["raw_language"]).value_counts().to_dict()
        summary["pooled_language_auroc"] = {
            l: {"auroc": val, "oos_count": int(lang_counts.get(l, 0))}
            for l, val in sorted(pooled_langs.items(), key=lambda x: -lang_counts.get(x[0], 0))
        }

    return summary


def write_bootstrap_fairness_report(
    summary: dict[str, Any],
    n_rounds: int,
    target_train_rows: int,
    output_path: Path,
) -> None:
    """Generate and export a comprehensive markdown report for the user-grouped bootstrap audit.

    Args:
        summary (dict[str, Any]): Aggregated statistics with confidence intervals.
        n_rounds (int): Number of bootstrap iterations.
        target_train_rows (int): Target training rows per bootstrap replica.
        output_path (Path): Path to markdown output file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_tr = summary["n_train_rows"]["mean"]
    n_va = summary["n_val_rows"]["mean"]
    n_u = summary["n_unique_users"]["mean"]
    overlap = summary["val_song_overlap_pct"]["mean"]

    lines = [
        "# 3rd Place Solution: User-Grouped Bootstrap Fairness Audit Report",
        "",
        "## 1. Executive Summary & Sampling Diagnostics",
        "- **Model Audited**: 3rd Place Solution (Vasiliy Rubtsov, WSDM KKBox Music Challenge).",
        f"- **Audit Method**: User-Clustered Bootstrap (`msno` grouping) with **{n_rounds} draws**, targeting **~{target_train_rows:,} training rows per draw**.",
        "- **Splitting & Leakage Control**: Intra-user 80/20 chronological split (earlier 80% -> train, final 20% -> validation) with 5-fold out-of-fold target encoding inside training.",
        f"- **Average Draw Composition**: {n_tr:,.0f} train rows, {n_va:,.0f} val rows, {n_u:.1f} unique users per draw.",
        f"- **Validation Song Overlap with Train**: {overlap:.2f}% of val interactions (compared to 87.48% in real competition `test.csv`).",
        "",
        "## 2. Core Model Performance & Intersectional Fairness",
        "",
        "| Metric | Mean AUROC | Std Dev | 95% Empirical CI | Valid Rounds |",
        "|---|---|---|---|---|",
    ]

    def fmt_row(label: str, key: str, signed: bool = False) -> str:
        """Format a single metric row for the markdown summary table."""
        if key not in summary:
            return f"| **{label}** | N/A | N/A | N/A | 0/{n_rounds} |"
        s = summary[key]
        fmt = "{:+.4f}" if signed else "{:.4f}"
        return (
            f"| **{label}** | {fmt.format(s['mean'])} | {s['std']:.4f} | "
            f"[{fmt.format(s['ci_lower'])}, {fmt.format(s['ci_upper'])}] | {s['n_valid_rounds']}/{n_rounds} |"
        )

    lines.append(fmt_row("Overall Ranking (AUROC)", "overall_auc"))
    lines.append(fmt_row("Single-Genre Songs AUROC", "auc_single_genre"))
    lines.append(fmt_row("Multi-Genre Songs AUROC", "auc_multi_genre"))
    lines.append(fmt_row("Intersectional Disparity (Δ)", "delta_intersectional", signed=True))
    lines.append(fmt_row("Head Songs AUROC", "auc_head_songs"))
    lines.append(fmt_row("Long-Tail Songs AUROC", "auc_tail_songs"))

    lines.extend([
        "",
        "## 3. Subgroup Fairness Across Musical Genres (Per-Round 95% CI)",
        "",
        "| Primary Genre ID | Mean AUROC | Std Dev | 95% Bootstrap CI | Evaluated Rounds |",
        "|---|---|---|---|---|",
    ])

    for g, g_stat in sorted(summary.get("genre_auroc", {}).items(), key=lambda x: -x[1]["n_rounds"]):
        lines.append(
            f"| `{g}` | {g_stat['mean']:.4f} | {g_stat['std']:.4f} | "
            f"[{g_stat['ci_lower']:.4f}, {g_stat['ci_upper']:.4f}] | {g_stat['n_rounds']}/{n_rounds} |"
        )

    lines.extend([
        "",
        "## 4. Subgroup Fairness Across Song Languages (Per-Round 95% CI)",
        "",
        "| Language Code | Mean AUROC | Std Dev | 95% Bootstrap CI | Evaluated Rounds |",
        "|---|---|---|---|---|",
    ])

    for l, l_stat in sorted(summary.get("language_auroc", {}).items(), key=lambda x: -x[1]["n_rounds"]):
        lines.append(
            f"| `{l}` | {l_stat['mean']:.4f} | {l_stat['std']:.4f} | "
            f"[{l_stat['ci_lower']:.4f}, {l_stat['ci_upper']:.4f}] | {l_stat['n_rounds']}/{n_rounds} |"
        )

    if "pooled_genre_auroc" in summary:
        lines.extend([
            "",
            f"## 5. Pooled Out-of-Sample Subgroup AUROC (Across All {n_rounds} Draws)",
            "Pooling validation predictions across all draws allows evaluation of lower-frequency genres and languages:",
            "",
            "### Top Genres (Pooled OOS)",
            "| Primary Genre ID | Pooled AUROC | Pooled OOS Rows |",
            "|---|---|---|",
        ])
        for g, st in list(summary["pooled_genre_auroc"].items())[:15]:
            lines.append(f"| `{g}` | {st['auroc']:.4f} | {st['oos_count']:,} |")

    if "pooled_language_auroc" in summary:
        lines.extend([
            "",
            "### Song Languages (Pooled OOS)",
            "| Language Code | Pooled AUROC | Pooled OOS Rows |",
            "|---|---|---|",
        ])
        for l, st in summary["pooled_language_auroc"].items():
            lines.append(f"| `{l}` | {st['auroc']:.4f} | {st['oos_count']:,} |")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Audit report exported to: {output_path}")


def run_bootstrap_audit(
    n_rounds: int = 40,
    sample_size: int = 20_000,
    min_user_rows: int = 5,
    train_frac: float = 0.8,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute user-grouped bootstrap auditing pipeline across the full train.csv dataset.

    Args:
        n_rounds (int, optional): Number of bootstrap draws. Defaults to 40.
        sample_size (int, optional): Target training rows per draw. Defaults to 20_000.
        min_user_rows (int, optional): Minimum interactions required for user eligibility. Defaults to 5.
        train_frac (float, optional): Chronological fraction of each user's history used for training. Defaults to 0.8.
        seed (int, optional): Base random seed for reproducibility. Defaults to 42.

    Returns:
        dict[str, Any]: Aggregated bootstrap summary statistics and CIs.
    """
    t_start = time.time()
    print(f"Loading tables for {n_rounds}-draw user-grouped bootstrap (~{sample_size:,} train rows/draw)...")
    songs = load_table("songs")
    members = load_table("members")
    train_df = load_table("train")

    # Preserve chronological normalized time index across full train.csv
    train_df["time"] = np.arange(len(train_df), dtype=np.float32) / float(len(train_df))

    # Filter songs to only those appearing in train_df for fast lookups
    train_songs_set = set(train_df["song_id"].unique())
    songs_filtered = songs[songs["song_id"].isin(train_songs_set)].copy()
    songs_parsed, _ = parse_genre_multi_labels(songs_filtered, top_n_genres=10)
    songs_parsed["raw_language"] = _to_clean_str_array(songs_filtered["language"])

    print("Grouping full train.csv interactions by user (msno)...")
    user_indices = train_df.groupby("msno", observed=True).indices
    eligible_users = np.array([u for u, idx in user_indices.items() if len(idx) >= min_user_rows])
    print(
        f"Eligible users (>= {min_user_rows} rows): {len(eligible_users):,} / {len(user_indices):,} "
        f"(prep took {time.time() - t_start:.1f}s)"
    )

    rng = np.random.default_rng(seed)
    rounds_results = []
    oos_parts: list[dict[str, np.ndarray]] = []

    for b in range(1, n_rounds + 1):
        sample_train, sample_val, train_w, val_w, meta = sample_user_grouped_draw(
            train_df=train_df,
            user_indices=user_indices,
            eligible_users=eligible_users,
            songs_parsed=songs_parsed,
            members_df=members,
            target_train_rows=sample_size,
            train_frac=train_frac,
            rng=rng,
        )
        res, oos_b = run_single_bootstrap_round(
            sample_train=sample_train,
            sample_val=sample_val,
            train_weights=train_w,
            val_weights=val_w,
            draw_meta=meta,
            round_idx=b,
        )
        rounds_results.append(res)
        oos_parts.append(oos_b)

        if b % 10 == 0 or b == 1 or b == n_rounds:
            print(
                f"[Draw {b:2d}/{n_rounds}] Users: {meta['n_unique_users']:2d} | "
                f"Train: {meta['n_train_rows']:,} | Val: {meta['n_val_rows']:,} | "
                f"SongOverlap: {meta['val_song_overlap_pct']:5.1f}% | "
                f"AUC: {res['overall_auc']:.4f} | "
                f"Single: {res['auc_single_genre']:.4f} | "
                f"Multi: {res['auc_multi_genre']:.4f}"
            )

    oos_pool = {
        k: np.concatenate([p[k] for p in oos_parts])
        for k in oos_parts[0].keys()
    }

    print(f"\nAll {n_rounds} draws finished in {time.time() - t_start:.1f}s. Aggregating CIs...")
    summary = aggregate_bootstrap_confidence_intervals(rounds_results, oos_pool=oos_pool)

    report_path = REPORTS_DIR / "third_place_bootstrap_fairness_report.md"
    write_bootstrap_fairness_report(summary, n_rounds, sample_size, report_path)

    json_path = REPORTS_DIR / "third_place_bootstrap_fairness_summary.json"
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"JSON summary saved to {json_path}")

    return summary


if __name__ == "__main__":
    run_bootstrap_audit(n_rounds=40, sample_size=20_000)
