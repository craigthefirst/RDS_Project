"""
Paired Bootstrap Fairness Audit: 1st-Place Solution vs. 3rd-Place Solution.

Runs both the 1st-place solution (LightGBM, PyTorch Embedding+DenseNet NN, and 0.6/0.4 Ensemble)
and the 3rd-place solution on the EXACT SAME user-grouped bootstrap draws (40 draws, ~20k train
rows per draw) across the full 7.37M-row KKBox training set.

Outputs:
- Standalone 95% empirical CIs and pooled OOS metrics for each model.
- Paired difference CIs (`1st_ensemble - 3rd_place`) across overall AUROC, single vs. multi-genre
  intersectionality, primary musical genres, song languages, and head vs. long-tail songs.
- Comparative markdown report (`reports/first_vs_third_place_fairness_report.md`) and JSON summary.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data_loader import load_table, parse_genre_multi_labels
from src.semantics import annotate_predictions_with_semantics
from src.models.bootstrap_audit import (
    REPORTS_DIR,
    _to_clean_str_array,
    aggregate_bootstrap_confidence_intervals,
    draw_user_grouped_raw_split,
    evaluate_predictions_fairness,
)
from src.models.first_place_pipeline import (
    extract_first_place_features,
    extract_oof_first_place_features,
    predict_first_place_lgbm,
    prepare_first_place_draw_tables,
    preprocess_first_place_song_metadata,
    train_and_predict_first_place_nn,
    train_first_place_lgbm,
)
from src.models.third_place_pipeline import (
    extract_oof_third_place_features,
    extract_third_place_features,
    prepare_labeled_interactions,
    train_gradient_booster,
)


def _compute_paired_differences(
    rounds_a: list[dict[str, Any]],
    rounds_b: list[dict[str, Any]],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Compute mean and empirical 95% CIs of paired round-by-round differences (A - B).

    Args:
        rounds_a (list[dict[str, Any]]): Round metrics for model A (e.g., 1st-place ensemble).
        rounds_b (list[dict[str, Any]]): Round metrics for model B (e.g., 3rd-place).
        alpha (float, optional): Significance level for CI bounds. Defaults to 0.05.

    Returns:
        dict[str, Any]: Paired difference summary for scalar metrics, genres, and languages.
    """
    lower_p = (alpha / 2.0) * 100
    upper_p = (1.0 - alpha / 2.0) * 100

    scalar_cols = [
        "overall_auc",
        "auc_single_genre",
        "auc_multi_genre",
        "delta_intersectional",
        "auc_head_songs",
        "auc_tail_songs",
    ]

    diffs: dict[str, Any] = {}
    for col in scalar_cols:
        vals = [
            a[col] - b[col]
            for a, b in zip(rounds_a, rounds_b)
            if not np.isnan(a.get(col, np.nan)) and not np.isnan(b.get(col, np.nan))
        ]
        if vals:
            diffs[col] = {
                "mean_diff": float(np.mean(vals)),
                "std_diff": float(np.std(vals)),
                "ci_lower": float(np.percentile(vals, lower_p)),
                "ci_upper": float(np.percentile(vals, upper_p)),
                "win_rate": float(np.mean([v > 0 for v in vals])),
                "n_rounds": len(vals),
            }

    # Paired genre differences
    all_genres = sorted({g for r in rounds_a for g in r.get("genre_aucs", {}).keys()})
    genre_diffs = {}
    min_rounds = max(5, len(rounds_a) // 5)
    for g in all_genres:
        vals = [
            a["genre_aucs"][g] - b["genre_aucs"][g]
            for a, b in zip(rounds_a, rounds_b)
            if g in a.get("genre_aucs", {}) and g in b.get("genre_aucs", {})
        ]
        if len(vals) >= min_rounds:
            genre_diffs[g] = {
                "mean_diff": float(np.mean(vals)),
                "ci_lower": float(np.percentile(vals, lower_p)),
                "ci_upper": float(np.percentile(vals, upper_p)),
                "n_rounds": len(vals),
            }
    diffs["genre_diff"] = genre_diffs

    # Paired language differences
    all_langs = sorted({l for r in rounds_a for l in r.get("lang_aucs", {}).keys()})
    lang_diffs = {}
    for l in all_langs:
        vals = [
            a["lang_aucs"][l] - b["lang_aucs"][l]
            for a, b in zip(rounds_a, rounds_b)
            if l in a.get("lang_aucs", {}) and l in b.get("lang_aucs", {})
        ]
        if len(vals) >= min_rounds:
            lang_diffs[l] = {
                "mean_diff": float(np.mean(vals)),
                "ci_lower": float(np.percentile(vals, lower_p)),
                "ci_upper": float(np.percentile(vals, upper_p)),
                "n_rounds": len(vals),
            }
    diffs["language_diff"] = lang_diffs

    return diffs


def write_comparative_fairness_report(
    summaries: dict[str, dict[str, Any]],
    paired_diff: dict[str, Any],
    n_rounds: int,
    sample_size: int,
    output_path: Path,
) -> None:
    """Write comparative markdown report contrasting 1st-place (LGB, NN, Blend) and 3rd-place models.

    Args:
        summaries (dict[str, dict[str, Any]]): Summary dicts keyed by model name.
        paired_diff (dict[str, Any]): Paired differences (`1st_ensemble - 3rd_place`).
        n_rounds (int): Number of bootstrap draws.
        sample_size (int): Target training rows per draw.
        output_path (Path): Markdown output file path.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ref = summaries["1st_ensemble"]

    lines = [
        "# Comparative Fairness Audit: 1st Place vs. 3rd Place KKBox Solutions",
        "",
        "## 1. Paired Bootstrap Methodology & Diagnostics",
        "- **Models Compared**:",
        "  - **1st Place (`lystdo`)**: LightGBM (`1st_lgb`), PyTorch Embedding + DenseNet NN (`1st_nn`), and Official Blend `0.6 * LGB + 0.4 * NN` (`1st_ensemble`).",
        "  - **3rd Place (`VasiliyRubtsov`)**: Target-encoded & group-count LightGBM (`3rd_place`).",
        f"- **Paired Evaluation Design**: **{n_rounds} user-grouped bootstrap draws** (`~{sample_size:,}` train rows/draw) with identical user draws, 80/20 intra-user chronological splits, and 5-fold out-of-fold feature encoding.",
        f"- **Average Draw Composition**: {ref['n_train_rows']['mean']:,.0f} train rows, {ref['n_val_rows']['mean']:,.0f} val rows, {ref['n_unique_users']['mean']:.1f} users/draw, {ref['val_song_overlap_pct']['mean']:.2f}% val song overlap.",
        "",
        "## 2. Model Comparison Across Core & Intersectional Metrics",
        "",
        "| Metric | 1st Place Ensemble (0.6 LGB + 0.4 NN) | 1st Place LightGBM | 1st Place NN | 3rd Place LightGBM | Paired Δ (`1st_ens - 3rd`) [95% CI] |",
        "|---|---|---|---|---|---|",
    ]

    metric_labels = [
        ("Overall AUROC", "overall_auc", False),
        ("Single-Genre AUROC", "auc_single_genre", False),
        ("Multi-Genre AUROC", "auc_multi_genre", False),
        ("Intersectional Gap (Multi - Single)", "delta_intersectional", True),
        ("Head Songs AUROC", "auc_head_songs", False),
        ("Long-Tail Songs AUROC", "auc_tail_songs", False),
    ]

    for label, key, signed in metric_labels:
        fmt = "{:+.4f}" if signed else "{:.4f}"
        cells = []
        for mname in ("1st_ensemble", "1st_lgb", "1st_nn", "3rd_place"):
            st = summaries[mname].get(key)
            if st is None:
                cells.append("N/A")
            else:
                cells.append(f"{fmt.format(st['mean'])} ± {st['std']:.4f}")
        pd_st = paired_diff.get(key)
        diff_cell = (
            f"{pd_st['mean_diff']:+.4f} [{pd_st['ci_lower']:+.4f}, {pd_st['ci_upper']:+.4f}]"
            if pd_st
            else "N/A"
        )
        lines.append(f"| **{label}** | {' | '.join(cells)} | {diff_cell} |")

    lines.extend([
        "",
        f"## 3. Pooled Out-of-Sample Genre Fairness (Across All {n_rounds} Draws)",
        "",
        "| Primary Genre ID | OOS Rows | 1st Ensemble AUROC | 1st LGB AUROC | 1st NN AUROC | 3rd Place AUROC | Paired Δ (`1st_ens - 3rd`) [95% CI] |",
        "|---|---|---|---|---|---|---|",
    ])

    pg_ens = summaries["1st_ensemble"].get("pooled_genre_auroc", {})
    pg_lgb = summaries["1st_lgb"].get("pooled_genre_auroc", {})
    pg_nn = summaries["1st_nn"].get("pooled_genre_auroc", {})
    pg_3rd = summaries["3rd_place"].get("pooled_genre_auroc", {})
    g_diffs = paired_diff.get("genre_diff", {})

    for g, st in list(pg_ens.items())[:15]:
        d_str = (
            f"{g_diffs[g]['mean_diff']:+.4f} [{g_diffs[g]['ci_lower']:+.4f}, {g_diffs[g]['ci_upper']:+.4f}]"
            if g in g_diffs
            else "N/A"
        )
        lines.append(
            f"| `{g}` | {st['oos_count']:,} | {st['auroc']:.4f} | "
            f"{pg_lgb.get(g, {}).get('auroc', float('nan')):.4f} | "
            f"{pg_nn.get(g, {}).get('auroc', float('nan')):.4f} | "
            f"{pg_3rd.get(g, {}).get('auroc', float('nan')):.4f} | {d_str} |"
        )

    lines.extend([
        "",
        f"## 4. Pooled Out-of-Sample Language Fairness (Across All {n_rounds} Draws)",
        "",
        "| Language Code | OOS Rows | 1st Ensemble AUROC | 1st LGB AUROC | 1st NN AUROC | 3rd Place AUROC | Paired Δ (`1st_ens - 3rd`) [95% CI] |",
        "|---|---|---|---|---|---|---|",
    ])

    pl_ens = summaries["1st_ensemble"].get("pooled_language_auroc", {})
    pl_lgb = summaries["1st_lgb"].get("pooled_language_auroc", {})
    pl_nn = summaries["1st_nn"].get("pooled_language_auroc", {})
    pl_3rd = summaries["3rd_place"].get("pooled_language_auroc", {})
    l_diffs = paired_diff.get("language_diff", {})

    for l, st in pl_ens.items():
        d_str = (
            f"{l_diffs[l]['mean_diff']:+.4f} [{l_diffs[l]['ci_lower']:+.4f}, {l_diffs[l]['ci_upper']:+.4f}]"
            if l in l_diffs
            else "N/A"
        )
        lines.append(
            f"| `{l}` | {st['oos_count']:,} | {st['auroc']:.4f} | "
            f"{pl_lgb.get(l, {}).get('auroc', float('nan')):.4f} | "
            f"{pl_nn.get(l, {}).get('auroc', float('nan')):.4f} | "
            f"{pl_3rd.get(l, {}).get('auroc', float('nan')):.4f} | {d_str} |"
        )

    output_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Comparative report exported to: {output_path}")


def run_paired_first_vs_third_audit(
    n_rounds: int = 40,
    sample_size: int = 20_000,
    min_user_rows: int = 5,
    train_frac: float = 0.8,
    seed: int = 42,
    save_predictions: bool = True,
) -> dict[str, Any]:
    """Run a paired user-grouped bootstrap audit comparing 1st-place and 3rd-place solutions.

    Args:
        n_rounds (int, optional): Number of paired bootstrap draws. Defaults to 40.
        sample_size (int, optional): Target training rows per draw. Defaults to 20_000.
        min_user_rows (int, optional): Minimum interactions per user. Defaults to 5.
        train_frac (float, optional): Chronological train split fraction per user. Defaults to 0.8.
        seed (int, optional): Random seed (matches `bootstrap_audit.py` draws). Defaults to 42.
        save_predictions (bool, optional): Whether to save row-level test predictions to
            `reports/paired_test_predictions.csv.gz`. Defaults to True.

    Returns:
        dict[str, Any]: Dictionary containing summaries for all 4 models and paired differences.
    """
    t_start = time.time()
    print(f"Loading tables for {n_rounds}-draw paired 1st vs 3rd place audit (~{sample_size:,} rows/draw)...")
    songs = load_table("songs")
    song_extra = load_table("song_extra_info")
    members = load_table("members")
    train_df = load_table("train")

    train_df["time"] = np.arange(len(train_df), dtype=np.float32) / float(len(train_df))
    train_songs_set = set(train_df["song_id"].unique())

    songs_filtered = songs[songs["song_id"].isin(train_songs_set)].copy()
    extra_filtered = song_extra[song_extra["song_id"].isin(train_songs_set)].copy()

    # Pre-parse metadata for both pipelines
    songs_3rd, _ = parse_genre_multi_labels(songs_filtered, top_n_genres=10)
    songs_3rd["raw_language"] = _to_clean_str_array(songs_filtered["language"])

    songs_1st = preprocess_first_place_song_metadata(songs_filtered, extra_filtered)

    # Raw lookup maps for saving human-readable genre strings & counts per test row
    songs_unique = songs_3rd.drop_duplicates("song_id").set_index("song_id")
    raw_genre_map = songs_unique["genre_ids"]
    raw_gcnt_map = songs_unique["genre_count"]

    print("Grouping full train.csv interactions by user (msno)...")
    user_indices = train_df.groupby("msno", observed=True).indices
    eligible_users = np.array([u for u, idx in user_indices.items() if len(idx) >= min_user_rows])
    print(f"Eligible users: {len(eligible_users):,} / {len(user_indices):,} (prep took {time.time() - t_start:.1f}s)")

    rng = np.random.default_rng(seed)
    model_names = ("1st_lgb", "1st_nn", "1st_ensemble", "3rd_place")
    rounds_by_model: dict[str, list[dict[str, Any]]] = {m: [] for m in model_names}
    oos_by_model: dict[str, list[dict[str, np.ndarray]]] = {m: [] for m in model_names}
    row_pred_parts: list[pd.DataFrame] = []

    for b in range(1, n_rounds + 1):
        raw_train, raw_val, train_w, val_w, meta = draw_user_grouped_raw_split(
            train_df=train_df,
            user_indices=user_indices,
            eligible_users=eligible_users,
            target_train_rows=sample_size,
            train_frac=train_frac,
            rng=rng,
        )

        # --- Prepare 1st-place features & predictions ---
        tr_1st, va_1st, vocab_1st = prepare_first_place_draw_tables(raw_train, raw_val, songs_1st, members)
        X_tr_1st = extract_oof_first_place_features(tr_1st, vocab_sizes=vocab_1st, n_splits=5, random_state=42 + b)
        X_va_1st = extract_first_place_features(va_1st, tr_1st, vocab_sizes=vocab_1st)
        y_tr_1st = tr_1st["target"].astype(int)

        lgb_1st = train_first_place_lgbm(X_tr_1st, y_tr_1st, sample_weight=train_w, random_state=42 + b)
        preds_1st_lgb = predict_first_place_lgbm(lgb_1st, X_va_1st)

        preds_1st_nn = train_and_predict_first_place_nn(
            X_tr_1st,
            y_tr_1st,
            X_va_1st,
            vocab_sizes=vocab_1st,
            sample_weight=train_w,
            epochs=12,
            batch_size=512,
            random_state=42 + b,
        )
        preds_1st_ens = 0.6 * preds_1st_lgb + 0.4 * preds_1st_nn

        # --- Prepare 3rd-place features & predictions on identical raw draw ---
        n_tr = len(raw_train)
        combined_raw = pd.concat([raw_train, raw_val], axis=0, ignore_index=True)
        draw_songs = set(combined_raw["song_id"].unique())
        songs_3rd_sub = songs_3rd[songs_3rd["song_id"].isin(draw_songs)]
        comb_3rd = prepare_labeled_interactions(combined_raw, songs_3rd_sub, members)
        for col, default in [("is_multigenre", False), ("primary_genre", "unknown"), ("raw_language", "unknown")]:
            if col not in comb_3rd.columns:
                comb_3rd[col] = default
        comb_3rd["is_multigenre"] = comb_3rd["is_multigenre"].fillna(False).astype(bool)
        comb_3rd["primary_genre"] = _to_clean_str_array(comb_3rd["primary_genre"])
        comb_3rd["raw_language"] = _to_clean_str_array(comb_3rd["raw_language"])

        tr_3rd = comb_3rd.iloc[:n_tr].copy().reset_index(drop=True)
        va_3rd = comb_3rd.iloc[n_tr:].copy().reset_index(drop=True)

        X_tr_3rd = extract_oof_third_place_features(tr_3rd, n_splits=5, random_state=42 + b)
        X_va_3rd = extract_third_place_features(va_3rd, tr_3rd)
        model_3rd = train_gradient_booster(
            X_tr_3rd,
            tr_3rd["target"].astype(int),
            n_estimators=120,
            learning_rate=0.08,
            random_state=42 + b,
            sample_weight=train_w,
        )
        preds_3rd = model_3rd.predict_proba(X_va_3rd)[:, 1]

        # Shared subgroup vectors on validation rows
        y_val_arr = va_3rd["target"].astype(int).values
        is_multi = va_3rd["is_multigenre"].astype(bool).values
        primary_genre = va_3rd["primary_genre"]
        raw_language = va_3rd["raw_language"]

        song_counts = tr_3rd["song_id"].value_counts()
        median_cnt = song_counts.median() if len(song_counts) > 0 else 0
        is_head_song = (va_3rd["song_id"].map(song_counts).fillna(0) > median_cnt).values

        for mname, preds in [
            ("1st_lgb", preds_1st_lgb),
            ("1st_nn", preds_1st_nn),
            ("1st_ensemble", preds_1st_ens),
            ("3rd_place", preds_3rd),
        ]:
            m_res, oos_res = evaluate_predictions_fairness(
                y_val_arr=y_val_arr,
                preds=preds,
                val_weights=val_w,
                is_multi=is_multi,
                primary_genre=primary_genre,
                raw_language=raw_language,
                is_head_song=is_head_song,
                draw_meta=meta,
                round_idx=b,
            )
            rounds_by_model[mname].append(m_res)
            oos_by_model[mname].append(oos_res)

        if save_predictions:
            raw_train_song_cnts = raw_train["song_id"].astype(str).value_counts()
            song_train_cnt = raw_val["song_id"].astype(str).map(raw_train_song_cnts).fillna(0).to_numpy(dtype=np.int32)
            row_pred_parts.append(
                pd.DataFrame(
                    {
                        "round": np.full(len(raw_val), b, dtype=np.int16),
                        "msno": _to_clean_str_array(raw_val["msno"]),
                        "song_id": _to_clean_str_array(raw_val["song_id"]),
                        "source_type": _to_clean_str_array(raw_val["source_type"]),
                        "genre_ids": _to_clean_str_array(raw_val["song_id"].map(raw_genre_map)),
                        "primary_genre": _to_clean_str_array(primary_genre),
                        "genre_count": raw_val["song_id"].map(raw_gcnt_map).fillna(0).to_numpy(dtype=np.int16),
                        "is_multigenre": is_multi.astype(bool),
                        "language": _to_clean_str_array(raw_language),
                        "song_train_count": song_train_cnt,
                        "is_head_song": is_head_song.astype(bool),
                        "weight": val_w.astype(np.float32),
                        "y_true": y_val_arr.astype(np.int8),
                        "pred_1st_lgb": preds_1st_lgb.astype(np.float32),
                        "pred_1st_nn": preds_1st_nn.astype(np.float32),
                        "pred_1st_ens": preds_1st_ens.astype(np.float32),
                        "pred_3rd": preds_3rd.astype(np.float32),
                    }
                )
            )

        if b % 5 == 0 or b == 1 or b == n_rounds:
            print(
                f"[Draw {b:2d}/{n_rounds}] Rows={meta['n_train_rows']:,}/{meta['n_val_rows']:,} | "
                f"1st_LGB={rounds_by_model['1st_lgb'][-1]['overall_auc']:.4f} | "
                f"1st_NN={rounds_by_model['1st_nn'][-1]['overall_auc']:.4f} | "
                f"1st_Ens={rounds_by_model['1st_ensemble'][-1]['overall_auc']:.4f} | "
                f"3rd={rounds_by_model['3rd_place'][-1]['overall_auc']:.4f}"
            )

    summaries: dict[str, dict[str, Any]] = {}
    for mname in model_names:
        oos_pool = {
            k: np.concatenate([p[k] for p in oos_by_model[mname]])
            for k in oos_by_model[mname][0].keys()
        }
        summaries[mname] = aggregate_bootstrap_confidence_intervals(rounds_by_model[mname], oos_pool=oos_pool)

    paired_diff = _compute_paired_differences(rounds_by_model["1st_ensemble"], rounds_by_model["3rd_place"])

    report_path = REPORTS_DIR / "first_vs_third_place_fairness_report.md"
    write_comparative_fairness_report(summaries, paired_diff, n_rounds, sample_size, report_path)

    payload = {
        "n_rounds": n_rounds,
        "sample_size": sample_size,
        "elapsed_seconds": round(time.time() - t_start, 2),
        "summaries": summaries,
        "paired_diff_1st_ens_vs_3rd": paired_diff,
    }
    json_path = REPORTS_DIR / "first_vs_third_place_fairness_summary.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Comparative JSON summary saved to {json_path} (total elapsed: {time.time() - t_start:.1f}s)")

    if save_predictions and row_pred_parts:
        preds_df = annotate_predictions_with_semantics(pd.concat(row_pred_parts, axis=0, ignore_index=True))
        preds_path = REPORTS_DIR / "paired_test_predictions.csv.gz"
        preds_df.to_csv(preds_path, index=False, compression="gzip")
        size_mb = preds_path.stat().st_size / (1024 * 1024)
        print(f"Row-level test predictions saved to {preds_path} ({len(preds_df):,} rows, {size_mb:.2f} MB)")

    return payload


if __name__ == "__main__":
    run_paired_first_vs_third_audit(n_rounds=40, sample_size=20_000)

