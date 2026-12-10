"""
Local Shapley Value (TreeSHAP) Explainability Pipeline for Song Language & Genre Contributions.

Computes exact local TreeSHAP contributions across test-set listenings (`data/extracted/test.csv`)
for both the 1st-place LightGBM predictor (`train_first_place_lgbm`) and the 3rd-place LightGBM
predictor (`train_gradient_booster`), verifies Shapley additivity, groups distributed language and
genre features, maps anonymized IDs to human-readable semantic labels (`src.semantics`), and
aggregates summed/mean Shapley attributions across all test-set listenings.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import shap

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data_loader import load_table, parse_genre_multi_labels
from src.models.bootstrap_audit import REPORTS_DIR, _to_clean_str_array
from src.models.first_place_pipeline import (
    LGBM_CAT_FEATURES,
    extract_first_place_features,
    extract_oof_first_place_features,
    prepare_first_place_draw_tables,
    preprocess_first_place_song_metadata,
    train_first_place_lgbm,
)
from src.models.third_place_pipeline import (
    extract_oof_third_place_features,
    extract_third_place_features,
    prepare_labeled_interactions,
    train_gradient_booster,
)
from src.semantics import decode_genre, decode_language

# Feature-group definitions separating direct category splits from derived historical affinity/count signals
FIRST_PLACE_GROUPS: dict[str, list[str]] = {
    "lang_direct": ["language_clean"],
    "lang_history": ["msno_language_clean_prob"],
    "lang_all": ["language_clean", "msno_language_clean_prob"],
    "genre_direct": ["first_genre_id", "second_genre_id", "third_genre_id"],
    "genre_history": ["genre_id_cnt", "genre_rec_cnt", "msno_first_genre_id_prob"],
    "genre_all": [
        "first_genre_id",
        "second_genre_id",
        "third_genre_id",
        "genre_id_cnt",
        "genre_rec_cnt",
        "msno_first_genre_id_prob",
    ],
}

THIRD_PLACE_GROUPS: dict[str, list[str]] = {
    "lang_all": ["mean_language", "mean_msno_language"],
    "genre_all": ["mean_genre_ids", "mean_msno_genre_ids", "count_genre_ids"],
}


def prepare_chronological_train_test_samples(
    train_stride: int = 20,
    test_sample_size: int = 100_000,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load KKBox tables and construct chronologically ordered train and unlabeled test slices.

    Assigns a unified `[0, 1]` timeline spanning `train.csv` followed by `test.csv`, then draws
    an evenly strided chronological sample from `train.csv` (~368k rows at stride=20, preserving
    >91% test user overlap and >75% test song overlap) alongside an evenly strided representative
    sample across the full timeline of `data/extracted/test.csv`.

    Args:
        train_stride (int, optional): Sampling stride across `train.csv`. Defaults to 20.
        test_sample_size (int, optional): Number of rows to select across `test.csv`. Defaults to 100_000.

    Returns:
        tuple: `(train_sub, test_sub, songs_sub, extra_sub, members)` DataFrames.
    """
    train_full = load_table("train")
    test_full = load_table("test")
    songs = load_table("songs")
    song_extra = load_table("song_extra_info")
    members = load_table("members")

    total_rows = float(len(train_full) + len(test_full))
    train_full["time"] = np.arange(len(train_full), dtype=np.float32) / total_rows
    test_full["time"] = (len(train_full) + np.arange(len(test_full), dtype=np.float32)) / total_rows

    train_sub = train_full.iloc[::train_stride].copy().reset_index(drop=True)

    if test_sample_size is not None and test_sample_size < len(test_full):
        test_stride = max(1, len(test_full) // test_sample_size)
        test_sub = test_full.iloc[::test_stride].head(test_sample_size).copy().reset_index(drop=True)
    else:
        test_sub = test_full.copy().reset_index(drop=True)

    active_songs = set(train_sub["song_id"].astype(str)).union(set(test_sub["song_id"].astype(str)))
    songs_sub = songs[songs["song_id"].astype(str).isin(active_songs)].copy()
    extra_sub = song_extra[song_extra["song_id"].astype(str).isin(active_songs)].copy()

    return train_sub, test_sub, songs_sub, extra_sub, members


def _extract_raw_test_metadata(
    test_sub: pd.DataFrame,
    songs_sub: pd.DataFrame,
) -> pd.DataFrame:
    """Attach unencoded raw language and decomposed multi-genre identifiers onto `test_sub`.

    Args:
        test_sub (pd.DataFrame): Test listening rows with `song_id`.
        songs_sub (pd.DataFrame): Filtered `songs.csv` metadata.

    Returns:
        pd.DataFrame: Metadata frame aligned with `test_sub` index containing raw codes and semantic names.
    """
    songs_parsed, _ = parse_genre_multi_labels(songs_sub, top_n_genres=10)
    songs_unique = songs_parsed.drop_duplicates("song_id").copy()

    # Decompose up to 3 genre slots verbatim to match 1st-place feature slots
    first_g, second_g, third_g = [], [], []
    for raw_val in songs_unique["genre_ids"].astype(object).fillna("").astype(str):
        if not raw_val or raw_val in ("nan", "<NA>"):
            first_g.append("unknown")
            second_g.append("none")
            third_g.append("none")
        else:
            parts = [p.strip() for p in raw_val.split("|") if p.strip()]
            first_g.append(parts[0] if len(parts) >= 1 else "unknown")
            second_g.append(parts[1] if len(parts) >= 2 else "none")
            third_g.append(parts[2] if len(parts) >= 3 else "none")

    songs_unique["first_genre_raw"] = first_g
    songs_unique["second_genre_raw"] = second_g
    songs_unique["third_genre_raw"] = third_g
    songs_unique["language_raw"] = _to_clean_str_array(songs_unique["language"])

    cols = [
        "song_id",
        "language_raw",
        "genre_ids",
        "first_genre_raw",
        "second_genre_raw",
        "third_genre_raw",
        "genre_count",
        "is_multigenre",
    ]
    meta = test_sub[["song_id", "msno", "source_type"]].merge(
        songs_unique[cols], on="song_id", how="left"
    )
    meta["language_raw"] = _to_clean_str_array(meta["language_raw"])
    meta["first_genre_raw"] = _to_clean_str_array(meta["first_genre_raw"])
    meta["second_genre_raw"] = _to_clean_str_array(meta["second_genre_raw"], fill_value="none")
    meta["third_genre_raw"] = _to_clean_str_array(meta["third_genre_raw"], fill_value="none")
    meta["genre_count"] = meta["genre_count"].fillna(0).astype(int)
    meta["is_multigenre"] = meta["is_multigenre"].fillna(False).astype(bool)

    meta["language_name"] = meta["language_raw"].map(lambda x: decode_language(x, include_code=True))
    meta["primary_genre_name"] = meta["first_genre_raw"].map(lambda x: decode_genre(x, include_id=True))
    return meta


def compute_tree_shap_values(
    model: Any,
    X_test: pd.DataFrame,
    cat_features: Optional[list[str]] = None,
) -> tuple[np.ndarray, float, np.ndarray, float]:
    """Compute exact TreeSHAP values in log-odds space for a LightGBM classifier and verify additivity.

    Args:
        model (Any): Fitted `lightgbm.LGBMClassifier`.
        X_test (pd.DataFrame): Feature matrix to explain.
        cat_features (list[str], optional): Categorical feature columns to cast to `category` dtype.

    Returns:
        tuple: `(shap_matrix, expected_value, pred_probs, max_additivity_error)`.
    """
    X_eval = X_test.copy()
    if cat_features:
        for col in cat_features:
            if col in X_eval.columns:
                X_eval[col] = X_eval[col].astype("category")

    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X_eval)

    # Normalize across SHAP version return signatures (2D ndarray, list of 2 arrays, or 3D array)
    if isinstance(raw_shap, list):
        shap_matrix = np.asarray(raw_shap[1], dtype=np.float64)
        ev = explainer.expected_value
        expected_value = float(ev[1] if np.ndim(ev) > 0 else ev)
    elif np.ndim(raw_shap) == 3:
        shap_matrix = np.asarray(raw_shap[:, :, 1], dtype=np.float64)
        ev = explainer.expected_value
        expected_value = float(ev[1] if np.ndim(ev) > 0 else ev)
    else:
        shap_matrix = np.asarray(raw_shap, dtype=np.float64)
        ev = explainer.expected_value
        expected_value = float(ev[1] if np.ndim(ev) > 0 and len(ev) > 1 else np.ravel(ev)[0])

    raw_margin = model.predict(X_eval, raw_score=True)
    reconstructed = expected_value + shap_matrix.sum(axis=1)
    max_additivity_error = float(np.max(np.abs(reconstructed - raw_margin)))
    pred_probs = model.predict_proba(X_eval)[:, 1]

    return shap_matrix, expected_value, pred_probs, max_additivity_error


def _summarize_group_attributions(
    shap_df: pd.DataFrame,
    group_labels: pd.Series,
    pred_probs: np.ndarray,
    feature_groups: dict[str, list[str]],
    primary_key: str,
    direct_key: Optional[str] = None,
    history_key: Optional[str] = None,
    top_n: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Aggregate local SHAP values across semantic subgroups (summing signed and absolute contributions).

    Args:
        shap_df (pd.DataFrame): DataFrame of per-feature SHAP values matching test rows.
        group_labels (pd.Series): Semantic subgroup label per test listening.
        pred_probs (np.ndarray): Predicted probabilities aligned with `shap_df`.
        feature_groups (dict[str, list[str]]): Mapping from group role to column names in `shap_df`.
        primary_key (str): Key in `feature_groups` representing total contribution for the attribute.
        direct_key (str, optional): Key for direct category split features.
        history_key (str, optional): Key for derived count/affinity features.
        top_n (int, optional): Maximum number of groups to return sorted by listening count.

    Returns:
        list[dict[str, Any]]: Records sorted by descending listening count.
    """
    primary_cols = [c for c in feature_groups[primary_key] if c in shap_df.columns]
    total_vec = shap_df[primary_cols].sum(axis=1).to_numpy(dtype=np.float64)

    frame = pd.DataFrame(
        {
            "semantic_label": group_labels.values,
            "shap_signed": total_vec,
            "shap_abs": np.abs(total_vec),
            "pred_prob": pred_probs,
        }
    )

    if direct_key and direct_key in feature_groups:
        d_cols = [c for c in feature_groups[direct_key] if c in shap_df.columns]
        d_vec = shap_df[d_cols].sum(axis=1).to_numpy(dtype=np.float64)
        frame["direct_signed"] = d_vec
        frame["direct_abs"] = np.abs(d_vec)

    if history_key and history_key in feature_groups:
        h_cols = [c for c in feature_groups[history_key] if c in shap_df.columns]
        h_vec = shap_df[h_cols].sum(axis=1).to_numpy(dtype=np.float64)
        frame["history_signed"] = h_vec
        frame["history_abs"] = np.abs(h_vec)

    agg_spec: dict[str, tuple[str, str]] = {
        "n_listenings": ("shap_signed", "count"),
        "sum_signed_shap": ("shap_signed", "sum"),
        "sum_abs_shap": ("shap_abs", "sum"),
        "mean_signed_shap": ("shap_signed", "mean"),
        "mean_abs_shap": ("shap_abs", "mean"),
        "mean_pred_prob": ("pred_prob", "mean"),
    }
    if "direct_signed" in frame.columns:
        agg_spec["sum_direct_signed"] = ("direct_signed", "sum")
        agg_spec["sum_direct_abs"] = ("direct_abs", "sum")
        agg_spec["mean_direct_signed"] = ("direct_signed", "mean")
    if "history_signed" in frame.columns:
        agg_spec["sum_history_signed"] = ("history_signed", "sum")
        agg_spec["sum_history_abs"] = ("history_abs", "sum")
        agg_spec["mean_history_signed"] = ("history_signed", "mean")

    grouped = frame.groupby("semantic_label", as_index=False).agg(**agg_spec)
    grouped["share_pct"] = (grouped["n_listenings"] / len(frame)) * 100.0
    grouped = grouped.sort_values(by="n_listenings", ascending=False).reset_index(drop=True)
    if top_n is not None:
        grouped = grouped.head(top_n)

    records: list[dict[str, Any]] = []
    for row in grouped.to_dict(orient="records"):
        clean_row = {
            k: (int(v) if k == "n_listenings" else (str(v) if k == "semantic_label" else round(float(v), 6)))
            for k, v in row.items()
        }
        records.append(clean_row)
    return records


def aggregate_multigenre_slot_shap(
    shap_df: pd.DataFrame,
    meta: pd.DataFrame,
    top_n: int = 18,
) -> list[dict[str, Any]]:
    """Aggregate direct genre SHAP attributions across all three genre slots (`first`, `second`, `third`).

    Unlike primary-genre grouping, this sums SHAP credit for every appearance of a genre across
    `first_genre_id`, `second_genre_id`, and `third_genre_id` on multi-genre listenings.

    Args:
        shap_df (pd.DataFrame): Per-feature SHAP matrix containing `first_genre_id`, `second_genre_id`, `third_genre_id`.
        meta (pd.DataFrame): Raw test metadata containing `first_genre_raw`, `second_genre_raw`, `third_genre_raw`.
        top_n (int, optional): Number of top semantic genres to return. Defaults to 18.

    Returns:
        list[dict[str, Any]]: Slot-decomposed genre SHAP records sorted by descending slot occurrences.
    """
    slot_pairs = [
        ("first_genre_raw", "first_genre_id"),
        ("second_genre_raw", "second_genre_id"),
        ("third_genre_raw", "third_genre_id"),
    ]
    parts = []
    for raw_col, shap_col in slot_pairs:
        if raw_col in meta.columns and shap_col in shap_df.columns:
            mask = meta[raw_col] != "none"
            if mask.any():
                vals = shap_df.loc[mask, shap_col].to_numpy(dtype=np.float64)
                labels = meta.loc[mask, raw_col].map(lambda x: decode_genre(x, include_id=True)).to_numpy()
                parts.append(
                    pd.DataFrame(
                        {
                            "semantic_genre": labels,
                            "slot": shap_col,
                            "shap_signed": vals,
                            "shap_abs": np.abs(vals),
                        }
                    )
                )

    combined = pd.concat(parts, axis=0, ignore_index=True)
    grouped = (
        combined.groupby("semantic_genre", as_index=False)
        .agg(
            slot_occurrences=("shap_signed", "count"),
            sum_signed_shap=("shap_signed", "sum"),
            sum_abs_shap=("shap_abs", "sum"),
            mean_signed_shap=("shap_signed", "mean"),
            mean_abs_shap=("shap_abs", "mean"),
        )
        .sort_values(by="slot_occurrences", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )

    return [
        {
            "semantic_genre": str(r["semantic_genre"]),
            "slot_occurrences": int(r["slot_occurrences"]),
            "sum_signed_shap": round(float(r["sum_signed_shap"]), 6),
            "sum_abs_shap": round(float(r["sum_abs_shap"]), 6),
            "mean_signed_shap": round(float(r["mean_signed_shap"]), 6),
            "mean_abs_shap": round(float(r["mean_abs_shap"]), 6),
        }
        for r in grouped.to_dict(orient="records")
    ]


def summarize_global_feature_importance(shap_df: pd.DataFrame, top_n: int = 20) -> list[dict[str, Any]]:
    """Rank all model input features by summed and mean absolute TreeSHAP contributions.

    Args:
        shap_df (pd.DataFrame): DataFrame of per-feature SHAP values across test rows.
        top_n (int, optional): Number of top features to return. Defaults to 20.

    Returns:
        list[dict[str, Any]]: Ranked global SHAP feature attribution records.
    """
    abs_df = shap_df.abs()
    rows = []
    for col in shap_df.columns:
        rows.append(
            {
                "feature": col,
                "sum_abs_shap": round(float(abs_df[col].sum()), 4),
                "mean_abs_shap": round(float(abs_df[col].mean()), 6),
                "sum_signed_shap": round(float(shap_df[col].sum()), 4),
                "mean_signed_shap": round(float(shap_df[col].mean()), 6),
            }
        )
    rows.sort(key=lambda r: r["sum_abs_shap"], reverse=True)
    return rows[:top_n]


def run_test_shap_explainability(
    train_stride: int = 20,
    test_sample_size: int = 100_000,
    random_state: int = 42,
    output_json_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Train 1st-place and 3rd-place LightGBM models and compute summed TreeSHAP attributions on `test.csv`.

    Args:
        train_stride (int, optional): Chronological sampling stride on `train.csv`. Defaults to 20.
        test_sample_size (int, optional): Number of `test.csv` listenings to explain. Defaults to 100_000.
        random_state (int, optional): Random seed for reproducibility. Defaults to 42.
        output_json_path (Path, optional): Output JSON summary path. Defaults to
            `reports/shap_test_explainability_summary.json`.

    Returns:
        dict[str, Any]: Structured payload of summed/mean SHAP contributions across languages,
            genres, multi-genre slots, global features, and additivity checks.
    """
    t0 = time.time()
    print(f"Preparing chronological train (stride={train_stride}) and test (n={test_sample_size:,}) samples...")
    train_sub, test_sub, songs_sub, extra_sub, members = prepare_chronological_train_test_samples(
        train_stride=train_stride,
        test_sample_size=test_sample_size,
    )
    user_overlap_pct = float(test_sub["msno"].isin(set(train_sub["msno"])).mean() * 100.0)
    song_overlap_pct = float(test_sub["song_id"].isin(set(train_sub["song_id"])).mean() * 100.0)
    print(
        f"Train rows={len(train_sub):,}, Test rows={len(test_sub):,} | "
        f"Overlap: users={user_overlap_pct:.1f}%, songs={song_overlap_pct:.1f}%"
    )

    test_meta = _extract_raw_test_metadata(test_sub, songs_sub)

    # --- 1st-Place LightGBM Pipeline ---
    print("Extracting 1st-place OOF training features and test features...")
    songs_1st = preprocess_first_place_song_metadata(songs_sub, extra_sub)
    tr_1st, te_1st, vocab_1st = prepare_first_place_draw_tables(train_sub, test_sub, songs_1st, members)
    X_tr_1st = extract_oof_first_place_features(tr_1st, vocab_sizes=vocab_1st, n_splits=5, random_state=random_state)
    X_te_1st = extract_first_place_features(te_1st, tr_1st, vocab_sizes=vocab_1st)
    y_tr_1st = tr_1st["target"].astype(int)

    print("Training 1st-place LightGBM classifier...")
    lgb_1st = train_first_place_lgbm(X_tr_1st, y_tr_1st, random_state=random_state)

    print(f"Computing exact TreeSHAP values for 1st-place LightGBM across {len(X_te_1st):,} test listenings...")
    shap_1st_arr, ev_1st, probs_1st, err_1st = compute_tree_shap_values(
        lgb_1st, X_te_1st, cat_features=LGBM_CAT_FEATURES
    )
    shap_1st_df = pd.DataFrame(shap_1st_arr, columns=X_te_1st.columns)
    print(f"1st-place TreeSHAP done | expected_value={ev_1st:.4f}, max_additivity_error={err_1st:.2e}")

    # --- 3rd-Place LightGBM Pipeline ---
    print("Extracting 3rd-place OOF training features and test features...")
    n_tr = len(train_sub)
    songs_3rd, _ = parse_genre_multi_labels(songs_sub, top_n_genres=10)
    comb_raw = pd.concat([train_sub, test_sub], axis=0, ignore_index=True)
    comb_3rd = prepare_labeled_interactions(comb_raw, songs_3rd, members)
    tr_3rd = comb_3rd.iloc[:n_tr].copy().reset_index(drop=True)
    te_3rd = comb_3rd.iloc[n_tr:].copy().reset_index(drop=True)

    X_tr_3rd = extract_oof_third_place_features(tr_3rd, n_splits=5, random_state=random_state)
    X_te_3rd = extract_third_place_features(te_3rd, tr_3rd)
    y_tr_3rd = tr_3rd["target"].astype(int)

    print("Training 3rd-place LightGBM classifier...")
    model_3rd = train_gradient_booster(
        X_tr_3rd,
        y_tr_3rd,
        n_estimators=150,
        learning_rate=0.05,
        random_state=random_state,
    )

    print(f"Computing exact TreeSHAP values for 3rd-place LightGBM across {len(X_te_3rd):,} test listenings...")
    shap_3rd_arr, ev_3rd, probs_3rd, err_3rd = compute_tree_shap_values(model_3rd, X_te_3rd)
    shap_3rd_df = pd.DataFrame(shap_3rd_arr, columns=X_te_3rd.columns)
    print(f"3rd-place TreeSHAP done | expected_value={ev_3rd:.4f}, max_additivity_error={err_3rd:.2e}")

    # --- Aggregate by Semantic Language & Genre ---
    payload: dict[str, Any] = {
        "metadata": {
            "train_rows": int(len(train_sub)),
            "test_rows_explained": int(len(test_sub)),
            "train_stride": int(train_stride),
            "test_user_overlap_pct": round(user_overlap_pct, 2),
            "test_song_overlap_pct": round(song_overlap_pct, 2),
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "models": {
            "1st_lgb": {
                "expected_value_log_odds": round(ev_1st, 6),
                "mean_pred_prob": round(float(np.mean(probs_1st)), 6),
                "max_additivity_error": err_1st,
                "feature_groups": FIRST_PLACE_GROUPS,
                "language_shap": _summarize_group_attributions(
                    shap_1st_df,
                    test_meta["language_name"],
                    probs_1st,
                    FIRST_PLACE_GROUPS,
                    primary_key="lang_all",
                    direct_key="lang_direct",
                    history_key="lang_history",
                ),
                "primary_genre_shap": _summarize_group_attributions(
                    shap_1st_df,
                    test_meta["primary_genre_name"],
                    probs_1st,
                    FIRST_PLACE_GROUPS,
                    primary_key="genre_all",
                    direct_key="genre_direct",
                    history_key="genre_history",
                    top_n=20,
                ),
                "multigenre_slot_shap": aggregate_multigenre_slot_shap(shap_1st_df, test_meta, top_n=20),
                "multigenre_flag_shap": _summarize_group_attributions(
                    shap_1st_df,
                    test_meta["is_multigenre"].map({False: "Single-Genre", True: "Multi-Genre (>=2)"}),
                    probs_1st,
                    FIRST_PLACE_GROUPS,
                    primary_key="genre_all",
                    direct_key="genre_direct",
                    history_key="genre_history",
                ),
                "global_top_features": summarize_global_feature_importance(shap_1st_df, top_n=25),
            },
            "3rd_place": {
                "expected_value_log_odds": round(ev_3rd, 6),
                "mean_pred_prob": round(float(np.mean(probs_3rd)), 6),
                "max_additivity_error": err_3rd,
                "feature_groups": THIRD_PLACE_GROUPS,
                "language_shap": _summarize_group_attributions(
                    shap_3rd_df,
                    test_meta["language_name"],
                    probs_3rd,
                    THIRD_PLACE_GROUPS,
                    primary_key="lang_all",
                ),
                "primary_genre_shap": _summarize_group_attributions(
                    shap_3rd_df,
                    test_meta["primary_genre_name"],
                    probs_3rd,
                    THIRD_PLACE_GROUPS,
                    primary_key="genre_all",
                    top_n=20,
                ),
                "multigenre_flag_shap": _summarize_group_attributions(
                    shap_3rd_df,
                    test_meta["is_multigenre"].map({False: "Single-Genre", True: "Multi-Genre (>=2)"}),
                    probs_3rd,
                    THIRD_PLACE_GROUPS,
                    primary_key="genre_all",
                ),
                "global_top_features": summarize_global_feature_importance(shap_3rd_df, top_n=20),
            },
        },
    }

    if output_json_path is None:
        output_json_path = REPORTS_DIR / "shap_test_explainability_summary.json"
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved SHAP explainability summary to {output_json_path} (total elapsed: {time.time() - t0:.1f}s)")
    return payload


if __name__ == "__main__":
    run_test_shap_explainability()
