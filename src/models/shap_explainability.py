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

import joblib
import numpy as np
import pandas as pd
import shap
import torch
from sklearn.metrics import roc_auc_score

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data_loader import load_table, parse_genre_multi_labels
from src.models.bootstrap_audit import (
    REPORTS_DIR,
    _to_clean_str_array,
    draw_user_grouped_raw_split,
)
from src.models.first_place_pipeline import (
    FirstPlaceEmbeddingNet,
    LGBM_CAT_FEATURES,
    NN_CAT_COLS,
    _prepare_nn_tensors,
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
    "lang_direct": ["mean_language"],
    "lang_history": ["mean_msno_language"],
    "lang_all": ["mean_language", "mean_msno_language"],
    "genre_direct": ["mean_genre_ids", "count_genre_ids"],
    "genre_history": ["mean_msno_genre_ids"],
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


PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models" / "bootstrap_draws"
DEFAULT_BOOTSTRAP_TEST_DIR = PROJECT_ROOT / "data" / "processed" / "bootstrap_test_set"


def save_bootstrap_draw_artifacts(
    round_idx: int,
    lgb_1st: Any,
    nn_1st_ckpt: dict[str, Any],
    lgb_3rd: Any,
    X_test_1st: pd.DataFrame,
    X_test_3rd: pd.DataFrame,
    meta_test: pd.DataFrame,
    models_dir: Path = DEFAULT_MODELS_DIR,
    test_data_dir: Path = DEFAULT_BOOTSTRAP_TEST_DIR,
) -> dict[str, str]:
    """Persist trained model weights and test-set feature matrices/metadata for one bootstrap draw.

    Args:
        round_idx (int): 1-based bootstrap draw index.
        lgb_1st (Any): Fitted 1st-place LightGBM classifier.
        nn_1st_ckpt (dict[str, Any]): Checkpoint dictionary returned by
            `train_and_predict_first_place_nn(..., return_model=True)`.
        lgb_3rd (Any): Fitted 3rd-place LightGBM classifier.
        X_test_1st (pd.DataFrame): 1st-place validation/test feature matrix.
        X_test_3rd (pd.DataFrame): 3rd-place validation/test feature matrix.
        meta_test (pd.DataFrame): Compact plain-string metadata/target/weight frame for this draw.
        models_dir (Path, optional): Root folder for serialized model weights.
        test_data_dir (Path, optional): Root folder for serialized test-set data.

    Returns:
        dict[str, str]: Relative paths of saved model and test data artifacts.
    """
    round_tag = f"round_{round_idx:02d}"
    m_dir = models_dir / round_tag
    t_dir = test_data_dir / round_tag
    m_dir.mkdir(parents=True, exist_ok=True)
    t_dir.mkdir(parents=True, exist_ok=True)

    p_lgb1 = m_dir / "lgb_1st.joblib"
    p_nn1 = m_dir / "nn_1st.pt"
    p_lgb3 = m_dir / "lgb_3rd.joblib"
    joblib.dump(lgb_1st, p_lgb1, compress=3)
    torch.save(nn_1st_ckpt, p_nn1)
    joblib.dump(lgb_3rd, p_lgb3, compress=3)

    p_x1 = t_dir / "X_test_1st.pkl.gz"
    p_x3 = t_dir / "X_test_3rd.pkl.gz"
    p_meta = t_dir / "meta_test.csv.gz"
    X_test_1st.to_pickle(p_x1, compression="gzip")
    X_test_3rd.to_pickle(p_x3, compression="gzip")
    meta_test.to_csv(p_meta, index=False, compression="gzip")

    return {
        "lgb_1st": str(p_lgb1.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "nn_1st": str(p_nn1.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "lgb_3rd": str(p_lgb3.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "X_test_1st": str(p_x1.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "X_test_3rd": str(p_x3.relative_to(PROJECT_ROOT)).replace("\\", "/"),
        "meta_test": str(p_meta.relative_to(PROJECT_ROOT)).replace("\\", "/"),
    }


def load_bootstrap_draw_models(
    round_idx: int,
    models_dir: Path = DEFAULT_MODELS_DIR,
) -> tuple[Any, FirstPlaceEmbeddingNet, dict[str, Any], Any]:
    """Load saved 1st-place LightGBM, PyTorch NN, and 3rd-place LightGBM models for a draw.

    Args:
        round_idx (int): 1-based bootstrap draw index.
        models_dir (Path, optional): Root folder containing serialized model weights.

    Returns:
        tuple: `(lgb_1st, nn_model, nn_checkpoint, lgb_3rd)`.
    """
    m_dir = models_dir / f"round_{round_idx:02d}"
    lgb_1st = joblib.load(m_dir / "lgb_1st.joblib")
    lgb_3rd = joblib.load(m_dir / "lgb_3rd.joblib")
    nn_ckpt = torch.load(m_dir / "nn_1st.pt", weights_only=False)

    vocab_sizes = nn_ckpt["vocab_sizes"]
    nn_model = FirstPlaceEmbeddingNet(
        cat_vocab_sizes=[vocab_sizes[c] for c in NN_CAT_COLS],
        genre_vocab_size=vocab_sizes["genre"],
        num_cont_features=nn_ckpt["num_cont_features"],
    )
    nn_model.load_state_dict(nn_ckpt["model_state"])
    nn_model.eval()
    return lgb_1st, nn_model, nn_ckpt, lgb_3rd


def predict_from_saved_nn_checkpoint(
    nn_model: FirstPlaceEmbeddingNet,
    nn_ckpt: dict[str, Any],
    X_val: pd.DataFrame,
) -> np.ndarray:
    """Generate repeat-listening probabilities from a reloaded PyTorch 1st-place checkpoint.

    Args:
        nn_model (FirstPlaceEmbeddingNet): Reconstructed neural network with loaded weights.
        nn_ckpt (dict[str, Any]): Saved checkpoint containing the fitted `StandardScaler`.
        X_val (pd.DataFrame): Saved or newly generated 1st-place test feature matrix.

    Returns:
        np.ndarray: Predicted probabilities in `[0, 1]`.
    """
    cat_va, gen_va, cont_va, _, _ = _prepare_nn_tensors(X_val, scaler=nn_ckpt["scaler"], fit_scaler=False)
    nn_model.eval()
    with torch.no_grad():
        return torch.sigmoid(nn_model(cat_va, gen_va, cont_va)).cpu().numpy()


def load_bootstrap_test_data(
    round_idx: int,
    test_data_dir: Path = DEFAULT_BOOTSTRAP_TEST_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load persisted test feature matrices and metadata for a saved bootstrap draw.

    Args:
        round_idx (int): 1-based bootstrap draw index.
        test_data_dir (Path, optional): Root folder containing serialized test slices.

    Returns:
        tuple: `(X_test_1st, X_test_3rd, meta_test)`.
    """
    t_dir = test_data_dir / f"round_{round_idx:02d}"
    X_test_1st = pd.read_pickle(t_dir / "X_test_1st.pkl.gz", compression="gzip")
    X_test_3rd = pd.read_pickle(t_dir / "X_test_3rd.pkl.gz", compression="gzip")
    meta_test = pd.read_csv(t_dir / "meta_test.csv.gz", low_memory=False)
    return X_test_1st, X_test_3rd, meta_test


def _summarize_bootstrap_subgroup_with_cis(
    pooled_group_vals: np.ndarray,
    pooled_weights: np.ndarray,
    pooled_y_true: np.ndarray,
    pooled_pred_probs: np.ndarray,
    pooled_labels: np.ndarray,
    pooled_rounds: np.ndarray,
    direct_vals: Optional[np.ndarray] = None,
    history_vals: Optional[np.ndarray] = None,
    n_rounds: int = 40,
    top_n: Optional[int] = None,
) -> list[dict[str, Any]]:
    """Compute pooled SHAP sums/means, AUROC/repeat rates, and 40-draw 95% empirical CIs per subgroup.

    Args:
        pooled_group_vals (np.ndarray): Pooled total group SHAP values across all draws.
        pooled_weights (np.ndarray): Bootstrap sample weights per test listening.
        pooled_y_true (np.ndarray): Ground-truth binary repeat labels.
        pooled_pred_probs (np.ndarray): Predicted probabilities aligned with pooled rows.
        pooled_labels (np.ndarray): Semantic subgroup label per test row.
        pooled_rounds (np.ndarray): Bootstrap draw index (`1..n_rounds`) per test row.
        direct_vals (np.ndarray, optional): Direct category SHAP values (`1st_lgb`).
        history_vals (np.ndarray, optional): Derived history/count SHAP values (`1st_lgb`).
        n_rounds (int, optional): Total bootstrap rounds. Defaults to 40.
        top_n (int, optional): Optional cap on number of subgroups returned sorted by pooled rows.

    Returns:
        list[dict[str, Any]]: Subgroup SHAP summaries with pooled metrics and 95% bootstrap CIs.
    """
    unique_labels, counts = np.unique(pooled_labels, return_counts=True)
    order = np.argsort(-counts)
    ordered_labels = unique_labels[order]
    if top_n is not None:
        ordered_labels = ordered_labels[:top_n]

    total_rows = float(len(pooled_labels))
    results: list[dict[str, Any]] = []

    for lbl in ordered_labels:
        mask = pooled_labels == lbl
        vals = pooled_group_vals[mask]
        w = pooled_weights[mask]
        y = pooled_y_true[mask]
        p = pooled_pred_probs[mask]
        r_ids = pooled_rounds[mask]

        w_sum = float(np.sum(w))
        sum_signed = float(np.sum(vals))
        sum_abs = float(np.sum(np.abs(vals)))
        w_sum_signed = float(np.sum(w * vals))
        w_sum_abs = float(np.sum(w * np.abs(vals)))

        # Ground truth repeat rate & predicted probability
        y_rate_unw = float(np.mean(y))
        y_rate_w = float(np.sum(w * y) / w_sum) if w_sum > 0 else float("nan")
        p_mean_w = float(np.sum(w * p) / w_sum) if w_sum > 0 else float("nan")

        if len(vals) >= 20 and len(np.unique(y)) > 1:
            subgroup_auc = float(roc_auc_score(y, p, sample_weight=w))
        else:
            subgroup_auc = None

        # Per-draw bootstrap statistics (weighted within each draw) for 95% CIs
        draw_means, draw_w_sums = [], []
        for b in range(1, n_rounds + 1):
            rmask = r_ids == b
            if not np.any(rmask):
                continue
            rv = vals[rmask]
            rw = w[rmask]
            rw_sum = float(np.sum(rw))
            if rw_sum > 0:
                draw_w_sums.append(float(np.sum(rw * rv)))
                draw_means.append(float(np.sum(rw * rv) / rw_sum))

        row: dict[str, Any] = {
            "semantic_label": str(lbl),
            "n_listenings": int(np.sum(mask)),
            "share_pct": round((int(np.sum(mask)) / total_rows) * 100.0, 4),
            "weighted_listenings": round(w_sum, 2),
            "sum_signed_shap": round(sum_signed, 6),
            "sum_abs_shap": round(sum_abs, 6),
            "weighted_sum_signed_shap": round(w_sum_signed, 6),
            "weighted_sum_abs_shap": round(w_sum_abs, 6),
            "mean_signed_shap": round(float(np.mean(vals)), 6),
            "mean_abs_shap": round(float(np.mean(np.abs(vals))), 6),
            "weighted_mean_signed_shap": round(w_sum_signed / w_sum, 6) if w_sum > 0 else 0.0,
            "weighted_mean_abs_shap": round(w_sum_abs / w_sum, 6) if w_sum > 0 else 0.0,
            "mean_shap_ci_lower": round(float(np.percentile(draw_means, 2.5)), 6) if draw_means else None,
            "mean_shap_ci_upper": round(float(np.percentile(draw_means, 97.5)), 6) if draw_means else None,
            "draw_sum_shap_mean": round(float(np.mean(draw_w_sums)), 6) if draw_w_sums else None,
            "draw_sum_shap_ci_lower": round(float(np.percentile(draw_w_sums, 2.5)), 6) if draw_w_sums else None,
            "draw_sum_shap_ci_upper": round(float(np.percentile(draw_w_sums, 97.5)), 6) if draw_w_sums else None,
            "n_draws_present": int(len(draw_means)),
            "y_true_repeat_rate": round(y_rate_unw, 6),
            "weighted_y_true_repeat_rate": round(y_rate_w, 6),
            "weighted_mean_pred_prob": round(p_mean_w, 6),
            "pooled_subgroup_auroc": round(subgroup_auc, 6) if subgroup_auc is not None else None,
        }

        if direct_vals is not None:
            dv = direct_vals[mask]
            row["sum_direct_signed"] = round(float(np.sum(dv)), 6)
            row["sum_direct_abs"] = round(float(np.sum(np.abs(dv))), 6)
            row["mean_direct_signed"] = round(float(np.mean(dv)), 6)
            row["weighted_mean_direct_signed"] = round(float(np.sum(w * dv) / w_sum), 6) if w_sum > 0 else 0.0

        if history_vals is not None:
            hv = history_vals[mask]
            row["sum_history_signed"] = round(float(np.sum(hv)), 6)
            row["sum_history_abs"] = round(float(np.sum(np.abs(hv))), 6)
            row["mean_history_signed"] = round(float(np.mean(hv)), 6)
            row["weighted_mean_history_signed"] = round(float(np.sum(w * hv) / w_sum), 6) if w_sum > 0 else 0.0

        results.append(row)

    return results


def run_bootstrap_shap_and_save_artifacts(
    n_rounds: int = 40,
    sample_size: int = 20_000,
    min_user_rows: int = 5,
    train_frac: float = 0.8,
    seed: int = 42,
    models_dir: Path = DEFAULT_MODELS_DIR,
    test_data_dir: Path = DEFAULT_BOOTSTRAP_TEST_DIR,
    output_json_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Run exact 40-draw user-grouped bootstrap audit, save all weights/test sets, and compute TreeSHAP.

    Uses the exact same `rng = np.random.default_rng(seed)` user-grouped split draws and random
    seeds (`42 + b`) as `src/models/first_place_audit.py`, guaranteeing 1-to-1 alignment between
    the AUROC fairness audit (`204,457` held-out listenings) and local TreeSHAP explanations.

    Args:
        n_rounds (int, optional): Number of paired bootstrap draws. Defaults to 40.
        sample_size (int, optional): Target training rows per draw. Defaults to 20_000.
        min_user_rows (int, optional): Minimum interactions per eligible user. Defaults to 5.
        train_frac (float, optional): Chronological intra-user train split ratio. Defaults to 0.8.
        seed (int, optional): Random seed matching `first_place_audit.py`. Defaults to 42.
        models_dir (Path, optional): Directory to save trained model weights per round.
        test_data_dir (Path, optional): Directory to save test feature matrices and metadata per round.
        output_json_path (Path, optional): Path for structured SHAP bootstrap JSON summary.

    Returns:
        dict[str, Any]: Bootstrap SHAP explainability payload with pooled totals, 95% CIs,
            multi-genre slot attributions, subgroup AUROC alignment, and saved artifact manifest.
    """
    t0 = time.time()
    print(f"Loading tables for {n_rounds}-draw bootstrap SHAP & weight preservation (seed={seed})...")
    songs = load_table("songs")
    song_extra = load_table("song_extra_info")
    members = load_table("members")
    train_df = load_table("train")

    train_df["time"] = np.arange(len(train_df), dtype=np.float32) / float(len(train_df))
    train_songs_set = set(train_df["song_id"].unique())
    songs_filtered = songs[songs["song_id"].isin(train_songs_set)].copy()
    extra_filtered = song_extra[song_extra["song_id"].isin(train_songs_set)].copy()

    songs_3rd, _ = parse_genre_multi_labels(songs_filtered, top_n_genres=10)
    songs_3rd["raw_language"] = _to_clean_str_array(songs_filtered["language"])
    songs_1st = preprocess_first_place_song_metadata(songs_filtered, extra_filtered)

    user_indices = train_df.groupby("msno", observed=True).indices
    eligible_users = np.array([u for u, idx in user_indices.items() if len(idx) >= min_user_rows])
    rng = np.random.default_rng(seed)

    manifest_rounds: list[dict[str, Any]] = []
    # Pooled accumulators across all 40 draws (204,457 rows)
    pool_rounds, pool_weights, pool_y = [], [], []
    pool_lang_labels, pool_genre_labels, pool_multi_labels = [], [], []
    pool_meta_slots = []

    pool_shap_1st: list[np.ndarray] = []
    pool_probs_1st: list[np.ndarray] = []
    pool_probs_nn: list[np.ndarray] = []
    pool_ev_1st, pool_err_1st = [], []
    cols_1st: Optional[list[str]] = None

    pool_shap_3rd: list[np.ndarray] = []
    pool_probs_3rd: list[np.ndarray] = []
    pool_ev_3rd, pool_err_3rd = [], []
    cols_3rd: Optional[list[str]] = None

    for b in range(1, n_rounds + 1):
        raw_train, raw_val, train_w, val_w, meta = draw_user_grouped_raw_split(
            train_df=train_df,
            user_indices=user_indices,
            eligible_users=eligible_users,
            target_train_rows=sample_size,
            train_frac=train_frac,
            rng=rng,
        )

        # --- 1st-place features, LGB, NN (with checkpoint) & TreeSHAP ---
        tr_1st, va_1st, vocab_1st = prepare_first_place_draw_tables(raw_train, raw_val, songs_1st, members)
        X_tr_1st = extract_oof_first_place_features(tr_1st, vocab_sizes=vocab_1st, n_splits=5, random_state=42 + b)
        X_va_1st = extract_first_place_features(va_1st, tr_1st, vocab_sizes=vocab_1st)
        y_tr_1st = tr_1st["target"].astype(int)

        lgb_1st = train_first_place_lgbm(X_tr_1st, y_tr_1st, sample_weight=train_w, random_state=42 + b)
        probs_nn, nn_ckpt = train_and_predict_first_place_nn(
            X_tr_1st,
            y_tr_1st,
            X_va_1st,
            vocab_sizes=vocab_1st,
            sample_weight=train_w,
            epochs=12,
            batch_size=512,
            random_state=42 + b,
            return_model=True,
        )

        shap_1st_arr, ev_1st, probs_1st, err_1st = compute_tree_shap_values(
            lgb_1st, X_va_1st, cat_features=LGBM_CAT_FEATURES
        )
        if cols_1st is None:
            cols_1st = list(X_va_1st.columns)

        # --- 3rd-place features, LGB & TreeSHAP on identical raw draw ---
        n_tr = len(raw_train)
        combined_raw = pd.concat([raw_train, raw_val], axis=0, ignore_index=True)
        songs_3rd_sub = songs_3rd[songs_3rd["song_id"].isin(set(combined_raw["song_id"].unique()))]
        comb_3rd = prepare_labeled_interactions(combined_raw, songs_3rd_sub, members)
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

        shap_3rd_arr, ev_3rd, probs_3rd, err_3rd = compute_tree_shap_values(model_3rd, X_va_3rd)
        if cols_3rd is None:
            cols_3rd = list(X_va_3rd.columns)

        # --- Raw metadata for semantic decoding & persistence (plain strings/primitives, no bloated Categories) ---
        raw_meta = _extract_raw_test_metadata(raw_val.reset_index(drop=True), songs_filtered)
        song_counts = raw_train["song_id"].astype(str).value_counts()
        median_cnt = song_counts.median() if len(song_counts) > 0 else 0
        is_head = (raw_val["song_id"].astype(str).map(song_counts).fillna(0) > median_cnt).to_numpy(dtype=bool)
        y_val_arr = raw_val["target"].to_numpy(dtype=np.int8)

        meta_save = pd.DataFrame(
            {
                "round": np.full(len(raw_val), b, dtype=np.int16),
                "msno": _to_clean_str_array(raw_val["msno"]),
                "song_id": _to_clean_str_array(raw_val["song_id"]),
                "source_system_tab": _to_clean_str_array(raw_val["source_system_tab"]),
                "source_screen_name": _to_clean_str_array(raw_val["source_screen_name"]),
                "source_type": _to_clean_str_array(raw_val["source_type"]),
                "time": raw_val["time"].to_numpy(dtype=np.float32),
                "language_raw": raw_meta["language_raw"].values,
                "language_name": raw_meta["language_name"].values,
                "genre_ids": _to_clean_str_array(raw_meta["genre_ids"]),
                "first_genre_raw": raw_meta["first_genre_raw"].values,
                "second_genre_raw": raw_meta["second_genre_raw"].values,
                "third_genre_raw": raw_meta["third_genre_raw"].values,
                "primary_genre_name": raw_meta["primary_genre_name"].values,
                "genre_count": raw_meta["genre_count"].to_numpy(dtype=np.int16),
                "is_multigenre": raw_meta["is_multigenre"].to_numpy(dtype=bool),
                "is_head_song": is_head,
                "val_weight": val_w.astype(np.float32),
                "y_true": y_val_arr,
                "pred_1st_lgb": probs_1st.astype(np.float32),
                "pred_1st_nn": probs_nn.astype(np.float32),
                "pred_1st_ens": (0.6 * probs_1st + 0.4 * probs_nn).astype(np.float32),
                "pred_3rd": probs_3rd.astype(np.float32),
            }
        )

        saved_paths = save_bootstrap_draw_artifacts(
            round_idx=b,
            lgb_1st=lgb_1st,
            nn_1st_ckpt=nn_ckpt,
            lgb_3rd=model_3rd,
            X_test_1st=X_va_1st,
            X_test_3rd=X_va_3rd,
            meta_test=meta_save,
            models_dir=models_dir,
            test_data_dir=test_data_dir,
        )

        auc_1st = float(roc_auc_score(y_val_arr, probs_1st, sample_weight=val_w))
        auc_3rd = float(roc_auc_score(y_val_arr, probs_3rd, sample_weight=val_w))

        manifest_rounds.append(
            {
                "round": b,
                **meta,
                "auc_1st_lgb": round(auc_1st, 6),
                "auc_3rd_place": round(auc_3rd, 6),
                "ev_1st_lgb": round(ev_1st, 6),
                "ev_3rd_place": round(ev_3rd, 6),
                "err_1st_lgb": err_1st,
                "err_3rd_place": err_3rd,
                "paths": saved_paths,
            }
        )

        # Accumulate pooled arrays
        pool_rounds.append(np.full(len(raw_val), b, dtype=np.int16))
        pool_weights.append(val_w.astype(np.float64))
        pool_y.append(y_val_arr)
        pool_lang_labels.append(raw_meta["language_name"].to_numpy())
        pool_genre_labels.append(raw_meta["primary_genre_name"].to_numpy())
        pool_multi_labels.append(
            raw_meta["is_multigenre"].map({False: "Single-Genre", True: "Multi-Genre (>=2)"}).to_numpy()
        )
        pool_meta_slots.append(raw_meta[["first_genre_raw", "second_genre_raw", "third_genre_raw"]])

        pool_shap_1st.append(shap_1st_arr)
        pool_probs_1st.append(probs_1st)
        pool_probs_nn.append(probs_nn)
        pool_ev_1st.append(ev_1st)
        pool_err_1st.append(err_1st)

        pool_shap_3rd.append(shap_3rd_arr)
        pool_probs_3rd.append(probs_3rd)
        pool_ev_3rd.append(ev_3rd)
        pool_err_3rd.append(err_3rd)

        if b % 5 == 0 or b == 1 or b == n_rounds:
            print(
                f"[Draw {b:2d}/{n_rounds}] Val={len(raw_val):,} | "
                f"AUC 1st_LGB={auc_1st:.4f} | AUC 3rd={auc_3rd:.4f} | "
                f"AddErr=({err_1st:.1e}, {err_3rd:.1e}) | Saved weights & test set"
            )

    # Concatenate all 40 draws
    all_rounds = np.concatenate(pool_rounds)
    all_weights = np.concatenate(pool_weights)
    all_y = np.concatenate(pool_y)
    all_langs = np.concatenate(pool_lang_labels)
    all_genres = np.concatenate(pool_genre_labels)
    all_multi = np.concatenate(pool_multi_labels)
    all_meta_slots = pd.concat(pool_meta_slots, axis=0, ignore_index=True)

    shap_1st_df = pd.DataFrame(np.vstack(pool_shap_1st), columns=cols_1st)
    probs_1st_all = np.concatenate(pool_probs_1st)
    probs_nn_all = np.concatenate(pool_probs_nn)

    shap_3rd_df = pd.DataFrame(np.vstack(pool_shap_3rd), columns=cols_3rd)
    probs_3rd_all = np.concatenate(pool_probs_3rd)

    # Compute grouped SHAP vectors
    g1_lang_all = shap_1st_df[FIRST_PLACE_GROUPS["lang_all"]].sum(axis=1).to_numpy(dtype=np.float64)
    g1_lang_dir = shap_1st_df[FIRST_PLACE_GROUPS["lang_direct"]].sum(axis=1).to_numpy(dtype=np.float64)
    g1_lang_his = shap_1st_df[FIRST_PLACE_GROUPS["lang_history"]].sum(axis=1).to_numpy(dtype=np.float64)

    g1_gen_all = shap_1st_df[FIRST_PLACE_GROUPS["genre_all"]].sum(axis=1).to_numpy(dtype=np.float64)
    g1_gen_dir = shap_1st_df[FIRST_PLACE_GROUPS["genre_direct"]].sum(axis=1).to_numpy(dtype=np.float64)
    g1_gen_his = shap_1st_df[FIRST_PLACE_GROUPS["genre_history"]].sum(axis=1).to_numpy(dtype=np.float64)

    g3_lang_all = shap_3rd_df[THIRD_PLACE_GROUPS["lang_all"]].sum(axis=1).to_numpy(dtype=np.float64)
    g3_lang_dir = shap_3rd_df[THIRD_PLACE_GROUPS["lang_direct"]].sum(axis=1).to_numpy(dtype=np.float64)
    g3_lang_his = shap_3rd_df[THIRD_PLACE_GROUPS["lang_history"]].sum(axis=1).to_numpy(dtype=np.float64)

    g3_gen_all = shap_3rd_df[THIRD_PLACE_GROUPS["genre_all"]].sum(axis=1).to_numpy(dtype=np.float64)
    g3_gen_dir = shap_3rd_df[THIRD_PLACE_GROUPS["genre_direct"]].sum(axis=1).to_numpy(dtype=np.float64)
    g3_gen_his = shap_3rd_df[THIRD_PLACE_GROUPS["genre_history"]].sum(axis=1).to_numpy(dtype=np.float64)

    manifest_path = test_data_dir / "bootstrap_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps({"n_rounds": n_rounds, "seed": seed, "rounds": manifest_rounds}, indent=2), encoding="utf-8")

    payload: dict[str, Any] = {
        "metadata": {
            "alignment": "exact_40_draw_user_grouped_bootstrap",
            "seed": seed,
            "n_rounds": n_rounds,
            "sample_size_target": sample_size,
            "min_user_rows": min_user_rows,
            "train_frac": train_frac,
            "total_oos_test_rows": int(len(all_y)),
            "total_weighted_oos_rows": round(float(np.sum(all_weights)), 2),
            "overall_y_true_repeat_rate": round(float(np.sum(all_weights * all_y) / np.sum(all_weights)), 6),
            "models_dir": str(models_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "test_data_dir": str(test_data_dir.relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "models": {
            "1st_lgb": {
                "pooled_overall_auroc": round(float(roc_auc_score(all_y, probs_1st_all, sample_weight=all_weights)), 6),
                "mean_expected_value_log_odds": round(float(np.mean(pool_ev_1st)), 6),
                "max_additivity_error": float(np.max(pool_err_1st)),
                "feature_groups": FIRST_PLACE_GROUPS,
                "language_shap": _summarize_bootstrap_subgroup_with_cis(
                    g1_lang_all, all_weights, all_y, probs_1st_all, all_langs, all_rounds,
                    direct_vals=g1_lang_dir, history_vals=g1_lang_his, n_rounds=n_rounds,
                ),
                "primary_genre_shap": _summarize_bootstrap_subgroup_with_cis(
                    g1_gen_all, all_weights, all_y, probs_1st_all, all_genres, all_rounds,
                    direct_vals=g1_gen_dir, history_vals=g1_gen_his, n_rounds=n_rounds, top_n=20,
                ),
                "multigenre_slot_shap": aggregate_multigenre_slot_shap(shap_1st_df, all_meta_slots, top_n=20),
                "multigenre_flag_shap": _summarize_bootstrap_subgroup_with_cis(
                    g1_gen_all, all_weights, all_y, probs_1st_all, all_multi, all_rounds,
                    direct_vals=g1_gen_dir, history_vals=g1_gen_his, n_rounds=n_rounds,
                ),
                "global_top_features": summarize_global_feature_importance(shap_1st_df, top_n=25),
            },
            "3rd_place": {
                "pooled_overall_auroc": round(float(roc_auc_score(all_y, probs_3rd_all, sample_weight=all_weights)), 6),
                "mean_expected_value_log_odds": round(float(np.mean(pool_ev_3rd)), 6),
                "max_additivity_error": float(np.max(pool_err_3rd)),
                "feature_groups": THIRD_PLACE_GROUPS,
                "language_shap": _summarize_bootstrap_subgroup_with_cis(
                    g3_lang_all, all_weights, all_y, probs_3rd_all, all_langs, all_rounds,
                    direct_vals=g3_lang_dir, history_vals=g3_lang_his, n_rounds=n_rounds,
                ),
                "primary_genre_shap": _summarize_bootstrap_subgroup_with_cis(
                    g3_gen_all, all_weights, all_y, probs_3rd_all, all_genres, all_rounds,
                    direct_vals=g3_gen_dir, history_vals=g3_gen_his, n_rounds=n_rounds, top_n=20,
                ),
                "multigenre_flag_shap": _summarize_bootstrap_subgroup_with_cis(
                    g3_gen_all, all_weights, all_y, probs_3rd_all, all_multi, all_rounds,
                    direct_vals=g3_gen_dir, history_vals=g3_gen_his, n_rounds=n_rounds,
                ),
                "global_top_features": summarize_global_feature_importance(shap_3rd_df, top_n=20),
            },
        },
    }

    if output_json_path is None:
        output_json_path = REPORTS_DIR / "shap_bootstrap_explainability_summary.json"
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved 40-draw bootstrap SHAP summary to {output_json_path} (total elapsed: {time.time() - t0:.1f}s)")
    return payload


def enrich_third_place_summary_from_saved_draws(
    n_rounds: int = 40,
    models_dir: Path = DEFAULT_MODELS_DIR,
    test_data_dir: Path = DEFAULT_BOOTSTRAP_TEST_DIR,
    summary_json_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Recompute 3rd-place TreeSHAP component decompositions directly from saved weights and test sets.

    Demonstrates zero-cold-start artifact reuse across all 40 saved draws to populate
    global-prior (`mean_language`, `mean_genre_ids + count_genre_ids`) vs. personalized
    user-affinity (`mean_msno_language`, `mean_msno_genre_ids`) SHAP breakdowns.

    Args:
        n_rounds (int, optional): Number of saved bootstrap draws. Defaults to 40.
        models_dir (Path, optional): Directory containing saved draw weights.
        test_data_dir (Path, optional): Directory containing saved test matrices and metadata.
        summary_json_path (Path, optional): Existing bootstrap SHAP summary JSON to update.

    Returns:
        dict[str, Any]: Updated bootstrap SHAP payload.
    """
    if summary_json_path is None:
        summary_json_path = REPORTS_DIR / "shap_bootstrap_explainability_summary.json"
    payload = json.loads(summary_json_path.read_text(encoding="utf-8"))

    pool_rounds, pool_weights, pool_y = [], [], []
    pool_langs, pool_genres, pool_multi = [], [], []
    pool_shap_3rd, pool_probs_3rd, pool_ev_3rd, pool_err_3rd = [], [], [], []
    cols_3rd: Optional[list[str]] = None

    for b in range(1, n_rounds + 1):
        lgb_3rd = joblib.load(models_dir / f"round_{b:02d}" / "lgb_3rd.joblib")
        t_dir = test_data_dir / f"round_{b:02d}"
        X_va_3rd = pd.read_pickle(t_dir / "X_test_3rd.pkl.gz", compression="gzip")
        meta = pd.read_csv(t_dir / "meta_test.csv.gz", low_memory=False)

        shap_arr, ev, probs, err = compute_tree_shap_values(lgb_3rd, X_va_3rd)
        if cols_3rd is None:
            cols_3rd = list(X_va_3rd.columns)

        pool_rounds.append(meta["round"].to_numpy(dtype=np.int16))
        pool_weights.append(meta["val_weight"].to_numpy(dtype=np.float64))
        pool_y.append(meta["y_true"].to_numpy(dtype=np.int8))
        pool_langs.append(meta["language_name"].to_numpy())
        pool_genres.append(meta["primary_genre_name"].to_numpy())
        pool_multi.append(
            meta["is_multigenre"].map({False: "Single-Genre", True: "Multi-Genre (>=2)"}).to_numpy()
        )
        pool_shap_3rd.append(shap_arr)
        pool_probs_3rd.append(probs)
        pool_ev_3rd.append(ev)
        pool_err_3rd.append(err)

    all_rounds = np.concatenate(pool_rounds)
    all_weights = np.concatenate(pool_weights)
    all_y = np.concatenate(pool_y)
    all_langs = np.concatenate(pool_langs)
    all_genres = np.concatenate(pool_genres)
    all_multi = np.concatenate(pool_multi)

    shap_3rd_df = pd.DataFrame(np.vstack(pool_shap_3rd), columns=cols_3rd)
    probs_3rd_all = np.concatenate(pool_probs_3rd)

    g3_lang_all = shap_3rd_df[THIRD_PLACE_GROUPS["lang_all"]].sum(axis=1).to_numpy(dtype=np.float64)
    g3_lang_dir = shap_3rd_df[THIRD_PLACE_GROUPS["lang_direct"]].sum(axis=1).to_numpy(dtype=np.float64)
    g3_lang_his = shap_3rd_df[THIRD_PLACE_GROUPS["lang_history"]].sum(axis=1).to_numpy(dtype=np.float64)

    g3_gen_all = shap_3rd_df[THIRD_PLACE_GROUPS["genre_all"]].sum(axis=1).to_numpy(dtype=np.float64)
    g3_gen_dir = shap_3rd_df[THIRD_PLACE_GROUPS["genre_direct"]].sum(axis=1).to_numpy(dtype=np.float64)
    g3_gen_his = shap_3rd_df[THIRD_PLACE_GROUPS["genre_history"]].sum(axis=1).to_numpy(dtype=np.float64)

    payload["models"]["3rd_place"] = {
        "pooled_overall_auroc": round(float(roc_auc_score(all_y, probs_3rd_all, sample_weight=all_weights)), 6),
        "mean_expected_value_log_odds": round(float(np.mean(pool_ev_3rd)), 6),
        "max_additivity_error": float(np.max(pool_err_3rd)),
        "feature_groups": THIRD_PLACE_GROUPS,
        "language_shap": _summarize_bootstrap_subgroup_with_cis(
            g3_lang_all, all_weights, all_y, probs_3rd_all, all_langs, all_rounds,
            direct_vals=g3_lang_dir, history_vals=g3_lang_his, n_rounds=n_rounds,
        ),
        "primary_genre_shap": _summarize_bootstrap_subgroup_with_cis(
            g3_gen_all, all_weights, all_y, probs_3rd_all, all_genres, all_rounds,
            direct_vals=g3_gen_dir, history_vals=g3_gen_his, n_rounds=n_rounds, top_n=20,
        ),
        "multigenre_flag_shap": _summarize_bootstrap_subgroup_with_cis(
            g3_gen_all, all_weights, all_y, probs_3rd_all, all_multi, all_rounds,
            direct_vals=g3_gen_dir, history_vals=g3_gen_his, n_rounds=n_rounds,
        ),
        "global_top_features": summarize_global_feature_importance(shap_3rd_df, top_n=20),
    }

    summary_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Updated 3rd_place decomposition in {summary_json_path}")
    return payload


if __name__ == "__main__":
    run_bootstrap_shap_and_save_artifacts()
