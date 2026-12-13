"""
Subpopulation Accuracy Metrics Audit: AUROC, Recall, Precision, Accuracy & FPR.

Evaluates song-level subpopulation accuracy metrics across semantic Languages and
Top 16 Primary Genres for both competition models (`1st_ensemble` vs. `3rd_place`,
plus `1st_lgb` and `1st_nn` components) over the exact 40-draw user-grouped paired
bootstrap out-of-sample predictions (`reports/paired_test_predictions.csv.gz`,
`204,457` weighted OOS rows).

Computes both:
1. Pooled weighted OOS metrics across all 40 draws.
2. Round-by-round 40-draw bootstrap means, standard deviations, and empirical 95% CIs.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.models.bootstrap_audit import REPORTS_DIR
from src.semantics import decode_genre, decode_language

MODEL_PRED_COLS: dict[str, str] = {
    "1st_ensemble": "pred_1st_ens",
    "3rd_place": "pred_3rd",
    "1st_lgb": "pred_1st_lgb",
    "1st_nn": "pred_1st_nn",
}


def load_paired_oos_with_semantics(
    preds_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Load the 40-draw paired out-of-sample predictions and attach canonical semantic labels.

    Args:
        preds_path (Path, optional): Path to `paired_test_predictions.csv.gz`.

    Returns:
        pd.DataFrame: Paired OOS predictions with `language_semantic` and `primary_genre_semantic`.
    """
    if preds_path is None:
        preds_path = REPORTS_DIR / "paired_test_predictions.csv.gz"

    df = pd.read_csv(preds_path, low_memory=False)
    df["language_semantic"] = df["language"].map(lambda x: decode_language(x, include_code=True))
    df["primary_genre_semantic"] = df["primary_genre"].map(lambda x: decode_genre(x, include_id=True))
    return df


def compute_weighted_accuracy_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    sample_weight: np.ndarray,
    threshold: float = 0.50,
) -> dict[str, float]:
    """Compute weighted discrimination and thresholded accuracy metrics for a slice of predictions.

    Args:
        y_true (np.ndarray): Binary ground-truth labels (`0` or `1`).
        y_prob (np.ndarray): Predicted repeat-listen probabilities in `[0, 1]`.
        sample_weight (np.ndarray): User-cluster bootstrap multiplicity weights.
        threshold (float, optional): Decision cutoff for hard predictions. Defaults to 0.50.

    Returns:
        dict[str, float]: Dictionary with `auroc`, `recall`, `fnr`, `precision`, `accuracy`,
            `fpr`, `f1`, `base_rate`, `pred_pos_rate`, `selection_rate`, and `mean_pred_prob`.
    """
    if len(y_true) == 0 or np.sum(sample_weight) <= 0:
        return {}

    y_pred = (y_prob >= threshold).astype(np.int8)
    pos_w = float(np.sum(sample_weight[y_true == 1]))
    neg_w = float(np.sum(sample_weight[y_true == 0]))

    auroc = float(roc_auc_score(y_true, y_prob, sample_weight=sample_weight)) if len(np.unique(y_true)) > 1 else float("nan")
    recall = float(recall_score(y_true, y_pred, sample_weight=sample_weight, zero_division=0)) if pos_w > 0 else float("nan")
    fnr = float(1.0 - recall) if np.isfinite(recall) else float("nan")
    precision = float(precision_score(y_true, y_pred, sample_weight=sample_weight, zero_division=0))
    accuracy = float(accuracy_score(y_true, y_pred, sample_weight=sample_weight))
    f1 = float(f1_score(y_true, y_pred, sample_weight=sample_weight, zero_division=0))
    fpr = (
        float(np.sum(sample_weight[(y_true == 0) & (y_pred == 1)]) / neg_w)
        if neg_w > 0
        else float("nan")
    )

    total_w = float(np.sum(sample_weight))
    base_rate = float(np.sum(sample_weight * y_true) / total_w)
    pred_pos_rate = float(np.sum(sample_weight * y_pred) / total_w)
    mean_pred_prob = float(np.sum(sample_weight * y_prob) / total_w)

    return {
        "auroc": auroc,
        "recall": recall,
        "fnr": fnr,
        "precision": precision,
        "accuracy": accuracy,
        "fpr": fpr,
        "f1": f1,
        "base_rate": base_rate,
        "pred_pos_rate": pred_pos_rate,
        "selection_rate": pred_pos_rate,
        "mean_pred_prob": mean_pred_prob,
    }


def _aggregate_round_metrics(
    records: list[dict[str, float]],
    ci_alpha: float = 0.05,
) -> dict[str, dict[str, Any]]:
    """Aggregate per-round metric dictionaries into mean, std, and empirical 95% CIs.

    Args:
        records (list[dict[str, float]]): List of valid round-level metric dicts.
        ci_alpha (float, optional): Tail significance level for empirical CIs. Defaults to 0.05.

    Returns:
        dict[str, dict[str, Any]]: Aggregated statistics keyed by metric name.
    """
    if not records:
        return {}

    lo_p = (ci_alpha / 2.0) * 100.0
    hi_p = (1.0 - ci_alpha / 2.0) * 100.0
    keys = list(records[0].keys())
    out: dict[str, dict[str, Any]] = {}

    for k in keys:
        vals = [r[k] for r in records if r.get(k) is not None and np.isfinite(r[k])]
        if vals:
            out[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals)),
                "ci_lower": float(np.percentile(vals, lo_p)),
                "ci_upper": float(np.percentile(vals, hi_p)),
                "n_valid_rounds": int(len(vals)),
            }
        else:
            out[k] = {
                "mean": None,
                "std": None,
                "ci_lower": None,
                "ci_upper": None,
                "n_valid_rounds": 0,
            }
    return out


def run_subpopulation_accuracy_audit(
    threshold: float = 0.50,
    min_pooled_rows: int = 500,
    min_round_rows: int = 20,
    top_n_genres: int = 16,
    output_json_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Run the 40-draw subpopulation AUROC and Recall accuracy audit for 1st- and 3rd-place models.

    Args:
        threshold (float, optional): Binary probability decision threshold for Recall/Precision/Accuracy.
            Defaults to 0.50.
        min_pooled_rows (int, optional): Minimum total pooled OOS rows required for subgroup eligibility.
            Defaults to 500.
        min_round_rows (int, optional): Minimum rows in an individual round to contribute to CI bounds.
            Defaults to 20.
        top_n_genres (int, optional): Number of top primary genres to evaluate. Defaults to 16.
        output_json_path (Path, optional): Output JSON summary path.

    Returns:
        dict[str, Any]: Structured summary containing pooled and bootstrap-CI metrics for all models,
            languages, and genres.
    """
    t0 = time.time()
    print(f"Loading 40-draw paired OOS predictions (threshold={threshold:.2f})...")
    df = load_paired_oos_with_semantics()

    lang_counts = df["language_semantic"].value_counts()
    eligible_langs = [g for g, c in lang_counts.items() if c >= min_pooled_rows]

    genre_counts = df["primary_genre_semantic"].value_counts()
    eligible_genres = [g for g, c in genre_counts.items() if c >= min_pooled_rows][:top_n_genres]

    partitions: dict[str, tuple[str, list[str]]] = {
        "language": ("language_semantic", eligible_langs),
        "primary_genre": ("primary_genre_semantic", eligible_genres),
    }

    rounds_sorted = sorted(df["round"].unique().tolist())
    y_all = df["y_true"].to_numpy(dtype=np.int8)
    w_all = df["weight"].to_numpy(dtype=np.float64)

    # Precompute round index arrays for fast slicing
    round_groups = {r: idx.to_numpy() for r, idx in df.groupby("round").groups.items()}

    models_out: dict[str, Any] = {}
    for mname, pcol in MODEL_PRED_COLS.items():
        p_all = df[pcol].to_numpy(dtype=np.float64)

        overall_pooled = compute_weighted_accuracy_metrics(y_all, p_all, w_all, threshold=threshold)
        overall_rounds = []
        for r in rounds_sorted:
            r_idx = round_groups[r]
            overall_rounds.append(
                compute_weighted_accuracy_metrics(y_all[r_idx], p_all[r_idx], w_all[r_idx], threshold=threshold)
            )

        part_out: dict[str, Any] = {}
        for pname, (col_name, g_list) in partitions.items():
            g_col = df[col_name].to_numpy(dtype=object)
            subgroups_out = []
            for g in g_list:
                g_mask = g_col == g
                n_pooled = int(np.sum(g_mask))
                n_pos_pooled = int(np.sum(y_all[g_mask] == 1))
                pooled_metrics = compute_weighted_accuracy_metrics(
                    y_all[g_mask], p_all[g_mask], w_all[g_mask], threshold=threshold
                )

                r_records = []
                for r in rounds_sorted:
                    r_idx = round_groups[r]
                    rmask = g_col[r_idx] == g
                    if int(np.sum(rmask)) < min_round_rows:
                        continue
                    ry = y_all[r_idx][rmask]
                    if len(np.unique(ry)) < 2:
                        continue
                    m_res = compute_weighted_accuracy_metrics(
                        ry, p_all[r_idx][rmask], w_all[r_idx][rmask], threshold=threshold
                    )
                    if m_res:
                        r_records.append(m_res)

                subgroups_out.append(
                    {
                        "subgroup": g,
                        "n_pooled_rows": n_pooled,
                        "n_pooled_positives": n_pos_pooled,
                        "pooled": pooled_metrics,
                        "bootstrap": _aggregate_round_metrics(r_records),
                    }
                )

            auroc_vals = [s["pooled"]["auroc"] for s in subgroups_out if s["pooled"].get("auroc") is not None]
            rec_vals = [s["pooled"]["recall"] for s in subgroups_out if s["pooled"].get("recall") is not None]
            part_out[pname] = {
                "pooled_auroc_gap": float(max(auroc_vals) - min(auroc_vals)) if auroc_vals else None,
                "pooled_recall_gap": float(max(rec_vals) - min(rec_vals)) if rec_vals else None,
                "subgroups": subgroups_out,
            }

        models_out[mname] = {
            "overall_pooled": overall_pooled,
            "overall_bootstrap": _aggregate_round_metrics(overall_rounds),
            "partitions": part_out,
        }

    # Compute paired subgroup differences (1st_ensemble - 3rd_place) across rounds and pooled
    paired_diffs: dict[str, Any] = {}
    p_ens = df["pred_1st_ens"].to_numpy(dtype=np.float64)
    p_3rd = df["pred_3rd"].to_numpy(dtype=np.float64)
    for pname, (col_name, g_list) in partitions.items():
        g_col = df[col_name].to_numpy(dtype=object)
        diff_rows = []
        for g in g_list:
            g_mask = g_col == g
            m_ens_pool = compute_weighted_accuracy_metrics(y_all[g_mask], p_ens[g_mask], w_all[g_mask], threshold=threshold)
            m_3rd_pool = compute_weighted_accuracy_metrics(y_all[g_mask], p_3rd[g_mask], w_all[g_mask], threshold=threshold)

            round_diff_records = []
            for r in rounds_sorted:
                r_idx = round_groups[r]
                rmask = g_col[r_idx] == g
                if int(np.sum(rmask)) < min_round_rows:
                    continue
                ry = y_all[r_idx][rmask]
                if len(np.unique(ry)) < 2:
                    continue
                rw = w_all[r_idx][rmask]
                re = compute_weighted_accuracy_metrics(ry, p_ens[r_idx][rmask], rw, threshold=threshold)
                r3 = compute_weighted_accuracy_metrics(ry, p_3rd[r_idx][rmask], rw, threshold=threshold)
                round_diff_records.append(
                    {
                        "auroc_diff": re["auroc"] - r3["auroc"],
                        "recall_diff": re["recall"] - r3["recall"],
                        "precision_diff": re["precision"] - r3["precision"],
                        "accuracy_diff": re["accuracy"] - r3["accuracy"],
                    }
                )

            diff_rows.append(
                {
                    "subgroup": g,
                    "pooled_auroc_diff": m_ens_pool["auroc"] - m_3rd_pool["auroc"],
                    "pooled_recall_diff": m_ens_pool["recall"] - m_3rd_pool["recall"],
                    "pooled_precision_diff": m_ens_pool["precision"] - m_3rd_pool["precision"],
                    "pooled_accuracy_diff": m_ens_pool["accuracy"] - m_3rd_pool["accuracy"],
                    "bootstrap_diff": _aggregate_round_metrics(round_diff_records),
                }
            )
        paired_diffs[pname] = diff_rows

    payload: dict[str, Any] = {
        "metadata": {
            "source": "reports/paired_test_predictions.csv.gz",
            "n_rounds": len(rounds_sorted),
            "total_pooled_oos_rows": int(len(df)),
            "threshold": threshold,
            "min_pooled_rows": min_pooled_rows,
            "min_round_rows": min_round_rows,
            "top_n_genres": top_n_genres,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "models": models_out,
        "paired_1st_ens_minus_3rd": paired_diffs,
    }

    if output_json_path is None:
        output_json_path = REPORTS_DIR / "subpopulation_accuracy_summary.json"
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved subpopulation accuracy summary to {output_json_path} (elapsed: {time.time() - t0:.2f}s)")
    return payload


if __name__ == "__main__":
    run_subpopulation_accuracy_audit()
