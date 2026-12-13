"""
Group-Conditional (Mondrian) Split Conformal Prediction & Quantile Efficiency Audit.

Evaluates prediction uncertainty across song languages, primary musical genres, and
single- vs. multi-genre intersectionality using Design A:
- Train: Earlier 80% chronological listens per user (already fit across 40 paired draws).
- Calibration vs. Test: 50/50 user-disjoint split (`cal_users` vs. `test_users`) over the
  `191,317` deduplicated out-of-sample `(msno, song_id)` pairs spanning `3,714` unique users
  from `reports/paired_test_predictions.csv.gz`, repeated over `n_splits=100` user-grouped
  partitions at constant miscoverage `alpha = 0.10` (90% target coverage).

Primary metric: **Quantile Efficiency** (mean prediction set size `|C(x)|`, singleton rate,
ambiguity `{0, 1}` rate, empty rate, and calibrated group quantiles `q_g`), compared across
all 4 competition models (`1st_ensemble`, `1st_lgb`, `1st_nn`, `3rd_place`) and benchmarked
against a non-grouped Global Conformal baseline.
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.models.bootstrap_audit import REPORTS_DIR
from src.semantics import decode_genre, decode_language

MODEL_PRED_COLS: dict[str, str] = {
    "1st_ensemble": "pred_1st_ens",
    "1st_lgb": "pred_1st_lgb",
    "1st_nn": "pred_1st_nn",
    "3rd_place": "pred_3rd",
}


def load_deduplicated_oos_predictions(
    preds_path: Optional[Path] = None,
) -> pd.DataFrame:
    """Load and deduplicate out-of-sample predictions across the 40 paired audit draws.

    Deduplicates on `(msno, song_id)` (`keep="first"`) so no listening pair appears twice,
    while preserving user-cluster structure (`msno`) and attaching decoded semantic labels.

    Args:
        preds_path (Path, optional): Path to `paired_test_predictions.csv.gz`.

    Returns:
        pd.DataFrame: Deduplicated OOS DataFrame with semantic subgroup columns.
    """
    if preds_path is None:
        preds_path = REPORTS_DIR / "paired_test_predictions.csv.gz"

    df = pd.read_csv(preds_path, low_memory=False)
    dedup = df.drop_duplicates(subset=["msno", "song_id"], keep="first").reset_index(drop=True)

    dedup["language_semantic"] = dedup["language"].map(lambda x: decode_language(x, include_code=True))
    dedup["primary_genre_semantic"] = dedup["primary_genre"].map(lambda x: decode_genre(x, include_id=True))
    dedup["intersectionality_group"] = dedup["is_multigenre"].map(
        {False: "Single-Genre", True: "Multi-Genre (>=2)"}
    )
    return dedup


def compute_binary_nonconformity_scores(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> np.ndarray:
    """Compute LAC / hinge binary nonconformity scores `s(x, y) = 1 - p_y(x)`.

    In binary classification (`y in {0, 1}`), `1 - p_y(x)` equals `1 - p(x)` for `y = 1`
    and `p(x)` for `y = 0` (algebraically identical to `|y - p(x)|`).

    Args:
        y_true (np.ndarray): Binary ground-truth targets (`0` or `1`).
        y_prob (np.ndarray): Predicted probabilities for `target == 1`.

    Returns:
        np.ndarray: Nonconformity scores aligned with `y_true`.
    """
    return np.where(y_true == 1, 1.0 - y_prob, y_prob).astype(np.float64)


def compute_conformal_quantile(
    cal_scores: np.ndarray,
    alpha: float = 0.10,
) -> float:
    """Compute the exact finite-sample adjusted `(1 - alpha)` split-conformal quantile.

    Uses rank `k = ceil((n + 1) * (1 - alpha))` over sorted calibration nonconformity
    scores. Returns `np.inf` if `k > n` (insufficient calibration sample size).

    Args:
        cal_scores (np.ndarray): 1D array of calibration nonconformity scores.
        alpha (float, optional): Target miscoverage rate. Defaults to 0.10.

    Returns:
        float: Calibrated nonconformity threshold `q_hat`.
    """
    n = len(cal_scores)
    if n == 0:
        return float("inf")
    k = int(np.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return float("inf")
    return float(np.partition(cal_scores, k - 1)[k - 1])


def evaluate_conformal_prediction_sets(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    q_hat: float,
) -> dict[str, float]:
    """Construct binary prediction sets `C(x) = {y in {0,1} : 1 - p_y(x) <= q_hat}` and score efficiency.

    Args:
        y_true (np.ndarray): Ground-truth test binary labels.
        y_prob (np.ndarray): Predicted probabilities `P(Y=1|x)` on test rows.
        q_hat (float): Calibrated nonconformity quantile threshold.

    Returns:
        dict[str, float]: Empirical coverage, mean set size, quantile efficiency (mean_set_size / empirical_coverage),
            singleton/ambiguity/empty rates, and singleton accuracy.
    """
    if len(y_true) == 0:
        return {}

    include_1 = (1.0 - y_prob) <= q_hat
    include_0 = y_prob <= q_hat
    set_sizes = include_1.astype(np.int8) + include_0.astype(np.int8)
    covered = np.where(y_true == 1, include_1, include_0)

    emp_cov = float(np.mean(covered))
    mean_size = float(np.mean(set_sizes))
    quantile_eff = float(mean_size / emp_cov) if emp_cov > 0.0 else float("nan")

    singleton_mask = set_sizes == 1
    singleton_acc = float(np.mean(covered[singleton_mask])) if np.any(singleton_mask) else float("nan")

    return {
        "n_test": int(len(y_true)),
        "quantile_q": float(q_hat) if np.isfinite(q_hat) else None,
        "empirical_coverage": emp_cov,
        "mean_set_size": mean_size,
        "quantile_efficiency": quantile_eff,
        "singleton_rate": float(np.mean(singleton_mask)),
        "ambiguity_rate": float(np.mean(set_sizes == 2)),
        "empty_rate": float(np.mean(set_sizes == 0)),
        "singleton_accuracy": singleton_acc,
        "y_true_repeat_rate": float(np.mean(y_true)),
        "mean_pred_prob": float(np.mean(y_prob)),
    }


def _aggregate_split_records(
    records: list[dict[str, Any]],
    ci_alpha: float = 0.05,
) -> dict[str, Any]:
    """Aggregate metric dictionaries across repeated user-disjoint splits into mean, std, and 95% CIs.

    Args:
        records (list[dict[str, Any]]): List of per-split metric dictionaries for one subgroup.
        ci_alpha (float, optional): Confidence interval tail alpha. Defaults to 0.05.

    Returns:
        dict[str, Any]: Summary stats (`mean`, `std`, `ci_lower`, `ci_upper`) per metric.
    """
    lo_p = (ci_alpha / 2.0) * 100.0
    hi_p = (1.0 - ci_alpha / 2.0) * 100.0
    out: dict[str, Any] = {"n_splits": len(records)}

    scalar_keys = [k for k in records[0].keys() if k != "n_splits"]
    for key in scalar_keys:
        vals = [r[key] for r in records if r.get(key) is not None and not np.isnan(r[key])]
        if not vals:
            out[key] = None
            continue
        arr = np.asarray(vals, dtype=np.float64)
        out[key] = {
            "mean": round(float(np.mean(arr)), 6),
            "std": round(float(np.std(arr)), 6),
            "ci_lower": round(float(np.percentile(arr, lo_p)), 6),
            "ci_upper": round(float(np.percentile(arr, hi_p)), 6),
        }
    return out


def run_conformal_efficiency_audit(
    n_splits: int = 100,
    cal_frac: float = 0.5,
    alpha: float = 0.10,
    min_cal_n: int = 100,
    min_test_n: int = 100,
    top_n_genres: int = 16,
    seed: int = 42,
    preds_path: Optional[Path] = None,
    output_json_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Run user-disjoint Mondrian & Global split conformal audits across all 4 models at constant alpha.

    Partitions the `3,714` unique out-of-sample users 50/50 into Calibration and Test sets
    across `n_splits` random partitions, computes group-conditional quantiles `q_g` separately
    for `language_semantic`, `primary_genre_semantic`, and `intersectionality_group`, and tracks
    quantile efficiency (mean set size, singleton rate, ambiguity rate, empty rate) and
    conditional coverage parity.

    Args:
        n_splits (int, optional): Number of user-disjoint Cal/Test splits. Defaults to 100.
        cal_frac (float, optional): Fraction of unique users assigned to calibration. Defaults to 0.5.
        alpha (float, optional): Constant target miscoverage rate (0.10 -> 90% coverage). Defaults to 0.10.
        min_cal_n (int, optional): Minimum calibration rows required per group. Defaults to 100.
        min_test_n (int, optional): Minimum test rows required per group. Defaults to 100.
        top_n_genres (int, optional): Maximum primary genres included in genre partition. Defaults to 16.
        seed (int, optional): Random seed for split reproducibility. Defaults to 42.
        preds_path (Path, optional): Input `paired_test_predictions.csv.gz` path.
        output_json_path (Path, optional): Output JSON summary file path.

    Returns:
        dict[str, Any]: Full conformal audit summary payload.
    """
    t0 = time.time()
    print(f"Loading & deduplicating paired OOS predictions for Design A conformal audit (alpha={alpha:.2f})...")
    df = load_deduplicated_oos_predictions(preds_path)

    # Precompute user -> row index mapping for fast user-disjoint splitting
    user_indices = df.groupby("msno", sort=False).indices
    unique_users = np.array(list(user_indices.keys()), dtype=object)
    n_users = len(unique_users)
    n_cal_users = int(round(n_users * cal_frac))

    y_all = df["y_true"].to_numpy(dtype=np.int8)
    probs_by_model = {m: df[col].to_numpy(dtype=np.float64) for m, col in MODEL_PRED_COLS.items()}
    scores_by_model = {m: compute_binary_nonconformity_scores(y_all, p) for m, p in probs_by_model.items()}

    # Identify eligible subgroups across the deduplicated OOS pool
    lang_counts = df["language_semantic"].value_counts()
    eligible_langs = [g for g, c in lang_counts.items() if c >= (min_cal_n + min_test_n)]

    genre_counts = df["primary_genre_semantic"].value_counts()
    eligible_genres = [g for g, c in genre_counts.items() if c >= (min_cal_n + min_test_n)][:top_n_genres]

    eligible_multi = ["Single-Genre", "Multi-Genre (>=2)"]

    partitions: dict[str, tuple[np.ndarray, list[str]]] = {
        "language": (df["language_semantic"].to_numpy(dtype=object), eligible_langs),
        "primary_genre": (df["primary_genre_semantic"].to_numpy(dtype=object), eligible_genres),
        "intersectionality": (df["intersectionality_group"].to_numpy(dtype=object), eligible_multi),
    }

    # Pool-level AUROC per subgroup (constant across Cal/Test splits for direct AUROC vs Efficiency comparisons)
    subgroup_auroc: dict[str, dict[str, dict[str, float]]] = {m: {} for m in MODEL_PRED_COLS}
    for mname, probs in probs_by_model.items():
        for pname, (g_arr, g_list) in partitions.items():
            subgroup_auroc[mname][pname] = {}
            for g in g_list:
                gmask = g_arr == g
                if len(np.unique(y_all[gmask])) > 1:
                    subgroup_auroc[mname][pname][g] = round(float(roc_auc_score(y_all[gmask], probs[gmask])), 6)

    # Storage across n_splits
    overall_records: dict[str, dict[str, list[dict[str, float]]]] = {
        m: {pname: [] for pname in partitions} for m in MODEL_PRED_COLS
    }
    group_mondrian_records: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        m: {pname: {g: [] for g in g_list} for pname, (_, g_list) in partitions.items()}
        for m in MODEL_PRED_COLS
    }
    group_global_records: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = {
        m: {pname: {g: [] for g in g_list} for pname, (_, g_list) in partitions.items()}
        for m in MODEL_PRED_COLS
    }

    rng = np.random.default_rng(seed)
    print(f"Running {n_splits} user-disjoint 50/50 Cal/Test splits ({n_cal_users:,} / {n_users - n_cal_users:,} users)...")

    for _ in range(n_splits):
        perm = rng.permutation(n_users)
        cal_u = unique_users[perm[:n_cal_users]]
        test_u = unique_users[perm[n_cal_users:]]

        cal_idx = np.concatenate([user_indices[u] for u in cal_u])
        test_idx = np.concatenate([user_indices[u] for u in test_u])
        y_te = y_all[test_idx]

        for mname in MODEL_PRED_COLS:
            cal_scores = scores_by_model[mname][cal_idx]
            p_te = probs_by_model[mname][test_idx]

            # Global conformal threshold calibrated on ALL cal_idx rows
            q_global = compute_conformal_quantile(cal_scores, alpha=alpha)
            global_overall = evaluate_conformal_prediction_sets(y_te, p_te, q_global)

            for pname, (g_arr, g_list) in partitions.items():
                g_cal = g_arr[cal_idx]
                g_te = g_arr[test_idx]

                # Evaluate Mondrian (group-conditional) and Global baseline per group
                te_inc1 = np.zeros(len(test_idx), dtype=bool)
                te_inc0 = np.zeros(len(test_idx), dtype=bool)
                valid_mask = np.zeros(len(test_idx), dtype=bool)

                covs_m, sizes_m, effs_m, covs_g, sizes_g, effs_g = [], [], [], [], [], []
                for g in g_list:
                    cal_mask = g_cal == g
                    te_mask = g_te == g
                    if np.sum(cal_mask) < min_cal_n or np.sum(te_mask) < min_test_n:
                        continue

                    q_g = compute_conformal_quantile(cal_scores[cal_mask], alpha=alpha)
                    m_res = evaluate_conformal_prediction_sets(y_te[te_mask], p_te[te_mask], q_g)
                    m_res["n_cal"] = int(np.sum(cal_mask))
                    group_mondrian_records[mname][pname][g].append(m_res)

                    g_res = evaluate_conformal_prediction_sets(y_te[te_mask], p_te[te_mask], q_global)
                    group_global_records[mname][pname][g].append(g_res)

                    if np.isfinite(q_g):
                        te_inc1[te_mask] = (1.0 - p_te[te_mask]) <= q_g
                        te_inc0[te_mask] = p_te[te_mask] <= q_g
                        valid_mask[te_mask] = True

                    covs_m.append(m_res["empirical_coverage"])
                    sizes_m.append(m_res["mean_set_size"])
                    effs_m.append(m_res["quantile_efficiency"])
                    covs_g.append(g_res["empirical_coverage"])
                    sizes_g.append(g_res["mean_set_size"])
                    effs_g.append(g_res["quantile_efficiency"])

                if np.any(valid_mask):
                    m_sizes = te_inc1[valid_mask].astype(np.int8) + te_inc0[valid_mask].astype(np.int8)
                    m_cov = np.where(y_te[valid_mask] == 1, te_inc1[valid_mask], te_inc0[valid_mask])
                    m_overall_cov = float(np.mean(m_cov))
                    m_overall_size = float(np.mean(m_sizes))
                    m_overall_eff = float(m_overall_size / m_overall_cov) if m_overall_cov > 0.0 else float("nan")
                    overall_records[mname][pname].append(
                        {
                            "mondrian_overall_coverage": m_overall_cov,
                            "mondrian_overall_mean_set_size": m_overall_size,
                            "mondrian_overall_efficiency": m_overall_eff,
                            "mondrian_overall_singleton_rate": float(np.mean(m_sizes == 1)),
                            "mondrian_overall_ambiguity_rate": float(np.mean(m_sizes == 2)),
                            "mondrian_overall_empty_rate": float(np.mean(m_sizes == 0)),
                            "mondrian_max_cov_dev_from_target": float(np.max(np.abs(np.array(covs_m) - (1.0 - alpha)))),
                            "mondrian_efficiency_gap": float(np.nanmax(effs_m) - np.nanmin(effs_m)),
                            "mondrian_set_size_gap": float(np.max(sizes_m) - np.min(sizes_m)),
                            "global_overall_coverage": global_overall["empirical_coverage"],
                            "global_overall_mean_set_size": global_overall["mean_set_size"],
                            "global_overall_efficiency": global_overall["quantile_efficiency"],
                            "global_overall_singleton_rate": global_overall["singleton_rate"],
                            "global_max_cov_dev_from_target": float(np.max(np.abs(np.array(covs_g) - (1.0 - alpha)))),
                            "global_efficiency_gap": float(np.nanmax(effs_g) - np.nanmin(effs_g)),
                            "global_set_size_gap": float(np.max(sizes_g) - np.min(sizes_g)),
                        }
                    )

    # Aggregate results across all n_splits
    models_out: dict[str, Any] = {}
    for mname in MODEL_PRED_COLS:
        models_out[mname] = {"partitions": {}}
        for pname, (_, g_list) in partitions.items():
            subgroups_out = []
            for g in g_list:
                m_recs = group_mondrian_records[mname][pname][g]
                g_recs = group_global_records[mname][pname][g]
                if len(m_recs) < max(10, n_splits // 5):
                    continue
                subgroups_out.append(
                    {
                        "subgroup": g,
                        "total_dedup_rows": int(np.sum(partitions[pname][0] == g)),
                        "auroc": subgroup_auroc[mname][pname].get(g),
                        "mondrian": _aggregate_split_records(m_recs),
                        "global_baseline": _aggregate_split_records(g_recs),
                    }
                )
            models_out[mname]["partitions"][pname] = {
                "overall": _aggregate_split_records(overall_records[mname][pname]),
                "subgroups": subgroups_out,
            }

    payload: dict[str, Any] = {
        "metadata": {
            "design": "Design A: Zero-retrain 50/50 user-disjoint Cal/Test split over deduplicated OOS pool",
            "alpha": alpha,
            "target_coverage": round(1.0 - alpha, 4),
            "n_splits": n_splits,
            "cal_frac": cal_frac,
            "min_cal_n": min_cal_n,
            "min_test_n": min_test_n,
            "total_dedup_oos_rows": int(len(df)),
            "unique_oos_users": int(n_users),
            "cal_users_per_split": int(n_cal_users),
            "test_users_per_split": int(n_users - n_cal_users),
            "seed": seed,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "models": models_out,
    }

    if output_json_path is None:
        output_json_path = REPORTS_DIR / "conformal_quantile_efficiency_summary.json"
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved conformal audit summary to {output_json_path} (elapsed: {time.time() - t0:.2f}s)")
    return payload


if __name__ == "__main__":
    run_conformal_efficiency_audit()
