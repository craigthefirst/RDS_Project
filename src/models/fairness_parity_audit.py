"""
Fairness Parity Metrics Audit: Selection Rate (Demographic Parity) & False-Negative Rate (Equal Opportunity).

Evaluates algorithmic fairness disparities across semantic Languages and Top 16 Primary Genres
for both competition models (`1st_ensemble` and `3rd_place`, plus `1st_lgb` and `1st_nn`) using the
exact 40-draw paired user-grouped bootstrap out-of-sample predictions (`reports/paired_test_predictions.csv.gz`).

Fairness metrics computed per model and partition (`threshold = 0.50`):
1. **Selection Rate (`SR_g`)**: `P(p_hat >= 0.50 | G = g)` — Demographic Parity Difference (`max - min`),
   Disparate Impact Ratio (`min / max`, compared against the 0.80 four-fifths benchmark), and
   Calibration-to-Base-Rate difference (`SR_g - BaseRate_g`).
2. **False-Negative Rate (`FNR_g`)**: `P(p_hat < 0.50 | Y = 1, G = g)` (= `1 - TPR_g`) —
   Equal Opportunity Error Disparity (`max FNR - min FNR` and `max FNR / min FNR`), paired with
   **False-Positive Rate (`FPR_g`)** to report overall Equalized Odds Gap (`max(|FNR_g - FNR_overall|, |FPR_g - FPR_overall|)`
   and `max(FNR_gap, FPR_gap)`).
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.models.bootstrap_audit import REPORTS_DIR
from src.models.subpopulation_accuracy_audit import (
    MODEL_PRED_COLS,
    _aggregate_round_metrics,
    compute_weighted_accuracy_metrics,
    load_paired_oos_with_semantics,
)


def compute_partition_parity_summary(
    subgroups_data: list[dict[str, Any]],
    overall_pooled: dict[str, float],
) -> dict[str, Any]:
    """Compute Demographic Parity, Equal Opportunity (FNR), and Equalized Odds parity statistics.

    Args:
        subgroups_data (list[dict[str, Any]]): Subgroup records containing `pooled` metrics.
        overall_pooled (dict[str, float]): Aggregate overall weighted metrics for the model.

    Returns:
        dict[str, Any]: Partition-level disparity gaps, ratios, and worst/best subgroups.
    """
    valid = [s for s in subgroups_data if s.get("pooled")]
    if not valid:
        return {}

    srs = {s["subgroup"]: s["pooled"]["selection_rate"] for s in valid}
    fnrs = {s["subgroup"]: s["pooled"]["fnr"] for s in valid}
    fprs = {s["subgroup"]: s["pooled"]["fpr"] for s in valid}
    sr_minus_br = {s["subgroup"]: (s["pooled"]["selection_rate"] - s["pooled"]["base_rate"]) for s in valid}

    min_sr_grp = min(srs, key=srs.get)
    max_sr_grp = max(srs, key=srs.get)
    min_fnr_grp = min(fnrs, key=fnrs.get)
    max_fnr_grp = max(fnrs, key=fnrs.get)
    min_fpr_grp = min(fprs, key=fprs.get)
    max_fpr_grp = max(fprs, key=fprs.get)

    sr_gap = float(srs[max_sr_grp] - srs[min_sr_grp])
    sr_ratio = float(srs[min_sr_grp] / srs[max_sr_grp]) if srs[max_sr_grp] > 0 else float("nan")
    fnr_gap = float(fnrs[max_fnr_grp] - fnrs[min_fnr_grp])
    fnr_ratio = float(fnrs[max_fnr_grp] / fnrs[min_fnr_grp]) if fnrs[min_fnr_grp] > 0 else float("nan")
    fpr_gap = float(fprs[max_fpr_grp] - fprs[min_fpr_grp])

    return {
        "demographic_parity_diff": sr_gap,
        "demographic_parity_ratio": sr_ratio,
        "passes_four_fifths_rule": bool(sr_ratio >= 0.80) if np.isfinite(sr_ratio) else None,
        "lowest_sr_group": min_sr_grp,
        "lowest_sr_value": float(srs[min_sr_grp]),
        "highest_sr_group": max_sr_grp,
        "highest_sr_value": float(srs[max_sr_grp]),
        "fnr_gap": fnr_gap,
        "fnr_ratio": fnr_ratio,
        "lowest_fnr_group": min_fnr_grp,
        "lowest_fnr_value": float(fnrs[min_fnr_grp]),
        "highest_fnr_group": max_fnr_grp,
        "highest_fnr_value": float(fnrs[max_fnr_grp]),
        "fpr_gap": fpr_gap,
        "equalized_odds_max_gap": float(max(fnr_gap, fpr_gap)),
        "max_abs_fnr_dev_from_overall": float(max(abs(v - overall_pooled["fnr"]) for v in fnrs.values())),
        "max_abs_sr_dev_from_overall": float(max(abs(v - overall_pooled["selection_rate"]) for v in srs.values())),
        "max_abs_sr_minus_base_rate": float(max(abs(v) for v in sr_minus_br.values())),
    }


def run_fairness_parity_audit(
    threshold: float = 0.50,
    min_pooled_rows: int = 500,
    min_round_rows: int = 20,
    top_n_genres: int = 16,
    output_json_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Run the 40-draw Selection Rate and False-Negative Rate fairness audit across languages & genres.

    Args:
        threshold (float, optional): Probability decision cutoff. Defaults to 0.50.
        min_pooled_rows (int, optional): Minimum pooled OOS rows per subgroup. Defaults to 500.
        min_round_rows (int, optional): Minimum rows per draw to contribute to draw SEs/CIs. Defaults to 20.
        top_n_genres (int, optional): Number of top semantic genres to audit. Defaults to 16.
        output_json_path (Path, optional): Output JSON file path.

    Returns:
        dict[str, Any]: Structured fairness audit summary with Selection Rate, FNR, FPR, Base Rate,
            Demographic Parity ratios/gaps, and Equal Opportunity gaps.
    """
    t0 = time.time()
    print(f"Loading 40-draw paired OOS predictions for fairness audit (threshold={threshold:.2f})...")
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
    round_groups = {r: idx.to_numpy() for r, idx in df.groupby("round").groups.items()}

    models_out: dict[str, Any] = {}
    for mname, pcol in MODEL_PRED_COLS.items():
        p_all = df[pcol].to_numpy(dtype=np.float64)
        overall_pooled = compute_weighted_accuracy_metrics(y_all, p_all, w_all, threshold=threshold)
        overall_rounds = [
            compute_weighted_accuracy_metrics(y_all[round_groups[r]], p_all[round_groups[r]], w_all[round_groups[r]], threshold=threshold)
            for r in rounds_sorted
        ]

        part_out: dict[str, Any] = {}
        for pname, (col_name, g_list) in partitions.items():
            g_col = df[col_name].to_numpy(dtype=object)
            subgroups_out = []
            for g in g_list:
                g_mask = g_col == g
                pooled_metrics = compute_weighted_accuracy_metrics(
                    y_all[g_mask], p_all[g_mask], w_all[g_mask], threshold=threshold
                )
                pooled_metrics["selection_minus_base_rate"] = float(
                    pooled_metrics["selection_rate"] - pooled_metrics["base_rate"]
                )
                pooled_metrics["selection_over_base_rate"] = (
                    float(pooled_metrics["selection_rate"] / pooled_metrics["base_rate"])
                    if pooled_metrics["base_rate"] > 0
                    else float("nan")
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
                        m_res["selection_minus_base_rate"] = float(m_res["selection_rate"] - m_res["base_rate"])
                        r_records.append(m_res)

                subgroups_out.append(
                    {
                        "subgroup": g,
                        "n_pooled_rows": int(np.sum(g_mask)),
                        "n_pooled_positives": int(np.sum(y_all[g_mask] == 1)),
                        "pooled": pooled_metrics,
                        "bootstrap": _aggregate_round_metrics(r_records),
                    }
                )

            part_out[pname] = {
                "parity_summary": compute_partition_parity_summary(subgroups_out, overall_pooled),
                "subgroups": subgroups_out,
            }

        models_out[mname] = {
            "overall_pooled": overall_pooled,
            "overall_bootstrap": _aggregate_round_metrics(overall_rounds),
            "partitions": part_out,
        }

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
    }

    if output_json_path is None:
        output_json_path = REPORTS_DIR / "fairness_parity_summary.json"
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved fairness parity summary to {output_json_path} (elapsed: {time.time() - t0:.2f}s)")
    return payload


if __name__ == "__main__":
    run_fairness_parity_audit()
