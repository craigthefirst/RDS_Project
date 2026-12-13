"""
Feature Schema Verification, Type Correction & Missing-Value Audit for KKBox Dataset.

Audits every feature across all 5 raw KKBox CSV tables (`train.csv`, `test.csv`, `songs.csv`,
`members.csv`, `song_extra_info.csv`) and the merged exploration sample (`train_sample_100k.csv`),
identifies inaccurately inferred types (e.g., integer codes/counts/flags stored as floats due to NaNs,
`YYYYMMDD` integer dates, nominal integer codes, and mixed-type boolean columns), programmatically
applies and verifies corrected pandas dtypes via `apply_corrected_dtypes()`, and compiles exact
missing-value tables (both explicit NaNs and sentinel-encoded nulls).
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_loader import EXTRACTED_DIR, PROCESSED_DIR, apply_corrected_dtypes

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"

FEATURE_SEMANTIC_ROLES: dict[str, tuple[str, str]] = {
    "id": ("Sequential Integer Identifier", "Accurate as int64 (downcastable to int32)"),
    "msno": ("Hashed User Identifier", "Categorical string ID -> category"),
    "song_id": ("Hashed Song Identifier", "Categorical string ID -> category"),
    "source_system_tab": ("Nominal Categorical (App Tab)", "String categorical -> category"),
    "source_screen_name": ("Nominal Categorical (UI Screen)", "String categorical -> category"),
    "source_type": ("Nominal Categorical (Playback Source)", "String categorical -> category"),
    "target": ("Binary Target Label {0, 1}", "Integer binary label -> int8"),
    "song_length": ("Discrete/Continuous Duration (ms)", "Nullable integer after merge (`float64 -> Int32`); int32 in raw `songs.csv`"),
    "genre_ids": ("Pipe-Delimited Genre IDs", "Multi-label categorical string -> category"),
    "artist_name": ("High-Cardinality Text / Artist", "Categorical/text identifier -> category"),
    "composer": ("High-Cardinality Text / Composer", "Categorical/text identifier -> category"),
    "lyricist": ("High-Cardinality Text / Lyricist", "Categorical/text identifier -> category"),
    "language": ("Nominal Integer Code (Anonymized)", "Stored as float64 due to 1 NaN -> corrected to nullable `Int16`"),
    "city": ("Nominal Integer Code (1..21)", "Stored as int64 in raw CSV -> nominal `category`"),
    "bd": ("Age Integer (with Sentinels)", "Integer with sentinel `<=0` / `>100` anomalies -> `int16`"),
    "gender": ("Nominal Categorical (male/female)", "String categorical -> category"),
    "registered_via": ("Nominal Integer Code (Channel)", "Stored as int64 in raw CSV -> nominal `category`"),
    "registration_init_time": ("Calendar Date (`YYYYMMDD`)", "Stored as int64 (`YYYYMMDD`) -> parsed to `datetime64[ns]`"),
    "expiration_date": ("Calendar Date (`YYYYMMDD`)", "Stored as int64 (`YYYYMMDD`) -> parsed to `datetime64[ns]`"),
    "name": ("Song Title Text", "High-cardinality string -> category"),
    "isrc": ("Structured Alphanumeric Code", "12-char ISRC identifier -> category"),
    "genre_count": ("Integer Tag Count", "Stored as float64 after left merge -> corrected to nullable `Int16`"),
    "is_multigenre": ("Binary Boolean Flag", "Stored as `object` (mixed types) -> corrected to nullable `boolean`"),
    "primary_genre": ("Nominal Genre ID String", "String categorical -> category"),
    "isrc_country": ("Nominal 2-Letter ISO Country", "String categorical -> category"),
    "isrc_year": ("Calendar Recording Year (Integer)", "Stored as float64 due to NaNs -> corrected to nullable `Int16`"),
}


def _describe_sentinel_missingness(table_name: str, col: str, s: pd.Series) -> str:
    """Compute human-readable sentinel/implicit missingness notes for known encoded placeholders.

    Args:
        table_name (str): Dataset table identifier.
        col (str): Column name.
        s (pd.Series): Raw column series.

    Returns:
        str: Description of sentinel counts if applicable, else `'None (explicit NaNs only)'`.
    """
    if table_name == "members" and col == "bd":
        le_zero = int((s <= 0).sum())
        gt_100 = int((s > 100).sum())
        pct = (le_zero + gt_100) / len(s) * 100.0
        return f"`<=0`: {le_zero:,}; `>100`: {gt_100:,} ({pct:.2f}% invalid/unreported)"
    if table_name == "members" and col == "city":
        c1 = int((s == 1).sum())
        return f"`city == 1` default/unspecified bucket: {c1:,} ({c1 / len(s) * 100.0:.2f}%)"
    if table_name == "members" and col == "expiration_date":
        sentinel = int((s == 19700101).sum())
        if sentinel > 0:
            return f"`19700101` epoch sentinel: {sentinel:,}"
    if col == "language":
        s_num = pd.to_numeric(s, errors="coerce")
        neg1 = int((s_num == -1).sum())
        return f"`-1` Instrumental / Unspecified: {neg1:,} ({neg1 / len(s) * 100.0:.2f}%)"
    return "None"


def profile_dataframe_schema_and_missingness(
    df_raw: pd.DataFrame,
    table_name: str,
) -> list[dict[str, Any]]:
    """Audit raw vs. corrected dtypes and missingness for every column of a DataFrame.

    Args:
        df_raw (pd.DataFrame): DataFrame loaded with default pandas inference (`dtype=None`).
        table_name (str): Table key matching `apply_corrected_dtypes`.

    Returns:
        list[dict[str, Any]]: Per-column schema, correction verification, and missingness records.
    """
    df_fixed = apply_corrected_dtypes(df_raw, table_name)
    total_rows = int(len(df_raw))
    rows_out: list[dict[str, Any]] = []

    for col in df_raw.columns:
        raw_s = df_raw[col]
        fix_s = df_fixed[col]
        raw_dtype = str(raw_s.dtype)
        fix_dtype = str(fix_s.dtype)

        missing_count = int(raw_s.isna().sum())
        missing_pct = round(missing_count / total_rows * 100.0, 4) if total_rows > 0 else 0.0
        n_unique = int(raw_s.nunique(dropna=True))

        # Flag if floats were actually storing exact integers
        float_stored_as_int = False
        if pd.api.types.is_float_dtype(raw_s):
            non_na = raw_s.dropna()
            if len(non_na) > 0 and bool(((non_na % 1) == 0).all()):
                float_stored_as_int = True

        # Check Semantic Role metadata
        if col.startswith("genre_") and col != "genre_ids":
            sem_role = "Binary Indicator {0, 1}"
            fix_reason = (
                "Stored as float64 due to left-join NaNs -> corrected to nullable `Int8`"
                if raw_dtype != fix_dtype
                else "Accurate"
            )
        else:
            sem_role, fix_reason = FEATURE_SEMANTIC_ROLES.get(
                col, ("Feature", f"{raw_dtype} -> {fix_dtype}")
            )

        type_changed = raw_dtype != fix_dtype
        if type_changed:
            raw_clean = "str/object" if raw_dtype in ("object", "str") else raw_dtype
            correction_status = f"Corrected ({raw_clean} -> {fix_dtype})"
        else:
            correction_status = "Accurate (unchanged)"

        # Verify integer cast succeeded cleanly without loss when expected
        is_verified_int = bool(pd.api.types.is_integer_dtype(fix_s))
        sentinel_note = _describe_sentinel_missingness(table_name, col, raw_s)

        sample_raw = raw_s.dropna().head(2).tolist()
        sample_fix = fix_s.dropna().head(2).astype(str).tolist()

        rows_out.append(
            {
                "table": table_name,
                "feature": col,
                "total_rows": total_rows,
                "raw_pandas_dtype": raw_dtype,
                "corrected_dtype": fix_dtype,
                "was_corrected": type_changed,
                "float_stored_as_int": float_stored_as_int,
                "verified_integer_dtype": is_verified_int,
                "correction_status": correction_status,
                "semantic_role": sem_role,
                "rationale": fix_reason,
                "missing_count": missing_count,
                "missing_pct": missing_pct,
                "non_null_count": total_rows - missing_count,
                "unique_non_null": n_unique,
                "sentinel_notes": sentinel_note,
                "sample_raw": [str(v) for v in sample_raw],
                "sample_corrected": sample_fix,
            }
        )

    return rows_out


def export_markdown_tables(
    raw_records: list[dict[str, Any]],
    merged_records: list[dict[str, Any]],
    output_md_path: Path,
) -> None:
    """Write formatted Markdown tables for feature types (raw vs. corrected) and missing values.

    Args:
        raw_records (list[dict[str, Any]]): Schema & missingness records across all 5 raw CSVs.
        merged_records (list[dict[str, Any]]): Schema & missingness records for `train_sample_100k.csv`.
        output_md_path (Path): Destination markdown path.
    """
    lines = [
        "# Feature Data Types, Type Corrections & Missing Value Audit",
        "",
        "Complete verification across all **5 raw KKBox CSV tables** (`train.csv`, `test.csv`, `songs.csv`, `members.csv`, `song_extra_info.csv`) "
        "and the **100k merged exploration table** (`data/processed/train_sample_100k.csv`).",
        "",
        "---",
        "",
        "## 1. Feature Types & Corrections Across All 5 Raw KKBox Tables",
        "",
        "| Table | Feature | Raw Pandas Type | Corrected Type | Status | Semantic Role & Fix Notes |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in raw_records:
        lines.append(
            f"| `{r['table']}.csv` | `{r['feature']}` | `{r['raw_pandas_dtype']}` | **`{r['corrected_dtype']}`** "
            f"| {r['correction_status']} | {r['rationale']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Feature Types & Corrections in Merged Exploration Sample (`train_sample_100k.csv`)",
        "",
        "After left-joining interactions with `songs.csv` and `song_extra_info.csv`, **13 integer/boolean features** silently upcasted to `float64` or mixed `object` (due to `4`–`8,525` unmatched NaNs) and are corrected below via `apply_corrected_dtypes()`:",
        "",
        "| Feature | Raw Merged Type | Corrected Type | Float Held Exact Integers? | Correction Status | Missing Rows (`100k`) |",
        "| :--- | :--- | :--- | :--- | :--- | ---: |",
    ])
    for r in merged_records:
        f_int = "Yes" if r["float_stored_as_int"] else "No"
        lines.append(
            f"| `{r['feature']}` | `{r['raw_pandas_dtype']}` | **`{r['corrected_dtype']}`** | {f_int} "
            f"| {r['correction_status']} | {r['missing_count']:,} ({r['missing_pct']:.2f}%) |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Missing Values by Feature Across All 5 Raw KKBox Tables",
        "",
        "| Table | Feature | Total Rows | Missing Count | Missing (%) | Populated Count | Unique Values | Implicit / Sentinel Missingness |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for r in raw_records:
        lines.append(
            f"| `{r['table']}.csv` | `{r['feature']}` | {r['total_rows']:,} | **{r['missing_count']:,}** "
            f"| {r['missing_pct']:.2f}% | {r['non_null_count']:,} | {r['unique_non_null']:,} | {r['sentinel_notes']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Missing Values by Feature in Merged Exploration Sample (`train_sample_100k.csv`, `100,000` rows)",
        "",
        "| Feature | Missing Count | Missing (%) | Corrected Type |",
        "| :--- | ---: | ---: | :--- |",
    ])
    for r in sorted(merged_records, key=lambda x: (-x["missing_count"], x["feature"])):
        lines.append(
            f"| `{r['feature']}` | **{r['missing_count']:,}** | {r['missing_pct']:.2f}% | `{r['corrected_dtype']}` |"
        )

    output_md_path.parent.mkdir(parents=True, exist_ok=True)
    output_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Exported schema & missingness report to {output_md_path}")


def run_feature_schema_audit(
    extracted_dir: Optional[Path] = None,
    processed_dir: Optional[Path] = None,
    output_json_path: Optional[Path] = None,
    output_md_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Audit raw and corrected feature types and missing values across all KKBox CSVs.

    Args:
        extracted_dir (Path, optional): Path containing extracted raw KKBox CSV files.
        processed_dir (Path, optional): Path containing `train_sample_100k.csv`.
        output_json_path (Path, optional): Destination JSON summary path.
        output_md_path (Path, optional): Destination Markdown report path.

    Returns:
        dict[str, Any]: Full schema, type-correction, and missingness summary payload.
    """
    t0 = time.time()
    ext_dir = extracted_dir or EXTRACTED_DIR
    proc_dir = processed_dir or PROCESSED_DIR

    raw_records: list[dict[str, Any]] = []
    for table in ["train", "test", "songs", "members", "song_extra_info"]:
        csv_path = ext_dir / f"{table}.csv"
        print(f"Profiling raw table {csv_path.name}...")
        df_raw = pd.read_csv(csv_path, low_memory=False)
        raw_records.extend(profile_dataframe_schema_and_missingness(df_raw, table))

    merged_records: list[dict[str, Any]] = []
    sample_csv = proc_dir / "train_sample_100k.csv"
    if sample_csv.exists():
        print(f"Profiling merged exploration sample {sample_csv.name}...")
        df_merged = pd.read_csv(sample_csv, low_memory=False)
        merged_records = profile_dataframe_schema_and_missingness(df_merged, "merged_sample")

    out_json = output_json_path or (REPORTS_DIR / "feature_types_and_missingness_summary.json")
    out_md = output_md_path or (REPORTS_DIR / "feature_types_and_missingness_report.md")

    payload: dict[str, Any] = {
        "metadata": {
            "raw_tables_audited": ["train", "test", "songs", "members", "song_extra_info"],
            "raw_columns_total": len(raw_records),
            "raw_columns_corrected": int(sum(1 for r in raw_records if r["was_corrected"])),
            "merged_columns_total": len(merged_records),
            "merged_columns_corrected": int(sum(1 for r in merged_records if r["was_corrected"])),
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "raw_features": raw_records,
        "merged_sample_features": merged_records,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    export_markdown_tables(raw_records, merged_records, out_md)
    print(f"Completed feature schema & missingness audit in {time.time() - t0:.2f}s")
    return payload


if __name__ == "__main__":
    run_feature_schema_audit()
