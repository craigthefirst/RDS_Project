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
    "id": ("Sequential Integer Identifier", "Accurate integer (downcast `int64 -> int32`)"),
    "msno": ("Hashed User Identifier", "String identifier (`str`)"),
    "song_id": ("Hashed Song Identifier", "String identifier (`str`)"),
    "source_system_tab": ("Nominal String (App Tab)", "String (`str`)"),
    "source_screen_name": ("Nominal String (UI Screen)", "String (`str`)"),
    "source_type": ("Nominal String (Playback Source)", "String (`str`)"),
    "target": ("Binary Target Label {0, 1}", "Binary integer (`int64 -> int8`)"),
    "song_length": ("Duration Integer (ms)", "Nullable integer after merge (`float64 -> Int32`); integer in `songs.csv`"),
    "genre_ids": ("Pipe-Delimited Genre IDs", "String (`str`)"),
    "artist_name": ("Artist Name Text", "String (`str`)"),
    "composer": ("Composer Text", "String (`str`)"),
    "lyricist": ("Lyricist Text", "String (`str`)"),
    "language": ("Anonymized Language Code", "Stored as `float64` (1 NaN) -> corrected to nullable `Int16`"),
    "city": ("Integer Category Code (1..21)", "Integer category representation (`int16`)"),
    "bd": ("Age Integer (with Sentinels)", "Integer with sentinel `<=0` / `>100` placeholders (`int16`)"),
    "gender": ("Nominal String (male/female)", "String (`str`)"),
    "registered_via": ("Integer Category Code (Channel)", "Integer category representation (`int16`)"),
    "registration_init_time": ("Calendar Date (`YYYYMMDD`)", "Stored as `int64` (`YYYYMMDD`) -> parsed to `datetime64[us]`"),
    "expiration_date": ("Calendar Date (`YYYYMMDD`)", "Stored as `int64` (`YYYYMMDD`) -> parsed to `datetime64[us]`"),
    "name": ("Song Title Text", "String (`str`)"),
    "isrc": ("Structured Alphanumeric Code", "12-char ISRC string (`str`)"),
    "genre_count": ("Integer Tag Count", "Stored as `float64` after left merge -> corrected to nullable `Int16`"),
    "is_multigenre": ("Binary Boolean Flag", "Stored as mixed `object` -> corrected to nullable `boolean`"),
    "primary_genre": ("Primary Genre ID String", "String (`str`)"),
    "isrc_country": ("2-Letter ISO Country String", "String (`str`)"),
    "isrc_year": ("Calendar Recording Year (Integer)", "Stored as `float64` due to NaNs -> corrected to nullable `Int16`"),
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


def consolidate_unique_features(
    raw_records: list[dict[str, Any]],
    merged_records: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Consolidate schema and missing-value statistics into one deduplicated row per unique feature.

    Args:
        raw_records (list[dict[str, Any]]): Schema & missingness records across all 5 raw CSVs.
        merged_records (list[dict[str, Any]]): Schema & missingness records for `train_sample_100k.csv`.

    Returns:
        list[dict[str, Any]]: Deduplicated feature schema and missingness entries across raw + derived columns.
    """
    merged_by_name = {r["feature"]: r for r in merged_records}
    raw_by_name: dict[str, list[dict[str, Any]]] = {}
    for r in raw_records:
        raw_by_name.setdefault(r["feature"], []).append(r)

    consolidated: list[dict[str, Any]] = []

    # Ordered unique raw features across all 5 KKBox CSVs
    for feat, recs in raw_by_name.items():
        tables_str = ", ".join(r["table"] for r in recs)
        m_rec = merged_by_name.get(feat)

        raw_dtype = recs[0]["raw_pandas_dtype"]
        corr_dtype = recs[0]["corrected_dtype"]
        if m_rec and m_rec["float_stored_as_int"] and not recs[0]["float_stored_as_int"]:
            # Highlight left-join integer-as-float behavior (e.g. song_length)
            raw_dtype = f"{raw_dtype} / float64 (merged)"
            corr_dtype = m_rec["corrected_dtype"]

        # Human-readable raw type description
        if all(r["missing_count"] == 0 for r in recs):
            miss_summary = "0 (0.00%)"
        elif len(recs) == 1:
            r0 = recs[0]
            miss_summary = f"{r0['missing_count']:,} ({r0['missing_pct']:.2f}%)"
        else:
            parts = [f"{r['table']}: {r['missing_count']:,} ({r['missing_pct']:.2f}%)" for r in recs]
            miss_summary = " / ".join(parts)

        sentinels = [r["sentinel_notes"] for r in recs if r["sentinel_notes"] != "None"]
        sentinel_str = "; ".join(sentinels) if sentinels else "None"

        was_fixed = any(r["was_corrected"] for r in recs) or bool(m_rec and m_rec["float_stored_as_int"])
        consolidated.append(
            {
                "feature": feat,
                "source_tables": tables_str,
                "raw_pandas_dtype": raw_dtype,
                "corrected_dtype": corr_dtype,
                "was_corrected": was_fixed,
                "missing_summary": miss_summary,
                "sentinel_notes": sentinel_str,
                "semantic_role": recs[0]["semantic_role"],
            }
        )

    # Append derived features from train_sample_100k.csv not in raw CSVs
    derived_extras = [r for r in merged_records if r["feature"] not in raw_by_name and not (r["feature"].startswith("genre_") and r["feature"] != "genre_count")]
    for r in derived_extras:
        consolidated.append(
            {
                "feature": r["feature"],
                "source_tables": "derived (100k)",
                "raw_pandas_dtype": r["raw_pandas_dtype"],
                "corrected_dtype": r["corrected_dtype"],
                "was_corrected": r["was_corrected"],
                "missing_summary": f"{r['missing_count']:,} ({r['missing_pct']:.2f}%)",
                "sentinel_notes": "None",
                "semantic_role": r["semantic_role"],
            }
        )

    # Collapse the 10 identical binary genre_<id> flag columns into one clean row
    genre_flags = [r for r in merged_records if r["feature"].startswith("genre_") and r["feature"] not in ("genre_ids", "genre_count")]
    if genre_flags:
        r0 = genre_flags[0]
        consolidated.append(
            {
                "feature": f"genre_<id> ({len(genre_flags)} cols)",
                "source_tables": "derived (100k)",
                "raw_pandas_dtype": r0["raw_pandas_dtype"],
                "corrected_dtype": r0["corrected_dtype"],
                "was_corrected": True,
                "missing_summary": f"{r0['missing_count']:,} ({r0['missing_pct']:.2f}%)",
                "sentinel_notes": "Each binary flag indicates membership in one of top 10 genre IDs",
                "semantic_role": "Binary Indicator {0, 1}",
            }
        )

    return consolidated


def _tex_escape(text: str) -> str:
    """Escape LaTeX special characters for safe Overleaf compilation."""
    return (
        str(text)
        .replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
        .replace("#", r"\#")
        .replace("<=", r"$\le$")
        .replace(">", r"$>$")
        .replace("<", r"$<$")
    )


def export_overleaf_latex_table(
    consolidated_records: list[dict[str, Any]],
    output_tex_path: Path,
) -> str:
    """Generate a single consolidated, Overleaf-ready LaTeX table (requires `booktabs`).

    Args:
        consolidated_records (list[dict[str, Any]]): Deduplicated feature schema and missingness rows.
        output_tex_path (Path): Destination `.tex` file path.

    Returns:
        str: Complete LaTeX table source string.
    """
    tex_lines = [
        "% Requires \\usepackage{booktabs,graphicx} in Overleaf preamble",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Consolidated KKBox Feature Schema, Data Type Corrections, and Missing Values Across Raw and Derived Exploration Tables (Deduplicated Features).}",
        r"\label{tab:kkbox_feature_schema_missingness}",
        r"\resizebox{\linewidth}{!}{%",
        r"\begin{tabular}{lllll}",
        r"\toprule",
        r"\textbf{Feature} & \textbf{Table(s)} & \textbf{Stored Type} & \textbf{Corrected Type} & \textbf{Missing Values ($N$, \%)} \\",
        r"\midrule",
    ]
    for r in consolidated_records:
        feat_tex = r"\texttt{" + _tex_escape(r["feature"]) + "}"
        tbl_tex = _tex_escape(r["source_tables"])
        raw_tex = r"\texttt{" + _tex_escape(r["raw_pandas_dtype"]) + "}"
        is_semantic_fix = r["corrected_dtype"] in ("Int8", "Int16", "Int32", "boolean", "datetime64[us]")
        corr_tex = r"\textbf{\texttt{" + _tex_escape(r["corrected_dtype"]) + "}}" if is_semantic_fix else r"\texttt{" + _tex_escape(r["corrected_dtype"]) + "}"
        miss_tex = _tex_escape(r["missing_summary"])
        tex_lines.append(f"{feat_tex} & {tbl_tex} & {raw_tex} & {corr_tex} & {miss_tex} \\\\")

    tex_lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\vspace{4pt}",
        r"\parbox{\linewidth}{\footnotesize \textit{Notes:} Strings remain \texttt{str} and integer category codes (\texttt{city}, \texttt{registered\_via}) remain integers. Type corrections fix integers stored as floats due to \texttt{NaN}s (\texttt{language}, \texttt{isrc\_year}, \texttt{genre\_count}, merged \texttt{song\_length}, and 10 binary \texttt{genre\_$<$id$>$} indicators), mixed-object booleans (\texttt{is\_multigenre}), and \texttt{YYYYMMDD} date integers (\texttt{registration\_init\_time}, \texttt{expiration\_date}). Implicit sentinel values: \texttt{members.bd} has 19,956 out-of-range ages ($\le 0$ or $>100$, 58.01\%); \texttt{songs.language} has 639,467 \texttt{-1} codes (27.85\%).}",
        r"\end{table}",
    ])
    tex_str = "\n".join(tex_lines) + "\n"
    output_tex_path.parent.mkdir(parents=True, exist_ok=True)
    output_tex_path.write_text(tex_str, encoding="utf-8")
    print(f"Exported Overleaf LaTeX table to {output_tex_path}")
    return tex_str


def export_markdown_tables(
    consolidated_records: list[dict[str, Any]],
    overleaf_tex: str,
    raw_records: list[dict[str, Any]],
    merged_records: list[dict[str, Any]],
    output_md_path: Path,
) -> None:
    """Write consolidated Markdown tables and the Overleaf LaTeX snippet to Markdown.

    Args:
        consolidated_records (list[dict[str, Any]]): Deduplicated feature schema and missingness rows.
        overleaf_tex (str): Ready-to-paste Overleaf LaTeX table string.
        raw_records (list[dict[str, Any]]): Raw CSV column records.
        merged_records (list[dict[str, Any]]): Merged exploration sample records.
        output_md_path (Path): Destination markdown path.
    """
    lines = [
        "# Consolidated Feature Data Types, Corrections & Missing Values",
        "",
        "Deduplicated across all **5 raw KKBox CSV tables** (`train.csv`, `test.csv`, `songs.csv`, `members.csv`, `song_extra_info.csv`) "
        "and the **derived columns in `train_sample_100k.csv`**. Strings remain `str` and integer category codes (`city`, `registered_via`) remain integers.",
        "",
        "## 1. Consolidated Deduplicated Table (Feature Types & Missing Values)",
        "",
        "| Feature | Table(s) | Stored Type | Corrected Type | Missing Values | Sentinel / Notes |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in consolidated_records:
        corr_md = f"**`{r['corrected_dtype']}`**" if r["was_corrected"] else f"`{r['corrected_dtype']}`"
        lines.append(
            f"| `{r['feature']}` | `{r['source_tables']}` | `{r['raw_pandas_dtype']}` | {corr_md} "
            f"| {r['missing_summary']} | {r['sentinel_notes']} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Overleaf LaTeX Table (Copy-Paste Ready)",
        "",
        "```latex",
        overleaf_tex.rstrip(),
        "```",
    ])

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
    out_tex = out_md.parent / "feature_types_and_missingness_overleaf.tex"

    consolidated = consolidate_unique_features(raw_records, merged_records)
    overleaf_tex = export_overleaf_latex_table(consolidated, out_tex)

    payload: dict[str, Any] = {
        "metadata": {
            "raw_tables_audited": ["train", "test", "songs", "members", "song_extra_info"],
            "raw_columns_total": len(raw_records),
            "consolidated_unique_features": len(consolidated),
            "raw_columns_corrected": int(sum(1 for r in raw_records if r["was_corrected"])),
            "merged_columns_total": len(merged_records),
            "merged_columns_corrected": int(sum(1 for r in merged_records if r["was_corrected"])),
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "consolidated_features": consolidated,
        "raw_features": raw_records,
        "merged_sample_features": merged_records,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    export_markdown_tables(consolidated, overleaf_tex, raw_records, merged_records, out_md)
    print(f"Completed feature schema & missingness audit in {time.time() - t0:.2f}s")
    return payload


if __name__ == "__main__":
    run_feature_schema_audit()
