"""
Semantic recovery and decoding utilities for anonymized KKBox genre and language IDs.

KKBox anonymized `language` and `genre_ids` as numeric identifiers in the Kaggle release.
This module maps those numeric IDs to empirically verified semantic labels recovered from
artist rosters, song titles (Unicode script distributions), and ISRC country codes
in `songs.csv` and `song_extra_info.csv`.
"""

import json
import re
import sys
from pathlib import Path
from typing import Any
import pandas as pd

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

REPORTS_DIR = Path(__file__).resolve().parent.parent / "reports"
DATA_EXTRACTED_DIR = Path(__file__).resolve().parent.parent / "data" / "extracted"

# Empirically verified language ID -> semantic label mapping
LANGUAGE_LABELS: dict[str, str] = {
    "3.0": "Mandarin",
    "52.0": "English",
    "31.0": "Korean",
    "17.0": "Japanese",
    "10.0": "Taiwanese Hokkien",
    "24.0": "Cantonese",
    "-1.0": "Instrumental / Unspecified",
    "45.0": "Thai",
    "59.0": "SEA Regional Chinese",
    "38.0": "Hindi / Indian",
    "unknown": "Unknown",
}

# Empirically verified genre ID -> semantic label mapping (covering top genres & multi-genre pairs)
GENRE_LABELS: dict[str, str] = {
    "465": "Pop",
    "458": "Mandopop",
    "921": "Soundtrack / OST",
    "1609": "Electronic / Dance",
    "444": "K-Pop",
    "1259": "Hip-Hop / Rap",
    "2022": "Rock",
    "359": "Alternative / Indie",
    "139": "R&B / Soul",
    "2122": "Jazz / Easy Listening",
    "786": "New Age / Instrumental",
    "958": "Classical",
    "437": "J-Pop",
    "451": "Cantopop",
    "1616": "Dance-Pop / Tropical House",
    "2157": "Taiwanese Hokkien Pop",
    "1011": "Country",
    "109": "Urban / Contemporary R&B",
    "947": "Piano / Ambient",
    "430": "Acoustic / Singer-Songwriter",
    "125": "Contemporary R&B",
    "2107": "Electropop",
    "352": "British Indie / Alt-Rock",
    "1995": "Alt-Rock / Indie",
    "1572": "Alternative Rock",
    "275": "Indie / Alt",
    "unknown": "Unknown / Unassigned",
}


def normalize_language_code(value: Any) -> str:
    """Normalize a raw language identifier into canonical string form (e.g., `3.0`).

    Args:
        value (Any): Raw numeric, float, or string language code.

    Returns:
        str: Canonical string key matching `LANGUAGE_LABELS`.
    """
    if pd.isna(value):
        return "unknown"
    text = str(value).strip()
    if not text or text.lower() in ("nan", "<na>", "none", "unknown"):
        return "unknown"
    try:
        return f"{float(text):.1f}"
    except ValueError:
        return text


def normalize_genre_id(value: Any) -> str:
    """Normalize a single raw genre ID into canonical integer-string form (e.g., `465`).

    Args:
        value (Any): Raw genre ID string or float.

    Returns:
        str: Canonical string ID matching `GENRE_LABELS`.
    """
    if pd.isna(value):
        return "unknown"
    text = str(value).strip()
    if not text or text.lower() in ("nan", "<na>", "none", "unknown"):
        return "unknown"
    try:
        return str(int(float(text)))
    except ValueError:
        return text


def decode_language(lang_code: Any, include_code: bool = False) -> str:
    """Map an anonymized KKBox language code to its human-readable semantic label.

    Args:
        lang_code (Any): Raw language identifier (`3.0`, `52.0`, etc.).
        include_code (bool, optional): Whether to append the raw code in parentheses. Defaults to False.

    Returns:
        str: Semantic language name (e.g., `'Mandarin'` or `'Mandarin (3.0)'`).
    """
    norm = normalize_language_code(lang_code)
    label = LANGUAGE_LABELS.get(norm, f"Other ({norm})")
    if include_code and norm != "unknown" and not label.startswith("Other"):
        return f"{label} ({norm})"
    return label


def decode_genre(genre_id: Any, include_id: bool = False) -> str:
    """Map a single anonymized KKBox genre ID to its human-readable semantic label.

    Args:
        genre_id (Any): Raw genre ID (`465`, `921`, etc.).
        include_id (bool, optional): Whether to append the numeric ID in parentheses. Defaults to False.

    Returns:
        str: Semantic genre name (e.g., `'Soundtrack / OST'` or `'Soundtrack / OST (921)'`).
    """
    norm = normalize_genre_id(genre_id)
    label = GENRE_LABELS.get(norm, f"Genre {norm}")
    if include_id and norm != "unknown" and not label.startswith("Genre "):
        return f"{label} ({norm})"
    return label


def decode_genre_list(genre_ids_str: Any, include_ids: bool = False) -> str:
    """Decode a pipe-delimited multi-genre string into readable intersecting genre names.

    Args:
        genre_ids_str (Any): Pipe-separated genre IDs (e.g., `'444|1259'`).
        include_ids (bool, optional): Whether to include numeric IDs alongside names. Defaults to False.

    Returns:
        str: Plus-joined semantic genre labels (e.g., `'K-Pop + Hip-Hop / Rap'`).
    """
    if pd.isna(genre_ids_str):
        return GENRE_LABELS["unknown"]
    text = str(genre_ids_str).strip()
    if not text or text.lower() in ("nan", "<na>", "none", "unknown"):
        return GENRE_LABELS["unknown"]
    parts = [p.strip() for p in text.split("|") if p.strip()]
    decoded = [decode_genre(p, include_id=include_ids) for p in parts]
    # Deduplicate consecutive identical labels if multiple sub-IDs share a broad family
    unique_ordered = list(dict.fromkeys(decoded))
    return " + ".join(unique_ordered) if unique_ordered else GENRE_LABELS["unknown"]


def annotate_predictions_with_semantics(df: pd.DataFrame) -> pd.DataFrame:
    """Add human-readable semantic genre and language columns to a predictions or interaction DataFrame.

    Args:
        df (pd.DataFrame): DataFrame containing `language`, `primary_genre`, and/or `genre_ids`.

    Returns:
        pd.DataFrame: Copy of DataFrame with `language_name`, `primary_genre_name`, and `genre_names`.
    """
    out = df.copy()
    if "language" in out.columns:
        out["language_name"] = out["language"].map(decode_language)
    if "primary_genre" in out.columns:
        out["primary_genre_name"] = out["primary_genre"].map(decode_genre)
    if "genre_ids" in out.columns:
        out["genre_names"] = out["genre_ids"].map(decode_genre_list)
    return out


def _compute_script_breakdown(titles: pd.Series) -> dict[str, float]:
    """Compute Unicode script percentages across up to 500 sample song titles.

    Args:
        titles (pd.Series): Series of song title strings.

    Returns:
        dict[str, float]: Share of Latin, CJK ideographs, Japanese Kana, and Korean Hangul characters.
    """
    joined = " ".join(str(x) for x in titles.dropna().head(500))
    if not joined:
        return {"latin_pct": 0.0, "cjk_pct": 0.0, "kana_pct": 0.0, "hangul_pct": 0.0}
    n_hangul = len(re.findall(r"[\uac00-\ud7af]", joined))
    n_kana = len(re.findall(r"[\u3040-\u30ff]", joined))
    n_cjk = len(re.findall(r"[\u4e00-\u9fff]", joined))
    n_latin = len(re.findall(r"[A-Za-z]", joined))
    total = max(1, n_hangul + n_kana + n_cjk + n_latin)
    return {
        "latin_pct": round(n_latin / total * 100, 1),
        "cjk_pct": round(n_cjk / total * 100, 1),
        "kana_pct": round(n_kana / total * 100, 1),
        "hangul_pct": round(n_hangul / total * 100, 1),
    }


def export_semantic_mapping_report(
    output_md: Path = REPORTS_DIR / "semantic_id_mapping.md",
    output_json: Path = REPORTS_DIR / "semantic_id_mapping.json",
) -> dict[str, Any]:
    """Verify and export empirical evidence (artists, ISRC countries, scripts) for semantic mappings.

    Args:
        output_md (Path, optional): Output markdown report path.
        output_json (Path, optional): Output JSON evidence path.

    Returns:
        dict[str, Any]: Structured mapping evidence for languages and genres.
    """
    songs = pd.read_csv(DATA_EXTRACTED_DIR / "songs.csv")
    extra = pd.read_csv(DATA_EXTRACTED_DIR / "song_extra_info.csv")
    preds = pd.read_csv(
        REPORTS_DIR / "paired_test_predictions.csv.gz",
        usecols=["song_id"],
    )

    song_pop = preds["song_id"].value_counts()
    songs["oos_plays"] = songs["song_id"].map(song_pop).fillna(0).astype(int)
    merged = songs.merge(extra[["song_id", "name", "isrc"]], on="song_id", how="left")
    merged["cc"] = merged["isrc"].astype(object).fillna("").astype(str).str.slice(0, 2)
    merged["lang_key"] = merged["language"].map(normalize_language_code)

    lang_evidence = []
    for lang_key, grp in merged.groupby("lang_key"):
        oos_plays = int(grp["oos_plays"].sum())
        if len(grp) < 100 and oos_plays < 10:
            continue
        top_grp = grp.sort_values("oos_plays", ascending=False)
        active = top_grp[top_grp["oos_plays"] > 0]
        artist_src = active if len(active) > 0 else grp
        top_artists = (
            artist_src.groupby("artist_name")["oos_plays"]
            .sum()
            .sort_values(ascending=False)
            .head(4)
            .index.tolist()
            if len(active) > 0
            else grp["artist_name"].value_counts().head(4).index.tolist()
        )
        top_cc = grp[grp["cc"] != ""]["cc"].value_counts().head(3).to_dict()
        scripts = _compute_script_breakdown(top_grp["name"])
        lang_evidence.append({
            "code": lang_key,
            "semantic_label": decode_language(lang_key),
            "catalog_songs": int(len(grp)),
            "oos_plays": oos_plays,
            "top_isrc_countries": top_cc,
            "scripts": scripts,
            "top_artists": [str(a) for a in top_artists],
        })
    lang_evidence.sort(key=lambda x: -x["oos_plays"])

    active_songs = merged[merged["oos_plays"] > 0].copy()
    active_songs["g_list"] = (
        active_songs["genre_ids"].astype(object).fillna("unknown").astype(str).str.split("|")
    )
    exploded = active_songs.explode("g_list")
    exploded["g_key"] = exploded["g_list"].map(normalize_genre_id)

    genre_evidence = []
    top_genre_keys = (
        exploded.groupby("g_key")["oos_plays"].sum().sort_values(ascending=False).head(20).index.tolist()
    )
    for g_key in top_genre_keys:
        grp = exploded[exploded["g_key"] == g_key]
        oos_plays = int(grp["oos_plays"].sum())
        top_artists = (
            grp.groupby("artist_name")["oos_plays"].sum().sort_values(ascending=False).head(4).index.tolist()
        )
        top_langs = {
            decode_language(k, include_code=True): int(v)
            for k, v in grp.groupby("lang_key")["oos_plays"].sum().sort_values(ascending=False).head(2).items()
        }
        top_cc = (
            grp[grp["cc"] != ""].groupby("cc")["oos_plays"].sum().sort_values(ascending=False).head(3).to_dict()
        )
        genre_evidence.append({
            "genre_id": g_key,
            "semantic_label": decode_genre(g_key),
            "oos_plays": oos_plays,
            "unique_active_songs": int(len(grp)),
            "top_languages": top_langs,
            "top_isrc_countries": top_cc,
            "top_artists": [str(a) for a in top_artists],
        })

    # Write markdown report
    lines = [
        "# KKBox Semantic Recovery Report: Language & Genre IDs",
        "",
        "KKBox anonymized `language` and `genre_ids` as numeric identifiers. Below are the "
        "empirically recovered semantic labels derived from ISRC country prefixes (`song_extra_info.csv`), "
        "Unicode title script distributions, and top artist rosters (`songs.csv`).",
        "",
        "## 1. Recovered Language Codes",
        "",
        "| Code | Semantic Label | OOS Plays | Catalog Songs | Top ISRC Countries | Representative Artists |",
        "|---|---|---|---|---|---|",
    ]
    for item in lang_evidence:
        cc_str = ", ".join(f"{k} ({v:,})" for k, v in item["top_isrc_countries"].items())
        art_str = ", ".join(item["top_artists"])
        lines.append(
            f"| `{item['code']}` | **{item['semantic_label']}** | {item['oos_plays']:,} | "
            f"{item['catalog_songs']:,} | {cc_str} | {art_str} |"
        )

    lines.extend([
        "",
        "## 2. Recovered Top Genre IDs",
        "",
        "| Genre ID | Semantic Label | OOS Plays | Top Languages | Top ISRC Countries | Representative Artists |",
        "|---|---|---|---|---|---|",
    ])
    for item in genre_evidence:
        lang_str = ", ".join(f"{k}" for k in item["top_languages"].keys())
        cc_str = ", ".join(f"{k}" for k in item["top_isrc_countries"].keys())
        art_str = ", ".join(item["top_artists"])
        lines.append(
            f"| `{item['genre_id']}` | **{item['semantic_label']}** | {item['oos_plays']:,} | "
            f"{lang_str} | {cc_str} | {art_str} |"
        )

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")

    payload = {"languages": lang_evidence, "genres": genre_evidence}
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Exported semantic mapping report to {output_md} and {output_json}")
    return payload


if __name__ == "__main__":
    export_semantic_mapping_report()

