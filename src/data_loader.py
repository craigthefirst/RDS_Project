"""
Data loading and preprocessing utilities for the KKBox Music Recommendation Challenge dataset.

This module provides optimized loading functions, schema definitions, genre
and language parsers, and merging utilities designed for fairness analysis across songs.
"""

from pathlib import Path
from typing import Optional
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
EXTRACTED_DIR = DATA_DIR / "extracted"
PROCESSED_DIR = DATA_DIR / "processed"


def get_default_dtypes() -> dict[str, dict[str, str]]:
    """Return dictionary of recommended pandas dtypes for each KKBox dataset.

    Returns:
        dict[str, dict[str, str]]: Nested dictionary mapping dataset name to column dtype specs.
    """
    return {
        "train": {
            "msno": "category",
            "song_id": "category",
            "source_system_tab": "category",
            "source_screen_name": "category",
            "source_type": "category",
            "target": "int8",
        },
        "test": {
            "id": "int32",
            "msno": "category",
            "song_id": "category",
            "source_system_tab": "category",
            "source_screen_name": "category",
            "source_type": "category",
        },
        "songs": {
            "song_id": "category",
            "song_length": "int32",
            "genre_ids": "category",
            "artist_name": "category",
            "composer": "category",
            "lyricist": "category",
            "language": "float32",
        },
        "members": {
            "msno": "category",
            "city": "category",
            "bd": "int16",
            "gender": "category",
            "registered_via": "category",
            "registration_init_time": "int32",
            "expiration_date": "int32",
        },
        "song_extra_info": {
            "song_id": "category",
            "name": "category",
            "isrc": "category",
        },
    }


def get_corrected_dtypes() -> dict[str, dict[str, str]]:
    """Return strictly typed pandas dtypes fixing inaccurate default inferences per KKBox table.

    Leaves strings as strings (`str`) and integer-coded categories (`city`, `registered_via`)
    as integers, while correcting integers stored as floats due to missing values (`songs.language`,
    `isrc_year`, `genre_count`, merged `song_length`, and `genre_*` binary flags -> nullable `Int*`),
    integer-encoded calendar dates (`registration_init_time`, `expiration_date` -> `datetime64[ns]`),
    and mixed-object booleans (`is_multigenre` -> `boolean`).

    Returns:
        dict[str, dict[str, str]]: Nested mapping from table name (`train`, `test`, `songs`,
            `members`, `song_extra_info`, `merged_sample`) to accurate pandas dtype specs.
    """
    return {
        "train": {
            "msno": "str",
            "song_id": "str",
            "source_system_tab": "str",
            "source_screen_name": "str",
            "source_type": "str",
            "target": "int8",
        },
        "test": {
            "id": "int32",
            "msno": "str",
            "song_id": "str",
            "source_system_tab": "str",
            "source_screen_name": "str",
            "source_type": "str",
        },
        "songs": {
            "song_id": "str",
            "song_length": "int32",
            "genre_ids": "str",
            "artist_name": "str",
            "composer": "str",
            "lyricist": "str",
            "language": "Int16",
        },
        "members": {
            "msno": "str",
            "city": "int16",
            "bd": "int16",
            "gender": "str",
            "registered_via": "int16",
            "registration_init_time": "datetime64[ns]",
            "expiration_date": "datetime64[ns]",
        },
        "song_extra_info": {
            "song_id": "str",
            "name": "str",
            "isrc": "str",
        },
        "merged_sample": {
            "msno": "str",
            "song_id": "str",
            "source_system_tab": "str",
            "source_screen_name": "str",
            "source_type": "str",
            "target": "int8",
            "song_length": "Int32",
            "genre_ids": "str",
            "artist_name": "str",
            "composer": "str",
            "lyricist": "str",
            "language": "Int16",
            "genre_count": "Int16",
            "is_multigenre": "boolean",
            "primary_genre": "str",
            "isrc_country": "str",
            "isrc_year": "Int16",
        },
    }


def apply_corrected_dtypes(df: pd.DataFrame, table_name: str) -> pd.DataFrame:
    """Cast columns of an already loaded KKBox DataFrame to their accurate pandas dtypes.

    Handles nullable integers previously stored as floats (`Int8`, `Int16`, `Int32`),
    nullable booleans (`boolean`), and `YYYYMMDD` integer columns (`datetime64[ns]`).

    Args:
        df (pd.DataFrame): Input DataFrame for `table_name`.
        table_name (str): Table key in `get_corrected_dtypes()` (`'train'`, `'test'`, `'songs'`,
            `'members'`, `'song_extra_info'`, or `'merged_sample'`).

    Returns:
        pd.DataFrame: Copy of `df` with corrected pandas column dtypes.
    """
    spec = get_corrected_dtypes().get(table_name, {}).copy()
    out = df.copy()

    # Handle dynamic `genre_<id>` binary indicator columns if present
    for col in out.columns:
        if col.startswith("genre_") and col not in spec and col != "genre_ids":
            spec[col] = "Int8"

    for col, target_dtype in spec.items():
        if col not in out.columns:
            continue
        if target_dtype == "datetime64[ns]":
            out[col] = pd.to_datetime(out[col].astype("Int64").astype(str), format="%Y%m%d", errors="coerce")
        elif target_dtype in ("Int8", "Int16", "Int32", "Int64", "int8", "int16", "int32", "int64"):
            out[col] = pd.to_numeric(out[col], errors="coerce").round().astype(target_dtype)
        elif target_dtype == "boolean":
            out[col] = out[col].astype("boolean")
        elif target_dtype in ("str", "string"):
            if not pd.api.types.is_string_dtype(out[col]):
                out[col] = out[col].astype("string")
        else:
            out[col] = out[col].astype(target_dtype)

    return out


def load_table(
    table_name: str,
    nrows: Optional[int] = None,
    use_optimized_dtypes: bool = True,
    data_dir: Path = EXTRACTED_DIR,
) -> pd.DataFrame:
    """Load a specific KKBox CSV table with optional row limits and type optimization.

    Args:
        table_name (str): Name of the table (e.g. 'train', 'songs', 'members', 'song_extra_info', 'test').
        nrows (int, optional): Number of rows to read. None loads all rows.
        use_optimized_dtypes (bool, optional): Whether to cast columns to memory-efficient dtypes.
        data_dir (Path, optional): Directory containing extracted CSV files.

    Returns:
        pd.DataFrame: Loaded DataFrame.

    Raises:
        FileNotFoundError: If the CSV file does not exist in data_dir.
    """
    file_path = data_dir / f"{table_name}.csv"
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}. Please run src/download_data.py first.")

    dtypes_dict = get_default_dtypes()
    dtype = dtypes_dict.get(table_name, None) if use_optimized_dtypes else None

    print(f"Loading {table_name}.csv (nrows={nrows if nrows is not None else 'ALL'})...")
    df = pd.read_csv(file_path, nrows=nrows, dtype=dtype)
    print(f"Loaded {table_name}: shape={df.shape}, memory={df.memory_usage().sum() / (1024 * 1024):.2f} MB")
    return df


def parse_isrc_features(df_song_extra: pd.DataFrame) -> pd.DataFrame:
    """Extract country code and recording year from ISRC (International Standard Recording Code).

    ISRC is structured as CCOOOYYNNNNN:
      - CC: Country (2 chars)
      - OOO: Registrant (3 chars)
      - YY: Year of reference (2 digits)
      - NNNNN: Designation code (5 digits)

    Args:
        df_song_extra (pd.DataFrame): DataFrame containing 'song_id' and 'isrc'.

    Returns:
        pd.DataFrame: DataFrame with added 'isrc_country' and 'isrc_year' columns.
    """
    df = df_song_extra.copy()
    isrc_series = df["isrc"].astype(str)

    # Extract 2-letter country code
    df["isrc_country"] = isrc_series.str[:2]
    df.loc[df["isrc"].isna(), "isrc_country"] = np.nan

    # Extract 2-digit year and convert to full 4-digit year (cutoff at 2017)
    yy_str = isrc_series.str[5:7]
    valid_yy = yy_str.str.isnumeric()
    yy_numeric = pd.to_numeric(yy_str.where(valid_yy), errors="coerce")

    # If YY > 17, it's 1900s, else 2000s
    year = np.where(yy_numeric > 17, 1900 + yy_numeric, 2000 + yy_numeric)
    df["isrc_year"] = pd.Series(np.where(valid_yy, year, np.nan), index=df.index).astype("Int16")

    return df


def parse_genre_multi_labels(
    songs_df: pd.DataFrame, top_n_genres: int = 20
) -> tuple[pd.DataFrame, list[str]]:
    """Parse pipe-delimited genre IDs into multi-genre indicators for intersectional fairness analysis.

    Songs in KKBox can belong to multiple genres separated by '|' (e.g. '465|458').
    This function adds genre count, primary genre, and one-hot indicator columns for top genres.

    Args:
        songs_df (pd.DataFrame): Songs DataFrame containing 'genre_ids'.
        top_n_genres (int, optional): Number of top most frequent genres to create binary indicator columns for.

    Returns:
        tuple[pd.DataFrame, list[str]]: Tuple of (DataFrame with genre features, list of top genre column names).
    """
    df = songs_df.copy()
    # Convert genre_ids to clean string representation, handling NaNs
    genre_series = df["genre_ids"].astype(str).replace({"nan": "", "<NA>": ""}).fillna("")

    # Count number of genres associated with each song
    df["genre_count"] = genre_series.apply(
        lambda x: len(x.split("|")) if x and x != "nan" else 0
    )
    df["is_multigenre"] = df["genre_count"] > 1

    # Extract primary (first) genre
    df["primary_genre"] = genre_series.apply(
        lambda x: x.split("|")[0] if x and x != "nan" else "unknown"
    )

    # Count occurrences of individual genres across all songs
    all_genres = [g for sublist in genre_series.str.split("|") for g in sublist if g and g != "nan"]
    genre_freq = pd.Series(all_genres).value_counts()
    top_genres = genre_freq.head(top_n_genres).index.tolist()

    # Create binary indicator column for each top genre
    top_genre_cols = []
    for g in top_genres:
        col_name = f"genre_{g}"
        df[col_name] = genre_series.apply(lambda s, target=g: int(target in s.split("|") if s else False))
        top_genre_cols.append(col_name)

    return df, top_genre_cols


def load_merged_sample(
    sample_size: int = 100_000,
    random_state: int = 42,
    data_dir: Path = EXTRACTED_DIR,
) -> pd.DataFrame:
    """Load a representative random sample of training interactions merged with song and member metadata.

    Args:
        sample_size (int, optional): Number of interaction rows to sample.
        random_state (int, optional): Seed for reproducibility.
        data_dir (Path, optional): Directory containing extracted CSV files.

    Returns:
        pd.DataFrame: Merged DataFrame containing interaction, song, and user features.
    """
    # Load sample of train interactions
    train_full = load_table("train", data_dir=data_dir)
    train_sample = train_full.sample(n=min(sample_size, len(train_full)), random_state=random_state)
    del train_full

    # Load metadata tables
    songs = load_table("songs", data_dir=data_dir)
    members = load_table("members", data_dir=data_dir)
    extra = load_table("song_extra_info", data_dir=data_dir)

    extra_parsed = parse_isrc_features(extra)
    songs_parsed, _ = parse_genre_multi_labels(songs, top_n_genres=10)

    # Merge
    print("Merging training sample with metadata...")
    merged = train_sample.merge(songs_parsed, on="song_id", how="left")
    merged = merged.merge(extra_parsed[["song_id", "name", "isrc_country", "isrc_year"]], on="song_id", how="left")
    merged = merged.merge(members, on="msno", how="left")

    print(f"Sample merged dataset shape: {merged.shape}")
    return merged

