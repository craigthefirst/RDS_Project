"""
First-place solution feature pipeline and dual-model architecture (LightGBM + Embedding NN).

Adapted from lystdo's 1st-place solution for WSDM CUP 2018 Music Recommendation Challenge:
https://github.com/lystdo/Codes-for-WSDM-CUP-Music-Rec-1st-place-solution

Key architectural components implemented:
1. Metadata & Multi-genre decomposition: splits `genre_ids` into `first_genre_id`,
   `second_genre_id`, `third_genre_id`, `genre_id_cnt`, primary artist parsing, and ISRC
   country/year (`cc`, `yy`, `isrc_missing`).
2. Unsupervised log-counts & conditional user/song preference probabilities
   (`msno_artist_name_prob`, `msno_first_genre_id_prob`, `msno_language_prob`, `song_source_*_prob`).
3. Truncated SVD collaborative filtering embeddings (user-song and user-artist dot products + factors).
4. Sequential listening context (`before_` / `after_` artist & source continuity and time gaps).
5. Dual models: 1st-place LightGBM and PyTorch Embedding + DenseNet Neural Network
   (with shared genre embeddings), blended as `0.6 * LGB + 0.4 * NN`.
"""

import sys
from pathlib import Path
from typing import Any, Optional
import numpy as np
import pandas as pd
import lightgbm as lgb
from scipy import sparse
from scipy.sparse.linalg import svds
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


def _split_first_artist(name: Any) -> str:
    """Extract the primary artist name by splitting on common collaboration delimiters.

    Args:
        name (Any): Raw artist name string or missing value.

    Returns:
        str: Cleaned primary artist name.
    """
    if pd.isna(name):
        return "unknown"
    text = str(name)
    for sep in ("and", ",", " feat", "&"):
        if sep in text:
            text = text.split(sep)[0]
    return text.strip() or "unknown"


def _count_artist_collaborators(name: Any) -> int:
    """Count number of credited artists based on collaboration delimiters.

    Args:
        name (Any): Raw artist name string or missing value.

    Returns:
        int: Estimated artist count.
    """
    if pd.isna(name):
        return 0
    text = str(name)
    return text.count("and") + text.count(",") + text.count(" feat") + text.count("&") + 1


def _split_first_term(value: Any) -> str:
    """Extract the primary composer or lyricist by splitting on delimiter characters.

    Args:
        value (Any): Raw composer/lyricist string or missing value.

    Returns:
        str: Cleaned primary contributor string.
    """
    if pd.isna(value):
        return "unknown"
    text = str(value)
    for sep in ("|", "/", "\\", ";"):
        if sep in text:
            text = text.split(sep)[0]
    return text.strip() or "unknown"


def _count_delimited_terms(value: Any) -> int:
    """Count delimiter-separated contributors in composer or lyricist fields.

    Args:
        value (Any): Raw contributor string or missing value.

    Returns:
        int: Number of listed contributors (0 if missing).
    """
    if pd.isna(value):
        return 0
    text = str(value)
    return sum(text.count(sep) for sep in ("|", "/", "\\", ";")) + 1


def preprocess_first_place_song_metadata(
    songs_df: pd.DataFrame,
    song_extra_df: pd.DataFrame,
) -> pd.DataFrame:
    """Build enriched song metadata mirroring 1st-place `id_process.py` and `isrc_process.py`.

    Splits `genre_ids` into `first_genre_id`, `second_genre_id`, `third_genre_id`,
    `genre_id_cnt`, extracts artist/composer/lyricist counts and primary names,
    and parses ISRC country (`cc`) and recording year (`yy`).

    Args:
        songs_df (pd.DataFrame): Filtered `songs.csv` table.
        song_extra_df (pd.DataFrame): Filtered `song_extra_info.csv` table.

    Returns:
        pd.DataFrame: Enriched song table keyed on `song_id`.
    """
    songs = songs_df.drop_duplicates("song_id").copy()
    extra = song_extra_df.drop_duplicates("song_id")[["song_id", "isrc"]].copy()
    songs = songs.merge(extra, on="song_id", how="left")

    # Multi-genre split (up to 3 genres per song)
    genre_raw = songs["genre_ids"].astype(object).fillna("").astype(str)
    first_g, second_g, third_g, g_cnt = [], [], [], []
    for s in genre_raw:
        if not s or s in ("nan", "<NA>"):
            first_g.append("none")
            second_g.append("none")
            third_g.append("none")
            g_cnt.append(0)
        else:
            parts = [p.strip() for p in s.split("|") if p.strip()]
            first_g.append(parts[0] if len(parts) >= 1 else "none")
            second_g.append(parts[1] if len(parts) >= 2 else "none")
            third_g.append(parts[2] if len(parts) >= 3 else "none")
            g_cnt.append(len(parts))

    songs["first_genre_id"] = first_g
    songs["second_genre_id"] = second_g
    songs["third_genre_id"] = third_g
    songs["genre_id_cnt"] = np.array(g_cnt, dtype=np.int16)

    # Artist / lyricist / composer counts & primary names
    songs["artist_cnt"] = songs["artist_name"].apply(_count_artist_collaborators).astype(np.int16)
    songs["is_featured"] = (
        songs["artist_name"].astype(object).fillna("").astype(str).str.contains(" feat").astype(np.int8)
    )
    songs["artist_primary"] = songs["artist_name"].apply(_split_first_artist)
    songs["lyricist_cnt"] = songs["lyricist"].apply(_count_delimited_terms).astype(np.int16)
    songs["composer_cnt"] = songs["composer"].apply(_count_delimited_terms).astype(np.int16)
    songs["lyricist_primary"] = songs["lyricist"].apply(_split_first_term)
    songs["composer_primary"] = songs["composer"].apply(_split_first_term)
    songs["language_clean"] = songs["language"].fillna(-1).astype(str)

    # ISRC decomposition (CC = country, YY = year)
    isrc_str = songs["isrc"].astype(object).fillna("").astype(str)
    songs["isrc_missing"] = (isrc_str.str.len() < 7).astype(np.int8)
    songs["isrc_cc"] = np.where(songs["isrc_missing"] == 0, isrc_str.str.slice(0, 2), "none")
    yy_raw = pd.to_numeric(isrc_str.str.slice(5, 7), errors="coerce")
    songs["isrc_yy"] = np.where(
        yy_raw.notna(),
        np.where(yy_raw < 18, 2000 + yy_raw, 1900 + yy_raw),
        np.nan,
    ).astype(np.float32)

    return songs


def prepare_first_place_draw_tables(
    raw_train: pd.DataFrame,
    raw_val: pd.DataFrame,
    songs_enriched: pd.DataFrame,
    members_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, int]]:
    """Merge a bootstrap draw with 1st-place enriched metadata and encode categoricals consistently.

    Args:
        raw_train (pd.DataFrame): Raw training interactions for this draw.
        raw_val (pd.DataFrame): Raw validation interactions for this draw.
        songs_enriched (pd.DataFrame): Pre-parsed enriched song metadata.
        members_df (pd.DataFrame): User demographic metadata.

    Returns:
        tuple: (encoded_train, encoded_val, vocab_sizes_dict)
    """
    n_train = len(raw_train)
    combined = pd.concat([raw_train, raw_val], axis=0, ignore_index=True)

    draw_songs = set(combined["song_id"].unique())
    songs_sub = songs_enriched[songs_enriched["song_id"].isin(draw_songs)]

    combined = combined.merge(
        songs_sub[
            [
                "song_id",
                "song_length",
                "first_genre_id",
                "second_genre_id",
                "third_genre_id",
                "genre_id_cnt",
                "artist_cnt",
                "is_featured",
                "artist_primary",
                "lyricist_cnt",
                "composer_cnt",
                "lyricist_primary",
                "composer_primary",
                "language_clean",
                "isrc_missing",
                "isrc_cc",
                "isrc_yy",
            ]
        ],
        on="song_id",
        how="left",
    )
    combined = combined.merge(members_df, on="msno", how="left")

    # Clean member age and dates (unit-agnostic across pandas datetime resolutions)
    combined["bd_clean"] = combined["bd"].where((combined["bd"] > 0) & (combined["bd"] < 75), np.nan).astype(np.float32)
    reg_dt = pd.to_datetime(combined["registration_init_time"].astype(str), format="%Y%m%d", errors="coerce")
    exp_dt = pd.to_datetime(combined["expiration_date"].astype(str), format="%Y%m%d", errors="coerce")
    epoch = pd.Timestamp("1970-01-01")
    combined["reg_ts"] = ((reg_dt - epoch) / pd.Timedelta(days=1)).astype(np.float32)
    combined["exp_ts"] = ((exp_dt - epoch) / pd.Timedelta(days=1)).astype(np.float32)
    combined["member_duration"] = ((exp_dt - reg_dt) / pd.Timedelta(days=1)).astype(np.float32)

    # Encode shared genre vocabulary across first, second, third genre slots (index 0 = 'none'/missing)
    genre_vocab = pd.unique(
        pd.concat(
            [
                combined["first_genre_id"].astype(object).fillna("none").astype(str),
                combined["second_genre_id"].astype(object).fillna("none").astype(str),
                combined["third_genre_id"].astype(object).fillna("none").astype(str),
            ]
        )
    )
    genre_map = {val: idx for idx, val in enumerate(sorted(set(genre_vocab) - {"none"}), start=1)}
    genre_map["none"] = 0
    for gcol in ("first_genre_id", "second_genre_id", "third_genre_id"):
        combined[gcol] = (
            combined[gcol].astype(object).fillna("none").astype(str).map(genre_map).fillna(0).astype(np.int32)
        )

    vocab_sizes: dict[str, int] = {"genre": len(genre_map)}

    # Encode standard categorical features consistently across train and val
    cat_cols = [
        "msno",
        "song_id",
        "source_system_tab",
        "source_screen_name",
        "source_type",
        "city",
        "gender",
        "registered_via",
        "artist_primary",
        "composer_primary",
        "lyricist_primary",
        "language_clean",
        "isrc_cc",
    ]
    for col in cat_cols:
        vals = combined[col].astype(object).fillna("unknown").astype(str)
        le = LabelEncoder()
        combined[col] = le.fit_transform(vals).astype(np.int32)
        vocab_sizes[col] = len(le.classes_)

    # Numeric count/flag fallbacks (keep continuous attributes like song_length as NaN for GBDT)
    if "song_length" in combined.columns:
        combined["song_length"] = combined["song_length"].astype(np.float32)
    for ncol in ("genre_id_cnt", "artist_cnt", "is_featured", "lyricist_cnt", "composer_cnt", "isrc_missing"):
        combined[ncol] = combined[ncol].fillna(0).astype(np.float32)

    df_train = combined.iloc[:n_train].copy().reset_index(drop=True)
    df_val = combined.iloc[n_train:].copy().reset_index(drop=True)
    return df_train, df_val, vocab_sizes


def _compute_svd_features(
    df_current: pd.DataFrame,
    df_history: pd.DataFrame,
    n_users: int,
    n_songs: int,
    n_artists: int,
    k_song: int = 16,
    k_artist: int = 8,
) -> pd.DataFrame:
    """Compute truncated SVD collaborative embeddings and dot products from `df_history`.

    Adapted from `svd_process.py` in the 1st-place solution.

    Args:
        df_current (pd.DataFrame): Interactions to featurize.
        df_history (pd.DataFrame): Historical interactions used to fit SVD factors.
        n_users (int): Vocabulary size for `msno`.
        n_songs (int): Vocabulary size for `song_id`.
        n_artists (int): Vocabulary size for `artist_primary`.
        k_song (int, optional): Number of user-song SVD components. Defaults to 16.
        k_artist (int, optional): Number of user-artist SVD components. Defaults to 8.

    Returns:
        pd.DataFrame: SVD dot products and top latent components aligned with `df_current.index`.
    """
    out = pd.DataFrame(index=df_current.index)
    curr_u = df_current["msno"].values
    curr_s = df_current["song_id"].values
    curr_a = df_current["artist_primary"].values

    # User-Song binary interaction matrix
    hist_u = df_history["msno"].values
    hist_s = df_history["song_id"].values
    rating_song = sparse.coo_matrix(
        (np.ones(len(df_history), dtype=np.float32), (hist_u, hist_s)),
        shape=(n_users, n_songs),
    ).tocsr()
    rating_song.data = np.ones_like(rating_song.data)

    k_s = min(k_song, min(rating_song.shape) - 2)
    n_comp_keep = 4
    if k_s >= 2:
        u_s, s_s, vt_s = svds(rating_song, k=k_s)
        u_s = u_s[:, ::-1]
        s_s = s_s[::-1]
        vt_s = vt_s[::-1, :].T  # shape (n_songs, k_s)
        out["song_embeddings_dot"] = np.sum(u_s[curr_u] * s_s * vt_s[curr_s], axis=1).astype(np.float32)
        for j in range(min(n_comp_keep, k_s)):
            out[f"member_component_{j}"] = u_s[curr_u, j].astype(np.float32)
            out[f"song_component_{j}"] = vt_s[curr_s, j].astype(np.float32)
    else:
        out["song_embeddings_dot"] = np.float32(0.0)
        for j in range(n_comp_keep):
            out[f"member_component_{j}"] = np.float32(0.0)
            out[f"song_component_{j}"] = np.float32(0.0)

    # User-Artist log-weighted interaction matrix
    hist_a = df_history["artist_primary"].values
    rating_art = sparse.coo_matrix(
        (np.ones(len(df_history), dtype=np.float32), (hist_u, hist_a)),
        shape=(n_users, n_artists),
    ).tocsr()
    rating_art.data = np.log1p(rating_art.data) * 0.3 + 1.0

    k_a = min(k_artist, min(rating_art.shape) - 2)
    if k_a >= 2:
        u_a, s_a, vt_a = svds(rating_art, k=k_a)
        u_a = u_a[:, ::-1]
        s_a = s_a[::-1]
        vt_a = vt_a[::-1, :].T
        out["artist_embeddings_dot"] = np.sum(u_a[curr_u] * s_a * vt_a[curr_a], axis=1).astype(np.float32)
        for j in range(min(n_comp_keep, k_a)):
            out[f"member_artist_component_{j}"] = u_a[curr_u, j].astype(np.float32)
            out[f"artist_component_{j}"] = vt_a[curr_a, j].astype(np.float32)
    else:
        out["artist_embeddings_dot"] = np.float32(0.0)
        for j in range(n_comp_keep):
            out[f"member_artist_component_{j}"] = np.float32(0.0)
            out[f"artist_component_{j}"] = np.float32(0.0)

    return out


def _compute_conditional_prob(
    df_history: pd.DataFrame,
    df_current: pd.DataFrame,
    entity_col: str,
    attr_col: str,
) -> np.ndarray:
    """Compute P(attr_col | entity_col) from `df_history` for rows in `df_current`.

    Adapted from `cnt_log_process.py` and `experiments.py` in the 1st-place solution.

    Args:
        df_history (pd.DataFrame): Historical interaction split.
        df_current (pd.DataFrame): Target split to compute probabilities for.
        entity_col (str): Conditioning entity column (e.g., `msno` or `song_id`).
        attr_col (str): Attribute column (e.g., `artist_primary`, `first_genre_id`, `source_type`).

    Returns:
        np.ndarray: Conditional probability array aligned with `df_current`.
    """
    entity_totals = df_history[entity_col].value_counts()
    stride = int(max(df_history[attr_col].max(), df_current[attr_col].max(), 0)) + 2
    hist_keys = df_history[entity_col].to_numpy(dtype=np.int64) * stride + df_history[attr_col].to_numpy(dtype=np.int64)
    curr_keys = df_current[entity_col].to_numpy(dtype=np.int64) * stride + df_current[attr_col].to_numpy(dtype=np.int64)

    pair_counts = pd.Series(hist_keys).value_counts()
    pair_vals = pd.Series(curr_keys).map(pair_counts).fillna(0).to_numpy(dtype=np.float32)
    tot_vals = df_current[entity_col].map(entity_totals).fillna(1).to_numpy(dtype=np.float32)
    return (pair_vals / tot_vals).astype(np.float32)


def _compute_sequential_context(df_current: pd.DataFrame) -> pd.DataFrame:
    """Compute intra-session previous/next song continuity and timestamp statistics.

    Adapted from `before_after_process.py` and `timestamp_process.py`.

    Args:
        df_current (pd.DataFrame): Chronologically ordered interaction dataframe.

    Returns:
        pd.DataFrame: Sequential context features aligned with `df_current.index`.
    """
    out = pd.DataFrame(index=df_current.index)
    df_sorted = df_current.sort_values(["msno", "time"])

    prev_artist = df_sorted.groupby("msno")["artist_primary"].shift(1)
    next_artist = df_sorted.groupby("msno")["artist_primary"].shift(-1)
    prev_type = df_sorted.groupby("msno")["source_type"].shift(1)
    next_type = df_sorted.groupby("msno")["source_type"].shift(-1)
    prev_time = df_sorted.groupby("msno")["time"].shift(1)
    next_time = df_sorted.groupby("msno")["time"].shift(-1)

    seq_feats = pd.DataFrame(index=df_sorted.index)
    seq_feats["before_artist_same"] = (df_sorted["artist_primary"] == prev_artist).astype(np.float32)
    seq_feats["after_artist_same"] = (df_sorted["artist_primary"] == next_artist).astype(np.float32)
    seq_feats["before_type_same"] = (df_sorted["source_type"] == prev_type).astype(np.float32)
    seq_feats["after_type_same"] = (df_sorted["source_type"] == next_type).astype(np.float32)
    seq_feats["before_time_diff"] = np.log1p(
        np.maximum(0.0, (df_sorted["time"] - prev_time).fillna(0.0)) * 1e4
    ).astype(np.float32)
    seq_feats["after_time_diff"] = np.log1p(
        np.maximum(0.0, (next_time - df_sorted["time"]).fillna(0.0)) * 1e4
    ).astype(np.float32)
    seq_feats["msno_till_now_cnt"] = np.log1p(df_sorted.groupby("msno").cumcount()).astype(np.float32)
    seq_feats["song_till_now_cnt"] = np.log1p(df_current.groupby("song_id").cumcount().reindex(df_sorted.index)).astype(
        np.float32
    )

    out = seq_feats.reindex(df_current.index)
    return out


def extract_first_place_features(
    df_current: pd.DataFrame,
    df_history: pd.DataFrame,
    vocab_sizes: dict[str, int],
) -> pd.DataFrame:
    """Extract the 1st-place feature matrix for `df_current` using `df_history` statistics.

    Args:
        df_current (pd.DataFrame): Interactions to featurize.
        df_history (pd.DataFrame): Historical split used for counts, probabilities, and SVD.
        vocab_sizes (dict[str, int]): LabelEncoder vocabulary sizes for SVD dimensions.

    Returns:
        pd.DataFrame: Feature matrix ready for LightGBM and Embedding NN.
    """
    X = pd.DataFrame(index=df_current.index)

    # 1. Categorical IDs & multi-genre fields
    direct_cols = [
        "msno",
        "song_id",
        "source_system_tab",
        "source_screen_name",
        "source_type",
        "city",
        "gender",
        "registered_via",
        "first_genre_id",
        "second_genre_id",
        "third_genre_id",
        "genre_id_cnt",
        "artist_primary",
        "artist_cnt",
        "is_featured",
        "composer_primary",
        "composer_cnt",
        "lyricist_primary",
        "lyricist_cnt",
        "language_clean",
        "isrc_cc",
        "isrc_missing",
        "isrc_yy",
        "bd_clean",
        "song_length",
        "member_duration",
        "time",
    ]
    for col in direct_cols:
        if col in df_current.columns:
            X[col] = df_current[col].values

    # 2. Log-counts from df_history (`cnt_log_process.py` & `isrc_process.py`)
    count_cols = [
        ("msno", "msno_rec_cnt"),
        ("song_id", "song_rec_cnt"),
        ("artist_primary", "artist_rec_cnt"),
        ("first_genre_id", "genre_rec_cnt"),
        ("composer_primary", "composer_rec_cnt"),
        ("lyricist_primary", "lyricist_rec_cnt"),
        ("isrc_cc", "cc_rec_cnt"),
        ("isrc_yy", "yy_rec_cnt"),
    ]
    for src_col, feat_name in count_cols:
        cnt_map = df_history[src_col].value_counts()
        X[feat_name] = np.log1p(df_current[src_col].map(cnt_map).fillna(0)).astype(np.float32)

    # Distinct artists listened to by user + user mean song length
    artist_diversity = df_history.groupby("msno")["artist_primary"].nunique()
    X["artist_msno_cnt"] = np.log1p(df_current["msno"].map(artist_diversity).fillna(0)).astype(np.float32)

    user_len_mean = df_history.groupby("msno")["song_length"].mean()
    X["msno_song_length_mean"] = df_current["msno"].map(user_len_mean).astype(np.float32)

    # Timestamp mean/std per user (preserve NaN for unseen/single-play users)
    msno_t_mean = df_history.groupby("msno")["time"].mean()
    msno_t_std = df_history.groupby("msno")["time"].std()
    X["msno_timestamp_mean"] = df_current["msno"].map(msno_t_mean).astype(np.float32)
    X["msno_timestamp_std"] = df_current["msno"].map(msno_t_std).astype(np.float32)

    # 3. Conditional preference probabilities (`experiments.py` & `cnt_log_process.py`)
    for attr in (
        "artist_primary",
        "first_genre_id",
        "language_clean",
        "source_system_tab",
        "source_screen_name",
        "source_type",
    ):
        X[f"msno_{attr}_prob"] = _compute_conditional_prob(df_history, df_current, "msno", attr)

    for attr in ("source_system_tab", "source_screen_name", "source_type"):
        X[f"song_{attr}_prob"] = _compute_conditional_prob(df_history, df_current, "song_id", attr)

    # 4. SVD collaborative filtering factors & dot products (`svd_process.py`)
    svd_df = _compute_svd_features(
        df_current,
        df_history,
        n_users=vocab_sizes["msno"],
        n_songs=vocab_sizes["song_id"],
        n_artists=vocab_sizes["artist_primary"],
    )
    X = pd.concat([X, svd_df], axis=1)

    # 5. Sequential context (`before_after_process.py`)
    seq_df = _compute_sequential_context(df_current)
    X = pd.concat([X, seq_df], axis=1)

    return X


def extract_oof_first_place_features(
    df_train: pd.DataFrame,
    vocab_sizes: dict[str, int],
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute out-of-fold 1st-place features for `df_train` so train matches validation sparsity.

    Args:
        df_train (pd.DataFrame): Training interactions for a draw.
        vocab_sizes (dict[str, int]): LabelEncoder vocabulary sizes.
        n_splits (int, optional): Number of OOF folds. Defaults to 5.
        random_state (int, optional): Random seed for fold splitting. Defaults to 42.

    Returns:
        pd.DataFrame: Out-of-fold 1st-place feature matrix aligned with `df_train.index`.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    parts = []
    for hist_idx, curr_idx in skf.split(df_train, df_train["target"]):
        part = extract_first_place_features(
            df_train.iloc[curr_idx],
            df_train.iloc[hist_idx],
            vocab_sizes=vocab_sizes,
        )
        parts.append(part)
    return pd.concat(parts, axis=0).reindex(df_train.index)


LGBM_CAT_FEATURES = [
    "msno",
    "song_id",
    "source_system_tab",
    "source_screen_name",
    "source_type",
    "city",
    "gender",
    "registered_via",
    "first_genre_id",
    "second_genre_id",
    "third_genre_id",
    "artist_primary",
    "composer_primary",
    "lyricist_primary",
    "language_clean",
    "isrc_cc",
]


def train_first_place_lgbm(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    sample_weight: Optional[np.ndarray] = None,
    random_state: int = 42,
) -> lgb.LGBMClassifier:
    """Train the 1st-place LightGBM classifier with hyperparameters adapted from `lgb_record.csv`.

    Args:
        X_train (pd.DataFrame): Training feature matrix.
        y_train (pd.Series): Binary target labels.
        sample_weight (np.ndarray, optional): User-cluster bootstrap weights.
        random_state (int, optional): Random seed. Defaults to 42.

    Returns:
        lgb.LGBMClassifier: Trained LightGBM model.
    """
    X_fit = X_train.copy()
    for col in LGBM_CAT_FEATURES:
        if col in X_fit.columns:
            X_fit[col] = X_fit[col].astype("category")

    model = lgb.LGBMClassifier(
        boosting_type="gbdt",
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=63,
        max_depth=10,
        min_child_samples=30,
        colsample_bytree=0.6866,
        subsample=0.9054,
        subsample_freq=1,
        reg_alpha=1.0,
        reg_lambda=10.0,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_fit, y_train, sample_weight=sample_weight)
    return model


def predict_first_place_lgbm(model: lgb.LGBMClassifier, X: pd.DataFrame) -> np.ndarray:
    """Generate repeat-listening probabilities from a trained 1st-place LightGBM model.

    Args:
        model (lgb.LGBMClassifier): Trained LightGBM classifier.
        X (pd.DataFrame): Feature matrix.

    Returns:
        np.ndarray: Predicted probabilities for `target == 1`.
    """
    X_pred = X.copy()
    for col in LGBM_CAT_FEATURES:
        if col in X_pred.columns:
            X_pred[col] = X_pred[col].astype("category")
    return model.predict_proba(X_pred)[:, 1]


class FirstPlaceEmbeddingNet(nn.Module):
    """PyTorch implementation of the 1st-place Embedding + DenseNet NN (`nn_training.py`).

    Uses shared genre embeddings for `first_genre_id`, `second_genre_id`, and `third_genre_id`,
    user/song/context representation towers, an explicit user-song dot-product cross term,
    and DenseNet-style skip concatenations before binary sigmoid prediction.
    """

    def __init__(
        self,
        cat_vocab_sizes: list[int],
        genre_vocab_size: int,
        num_cont_features: int,
        k_main: int = 32,
        k_emb: int = 8,
    ) -> None:
        """Initialize embedding layers, projection towers, and DenseNet prediction head.

        Args:
            cat_vocab_sizes (list[int]): Vocabulary sizes for non-genre categorical inputs.
            genre_vocab_size (int): Shared vocabulary size across all three genre slots.
            num_cont_features (int): Number of standardized continuous context features.
            k_main (int, optional): Latent width of user/song/context towers. Defaults to 32.
            k_emb (int, optional): Entity embedding dimension for side attributes. Defaults to 8.
        """
        super().__init__()
        self.cat_embeddings = nn.ModuleList(
            [
                nn.Embedding(v_size, k_main if i == 0 else k_emb)
                for i, v_size in enumerate(cat_vocab_sizes)
            ]
        )
        self.genre_embedding = nn.Embedding(genre_vocab_size, k_emb, padding_idx=0)

        # Indices in cat_vocab_sizes:
        # 0: msno, 1: city, 2: gender, 3: registered_via
        # 4: song_id, 5: artist_primary, 6: language_clean, 7: isrc_cc
        # 8: source_system_tab, 9: source_screen_name, 10: source_type
        usr_in_dim = k_emb * 3  # city, gender, registered_via
        song_in_dim = k_emb * 7  # song_id, artist, language, isrc_cc + 3 genre embeddings
        ctx_in_dim = k_emb * 3 + num_cont_features

        self.usr_tower = nn.Sequential(
            nn.Linear(usr_in_dim, k_main * 2),
            nn.BatchNorm1d(k_main * 2),
            nn.ELU(),
            nn.Dropout(0.2),
            nn.Linear(k_main * 2, k_main),
        )
        self.song_tower = nn.Sequential(
            nn.Linear(song_in_dim, k_main * 2),
            nn.BatchNorm1d(k_main * 2),
            nn.ELU(),
            nn.Dropout(0.2),
            nn.Linear(k_main * 2, k_main),
        )
        self.ctx_tower = nn.Sequential(
            nn.Linear(ctx_in_dim, k_main),
            nn.BatchNorm1d(k_main),
            nn.ELU(),
            nn.Dropout(0.2),
        )

        # DenseNet skip-concatenated prediction head (`preds0`, `preds1`, `preds2`)
        joint_dim = k_main * 3 + 1
        self.dense0 = nn.Sequential(nn.Linear(joint_dim, k_main), nn.BatchNorm1d(k_main), nn.ELU(), nn.Dropout(0.2))
        self.dense1 = nn.Sequential(
            nn.Linear(joint_dim + k_main, k_main), nn.BatchNorm1d(k_main), nn.ELU(), nn.Dropout(0.2)
        )
        self.dense2 = nn.Sequential(
            nn.Linear(joint_dim + k_main * 2, k_main), nn.BatchNorm1d(k_main), nn.ELU(), nn.Dropout(0.2)
        )
        self.out_proj = nn.Sequential(nn.Dropout(0.5), nn.Linear(joint_dim + k_main * 3, 1))

    def forward(
        self,
        cat_inputs: torch.Tensor,
        genre_inputs: torch.Tensor,
        cont_inputs: torch.Tensor,
    ) -> torch.Tensor:
        """Run forward pass and return raw logits.

        Args:
            cat_inputs (torch.Tensor): Integer tensor of shape `(batch, 11)`.
            genre_inputs (torch.Tensor): Integer tensor of shape `(batch, 3)` for 3 genre slots.
            cont_inputs (torch.Tensor): Float tensor of standardized continuous features.

        Returns:
            torch.Tensor: Logits of shape `(batch,)`.
        """
        embs = [emb(cat_inputs[:, i]) for i, emb in enumerate(self.cat_embeddings)]
        g_embs = [self.genre_embedding(genre_inputs[:, i]) for i in range(3)]

        usr_vec = self.usr_tower(torch.cat(embs[1:4], dim=1)) + embs[0]
        song_vec = self.song_tower(torch.cat(embs[4:8] + g_embs, dim=1))
        ctx_vec = self.ctx_tower(torch.cat(embs[8:11] + [cont_inputs], dim=1))

        cross_dot = (usr_vec * song_vec).sum(dim=1, keepdim=True)
        joint = torch.cat([usr_vec, song_vec, ctx_vec, cross_dot], dim=1)

        p0 = self.dense0(joint)
        p1 = self.dense1(torch.cat([joint, p0], dim=1))
        p2 = self.dense2(torch.cat([joint, p0, p1], dim=1))
        aggr = torch.cat([joint, p0, p1, p2], dim=1)
        return self.out_proj(aggr).squeeze(1)


NN_CAT_COLS = [
    "msno",
    "city",
    "gender",
    "registered_via",
    "song_id",
    "artist_primary",
    "language_clean",
    "isrc_cc",
    "source_system_tab",
    "source_screen_name",
    "source_type",
]
NN_GENRE_COLS = ["first_genre_id", "second_genre_id", "third_genre_id"]


NULLABLE_NN_CONT_COLS = [
    "isrc_yy",
    "bd_clean",
    "song_length",
    "member_duration",
    "msno_song_length_mean",
    "msno_timestamp_mean",
    "msno_timestamp_std",
]


def _prepare_nn_tensors(
    X: pd.DataFrame,
    scaler: Optional[StandardScaler] = None,
    fit_scaler: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, StandardScaler, list[str]]:
    """Split feature matrix into categorical, multi-genre, and sentinel-encoded continuous tensors.

    Avoids mean/median imputation: scales valid entries via StandardScaler (ignoring NaNs),
    replaces missing entries with sentinel 0.0 post-scaling, and appends binary missingness
    sentinel indicator flags for all nullable continuous features.

    Args:
        X (pd.DataFrame): Feature matrix produced by `extract_first_place_features`.
        scaler (StandardScaler, optional): Fitted scaler for continuous columns.
        fit_scaler (bool, optional): Whether to fit a new StandardScaler. Defaults to False.

    Returns:
        tuple: (cat_tensor, genre_tensor, cont_tensor, scaler, cont_cols)
    """
    exclude = set(NN_CAT_COLS) | set(NN_GENRE_COLS) | {"composer_primary", "lyricist_primary"}
    cont_cols = [c for c in X.columns if c not in exclude]

    cont_raw = X[cont_cols].to_numpy(dtype=np.float32)
    # Explicit binary sentinel flags for nullable continuous columns (1.0 = missing, 0.0 = present)
    missing_flags = np.column_stack(
        [
            np.isnan(X[c].to_numpy(dtype=np.float32)) if c in X.columns else np.ones(len(X), dtype=np.float32)
            for c in NULLABLE_NN_CONT_COLS
        ]
    ).astype(np.float32)

    if fit_scaler or scaler is None:
        scaler = StandardScaler()
        cont_scaled = scaler.fit_transform(cont_raw).astype(np.float32)
    else:
        cont_scaled = scaler.transform(cont_raw).astype(np.float32)

    # Sentinel value 0.0 for NaN/unscalable slots paired with binary missingness flags above
    cont_scaled = np.nan_to_num(cont_scaled, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    cont_combined = np.hstack([cont_scaled, missing_flags]).astype(np.float32)

    cat_arr = X[NN_CAT_COLS].fillna(0).to_numpy(dtype=np.int64)
    genre_arr = X[NN_GENRE_COLS].fillna(0).to_numpy(dtype=np.int64)

    return (
        torch.from_numpy(cat_arr),
        torch.from_numpy(genre_arr),
        torch.from_numpy(cont_combined),
        scaler,
        cont_cols,
    )


def train_and_predict_first_place_nn(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    vocab_sizes: dict[str, int],
    sample_weight: Optional[np.ndarray] = None,
    epochs: int = 12,
    batch_size: int = 512,
    lr: float = 1.5e-3,
    random_state: int = 42,
    return_model: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, Any]]:
    """Train the PyTorch 1st-place embedding neural network and return validation probabilities.

    Args:
        X_train (pd.DataFrame): Training feature matrix.
        y_train (pd.Series): Training binary target labels.
        X_val (pd.DataFrame): Validation feature matrix.
        vocab_sizes (dict[str, int]): Vocabulary sizes per categorical column.
        sample_weight (np.ndarray, optional): Cluster bootstrap sample weights.
        epochs (int, optional): Number of RMSprop training epochs. Defaults to 12.
        batch_size (int, optional): Mini-batch size. Defaults to 512.
        lr (float, optional): Learning rate. Defaults to 1.5e-3.
        random_state (int, optional): Random seed. Defaults to 42.
        return_model (bool, optional): If True, also return a checkpoint dict containing
            `model_state`, `scaler`, `vocab_sizes`, `num_cont_features`, and `cont_cols`.
            Defaults to False.

    Returns:
        np.ndarray | tuple[np.ndarray, dict[str, Any]]: Predicted probabilities on `X_val`,
            or `(probs, checkpoint_dict)` when `return_model=True`.
    """
    torch.manual_seed(random_state)
    cat_tr, gen_tr, cont_tr, scaler, cont_cols = _prepare_nn_tensors(X_train, fit_scaler=True)
    cat_va, gen_va, cont_va, _, _ = _prepare_nn_tensors(
        X_val, scaler=scaler, fit_scaler=False
    )

    y_tr_tensor = torch.from_numpy(y_train.to_numpy(dtype=np.float32))
    w_arr = sample_weight if sample_weight is not None else np.ones(len(X_train), dtype=np.float32)
    w_tr_tensor = torch.from_numpy(w_arr.astype(np.float32))

    cat_vocab_sizes = [vocab_sizes[c] for c in NN_CAT_COLS]
    model = FirstPlaceEmbeddingNet(
        cat_vocab_sizes=cat_vocab_sizes,
        genre_vocab_size=vocab_sizes["genre"],
        num_cont_features=cont_tr.shape[1],
    )

    dataset = TensorDataset(cat_tr, gen_tr, cont_tr, y_tr_tensor, w_tr_tensor)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)

    optimizer = torch.optim.RMSprop(model.parameters(), lr=lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss(reduction="none")

    model.train()
    for _ in range(epochs):
        for b_cat, b_gen, b_cont, b_y, b_w in loader:
            if len(b_y) < 2:
                continue  # BatchNorm1d requires batch size >= 2
            optimizer.zero_grad()
            logits = model(b_cat, b_gen, b_cont)
            loss = (criterion(logits, b_y) * b_w).mean()
            loss.backward()
            optimizer.step()
        scheduler.step()

    model.eval()
    with torch.no_grad():
        val_logits = model(cat_va, gen_va, cont_va)
        probs = torch.sigmoid(val_logits).cpu().numpy()

    if return_model:
        checkpoint = {
            "model_state": model.state_dict(),
            "scaler": scaler,
            "vocab_sizes": vocab_sizes,
            "num_cont_features": int(cont_tr.shape[1]),
            "cont_cols": cont_cols,
        }
        return probs, checkpoint
    return probs
