"""
Third-place solution model and feature extraction pipeline adapted from Vasiliy Rubtsov's WSDM KKBox solution.

Original solution: https://github.com/VasiliyRubtsov/wsdm_music_recommendations
This module adapts the core feature engineering, group target encodings, frequency counts,
and gradient boosting architecture for memory-efficient and bootstrap-based fairness auditing.
"""

import sys
from pathlib import Path
from typing import Any, Optional
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

# Ensure repository root is on sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.data_loader import EXTRACTED_DIR, load_table


def prepare_labeled_interactions(
    train_df: pd.DataFrame,
    songs_df: pd.DataFrame,
    members_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge interactions with song and user metadata and apply label encoding.

    Args:
        train_df (pd.DataFrame): Interaction records with 'msno', 'song_id', 'target', etc.
        songs_df (pd.DataFrame): Songs catalog with 'genre_ids', 'artist_name', 'language', etc.
        members_df (pd.DataFrame): User demographics with 'city', 'bd', 'gender', etc.

    Returns:
        pd.DataFrame: Merged and encoded DataFrame ready for feature engineering.
    """
    df = train_df.copy()
    df = df.merge(songs_df, on="song_id", how="left")
    df = df.merge(members_df, on="msno", how="left")

    # Add normalized index time feature as done in 3rd place pipeline
    if "time" not in df.columns:
        df["time"] = np.arange(len(df)) / float(len(df))

    # Categorical string columns to label encode
    cat_cols = [
        "msno",
        "song_id",
        "source_screen_name",
        "source_system_tab",
        "source_type",
        "genre_ids",
        "artist_name",
        "composer",
        "lyricist",
        "gender",
    ]

    for col in cat_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].astype(str).fillna("nan"))

    # Discrete numeric codes
    num_cat_cols = ["language", "city", "registered_via"]
    for col in num_cat_cols:
        if col in df.columns:
            le = LabelEncoder()
            df[col] = le.fit_transform(df[col].fillna(-2).astype(str))

    return df


def extract_group_target_mean(
    df_history: pd.DataFrame,
    df_current: pd.DataFrame,
    group_cols: list[str],
) -> pd.Series:
    """Compute target encoding (mean repeat rate) for specific column groups.

    Adapted from 3rd place `mean(df_history, df, cols)`.

    Args:
        df_history (pd.DataFrame): Historical interaction data with known 'target'.
        df_current (pd.DataFrame): Current evaluation dataset.
        group_cols (list[str]): List of column names forming the group (e.g. ['msno', 'genre_ids']).

    Returns:
        pd.Series: Target encoded series aligned with df_current index.
    """
    # Create combined key
    if len(group_cols) == 1:
        hist_key = df_history[group_cols[0]]
        curr_key = df_current[group_cols[0]]
    else:
        hist_key = df_history[group_cols].astype(str).agg("_".join, axis=1)
        curr_key = df_current[group_cols].astype(str).agg("_".join, axis=1)

    mean_map = df_history.groupby(hist_key)["target"].mean()
    return curr_key.map(mean_map).fillna(df_history["target"].mean()).astype(np.float32)


def extract_group_frequency_count(
    df_history: pd.DataFrame,
    df_current: pd.DataFrame,
    group_cols: list[str],
) -> pd.Series:
    """Compute historical frequency count of interaction groups.

    Adapted from 3rd place `count(df_history, df, cols)`.

    Args:
        df_history (pd.DataFrame): Historical interactions.
        df_current (pd.DataFrame): Current evaluation dataset.
        group_cols (list[str]): Grouping columns.

    Returns:
        pd.Series: Frequency count series aligned with df_current.
    """
    if len(group_cols) == 1:
        hist_key = df_history[group_cols[0]]
        curr_key = df_current[group_cols[0]]
    else:
        hist_key = df_history[group_cols].astype(str).agg("_".join, axis=1)
        curr_key = df_current[group_cols].astype(str).agg("_".join, axis=1)

    count_map = hist_key.value_counts()
    return curr_key.map(count_map).fillna(0).astype(np.float32)


def extract_third_place_features(
    df_current: pd.DataFrame,
    df_history: pd.DataFrame,
) -> pd.DataFrame:
    """Extract key interaction and aggregate features inspired by the 3rd place solution.

    Computes:
    - Target encodings for high-signal groups (user, song, user x genre, user x artist, user x source).
    - Frequency counts (song popularity, artist popularity, user activity).
    - Base numeric attributes (song_length, age bd, time).

    Args:
        df_current (pd.DataFrame): Target split for feature matrix creation.
        df_history (pd.DataFrame): Historical split used to compute target statistics.

    Returns:
        pd.DataFrame: Feature matrix X.
    """
    X = pd.DataFrame(index=df_current.index)

    # Key interaction combinations identified in 3rd place solution
    target_groups = [
        ["msno"],
        ["song_id"],
        ["genre_ids"],
        ["artist_name"],
        ["language"],
        ["source_type"],
        ["msno", "genre_ids"],
        ["msno", "artist_name"],
        ["msno", "source_type"],
        ["msno", "language"],
    ]

    for grp in target_groups:
        col_name = "mean_" + "_".join(grp)
        X[col_name] = extract_group_target_mean(df_history, df_current, grp)

    count_groups = [
        ["msno"],
        ["song_id"],
        ["artist_name"],
        ["genre_ids"],
    ]

    for grp in count_groups:
        col_name = "count_" + "_".join(grp)
        X[col_name] = extract_group_frequency_count(df_history, df_current, grp)

    # Base features
    if "song_length" in df_current.columns:
        X["song_length"] = df_current["song_length"].fillna(0).astype(np.float32)
    if "bd" in df_current.columns:
        X["bd"] = df_current["bd"].clip(0, 100).fillna(0).astype(np.float32)
    if "time" in df_current.columns:
        X["time"] = df_current["time"].astype(np.float32)

    return X


def extract_oof_third_place_features(
    df_train: pd.DataFrame,
    n_splits: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute out-of-fold 3rd-place features for a training dataframe without target leakage.

    Args:
        df_train (pd.DataFrame): Training interactions containing 'target' and group columns.
        n_splits (int, optional): Number of cross-validation folds for out-of-fold encoding.
        random_state (int, optional): Random seed for fold splitting.

    Returns:
        pd.DataFrame: Out-of-fold feature matrix aligned with df_train.index.
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    oof_parts = []

    for hist_idx, curr_idx in skf.split(df_train, df_train["target"]):
        part = extract_third_place_features(
            df_train.iloc[curr_idx],
            df_train.iloc[hist_idx],
        )
        oof_parts.append(part)

    return pd.concat(oof_parts, axis=0).reindex(df_train.index)


def train_gradient_booster(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: Optional[pd.DataFrame] = None,
    y_val: Optional[pd.Series] = None,
    n_estimators: int = 150,
    learning_rate: float = 0.05,
    max_depth: int = 6,
    num_leaves: int = 63,
    random_state: int = 42,
    sample_weight: Optional[np.ndarray] = None,
) -> lgb.LGBMClassifier:
    """Train a gradient boosted decision tree classifier mimicking the 3rd place predictor.

    Args:
        X_train (pd.DataFrame): Training feature matrix.
        y_train (pd.Series): Binary target labels.
        X_val (pd.DataFrame, optional): Validation feature matrix.
        y_val (pd.Series, optional): Validation target labels.
        n_estimators (int, optional): Number of boosting rounds. Defaults to 150.
        learning_rate (float, optional): Learning rate. Defaults to 0.05.
        max_depth (int, optional): Maximum tree depth. Defaults to 6.
        num_leaves (int, optional): Maximum tree leaves. Defaults to 63.
        random_state (int, optional): Seed for reproducibility. Defaults to 42.
        sample_weight (np.ndarray, optional): Optional sample weights for cluster bootstrap draws.

    Returns:
        lgb.LGBMClassifier: Trained model.
    """
    model = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        num_leaves=num_leaves,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_train, y_train, sample_weight=sample_weight)
    return model

