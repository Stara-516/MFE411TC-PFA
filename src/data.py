"""Data loading and preprocessing utilities.

The dataset contains one binary defect indicator (Y) and 23 process
variables from the cutting/grinding stage (pressures, speeds, grinding
disc usage counters, ...). This module is responsible for reading the
raw file, basic quality checks and the train/test split.
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from . import config


def load_data(path=None):
    """Read the CSV file and perform basic cleaning.

    Steps:
    1. Strip whitespace from column names (export artefacts).
    2. Drop rows with missing values (report how many were removed).

    Returns a cleaned DataFrame.
    """
    path = path or config.DATA_PATH
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()

    n_before = len(df)
    df = df.dropna().reset_index(drop=True)
    n_dropped = n_before - len(df)

    print(f"Loaded {len(df)} rows x {df.shape[1]} columns from {path.name}")
    print(f"Rows removed due to missing values: {n_dropped}")
    print(f"Duplicated rows kept as valid repeated measurements: "
          f"{int(df.duplicated().sum())}")

    return df


def split_features_target(df):
    """Separate the outcome column Y from the process variables X."""
    if config.TARGET not in df.columns:
        raise ValueError(f"Target column '{config.TARGET}' not found.")
    X = df.drop(columns=[config.TARGET])
    y = df[config.TARGET].astype(int)
    return X, y


def make_train_test_split(X, y):
    """Stratified train/test split with a fixed random seed.

    Stratification keeps the same defect rate in both subsets, which is
    important because the classes are imbalanced (~27% defects).
    """
    return train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )
