from pathlib import Path
import pandas as pd

from neo_features import RAW_FEATURES

RAW_DATA_PATH = Path("data/raw/neo.csv")
TRAIN_DATA_PATH = Path("data/processed/clean/train.csv")
TEST_DATA_PATH = Path("data/processed/clean/test.csv")

EXPECTED_FEATURES = list(RAW_FEATURES)
POSITIVE_FEATURES = [
    "est_diameter_min",
    "est_diameter_max",
    "relative_velocity",
    "miss_distance",
]
EXPECTED_TARGET = "hazardous"
VALID_RAW_CLASSES = {False, True}
VALID_CLEAN_CLASSES = {0, 1}


def test_raw_dataset_exists_and_valid():
    """Verify raw NEO dataset exists, has expected columns and no nulls."""
    assert RAW_DATA_PATH.exists(), f"Raw dataset not found at {RAW_DATA_PATH}"
    df = pd.read_csv(RAW_DATA_PATH)
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    assert len(df) == 90836, f"Expected 90836 rows in raw NEO, got {len(df)}"
    for col in EXPECTED_FEATURES + [EXPECTED_TARGET]:
        assert col in df.columns, f"Missing column {col} in raw data"

    assert df[EXPECTED_FEATURES].isnull().sum().sum() == 0, "Null values found in features"
    assert set(df[EXPECTED_TARGET].unique()) == VALID_RAW_CLASSES


def test_preprocessed_splits_exist_and_consistent():
    """Verify cleaned train and test sets exist, are valid, and match expected total."""
    assert TRAIN_DATA_PATH.exists(), f"Train set not found at {TRAIN_DATA_PATH}"
    assert TEST_DATA_PATH.exists(), f"Test set not found at {TEST_DATA_PATH}"

    train_df = pd.read_csv(TRAIN_DATA_PATH)
    test_df = pd.read_csv(TEST_DATA_PATH)

    total_rows = len(train_df) + len(test_df)
    assert total_rows == 90836, f"Expected 90836 cleaned rows across splits, got {total_rows}"

    for col in EXPECTED_FEATURES + [EXPECTED_TARGET]:
        assert col in train_df.columns
        assert col in test_df.columns

    # Positive constraints required by log/ratio feature engineering
    assert (train_df[POSITIVE_FEATURES] > 0).all().all()
    assert (test_df[POSITIVE_FEATURES] > 0).all().all()

    # Verify both splits contain both classes (stratified)
    assert set(train_df[EXPECTED_TARGET].unique()) == VALID_CLEAN_CLASSES
    assert set(test_df[EXPECTED_TARGET].unique()) == VALID_CLEAN_CLASSES
