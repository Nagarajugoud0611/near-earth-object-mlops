"""Stage 3: build the engineered features (log transforms, ratios) for train and test.

The feature code itself lives in neo_features.py so that the saved model and the
Streamlit app use exactly the same function.
"""
import os
import pandas as pd

from neo_features import engineer_features, RAW_FEATURES

TARGET = "hazardous"


def main():
    os.makedirs("data/processed/features", exist_ok=True)

    for name in ["train", "test"]:
        df = pd.read_csv(f"data/processed/clean/{name}.csv")
        features = engineer_features(df[RAW_FEATURES])
        features[TARGET] = df[TARGET].values
        features.to_csv(f"data/processed/features/{name}.csv", index=False)
        print(f"{name}: {features.shape[1] - 1} features, {len(features)} rows")


if __name__ == "__main__":
    main()
