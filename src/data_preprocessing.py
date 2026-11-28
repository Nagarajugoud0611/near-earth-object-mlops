"""Stage 2: clean the data (drop id-like columns, fix types, remove invalid rows)."""
import os
import pandas as pd
import yaml

from neo_features import RAW_FEATURES


def load_params(path="params.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def clean(df, drop_columns, target):
    df = df.drop(columns=[c for c in drop_columns if c in df.columns])
    df[target] = df[target].astype(int)          # True/False -> 1/0
    df = df.dropna()

    # The log / ratio features need strictly positive values
    positive = ["est_diameter_min", "est_diameter_max", "relative_velocity", "miss_distance"]
    df = df[(df[positive] > 0).all(axis=1)]

    return df[RAW_FEATURES + [target]]


def main():
    p = load_params()["data_preprocessing"]
    os.makedirs("data/processed/clean", exist_ok=True)

    for name in ["train", "test"]:
        df = pd.read_csv(f"data/ingested/{name}.csv")
        before = len(df)
        df = clean(df, p["drop_columns"], p["target"])
        df.to_csv(f"data/processed/clean/{name}.csv", index=False)
        print(f"{name}: {before} -> {len(df)} rows after cleaning")


if __name__ == "__main__":
    main()
