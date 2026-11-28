"""Stage 1: read the raw NEO csv, drop duplicates and split into train / test."""
import os
import pandas as pd
import yaml
from sklearn.model_selection import train_test_split


def load_params(path="params.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def main():
    p = load_params()["data_ingestion"]

    data = pd.read_csv(p["raw_path"])
    data.columns = data.columns.str.strip().str.lower().str.replace(" ", "_")
    print(f"Raw data: {data.shape}")

    # Drop duplicates BEFORE splitting so the same row can't land in both train and test
    data = data.drop_duplicates()
    print(f"After dropping duplicates: {data.shape}")

    train, test = train_test_split(
        data,
        test_size=p["test_size"],
        random_state=p["random_state"],
        stratify=data["hazardous"],
    )

    os.makedirs("data/ingested", exist_ok=True)
    train.to_csv("data/ingested/train.csv", index=False)
    test.to_csv("data/ingested/test.csv", index=False)
    print(f"Saved train {train.shape} and test {test.shape} -> data/ingested/")


if __name__ == "__main__":
    main()
