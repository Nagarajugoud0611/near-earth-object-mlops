"""Stage 4: train the model chosen in params.yaml and save ONE pipeline that takes raw inputs.

The scaler + model are fitted on the already-engineered training data. They are then
wrapped together with the feature step so the saved model accepts the 5 raw columns
(this is what app.py sends).
"""
import os
import pickle
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from neo_features import feature_engineer

TARGET = "hazardous"


def load_params(path="params.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def get_model(name, p):
    seed = p["random_state"]
    cfg = p[name]
    if name == "decision_tree":
        return DecisionTreeClassifier(random_state=seed, **cfg)
    if name == "random_forest":
        return RandomForestClassifier(random_state=seed, n_jobs=-1, **cfg)
    if name == "knn":
        return KNeighborsClassifier(**cfg)
    if name == "gaussian_nb":
        return GaussianNB(**cfg)
    if name == "gradient_boosting":
        return GradientBoostingClassifier(random_state=seed, **cfg)
    raise ValueError(f"Unknown model '{name}' in params.yaml")


def main():
    p = load_params()["model_building"]

    train = pd.read_csv("data/processed/features/train.csv")
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]

    scaler = StandardScaler() if p["scaler"] == "standard" else MinMaxScaler()
    model = get_model(p["model"], p)

    X_scaled = scaler.fit_transform(X_train)
    model.fit(X_scaled, y_train)
    print(f"Trained {p['model']} with {p['scaler']} scaler on {len(X_train)} rows")

    # Wrap the fitted pieces so the final model takes raw columns
    pipeline = Pipeline(
        [("Features", feature_engineer()), ("Scaler", scaler), ("Model", model)]
    )

    os.makedirs("models", exist_ok=True)
    with open("models/model.pkl", "wb") as f:
        pickle.dump(pipeline, f)
    print("Saved -> models/model.pkl")


if __name__ == "__main__":
    main()
