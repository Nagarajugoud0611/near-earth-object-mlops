"""Stage 4: train all candidate models with Stratified CV and export candidate pipelines.

Trained raw-input pipelines (Features -> Scaler -> Model) and their cross-validation
summaries are saved under models/candidates/ for Stage 5 (model_evaluation) to evaluate
against test metrics, size constraints, and latency to select the champion model.
"""
import json
import os
import pickle
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from neo_features import feature_engineer

TARGET = "hazardous"

CANDIDATE_MODELS = [
    "decision_tree",
    "random_forest",
    "knn",
    "gaussian_nb",
    "gradient_boosting",
]

MODEL_DISPLAY_NAMES = {
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "knn": "KNN",
    "gaussian_nb": "Gaussian NB",
    "gradient_boosting": "Gradient Boosting",
}


def load_params(path="params.yaml"):
    with open(path, encoding="utf-8") as f:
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


def get_scaler(scaler_name):
    return StandardScaler() if scaler_name == "standard" else MinMaxScaler()


def main():
    p = load_params()["model_building"]
    cv_folds = int(p.get("cv_folds", 3))
    seed = int(p.get("random_state", 42))

    train = pd.read_csv("data/processed/features/train.csv")
    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    candidates_dir = os.path.join("models", "candidates")
    os.makedirs(candidates_dir, exist_ok=True)

    cv_records = []
    for name in CANDIDATE_MODELS:
        scaler = get_scaler(p["scaler"])
        estimator = get_model(name, p)

        # Leak-free CV inside a scaler + model pipeline
        cv_pipe = Pipeline([("Scaler", clone(scaler)), ("Model", clone(estimator))])
        cv_scores = cross_val_score(cv_pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
        cv_f1 = float(cv_scores.mean())

        X_train_scaled = scaler.fit_transform(X_train)
        estimator.fit(X_train_scaled, y_train)

        y_train_pred = estimator.predict(X_train_scaled)
        train_f1 = float(f1_score(y_train, y_train_pred, zero_division=0))

        full_pipeline = Pipeline(
            [("Features", feature_engineer()), ("Scaler", scaler), ("Model", estimator)]
        )
        artifact_path = os.path.join(candidates_dir, f"{name}.pkl")
        with open(artifact_path, "wb") as f:
            pickle.dump(full_pipeline, f)

        size_mb = os.path.getsize(artifact_path) / (1024 * 1024)
        cv_records.append({
            "model_key": name,
            "display_name": MODEL_DISPLAY_NAMES.get(name, name),
            "artifact_path": artifact_path.replace("\\", "/"),
            "cv_f1": round(cv_f1, 4),
            "training_f1": round(train_f1, 4),
            "size_mb": round(size_mb, 3),
        })
        print(f"[{name}] CV F1={cv_f1:.4f} | Train F1={train_f1:.4f} | Size={size_mb:.3f} MB")

    cv_summary = {
        "cv_folds": cv_folds,
        "scaler": p["scaler"],
        "candidates": cv_records,
    }
    with open(os.path.join(candidates_dir, "cv_results.json"), "w", encoding="utf-8") as f:
        json.dump(cv_summary, f, indent=2)
    print(f"Saved {len(cv_records)} candidate pipelines -> {candidates_dir}/")


if __name__ == "__main__":
    main()
