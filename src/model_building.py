"""Stage 4: benchmark all candidate models, select champion, and save ONE raw-input pipeline.

All 5 candidate models in params.yaml are evaluated using Stratified K-Fold CV on the
training set and benchmarked on the held-out test set. The winning champion pipeline
(accepting the 5 raw NEO columns) is saved to models/model.pkl, and benchmark artifacts
are written to reports/model_comparison.csv and reports/model_selection.json.
"""
import json
import os
import pickle
import time
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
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


def standing_label(rank: int) -> str:
    if rank == 1:
        return "🏆 Champion"
    if rank == 2:
        return "🥈 Runner-Up"
    if rank == 3:
        return "🥉 3rd Place"
    return f"#{rank}"


def main():
    p = load_params()["model_building"]
    cv_folds = int(p.get("cv_folds", 3))
    seed = int(p.get("random_state", 42))

    train = pd.read_csv("data/processed/features/train.csv")
    test = pd.read_csv("data/processed/features/test.csv")

    X_train, y_train = train.drop(columns=[TARGET]), train[TARGET]
    X_test, y_test = test.drop(columns=[TARGET]), test[TARGET]

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    results = []
    fitted_artifacts = {}

    for name in CANDIDATE_MODELS:
        scaler = get_scaler(p["scaler"])
        estimator = get_model(name, p)

        # Leak-free CV inside a scaler + model pipeline
        cv_pipe = Pipeline([("Scaler", clone(scaler)), ("Model", clone(estimator))])
        cv_scores = cross_val_score(cv_pipe, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
        cv_f1 = float(cv_scores.mean())

        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        estimator.fit(X_train_scaled, y_train)

        y_train_pred = estimator.predict(X_train_scaled)

        t0 = time.perf_counter()
        y_test_pred = estimator.predict(X_test_scaled)
        pred_ms = (time.perf_counter() - t0) * 1000.0
        latency_per_1k_ms = pred_ms / max(len(X_test) / 1000.0, 1.0)

        train_f1 = float(f1_score(y_train, y_train_pred, zero_division=0))
        test_f1 = float(f1_score(y_test, y_test_pred, zero_division=0))
        test_acc = float(accuracy_score(y_test, y_test_pred))
        test_prec = float(precision_score(y_test, y_test_pred, zero_division=0))
        test_rec = float(recall_score(y_test, y_test_pred, zero_division=0))
        overfit_gap = train_f1 - test_f1

        full_pipeline = Pipeline(
            [("Features", feature_engineer()), ("Scaler", scaler), ("Model", estimator)]
        )
        size_mb = len(pickle.dumps(full_pipeline)) / (1024 * 1024)

        fitted_artifacts[name] = full_pipeline
        results.append({
            "model_key": name,
            "Model": MODEL_DISPLAY_NAMES.get(name, name),
            "Training F1": round(train_f1, 4),
            "Testing F1": round(test_f1, 4),
            "Accuracy": round(test_acc, 4),
            "Precision": round(test_prec, 4),
            "Recall": round(test_rec, 4),
            "Overfit gap": round(overfit_gap, 4),
            "CV F1": round(cv_f1, 4),
            "Latency (ms/1k)": round(latency_per_1k_ms, 2),
            "Size (MB)": round(size_mb, 3),
        })
        print(
            f"[{name}] CV F1={cv_f1:.4f} | Test F1={test_f1:.4f} | "
            f"Acc={test_acc:.4f} | Prec={test_prec:.4f} | Rec={test_rec:.4f} | Size={size_mb:.3f} MB"
        )

    # Compute normalized multi-criteria score incorporating CV/Test performance, model size, generalization, and latency
    def _norm(values, higher_is_better=True):
        lo, hi = min(values), max(values)
        if hi == lo:
            return [1.0 for _ in values]
        if higher_is_better:
            return [(v - lo) / (hi - lo) for v in values]
        return [1.0 - (v - lo) / (hi - lo) for v in values]

    cv_norm = _norm([r["CV F1"] for r in results], higher_is_better=True)
    test_norm = _norm([r["Testing F1"] for r in results], higher_is_better=True)
    size_norm = _norm([r["Size (MB)"] for r in results], higher_is_better=False)
    gap_norm = _norm([abs(r["Overfit gap"]) for r in results], higher_is_better=False)
    lat_norm = _norm([r["Latency (ms/1k)"] for r in results], higher_is_better=False)

    for idx, row in enumerate(results):
        score = (
            0.50 * cv_norm[idx]
            + 0.25 * test_norm[idx]
            + 0.15 * size_norm[idx]
            + 0.05 * gap_norm[idx]
            + 0.05 * lat_norm[idx]
        )
        row["Score"] = round(score, 4)

    # Rank candidates by Multi-Criteria Score (tie-break by CV F1 and Testing F1)
    results.sort(key=lambda r: (r["Score"], r["CV F1"], r["Testing F1"]), reverse=True)
    for idx, row in enumerate(results, start=1):
        row["Rank"] = idx
        row["Standing"] = standing_label(idx)

    requested = p.get("model", "auto")
    if requested == "auto":
        selected_row = results[0]
    else:
        matches = [r for r in results if r["model_key"] == requested]
        if not matches:
            raise ValueError(f"Unknown model '{requested}' in params.yaml")
        selected_row = matches[0]

    champion_key = selected_row["model_key"]
    runner_up_row = results[1] if len(results) > 1 else results[0]
    champion_pipeline = fitted_artifacts[champion_key]

    os.makedirs("models", exist_ok=True)
    with open("models/model.pkl", "wb") as f:
        pickle.dump(champion_pipeline, f)
    print(f"Saved champion ({selected_row['Model']}) -> models/model.pkl")

    os.makedirs("reports", exist_ok=True)
    comp_cols = [
        "Rank",
        "Standing",
        "Model",
        "Training F1",
        "Testing F1",
        "Accuracy",
        "Precision",
        "Recall",
        "Overfit gap",
        "CV F1",
        "Latency (ms/1k)",
        "Size (MB)",
        "Score",
    ]
    comp_df = pd.DataFrame(results)[comp_cols]
    comp_df.to_csv("reports/model_comparison.csv", index=False)

    def build_summary(row):
        return {
            "model_name": row["model_key"],
            "display_name": row["Model"],
            "rank": row["Rank"],
            "criteria": {
                "cv_f1": row["CV F1"],
                "training_f1": row["Training F1"],
                "testing_f1": row["Testing F1"],
                "test_accuracy": row["Accuracy"],
                "precision": row["Precision"],
                "recall": row["Recall"],
                "overfit_gap": row["Overfit gap"],
                "prediction_time_ms": row["Latency (ms/1k)"],
                "model_size_mb": row["Size (MB)"],
                "multi_criteria_score": row["Score"],
            },
        }

    champion_info = build_summary(selected_row)
    champion_info["explanation"] = (
        f"Finalised {selected_row['Model']} as the production champion from "
        f"{len(results)} candidate models using multi-criteria ranking "
        f"(Score={selected_row['Score']:.4f}: 50% CV F1, 25% Testing F1, 15% Size, 5% Overfit gap, 5% Latency). "
        f"Achieved CV F1={selected_row['CV F1']:.4f}, Test F1={selected_row['Testing F1']:.4f}, "
        f"Accuracy={selected_row['Accuracy']:.4f}, Recall={selected_row['Recall']:.4f}, "
        f"and Size={selected_row['Size (MB)']:.3f} MB."
    )

    selection_payload = {
        "selection_mode": requested,
        "selection_metric": "Multi-Criteria Score (CV F1, Test F1, Size, Overfit, Latency)",
        "cv_folds": cv_folds,
        "scaler": p["scaler"],
        "champion": champion_info,
        "runner_up": build_summary(runner_up_row),
        "candidates": [build_summary(r) for r in results],
    }
    with open("reports/model_selection.json", "w", encoding="utf-8") as f:
        json.dump(selection_payload, f, indent=2)

    print("Saved benchmark -> reports/model_comparison.csv & reports/model_selection.json")


if __name__ == "__main__":
    main()
