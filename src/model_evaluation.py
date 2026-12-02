"""Stage 5: evaluate the saved pipeline on the raw test data, save metrics, log to MLflow."""
import json
import os
import pickle
import pandas as pd
import yaml
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from neo_features import RAW_FEATURES  # also makes the pickled pipeline importable

TARGET = "hazardous"


def load_params(path="params.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_active_model_name(params):
    configured = params["model_building"]["model"]
    if configured == "auto" and os.path.exists("reports/model_selection.json"):
        with open("reports/model_selection.json", encoding="utf-8") as f:
            selection = json.load(f)
        return selection["champion"]["model_name"]
    return configured


def main():
    params = load_params()

    with open("models/model.pkl", "rb") as f:
        model = pickle.load(f)

    test = pd.read_csv("data/processed/clean/test.csv")
    X_test, y_test = test[RAW_FEATURES], test[TARGET]
    y_pred = model.predict(X_test)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision": float(precision_score(y_test, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "true_negatives": int(tn), "false_positives": int(fp),
        "false_negatives": int(fn), "true_positives": int(tp),
    }

    os.makedirs("reports", exist_ok=True)
    with open("reports/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))

    # Log the run to MLflow (skipped quietly if mlflow isn't installed)
    try:
        import mlflow
        active_model = resolve_active_model_name(params)
        mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
        mlflow.set_experiment(params["mlflow"]["experiment_name"])
        with mlflow.start_run(run_name=active_model):
            mlflow.log_param("model", active_model)
            mlflow.log_param("selection_mode", params["model_building"]["model"])
            mlflow.log_param("scaler", params["model_building"]["scaler"])
            if active_model in params["model_building"]:
                mlflow.log_params({
                    f"hp_{k}": v
                    for k, v in params["model_building"][active_model].items()
                })
            for k in ["accuracy", "precision", "recall", "f1"]:
                mlflow.log_metric(f"test_{k}", metrics[k])
            mlflow.log_artifact("models/model.pkl")
            mlflow.log_artifact("reports/metrics.json")
            if os.path.exists("reports/model_comparison.csv"):
                mlflow.log_artifact("reports/model_comparison.csv")
            if os.path.exists("reports/model_selection.json"):
                mlflow.log_artifact("reports/model_selection.json")
        print("Logged to MLflow")
    except ImportError:
        print("mlflow not installed - skipped MLflow logging")


if __name__ == "__main__":
    main()
