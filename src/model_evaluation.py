"""Stage 5: evaluate candidate pipelines using test metrics and size parameters, select champion, save metrics, and log to MLflow."""
import json
import os
import pickle
import shutil
import time
import pandas as pd
import yaml
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)

from neo_features import RAW_FEATURES  # also makes the pickled pipeline importable

TARGET = "hazardous"
CANDIDATES_META_PATH = os.path.join("models", "candidates", "cv_results.json")

DEFAULT_WEIGHTS = {
    "cv_f1": 0.45,
    "test_f1": 0.30,
    "size": 0.15,
    "overfit": 0.05,
    "latency": 0.05,
}


def load_params(path="params.yaml"):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _normalize(values, higher_is_better=True):
    lo, hi = min(values), max(values)
    if hi == lo:
        return [1.0 for _ in values]
    if higher_is_better:
        return [(v - lo) / (hi - lo) for v in values]
    return [1.0 - (v - lo) / (hi - lo) for v in values]


def standing_label(rank: int, within_size_limit: bool) -> str:
    if not within_size_limit:
        return "⛔ Over Limit"
    if rank == 1:
        return "🏆 Champion"
    if rank == 2:
        return "🥈 Runner-Up"
    if rank == 3:
        return "🥉 3rd Place"
    return f"#{rank}"


def evaluate_candidate(model, X_test, y_test, size_bytes: int, cv_f1: float, training_f1: float, model_key: str, display_name: str):
    t0 = time.perf_counter()
    y_pred = model.predict(X_test)
    pred_ms = (time.perf_counter() - t0) * 1000.0
    latency_per_1k_ms = pred_ms / max(len(X_test) / 1000.0, 1.0)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    test_acc = float(accuracy_score(y_test, y_pred))
    test_prec = float(precision_score(y_test, y_pred, zero_division=0))
    test_rec = float(recall_score(y_test, y_pred, zero_division=0))
    test_f1 = float(f1_score(y_test, y_pred, zero_division=0))
    size_mb = size_bytes / (1024 * 1024)
    overfit_gap = training_f1 - test_f1

    return {
        "model_key": model_key,
        "Model": display_name,
        "Training F1": round(training_f1, 4),
        "Testing F1": round(test_f1, 4),
        "Accuracy": round(test_acc, 4),
        "Precision": round(test_prec, 4),
        "Recall": round(test_rec, 4),
        "Overfit gap": round(overfit_gap, 4),
        "CV F1": round(cv_f1, 4),
        "Latency (ms/1k)": round(latency_per_1k_ms, 2),
        "Size (MB)": round(size_mb, 3),
        "_raw_metrics": {
            "accuracy": test_acc,
            "precision": test_prec,
            "recall": test_rec,
            "f1": test_f1,
            "true_negatives": int(tn),
            "false_positives": int(fp),
            "false_negatives": int(fn),
            "true_positives": int(tp),
            "model_size_mb": round(size_mb, 4),
            "model_size_kb": round(size_bytes / 1024.0, 2),
            "prediction_time_ms": round(latency_per_1k_ms, 3),
        },
    }


def main():
    params = load_params()
    mb_params = params.get("model_building", {})
    eval_params = params.get("model_evaluation", {})

    max_size_mb = eval_params.get("max_model_size_mb")
    if max_size_mb is not None:
        max_size_mb = float(max_size_mb)
        if max_size_mb <= 0:
            max_size_mb = None

    weights = {**DEFAULT_WEIGHTS, **eval_params.get("selection_weights", {})}

    test = pd.read_csv("data/processed/clean/test.csv")
    X_test, y_test = test[RAW_FEATURES], test[TARGET]

    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    if os.path.exists(CANDIDATES_META_PATH):
        with open(CANDIDATES_META_PATH, encoding="utf-8") as f:
            cv_meta = json.load(f)
        cv_folds = int(cv_meta.get("cv_folds", mb_params.get("cv_folds", 3)))
        candidate_entries = cv_meta["candidates"]

        results = []
        artifact_paths = {}
        for entry in candidate_entries:
            model_key = entry["model_key"]
            art_path = entry["artifact_path"]
            with open(art_path, "rb") as f:
                candidate_model = pickle.load(f)

            size_bytes = os.path.getsize(art_path)
            row = evaluate_candidate(
                candidate_model,
                X_test,
                y_test,
                size_bytes=size_bytes,
                cv_f1=float(entry["cv_f1"]),
                training_f1=float(entry["training_f1"]),
                model_key=model_key,
                display_name=entry["display_name"],
            )
            within_limit = True if max_size_mb is None else (row["Size (MB)"] <= max_size_mb)
            row["Within Size Limit"] = within_limit
            row["Size Limit"] = "✅ Pass" if within_limit else f"❌ > {max_size_mb:g} MB"
            results.append(row)
            artifact_paths[model_key] = art_path

        eligible = [r for r in results if r["Within Size Limit"]]
        if not eligible:
            print(f"Warning: No candidate meets max_model_size_mb={max_size_mb}. Scoring all candidates.")
            eligible = results

        # Normalize scores within eligible candidates, and score oversized models against eligible bounds
        cv_norm = _normalize([r["CV F1"] for r in results], higher_is_better=True)
        test_norm = _normalize([r["Testing F1"] for r in results], higher_is_better=True)
        size_norm = _normalize([r["Size (MB)"] for r in results], higher_is_better=False)
        gap_norm = _normalize([abs(r["Overfit gap"]) for r in results], higher_is_better=False)
        lat_norm = _normalize([r["Latency (ms/1k)"] for r in results], higher_is_better=False)

        for idx, row in enumerate(results):
            score = (
                weights["cv_f1"] * cv_norm[idx]
                + weights["test_f1"] * test_norm[idx]
                + weights["size"] * size_norm[idx]
                + weights["overfit"] * gap_norm[idx]
                + weights["latency"] * lat_norm[idx]
            )
            row["Score"] = round(score, 4)

        # Re-normalize among eligible models when selecting champion if size budget filtered out oversized ones
        if len(eligible) < len(results):
            e_cv = _normalize([r["CV F1"] for r in eligible], higher_is_better=True)
            e_test = _normalize([r["Testing F1"] for r in eligible], higher_is_better=True)
            e_size = _normalize([r["Size (MB)"] for r in eligible], higher_is_better=False)
            e_gap = _normalize([abs(r["Overfit gap"]) for r in eligible], higher_is_better=False)
            e_lat = _normalize([r["Latency (ms/1k)"] for r in eligible], higher_is_better=False)
            for idx, row in enumerate(eligible):
                score = (
                    weights["cv_f1"] * e_cv[idx]
                    + weights["test_f1"] * e_test[idx]
                    + weights["size"] * e_size[idx]
                    + weights["overfit"] * e_gap[idx]
                    + weights["latency"] * e_lat[idx]
                )
                row["Score"] = round(score, 4)

        # Rank eligible models first by Score descending, followed by oversized models
        results.sort(
            key=lambda r: (r["Within Size Limit"], r["Score"], r["CV F1"], r["Testing F1"]),
            reverse=True,
        )
        for idx, row in enumerate(results, start=1):
            row["Rank"] = idx
            row["Standing"] = standing_label(idx, row["Within Size Limit"])

        requested = mb_params.get("model", "auto")
        if requested == "auto":
            selected_row = results[0]
        else:
            matches = [r for r in results if r["model_key"] == requested]
            if not matches:
                raise ValueError(f"Unknown model '{requested}' in params.yaml")
            selected_row = matches[0]

        champion_key = selected_row["model_key"]
        shutil.copy2(artifact_paths[champion_key], "models/model.pkl")
        print(f"Selected best model ({selected_row['Model']}, {selected_row['Size (MB)']} MB) -> models/model.pkl")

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
            "Size Limit",
            "Score",
        ]
        pd.DataFrame(results)[comp_cols].to_csv("reports/model_comparison.csv", index=False)

        def build_summary(row):
            return {
                "model_name": row["model_key"],
                "display_name": row["Model"],
                "rank": row["Rank"],
                "within_size_limit": row["Within Size Limit"],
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

        runner_up_row = results[1] if len(results) > 1 else results[0]
        limit_note = f" within the <= {max_size_mb:g} MB size budget" if max_size_mb is not None else ""
        champion_info = build_summary(selected_row)
        champion_info["explanation"] = (
            f"Finalised {selected_row['Model']} as the production champion{limit_note} using "
            f"evaluation weights (CV F1={weights['cv_f1']}, Test F1={weights['test_f1']}, "
            f"Size={weights['size']}, Overfit={weights['overfit']}, Latency={weights['latency']}). "
            f"Score={selected_row['Score']:.4f}, CV F1={selected_row['CV F1']:.4f}, "
            f"Test F1={selected_row['Testing F1']:.4f}, Accuracy={selected_row['Accuracy']:.4f}, "
            f"Size={selected_row['Size (MB)']:.3f} MB."
        )

        selection_payload = {
            "selection_mode": requested,
            "selection_metric": "Size-Aware Multi-Criteria Score",
            "max_model_size_mb": max_size_mb,
            "selection_weights": weights,
            "cv_folds": cv_folds,
            "scaler": mb_params.get("scaler", "standard"),
            "champion": champion_info,
            "runner_up": build_summary(runner_up_row),
            "candidates": [build_summary(r) for r in results],
        }
        with open("reports/model_selection.json", "w", encoding="utf-8") as f:
            json.dump(selection_payload, f, indent=2)

        metrics = {
            **selected_row["_raw_metrics"],
            "max_model_size_mb": max_size_mb,
            "within_size_budget": selected_row["Within Size Limit"],
            "multi_criteria_score": selected_row["Score"],
        }
        active_model = champion_key
    else:
        # Fallback if evaluating a standalone models/model.pkl without candidate directory
        with open("models/model.pkl", "rb") as f:
            model = pickle.load(f)
        size_bytes = os.path.getsize("models/model.pkl")
        row = evaluate_candidate(
            model,
            X_test,
            y_test,
            size_bytes=size_bytes,
            cv_f1=0.0,
            training_f1=0.0,
            model_key=mb_params.get("model", "unknown"),
            display_name=mb_params.get("model", "unknown"),
        )
        within_limit = True if max_size_mb is None else (row["Size (MB)"] <= max_size_mb)
        metrics = {
            **row["_raw_metrics"],
            "max_model_size_mb": max_size_mb,
            "within_size_budget": within_limit,
        }
        active_model = mb_params.get("model", "unknown")

    with open("reports/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))

    # Log the run to MLflow (skipped quietly if mlflow isn't installed)
    try:
        import mlflow
        mlflow.set_tracking_uri(params["mlflow"]["tracking_uri"])
        mlflow.set_experiment(params["mlflow"]["experiment_name"])
        with mlflow.start_run(run_name=active_model):
            mlflow.log_param("model", active_model)
            mlflow.log_param("selection_mode", mb_params.get("model", "auto"))
            mlflow.log_param("scaler", mb_params.get("scaler", "standard"))
            mlflow.log_param("max_model_size_mb", max_size_mb)
            mlflow.log_params({f"weight_{k}": v for k, v in weights.items()})
            if active_model in mb_params:
                mlflow.log_params({
                    f"hp_{k}": v
                    for k, v in mb_params[active_model].items()
                })
            for k in ["accuracy", "precision", "recall", "f1", "model_size_mb", "prediction_time_ms"]:
                mlflow.log_metric(f"test_{k}" if k in {"accuracy", "precision", "recall", "f1"} else k, metrics[k])
            if "multi_criteria_score" in metrics:
                mlflow.log_metric("multi_criteria_score", metrics["multi_criteria_score"])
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
