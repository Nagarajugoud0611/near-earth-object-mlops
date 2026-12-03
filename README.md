# ☄️ Near-Earth Object (NEO) Hazard Classification: End-to-End MLOps Pipeline

An end-to-end MLOps project that predicts whether a near-Earth object (asteroid) is **hazardous**, using a reproducible DVC pipeline, MLflow experiment tracking, size-aware automated model selection, data drift monitoring, a Streamlit web app, Docker packaging and GitHub Actions CI.

🔗 **Live app:** https://near-earth-object-mlops-ecfnltwknhm975cuztscau.streamlit.app/

---

## Features

- **Reproducible pipeline** with DVC: ingestion → preprocessing → feature engineering → model building → evaluation
- **Model benchmarking:** 5 candidate models compared using stratified cross-validation and held-out test metrics
- **Size-aware champion selection:** a hard model size cap (`max_model_size_mb`, currently 10 MB) disqualifies oversized models, then the remaining models are ranked by a weighted score of CV F1, test F1, model size, overfit gap and latency
- **Experiment tracking** with MLflow
- **Streamlit app** for live predictions, class probabilities, model lineage, benchmark charts and a drift dashboard
- **Data drift monitoring** using the Kolmogorov-Smirnov two-sample test, with logged inference requests
- **Automated tests** with pytest (data, model and drift monitoring)
- **CI/CD:** GitHub Actions runs the pipeline, tests, drift check and Docker build on every push
- **Dockerized** for portable deployment

## Champion Model

The current champion is **Gaussian NB**, selected from 5 candidates under a **10 MB size limit**.

| Metric | Value |
|---|---|
| CV F1 | 0.4016 |
| Test F1 | 0.4206 |
| Test Accuracy | 0.8287 |
| Precision | 0.3135 |
| Recall | 0.6391 |
| Model size | 0.002 MB |

**Why not the most accurate model?** Random Forest scored higher (Test F1 0.5288, Recall 0.8139) but is about 43.9 MB, so the size limit excludes it. The limit and the score weights are configurable in `params.yaml`, so the trade-off between accuracy and deployment size is explicit and adjustable. Full results are in `reports/model_comparison.csv` and `reports/model_selection.json`.

## Input Features

The model takes 5 raw numeric features and does all feature engineering internally:

| Feature | Description |
|---|---|
| `est_diameter_min` | Estimated minimum diameter |
| `est_diameter_max` | Estimated maximum diameter |
| `relative_velocity` | Velocity relative to Earth |
| `miss_distance` | Distance by which the object misses Earth |
| `absolute_magnitude` | Absolute magnitude (brightness) |

**Target:** `hazardous` (0 = Not Hazardous, 1 = Hazardous)

## Project Structure

```
├── app.py                  # Streamlit application
├── neo_features.py         # Shared feature engineering (used by training + app)
├── params.yaml             # Pipeline parameters (incl. size limit and score weights)
├── dvc.yaml / dvc.lock     # DVC pipeline definition
├── requirements.txt
├── Dockerfile
├── data/
│   └── raw/neo.csv         # Raw dataset
├── src/
│   ├── data_ingestion.py
│   ├── data_preprocessing.py
│   ├── feature_engineering.py
│   ├── model_building.py   # Trains all candidates with CV, saves them to models/candidates/
│   ├── model_evaluation.py # Scores candidates, applies size limit, selects champion, logs to MLflow
│   └── monitor_drift.py    # Drift detection + inference logging
├── models/model.pkl        # Champion model (candidates are git-ignored)
├── reports/                # Metrics, benchmark and drift reports
├── tests/                  # pytest suite
└── .github/workflows/ci.yml
```

## Getting Started

### 1. Clone and install

```bash
git clone https://github.com/Nagarajugoud0611/near-earth-object-mlops.git
cd near-earth-object-mlops
python -m venv myenv
myenv\Scripts\activate        # Windows
# source myenv/bin/activate   # macOS / Linux
pip install -r requirements.txt
```

> Python 3.11 is recommended; the pinned package versions in `requirements.txt` match it.

### 2. Run the pipeline

```bash
dvc repro
```

Or run the stages manually:

```bash
python -m src.data_ingestion
python -m src.data_preprocessing
python -m src.feature_engineering
python -m src.model_building
python -m src.model_evaluation
```

### 3. Launch the app

```bash
streamlit run app.py
```

Open http://localhost:8501.

### 4. Run tests

```bash
pytest -v
```

### 5. Run a drift check

```bash
python -m src.monitor_drift --generate-sample-data
```

Reports are written to `reports/drift_report.html`, `reports/drift_report.json` and `reports/drift_alert.md`.

## Docker

```bash
docker build -t neo-app .
docker run -p 8501:8501 neo-app
```

## CI/CD

On every push to `main` and on pull requests, GitHub Actions:

1. Installs dependencies
2. Runs a syntax check
3. Executes all pipeline stages
4. Runs the pytest suite
5. Runs the data drift check
6. Builds the Docker image

## Tech Stack

Python · scikit-learn · pandas · NumPy · SciPy · Streamlit · MLflow · DVC · Docker · GitHub Actions · pytest

## Author

**Nagaraju**: [GitHub](https://github.com/Nagarajugoud0611)
