from pathlib import Path
import pickle
import numpy as np
import pandas as pd
import pytest

from neo_features import RAW_FEATURES

MODEL_PATH = Path("models/model.pkl")
FEATURES = list(RAW_FEATURES)
VALID_CLASSES = {0, 1}


@pytest.fixture(scope="module")
def model():
    assert MODEL_PATH.exists(), f"Trained model not found at {MODEL_PATH}"
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)


def test_model_pipeline_structure(model):
    """Ensure the saved model is a Pipeline with Features, Scaler, and Model stages."""
    assert hasattr(model, "steps"), "Model should be a scikit-learn Pipeline"
    step_names = [name for name, _ in model.steps]
    assert "Features" in step_names, "Pipeline missing 'Features' stage"
    assert "Scaler" in step_names, "Pipeline missing 'Scaler' stage"
    assert "Model" in step_names, "Pipeline missing 'Model' stage"


def test_single_row_inference(model):
    """Test inference on typical asteroid measurements."""
    sample = pd.DataFrame(
        [[0.1, 0.2, 48000.0, 30000000.0, 23.0]],
        columns=FEATURES,
    )
    pred = model.predict(sample)
    assert len(pred) == 1
    assert int(pred[0]) in VALID_CLASSES


def test_batch_inference_and_probabilities(model):
    """Test batch inference and verify probability distributions sum to ~1.0."""
    batch = pd.DataFrame([
        [0.02, 0.045, 28000.0, 45000000.0, 26.0],
        [0.15, 0.34, 52000.0, 22000000.0, 21.5],
        [0.85, 1.90, 95000.0, 5000000.0, 17.8],
    ], columns=FEATURES)

    preds = model.predict(batch)
    assert len(preds) == 3
    for p in preds:
        assert int(p) in VALID_CLASSES

    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(batch)
        assert probas.shape == (3, 2)
        for row in probas:
            assert np.isclose(np.sum(row), 1.0, atol=1e-5)


def test_prediction_determinism(model):
    """Ensure identical inputs yield identical outputs (deterministic)."""
    sample = pd.DataFrame([[0.12, 0.27, 44000.0, 35000000.0, 22.4]], columns=FEATURES)
    pred_1 = model.predict(sample)[0]
    pred_2 = model.predict(sample)[0]
    assert pred_1 == pred_2
