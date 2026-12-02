"""Automated test suite verifying zero-leakage preprocessing, model interfaces, and reproducibility."""

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classical_models import get_classical_candidate_models, train_and_evaluate_classical
from src.dataset import load_dataset
from src.metrics import calculate_classification_metrics
from src.quantum_models import (
    DataReUploadingVQC,
    QuantumClassifier,
    StronglyEntanglingVQC,
    ZZFeatureMapVQC,
)


def test_dataset_zero_leakage_and_reproducibility():
    X_tr1, X_te1, y_tr1, y_te1 = load_dataset(random_state=42)
    X_tr2, X_te2, y_tr2, y_te2 = load_dataset(random_state=42)

    assert np.allclose(X_tr1, X_tr2)
    assert np.allclose(X_te1, X_te2)
    assert np.array_equal(y_tr1, y_tr2)
    assert X_tr1.shape == (150, 2)
    assert X_te1.shape == (50, 2)

    # StandardScaler fitted strictly on training data -> train mean ~0, std ~1
    assert np.allclose(X_tr1.mean(axis=0), 0.0, atol=1e-10)
    assert np.allclose(X_tr1.std(axis=0), 1.0, atol=1e-10)


def test_metrics_computation():
    y_true = np.array([0, 1, 1, 0])
    y_pred = np.array([0, 1, 0, 0])
    m = calculate_classification_metrics(y_true, y_pred)
    assert m["accuracy"] == pytest.approx(0.75)
    assert m["precision"] == pytest.approx(1.0)
    assert m["recall"] == pytest.approx(0.5)


def test_classical_candidates_fit_and_predict():
    X_tr, X_te, y_tr, y_te = load_dataset(random_state=42)
    models = get_classical_candidate_models(random_state=42)
    assert "tuned_rbf_svm" in models
    _, metrics = train_and_evaluate_classical(
        models["tuned_rbf_svm"], X_tr, X_te, y_tr, y_te
    )
    assert metrics["accuracy"] >= 0.90
    assert "best_params" in metrics


@pytest.mark.parametrize(
    "model",
    [
        QuantumClassifier(maxiter=15, random_state=42),
        DataReUploadingVQC(reps=2, maxiter=10, random_state=42),
        StronglyEntanglingVQC(n_layers=1, maxiter=10, random_state=42),
        ZZFeatureMapVQC(feature_map_reps=1, ansatz_reps=1, maxiter=10, random_state=42),
    ],
)
def test_quantum_models_interface(model):
    X_tr, X_te, y_tr, _ = load_dataset(n_samples=40, random_state=42)
    model.fit(X_tr, y_tr)
    probs = model.predict_proba(X_te)
    preds = model.predict(X_te)

    assert probs.shape == (len(X_te), 2)
    assert np.allclose(probs.sum(axis=1), 1.0)
    assert set(np.unique(preds)).issubset({0, 1})
