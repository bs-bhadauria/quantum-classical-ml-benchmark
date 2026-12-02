"""Standard supervised classification evaluation metrics."""

from typing import Dict
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def calculate_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    zero_division: int = 0,
) -> Dict[str, float]:
    """Compute Accuracy, Precision, Recall, and F1-Score."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"Length mismatch: y_true ({len(y_true)}) vs y_pred ({len(y_pred)})."
        )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(y_true, y_pred, zero_division=zero_division)
        ),
        "recall": float(
            recall_score(y_true, y_pred, zero_division=zero_division)
        ),
        "f1_score": float(
            f1_score(y_true, y_pred, zero_division=zero_division)
        ),
    }
