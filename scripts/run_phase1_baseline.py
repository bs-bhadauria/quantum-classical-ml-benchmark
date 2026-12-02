"""Phase 1: Head-to-Head Benchmark of Baseline 2-Qubit VQC vs. Linear Logistic Regression."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classical_models import train_and_evaluate_classical
from src.dataset import load_dataset
from src.metrics import calculate_classification_metrics
from src.quantum_models import QuantumClassifier
from sklearn.linear_model import LogisticRegression


def evaluate_quantum_single(X_train, X_test, y_train, y_test, random_state=42):
    model = QuantumClassifier(maxiter=100, random_state=random_state)
    t0 = perf_counter()
    model.fit(X_train, y_train)
    train_time = perf_counter() - t0

    t0 = perf_counter()
    preds = model.predict(X_test)
    infer_time = perf_counter() - t0

    metrics = calculate_classification_metrics(y_test, preds)
    metrics["training_time_seconds"] = float(train_time)
    metrics["inference_time_seconds"] = float(infer_time)
    metrics["optimizer_success"] = bool(model.optimization_result_.success)
    metrics["final_loss"] = float(model.optimization_result_.fun)
    return metrics


def main():
    print("=== Phase 1: Baseline 2-Qubit VQC vs. Linear Logistic Regression ===")
    X_train, X_test, y_train, y_test = load_dataset(random_state=42)

    _, cls_metrics = train_and_evaluate_classical(
        LogisticRegression(random_state=42, max_iter=1000),
        X_train, X_test, y_train, y_test,
    )
    q_metrics = evaluate_quantum_single(X_train, X_test, y_train, y_test, random_state=42)

    print(f"[Seed 42] Classical LogReg Acc: {cls_metrics['accuracy']:.4f} | Time: {cls_metrics['training_time_seconds']*1000:.2f} ms")
    print(f"[Seed 42] 2-Qubit VQC      Acc: {q_metrics['accuracy']:.4f} | Time: {q_metrics['training_time_seconds']*1000:.2f} ms")

    seeds = [11, 22, 33, 44, 55]
    cls_accs, q_accs = [], []
    for seed in seeds:
        X_tr, X_te, y_tr, y_te = load_dataset(random_state=seed)
        _, cm = train_and_evaluate_classical(
            LogisticRegression(random_state=seed, max_iter=1000),
            X_tr, X_te, y_tr, y_te,
        )
        qm = evaluate_quantum_single(X_tr, X_te, y_tr, y_te, random_state=seed)
        cls_accs.append(cm["accuracy"])
        q_accs.append(qm["accuracy"])

    print(f"[5-Seed Mean] Classical LogReg: {np.mean(cls_accs):.4f} +/- {np.std(cls_accs):.4f}")
    print(f"[5-Seed Mean] 2-Qubit VQC     : {np.mean(q_accs):.4f} +/- {np.std(q_accs):.4f}")

    out_path = REPO_ROOT / "results" / "phase1_baseline.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "single_seed_42": {"classical": cls_metrics, "quantum": q_metrics},
                "multi_seed_5": {
                    "seeds": seeds,
                    "classical_mean_acc": float(np.mean(cls_accs)),
                    "classical_std_acc": float(np.std(cls_accs)),
                    "quantum_mean_acc": float(np.mean(q_accs)),
                    "quantum_std_acc": float(np.std(q_accs)),
                },
            },
            f,
            indent=2,
        )
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
