"""Phase 2: Benchmarking Tuned Non-Linear Classical Models (Poly LogReg, RBF SVM) vs. VQC."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.classical_models import get_classical_candidate_models, train_and_evaluate_classical
from src.dataset import load_dataset
from src.metrics import calculate_classification_metrics
from src.quantum_models import QuantumClassifier


def main():
    print("=== Phase 2: Tuned Non-Linear Classical Baselines vs. 2-Qubit VQC ===")
    seeds = [11, 22, 33, 44, 55]
    results = {"single_seed_42": {}, "multi_seed_evaluation": {"seeds": seeds, "models": {}}}

    # Seed 42 single run
    X_train, X_test, y_train, y_test = load_dataset(random_state=42)
    for name, model in get_classical_candidate_models(random_state=42).items():
        _, m = train_and_evaluate_classical(model, X_train, X_test, y_train, y_test)
        results["single_seed_42"][name] = m
        print(f"[Seed 42] {name:38s} Acc: {m['accuracy']:.4f} | Time: {m['training_time_seconds']*1000:7.2f} ms")

    vqc = QuantumClassifier(maxiter=100, random_state=42)
    t0 = perf_counter()
    vqc.fit(X_train, y_train)
    vqc_time = perf_counter() - t0
    vqc_metrics = calculate_classification_metrics(y_test, vqc.predict(X_test))
    vqc_metrics["training_time_seconds"] = float(vqc_time)
    results["single_seed_42"]["vqc_quantum_classifier"] = vqc_metrics
    print(f"[Seed 42] {'vqc_quantum_classifier':38s} Acc: {vqc_metrics['accuracy']:.4f} | Time: {vqc_time*1000:7.2f} ms")

    # 5-Seed Statistical Evaluation
    model_names = list(get_classical_candidate_models(42).keys()) + ["vqc_quantum_classifier"]
    acc_tracker = {name: [] for name in model_names}
    time_tracker = {name: [] for name in model_names}

    for seed in seeds:
        X_tr, X_te, y_tr, y_te = load_dataset(random_state=seed)
        for name, model in get_classical_candidate_models(random_state=seed).items():
            _, m = train_and_evaluate_classical(model, X_tr, X_te, y_tr, y_te)
            acc_tracker[name].append(m["accuracy"])
            time_tracker[name].append(m["training_time_seconds"])

        q = QuantumClassifier(maxiter=100, random_state=seed)
        t0 = perf_counter()
        q.fit(X_tr, y_tr)
        qt = perf_counter() - t0
        qm = calculate_classification_metrics(y_te, q.predict(X_te))
        acc_tracker["vqc_quantum_classifier"].append(qm["accuracy"])
        time_tracker["vqc_quantum_classifier"].append(qt)

    print("\n--- 5-Seed Summary ---")
    for name in model_names:
        mean_acc = float(np.mean(acc_tracker[name]))
        std_acc = float(np.std(acc_tracker[name]))
        mean_t = float(np.mean(time_tracker[name]))
        results["multi_seed_evaluation"]["models"][name] = {
            "accuracy_mean": mean_acc,
            "accuracy_std": std_acc,
            "training_time_mean_seconds": mean_t,
        }
        print(f"{name:38s} Mean Acc: {mean_acc:.4f} +/- {std_acc:.4f} | Mean Time: {mean_t*1000:7.2f} ms")

    out_path = REPO_ROOT / "results" / "phase2_tuned_classical.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
