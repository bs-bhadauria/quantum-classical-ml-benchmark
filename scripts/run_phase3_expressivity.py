"""Phase 3: Quantum Circuit Expressivity Benchmark (DRU-VQC, SEL-VQC, ZZFeatureMap) vs. Tuned RBF SVM."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.dataset import load_dataset
from src.metrics import calculate_classification_metrics
from src.quantum_models import (
    DataReUploadingVQC,
    QuantumClassifier,
    StronglyEntanglingVQC,
    ZZFeatureMapVQC,
)


def evaluate_quantum(model, X_train, X_test, y_train, y_test):
    t0 = perf_counter()
    model.fit(X_train, y_train)
    train_time = perf_counter() - t0

    t0 = perf_counter()
    preds = model.predict(X_test)
    infer_time = perf_counter() - t0

    metrics = calculate_classification_metrics(y_test, preds)
    metrics["training_time_seconds"] = float(train_time)
    metrics["inference_time_seconds"] = float(infer_time)
    metrics["n_params"] = int(model.n_params)
    metrics["optimizer_success"] = bool(model.optimization_result_.success)
    return metrics


def main():
    print("=== Phase 3: Quantum Circuit Expressivity Benchmark ===")
    seeds = [11, 22, 33, 44, 55]

    factories = {
        "original_vqc_2q_3p": lambda s: QuantumClassifier(maxiter=100, random_state=s),
        "dru_vqc_reps2_6p": lambda s: DataReUploadingVQC(reps=2, maxiter=80, random_state=s),
        "dru_vqc_reps3_9p": lambda s: DataReUploadingVQC(reps=3, maxiter=100, random_state=s),
        "sel_vqc_4q_2layers_24p": lambda s: StronglyEntanglingVQC(n_layers=2, maxiter=60, random_state=s),
        "zz_vqc_fm2_ans3_8p": lambda s: ZZFeatureMapVQC(feature_map_reps=2, ansatz_reps=3, maxiter=80, random_state=s),
    }

    acc_tracker = {k: [] for k in factories}
    time_tracker = {k: [] for k in factories}

    for seed in seeds:
        X_tr, X_te, y_tr, y_te = load_dataset(random_state=seed)
        print(f"\n--- Seed {seed} ---")
        for name, factory in factories.items():
            m = evaluate_quantum(factory(seed), X_tr, X_te, y_tr, y_te)
            acc_tracker[name].append(m["accuracy"])
            time_tracker[name].append(m["training_time_seconds"])
            print(f"  {name:25s} Acc: {m['accuracy']:.4f} | Time: {m['training_time_seconds']:.2f}s")

    summary = {}
    print("\n--- 5-Seed Summary ---")
    for name in factories:
        mean_acc = float(np.mean(acc_tracker[name]))
        std_acc = float(np.std(acc_tracker[name]))
        mean_t = float(np.mean(time_tracker[name]))
        summary[name] = {
            "accuracy_mean": mean_acc,
            "accuracy_std": std_acc,
            "training_time_mean_seconds": mean_t,
        }
        print(f"{name:25s} Mean Acc: {mean_acc:.4f} +/- {std_acc:.4f} | Mean Time: {mean_t:.2f}s")

    out_path = REPO_ROOT / "results" / "phase3_expressivity.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"seeds": seeds, "models": summary}, f, indent=2)
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
