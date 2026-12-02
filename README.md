# Quantum vs. Classical Machine Learning: Empirical Benchmark & Expressivity Audit

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E?logo=scikit-learn&logoColor=white)](https://scikit-learn.org/)
[![Qiskit](https://img.shields.io/badge/Qiskit-1.0%2B-6929C4?logo=qiskit&logoColor=white)](https://www.ibm.com/quantum/qiskit)
[![License: MIT](https://img.shields.io/badge/License-MIT-10B981.svg)](LICENSE)

> **An end-to-end supervised learning benchmark auditing Variational Quantum Classifiers (VQCs) against hyperparameter-tuned classical non-linear baselines under a strict zero-leakage evaluation protocol.**

---

## 🎯 Project Motivation & Engineering Problem

A common pitfall in Quantum Machine Learning (QML) literature is benchmarking an inherently non-linear parameterized quantum circuit against an untuned linear classical baseline (e.g., vanilla Logistic Regression) on non-linear data, and mistaking basic non-linear curve-fitting for *"quantum advantage."*

This project implements a **rigorous, reproducible ML evaluation pipeline** to answer two core engineering questions:
1. **Fair Baseline Audit:** How does a 2-qubit Variational Quantum Classifier (VQC) perform when benchmarked against properly tuned non-linear classical models (**Polynomial Logistic Regression** and **5-Fold Cross-Validated RBF Kernel SVM**)?
2. **Expressivity vs. Compute Trade-off:** Can enhanced quantum architectures (**Data Re-Uploading**, **Strongly Entangling Layers**, **ZZFeatureMap**) match a Tuned RBF SVM on non-linear decision boundaries, and at what computational cost?

---

## 🏗️ End-to-End ML Pipeline Architecture

```mermaid
flowchart LR
    A["make_moons Dataset<br/>(200 samples, noise=0.15)"] --> B["75/25 Stratified Split<br/>(150 Train / 50 Test)"]
    B --> C["Zero-Leakage StandardScaler<br/>(Fit strictly on Train split)"]
    C --> D["Phase 1: Linear LogReg<br/>vs. 2-Qubit VQC"]
    C --> E["Phase 2: Tuned Classical<br/>(Poly LR & 5-Fold CV RBF SVM)"]
    C --> F["Phase 3: Quantum Expressivity<br/>(DRU-VQC, SEL-VQC, ZZFeatureMap)"]
    D --> G["Multi-Seed Audit (5 Seeds)<br/>Metrics + Latency + Boundaries"]
    E --> G
    F --> G
```

### Core ML Engineering Practices Enforced
- **Zero-Leakage Preprocessing:** `StandardScaler` is fitted strictly on the 150-sample training fold before transforming the 50-sample held-out test fold.
- **Hyperparameter Tuning & Cross-Validation:** Classical baselines are systematically tuned via 5-fold `GridSearchCV` (optimizing regularization $C$ and RBF kernel $\gamma$).
- **Loss Function & Optimization:** Quantum circuits are trained end-to-end by minimizing **Binary Cross-Entropy (BCE)** loss using the SciPy **L-BFGS-B** quasi-Newton optimizer.
- **Overfitting & Selection Bias Control:** Every model is audited across **5 independent random seeds** (`11, 22, 33, 44, 55`) reporting `mean ± std` alongside single-seed (`42`) diagnostics.

---

## 📊 Experimental Results & Visual Evidence

### Phase 1: The "Lucky Seed" Trap (Linear Baseline vs. 2-Qubit VQC)
On a single random split (`seed=42`), the 2-qubit VQC (3 parameters, $R_Y$ angle encoding + CNOT entanglement) edged out linear Logistic Regression (**92.0%** vs. **90.0%**). However, evaluating across **5 independent seeds** exposed that single-seed performance was a statistical artifact—linear Logistic Regression proved more stable (**85.6% ± 2.6%** vs. **81.6% ± 2.6%**) while training **~370× faster**.

<p align="center">
  <img src="figures/model_performance.png" alt="Phase 1 Model Performance" width="48%"/>
  <img src="figures/runtime_comparison.png" alt="Phase 1 Runtime Comparison" width="48%"/>
</p>

---

### Phase 2: Benchmarking Against Tuned Non-Linear Classical Baselines
Following external peer review (*"Did you tune the classical baseline as hard as the circuit?"*), we introduced non-linear feature engineering (**Polynomial Degree 2 & 3**) and kernel methods (**5-Fold CV GridSearch RBF SVM**).

| Model Architecture | Seed 42 Acc | 5-Seed Mean Acc | Mean Train Time | Key Observation |
| :--- | :---: | :---: | :---: | :--- |
| Linear Logistic Regression | 90.0% | 85.6% ± 2.6% | 34.6 ms | Linear hyperplane underfits crescents |
| Baseline 2-Qubit VQC (3 params) | 92.0% | 81.6% ± 2.6% | 2,803.6 ms | High variance & slow simulation |
| Polynomial LogReg (Degree 3) | **98.0%** | 92.8% ± 2.3% | 70.6 ms | Cubic features capture crescent curve |
| **Tuned RBF Kernel SVM (5-Fold CV)** | **98.0%** | **96.4% ± 2.6%** | **5.7 ms (default)** | **+14.8% higher accuracy & ~490× faster** |

<p align="center">
  <img src="figures/tuned_classical_decision_boundaries.png" alt="Phase 2 Decision Boundaries" width="56%"/>
  <img src="figures/tuned_classical_performance.png" alt="Phase 2 Multi-Seed Performance" width="41%"/>
</p>

---

### Phase 3: Quantum Circuit Expressivity Benchmark (Can Quantum Match RBF SVM?)
To test whether quantum circuits can match the **96.4% 5-seed bar** set by Tuned RBF SVM, we implemented and evaluated three expressive quantum architectures:
1. **Data Re-Uploading VQC (`DRU-VQC`):** Interleaves data re-encoding $R_Y(x)$ between variational layers to expand Fourier frequency bandwidth.
2. **Strongly Entangling VQC (`SEL-VQC`):** Scales width to **4 qubits** with $R_X, R_Y, R_Z$ rotations and circular CNOT entanglement (24 parameters).
3. **Standard Qiskit `ZZFeatureMap` VQC:** Off-the-shelf 2nd-order Pauli feature map paired with `RealAmplitudes` ansatz (8 parameters).

| Model Architecture | Trainable Params | Seed 42 Acc | 5-Seed Mean Acc | Mean Train Time |
| :--- | :---: | :---: | :---: | :---: |
| **Tuned RBF Kernel SVM (Bar)** | — | **98.0%** | **96.4% ± 2.6%** | **0.006 s** |
| **DRU-VQC (`reps=3`)** ★ | **9** | **98.0%** | **94.4% ± 3.0%** | 18.2 s |
| Strongly Entangling VQC (4q, 2 layers) | 24 | 88.0% | 86.4% ± 2.6% | 122.8 s |
| Baseline 2-Qubit VQC | 3 | 92.0% | 81.6% ± 2.6% | 1.9 s |
| DRU-VQC (`reps=2`) | 6 | 76.0% | 80.8% ± 2.3% | 9.6 s |
| Standard `ZZFeatureMap` VQC | 8 | 56.0% | 50.4% ± 6.5% | 11.4 s |

<p align="center">
  <img src="figures/circuit_expressivity_decision_boundaries.png" alt="Phase 3 Decision Boundaries" width="56%"/>
  <img src="figures/circuit_expressivity_parameter_tradeoff.png" alt="Phase 3 Parameter Trade-off" width="41%"/>
</p>

---

## 💡 Key Engineering & Scientific Findings

1. **Expressivity Depth Beats Qubit Width:** A 2-qubit **Data Re-Uploading VQC (`reps=3`, 9 parameters)** matched Tuned RBF SVM at **98.0%** on Seed 42 (**94.4% ± 3.0%** 5-seed mean). Meanwhile, scaling to a 4-qubit Strongly Entangling circuit (**24 parameters**) dropped accuracy to **86.4%** and inflated training time to **122.8 seconds** due to over-parameterization.
2. **Sharp Spectral Expressivity Threshold:** `DRU-VQC (reps=2)` with 6 parameters plateaued at **80.8%**, whereas adding a third re-uploading block (`reps=3`, 9 parameters) unlocked sufficient Fourier harmonics to curve cleanly along both interleaved crescents.
3. **Inductive Bias Failure of Standard `ZZFeatureMap`:** The textbook `ZZFeatureMap` collapsed to **50.4% ± 6.5%** (random guessing) because its rigid periodic phase interference grids cannot conform to crescent topologies without custom coordinate scaling.
4. **Classical Kernel Efficiency Dominates:** Even when quantum expressivity matches classical accuracy (98.0%), classical Tuned RBF SVM trains in **milliseconds (~3,000× faster)** than ideal statevector simulation.

---

## 🚀 Quickstart & Reproducibility

### 1. Setup Environment
```bash
git clone https://github.com/bs-bhadauria/quantum-classical-ml-benchmark.git
cd quantum-classical-ml-benchmark
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Automated Tests
Verify zero-leakage preprocessing, metric calculations, and model fit/predict interfaces:
```bash
pytest -v
```

### 3. Reproduce Benchmark Phases
```bash
python scripts/run_phase1_baseline.py
python scripts/run_phase2_tuned_classical.py
python scripts/run_phase3_expressivity.py
```

---

## 📁 Repository Structure

```text
├── src/
│   ├── dataset.py               # Stratified make_moons generator & zero-leakage StandardScaler
│   ├── classical_models.py      # Linear, Polynomial LR, & 5-Fold GridSearch Tuned RBF SVM
│   ├── quantum_models.py        # Baseline VQC, DRU-VQC, Strongly Entangling VQC, ZZFeatureMap VQC
│   └── metrics.py               # Accuracy, Precision, Recall, F1-Score evaluation utilities
├── scripts/
│   ├── run_phase1_baseline.py
│   ├── run_phase2_tuned_classical.py
│   └── run_phase3_expressivity.py
├── tests/
│   └── test_pipeline.py         # Automated pytest suite
├── results/                     # Saved JSON benchmark logs
├── figures/                     # High-resolution decision boundaries & performance plots
├── requirements.txt
└── README.md
```

---

## 👤 Author & Acknowledgements

**Bhoopendra Singh Bhadauria**  
Department of Computer Science & Engineering, Central University of Haryana  
*Supervised by Dr. Vishal Passricha & Dr. Vipin Kumar*  
*External Peer Review Inspiration: James W. Niu (Senior AI Engineer)*
