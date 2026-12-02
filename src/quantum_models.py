"""Variational Quantum Classifier (VQC) architectures implemented with Qiskit Statevector.

Includes:
  1. QuantumClassifier     — Baseline 2-qubit VQC (3 trainable parameters).
  2. DataReUploadingVQC    — Interleaved feature re-uploading VQC (universal approximator).
  3. StronglyEntanglingVQC — 4-qubit circuit with Rx/Ry/Rz rotations and circular CNOTs.
  4. ZZFeatureMapVQC       — Standard Qiskit ZZFeatureMap + RealAmplitudes ansatz.
"""

import numpy as np
from scipy.optimize import minimize
from qiskit import QuantumCircuit
from qiskit.circuit.library import real_amplitudes, zz_feature_map
from qiskit.quantum_info import Statevector


def _bce_loss(predict_fn, X, y, params):
    """Binary cross-entropy loss function."""
    probs = np.array([predict_fn(x, params) for x in X])
    probs = np.clip(probs, 1e-7, 1 - 1e-7)
    return -np.mean(y * np.log(probs) + (1 - y) * np.log(1 - probs))


def _p1_from_circuit(circuit):
    """Return P(qubit-0 == |1>) from a Qiskit Statevector simulation."""
    state = Statevector.from_instruction(circuit)
    probs = state.probabilities()
    # Little-endian basis indexing: qubit-0 is |1> at odd indices
    return float(sum(probs[i] for i in range(1, len(probs), 2)))


def _fit_model(predict_fn, n_params, X, y, maxiter, random_state):
    """Shared SciPy L-BFGS-B optimization loop."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=int)

    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError("X must have exactly two features per sample.")
    if len(X) != len(y) or len(X) == 0:
        raise ValueError("X and y must have equal, nonzero lengths.")
    if not np.all(np.isin(y, [0, 1])) or len(np.unique(y)) != 2:
        raise ValueError("Training labels must contain both classes: 0 and 1.")

    x0 = np.random.default_rng(random_state).uniform(-np.pi, np.pi, size=n_params)
    return minimize(
        lambda p: _bce_loss(predict_fn, X, y, p),
        x0=x0,
        method="L-BFGS-B",
        options={"maxiter": maxiter},
    )


class QuantumClassifier:
    """Baseline 2-qubit Variational Quantum Classifier (3 parameters)."""

    def __init__(self, maxiter: int = 100, random_state: int = 42):
        self.maxiter = maxiter
        self.random_state = random_state
        self.n_params = 3
        self.params_ = None
        self.optimization_result_ = None

    @staticmethod
    def build_circuit(x, params):
        circuit = QuantumCircuit(2)
        circuit.ry(float(x[0]), 0)
        circuit.ry(float(x[1]), 1)
        circuit.ry(float(params[0]), 0)
        circuit.ry(float(params[1]), 1)
        circuit.cx(1, 0)
        circuit.ry(float(params[2]), 0)
        return circuit

    @classmethod
    def probability_one(cls, x, params):
        return _p1_from_circuit(cls.build_circuit(x, params))

    def fit(self, X, y):
        result = _fit_model(
            self.probability_one, self.n_params, X, y, self.maxiter, self.random_state
        )
        self.params_ = result.x
        self.optimization_result_ = result
        return self

    def predict_proba(self, X):
        if self.params_ is None:
            raise RuntimeError("Call fit() before making predictions.")
        X = np.asarray(X, dtype=float)
        p1 = np.array([self.probability_one(x, self.params_) for x in X])
        return np.column_stack((1 - p1, p1))

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class DataReUploadingVQC:
    """Data Re-Uploading VQC interleaving feature encoding and variational layers."""

    def __init__(self, reps: int = 3, maxiter: int = 100, random_state: int = 42):
        self.reps = reps
        self.maxiter = maxiter
        self.random_state = random_state
        self.n_params = reps * 3
        self.params_ = None
        self.optimization_result_ = None

    @staticmethod
    def build_circuit(x, params, reps: int = 3):
        circuit = QuantumCircuit(2)
        for r in range(reps):
            circuit.ry(float(x[0]), 0)
            circuit.ry(float(x[1]), 1)
            circuit.ry(float(params[r * 3 + 0]), 0)
            circuit.ry(float(params[r * 3 + 1]), 1)
            circuit.cx(1, 0)
            circuit.ry(float(params[r * 3 + 2]), 0)
        return circuit

    def probability_one(self, x, params):
        return _p1_from_circuit(self.build_circuit(x, params, reps=self.reps))

    def fit(self, X, y):
        result = _fit_model(
            self.probability_one, self.n_params, X, y, self.maxiter, self.random_state
        )
        self.params_ = result.x
        self.optimization_result_ = result
        return self

    def predict_proba(self, X):
        if self.params_ is None:
            raise RuntimeError("Call fit() before predict_proba().")
        X = np.asarray(X, dtype=float)
        p1 = np.array([self.probability_one(x, self.params_) for x in X])
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class StronglyEntanglingVQC:
    """4-qubit Strongly Entangling VQC with Rx/Ry/Rz rotations and circular CNOTs."""

    N_QUBITS = 4

    def __init__(self, n_layers: int = 2, maxiter: int = 60, random_state: int = 42):
        self.n_layers = n_layers
        self.maxiter = maxiter
        self.random_state = random_state
        self.n_params = 3 * self.N_QUBITS * n_layers
        self.params_ = None
        self.optimization_result_ = None

    @classmethod
    def build_circuit(cls, x, params, n_layers: int = 2):
        circuit = QuantumCircuit(cls.N_QUBITS)
        circuit.ry(float(x[0]), 0)
        circuit.ry(float(x[1]), 1)
        circuit.ry(float(x[0]), 2)
        circuit.ry(float(x[1]), 3)

        idx = 0
        for _ in range(n_layers):
            for q in range(cls.N_QUBITS):
                circuit.rx(float(params[idx]), q)
                circuit.ry(float(params[idx + 1]), q)
                circuit.rz(float(params[idx + 2]), q)
                idx += 3
            for q in range(cls.N_QUBITS):
                circuit.cx(q, (q + 1) % cls.N_QUBITS)
        return circuit

    def probability_one(self, x, params):
        return _p1_from_circuit(self.build_circuit(x, params, n_layers=self.n_layers))

    def fit(self, X, y):
        result = _fit_model(
            self.probability_one, self.n_params, X, y, self.maxiter, self.random_state
        )
        self.params_ = result.x
        self.optimization_result_ = result
        return self

    def predict_proba(self, X):
        if self.params_ is None:
            raise RuntimeError("Call fit() before predict_proba().")
        X = np.asarray(X, dtype=float)
        p1 = np.array([self.probability_one(x, self.params_) for x in X])
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class ZZFeatureMapVQC:
    """Standard Qiskit ZZFeatureMap + RealAmplitudes variational classifier."""

    N_QUBITS = 2

    def __init__(
        self,
        feature_map_reps: int = 2,
        ansatz_reps: int = 3,
        maxiter: int = 80,
        random_state: int = 42,
    ):
        self.feature_map_reps = feature_map_reps
        self.ansatz_reps = ansatz_reps
        self.maxiter = maxiter
        self.random_state = random_state

        self._fm_template = zz_feature_map(
            feature_dimension=self.N_QUBITS, reps=feature_map_reps
        )
        self._ans_template = real_amplitudes(
            num_qubits=self.N_QUBITS, reps=ansatz_reps
        )
        self._fm_params = list(self._fm_template.parameters)
        self._ans_params = list(self._ans_template.parameters)
        self.n_params = len(self._ans_params)
        self._full_template = self._fm_template.compose(self._ans_template)

        self.params_ = None
        self.optimization_result_ = None

    def _bind_circuit(self, x, params):
        fm_values = {p: float(x[i % len(x)]) for i, p in enumerate(self._fm_params)}
        ans_values = {p: float(params[i]) for i, p in enumerate(self._ans_params)}
        return self._full_template.assign_parameters({**fm_values, **ans_values})

    def probability_one(self, x, params):
        return _p1_from_circuit(self._bind_circuit(x, params))

    def fit(self, X, y):
        result = _fit_model(
            self.probability_one, self.n_params, X, y, self.maxiter, self.random_state
        )
        self.params_ = result.x
        self.optimization_result_ = result
        return self

    def predict_proba(self, X):
        if self.params_ is None:
            raise RuntimeError("Call fit() before predict_proba().")
        X = np.asarray(X, dtype=float)
        p1 = np.array([self.probability_one(x, self.params_) for x in X])
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)
