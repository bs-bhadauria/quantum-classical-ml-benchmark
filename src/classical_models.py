"""Classical ML baselines: Linear, Polynomial, and 5-Fold GridSearch Tuned RBF SVM."""

from time import perf_counter
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVC

from src.metrics import calculate_classification_metrics


def get_classical_candidate_models(random_state: int = 42):
    """Return dictionary of classical ML models for fair benchmarking."""
    return {
        "linear_logistic_regression": LogisticRegression(
            C=1.0, random_state=random_state, max_iter=1000
        ),
        "polynomial_degree_2_logistic_regression": Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("clf", LogisticRegression(C=1.0, random_state=random_state, max_iter=1000)),
        ]),
        "polynomial_degree_3_logistic_regression": Pipeline([
            ("poly", PolynomialFeatures(degree=3, include_bias=False)),
            ("clf", LogisticRegression(C=1.0, random_state=random_state, max_iter=1000)),
        ]),
        "tuned_polynomial_degree_3": GridSearchCV(
            Pipeline([
                ("poly", PolynomialFeatures(degree=3, include_bias=False)),
                ("clf", LogisticRegression(random_state=random_state, max_iter=1000)),
            ]),
            param_grid={"clf__C": [0.1, 1.0, 10.0, 100.0]},
            cv=5,
        ),
        "rbf_svm_default": SVC(
            kernel="rbf", C=1.0, gamma="scale", random_state=random_state
        ),
        "tuned_rbf_svm": GridSearchCV(
            SVC(kernel="rbf", random_state=random_state),
            param_grid={
                "C": [0.5, 1.0, 5.0, 10.0],
                "gamma": ["scale", "auto", 0.1, 0.5, 1.0],
            },
            cv=5,
        ),
    }


def train_and_evaluate_classical(model, X_train, X_test, y_train, y_test):
    """Fit a classical model, profile latency, and compute test metrics."""
    start_train = perf_counter()
    model.fit(X_train, y_train)
    training_time = perf_counter() - start_train

    start_infer = perf_counter()
    predictions = model.predict(X_test)
    inference_time = perf_counter() - start_infer

    metrics = calculate_classification_metrics(y_test, predictions, zero_division=0)
    metrics["training_time_seconds"] = float(training_time)
    metrics["inference_time_seconds"] = float(inference_time)

    if isinstance(model, GridSearchCV):
        metrics["best_params"] = {
            k: (v if not hasattr(v, "__name__") else v.__name__)
            for k, v in model.best_params_.items()
        }
        metrics["best_cv_score"] = float(model.best_score_)

    return model, metrics
