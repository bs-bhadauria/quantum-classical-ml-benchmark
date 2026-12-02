"""Zero-leakage dataset generation and preprocessing pipeline."""

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_dataset(
    n_samples: int = 200,
    noise: float = 0.15,
    test_size: float = 0.25,
    random_state: int = 42,
):
    """Generate a reproducible stratified binary classification dataset.

    Applies StandardScaler strictly on the training split to prevent data leakage.
    """
    X, y = make_moons(
        n_samples=n_samples,
        noise=noise,
        random_state=random_state,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    # Zero-leakage normalization: fit scaler only on training data
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test
