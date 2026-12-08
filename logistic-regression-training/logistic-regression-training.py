import numpy as np

def _sigmoid(z: np.ndarray) -> np.ndarray:
    """
    Returns elementwise sigmoid values.
    """
    return np.where(z >= 0, 1/(1+np.exp(-z)), np.exp(z)/(1+np.exp(z)))

def train_logistic_regression(X: np.ndarray, y: np.ndarray, lr: float = 0.1, steps: int = 1000) -> tuple[np.ndarray, float]:
    """
    Returns the trained weights and bias as (w, b).
    """

    n_samples, n_features = X.shape

    w = np.zeros(n_features)
    b = 0.0

    # Step 2: Training loop
    for i in range(steps):

        # Step 3: Calculate linear output
        z = np.dot(X, w) + b

        # Step 4: Calculate predicted probability
        p = _sigmoid(z)

        # Step 5: Calculate gradients
        dw = np.dot(X.T, (p - y)) / n_samples
        db = np.mean(p - y)

        # Step 6: Update weights and bias
        w = w - lr * dw
        b = b - lr * db
    # Write code here
    return w, b
    pass