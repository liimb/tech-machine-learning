import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin


class GradientRidgeLR(BaseEstimator, RegressorMixin):

    def __init__(self, alpha=1.0, lr=1e-4, n_iters=1000, tol=1e-2):
        self.alpha = alpha
        self.lr = lr
        self.n_iters = n_iters
        self.tol = tol

    def fit(self, X, y):
        np.random.seed(42)

        n_samples, n_features = X.shape

        self.weights = np.random.uniform(-0.1, 0.1, n_features)
        self.bias = 0

        prev_loss = float("inf")

        for _ in range(self.n_iters):
            y_pred = X @ self.weights + self.bias
            error = y_pred - y

            loss = np.mean(error**2) + self.alpha * np.sum(self.weights**2)

            if abs(prev_loss - loss) < self.tol:
                break

            prev_loss = loss

            dw = (2 / n_samples) * (X.T @ error) + 2 * self.alpha * self.weights
            db = (2 / n_samples) * np.sum(error)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

        return self

    def predict(self, X):
        return X @ self.weights + self.bias
