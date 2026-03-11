import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from collections import Counter


class KNN(BaseEstimator, ClassifierMixin):
    def __init__(self, n_neighbors=5, metric="euclidean"):
        self.n_neighbors = n_neighbors
        self.metric = metric

    def fit(self, X, y):
        self.X_train = np.array(X)
        self.y_train = np.array(y)
        return self

    def _distance(self, a, b):
        if self.metric == "euclidean":
            return np.sqrt(np.sum((a - b) ** 2))
        elif self.metric == "manhattan":
            return np.sum(np.abs(a - b))
        elif self.metric == "cosine":
            return 1 - np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        else:
            raise ValueError(f"Unknown metric: {self.metric}")

    def predict(self, X):
        X = np.array(X)
        predictions = []

        for x in X:
            distances = [self._distance(x, x_train) for x_train in self.X_train]

            k_indices = np.argsort(distances)[: self.n_neighbors]
            k_labels = self.y_train[k_indices]

            most_common = Counter(k_labels).most_common(1)[0][0]
            predictions.append(most_common)

        return np.array(predictions)

    def predict_proba(self, X):
        X = np.array(X)
        probabilities = []
        classes = np.unique(self.y_train)

        for x in X:
            distances = [self._distance(x, x_train) for x_train in self.X_train]
            k_indices = np.argsort(distances)[: self.n_neighbors]
            k_labels = self.y_train[k_indices]

            proba = []
            for c in classes:
                proba.append(np.sum(k_labels == c) / self.n_neighbors)
            probabilities.append(proba)

        return np.array(probabilities)
