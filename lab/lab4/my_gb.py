import numpy as np
from sklearn.base import BaseEstimator
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


class MyGradientBoosting(BaseEstimator):
    def __init__(
        self, n_estimators=100, learning_rate=0.1, max_depth=3, task="regression"
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.task = task
        self.trees = []
        self.init_prediction = None

    def _sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def fit(self, X, y):
        self.trees = []

        if self.task == "regression":
            self.init_prediction = np.mean(y)
            y_pred = np.full(len(y), self.init_prediction)

        elif self.task == "classification":
            p = np.clip(np.mean(y), 1e-5, 1 - 1e-5)
            self.init_prediction = np.log(p / (1 - p))
            y_pred = np.full(len(y), self.init_prediction)

        for _ in range(self.n_estimators):

            if self.task == "regression":
                residuals = y - y_pred

            elif self.task == "classification":
                p = self._sigmoid(y_pred)
                residuals = y - p

            if self.task == "regression":
                tree = DecisionTreeRegressor(max_depth=self.max_depth)
            elif self.task == "classification":
                tree = DecisionTreeClassifier(max_depth=self.max_depth)

            tree.fit(X, residuals)

            update = tree.predict(X)
            y_pred += self.learning_rate * update

            self.trees.append(tree)

        return self

    def predict(self, X):
        y_pred = np.full(X.shape[0], self.init_prediction)

        for tree in self.trees:
            y_pred += self.learning_rate * tree.predict(X)

        if self.task == "regression":
            return y_pred

        elif self.task == "classification":
            probs = self._sigmoid(y_pred)
            return (probs >= 0.5).astype(int)

    def predict_proba(self, X):
        if self.task != "classification":
            raise ValueError("Only for classification")

        y_pred = np.full(X.shape[0], self.init_prediction)

        for tree in self.trees:
            y_pred += self.learning_rate * tree.predict(X)

        probs = self._sigmoid(y_pred)
        return np.vstack([1 - probs, probs]).T
