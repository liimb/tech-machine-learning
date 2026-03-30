import numpy as np
from sklearn.base import BaseEstimator
from sklearn.tree import DecisionTreeRegressor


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
        self.K = None

    def _softmax(self, F):
        F = F - np.max(F, axis=1, keepdims=True)
        exp_F = np.exp(F)
        return exp_F / np.sum(exp_F, axis=1, keepdims=True)

    def fit(self, X, y):
        n_samples = X.shape[0]
        self.trees = []

        if self.task == "regression":
            self.init_prediction = np.mean(y)
            F = np.full(n_samples, self.init_prediction)

            for _ in range(self.n_estimators):
                residual = y - F
                tree = DecisionTreeRegressor(max_depth=self.max_depth)
                tree.fit(X, residual)
                F += self.learning_rate * tree.predict(X)
                self.trees.append(tree)

        elif self.task == "classification":
            self.K = int(np.max(y) + 1)
            Y = np.zeros((n_samples, self.K))
            Y[np.arange(n_samples), y.astype(int)] = 1

            class_prior = np.mean(Y, axis=0)
            self.init_prediction = np.log(class_prior + 1e-12)
            F = np.tile(self.init_prediction, (n_samples, 1))

            for _ in range(self.n_estimators):
                P = self._softmax(F)
                gradient = Y - P

                current_iter_trees = []
                for k in range(self.K):
                    tree = DecisionTreeRegressor(max_depth=self.max_depth)
                    tree.fit(X, gradient[:, k])
                    F[:, k] += self.learning_rate * tree.predict(X)
                    current_iter_trees.append(tree)
                self.trees.append(current_iter_trees)

        return self

    def predict_proba(self, X):
        if self.task != "classification":
            raise ValueError("predict_proba available only for classification")

        n_samples = X.shape[0]
        F = np.tile(self.init_prediction, (n_samples, 1))

        for m in range(self.n_estimators):
            for k in range(self.K):
                F[:, k] += self.learning_rate * self.trees[m][k].predict(X)
        return self._softmax(F)

    def predict(self, X):
        n_samples = X.shape[0]

        if self.task == "regression":
            F = np.full(n_samples, self.init_prediction)
            for tree in self.trees:
                F += self.learning_rate * tree.predict(X)
            return F

        else:
            return np.argmax(self.predict_proba(X), axis=1)
