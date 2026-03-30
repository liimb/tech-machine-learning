import numpy as np
from graphviz import Digraph
from sklearn.base import BaseEstimator


class DecisionTreeCART(BaseEstimator):
    def __init__(self, max_depth=None, min_samples_split=2, task="classification"):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.task = task
        self.tree = None

    class Node:
        def __init__(
            self, feature=None, threshold=None, left=None, right=None, value=None
        ):
            self.feature = feature
            self.threshold = threshold
            self.left = left
            self.right = right
            self.value = value

    def fit(self, X, y, feature_names=None):
        X = np.array(X)
        y = np.array(y)

        self.feature_names_ = feature_names

        self.n_classes_ = len(set(y)) if self.task == "classification" else None
        self.tree = self._build_tree(X, y, depth=0)
        return self

    def predict(self, X):
        X = np.array(X)
        return np.array([self._predict_sample(x, self.tree) for x in X])

    def _predict_sample(self, x, node):
        if node.value is not None:
            return node.value

        if x[node.feature] <= node.threshold:
            return self._predict_sample(x, node.left)
        else:
            return self._predict_sample(x, node.right)

    def _build_tree(self, X, y, depth):
        n_samples, n_features = X.shape

        if (
            (self.max_depth is not None and depth >= self.max_depth)
            or n_samples < self.min_samples_split
            or len(set(y)) == 1
        ):
            leaf_value = self._leaf_value(y)
            return self.Node(value=leaf_value)

        best_feature, best_threshold = self._best_split(X, y, n_features)

        if best_feature is None:
            return self.Node(value=self._leaf_value(y))

        left_idx = X[:, best_feature] <= best_threshold
        right_idx = X[:, best_feature] > best_threshold

        left = self._build_tree(X[left_idx], y[left_idx], depth + 1)
        right = self._build_tree(X[right_idx], y[right_idx], depth + 1)

        return self.Node(best_feature, best_threshold, left, right)

    def _best_split(self, X, y, n_features):
        best_score = float("inf")
        best_feature, best_threshold = None, None

        for feature in range(n_features):
            n_bins = 20
            thresholds = np.percentile(X[:, feature], np.linspace(5, 95, n_bins))

            for threshold in thresholds:
                left_idx = X[:, feature] <= threshold
                right_idx = X[:, feature] > threshold

                if len(y[left_idx]) == 0 or len(y[right_idx]) == 0:
                    continue

                score = self._split_score(y[left_idx], y[right_idx])

                if score < best_score:
                    best_score = score
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold

    def _split_score(self, left_y, right_y):
        n = len(left_y) + len(right_y)

        if self.task == "classification":
            return (len(left_y) / n) * self._gini(left_y) + (
                len(right_y) / n
            ) * self._gini(right_y)
        else:
            return (len(left_y) / n) * self._mse(left_y) + (
                len(right_y) / n
            ) * self._mse(right_y)

    def _gini(self, y):
        classes, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return 1 - np.sum(probs**2)

    def _mse(self, y):
        return np.mean((y - np.mean(y)) ** 2)

    def _leaf_value(self, y):
        if self.task == "classification":
            return np.bincount(y).argmax()
        else:
            return np.mean(y)

    def plot_tree(self):
        dot = Digraph()
        self._add_nodes(dot, self.tree)
        return dot

    def _add_nodes(self, dot, node, parent=None, edge_label=""):
        node_id = str(id(node))

        if node.value is not None:
            label = (
                f"value = {node.value:.3f}"
                if isinstance(node.value, float)
                else f"value = {node.value}"
            )
        else:
            if self.feature_names_ is not None:
                feature_name = self.feature_names_[node.feature]
            else:
                feature_name = f"X[{node.feature}]"

            label = f"{feature_name} <= {node.threshold:.3f}"

        dot.node(node_id, label)

        if parent is not None:
            dot.edge(parent, node_id, label=edge_label)

        if node.left:
            self._add_nodes(dot, node.left, node_id, "True")
        if node.right:
            self._add_nodes(dot, node.right, node_id, "False")
