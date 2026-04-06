import numpy as np
import random
import math


class MyKMeans:
    def __init__(self, n_clusters=3, max_iter=100, tol=1e-4):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.centroids = None

    def _euclidean_distance(self, a, b):
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    def _init_centroids(self, X):
        self.centroids = np.array(random.sample(list(X), self.n_clusters))

    def _assign_clusters(self, X):
        clusters = []
        for point in X:
            distances = [self._euclidean_distance(point, c) for c in self.centroids]
            cluster_idx = distances.index(min(distances))
            clusters.append(cluster_idx)
        return np.array(clusters)

    def _update_centroids(self, X, labels):
        new_centroids = []
        for i in range(self.n_clusters):
            cluster_points = [x for x, label in zip(X, labels) if label == i]

            if cluster_points:
                mean = [sum(dim) / len(cluster_points) for dim in zip(*cluster_points)]
                new_centroids.append(mean)
            else:
                new_centroids.append(random.choice(X))

        return np.array(new_centroids)

    def fit(self, X):
        X = np.array(X)

        self._init_centroids(X)

        for _ in range(self.max_iter):
            labels = self._assign_clusters(X)
            new_centroids = self._update_centroids(X, labels)

            shift = sum(
                self._euclidean_distance(c1, c2)
                for c1, c2 in zip(self.centroids, new_centroids)
            )

            self.centroids = new_centroids

            if shift < self.tol:
                break

    def predict(self, X):
        return self._assign_clusters(X)

    def fit_predict(self, X):
        self.fit(X)
        return self.predict(X)
