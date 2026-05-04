import numpy as np


class MyPCA:
    def __init__(self, n_components=2):
        self.n_components = n_components
        self.components_ = None
        self.mean_ = None
        self.std_ = None

    def fit(self, X):
        X = np.array(X)

        self.mean_ = np.mean(X, axis=0)
        self.std_ = np.std(X, axis=0)
        if np.any(self.std_ == 0):
            self.std_[self.std_ == 0] = 1.0

        X_scaled = (X - self.mean_) / self.std_

        cov_matrix = np.cov(X_scaled, rowvar=False)

        eigenvalues, eigenvectors = np.linalg.eig(cov_matrix)
        eigenvalues = np.real(eigenvalues)
        eigenvectors = np.real(eigenvectors)

        idx = np.argsort(eigenvalues)[::-1]
        eigenvalues = eigenvalues[idx]
        eigenvectors = eigenvectors[:, idx]

        self.components_ = eigenvectors[:, : self.n_components]

        return self

    def transform(self, X):
        if self.components_ is None:
            raise RuntimeError("need fit()")
        X = np.array(X)
        X_scaled = (X - self.mean_) / self.std_
        return np.dot(X_scaled, self.components_)

    def fit_transform(self, X):
        self.fit(X)
        return self.transform(X)
