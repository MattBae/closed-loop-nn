"""IQ transformations. Fit transforms only on the training partition."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler


def rotate_iq(X, angle_rad):
    """I' = I cos(a) − Q sin(a), Q' = I sin(a) + Q cos(a)."""
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    return np.asarray(X) @ np.array([[c, s], [-s, c]])


def project_iq(X, angle_rad):
    # Keep the stored calibration's arithmetic order at the decision threshold.
    i, q = np.asarray(X).T
    return i * np.cos(angle_rad) - q * np.sin(angle_rad)


def covariance(X, regularization=0.0):
    if regularization < 0 or not np.isfinite(regularization):
        raise ValueError("Covariance regularization must be finite and nonnegative.")
    return np.cov(np.asarray(X), rowvar=False) + regularization * np.eye(2)


class IQScaler(BaseEstimator, TransformerMixin):
    """Center and use isotropic scaling, feature-wise scaling, or whitening."""

    def __init__(self, mode="isotropic"):
        self.mode = mode

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        if self.mode == "standard":
            self.matrix_ = np.diag(1 / StandardScaler().fit(X).scale_)
        elif self.mode == "isotropic":
            scale = np.sqrt(np.mean(np.var(X, axis=0)))
            self.matrix_ = np.eye(2) / (scale if scale > 0 else 1)
        elif self.mode == "whiten":
            values, vectors = np.linalg.eigh(covariance(X))
            if values.min() <= np.finfo(float).eps * max(values.max(), np.finfo(float).tiny):
                raise ValueError("Cannot whiten rank-deficient IQ data.")
            self.matrix_ = (vectors / np.sqrt(values)) @ vectors.T
        else:
            raise ValueError(f"Unknown scaling mode: {self.mode}")
        return self

    def transform(self, X):
        return (np.asarray(X) - self.mean_) @ self.matrix_
