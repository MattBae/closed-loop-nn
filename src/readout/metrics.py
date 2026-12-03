"""Metrics against preparation labels and conditional paired uncertainty."""

import numpy as np
from sklearn.metrics import (brier_score_loss, confusion_matrix, log_loss,
                             precision_recall_fscore_support, roc_auc_score)


def classification_metrics(y, prediction, score=None, probability=None):
    counts = confusion_matrix(y, prediction, labels=[0, 1])
    if np.any(counts.sum(axis=1) == 0):
        raise ValueError("Both preparation labels are required.")
    ground_error, excited_error = counts[[0, 1], [1, 0]] / counts.sum(axis=1)
    error = (ground_error + excited_error) / 2
    precision, recall, f1, _ = precision_recall_fscore_support(
        y, prediction, average="binary", zero_division=0,
    )
    return {
        "fidelity": 1 - error, "assignment_error": error,
        "ground_error": ground_error, "excited_error": excited_error,
        "accuracy": np.trace(counts) / counts.sum(), "balanced_accuracy": 1 - error,
        "precision": precision, "recall": recall, "f1": f1,
        "roc_auc": np.nan if score is None else roc_auc_score(y, score),
        "brier": np.nan if probability is None else brier_score_loss(y, probability),
        "log_loss": np.nan if probability is None else log_loss(y, probability, labels=[0, 1]),
    }


def block_means(values, *, block_length=20, draws=3000, seed=763):
    """Circular moving-block bootstrap means along ordered acquisition runs."""
    values = np.asarray(values, dtype=float)
    n = values.shape[-1]
    if not 1 <= block_length <= n or draws < 2:
        raise ValueError("Use valid block length and at least two draws.")
    rng = np.random.default_rng(seed)
    n_blocks = (n + block_length - 1) // block_length
    starts = rng.integers(0, n, (draws, n_blocks))
    indices = ((starts[..., None] + np.arange(block_length)) % n).reshape(draws, -1)[:, :n]
    weights = np.array([np.bincount(row, minlength=n) for row in indices], dtype=float) / n
    return values @ weights.T
