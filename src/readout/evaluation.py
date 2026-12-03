"""Reproducible per-qubit benchmarking with run-paired nested validation."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from time import perf_counter
import warnings

import numpy as np
import scipy
import sklearn
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import KFold
from threadpoolctl import threadpool_limits

from .classifiers import BASELINE, MODELS, QolabThreshold, make_classifier
from .data_loader import repository_root
from .metrics import block_means, classification_metrics
from .preprocessing import rotate_iq


@dataclass(frozen=True)
class CVConfig:
    folds: int = 5
    repeats: int = 3
    seed: int = 763
    strategy: str = "stratified"
    inner_folds: int = 3
    qda_regularization: float = 0.02


def _paired_indices(y, runs):
    y, runs = np.asarray(y), np.asarray(runs)
    if runs.ndim != 1 or y.shape != runs.shape or not np.isin(y, [0, 1]).all():
        raise ValueError("Each row must have a run ID and a binary preparation label.")
    ground, excited = [np.flatnonzero(y == state) for state in (0, 1)]
    ground, excited = ground[np.argsort(runs[ground])], excited[np.argsort(runs[excited])]
    if (not len(ground) or not np.array_equal(runs[ground], runs[excited])
            or len(np.unique(runs[ground])) != len(ground)):
        raise ValueError("Expected one ground and one excited shot per run.")
    return np.column_stack((ground, excited))


def partitions(y, runs, config):
    """Stratify exactly by splitting matched prep pairs. Keep chronological block order."""
    pairs = _paired_indices(y, runs)
    if config.strategy not in ("stratified", "block") or config.repeats < 1:
        raise ValueError("Invalid cross-validation strategy or repeat count.")
    if config.strategy == "block" and config.repeats != 1:
        raise ValueError("Contiguous acquisition-block validation has one ordered partition.")
    output = []
    for repeat in range(config.repeats):
        shuffled = config.strategy == "stratified"
        splitter = KFold(config.folds, shuffle=shuffled,
                         random_state=config.seed + repeat if shuffled else None)
        output.append([(np.sort(pairs[train].ravel()), np.sort(pairs[test].ravel()))
                       for train, test in splitter.split(pairs)])
    return output


@dataclass
class Benchmark:
    metadata: dict
    y: np.ndarray
    runs: np.ndarray
    folds: np.ndarray
    prediction: np.ndarray
    score: np.ndarray
    probability: np.ndarray
    fold_metrics: np.ndarray

    @property
    def models(self):
        return self.metadata["models"]

    @property
    def metric_names(self):
        return self.metadata["metric_names"]

    def fold_values(self, metric):
        return self.fold_metrics[..., self.metric_names.index(metric)]

    def summary(self):
        rows = []
        for j, model in enumerate(self.models):
            row = {"model": model}
            for key in self.metric_names:
                values = self.fold_values(key)[j]
                valid = values[np.isfinite(values)]
                row[key] = float(valid.mean()) if valid.size else None
            # Each repeat tests each shot once. Use all shots equally when folds
            # differ in size. AUC stays fold-wise to avoid mixing score scales.
            pooled = []
            for repeat, prediction in enumerate(self.prediction[j]):
                probability = self.probability[j, repeat]
                pooled.append(classification_metrics(
                    self.y, prediction, probability=probability if np.isfinite(probability).all() else None,
                ))
            for key in pooled[0]:
                if key != "roc_auc" and np.isfinite(pooled[0][key]):
                    row[key] = float(np.mean([value[key] for value in pooled]))
            rows.append(row)
        return rows

    def confusion(self, model):
        """Raw held-out counts averaged over repeats, plus row-normalized fractions."""
        index = self.models.index(model)
        # Keep observed integer counts explicitly by repeat.
        counts = np.array([confusion_matrix(self.y, p, labels=[0, 1])
                           for p in self.prediction[index]])
        return counts, counts.mean(axis=0) / counts.mean(axis=0).sum(axis=1, keepdims=True)


def _inner_cv(y, runs, config, seed):
    settings = CVConfig(folds=config.inner_folds, repeats=1, strategy=config.strategy, seed=seed)
    return partitions(y, runs, settings)[0]


def _fit(name, X, y, runs, config, seed):
    inner = _inner_cv(y, runs, config, seed) if name.startswith("M7 ") else config.inner_folds
    model = make_classifier(name, seed=seed, inner_cv=inner,
                            qda_regularization=config.qda_regularization)
    start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(X, y)
    elapsed = perf_counter() - start
    details = {"warnings": [str(item.message) for item in caught]}
    if hasattr(model, "best_params_"):
        details["best_params"] = model.best_params_
    for name in ("angle_rad", "threshold_v", "rus_threshold_v", "converged", "n_iter", "contamination"):
        if hasattr(model, name + "_"):
            details[name] = np.asarray(getattr(model, name + "_")).tolist()
    if hasattr(model, "log_likelihood_history_"):
        history = model.log_likelihood_history_
        details["log_likelihood"] = [history[0], history[-1]]
        details["smallest_em_increment"] = float(np.diff(history).min())
    return model, elapsed, details


def _model_settings(name, config):
    """Capture the registry's explicit defaults without serializing fitted models."""
    estimator = make_classifier(name, seed=config.seed, inner_cv=config.inner_folds,
                                qda_regularization=config.qda_regularization)

    def serialize(value):
        if hasattr(value, "get_params"):
            return {"estimator": type(value).__name__, "params": {
                key: serialize(item) for key, item in value.get_params(deep=False).items()
            }}
        if isinstance(value, dict):
            return {key: serialize(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [serialize(item) for item in value]
        return value

    return serialize(estimator)


def run_benchmark(data, *, models=MODELS, config=CVConfig(), dataset=None):
    """Fit on each outer training set and score only the shared held-out set."""
    models = list(models)
    if not models or len(set(models)) != len(models) or any(model not in MODELS for model in models):
        raise ValueError("Choose distinct models from the registry.")
    splits = partitions(data.y, data.runs, config)
    shape = (len(models), config.repeats, len(data.y))
    scores = np.full(shape, np.nan)
    probabilities = np.full(shape, np.nan)
    predictions = np.full(shape, -1, dtype=np.int8)
    folds = np.full(shape[1:], -1, dtype=int)
    metric_names = [*classification_metrics([0, 1], [0, 1]), "train_seconds", "predict_us_per_shot"]
    fold_metrics = np.empty((*shape[:2], config.folds, len(metric_names)))
    diagnostics = []
    with threadpool_limits(limits=1):
        for repeat, split in enumerate(splits):
            for fold, (train, test) in enumerate(split):
                folds[repeat, test] = fold
                seed = config.seed + repeat * config.folds + fold
                X_train, y_train = data.X[train], data.y[train]
                X_test, y_test = data.X[test], data.y[test]
                for index, name in enumerate(models):
                    model, elapsed, details = _fit(name, X_train, y_train, data.runs[train], config, seed)
                    prediction = model.predict(X_test)
                    start = perf_counter()
                    for _ in range(10):
                        model.predict(X_test)
                    latency = (perf_counter() - start) * 1e6 / (10 * len(test))
                    probability = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
                    score = model.decision_function(X_test) if hasattr(model, "decision_function") else probability
                    predictions[index, repeat, test] = prediction
                    if score is not None:
                        scores[index, repeat, test] = score
                    if probability is not None:
                        probabilities[index, repeat, test] = probability
                    metrics = classification_metrics(y_test, prediction, score, probability)
                    fold_metrics[index, repeat, fold] = [*metrics.values(), elapsed, latency]
                    diagnostics.append(dict(model=name, repeat=repeat, fold=fold, seed=seed, **details))
    metadata = {
        "qubit": data.qubit, "models": models, "metric_names": metric_names,
        "cv": asdict(config), "fit_diagnostics": diagnostics,
        "model_settings": {name: _model_settings(name, config) for name in models},
        "software": {"numpy": np.__version__, "scipy": scipy.__version__, "scikit_learn": sklearn.__version__},
    }
    if dataset is not None:
        metadata.update(dataset=dataset.identifier, dataset_metadata=dataset.metadata)
    return Benchmark(metadata, data.y, data.runs, folds, predictions, scores, probabilities, fold_metrics)


def historical_checks(data):
    """Check saved rotation, confusion, score and the full-sample refit separately."""
    stored = QolabThreshold.from_calibration(data.calibration)
    refit = QolabThreshold().fit(data.X, data.y)
    counts = confusion_matrix(data.y, stored.predict(data.X), labels=[0, 1])
    fraction = counts / counts.sum(axis=1, keepdims=True)
    fidelity = float(np.trace(fraction) / 2)
    rotated_error = float(np.max(np.abs(rotate_iq(data.X, stored.angle_rad_) - data.rotated_iq)))
    matched = (rotated_error <= 1e-12
               and np.allclose(fraction, data.calibration.confusion, rtol=0, atol=1e-12)
               and abs(fidelity - data.calibration.fidelity) <= 1e-12)
    return dict(counts=counts.tolist(), confusion=fraction.tolist(), fidelity=fidelity,
                matches_archive=bool(matched), rotation_max_error_v=rotated_error,
                full_refit_angle_rad=float(refit.angle_rad_), full_refit_threshold_v=refit.threshold_v_,
                full_refit_matches_stored_predictions=bool(np.array_equal(
                    stored.predict(data.X), refit.predict(data.X))))


def fit_for_display(data, models, config):
    """Full-data fits only for artwork. Never use them to estimate performance."""
    with threadpool_limits(limits=1):
        return {name: _fit(name, data.X, data.y, data.runs, config, config.seed)[0] for name in models}


def paired_statistics(benchmark, *, block_length=20, draws=3000, seed=763):
    """Collapse repeats by shot, then resample paired contiguous acquisition runs.

    Intervals are conditional on these OOF fits. Simultaneous candidate-vs-M0
    intervals use a shared centered max deviation across the candidate family.
    """
    pairs = _paired_indices(benchmark.y, benchmark.runs)
    correct = (benchmark.prediction == benchmark.y).mean(axis=1)
    by_preparation = correct[:, pairs]
    per_run = by_preparation.mean(axis=-1)
    fidelity = per_run.mean(axis=1)
    baseline = benchmark.models.index(BASELINE)
    draws_all = block_means(
        np.concatenate([per_run, by_preparation[:, :, 0], by_preparation[:, :, 1]]),
        block_length=block_length, draws=draws, seed=seed,
    )
    boot, ground_boot, excited_boot = np.split(draws_all, 3)
    deltas = fidelity - fidelity[baseline]
    boot_delta = boot - boot[baseline]
    width = np.quantile(np.max(np.abs(boot_delta - deltas[:, None]), axis=0), 0.95)
    interval = lambda values: np.quantile(values, [0.025, 0.975]).tolist()
    rows = []
    for i, name in enumerate(benchmark.models):
        boot_error = 1 - boot[baseline]
        valid = boot_error > 0
        relative_boot = boot_delta[i, valid] / boot_error[valid]
        rows.append({
            "model": name, "fidelity": float(fidelity[i]), "fidelity_ci": interval(boot[i]),
            "assignment_error_ci": interval(1 - boot[i]),
            "ground_error_ci": interval(1 - ground_boot[i]),
            "excited_error_ci": interval(1 - excited_boot[i]),
            "gain_pp": float(deltas[i] * 100), "gain_ci_pp": [v * 100 for v in interval(boot_delta[i])],
            "simultaneous_gain_ci_pp": [0.0, 0.0] if i == baseline else [
                float((deltas[i] - width) * 100), float((deltas[i] + width) * 100)],
            "relative_error_reduction": float(deltas[i] / (1 - fidelity[baseline]))
            if fidelity[baseline] < 1 else None,
            "relative_error_reduction_ci": interval(relative_boot) if relative_boot.size else None,
        })
    return dict(block_length=block_length, draws=draws, seed=seed,
                unique_runs=pairs.shape[0], models=rows)


def learning_curve(data, models, shots_per_preparation, *, config=CVConfig(repeats=1)):
    """Nested balanced training subsets evaluated on the same held-out blocks."""
    sizes = sorted(set(shots_per_preparation))
    splits = partitions(data.y, data.runs, config)
    if not sizes or sizes[0] < config.inner_folds or sizes[-1] > min(
        len(train) // 2 for repeat in splits for train, _ in repeat
    ):
        raise ValueError("Training sizes must fit inside every outer fold.")
    rows = []
    rng = np.random.default_rng(config.seed)
    with threadpool_limits(limits=1):
        for repeat, split in enumerate(splits):
            for fold, (train, test) in enumerate(split):
                pairs = _paired_indices(data.y[train], data.runs[train])
                order = rng.permutation(len(pairs))
                seed = config.seed + repeat * config.folds + fold
                for size in sizes:
                    subset = train[np.sort(pairs[order[:size]].ravel())]
                    for name in models:
                        model, elapsed, details = _fit(
                            name, data.X[subset], data.y[subset], data.runs[subset], config, seed,
                        )
                        fidelity = classification_metrics(data.y[test], model.predict(data.X[test]))["fidelity"]
                        rows.append(dict(model=name, repeat=repeat, fold=fold, seed=seed,
                                         shots_per_preparation=size, train_seconds=elapsed,
                                         fidelity=float(fidelity), warnings=details["warnings"]))
    return rows


def artifact_path(dataset_id, qubit, analysis, suffix, *, folder="results", root=None):
    """Build an export path without exposing raw calibration metadata."""
    if any(Path(value).name != value or value in (".", "..", "") for value in (dataset_id, qubit, analysis)):
        raise ValueError("Unsafe artifact identifier.")
    root = repository_root() if root is None else Path(root)
    return root / folder / "readout" / f"{dataset_id.lstrip('#')}_{qubit}_{analysis}.{suffix}"


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def save_benchmark(path, benchmark):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, metadata=json.dumps(benchmark.metadata, allow_nan=False), y=benchmark.y,
                        runs=benchmark.runs, folds=benchmark.folds, prediction=benchmark.prediction,
                        score=benchmark.score, probability=benchmark.probability,
                        fold_metrics=benchmark.fold_metrics)


def load_benchmark(path):
    with np.load(path, allow_pickle=False) as data:
        return Benchmark(json.loads(str(data["metadata"])), *[
            data[name] for name in ("y", "runs", "folds", "prediction", "score", "probability", "fold_metrics")
        ])


def validate_benchmark_dataset(benchmark, dataset, qubit):
    data = dataset.qubits[qubit]
    if (benchmark.metadata.get("dataset") != dataset.identifier
            or benchmark.metadata.get("qubit") != qubit
            or benchmark.metadata.get("dataset_metadata") != dataset.metadata
            or not np.array_equal(benchmark.y, data.y)
            or not np.array_equal(benchmark.runs, data.runs)):
        raise ValueError(f"Saved benchmark for {qubit} does not match the loaded dataset.")
