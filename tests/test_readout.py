from dataclasses import asdict
import json

import h5py
import numpy as np
import pytest
from sklearn.metrics import confusion_matrix

from readout import default_data_path, load_dataset
from readout.classifiers import BASELINE, PreparationAwareGMM, QolabThreshold, make_classifier, map_clusters
from readout.evaluation import (CVConfig, historical_checks, load_benchmark, paired_statistics,
                                partitions, run_benchmark, save_benchmark, validate_benchmark_dataset)
from readout.metrics import classification_metrics
from readout.preprocessing import IQScaler, project_iq, rotate_iq


@pytest.fixture
def data_path(tmp_path):
    rng = np.random.default_rng(11)
    runs = np.arange(1, 26)
    g = rng.normal(loc=[-0.0005, 0.0002], scale=0.00007, size=(len(runs), 2))
    e = rng.normal(loc=[0.0005, -0.0002], scale=0.00007, size=(len(runs), 2))
    X = np.r_[g, e]
    y = np.repeat([0, 1], len(runs))
    model = QolabThreshold().fit(X, y)
    rotated = rotate_iq(X, model.angle_rad_)
    counts = confusion_matrix(y, model.predict(X), labels=[0, 1])
    fractions = counts / len(runs)
    fit = dict(iw_angle=model.angle_rad_, ge_threshold=model.threshold_v_,
               rus_threshold=model.rus_threshold_v_, readout_fidelity=float(np.trace(fractions) * 50),
               success=True)
    metadata = dict(**fit, confusion_matrix=fractions.tolist())
    (tmp_path / "data.json").write_text(json.dumps({"fit_results": {"Q1": metadata}}))
    (tmp_path / "node.json").write_text(json.dumps({"data": {"parameters": {"model": {
        "num_shots": len(runs), "reset_type": "thermal", "sensitive": "ignored",
    }}}}))
    for name in ("ds_raw.h5", "ds_fit.h5"):
        with h5py.File(tmp_path / name, "w") as file:
            q = file.create_dataset("qubit", data=[b"Q1"])
            r = file.create_dataset("n_runs", data=runs)
            q.make_scale("qubit")
            r.make_scale("n_runs")

            def channel(key, samples):
                # Exercise the supported transposed and native dimension orders.
                transposed = key.startswith("Q")
                field = file.create_dataset(key, data=samples[:, None] if transposed else samples[None])
                for dim, scale in zip(field.dims, (r, q) if transposed else (q, r)):
                    dim.attach_scale(scale)
                field.attrs["units"] = "V"

            for key, col in zip(("Ig", "Qg", "Ie", "Qe"), (*g.T, *e.T)):
                channel(key, col)
            if name == "ds_fit.h5":
                for key, col in zip(("Ig_rot", "Qg_rot", "Ie_rot", "Qe_rot"),
                                    (*rotated[:len(runs)].T, *rotated[len(runs):].T)):
                    channel(key, col)
                for key, val in dict(fit, **dict(zip(("gg", "ge", "eg", "ee"), fractions.ravel()))).items():
                    file.create_dataset(key, data=[val])
    return tmp_path


def test_loader_preserves_preparation_and_acquisition_order(data_path):
    dataset = load_dataset(data_path, "Q1")
    d = dataset.qubits["Q1"]
    assert d.X.shape == (50, 2)
    np.testing.assert_array_equal(d.y, np.repeat([0, 1], 25))
    np.testing.assert_array_equal(d.runs, np.tile(np.arange(1, 26), 2))
    with h5py.File(data_path / "ds_raw.h5") as file:
        np.testing.assert_array_equal(d.X[:25], np.column_stack([file["Ig"][0], file["Qg"][:, 0]]))
    assert dataset.metadata["units"] == "V"
    assert "sensitive" not in dataset.metadata
    assert historical_checks(d)["matches_archive"]
    assert historical_checks(d)["full_refit_matches_stored_predictions"]
    with pytest.raises(ValueError, match="Select distinct qubits"):
        load_dataset(data_path, "Q2")


@pytest.mark.parametrize("problem", ["units", "missing"])
def test_loader_rejects_bad_iq(data_path, problem):
    with h5py.File(data_path / "ds_raw.h5", "r+") as file:
        if problem == "units":
            file["Ig"].attrs["units"] = "mV"
        else:
            file["Ig"][0, 0] = np.nan
    with pytest.raises(ValueError, match="units|finite"):
        load_dataset(data_path)


def test_rotation_metrics_and_training_only_scaling():
    X = np.array([[1.0, 2.0], [-3.0, 4.0]])
    np.testing.assert_allclose(rotate_iq(X, np.pi / 2), [[-2, 1], [-4, -3]])
    np.testing.assert_allclose(project_iq(X, np.pi / 2), [-2, -4])
    scaler = IQScaler("standard").fit(X)
    scaler.transform(X + 10_000)
    np.testing.assert_array_equal(scaler.mean_, X.mean(axis=0))
    y, p = [0, 0, 0, 0, 1, 1], [0, 0, 0, 1, 0, 1]
    np.testing.assert_array_equal(confusion_matrix(y, p), [[3, 1], [1, 1]])
    metrics = classification_metrics(y, p)
    assert metrics["ground_error"] == 0.25
    assert metrics["excited_error"] == 0.5
    assert metrics["fidelity"] == metrics["balanced_accuracy"] == 0.625
    assert metrics["accuracy"] != metrics["fidelity"]
    assert np.isnan(metrics["roc_auc"]) and np.isnan(metrics["brier"])


def test_cluster_mapping_and_reproducibility(data_path):
    np.testing.assert_array_equal(map_clusters([1, 1, 0, 0], [0, 0, 1, 1]), [1, 0])
    np.testing.assert_array_equal(map_clusters([0, 1, 0, 1], [0, 0, 1, 1]), [0, 1])
    data = load_dataset(data_path).qubits["Q1"]
    for name in ["M2 k-means", "M3 GMM full equal", "M8 MLP"]:
        one, two = [make_classifier(name, seed=13).fit(data.X, data.y) for _ in range(2)]
        np.testing.assert_array_equal(one.predict(data.X), two.predict(data.X))
    model = PreparationAwareGMM().fit(data.X, data.y)
    assert model.converged_
    assert min(np.diff(model.log_likelihood_history_)) >= -1e-8
    assert np.all(model.contamination_ <= model.max_contamination)
    np.testing.assert_allclose(model.predict_proba(data.X).sum(axis=1), 1)


def test_run_pairing_and_training_only_inner_folds(data_path, monkeypatch):
    from readout import evaluation

    d = load_dataset(data_path).qubits["Q1"]
    config = CVConfig(repeats=2, folds=5, inner_folds=3)
    splits = partitions(d.y, d.runs, config)
    seen = []
    original = evaluation.make_classifier

    class TrainSpy:
        def __init__(self, model, inner):
            self.model = model
            self.inner = inner

        def fit(self, X, y):
            train, test = splits[len(seen) // config.folds][len(seen) % config.folds]
            np.testing.assert_array_equal(X, d.X[train])
            np.testing.assert_array_equal(y, d.y[train])
            assert not np.intersect1d(d.runs[train], d.runs[test]).size
            for inner_train, inner_test in self.inner:
                assert not np.intersect1d(d.runs[train][inner_train], d.runs[train][inner_test]).size
            seen.append(set(d.runs[train]))
            return self.model.fit(X, y)

        def __getattr__(self, key):
            return getattr(self.model, key)

    def factory(name, **kwargs):
        return TrainSpy(original(name, **kwargs), kwargs["inner_cv"])

    monkeypatch.setattr(evaluation, "make_classifier", factory)
    result = run_benchmark(d, models=["M7 linear SVM"], config=config)
    assert len(seen) == 10
    assert np.isin(result.prediction, [0, 1]).all()
    assert np.isnan(result.probability).all()
    assert np.isfinite(result.score).all()
    blocked = partitions(d.y, d.runs, CVConfig(repeats=1, strategy="block"))
    for _, test in blocked[0]:
        np.testing.assert_array_equal(np.diff(np.unique(d.runs[test])), 1)


def test_saved_benchmark_and_paired_statistics(data_path, tmp_path):
    dataset = load_dataset(data_path)
    d = dataset.qubits["Q1"]
    cv = CVConfig(repeats=2)
    b = run_benchmark(d, models=[BASELINE, "M4 LDA"], config=cv, dataset=dataset)
    path = tmp_path / "result.npz"
    save_benchmark(path, b)
    saved = load_benchmark(path)
    validate_benchmark_dataset(saved, dataset, "Q1")
    assert saved.metadata["cv"] == asdict(cv)
    for name in ("prediction", "score", "probability", "folds"):
        np.testing.assert_array_equal(getattr(b, name), getattr(saved, name))
    counts, fractions = saved.confusion(BASELINE)
    np.testing.assert_array_equal(counts.sum(axis=(1, 2)), [50, 50])
    np.testing.assert_allclose(fractions.sum(axis=1), 1)
    stats = paired_statistics(saved, block_length=3, draws=100)
    assert stats["unique_runs"] == 25
    assert stats["models"][0]["simultaneous_gain_ci_pp"] == [0, 0]
    for row, paired in zip(saved.summary(), stats["models"]):
        assert row["fidelity"] == pytest.approx(paired["fidelity"])


def test_archive_reproduces_historical_qolab_results_when_present():
    path = default_data_path()
    if not path.is_dir():
        pytest.skip("Local experimental dataset is excluded from Git.")
    data = load_dataset(path).qubits
    for name, expected in [("Q1", 0.884), ("Q2", 0.9275)]:
        checks = historical_checks(data[name])
        assert checks["matches_archive"]
        assert checks["full_refit_matches_stored_predictions"]
        assert checks["fidelity"] == pytest.approx(expected)
        np.testing.assert_allclose(checks["full_refit_angle_rad"], data[name].calibration.angle_rad, atol=1e-12)
        np.testing.assert_allclose(checks["full_refit_threshold_v"], data[name].calibration.ge_threshold_v,
                                   rtol=0, atol=1e-12)
