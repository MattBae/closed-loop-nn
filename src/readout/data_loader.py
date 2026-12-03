"""Load the Qolab netCDF/HDF5 IQ export without deserializing QUAM state."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import h5py
import numpy as np

DEFAULT_DATASET = "#8_07_iq_blobs_145850"
FIELDS = ("Ig", "Qg", "Ie", "Qe")


def repository_root():
    for start in (Path(__file__).resolve(), Path.cwd()):
        for root in (start, *start.parents):
            if (root / "pyproject.toml").is_file() and (root / "notebook/readout").is_dir():
                return root
    raise FileNotFoundError("Repository not found. Supply an explicit dataset or output path.")


def default_data_path():
    return repository_root() / "notebook" / "readout" / "data" / DEFAULT_DATASET


@dataclass(frozen=True)
class Calibration:
    angle_rad: float
    ge_threshold_v: float
    rus_threshold_v: float
    fidelity: float
    confusion: np.ndarray
    success: bool


@dataclass(frozen=True)
class IQData:
    qubit: str
    X: np.ndarray
    y: np.ndarray
    runs: np.ndarray
    calibration: Calibration
    rotated_iq: np.ndarray


@dataclass(frozen=True)
class Dataset:
    identifier: str
    qubits: dict
    metadata: dict


def _axes(file):
    names = tuple(file["qubit"].asstr()[:])
    runs = np.asarray(file["n_runs"][:])
    if not names or not all(names) or len(set(names)) != len(names):
        raise ValueError("Qubit names must be unique and nonempty.")
    if (runs.ndim != 1 or not runs.size or not np.isfinite(runs).all()
            or not np.equal(runs, np.floor(runs)).all() or not np.all(np.diff(runs) > 0)):
        raise ValueError("The shot index must be finite, integral and strictly increasing.")
    return names, runs.astype(np.int64)


def _iq(file, name, shape):
    channel = file[name]
    axes = tuple(tuple(scale.name for scale in dim.values()) for dim in channel.dims)
    if axes == (("/qubit",), ("/n_runs",)):
        data = channel[:]
    elif axes == (("/n_runs",), ("/qubit",)):
        data = channel[:].T
    else:
        raise ValueError(f"{name} must have named qubit and n_runs dimensions.")
    # The source calibration converts demodulated IQ to volts before export.
    # This export omits units attributes. Validate any explicit units if present.
    units = channel.attrs.get("units", "V")
    if isinstance(units, bytes):
        units = units.decode("ascii")
    if str(units).strip().lower() not in ("v", "volt", "volts"):
        raise ValueError(f"Unexpected units for {name}; expected volts.")
    for attribute in ("_FillValue", "missing_value"):
        if attribute in channel.attrs and np.isin(data, channel.attrs[attribute]).any():
            raise ValueError(f"{name} contains missing values.")
    if data.shape != shape or data.dtype.kind not in "fiu" or not np.isfinite(data).all():
        raise ValueError(f"{name} must contain finite real IQ values of shape {shape}.")
    return data.astype(float)


def load_dataset(path=None, qubits=None):
    """Read validated IQ and safe calibration metadata, preserving every run ID.

    Within each preparation, rows retain acquisition order. Ground and excited
    shots with the same run ID are paired by the acquisition loop.
    """
    path = default_data_path() if path is None else Path(path)
    raw_path, fit_path = path / "ds_raw.h5", path / "ds_fit.h5"
    recorded = json.loads((path / "data.json").read_text(encoding="utf-8"))["fit_results"]
    node_path = path / "node.json"
    model = {}
    if node_path.is_file():
        node = json.loads(node_path.read_text(encoding="utf-8"))
        model = node.get("data", {}).get("parameters", {}).get("model", {})
    with h5py.File(raw_path) as raw, h5py.File(fit_path) as fit:
        names, runs = _axes(raw)
        fit_names, fit_runs = _axes(fit)
        if fit_names != names or not np.array_equal(fit_runs, runs):
            raise ValueError("Raw and fitted IQ axes disagree.")
        if model.get("num_shots", len(runs)) != len(runs):
            raise ValueError("The recorded shot count differs from the IQ dimension.")
        selected = names if qubits is None else ((qubits,) if isinstance(qubits, str) else tuple(qubits))
        if any(name not in names for name in selected) or not selected or len(set(selected)) != len(selected):
            raise ValueError(f"Select distinct qubits from {names}.")
        shape = (len(names), len(runs))
        raw_iq = [_iq(raw, name, shape) for name in FIELDS]
        rotated = [_iq(fit, name + "_rot", shape) for name in FIELDS]
        y = np.repeat([0, 1], len(runs))
        data = {}
        for name in selected:
            index = names.index(name)
            row = recorded[name]
            keys = ("iw_angle", "ge_threshold", "rus_threshold", "readout_fidelity")
            stored = np.array([fit[key][index] for key in keys])
            confusion = np.array([fit[key][index] for key in ("gg", "ge", "eg", "ee")]).reshape(2, 2)
            if not (np.isfinite(stored).all() and np.isfinite(confusion).all()
                    and np.all((confusion >= 0) & (confusion <= 1))
                    and np.allclose(confusion.sum(axis=1), 1, rtol=0, atol=1 / len(runs) + 1e-12)
                    and np.allclose(stored, [row[key] for key in keys], rtol=0, atol=1e-12)
                    and np.allclose(confusion, row["confusion_matrix"], rtol=0, atol=1e-12)
                    and np.isclose(stored[3] / 100, np.trace(confusion) / 2, rtol=0, atol=1e-12)
                    and bool(fit["success"][index]) == bool(row["success"])):
                raise ValueError(f"Inconsistent stored calibration for {name}.")
            calibration = Calibration(*map(float, stored[:3]), float(stored[3] / 100),
                                      confusion, bool(row["success"]))

            def extract(channels):
                ig, qg, ie, qe = (channel[index] for channel in channels)
                return np.column_stack((np.r_[ig, ie], np.r_[qg, qe]))

            data[name] = IQData(name, extract(raw_iq), y.copy(), np.tile(runs, 2),
                                calibration, extract(rotated))

    metadata = {
        "units": "V", "qubits": list(names), "shots_per_preparation": len(runs),
        "first_run": int(runs[0]), "last_run": int(runs[-1]), "paired_runs": True,
        "raw_sha256": sha256(raw_path.read_bytes()).hexdigest(),
        "fit_sha256": sha256(fit_path.read_bytes()).hexdigest(),
    }
    if model.get("reset_type") in ("thermal", "active"):
        metadata["reset_type"] = model["reset_type"]
    if type(model.get("simulate")) is bool:
        metadata["simulate"] = model["simulate"]
    return Dataset(path.name, data, metadata)
