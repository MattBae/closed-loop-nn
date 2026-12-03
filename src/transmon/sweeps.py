"""Structured, plotting-independent parameter sweeps."""

from dataclasses import dataclass
from itertools import product

import numpy as np


@dataclass(frozen=True)
class SweepResult:
    axes: dict[str, np.ndarray]
    values: dict[str, np.ndarray]


def _sweep(axes, evaluate):
    axes = {name: np.asarray(list(values)) for name, values in axes.items()}
    if any(axis.ndim != 1 or not axis.size for axis in axes.values()):
        raise ValueError("Sweep axes must be nonempty one-dimensional sequences.")
    rows = [evaluate(*point) for point in product(*axes.values())]
    first = rows[0]
    if not first or any(row.keys() != first.keys() for row in rows):
        raise ValueError("Sweep evaluation must return a consistent nonempty metric mapping.")
    shape = tuple(map(len, axes.values()))
    values = {}
    for name in first:
        data = np.asarray([row[name] for row in rows])
        values[name] = data.reshape(shape + data.shape[1:])
    return SweepResult(axes, values)


def sweep_1d(name, values, evaluate):
    """Evaluate one axis. Each callback returns a mapping of numerical metrics."""
    return _sweep({name: values}, evaluate)


def sweep_2d(first_name, first, second_name, second, evaluate):
    """Return arrays ordered (first axis, second axis, ...metric dimensions)."""
    if first_name == second_name:
        raise ValueError("Sweep axis names must be distinct.")
    return _sweep({first_name: first, second_name: second}, evaluate)
