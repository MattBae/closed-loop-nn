"""Leakage, target-state overlaps, and ideal measurement sampling."""

import numpy as np

from .solver import SolverOptions


def final_p2(result):
    return float(result.populations[-1, 2]) if result.populations.shape[1] > 2 else 0.0


def peak_p2(result):
    return float(result.populations[:, 2].max()) if result.populations.shape[1] > 2 else 0.0


def leakage_history(result):
    return result.populations[:, 2:].sum(axis=1)


def total_leakage(result):
    return float(leakage_history(result)[-1])


def state_transfer_fidelity(result):
    """Target |1> overlap for a run starting in |0>."""
    return float(result.populations[-1, 1])


def average_leakage(simulator, pulse, *, options=SolverOptions()):
    """The basis-state mean also equals the mean over all pure qubit inputs."""
    return float(np.mean([total_leakage(simulator.run(pulse, level, options=options))
                          for level in (0, 1)]))


def average_gate_fidelity(simulator, pulse, *, options=SolverOptions()):
    """Average overlap with ideal X, counting leaked population as lost overlap.

    For coherent evolution, use the projected propagator trace formula.
    With dissipation, the six Pauli eigenstates give the same Haar mean
    because the fidelity of a linear channel is quadratic in the input rho.
    """
    zero, one = simulator.basis_state(0), simulator.basis_state(1)
    outputs = [simulator.run(pulse, state, options=options).final_state for state in (zero, one)]
    if outputs[0].ndim == 1:
        logical = np.column_stack(outputs)[:2]
        return float((np.sum(np.abs(logical)**2) + abs(logical[0, 1] + logical[1, 0])**2) / 6)

    overlaps = [outputs[0][1, 1].real, outputs[1][0, 0].real]
    for phase in (1, -1, 1j, -1j):
        state = (zero + phase * one) / np.sqrt(2)
        target = (one + phase * zero) / np.sqrt(2)
        output = simulator.run(pulse, state, options=options).final_state
        overlaps.append(np.vdot(target, output @ target).real)
    return float(np.mean(overlaps))


def sample_counts(populations, shots, seed=None):
    """Sample ideal projective measurements from numerically valid probabilities."""
    p = np.asarray(populations, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or np.any(p < -1e-9) or abs(p.sum() - 1) > 1e-9:
        raise ValueError("Sampling requires a normalized probability vector within numerical tolerance.")
    if isinstance(shots, (bool, np.bool_)) or not isinstance(shots, (int, np.integer)) or shots < 1:
        raise ValueError("shots must be a positive integer.")
    # Remove roundoff only in the separate probability vector used for sampling.
    sampling_p = np.maximum(p, 0)
    return np.random.default_rng(seed).multinomial(shots, sampling_p / sampling_p.sum())
