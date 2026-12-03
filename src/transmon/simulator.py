"""Compose pulses, Hamiltonians and numerical evolution."""

from __future__ import annotations

from dataclasses import dataclass
from numbers import Integral

import numpy as np

from .hamiltonian import DuffingHamiltonian, level_energies_ghz
from .parameters import TransmonParameters
from .pulses import DragPulse
from .solver import (NumericalDiagnostics, SolverOptions, collapse_operators,
                     diagnostics, evolve, lindblad_rhs, schrodinger_rhs)


@dataclass(frozen=True)
class SimulationResult:
    times_ns: np.ndarray
    omega_i_rad_per_ns: np.ndarray
    omega_q_rad_per_ns: np.ndarray
    states: np.ndarray
    populations: np.ndarray
    diagnostics: NumericalDiagnostics

    @property
    def final_state(self):
        return self.states[-1]


class TransmonSimulator:
    def __init__(self, parameters: TransmonParameters | None = None):
        self.parameters = parameters if parameters is not None else TransmonParameters()
        self._collapse = collapse_operators(self.parameters)

    def basis_state(self, level: int):
        if not 0 <= level < self.parameters.dimension:
            raise ValueError("Basis state index is outside the Hilbert space.")
        state = np.zeros(self.parameters.dimension, dtype=complex)
        state[level] = 1
        return state

    def thermal_state(self):
        """Boltzmann initialization. Relaxation remains a downward-only model."""
        temperature_k = self.parameters.temperature_mk * 1e-3
        if temperature_k == 0:
            ground = self.basis_state(0)
            return np.outer(ground, ground.conj())
        weights = np.exp(-0.04799243 * level_energies_ghz(self.parameters) / temperature_k)
        return np.diag(weights / weights.sum()).astype(complex)

    def _initial_state(self, initial):
        n = self.parameters.dimension
        if isinstance(initial, str):
            if initial != "thermal":
                raise ValueError("The supported named initial state is 'thermal'.")
            return self.thermal_state()
        if isinstance(initial, Integral):
            return self.basis_state(initial)
        state = np.asarray(initial, dtype=complex)
        if not np.isfinite(state).all():
            raise ValueError("Initial state must be finite.")
        if state.shape == (n,) and np.isclose(np.vdot(state, state), 1, atol=1e-12, rtol=0):
            return state
        if (state.shape == (n, n) and np.allclose(state, state.conj().T, atol=1e-12, rtol=0)
                and np.isclose(np.trace(state), 1, atol=1e-12, rtol=0)
                and np.linalg.eigvalsh(state).min() >= -1e-12):
            return state
        raise ValueError("Supply a normalized state vector or physical density matrix of the model dimension.")

    def run(self, pulse: DragPulse, initial=0, *, options: SolverOptions = SolverOptions()):
        state = self._initial_state(initial)
        if self._collapse and state.ndim == 1:
            state = np.outer(state, state.conj())
        rhs = schrodinger_rhs if state.ndim == 1 else lindblad_rhs(self._collapse)
        hamiltonian = DuffingHamiltonian(self.parameters, pulse.detuning_ghz)
        times, states = evolve(state, pulse, hamiltonian, rhs, options)
        checks = diagnostics(states)
        populations = (np.abs(states)**2 if state.ndim == 1
                       else states.diagonal(axis1=-2, axis2=-1).real)
        drive_i, drive_q = pulse.envelope(times)
        return SimulationResult(times, drive_i, drive_q, states, populations, checks)
