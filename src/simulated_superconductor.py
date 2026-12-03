"""Dependency-light simulator for a driven superconducting transmon.

User-facing frequencies are in GHz, durations are in ns, and Hamiltonians are
represented as angular frequencies in rad/ns. Evolution occurs in the drive's
rotating frame under the rotating-wave approximation.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, sqrt

import numpy as np

@dataclass(frozen=True)
class TransmonParameters:
    """Physical parameters for a three-level transmon model."""

    f01_ghz: float = 5.0
    anharmonicity_ghz: float = -0.30
    t1_ns: float = 30_000.0
    t2_ns: float = 20_000.0
    temperature_mk: float = 15.0

    def __post_init__(self) -> None:
        values = (self.f01_ghz, self.anharmonicity_ghz, self.t1_ns, self.t2_ns, self.temperature_mk)
        if not all(np.isfinite(values)):
            raise ValueError("All transmon parameters must be finite.")
        if self.f01_ghz <= 0 or self.t1_ns <= 0 or self.t2_ns <= 0:
            raise ValueError("f01, T1, and T2 must be positive.")
        if self.temperature_mk < 0:
            raise ValueError("Temperature cannot be negative.")
        if 2 * self.f01_ghz + self.anharmonicity_ghz <= 0:
            raise ValueError("The second excited-state energy must be positive.")


@dataclass(frozen=True)
class DragPulse:
    """Area-calibrated Gaussian X01 pulse with a derivative quadrature."""

    duration_ns: float = 20.0
    sigma_ns: float = 4.0
    angle_rad: float = np.pi
    drag_ns: float = 0.0
    detuning_ghz: float = 0.0

    def __post_init__(self) -> None:
        values = (self.duration_ns, self.sigma_ns, self.angle_rad, self.drag_ns, self.detuning_ghz)
        if not all(np.isfinite(values)):
            raise ValueError("All pulse parameters must be finite.")
        if self.duration_ns <= 0 or self.sigma_ns <= 0:
            raise ValueError("Pulse duration and sigma must be positive.")
        if self.sigma_ns > self.duration_ns:
            raise ValueError("Pulse sigma cannot exceed its duration.")

    def envelope(self, times_ns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return in-phase and DRAG envelopes as angular Rabi rates."""

        times = np.asarray(times_ns, dtype=float)
        center = self.duration_ns / 2
        full_gaussian = np.exp(-0.5 * ((times - center) / self.sigma_ns) ** 2)
        edge = np.exp(-0.5 * (center / self.sigma_ns) ** 2)
        gaussian = full_gaussian - edge
        area = (
            self.sigma_ns * sqrt(2 * np.pi)
            * erf(self.duration_ns / (2 * sqrt(2) * self.sigma_ns))
            - self.duration_ns * edge
        )
        if area <= 0:
            raise ValueError("Pulse parameters produce a non-positive envelope area.")
        in_phase = self.angle_rad * gaussian / area
        derivative = self.angle_rad * (-(times - center) / self.sigma_ns**2) * full_gaussian / area
        return in_phase, self.drag_ns * derivative


class SimulatedSuperconductor:
    """Evolve a dissipative, driven three-level transmon density matrix."""

    dimension = 3

    def __init__(self, parameters: TransmonParameters | None = None) -> None:
        self.parameters = parameters or TransmonParameters()
        self._a = np.array([[0, 1, 0], [0, 0, np.sqrt(2)], [0, 0, 0]], dtype=complex)
        self._x = self._a + self._a.conj().T
        self._y = -1j * (self._a - self._a.conj().T)
        self._collapse = self._collapse_operators()

    def _collapse_operators(self) -> tuple[np.ndarray, ...]:
        p = self.parameters
        ge = np.zeros((3, 3), dtype=complex)
        ef = np.zeros((3, 3), dtype=complex)
        ge[0, 1] = np.sqrt(1 / p.t1_ns)
        ef[1, 2] = np.sqrt(2 / p.t1_ns)
        gamma_phi = max(1 / p.t2_ns - 1 / (2 * p.t1_ns), 0.0)
        dephasing = np.sqrt(2 * gamma_phi) * np.diag([0.0, 1.0, 2.0])
        return ge, ef, dephasing

    def thermal_state(self) -> np.ndarray:
        """Return the Boltzmann state from laboratory-frame level energies."""

        p = self.parameters
        if p.temperature_mk == 0:
            return self.ground_state()
        # h/k_B = 0.04799243 K/GHz.
        energies_kelvin = 0.04799243 * np.array([0.0, p.f01_ghz, 2 * p.f01_ghz + p.anharmonicity_ghz])
        weights = np.exp(-energies_kelvin / (p.temperature_mk * 1e-3))
        return np.diag(weights / weights.sum()).astype(complex)

    @staticmethod
    def ground_state() -> np.ndarray:
        return np.diag([1.0, 0.0, 0.0]).astype(complex)

    def _hamiltonian(self, omega_x: float, omega_y: float, detuning: float) -> np.ndarray:
        alpha = 2 * np.pi * self.parameters.anharmonicity_ghz
        static = np.diag([0.0, detuning, 2 * detuning + alpha])
        return static + 0.5 * (omega_x * self._x + omega_y * self._y)

    def _derivative(self, rho: np.ndarray, hamiltonian: np.ndarray) -> np.ndarray:
        result = -1j * (hamiltonian @ rho - rho @ hamiltonian)
        for operator in self._collapse:
            product = operator.conj().T @ operator
            result += operator @ rho @ operator.conj().T
            result -= 0.5 * (product @ rho + rho @ product)
        return result

    def apply(self, pulse: DragPulse, state: np.ndarray | None = None, dt_ns: float = 0.02) -> np.ndarray:
        """Apply one pulse using fourth-order Runge-Kutta integration."""

        if not np.isfinite(dt_ns) or dt_ns <= 0:
            raise ValueError("dt_ns must be a positive finite number.")
        rho = np.array(self.thermal_state() if state is None else state, dtype=complex, copy=True)
        if rho.shape != (3, 3) or not np.isfinite(rho).all():
            raise ValueError("state must be a finite 3x3 density matrix.")
        steps = max(1, int(np.ceil(pulse.duration_ns / dt_ns)))
        dt = pulse.duration_ns / steps
        # drive frequency = f01 + pulse detuning
        detuning = -2 * np.pi * pulse.detuning_ghz

        def generator(current: np.ndarray, time_ns: float) -> np.ndarray:
            x, y = pulse.envelope(np.asarray([time_ns]))
            return self._derivative(current, self._hamiltonian(x[0], y[0], detuning))

        for index in range(steps):
            time = index * dt
            k1 = generator(rho, time)
            k2 = generator(rho + dt * k1 / 2, time + dt / 2)
            k3 = generator(rho + dt * k2 / 2, time + dt / 2)
            k4 = generator(rho + dt * k3, time + dt)
            rho += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6

        rho = (rho + rho.conj().T) / 2
        rho /= np.trace(rho)
        return rho

    @staticmethod
    def populations(state: np.ndarray) -> np.ndarray:
        """Extract normalized energy-level populations from a density matrix."""

        populations = np.real(np.diag(state)).copy()
        populations[np.abs(populations) < 1e-14] = 0.0
        if np.any(populations < -1e-9) or not np.isclose(populations.sum(), 1, atol=1e-9):
            raise ValueError("The supplied state is not a physical normalized state.")
        populations = np.maximum(populations, 0)
        return populations / populations.sum()

    def measure(self, state: np.ndarray, shots: int, seed: int | None = None) -> np.ndarray:
        """Draw ideal projective-measurement counts in the energy basis."""

        if shots < 1:
            raise ValueError("shots must be at least one.")
        return np.random.default_rng(seed).multinomial(shots, self.populations(state))
