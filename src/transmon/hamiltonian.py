"""Rotating-wave Duffing model with adjacent, oscillator-like drive couplings.

Fast counter-rotating terms and deviations from linear anharmonicity are
neglected. In this I/Q convention the raising term has amplitude (I+iQ)/2.
"""

from math import tau

import numpy as np

from .parameters import TransmonParameters


def ladder_operator(dimension: int) -> np.ndarray:
    return np.diag(np.sqrt(np.arange(1, dimension, dtype=float)), k=1)


def level_energies_ghz(parameters: TransmonParameters) -> np.ndarray:
    """Laboratory-frame level energies divided by Planck's constant."""
    n = np.arange(parameters.dimension)
    return n * parameters.f01_ghz + parameters.anharmonicity_ghz * n * (n - 1) / 2


class DuffingHamiltonian:
    def __init__(self, parameters: TransmonParameters, detuning_ghz: float):
        n = np.arange(parameters.dimension)
        # External detuning is f_drive - f01; the rotating-frame term is opposite.
        self.static = np.diag(-tau * detuning_ghz * n + parameters.alpha_rad_per_ns * n * (n - 1) / 2)
        a = ladder_operator(parameters.dimension)
        self.in_phase = (a + a.T) / 2
        self.quadrature = 0.5j * (a.T - a)

    def __call__(self, omega_i_rad_per_ns, omega_q_rad_per_ns):
        return self.static + omega_i_rad_per_ns * self.in_phase + omega_q_rad_per_ns * self.quadrature
