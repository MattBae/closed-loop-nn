"""Area-calibrated baseband envelopes, with I and Q in rad/ns."""

from dataclasses import dataclass
from functools import cached_property
from math import erf, exp, isfinite, pi, sqrt, tau

import numpy as np


def drag_coefficient_ns(beta: float, alpha_rad_per_ns: float) -> float:
    """Use Q = c dI/dt with c = -beta/alpha and dimensionless beta.

    With raising amplitude I+iQ, the EF Fourier component in first-order
    perturbation theory scales as 1+c*alpha on GE resonance.
    """
    if not isfinite(beta) or not isfinite(alpha_rad_per_ns) or alpha_rad_per_ns == 0:
        raise ValueError("DRAG conversion requires finite beta and finite nonzero alpha.")
    return -beta / alpha_rad_per_ns


@dataclass(frozen=True)
class DragPulse:
    """Nominal I area is angle_rad × amplitude_scale.

    The Gaussian's I vanishes at the endpoints, while its derivative has
    nonzero one-sided limits there. Both raised-cosine quadratures vanish
    at the endpoints. All envelopes are zero outside [0, duration_ns].
    """

    duration_ns: float = 20.0
    sigma_ns: float = 4.0
    angle_rad: float = pi
    drag_ns: float = 0.0
    detuning_ghz: float = 0.0
    amplitude_scale: float = 1.0
    shape: str = "gaussian"

    def __post_init__(self):
        values = (self.duration_ns, self.sigma_ns, self.angle_rad, self.drag_ns,
                  self.detuning_ghz, self.amplitude_scale)
        if not all(map(isfinite, values)):
            raise ValueError("Pulse parameters must be finite.")
        if self.duration_ns <= 0 or self.sigma_ns <= 0:
            raise ValueError("Pulse duration and sigma must be positive.")
        if self.shape not in ("gaussian", "raised_cosine", "rectangular"):
            raise ValueError("Unknown pulse shape.")
        if self.shape == "gaussian" and self.sigma_ns > self.duration_ns:
            raise ValueError("Gaussian sigma cannot exceed pulse duration.")
        if self.shape == "rectangular" and self.drag_ns:
            raise ValueError("Rectangular DRAG would require impulses at the boundaries.")

    @cached_property
    def _gaussian_edge(self):
        return exp(-0.5 * (self.duration_ns / (2 * self.sigma_ns)) ** 2)

    @cached_property
    def _area_scale(self):
        if self.shape == "gaussian":
            area = (self.sigma_ns * sqrt(tau) * erf(self.duration_ns / (2 * sqrt(2) * self.sigma_ns))
                    - self.duration_ns * self._gaussian_edge)
        elif self.shape == "raised_cosine":
            area = self.duration_ns / 2
        else:
            area = self.duration_ns
        return self.angle_rad * self.amplitude_scale / area

    def envelope(self, times_ns):
        """Evaluate the pulse at a scalar or array of times."""
        t = np.asarray(times_ns, dtype=float)
        inside = (t >= 0) & (t <= self.duration_ns)
        x = np.clip(t, 0, self.duration_ns)
        if self.shape == "gaussian":
            z = (x - self.duration_ns / 2) / self.sigma_ns
            gaussian = np.exp(-0.5 * z**2)
            shape = gaussian - self._gaussian_edge
            slope = -z * gaussian / self.sigma_ns
        elif self.shape == "raised_cosine":
            phase = tau * x / self.duration_ns
            shape = (1 - np.cos(phase)) / 2
            slope = pi / self.duration_ns * np.sin(phase)
        else:
            shape, slope = 1.0, 0.0
        if self.shape != "rectangular":
            endpoint = (x == 0) | (x == self.duration_ns)
            shape = np.where(endpoint, 0.0, shape)
            if self.shape == "raised_cosine":
                slope = np.where(endpoint, 0.0, slope)
        return (np.where(inside, self._area_scale * shape, 0.0),
                np.where(inside, self.drag_ns * self._area_scale * slope, 0.0))
