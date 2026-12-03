"""Shared plotting and export helpers for notebooks. Physics lives in transmon."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.fft import fft, fftfreq, fftshift, next_fast_len

from transmon.metrics import final_p2, peak_p2, state_transfer_fidelity
from transmon.sweeps import SweepResult


def metrics(result):
    return dict(final_p2=final_p2(result), peak_p2=peak_p2(result),
                transfer=state_transfer_fidelity(result))


def pulse_spectrum(pulse, dt_ns=0.01):
    """Complex raising envelope spectrum with positive-exponent FFT convention.

    Return f - f_drive in MHz and magnitude in rad. Padding interpolates the
    plotted spectrum; the acquisition window sets actual resolution.
    """
    n = int(np.ceil(pulse.duration_ns / dt_ns))
    dt = pulse.duration_ns / n
    times = np.linspace(0, pulse.duration_ns, n + 1)
    drive_i, drive_q = pulse.envelope(times)
    envelope = drive_i + 1j * drive_q
    envelope[[0, -1]] *= 0.5
    size = next_fast_len(32 * len(times))
    frequency = fftshift(fftfreq(size, dt)) * 1000
    magnitude = np.abs(fftshift(fft(envelope.conj(), n=size))) * dt
    return frequency, magnitude


class Outputs:
    def __init__(self, experiment, config):
        here = Path(__file__).resolve().parents[2]
        self.results = here / "results" / experiment
        self.figures = here / "figures" / experiment
        self.results.mkdir(parents=True, exist_ok=True)
        self.figures.mkdir(parents=True, exist_ok=True)
        (self.results / "parameters.json").write_text(
            json.dumps(config, indent=2, default=lambda value: np.asarray(value).tolist()) + "\n",
            encoding="utf-8",
        )

    def save(self, name, **arrays):
        np.savez_compressed(self.results / f"{name}.npz", **arrays)

    def sweep(self, name, result: SweepResult):
        self.save(name, **result.axes, **result.values)

    def figure(self, figure, name):
        figure.savefig(self.figures / f"{name}.png", dpi=300, bbox_inches="tight")
        plt.show()
        plt.close(figure)


def log_positive(values):
    """Mask nonpositive values for log axes without altering exported data."""
    return np.ma.masked_less_equal(values, 0)
