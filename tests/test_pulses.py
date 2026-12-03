import numpy as np
import pytest
from scipy.integrate import quad

from transmon import DragPulse, TransmonParameters, drag_coefficient_ns


@pytest.mark.parametrize("shape", ["gaussian", "raised_cosine", "rectangular"])
def test_area_and_support(shape):
    pulse = DragPulse(shape=shape, amplitude_scale=0.75, drag_ns=0 if shape == "rectangular" else 0.5)
    areas = [quad(lambda t: pulse.envelope(t)[channel], 0, pulse.duration_ns)[0]
             for channel in (0, 1)]
    np.testing.assert_allclose(areas, [0.75 * np.pi, 0], atol=1e-12)
    np.testing.assert_array_equal(pulse.envelope([-0.001, pulse.duration_ns + 0.001]), 0)


def test_drag_boundary_values_and_fourier_sign():
    alpha = TransmonParameters().alpha_rad_per_ns
    c = drag_coefficient_ns(1, alpha)
    for shape in ("gaussian", "raised_cosine"):
        pulse = DragPulse(shape=shape, drag_ns=c)
        drive_i, drive_q = pulse.envelope([0, pulse.duration_ns])
        np.testing.assert_array_equal(drive_i, 0)
        if shape == "gaussian":
            assert drive_q[0] > 0
            assert drive_q[1] == -drive_q[0]
        else:
            np.testing.assert_array_equal(drive_q, 0)

        def at_ef(t):
            i, q = pulse.envelope(t)
            return (i + 1j * q) * np.exp(1j * alpha * t)

        for component in (np.real, np.imag):
            assert abs(quad(lambda t: component(at_ef(t)), 0, pulse.duration_ns)[0]) < 1e-12
