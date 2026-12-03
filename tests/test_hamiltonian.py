import numpy as np
import pytest

from transmon import TransmonParameters
from transmon.hamiltonian import DuffingHamiltonian, ladder_operator


@pytest.mark.parametrize("dimension", range(2, 7))
def test_duffing_diagonal_and_drive_matrix_elements(dimension):
    parameters = TransmonParameters(dimension=dimension)
    h = DuffingHamiltonian(parameters, detuning_ghz=0.013)(0.2, -0.4)
    n = np.arange(dimension)
    np.testing.assert_allclose(np.diag(h), 2 * np.pi * (
        -0.013 * n + parameters.anharmonicity_ghz * n * (n - 1) / 2))
    np.testing.assert_allclose(np.diag(ladder_operator(dimension), 1), np.sqrt(n[1:]))
    np.testing.assert_allclose(np.diag(h, -1), (0.2 - 0.4j) * np.sqrt(n[1:]) / 2)
    np.testing.assert_array_equal(h, h.conj().T)


@pytest.mark.parametrize("parameters", [
    {"dimension": 3.5}, {"dimension": 1}, {"f01_ghz": 0}, {"t1_ns": -1},
    {"t2_ns": 61_000}, {"temperature_mk": -1}, {"anharmonicity_ghz": -1.3, "dimension": 6},
    {"anharmonicity_ghz": 0.1}, {"relaxation": 1},
])
def test_parameter_validation(parameters):
    with pytest.raises(ValueError):
        TransmonParameters(**parameters)
