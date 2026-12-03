import numpy as np
import pytest

from transmon import DragPulse, SolverOptions, TransmonParameters, TransmonSimulator


@pytest.mark.parametrize("method", ["rk4", "scipy"])
def test_zero_drive_and_two_level_analytical_rabi(method):
    options = SolverOptions(method=method)
    zero = TransmonSimulator().run(DragPulse(amplitude_scale=0), options=options)
    np.testing.assert_array_equal(zero.populations[-1], [1, 0, 0])

    pulse = DragPulse(duration_ns=10, shape="rectangular")
    result = TransmonSimulator(TransmonParameters(dimension=2)).run(pulse, options=options)
    angle = np.pi * result.times_ns / pulse.duration_ns
    np.testing.assert_allclose(result.populations[:, 1], np.sin(angle / 2)**2, atol=1e-9, rtol=0)
    assert result.diagnostics.max_norm_error < 5e-11


def test_dissipative_three_level_legacy_regression():
    # Captured from the original simulator using --thermal, --drag-ns 0.21,
    # --detuning-mhz 3 and the old defaults, including alpha/2pi = -300 MHz.
    parameters = TransmonParameters(anharmonicity_ghz=-0.3, relaxation=True, dephasing=True)
    simulator = TransmonSimulator(parameters)
    pulse = DragPulse(drag_ns=0.21, detuning_ghz=0.003)
    result = simulator.run(pulse, "thermal", options=SolverOptions(method="rk4", dt_ns=0.02))
    expected = [0.003759433234111886, 0.9962358968247575, 4.669941130485001e-6]
    np.testing.assert_allclose(result.populations[-1], expected, rtol=0, atol=1e-12)
    assert result.diagnostics.max_trace_error < 1e-12
    assert result.diagnostics.max_hermiticity_error < 1e-12
    assert result.diagnostics.min_density_eigenvalue > -1e-9
    independent = simulator.run(pulse, "thermal", options=SolverOptions(method="scipy"))
    np.testing.assert_allclose(result.populations[-1], independent.populations[-1], rtol=0, atol=2e-9)
    assert abs(result.populations[-1, 2] - independent.populations[-1, 2]) < 2e-10


def test_downward_relaxation_and_pure_dephasing_independently():
    pulse = DragPulse(amplitude_scale=0)
    relax = TransmonSimulator(TransmonParameters(relaxation=True, t1_ns=100, t2_ns=80))
    result = relax.run(pulse, 1)
    np.testing.assert_allclose(result.populations[:, 1], np.exp(-result.times_ns / 100), atol=1e-11)
    dephase = TransmonSimulator(TransmonParameters(dephasing=True, t1_ns=100, t2_ns=80))
    initial = (dephase.basis_state(0) + 1j * dephase.basis_state(1)) / np.sqrt(2)
    result = dephase.run(pulse, initial)
    rate = 1 / 80 - 1 / 200
    np.testing.assert_allclose(result.states[:, 0, 1], -0.5j * np.exp(-rate * result.times_ns))
    np.testing.assert_allclose(result.populations[-1], [0.5, 0.5, 0], atol=1e-12)


def test_thermal_initialization_without_bath_and_initial_validation():
    simulator = TransmonSimulator(TransmonParameters(temperature_mk=200))
    pulse = DragPulse(amplitude_scale=0)
    result = simulator.run(pulse, "thermal")
    assert result.populations[0, 2] > 0
    np.testing.assert_array_equal(result.final_state, result.states[0])
    # The occupied level accumulates a rotating-frame phase under DOP853.
    np.testing.assert_allclose(simulator.run(pulse, 2).populations[-1], [0, 0, 1],
                               atol=5e-10, rtol=0)
    for initial in ([2, 0, 0], np.diag([1, 0.01, -0.01])):
        with pytest.raises(ValueError):
            simulator.run(pulse, initial)


def test_coarse_step_errors_remain_visible():
    options = SolverOptions(method="rk4", dt_ns=20)
    simulator = TransmonSimulator(TransmonParameters(dimension=2))
    result = simulator.run(DragPulse(shape="rectangular"), options=options)
    assert result.diagnostics.max_norm_error > 0.01
    assert abs(result.populations[-1].sum() - 1) > 0.01
