from dataclasses import replace

import numpy as np

from transmon import (DragPulse, SolverOptions, TransmonParameters, TransmonSimulator,
                      drag_coefficient_ns)
from transmon.metrics import final_p2, peak_p2, total_leakage


def test_rk4_final_leakage_converges_to_adaptive_reference():
    simulator = TransmonSimulator()
    pulse = DragPulse()
    reference = final_p2(simulator.run(pulse, options=SolverOptions(rtol=1e-12, atol=1e-14)))
    errors = []
    for dt in (0.08, 0.04, 0.02):
        result = simulator.run(pulse, options=SolverOptions(method="rk4", dt_ns=dt))
        errors.append(abs(final_p2(result) - reference))
    assert errors[0] > 8 * errors[1] > 64 * errors[2]
    assert errors[-1] < 1e-10


def test_truncation_convergence_uses_levels_above_two():
    parameters = TransmonParameters()
    pulse = DragPulse()
    options = SolverOptions(rtol=1e-12, atol=1e-14)
    runs = [TransmonSimulator(replace(parameters, dimension=dimension)).run(pulse, options=options)
            for dimension in range(3, 7)]
    leakages = np.array([total_leakage(result) for result in runs])
    errors = abs(leakages[:-1] - leakages[-1])
    assert errors[0] > errors[1] > errors[2]
    assert errors[-1] < 1e-9
    assert abs(peak_p2(runs[-2]) - peak_p2(runs[-1])) < 1e-7


def test_rk4_resolves_small_drag_residual():
    parameters = TransmonParameters(anharmonicity_ghz=-0.6)
    simulator = TransmonSimulator(parameters)
    # Long, weak pulse at the first-order DRAG cancellation point of the 2D grid.
    pulse = DragPulse(duration_ns=60, sigma_ns=12,
                      drag_ns=drag_coefficient_ns(1, parameters.alpha_rad_per_ns))
    reference = final_p2(simulator.run(pulse, options=SolverOptions(rtol=1e-12, atol=1e-14)))
    coarse, fine = [
        final_p2(simulator.run(pulse, options=SolverOptions(method="rk4", dt_ns=step)))
        for step in (0.04, 0.02)
    ]
    assert 0 < reference < 1e-16
    assert abs(fine - reference) < abs(coarse - reference)
    np.testing.assert_allclose(coarse, reference, rtol=5e-4, atol=0)
