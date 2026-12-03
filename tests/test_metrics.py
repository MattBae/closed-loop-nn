import numpy as np
import pytest

from transmon import DragPulse, TransmonParameters, TransmonSimulator
from transmon.metrics import (average_gate_fidelity, average_leakage, final_p2,
                              peak_p2, sample_counts, state_transfer_fidelity, total_leakage)
from transmon.sweeps import sweep_1d, sweep_2d


def test_target_x_identity_and_leakage_aware_fidelity():
    qubit = TransmonSimulator(TransmonParameters(dimension=2))
    assert average_gate_fidelity(qubit, DragPulse()) == pytest.approx(1, abs=1e-10)
    assert average_gate_fidelity(qubit, DragPulse(amplitude_scale=0)) == pytest.approx(1 / 3)
    assert average_leakage(qubit, DragPulse()) == 0
    transmon = TransmonSimulator(TransmonParameters(dimension=4))
    pulse = DragPulse(duration_ns=4, sigma_ns=0.8)
    result = transmon.run(pulse)
    assert peak_p2(result) >= final_p2(result) > 0
    assert total_leakage(result) > final_p2(result)
    assert state_transfer_fidelity(result) == result.populations[-1, 1]
    assert average_gate_fidelity(transmon, pulse) <= 1 - average_leakage(transmon, pulse) + 1e-10


def test_dissipative_gate_fidelity_under_amplitude_damping():
    simulator = TransmonSimulator(TransmonParameters(dimension=2, relaxation=True,
                                                     t1_ns=100, t2_ns=200))
    pulse = DragPulse(amplitude_scale=0)
    # Haar overlap with X after idle damping: average X expectation uses
    # relative Bloch contraction trace sqrt(s)-sqrt(s)-s = -s.
    expected = 0.5 - np.exp(-pulse.duration_ns / 100) / 6
    assert average_gate_fidelity(simulator, pulse) == pytest.approx(expected, abs=1e-11)


def test_seeded_sampling_and_sweep_shapes():
    p = [0.006, 0.99399, 0.00001]
    counts = sample_counts(p, 10_000, seed=763)
    assert counts.sum() == 10_000
    np.testing.assert_array_equal(counts, sample_counts(p, 10_000, seed=763))
    with pytest.raises(ValueError):
        sample_counts([0.1, 0.5, 0.2], 100)
    one = sweep_1d("x", [1, 2], lambda x: {"square": x**2})
    np.testing.assert_array_equal(one.values["square"], [1, 4])
    two = sweep_2d("x", [1, 2, 3], "y", [4, 5], lambda x, y: {"point": [x, y]})
    assert two.values["point"].shape == (3, 2, 2)
    np.testing.assert_array_equal(two.values["point"][2, 0], [3, 4])
