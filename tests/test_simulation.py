import argparse
import sys
import unittest
from pathlib import Path

import numpy as np


sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from simulated_superconductor import DragPulse, SimulatedSuperconductor, TransmonParameters
from single_x01_leakage import simulate


class SimulatedSuperconductorTests(unittest.TestCase):
    def test_pi_pulse_is_normalized_and_physical(self):
        system = SimulatedSuperconductor(TransmonParameters(t1_ns=1e12, t2_ns=1e12))
        final = system.apply(DragPulse(), system.ground_state(), dt_ns=0.04)
        populations = system.populations(final)
        self.assertAlmostEqual(float(populations.sum()), 1.0, places=10)
        self.assertGreater(populations[1], 0.9)
        self.assertGreater(populations[2], 0.0)

    def test_zero_angle_leaves_ground_state_unchanged(self):
        system = SimulatedSuperconductor(TransmonParameters(t1_ns=1e12, t2_ns=1e12))
        final = system.apply(DragPulse(angle_rad=0), system.ground_state(), dt_ns=0.05)
        np.testing.assert_allclose(system.populations(final), [1, 0, 0], atol=1e-10)

    def test_seeded_experiment_report(self):
        args = argparse.Namespace(
            f01_ghz=5.0, anharmonicity_ghz=-0.3, t1_ns=30_000.0,
            t2_ns=20_000.0, temperature_mk=15.0, thermal=False,
            duration_ns=20.0, sigma_ns=4.0, drag_ns=0.0,
            detuning_mhz=0.0, dt_ns=0.05, shots=1000, seed=763,
        )
        report = simulate(args)
        self.assertEqual(sum(report["measurement_counts"].values()), 1000)
        self.assertEqual(report["single_x01_leakage"], report["exact_populations"]["p2"])


if __name__ == "__main__":
    unittest.main()
