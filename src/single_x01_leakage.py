"""Simulate leakage produced by a single Gaussian/DRAG X01(pi) pulse."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from transmon import DragPulse, SolverOptions, TransmonParameters, TransmonSimulator
from transmon.metrics import final_p2, sample_counts


def simulate(args: argparse.Namespace) -> dict[str, object]:
    parameters = TransmonParameters(
        f01_ghz=args.f01_ghz,
        anharmonicity_ghz=args.anharmonicity_ghz,
        t1_ns=args.t1_ns,
        t2_ns=args.t2_ns,
        temperature_mk=args.temperature_mk,
        relaxation=True,
        dephasing=True,
    )
    pulse = DragPulse(
        duration_ns=args.duration_ns,
        sigma_ns=args.sigma_ns,
        angle_rad=np.pi,
        drag_ns=args.drag_ns,
        detuning_ghz=args.detuning_mhz / 1000,
    )
    system = TransmonSimulator(parameters)
    initial = "thermal" if args.thermal else np.diag([1.0, 0.0, 0.0])
    result = system.run(pulse, initial, options=SolverOptions(method="rk4", dt_ns=args.dt_ns))
    exact = result.populations[-1]
    counts = sample_counts(exact, args.shots, args.seed)
    measured = counts / args.shots
    return {
        "system": {key: value for key, value in asdict(parameters).items()
                   if key not in ("dimension", "relaxation", "dephasing")},
        "pulse": {key: value for key, value in asdict(pulse).items()
                  if key not in ("shape", "amplitude_scale")},
        "integration_dt_ns": args.dt_ns,
        "initial_state": "thermal" if args.thermal else "ground",
        "shots": args.shots,
        "seed": args.seed,
        "exact_populations": {f"p{level}": float(value) for level, value in enumerate(exact)},
        "measurement_counts": {f"n{level}": int(value) for level, value in enumerate(counts)},
        "measured_populations": {f"p{level}": float(value) for level, value in enumerate(measured)},
        "single_x01_leakage": final_p2(result),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--f01-ghz", type=float, default=5.0)
    parser.add_argument("--anharmonicity-ghz", type=float, default=-0.30)
    parser.add_argument("--t1-ns", type=float, default=30_000.0)
    parser.add_argument("--t2-ns", type=float, default=20_000.0)
    parser.add_argument("--temperature-mk", type=float, default=15.0)
    parser.add_argument("--thermal", action="store_true", help="Start in thermal equilibrium instead of |0>.")
    parser.add_argument("--duration-ns", type=float, default=20.0)
    parser.add_argument("--sigma-ns", type=float, default=4.0)
    parser.add_argument("--drag-ns", type=float, default=0.0)
    parser.add_argument("--detuning-mhz", type=float, default=0.0)
    parser.add_argument("--dt-ns", type=float, default=0.02)
    parser.add_argument("--shots", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=763)
    parser.add_argument("--output", type=Path, help="Write the JSON report to this path instead of the default timestamped folder under results/.")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    started_at = datetime.now()
    try:
        report = simulate(args)
    except (ValueError, FloatingPointError) as error:
        parser.error(str(error))
    encoded = json.dumps(report, indent=2, allow_nan=False) + "\n"
    output = args.output
    try:
        if output is None:
            script = Path(__file__)
            run_name = f"{started_at:%m-%d-%H-%M-%S}-{script.name}"
            run_dir = script.resolve().parents[1] / "results" / run_name
            run_dir.mkdir(parents=True, exist_ok=True)
            output = run_dir / "result.json"
        with output.open("x", encoding="utf-8") as report_file:
            report_file.write(encoded)
    except FileExistsError as error:
        parser.error(f"Output path already exists: {error.filename}")
    except OSError as error:
        parser.error(f"Could not save the JSON report: {error}")
    print(encoded, end="")
    print(f"Saved report to {output}", file=sys.stderr)


if __name__ == "__main__":
    main()
