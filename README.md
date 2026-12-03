# closed-loop-nn

## Single-X01 leakage simulation

The `simulation` branch includes a dependency-light three-level transmon model.
It evolves a density matrix under a Gaussian/DRAG drive in the rotating frame,
including finite anharmonicity, T1 relaxation, pure dephasing, and optional
thermal initialization.

Run the default single-pulse experiment from the repository root:

```bash
python3 src/single_x01_leakage.py
```

The command prints a JSON report with exact post-pulse populations, seeded
finite-shot counts, and `single_x01_leakage` (the exact P2 population). It also
saves the report to `results/MM-DD-HH-MM-SS-single_x01_leakage.py/result.json`
using the local time when the run starts. Use `--output` to choose a different
file. For example:

```bash
python3 src/single_x01_leakage.py --drag-ns 0.53 --output leakage.json
python3 src/single_x01_leakage.py --thermal --shots 50000 --seed 42
```

Use `python3 src/single_x01_leakage.py --help` for all physical and numerical
parameters. Run the tests with:

```bash
python3 -m unittest discover -s tests -v
```
