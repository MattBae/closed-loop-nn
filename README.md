# Transmon leakage and IQ readout

This PHYS 763 project studies how transmon anharmonicity and microwave control affect leakage during and after a single X01 gate. The experiments vary parameters of a shared Hamiltonian, so their leakage probabilities describe the same dynamics.

The integrated-IQ benchmark is a separate experiment on measured Qolab data. It compares binary readout classifiers for each qubit using preparation labels.

## Installation and notebooks

From the repository root, use Python 3.9 or newer and a pip version that supports editable installs through PEP 660.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name transmon --display-name "Python (transmon)"
jupyter lab
```

Open a notebook from `notebook/leakage/`, select **Python (transmon)** (or the workspace `.venv` in VS Code), and run the cells in order. Change the configuration cell and rerun the dependent cells to explore a new setting. Each leakage notebook exports compressed NumPy arrays and `parameters.json` under `results/<notebook>/` and 300 dpi PNGs under `figures/<notebook>/`. Rerunning a notebook replaces its named exports.

- `notebook/leakage/` contains numerical simulations and plots of level-2 population during and after a gate.
- `notebook/readout/` contains the measured-IQ classifier experiments described below.

For package-only usage, run `python -m pip install -e .`. The full requirements file includes that editable install and adds notebook and test dependencies.

| Notebook | Research question |
| --- | --- |
| [00 · Baseline](notebook/leakage/00_baseline.ipynb) | What are the pulse spectrum, leakage trajectory, residual leakage, and solver and truncation sensitivity of the reference X01 pulse? |
| [01 · Anharmonicity](notebook/leakage/01_anharmonicity.ipynb) | How does the GE–EF spacing affect a nominal π pulse at 10, 20, and 40 ns? |
| [02 · Off-resonant driving](notebook/leakage/02_off_resonant_driving.ipynb) | How do duration, amplitude, carrier detuning, and derivative quadrature affect leakage and X performance? |
| [03 · Combined analysis](notebook/leakage/03_combined_analysis.ipynb) | How does leakage depend jointly on anharmonicity and gate duration, and how do Gaussian and DRAG pulses compare? |

## Integrated IQ readout benchmark

Keep the original Qolab export in `notebook/readout/data/#8_07_iq_blobs_145850/` and run these notebooks in order with the workspace `.venv`. The full requirements file installs the readout dependencies. For a package-only install with readout support, run `python -m pip install -e '.[readout]'`. The acquisition folder is Git-ignored because it can contain private QUAM metadata. The notebooks read the raw and fit HDF5 files, `data.json`, and allowlisted fields from `node.json`. They never load the QUAM state or wiring files at runtime.

1. [00 · Data exploration](notebook/readout/00_data_exploration.ipynb) validates the paired ground/excited streams, plots the measured IQ blobs, and checks the archived calibration.
2. [01 · Classifier comparison](notebook/readout/01_classifier_comparison.ipynb) evaluates all models independently on each qubit with three repeats of five paired, stratified folds. Set `SELECTED_QUBIT` for inline figures and `REUSE_RESULTS` to reuse a compatible saved benchmark.
3. [02 · Statistical analysis](notebook/readout/02_statistical_analysis.ipynb) reloads the held-out benchmark for paired comparisons, fits learning curves, and repeats evaluation with contiguous acquisition blocks.

`src/readout/` contains the loader and calibration records (`data_loader`), training-time IQ transformations (`preprocessing`), classifiers (`classifiers`), scoring and moving-block uncertainty (`metrics`), split and artifact handling (`evaluation`), and Matplotlib plots (`visualization`). Results are stored as NPZ and JSON in `results/readout/`, with 300 dpi figures in `figures/readout/`. The benchmark NPZ includes split identifiers and out-of-fold predictions, scores, and any native probabilities. Figure-only full-data fits are separate from scoring.

M0 reproduces the projection and threshold calibration in Qolab's `07_iq_blobs.py` and `calibration_utils.iq_blobs.analysis.fit_raw_data`. The stored `iw_angle` defines `I′ = I cos(angle) − Q sin(angle)`. M0 aligns the training centroids, then uses the original Nelder–Mead count-error search seeded at the midpoint of the projected means. The binary decision uses the GE threshold. RUS serves active reset. The full-sample check reproduces the archived Q1/Q2 confusion matrices and the archived 88.40%/92.75% fidelities. For comparison on held-out data M0 learns its angle and threshold again in every outer fold.

Preparation labels describe the intended state and can include state preparation and measurement (SPAM) errors. Assignment fidelity is the mean of ground- and excited-preparation correct-assignment rates. Within a qubit, the paired bootstrap averages repeated predictions per shot before resampling contiguous runs, and the simultaneous gain intervals address the family of candidate comparisons. These intervals condition on the observed fits and acquisition, and contiguous-block scores test within-session sensitivity only. Model probabilities and software timings do not establish true-state probabilities or controller latency.

## Model and conventions

The truncated Duffing Hamiltonian is evaluated in the drive frame under the rotating-wave approximation. Its diagonal entries are `Δ n + α n(n−1)/2`, with `Δ = ω01 − ωdrive` and `α = ω12 − ω01`. The drive couples adjacent states, with raising matrix elements `sqrt(n+1) (ΩI + iΩQ)/2`. The model approximates higher transition spacings by constant anharmonicity and the relative dipoles by oscillator matrix elements. Use it in the weakly anharmonic, near-resonant regime where those approximations and the rotating-wave approximation are appropriate. Check truncation with 4–6 levels, especially for short gates and weak anharmonicity.

Frequencies exposed by the package are in GHz, sweep axes are labeled in MHz, and time is in ns. Internal angular frequencies are in rad/ns. `detuning_ghz` is `f_drive − f01`. The in-phase pulse area is `angle_rad × amplitude_scale`. For DRAG, `Q = drag_ns × dI/dt` and `drag_ns = −β/α`, with dimensionless `β` and angular `α`. The raising-envelope convention gives first-order EF cancellation at `β = +1` on GE resonance. Endpoint-shifted Gaussian I vanishes at both edges, with finite one-sided Q values when DRAG is enabled. Both raised-cosine quadratures vanish at the edges.

Coherent evolution uses a state vector for pure inputs. Mixed initial states and dissipative evolution use a density matrix. Optional relaxation consists of downward adjacent transitions with rates `n/T1`. Optional pure dephasing uses the reference rate `1/T2 − 1/(2T1)`. The switches turn each process on or off independently. Thermal initialization sets the starting Boltzmann populations. Dissipation uses the same downward-only model at every initialization temperature.

The provisional Qolab Q3 spectroscopy estimate is `α/2π = −303 ± 5 MHz` ([preliminary experimental report, §2.3](document/Experimental_Results.pdf)). The baseline uses its central value, 5.0 GHz for GE, a 20 ns Gaussian with 4 ns sigma, zero carrier offset, zero DRAG, and three levels initialized in the ground state. It uses coherent evolution. The remaining simulation values, including T1, T2, and temperature defaults for optional runs, are illustrative. The 20 ns point on the combined maps pairs the spectroscopy estimate with the illustrative gate duration.

## Package usage

```python
from transmon import DragPulse, SolverOptions, TransmonParameters, TransmonSimulator
from transmon.metrics import final_p2, peak_p2, total_leakage, state_transfer_fidelity

simulator = TransmonSimulator(TransmonParameters(dimension=3))
pulse = DragPulse(duration_ns=20, sigma_ns=4)
result = simulator.run(pulse, initial=0, options=SolverOptions(method="scipy"))
print(final_p2(result), peak_p2(result), total_leakage(result), state_transfer_fidelity(result))
print(result.diagnostics)
```

`parameters`, `hamiltonian`, and `pulses` define the model. `solver` contains fixed-step RK4 and SciPy's adaptive DOP853 integration. `simulator` validates the input and returns the time grid, I/Q waveforms, raw states, populations, and numerical diagnostics. Set `initial` to a level index, a normalized state vector, a density matrix, or `"thermal"`. `metrics` computes scientific outcomes and optionally samples ideal measurements. `sweeps` evaluates callbacks over one or two ordered axes and returns labeled numerical arrays.

`dt_ns` is a step ceiling in RK4 and the requested output spacing in the adaptive solver. Check the raw norm or density-matrix trace, Hermiticity, and minimum eigenvalue. Refine the time grid to resolve peak leakage and use smaller fixed steps or tighter adaptive tolerances to resolve very small residuals. Independently increase the Hilbert-space dimension to assess truncation error. Exported sweeps use fixed-step RK4 and the configuration records its step size.

`final_p2` and `peak_p2` use level 2 alone. `total_leakage` sums final populations over all levels 2 and above. For a `|0⟩` input, state-transfer fidelity is `P1(T)`. Average X fidelity averages the target state overlap over computational input states and keeps the full cost of population that leaves the computational subspace. The coherent calculation uses the [projected trace formula](https://arxiv.org/abs/quant-ph/0701138). The dissipative calculation averages the six Pauli eigenstates. Nominal π area and actual X-gate calibration are distinct. A pulse can have low leakage and still incur rotation or phase error.

## Tests and legacy report

```bash
python -m pytest -q
python src/single_x01_leakage.py --help
```

The existing single-pulse JSON command uses the package and retains the original report fields, `−300 MHz` anharmonicity default, and dissipative settings for comparison with historical runs. Its numerical populations are separate from the ideal finite-shot counts. The new research baseline is defined in Notebook 00.
