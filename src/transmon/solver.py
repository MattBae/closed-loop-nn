"""RK4 and independent adaptive DOP853 integration, with raw diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite

import numpy as np
from scipy.integrate import solve_ivp


@dataclass(frozen=True)
class SolverOptions:
    method: str = "scipy"
    dt_ns: float = 0.05
    rtol: float = 1e-10
    atol: float = 1e-12

    def __post_init__(self):
        if self.method not in ("rk4", "scipy"):
            raise ValueError("Choose rk4 or scipy.")
        if not all(isfinite(x) and x > 0 for x in (self.dt_ns, self.rtol, self.atol)):
            raise ValueError("Time spacing and solver tolerances must be positive and finite.")


@dataclass(frozen=True)
class NumericalDiagnostics:
    max_norm_error: float | None = None
    max_trace_error: float | None = None
    max_hermiticity_error: float | None = None
    min_density_eigenvalue: float | None = None


def diagnostics(states):
    if not np.isfinite(states).all():
        raise FloatingPointError("Evolution produced a non-finite state.")
    if states.ndim == 2:
        error = np.max(np.abs(np.sum(np.abs(states)**2, axis=1) - 1))
        return NumericalDiagnostics(max_norm_error=float(error))
    adjoint = states.swapaxes(-1, -2).conj()
    # Use the Hermitian part only for the diagnostic eigendecomposition.
    eigenvalues = np.linalg.eigvalsh((states + adjoint) / 2)
    return NumericalDiagnostics(
        max_trace_error=float(np.max(np.abs(np.trace(states, axis1=-2, axis2=-1) - 1))),
        max_hermiticity_error=float(np.max(np.abs(states - adjoint))),
        min_density_eigenvalue=float(eigenvalues.min()),
    )


def collapse_operators(parameters):
    n = np.arange(parameters.dimension, dtype=float)
    operators = []
    if parameters.relaxation:
        for level in range(1, parameters.dimension):
            decay = np.zeros((parameters.dimension, parameters.dimension))
            decay[level - 1, level] = np.sqrt(level / parameters.t1_ns)
            operators.append(decay)
    if parameters.pure_dephasing_per_ns > 0:
        operators.append(np.sqrt(2 * parameters.pure_dephasing_per_ns) * np.diag(n))
    return operators


def schrodinger_rhs(state, hamiltonian):
    return -1j * (hamiltonian @ state)


def lindblad_rhs(operators):
    terms = [(op, op.conj().T, op.conj().T @ op) for op in operators]

    def rhs(rho, hamiltonian):
        derivative = -1j * (hamiltonian @ rho - rho @ hamiltonian)
        for op, adjoint, product in terms:
            derivative += op @ rho @ adjoint - (product @ rho + rho @ product) / 2
        return derivative

    return rhs


def evolve(initial, pulse, hamiltonian, rhs, options):
    """Return samples on a uniform grid; dt_ns is the fixed RK4 step ceiling."""
    steps = max(1, ceil(pulse.duration_ns / options.dt_ns))
    times = np.linspace(0, pulse.duration_ns, steps + 1)
    if options.method == "scipy":
        def generator(time, flat):
            return rhs(flat.reshape(initial.shape), hamiltonian(*pulse.envelope(time))).ravel()

        solution = solve_ivp(
            generator, (0, pulse.duration_ns), initial.ravel(), method="DOP853",
            t_eval=times, rtol=options.rtol, atol=options.atol,
            max_step=pulse.duration_ns / 20,
        )
        if not solution.success:
            raise RuntimeError(solution.message)
        return times, solution.y.T.reshape((len(times), *initial.shape))

    stages = np.linspace(0, pulse.duration_ns, 2 * steps + 1)
    drive_i, drive_q = pulse.envelope(stages)
    matrices = (hamiltonian.static + drive_i[:, None, None] * hamiltonian.in_phase
                + drive_q[:, None, None] * hamiltonian.quadrature)
    states = np.empty((len(times), *initial.shape), dtype=complex)
    states[0] = initial
    dt = pulse.duration_ns / steps
    for index in range(steps):
        state = states[index]
        h0, hm, h1 = matrices[2 * index:2 * index + 3]
        k1 = rhs(state, h0)
        k2 = rhs(state + dt * k1 / 2, hm)
        k3 = rhs(state + dt * k2 / 2, hm)
        k4 = rhs(state + dt * k3, h1)
        states[index + 1] = state + dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return times, states
