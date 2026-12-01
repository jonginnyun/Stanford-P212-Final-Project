from functools import lru_cache
from math import ceil

import numpy as np

if __package__:
    from .classical_dynamics import classical_energy
else:
    from classical_dynamics import classical_energy


def initial_tangent(random, number_of_modes, state=None):
    """Draw a unit tangent using the supplied generator.

    By default, draw in the full space of complex mode amplitudes. Supplying a
    nonzero state removes the complex projection along it, so the perturbation
    preserves action to first order and has no initial common-phase component.
    """
    real_part = random.standard_normal(number_of_modes)
    imaginary_part = random.standard_normal(number_of_modes)
    tangent = real_part + 1j * imaginary_part
    if state is not None:
        state = np.asarray(state)
        if state.shape != tangent.shape or number_of_modes < 2:
            raise ValueError("Projecting requires a matching state with at least two modes.")
        action = np.vdot(state, state).real
        if action == 0:
            raise ValueError("Projecting requires a nonzero state.")
        tangent -= state * (np.vdot(state, tangent) / action)
    return tangent / np.linalg.norm(tangent)


def nonlinear_kick(state, 
                   tangent, 
                   kerr, 
                   duration):
    """Advance the Kerr flow and its tangent for duration in ms, 
    with K in kHz."""
    hub = state[0]
    hub_tangent = tangent[0]
    hub_occupation = np.abs(hub) ** 2
    occupation_change = 2 * (np.conj(hub) * hub_tangent).real
    phase_coefficient = 2 * np.pi * kerr * duration
    rotation = np.exp(-1j * phase_coefficient * hub_occupation)
    tangent[0] = rotation * (hub_tangent - 1j * phase_coefficient * hub * occupation_change)
    state[0] = hub * rotation


def linear_propagator(energies, vectors, duration):
    """Build V exp(-i 2π E t) V† using cyclic energies in kHz and 
    duration in ms."""
    phases = np.exp(-1j * 2 * np.pi * duration * energies)
    return vectors @ np.diag(phases) @ vectors.conj().T


def integrate(state, 
              tangent, 
              matrix, 
              kerr, 
              checkpoints, 
              step, 
              renormalize_interval=1.0,
              *,
              backend="numpy"):
    """Evolve one state and tangent using kHz and ms, returning rates in 1/ms.

    Checkpoints, step and renormalize_interval are all in ms. Checkpoints must
    be increasing positive multiples of the renormalization interval. Each
    interval is split into equal steps of size no larger than step. Matrix and
    Kerr are in cyclic kHz. Energy drift is in kHz and action drift is dimensionless.
    At the end of each interval, record the length of the full tangent and
    rescale it to unit length. Each rate is the sum of the log stretch factors
    divided by elapsed time, including the initial alignment transient.
    Use backend="numba" to compile the split-step and renormalization loop.
    """
    if backend not in ("numpy", "numba"):
        raise ValueError("The Lyapunov backend must be 'numpy' or 'numba'.")
    checkpoints = np.asarray(checkpoints, dtype=float)
    if not np.isfinite(step) or step <= 0:
        raise ValueError("The maximum step must be finite and positive.")
    if not np.isfinite(renormalize_interval) or renormalize_interval <= 0:
        raise ValueError("The renormalization interval must be finite and positive.")
    if checkpoints.ndim != 1 or checkpoints.size == 0 or not np.all(np.isfinite(checkpoints)):
        raise ValueError("Supply a nonempty, one-dimensional sequence of finite checkpoints.")
    interval_positions = checkpoints / renormalize_interval
    rounded_positions = np.rint(interval_positions)
    if (
        rounded_positions[0] < 1
        or np.any(np.diff(rounded_positions) <= 0)
        or not np.allclose(interval_positions, rounded_positions, rtol=0, atol=1e-9)
    ):
        raise ValueError("Checkpoints must be increasing positive multiples of the interval.")
    intervals = rounded_positions.astype(int)
    steps_per_interval = ceil(renormalize_interval / step)
    step_duration = renormalize_interval / steps_per_interval

    state = np.array(state, dtype=complex, copy=True)
    tangent = np.array(tangent, dtype=complex, copy=True)
    initial_length = np.linalg.norm(tangent)
    if initial_length == 0:
        raise ValueError("The initial tangent must be nonzero.")
    tangent /= initial_length
    start_energy = classical_energy(state, matrix, kerr)
    start_action = np.sum(np.abs(state) ** 2)
    # Three symmetric Kerr–linear–Kerr steps (Yoshida) share their boundary Kerr kicks.
    outer_weight = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
    middle_weight = 1.0 - 2.0 * outer_weight
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    outer_linear_step = linear_propagator(eigenvalues, eigenvectors, outer_weight * step_duration)
    middle_linear_step = linear_propagator(eigenvalues, eigenvectors, middle_weight * step_duration)
    end_kick_duration = 0.5 * outer_weight * step_duration
    inner_kick_duration = 0.5 * (outer_weight + middle_weight) * step_duration

    integrate_steps = _integrate_steps
    if backend == "numba":
        integrate_steps = _compiled_steps()
        # Numba's matrix products require the same dtype for both operands.
        matrix = np.ascontiguousarray(matrix, dtype=np.complex128)
        outer_linear_step = np.ascontiguousarray(outer_linear_step, dtype=np.complex128)
        middle_linear_step = np.ascontiguousarray(middle_linear_step, dtype=np.complex128)
        kerr = float(kerr)
        renormalize_interval = float(renormalize_interval)
    return integrate_steps(
        state, tangent, matrix, kerr, intervals, steps_per_interval, renormalize_interval,
        outer_linear_step, middle_linear_step, end_kick_duration, inner_kick_duration,
        start_energy, start_action,
    )


def _integrate_steps(
    state, tangent, matrix, kerr, intervals, steps_per_interval, renormalize_interval,
    outer_linear_step, middle_linear_step, end_kick_duration, inner_kick_duration,
    start_energy, start_action,
):
    sum_log_stretch = 0.0
    energy_drift = 0.0
    action_drift = 0.0
    estimates = np.empty(len(intervals))
    next_checkpoint = 0
    for interval in range(1, intervals[-1] + 1):
        for _ in range(steps_per_interval):
            nonlinear_kick(state, tangent, kerr, end_kick_duration)
            state, tangent = outer_linear_step @ state, outer_linear_step @ tangent
            nonlinear_kick(state, tangent, kerr, inner_kick_duration)
            state, tangent = middle_linear_step @ state, middle_linear_step @ tangent
            nonlinear_kick(state, tangent, kerr, inner_kick_duration)
            state, tangent = outer_linear_step @ state, outer_linear_step @ tangent
            nonlinear_kick(state, tangent, kerr, end_kick_duration)
        # Each interval starts with a unit tangent, so its final length is the stretch factor.
        stretch_factor = np.linalg.norm(tangent)
        sum_log_stretch += np.log(stretch_factor)
        tangent /= stretch_factor

        current_action = np.sum(np.abs(state) ** 2)
        energy_drift = max(energy_drift, abs(classical_energy(state, matrix, kerr) - start_energy))
        action_drift = max(action_drift, abs(current_action - start_action))
        if interval == intervals[next_checkpoint]:
            elapsed_time = interval * renormalize_interval
            estimates[next_checkpoint] = sum_log_stretch / elapsed_time
            next_checkpoint += 1
    return estimates, energy_drift, action_drift


@lru_cache(maxsize=1)
def _compiled_steps():
    try:
        from numba import njit
        from numba.extending import register_jitable
    except ImportError as error:
        raise ImportError("Install Numba or select backend='numpy' for Lyapunov integration.") from error

    register_jitable(nonlinear_kick)
    register_jitable(classical_energy)
    # Disk-cache the package import so workers can reload it as Numerics.lyapunov.
    # The legacy bare import uses a different module name for the same source file.
    return njit(cache=bool(__package__), fastmath=False)(_integrate_steps)


def warm_up_numba():
    """Compile or load the worker signature using a one-step dummy trajectory."""
    integrate([1.0], [1.0j], np.zeros((1, 1)), 0.0, [1.0], 1.0, backend="numba")
