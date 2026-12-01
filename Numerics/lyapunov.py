import numpy as np

from classical_dynamics import classical_energy, SEED, DEFAULT_RNG


def initial_tangent(random, number_of_modes):
    """Draw one unit perturbation in the full space 
    of complex mode amplitudes."""
    real_part = DEFAULT_RNG.standard_normal(number_of_modes)
    imaginary_part = DEFAULT_RNG.standard_normal(number_of_modes)
    tangent = real_part + 1j * imaginary_part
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
    occupation_change = 2 * (hub.conj() * hub_tangent).real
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
              renormalize_interval=1.0):
    """Evolve one state and tangent using kHz and ms, returning rates in 1/ms.

    Checkpoints, step and renormalize_interval are all in ms. Matrix and Kerr
    are in cyclic kHz. Returned energy drift is in kHz and action drift is dimensionless.
    At the end of each interval, record the length of the full tangent and
    rescale it to unit length. Each rate is the sum of the log stretch factors
    divided by elapsed time, including the initial alignment transient.
    """
    checkpoints = np.asarray(checkpoints, dtype=float)
    state = np.array(state, dtype=complex, copy=True)
    tangent = np.array(tangent, dtype=complex, copy=True)
    initial_length = np.linalg.norm(tangent)
    tangent /= initial_length
    start_energy = classical_energy(state, matrix, kerr)
    start_action = np.sum(abs(state) ** 2)
    sum_log_stretch = 0.0
    energy_drift = 0.0
    action_drift = 0.0
    estimates = []
    steps_per_interval = round(renormalize_interval / step)
    intervals = np.rint(checkpoints / renormalize_interval).astype(int)
    # Three symmetric Kerr–linear–Kerr steps (Yoshida) share their boundary Kerr kicks.
    outer_weight = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
    middle_weight = 1.0 - 2.0 * outer_weight
    eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    outer_linear_step = linear_propagator(eigenvalues, eigenvectors, outer_weight * step)
    middle_linear_step = linear_propagator(eigenvalues, eigenvectors, middle_weight * step)
    end_kick_duration = 0.5 * outer_weight * step
    inner_kick_duration = 0.5 * (outer_weight + middle_weight) * step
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

        current_action = np.sum(abs(state) ** 2)
        energy_drift = max(energy_drift, abs(classical_energy(state, matrix, kerr) - start_energy))
        action_drift = max(action_drift, abs(current_action - start_action))
        if interval in intervals:
            elapsed_time = interval * renormalize_interval
            estimates.append(sum_log_stretch / elapsed_time)
    return np.asarray(estimates), energy_drift, action_drift
