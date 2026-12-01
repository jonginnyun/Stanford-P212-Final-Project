import numpy as np

SEED = 20240606
DEFAULT_RNG = np.random.default_rng(seed = SEED)

def individual_quadratic_matrix(pattern, 
                                disorder_strength,
                                g = 1.0):
    """Return the quadratic matrix for a scalar disorder strength and shared coupling."""
    number_of_modes = 1 + len(pattern)
    matrix = np.zeros((number_of_modes, number_of_modes))
    matrix[0, 1:] = g
    matrix[1:, 0] = g
    for leaf_index, relative_detuning in enumerate(pattern, start=1):
        matrix[leaf_index, leaf_index] = disorder_strength * relative_detuning
    return matrix

def classical_energy(state,
           matrix,
           kerr):
    """Return H using the supplied matrix and Kerr coefficient for a given state.
    
    Args:
        - state: [z_m, z_s1, ...]
        - matrix: Refer `individual_quadratic_matrix`
        - kerr: Kerr value.
    
    Return:
        - energy: float
    """
    linear_energy = np.vdot(state, matrix @ state).real
    kerr_energy = 0.5 * kerr * np.abs(state[0]) ** 4
    return linear_energy + kerr_energy


def sample_random_state_in_microcanonical_shell(matrix,
                                                kerr,
                                                action,
                                                energy,
                                                energy_error,
                                                maximal_attempt = 100000):
    """Draw on the fixed-action sphere until the energy is within the shell."""
    if action < 0 or energy_error < 0:
        raise ValueError("Action and energy half-width must be nonnegative.")

    number_of_modes = np.shape(matrix)[0]
    lower_energy = energy - energy_error
    upper_energy = energy + energy_error
    radius = np.sqrt(action)
    for _ in range(maximal_attempt):
        components = DEFAULT_RNG.standard_normal((number_of_modes, 2))
        state = components[:, 0] + 1j * components[:, 1]
        state *= radius / np.linalg.norm(state)
        if lower_energy <= classical_energy(state, matrix, kerr) <= upper_energy:
            return state

    raise ValueError(
        f"Could not sample a classical state in [{lower_energy}, {upper_energy}] "
        f"after {maximal_attempt} attempts."
    )
