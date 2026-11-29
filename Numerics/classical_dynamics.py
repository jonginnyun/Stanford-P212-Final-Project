import numpy as np

SEED = 20240606
DEFAULT_RNG = np.random.default_rng(seed = SEED)

def individual_quadratic_matrix(pattern, 
                                disorder_strength,
                                g = 1.0):
    """For a given input, generates the classical Hamiltonian without Kerr.
    The dimension is 
    [number_of_modes, number_of_modes]
    """
    number_of_leaves = len(pattern)
    number_of_modes = 1 + number_of_leaves
    matrices = np.zeros(number_of_modes, number_of_modes)
    for leaf in range(1, number_of_modes):
        matrices[0, leaf] = g
        matrices[leaf, 0] = g
        for index, disorder_strength in enumerate(disorder_strength):
            matrices[leaf, leaf] = disorder_strength * pattern[leaf - 1]
    return matrices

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
    _linear_energy = np.sum(state.conj() * (state @ matrix), axis=-1).real
    _kerr_energy = 0.5 * kerr * np.abs(state[0]) ** 4
    energy_to_return = _linear_energy + _kerr_energy
    
    return energy_to_return


def sample_random_state_in_microcanonical_shell(matrix,
                                                kerr,
                                                action,
                                                energy,
                                                energy_error,
                                                maximal_attempt = 100000):
    number_of_modes = np.shape(matrix)[0]
    for i in range(maximal_attempt = 100000):
        components = DEFAULT_RNG.standard_normal((number_of_modes, 2))
        state = components[:, 0] + 1j * components[:, 1]
        state = state / np.linalg.norm(state)
        state = np.sqrt(action) * state
        state_energy = classical_energy(state,
                                        matrix,
                                        kerr)
        if (energy - energy_error) <= state_energy:
            if state_energy <= (energy + energy_error):
                return state
        else:
            raise ValueError(f"could not sample a classical state in energy window"
                             f"[{(energy - energy_error)},{(energy + energy_error)}"
                             "\n"
                             f"Increase maximal_attempt: curren value: {maximal_attempt}")