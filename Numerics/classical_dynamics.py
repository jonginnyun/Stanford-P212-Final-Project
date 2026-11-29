import numpy as np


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

