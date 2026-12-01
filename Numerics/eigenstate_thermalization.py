"""Compare eigenstate occupations with microcanonical averages in one photon sector."""

import numpy as np

if __package__:
    from .energy_basis import operator_in_energy_basis
    from .level_statistics import bulk_slice
else:
    from energy_basis import operator_in_energy_basis
    from level_statistics import bulk_slice


def group_degenerate_energy_levels(energies,
                                  degeneracy_tolerance):
    """Groups degenerate energy levels within `degeneracy_tolerance`
    - Args:
        - energies: sorted array of energy levels.
        - degeneracy_tolerance: maximum allowed difference between consecutive levels to be considered degenerate.

    Returns:
        - A list of lists, where each inner list contains the indices of energy levels that are degenerate within the specified tolerance.
    """
    
    energy_groups = []
    for level_index in range(len(energies)):
        if level_index == 0:
            energy_groups.append([level_index])
        elif energies[level_index] - energies[level_index - 1] <= degeneracy_tolerance:
            energy_groups[-1].append(level_index)
        else:
            energy_groups.append([level_index])
    return energy_groups


def eigenstate_occupations(eigenvectors,
                          number_operator,
                          energy_groups):
    """Computes the occupations of each eigenstate with respect to the number operator, taking into account degenerate energy groups.

    Args:
        - eigenvectors: matrix of eigenvectors in the Fock basis.
        - number_operator: number operator matrix in the Fock basis.
        - energy_groups: list of lists of indices corresponding to degenerate energy levels.

    Returns:
        - Array of occupations for each eigenstate. Within a degenerate group,
          the occupations are the eigenvalues of the projected number operator.
    """
    occupation_matrix = operator_in_energy_basis(eigenvectors, number_operator)
    occupations = occupation_matrix.diagonal().real.copy()

    for energy_group in energy_groups:
        if len(energy_group) > 1:
            start_index = energy_group[0]
            stop_index = energy_group[-1] + 1
            block = occupation_matrix[start_index:stop_index, start_index:stop_index]
            occupations[start_index:stop_index] = np.linalg.eigvalsh(block)
    return occupations


def microcanonical_occupation(energies,
                              occupations,
                              energy_groups,
                              center_energy,
                              energy_half_width,
                              degeneracy_tolerance):
    """Returns the equal-weight occupation and level count in an energy interval.

    The shell is abs(E - center_energy) <= energy_half_width, including the
    boundary tolerance and complete degenerate groups. Occupations retain
    their input units; this function does not divide them by photon number.
    """
    energies = np.asarray(energies)
    occupations = np.asarray(occupations)
    if energy_half_width < 0:
        raise ValueError("The microcanonical energy half-width must be nonnegative.")
    distances = np.abs(energies - center_energy)
    selected_levels = distances <= energy_half_width + degeneracy_tolerance
    for energy_group in energy_groups:
        if np.any(selected_levels[energy_group]):
            selected_levels[energy_group] = True

    level_count = np.count_nonzero(selected_levels)
    if level_count == 0:
        raise ValueError("The microcanonical interval contains no energy levels. Increase its half-width.")
    return float(np.mean(occupations[selected_levels])), int(level_count)


def compare_eigenstate_and_microcanonical_occupations(energies,
                                                      eigenvectors,
                                                      number_operator,
                                                      photon_number,
                                                      energy_half_width,
                                                      edge_fraction,
                                                      degeneracy_tolerance):
    """Compares the eigenstate occupations with the microcanonical occupations for selected energy levels.

    Args:
        - energies: sorted array of energy levels.
        - eigenvectors: matrix of eigenvectors in the Fock basis.
        - number_operator: number operator matrix in the Fock basis.
        - photon_number: total number of photons in the system.
        - energy_half_width: half-width of the energy shell for microcanonical averaging.
        - edge_fraction: fraction of the spectrum considered as the bulk.
        - degeneracy_tolerance: maximum allowed difference between consecutive levels to be considered degenerate.

    Returns:
        - Dictionary containing eigenstate energies, eigenstate occupation fractions, microcanonical occupation fractions, and their differences.
    """
    energies = np.asarray(energies, dtype=float)
    eigenvectors = np.asarray(eigenvectors)

    energy_groups = group_degenerate_energy_levels(energies, degeneracy_tolerance)
    occupations = eigenstate_occupations(eigenvectors, number_operator, energy_groups)
    selected_targets = np.zeros(len(energies), dtype=bool)
    selected_targets[bulk_slice(len(energies), edge_fraction)] = True
    for energy_group in energy_groups:
        if np.any(selected_targets[energy_group]):
            selected_targets[energy_group] = True
    target_indices = np.arange(len(energies))[selected_targets]
    microcanonical_occupations = np.empty(len(target_indices))
    shell_level_counts = np.empty(len(target_indices), dtype=int)

    for target_position, level_index in enumerate(target_indices):
        microcanonical_value, level_count = microcanonical_occupation(
            energies, occupations, energy_groups, energies[level_index],
            energy_half_width, degeneracy_tolerance,
        )
        if level_count < 2:
            raise ValueError(
                f"The shell at level {level_index} contains only {level_count} level. "
                "Choose an energy half-width that includes multiple eigenstates."
            )
        microcanonical_occupations[target_position] = microcanonical_value
        shell_level_counts[target_position] = level_count

    occupation_fractions = occupations[target_indices] / photon_number
    microcanonical_fractions = microcanonical_occupations / photon_number
    differences = occupation_fractions - microcanonical_fractions

    return {
        "eigenstate_energies": energies[target_indices].copy(),
        "eigenstate_occupation_fractions": occupation_fractions,
        "microcanonical_occupation_fractions": microcanonical_fractions,
        "occupation_fraction_differences": differences,
        "mean_absolute_occupation_fraction_difference": np.mean(np.abs(differences)),
        "shell_level_counts": shell_level_counts,
        "energy_half_width": float(energy_half_width),
    }
