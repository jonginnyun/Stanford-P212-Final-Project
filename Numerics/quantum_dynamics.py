"""Quantum occupation dynamics with H/h in kHz and time in ms."""

import numpy as np

if __package__:
    from .eigenstate_thermalization import group_degenerate_energy_levels, microcanonical_occupation
    from .energy_basis import operator_in_energy_basis
    from .hamiltonian import central_boson_hamiltonian, complete_fock_basis, n_i_k_pow
else:
    from eigenstate_thermalization import group_degenerate_energy_levels, microcanonical_occupation
    from energy_basis import operator_in_energy_basis
    from hamiltonian import central_boson_hamiltonian, complete_fock_basis, n_i_k_pow


def occupation_time_trace(energies_khz,
                          eigenvectors,
                          initial_state,
                          occupation_operator,
                          times_ms):
    """Calculates <psi(t)|n|psi(t)> for one initial state.

    Args:
        - energies_khz: sorted eigenvalues of H/h in cyclic kHz.
        - eigenvectors: energy eigenstates stored as columns in the Fock basis.
        - initial_state: one state vector in the same Fock basis.
        - occupation_operator: number-operator matrix in the Fock basis.
        - times_ms: one-dimensional array of measurement times in ms.

    Each time is evaluated directly from the energy eigenstates. The factor
    2*pi converts cyclic frequencies to the phase in exp(-2*pi*i*(H/h)*t).
    """
    initial_energy_coefficients = eigenvectors.conj().T @ initial_state
    occupations = np.zeros(len(times_ms))

    for time_index, time_ms in enumerate(times_ms):
        energy_phases = np.exp(-2j * np.pi * energies_khz * time_ms)
        evolved_energy_coefficients = initial_energy_coefficients * energy_phases
        evolved_state = eigenvectors @ evolved_energy_coefficients
        occupation = evolved_state.conj() @ occupation_operator @ evolved_state
        occupations[time_index] = occupation.real

    return occupations


def infinite_time_occupation(initial_energy_coefficients,
                             occupation_matrix,
                             energy_groups):
    """Returns the infinite-time occupation, retaining degenerate coherences.

    Adapted from HubOccupation.diagonal_ensemble in the old thermalization.py.
    Coefficients and the occupation matrix must use the same energy eigenbasis.
    """
    occupation = 0.0
    for energy_group in energy_groups:
        start_index = energy_group[0]
        stop_index = energy_group[-1] + 1
        block_coefficients = initial_energy_coefficients[start_index:stop_index]
        block_matrix = occupation_matrix[start_index:stop_index, start_index:stop_index]
        occupation += (block_coefficients.conj() @ block_matrix @ block_coefficients).real
    return float(occupation)


def occupation_traces_and_averages_for_kerr_values(photon_number,
                                                   number_of_leaves,
                                                   g_list,
                                                   kerr_values_khz,
                                                   disorder_strength_khz,
                                                   disorder_pattern,
                                                   initial_fock_state,
                                                   times_ms,
                                                   energy_half_width_khz,
                                                   degeneracy_tolerance_khz):
    """Calculates traces and reference occupations for one preparation at each K.

    Hamiltonian coefficients are cyclic kHz and times are ms. The same disorder
    pattern and Fock preparation are used at each K. Each Hamiltonian is
    diagonalized once. The microcanonical interval is centered at the initial
    state's mean energy and uses the supplied fixed half-width in kHz.

    Returns one dictionary per K containing the trace, both average occupations
    in photons, initial mean energy, and number of microcanonical levels.
    """
    fock_basis = complete_fock_basis(photon_number, number_of_leaves + 1)
    basis_index = fock_basis.index(tuple(initial_fock_state))
    initial_state = np.zeros(len(fock_basis), dtype=complex)
    initial_state[basis_index] = 1.0
    impurity_number_operator = n_i_k_pow(fock_basis, mode_index=0, k=1)
    leaf_detunings_khz = disorder_strength_khz * np.asarray(disorder_pattern)
    occupation_results = []

    for kerr_khz in kerr_values_khz:
        hamiltonian_matrix = central_boson_hamiltonian(
            N=photon_number,
            number_of_leaves=number_of_leaves,
            g_list=g_list,
            K=kerr_khz,
            delta_list=leaf_detunings_khz,
            return_basis=False,
        )
        energies_khz, eigenvectors = np.linalg.eigh(hamiltonian_matrix)
        occupation_trace = occupation_time_trace(
            energies_khz, eigenvectors, initial_state,
            impurity_number_operator, times_ms,
        )
        energy_groups = group_degenerate_energy_levels(energies_khz, degeneracy_tolerance_khz)
        initial_energy_coefficients = eigenvectors.conj().T @ initial_state
        mean_energy_khz = float(np.abs(initial_energy_coefficients)**2 @ energies_khz)
        occupation_matrix = operator_in_energy_basis(eigenvectors, impurity_number_operator)
        microcanonical_value, level_count = microcanonical_occupation(
            energies_khz, occupation_matrix.diagonal().real, energy_groups,
            mean_energy_khz, energy_half_width_khz, degeneracy_tolerance_khz,
        )
        infinite_time_value = infinite_time_occupation(
            initial_energy_coefficients, occupation_matrix, energy_groups,
        )
        occupation_results.append({
            "occupation_time_trace": occupation_trace,
            "infinite_time_occupation": infinite_time_value,
            "microcanonical_occupation": microcanonical_value,
            "mean_energy_khz": mean_energy_khz,
            "microcanonical_level_count": level_count,
        })

    return occupation_results
