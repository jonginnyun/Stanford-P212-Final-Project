"""Quantum occupation dynamics with H/h in kHz and time in ms."""

import numpy as np

if __package__:
    from .hamiltonian import central_boson_hamiltonian, complete_fock_basis, n_i_k_pow
else:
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


def occupation_traces_for_kerr_values(photon_number,
                                      number_of_leaves,
                                      g_list,
                                      kerr_values_khz,
                                      disorder_strength_khz,
                                      disorder_pattern,
                                      initial_fock_state,
                                      times_ms):
    """Calculates one occupation trace per K for the same Fock preparation.

    The disorder pattern is fixed for all traces. Hamiltonian coefficients are
    cyclic kHz and times are ms. The basis and number operator are built once.
    Returns a list of traces in the same order as kerr_values_khz.
    """
    fock_basis = complete_fock_basis(photon_number, number_of_leaves + 1)
    basis_index = fock_basis.index(tuple(initial_fock_state))
    initial_state = np.zeros(len(fock_basis), dtype=complex)
    initial_state[basis_index] = 1.0
    impurity_number_operator = n_i_k_pow(fock_basis, mode_index=0, k=1)
    leaf_detunings_khz = disorder_strength_khz * np.asarray(disorder_pattern)
    occupation_time_traces = []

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
        occupation_time_traces.append(occupation_trace)

    return occupation_time_traces
