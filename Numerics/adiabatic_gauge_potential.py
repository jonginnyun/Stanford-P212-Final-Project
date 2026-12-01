
import numpy as np

from energy_basis import operator_in_energy_basis


def agp_norm_squared(energies_khz,
                     eigenvectors,
                     probe_operator,
                     regularizer_khz):
    probe_in_energy_basis = operator_in_energy_basis(eigenvectors, probe_operator)
    energy_differences_khz = energies_khz[:, None] - energies_khz[None, :]
    squared_gaps = energy_differences_khz**2
    prefactor = squared_gaps / (squared_gaps + regularizer_khz**2)**2
    squared_norm = np.sum(np.abs(probe_in_energy_basis)**2 * prefactor)
    return float(squared_norm / len(energies_khz))


def agp_rms_map(hopping_matrix,
                kerr_operator,
                disorder_operators,
                probe_operators,
                kerr_values_khz,
                disorder_values_khz,
                regularizer_khz):
    number_of_patterns = len(disorder_operators)
    number_of_probes = len(probe_operators)
    rms_norms = np.zeros((len(kerr_values_khz), len(disorder_values_khz)))

    for kerr_index, kerr_khz in enumerate(kerr_values_khz):
        hamiltonian_without_disorder = hopping_matrix + kerr_khz * kerr_operator
        for disorder_index, disorder_khz in enumerate(disorder_values_khz):
            sum_of_squared_norms = 0.0
            for disorder_operator in disorder_operators:
                hamiltonian_matrix = hamiltonian_without_disorder + disorder_khz * disorder_operator
                energies_khz, eigenvectors = np.linalg.eigh(hamiltonian_matrix)
                for probe_operator in probe_operators:
                    sum_of_squared_norms += agp_norm_squared(
                        energies_khz, eigenvectors, probe_operator, regularizer_khz,
                    )
            mean_squared_norm = sum_of_squared_norms / (number_of_patterns * number_of_probes)
            rms_norms[kerr_index, disorder_index] = np.sqrt(mean_squared_norm)

    return rms_norms
