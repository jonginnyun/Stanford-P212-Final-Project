import numpy as np

if __package__:
    from .energy_basis import operator_in_energy_basis
else:
    from energy_basis import operator_in_energy_basis


def _check_regularizer(regularizer_khz):
    if not np.isfinite(regularizer_khz) or regularizer_khz <= 0:
        raise ValueError("The regularizer must be finite and positive.")


def agp_norm_squared(energies_khz,
                     eigenvectors,
                     probe_operator,
                     regularizer_khz):
    """Return the squared regularized AGP norm, averaged over eigenstates.

    Eigenvectors are columns, and the probe may be a matrix or its diagonal.
    Energies and the positive regularizer use cyclic kHz. Equal-energy pairs
    contribute zero. For a dimensionless probe the result is in kHz**-2.
    """
    _check_regularizer(regularizer_khz)
    energies_khz = np.asarray(energies_khz, dtype=float)
    if energies_khz.ndim != 1 or energies_khz.size == 0:
        raise ValueError("Supply a nonempty one-dimensional energy spectrum.")

    eigenvectors = np.asarray(eigenvectors)
    if eigenvectors.ndim != 2 or eigenvectors.shape[1] != energies_khz.size:
        raise ValueError("Supply one eigenvector column per energy.")
    probe_operator = np.asarray(probe_operator)
    basis_dimension = eigenvectors.shape[0]
    if probe_operator.shape not in ((basis_dimension,), (basis_dimension, basis_dimension)):
        raise ValueError("The probe operator must match the eigenvector basis dimension.")

    probe_in_energy_basis = operator_in_energy_basis(eigenvectors, probe_operator)
    energy_differences_khz = energies_khz[:, None] - energies_khz[None, :]
    # Compute gap / (gap² + μ²) without squaring a very small regularizer.
    gap_scale_khz = np.hypot(energy_differences_khz, regularizer_khz)
    regularized_gaps = (energy_differences_khz / gap_scale_khz) / gap_scale_khz
    squared_norm = np.sum(np.abs(probe_in_energy_basis * regularized_gaps)**2)
    return float(squared_norm / len(energies_khz))


def agp_rms_map(hopping_matrix,
                kerr_operator,
                disorder_operators,
                probe_operators,
                kerr_values_khz,
                disorder_values_khz,
                regularizer_khz):
    """Return the AGP RMS map with Kerr rows and disorder-strength columns.

    Build H = hopping + K * kerr_operator + W * disorder_operator using
    equally shaped square matrices. At each point take the square root of
    the mean squared norm over probes and disorder realizations.
    """
    _check_regularizer(regularizer_khz)
    number_of_patterns = len(disorder_operators)
    number_of_probes = len(probe_operators)
    if number_of_patterns == 0 or number_of_probes == 0:
        raise ValueError("Supply at least one disorder operator and one probe operator.")

    hopping_matrix = np.asarray(hopping_matrix)
    matrix_shape = hopping_matrix.shape
    if hopping_matrix.ndim != 2 or matrix_shape[0] == 0 or matrix_shape[0] != matrix_shape[1]:
        raise ValueError("The hopping matrix must be nonempty and square.")
    kerr_operator = np.asarray(kerr_operator)
    disorder_operators = [np.asarray(operator) for operator in disorder_operators]
    if kerr_operator.shape != matrix_shape or any(
        operator.shape != matrix_shape for operator in disorder_operators
    ):
        raise ValueError("Kerr and disorder operators must match the hopping matrix shape.")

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
