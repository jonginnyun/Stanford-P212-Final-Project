import numpy as np


def diagonalize(hamiltonian):
    """Return the sorted energies and eigenvectors of a Hermitian matrix."""
    return np.linalg.eigh(hamiltonian)


def operator_in_energy_basis(eigenvectors, operator):
    """Compute V† O V. A diagonal operator may be supplied as its diagonal."""
    if np.ndim(operator) == 1:
        return eigenvectors.conj().T @ (np.asarray(operator)[:, None] * eigenvectors)
    return eigenvectors.conj().T @ operator @ eigenvectors
