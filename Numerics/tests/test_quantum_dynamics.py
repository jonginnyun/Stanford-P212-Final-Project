"""Check occupation dynamics with H/h in kHz and time in ms."""

from pathlib import Path
import subprocess
import sys

import numpy as np

from Numerics.quantum_dynamics import (
    infinite_time_occupation,
    occupation_time_trace,
    occupation_traces_and_averages_for_kerr_values,
)


def test_analysis_modules_import_from_notebook_directory():
    numerics_directory = Path(__file__).resolve().parents[1]
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import eigenstate_thermalization, level_statistics, lyapunov, quantum_dynamics",
        ],
        cwd=numerics_directory,
        check=True,
    )


def test_time_trace_keeps_relative_phases_and_ignores_eigenvector_phase_choices():
    coupling_khz = 2.0
    energies_khz = np.array([-coupling_khz, coupling_khz])
    # The two eigenvectors of resonant hopping, with arbitrary column phases.
    eigenvectors = np.array([[1, 1j], [-1, 1j]]) / np.sqrt(2)
    initial_state = np.array([1, 1j]) / np.sqrt(2)
    hub_number_operator = np.diag([0, 1])
    times_ms = np.array([0, 1, 2, 3]) / (8 * coupling_khz)

    occupations = occupation_time_trace(
        energies_khz, eigenvectors, initial_state, hub_number_operator, times_ms
    )

    # The hub amplitude is i(cos(2πgt) - sin(2πgt))/sqrt(2).
    np.testing.assert_allclose(occupations, [0.5, 0, 0.5, 1], atol=1e-12)


def test_detuned_single_photon_oscillations_are_independent_of_kerr():
    coupling_khz = 2.0
    detuning_khz = 3.0
    energy_splitting_khz = np.hypot(detuning_khz, 2 * coupling_khz)
    times_ms = np.array([0, 0.5, 1]) / energy_splitting_khz

    traces = occupation_traces_and_averages_for_kerr_values(
        photon_number=1,
        number_of_leaves=1,
        g_list=[coupling_khz],
        kerr_values_khz=[-20.0, 0.0, 15.0],
        disorder_strength_khz=6.0,
        disorder_pattern=[0.5],
        initial_fock_state=(1, 0),
        times_ms=times_ms,
        energy_half_width_khz=1000.0,
        degeneracy_tolerance_khz=1e-9,
    )

    transfer_amplitude = (2 * coupling_khz / energy_splitting_khz) ** 2
    assert len(traces) == 3
    for result in traces:
        np.testing.assert_allclose(result['occupation_time_trace'], [1, 1 - transfer_amplitude, 1])


def test_four_resonant_leaves_evolve_through_the_bright_mode_at_zero_kerr():
    coupling_khz = 20.0
    bright_coupling_khz = 2 * coupling_khz
    times_ms = np.array([0, 1, 2, 4]) / (8 * bright_coupling_khz)

    (result,) = occupation_traces_and_averages_for_kerr_values(
        photon_number=3,
        number_of_leaves=4,
        g_list=[coupling_khz] * 4,
        kerr_values_khz=[0.0],
        disorder_strength_khz=0.0,
        disorder_pattern=np.array([1, -1, 1, -1]),
        initial_fock_state=(2, 1, 0, 0, 0),
        times_ms=times_ms,
        energy_half_width_khz=1000.0,
        degeneracy_tolerance_khz=1e-9,
    )

    # Two initial hub photons stay with probability cos²(2π·2g·t).
    # The initial leaf photon has weight 1/4 in the bright mode.
    np.testing.assert_allclose(result['occupation_time_trace'], [2, 1.125, 0.25, 2], atol=1e-12)


def test_infinite_time_occupation_drops_only_nondegenerate_coherences():
    coefficients = np.sqrt([0.25, 0.5, 0.25]).astype(complex)
    coefficients[1] *= 1j
    occupation_matrix = np.array([[0, 1j, 0], [-1j, 1, 0.5], [0, 0.5, 3]])

    average = infinite_time_occupation(coefficients, occupation_matrix, [[0], [1], [2]])

    np.testing.assert_allclose(average, 1.25)


def test_infinite_time_occupation_preserves_degenerate_coherence_under_basis_rotation():
    initial_state = np.array([0, 1, 0], dtype=complex)
    number_operator = np.diag([0, 2, 1])
    rotated_vectors = np.array([[1, 1j, 0], [1j, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2)

    for eigenvectors in [np.eye(3), rotated_vectors]:
        coefficients = eigenvectors.conj().T @ initial_state
        occupation_matrix = eigenvectors.conj().T @ number_operator @ eigenvectors
        average = infinite_time_occupation(coefficients, occupation_matrix, [[0, 1], [2]])
        np.testing.assert_allclose(average, 2.0, atol=1e-12)

    # Discarding the coherence inside the degenerate block would incorrectly give 1.
    diagonal_only = np.abs(coefficients)**2 @ occupation_matrix.diagonal().real
    np.testing.assert_allclose(diagonal_only, 1.0, atol=1e-12)
