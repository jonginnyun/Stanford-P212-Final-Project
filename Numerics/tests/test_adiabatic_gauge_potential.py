from itertools import combinations

import numpy as np
import pytest

from Numerics.adiabatic_gauge_potential import agp_norm_squared, agp_rms_map
from Numerics.hamiltonian import central_boson_hamiltonian, n_i_k_pow


def test_two_level_agp_matches_closed_form_with_complex_hopping():
    coupling = 3 * np.exp(0.6j)
    detuning = 4.0
    regularizer = 2.0
    matrix = np.array([[detuning, coupling], [coupling.conjugate(), 0]])
    energies, eigenvectors = np.linalg.eigh(matrix)

    # The two levels have gap sqrt(delta² + 4|g|²) and |O_01| = |g| / gap.
    gap_squared = detuning**2 + 4 * abs(coupling)**2
    expected = abs(coupling)**2 / (gap_squared + regularizer**2)**2
    for probe in ([1, 0], np.diag([1, 0])):
        assert agp_norm_squared(energies, eigenvectors, probe, regularizer) == pytest.approx(expected)


def test_exact_degenerate_pairs_contribute_zero_and_block_rotations_are_invariant():
    energies = [0.0, 0.0, 2.0]
    regularizer = 3.0
    probe = np.array([[0, 4, 1], [4, 0, 2j], [1, -2j, 0]])
    rotated_eigenvectors = np.eye(3, dtype=complex)
    rotated_eigenvectors[:2, :2] = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)

    # The nonzero-gap ordered pairs have squared matrix elements 1, 4, 1, 4.
    expected = 10 * 4 / (3 * (4 + regularizer**2)**2)
    for eigenvectors in (np.eye(3), rotated_eigenvectors):
        assert agp_norm_squared(energies, eigenvectors, probe, regularizer) == pytest.approx(expected)


def test_exact_degeneracy_stays_finite_with_a_small_positive_regularizer():
    probe = np.array([[1, 5, 3], [5, 1, 0], [3, 0, 1]])

    with np.errstate(divide="raise", invalid="raise"):
        norm = agp_norm_squared([0, 0, 4], np.eye(3), probe, 1e-100)

    assert norm == pytest.approx(2 * (3 / 4)**2 / 3)


def test_agp_is_invariant_to_energy_origin_and_scales_as_inverse_squared_energy():
    energies = np.array([-2.0, 3.0])
    eigenvectors = np.eye(2)
    probe = np.array([[0, 1], [1, 0]])
    regularizer = 1.5
    scale = 10.0

    norm_squared = agp_norm_squared(energies, eigenvectors, probe, regularizer)
    converted = agp_norm_squared(
        scale * energies + 100.0, eigenvectors, probe, scale * regularizer,
    )
    assert converted == pytest.approx(norm_squared / scale**2)


def test_rms_map_averages_squared_norms_over_probes_and_realizations():
    coupling = 3.0
    regularizer = 2.0
    hopping = np.array([[0, coupling], [coupling, 0]])
    occupation = np.diag([1, 0])
    kerr_values = [-1.0, 4.0]
    disorder_values = [0.0, 2.0, 5.0]
    maps = agp_rms_map(
        hopping, occupation, [occupation, 2 * occupation],
        [[1, 0], [2, 0]], kerr_values, disorder_values, regularizer,
    )
    assert maps.shape == (2, 3)
    for kerr_index, kerr in enumerate(kerr_values):
        for disorder_index, disorder in enumerate(disorder_values):
            detunings = np.array([kerr + disorder, kerr + 2 * disorder])
            denominators = (detunings**2 + 4 * coupling**2 + regularizer**2)**2
            # The two probe strengths multiply the squared norm by 1 and 4.
            expected = np.sqrt(2.5 * np.mean(coupling**2 / denominators))
            assert maps[kerr_index, disorder_index] == pytest.approx(expected)


@pytest.mark.parametrize("regularizer", [0, -1, np.nan, np.inf])
def test_agp_rejects_nonpositive_or_nonfinite_regularizer(regularizer):
    with pytest.raises(ValueError, match="regularizer"):
        agp_norm_squared([0, 1], np.eye(2), [1, 0], regularizer)


def test_agp_rejects_empty_spectrum():
    with pytest.raises(ValueError, match="energy spectrum"):
        agp_norm_squared([], np.zeros((0, 0)), [], 1)


@pytest.mark.parametrize(
    ("energies", "probe", "message"),
    [([0], [1, 0], "one eigenvector column"), ([0, 1], [1], "probe operator")],
)
def test_agp_rejects_dimension_mismatches_that_would_broadcast(energies, probe, message):
    with pytest.raises(ValueError, match=message):
        agp_norm_squared(energies, np.eye(2), probe, 1)


@pytest.mark.parametrize("missing_collection", ["disorder", "probe"])
def test_rms_map_rejects_empty_operator_collections(missing_collection):
    operator = np.eye(2)
    disorder_operators = [] if missing_collection == "disorder" else [operator]
    probe_operators = [] if missing_collection == "probe" else [operator]
    with pytest.raises(ValueError, match=f"{missing_collection} operator"):
        agp_rms_map(operator, operator, disorder_operators, probe_operators, [0], [0], 1)


@pytest.mark.parametrize("diagonal_component", ["kerr", "disorder"])
def test_rms_map_rejects_diagonal_vectors_for_hamiltonian_components(diagonal_component):
    hopping = np.array([[0, 1], [1, 0]])
    occupation = np.diag([1, 0])
    kerr_operator = [1, 0] if diagonal_component == "kerr" else occupation
    disorder_operator = [1, 0] if diagonal_component == "disorder" else occupation
    with pytest.raises(ValueError, match="must match the hopping matrix shape"):
        agp_rms_map(hopping, kerr_operator, [disorder_operator], [occupation], [1], [2], 1)


def test_n3_agp_map_matches_direct_matrix_elements_and_hamiltonian_derivatives():
    number_of_leaves = 4
    kerr = -30.0
    disorder = 50.0

    def build_hamiltonian(kerr_value, leaf_detunings, return_basis=False):
        return central_boson_hamiltonian(
            N=3, number_of_leaves=number_of_leaves, g_list=[20] * number_of_leaves,
            K=kerr_value, delta_list=leaf_detunings, return_basis=return_basis,
        )

    basis, hopping = build_hamiltonian(0, np.zeros(number_of_leaves), return_basis=True)
    assert len(basis) == 35
    number_operators = [n_i_k_pow(basis, mode_index=mode) for mode in range(5)]
    kerr_operator = (n_i_k_pow(basis, mode_index=0, k=2) - number_operators[0]) / 2
    leaf_operators = number_operators[1:]
    probes = [kerr_operator, *leaf_operators]

    disorder_patterns = [
        np.array([-3, -1, 1, 3]) / np.sqrt(5),
        np.array([-4, -3, 0, 7]) / np.sqrt(18.5),
    ]
    disorder_operators = []
    reference_norms = {5.915: [], 30.0: []}
    increment = 0.5
    for pattern in disorder_patterns:
        detunings = disorder * pattern
        derivative_probes = [
            (build_hamiltonian(kerr + increment, detunings)
             - build_hamiltonian(kerr - increment, detunings)) / (2 * increment)
        ]
        for change in increment * np.eye(number_of_leaves):
            derivative_probes.append(
                (build_hamiltonian(kerr, detunings + change)
                 - build_hamiltonian(kerr, detunings - change)) / (2 * increment)
            )
        np.testing.assert_allclose(probes, derivative_probes, atol=1e-12)
        disorder_operator = np.zeros_like(hopping)
        for coefficient, operator in zip(pattern, leaf_operators):
            disorder_operator += coefficient * operator
        disorder_operators.append(disorder_operator)

        energies, eigenvectors = np.linalg.eigh(build_hamiltonian(kerr, detunings))
        for derivative_probe in derivative_probes:
            for regularizer, norms in reference_norms.items():
                squared_norm = 0.0
                for first, second in combinations(range(len(energies)), 2):
                    gap = energies[first] - energies[second]
                    probe_element = np.vdot(
                        eigenvectors[:, first], derivative_probe @ eigenvectors[:, second],
                    )
                    gauge_element = -1j * gap * probe_element / (gap**2 + regularizer**2)
                    squared_norm += 2 * abs(gauge_element)**2
                norms.append(squared_norm / len(energies))

    for regularizer, norms in reference_norms.items():
        agp_rms = agp_rms_map(
            hopping, kerr_operator, disorder_operators, probes, [kerr], [disorder], regularizer,
        )
        assert agp_rms[0, 0] == pytest.approx(np.sqrt(np.mean(norms)), rel=1e-12)
