from itertools import combinations_with_replacement

import numpy as np

from Numerics.classical_dynamics import individual_quadratic_matrix
from Numerics.disorder import make_disorder_patterns
from Numerics.eigenstate_thermalization import (
    compare_eigenstate_and_microcanonical_occupations,
    group_degenerate_energy_levels,
    microcanonical_occupation,
)
from Numerics.energy_basis import operator_in_energy_basis
from Numerics.hamiltonian import central_boson_hamiltonian
from Numerics.level_statistics import (
    adjacent_gap_ratios,
    bulk_energy_bounds_khz,
    bulk_slice,
    gap_ratio_scan_at_fixed_disorder,
    select_comparison_kerr_indices,
)


def test_seeded_disorder_has_zero_mean_and_prescribed_rms():
    patterns = make_disorder_patterns(number_of_patterns=3, mode_count=5, seed=212)
    same_patterns = make_disorder_patterns(number_of_patterns=3, mode_count=5, seed=212)
    detunings_khz = 50.0 * patterns

    assert patterns.shape == (3, 4)
    np.testing.assert_array_equal(patterns, same_patterns)
    np.testing.assert_allclose(detunings_khz.mean(axis=1), 0.0, atol=1e-12)
    np.testing.assert_allclose(np.sqrt(np.mean(detunings_khz**2, axis=1)), 50.0)


def test_paper_sector_has_21_bulk_energies_and_19_gap_ratios():
    basis, hamiltonian = central_boson_hamiltonian(
        N=3, number_of_leaves=4, g_list=[20.0] * 4, K=-30.0,
        delta_list=[-40.0, -15.0, 5.0, 50.0],
    )
    energies_khz = np.linalg.eigvalsh(hamiltonian)
    selected_energies = energies_khz[bulk_slice(len(energies_khz), 0.2)]

    assert len(basis) == 35
    np.testing.assert_array_equal(selected_energies, energies_khz[7:28])
    assert len(selected_energies) == 21
    assert len(adjacent_gap_ratios(selected_energies)) == 19
    assert bulk_energy_bounds_khz(energies_khz, 0.2) == (energies_khz[7], energies_khz[27])


def test_adjacent_gap_ratios_compare_smaller_spacing_to_larger_spacing():
    energies_khz = np.array([0.0, 1.0, 3.0, 7.0, 8.0])

    np.testing.assert_allclose(adjacent_gap_ratios(energies_khz), [0.5, 0.5, 0.25])


def test_zero_kerr_gap_ratio_scan_matches_noninteracting_mode_energies():
    patterns = make_disorder_patterns(number_of_patterns=3, mode_count=5, seed=212)
    couplings_khz = np.full(4, 20.0)
    disorder_strength_khz = 50.0
    expected_means = []
    for pattern in patterns:
        single_photon_matrix = np.diag([0.0, *(disorder_strength_khz * pattern)])
        single_photon_matrix[0, 1:] = couplings_khz
        single_photon_matrix[1:, 0] = couplings_khz
        classical_matrix = individual_quadratic_matrix(
            pattern, disorder_strength_khz, g=couplings_khz[0]
        )
        np.testing.assert_array_equal(classical_matrix, single_photon_matrix)
        mode_energies_khz = np.linalg.eigvalsh(single_photon_matrix)

        # A noninteracting eigenstate occupies any three normal modes, with repetition.
        three_photon_energies = sorted(
            sum(mode_energies) for mode_energies in combinations_with_replacement(mode_energies_khz, 3)
        )
        bulk_spacings = np.diff(three_photon_energies[7:28])
        ratios = [
            min(first, second) / max(first, second)
            for first, second in zip(bulk_spacings[:-1], bulk_spacings[1:])
        ]
        expected_means.append(np.mean(ratios))

    per_pattern, averages, standard_errors = gap_ratio_scan_at_fixed_disorder(
        photon_number=3, number_of_leaves=4, g_list=couplings_khz,
        kerr_values_khz=[0.0], disorder_strength_khz=disorder_strength_khz,
        disorder_patterns=patterns, edge_fraction=0.2, gap_tolerance_khz=1e-10,
    )

    np.testing.assert_allclose(per_pattern, [expected_means], atol=1e-12)
    np.testing.assert_allclose(averages, [np.mean(expected_means)], atol=1e-12)
    expected_standard_error = np.std(expected_means, ddof=1) / np.sqrt(len(expected_means))
    np.testing.assert_allclose(standard_errors, [expected_standard_error], atol=1e-12)


def test_gap_ratio_scan_varies_kerr_at_fixed_detunings():
    per_pattern, averages, standard_errors = gap_ratio_scan_at_fixed_disorder(
        photon_number=2,
        number_of_leaves=1,
        g_list=[0.0],
        kerr_values_khz=[0.0, 1.0],
        disorder_strength_khz=4.0,
        disorder_patterns=[[0.5], [1.0]],
        edge_fraction=0.0,
        gap_tolerance_khz=1e-10,
    )

    # Without hopping the energies are K, delta, and 2*delta in ascending order.
    np.testing.assert_allclose(per_pattern, [[1, 1], [0.5, 0.75]])
    np.testing.assert_allclose(averages, [1, 0.625])
    np.testing.assert_allclose(standard_errors, [0, 0.125])


def test_kerr_comparison_selects_zero_nearest_midpoint_and_maximum():
    selected, midpoint = select_comparison_kerr_indices(
        [-80.0, -60.0, -40.0, -20.0, 0.0], [0.47, 0.59, 0.51, 0.56, 0.42],
    )

    assert selected == [4, 2, 1]
    np.testing.assert_allclose(midpoint, 0.505)


def test_energy_basis_uses_conjugate_transpose_for_diagonal_and_full_operators():
    eigenvectors = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    diagonal = np.array([1.0, 3.0])
    operator = np.array([[1, 2j], [-2j, 3]])

    np.testing.assert_allclose(
        operator_in_energy_basis(eigenvectors, diagonal), [[2, -1j], [1j, 2]],
        atol=1e-12,
    )
    np.testing.assert_allclose(
        operator_in_energy_basis(eigenvectors, operator), [[0, -1j], [1j, 4]],
        atol=1e-12,
    )


def test_eth_includes_shell_boundaries_and_normalizes_by_photon_number():
    result = compare_eigenstate_and_microcanonical_occupations(
        energies=np.arange(5), eigenvectors=np.eye(5),
        number_operator=np.array([0, 1, 3, 0, 2]), photon_number=3,
        energy_half_width=1.0, edge_fraction=0.2, degeneracy_tolerance=0.0,
    )

    np.testing.assert_array_equal(result["eigenstate_energies"], [1, 2, 3])
    np.testing.assert_array_equal(result["shell_level_counts"], [3, 3, 3])
    np.testing.assert_allclose(result["eigenstate_occupation_fractions"], [1 / 3, 1, 0])
    np.testing.assert_allclose(result["microcanonical_occupation_fractions"], [4 / 9, 4 / 9, 5 / 9])
    np.testing.assert_allclose(result["occupation_fraction_differences"], [-1 / 9, 5 / 9, -5 / 9])
    np.testing.assert_allclose(result["mean_absolute_occupation_fraction_difference"], 11 / 27)


def test_eth_occupations_are_invariant_to_rotation_within_exact_degeneracy():
    rotated_eigenvectors = np.eye(4, dtype=complex)
    rotated_eigenvectors[:2, :2] = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    result = compare_eigenstate_and_microcanonical_occupations(
        energies=np.array([0, 0, 2, 4]), eigenvectors=rotated_eigenvectors,
        number_operator=np.array([0, 2, 1, 3]), photon_number=3,
        energy_half_width=4.0, edge_fraction=0.0, degeneracy_tolerance=0.0,
    )

    np.testing.assert_allclose(
        result["eigenstate_occupation_fractions"], [0, 2 / 3, 1 / 3, 1], atol=1e-12,
    )
    np.testing.assert_allclose(result["microcanonical_occupation_fractions"], [0.5] * 4)


def test_microcanonical_reference_includes_boundaries_and_complete_degenerate_groups():
    energies = np.array([0.0, 1.0, 1.0 + 5e-10, 3.0])
    occupations = np.array([0.0, 1.0, 3.0, 2.0])
    groups = group_degenerate_energy_levels(energies, degeneracy_tolerance=1e-9)

    average, count = microcanonical_occupation(
        energies, occupations, groups, center_energy=0.0,
        energy_half_width=1.0, degeneracy_tolerance=1e-10,
    )

    assert count == 3
    np.testing.assert_allclose(average, 4 / 3)


def test_microcanonical_reference_can_be_centered_between_eigenenergies():
    average, count = microcanonical_occupation(
        energies=np.array([0.0, 1.0, 2.0, 4.0]),
        occupations=np.array([0.0, 1.0, 3.0, 0.0]),
        energy_groups=[[0], [1], [2], [3]], center_energy=1.5,
        energy_half_width=0.5, degeneracy_tolerance=0.0,
    )

    assert count == 2
    np.testing.assert_allclose(average, 2.0)
