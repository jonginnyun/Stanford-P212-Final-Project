import numpy as np
import pytest

from Numerics.hamiltonian import (
    a_i_dagger_op,
    a_i_op,
    central_boson_hamiltonian,
    complete_fock_basis,
    g_ij,
    n_i_k_pow,
)


@pytest.mark.parametrize(
    ("photon_count", "mode_count", "expected_basis"),
    [
        (0, 3, [(0, 0, 0)]),
        (2, 1, [(2,)]),
        (
            2,
            3,
            [(0, 0, 2), (0, 1, 1), (0, 2, 0), (1, 0, 1), (1, 1, 0), (2, 0, 0)],
        ),
    ],
)
def test_complete_fock_basis_order(photon_count, mode_count, expected_basis):
    assert complete_fock_basis(photon_count, mode_count) == expected_basis


def test_creation_operator_adds_one_photon_to_selected_mode():
    coefficient, state = a_i_dagger_op((1, 2, 0), mode_index=1)

    assert coefficient == pytest.approx(np.sqrt(3))
    assert state == (1, 3, 0)


def test_annihilation_operator_removes_one_photon_from_selected_mode():
    coefficient, state = a_i_op((1, 2, 0), mode_index=1)

    assert coefficient == pytest.approx(np.sqrt(2))
    assert state == (1, 1, 0)


def test_annihilation_operator_gives_zero_amplitude_for_empty_mode():
    coefficient, state = a_i_op((2, 0), mode_index=1)

    assert coefficient == 0
    assert state == (2, 0)


@pytest.mark.parametrize(
    ("power", "expected_diagonal"),
    [(1, [2, 1, 0]), (2, [4, 1, 0]), (3, [8, 1, 0])],
)
def test_number_operator_powers_are_diagonal(power, expected_diagonal):
    basis = [(0, 2), (1, 1), (2, 0)]

    matrix = n_i_k_pow(basis, mode_index=1, k=power)

    np.testing.assert_array_equal(matrix, np.diag(expected_diagonal))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="The current implementation raises off-diagonal zeros to power zero.",
)
def test_zero_power_of_number_operator_is_identity():
    basis = [(0, 2), (1, 1), (2, 0)]

    matrix = n_i_k_pow(basis, mode_index=1, k=0)

    np.testing.assert_array_equal(matrix, np.eye(len(basis)))


def test_hopping_has_bosonic_coefficients_and_no_direct_two_photon_transfer():
    basis = [(0, 2), (1, 1), (2, 0)]
    coupling = -2.0
    amplitude = -2.0 * np.sqrt(2)
    expected = [
        [0, amplitude, 0],
        [amplitude, 0, amplitude],
        [0, amplitude, 0],
    ]

    matrix = g_ij(basis, coupling, mode_index_i=0, mode_index_j=1)

    np.testing.assert_allclose(matrix, expected)


def test_hopping_rejects_equal_mode_indices():
    with pytest.raises(ValueError, match="off diagonal"):
        g_ij([(0, 1), (1, 0)], 1.0, mode_index_i=0, mode_index_j=0)


def test_two_photon_hamiltonian_matches_hand_derived_matrix():
    amplitude = 2.0 * np.sqrt(2)
    expected = [
        [-6, amplitude, 0],
        [amplitude, -3, amplitude],
        [0, amplitude, 5],
    ]

    basis, matrix = central_boson_hamiltonian(
        N=2, number_of_leaves=1, g_list=[2.0], K=5, delta_list=[-3.0]
    )

    assert basis == [(0, 2), (1, 1), (2, 0)]
    np.testing.assert_allclose(matrix, expected)


def test_one_photon_hamiltonian_maps_couplings_and_detunings_to_leaves():
    expected = [
        [1.5, 0, -3],
        [0, 0.5, 2],
        [-3, 2, 0],
    ]

    matrix = central_boson_hamiltonian(
        N=1,
        number_of_leaves=2,
        g_list=[2.0, -3.0],
        K=5,
        delta_list=[0.5, 1.5],
        return_basis=False,
    )

    np.testing.assert_allclose(matrix, expected)


def test_hamiltonian_with_lower_sectors_is_block_diagonal_in_photon_number():
    amplitude = np.sqrt(2)
    expected = [
        [0, 0, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0],
        [0, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, amplitude, 0],
        [0, 0, 0, amplitude, 0, amplitude],
        [0, 0, 0, 0, amplitude, 3],
    ]

    basis, matrix = central_boson_hamiltonian(
        N=2, number_of_leaves=1, g_list=[1.0], K=3, include_lower_sectors=True
    )

    assert basis == [(0, 0), (0, 1), (1, 0), (0, 2), (1, 1), (2, 0)]
    np.testing.assert_allclose(matrix, expected)


@pytest.mark.parametrize(
    ("g_list", "delta_list", "invalid_argument"),
    [([1.0], None, "g_list"), ([1.0, 2.0], [0.5], "delta_list")],
)
def test_hamiltonian_rejects_incorrect_leaf_list_lengths(
    g_list, delta_list, invalid_argument
):
    with pytest.raises(ValueError, match=invalid_argument):
        central_boson_hamiltonian(
            N=1, number_of_leaves=2, g_list=g_list, K=0, delta_list=delta_list
        )
