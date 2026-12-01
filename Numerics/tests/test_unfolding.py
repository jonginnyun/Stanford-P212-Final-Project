from math import erf, sqrt

import numpy as np
import pytest

from Numerics.level_statistics import unfolded_spacings_from_ensemble


@pytest.fixture
def spectra_khz():
    return np.array([
        [-9.0, -4.0, -2.0, 1.0, 4.0, 8.0, 13.0],
        [-8.0, -5.0, -3.0, 0.5, 3.0, 6.0, 11.0],
        [-7.0, -3.0, -1.0, 0.0, 1.0, 12.0, 16.0],
    ])


def test_unfolded_spacings_match_leave_one_out_gaussian_level_counts(spectra_khz):
    bandwidth_in_spacings = 1.3
    expected_spacings = []
    for held_out_index, spectrum in enumerate(spectra_khz):
        reference_spectra = [
            row for row_index, row in enumerate(spectra_khz) if row_index != held_out_index
        ]
        bulk_energies = spectrum[1:-1]
        number_of_reference_spacings = len(reference_spectra) * (len(bulk_energies) - 1)
        total_bulk_span = sum(row[-2] - row[1] for row in reference_spectra)
        reference_mean_spacing = total_bulk_span / number_of_reference_spacings
        bandwidth_khz = bandwidth_in_spacings * reference_mean_spacing

        smoothed_counts = []
        for energy in bulk_energies:
            count = 0.0
            for reference_spectrum in reference_spectra:
                for reference_energy in reference_spectrum:
                    offset = (energy - reference_energy) / (sqrt(2) * bandwidth_khz)
                    count += (1 + erf(offset)) / 2
            smoothed_counts.append(count / len(reference_spectra))
        expected_spacings.append(np.diff(smoothed_counts))

    expected_spacings = np.array(expected_spacings)
    expected_spacings /= np.mean(expected_spacings)
    actual_spacings = unfolded_spacings_from_ensemble(spectra_khz, 0.2, bandwidth_in_spacings)

    assert actual_spacings.shape == (3, 4)
    np.testing.assert_allclose(actual_spacings, expected_spacings, rtol=1e-12)
    assert np.mean(actual_spacings) == pytest.approx(1)
    assert not np.allclose(np.mean(actual_spacings, axis=1), 1)


def test_unfolded_spacings_are_invariant_under_energy_affine_scaling(spectra_khz):
    original = unfolded_spacings_from_ensemble(spectra_khz, 0.2, 2.0)
    converted = unfolded_spacings_from_ensemble(3.5 * spectra_khz + 20, 0.2, 2.0)
    np.testing.assert_allclose(converted, original, rtol=1e-12)


def test_equal_energies_give_zero_unfolded_spacing(spectra_khz):
    spectra_khz[0, 3] = spectra_khz[0, 2]
    unfolded = unfolded_spacings_from_ensemble(spectra_khz, 0.2, 2.0)
    assert unfolded[0, 1] == 0
    assert np.all(unfolded >= 0)
    assert np.mean(unfolded) == pytest.approx(1)


@pytest.mark.parametrize("spectra, edge_fraction, bandwidth, error", [
    ([[0, 1, 2]], 0.0, 1.0, "at least two complete spectra"),
    ([[0, 1, 2], [0, 1, np.nan]], 0.0, 1.0, "finite values"),
    ([[0, 1, 2], [0, 2, 1]], 0.0, 1.0, "must be sorted"),
    ([[0, 1, 2], [0, 1, 2]], 0.0, 0.0, "bandwidth must be finite and positive"),
    ([[0, 1, 2], [0, 1, 2]], 0.4, 1.0, "at least three energy levels"),
    ([[0, 0, 0], [0, 1, 2]], 0.0, 1.0, "positive mean bulk spacing"),
])
def test_unfolding_rejects_invalid_input(spectra, edge_fraction, bandwidth, error):
    with pytest.raises(ValueError, match=error):
        unfolded_spacings_from_ensemble(spectra, edge_fraction, bandwidth)
