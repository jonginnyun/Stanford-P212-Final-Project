import numpy as np
from scipy.stats import norm

if __package__:
    from .hamiltonian import central_boson_hamiltonian
else:
    from hamiltonian import central_boson_hamiltonian

def bulk_slice(dimension, edge_fraction):
    """Discard the supplied fraction of levels from each end of a spectrum."""
    if not 0 <= edge_fraction < 0.5:
        raise ValueError("The fraction removed at each edge must be in [0, 0.5).")
    levels_per_edge = int(edge_fraction * dimension)
    return slice(levels_per_edge, dimension - levels_per_edge)


def bulk_energy_bounds_khz(energies, edge_fraction):
    """Return the endpoints of the central window of sorted energies in kHz."""
    bulk_energies = energies[bulk_slice(len(energies), edge_fraction)]
    return float(bulk_energies[0]), float(bulk_energies[-1])


def adjacent_gap_ratios(selected_energies, gap_tolerance_khz=1e-10):
    """One smaller/larger ratio per pair of consecutive spacings in a sorted window."""
    selected_energies = np.asarray(selected_energies)
    spacings = selected_energies[1:] - selected_energies[:-1]
    smaller_spacing = np.minimum(spacings[:-1], spacings[1:])
    larger_spacing = np.maximum(spacings[:-1], spacings[1:])
    ratios = np.full(len(larger_spacing), np.nan)
    resolved = larger_spacing > gap_tolerance_khz
    ratios[resolved] = smaller_spacing[resolved] / larger_spacing[resolved]
    return ratios


def mean_gap_ratio(energies, edge_fraction, gap_tolerance_khz=1e-10):
    """Average the adjacent-gap ratios in the central spectral window."""
    bulk_energies = energies[bulk_slice(len(energies), edge_fraction)]
    ratios = adjacent_gap_ratios(bulk_energies, gap_tolerance_khz)
    if len(ratios) == 0:
        return np.nan
    return float(np.mean(ratios))


def gap_ratio_scan_at_fixed_disorder(photon_number,
                                     number_of_leaves,
                                     g_list,
                                     kerr_values_khz,
                                     disorder_strength_khz,
                                     disorder_patterns,
                                     edge_fraction,
                                     gap_tolerance_khz):
    
    number_of_patterns = len(disorder_patterns)
    gap_ratios_by_pattern = np.zeros((len(kerr_values_khz), number_of_patterns))

    for kerr_index, kerr_khz in enumerate(kerr_values_khz):
        for pattern_index, pattern in enumerate(disorder_patterns):
            leaf_detunings_khz = disorder_strength_khz * np.asarray(pattern)
            hamiltonian_matrix = central_boson_hamiltonian(
                N=photon_number,
                number_of_leaves=number_of_leaves,
                g_list=g_list,
                K=kerr_khz,
                delta_list=leaf_detunings_khz,
                return_basis=False,
            )
            energies_khz = np.linalg.eigvalsh(hamiltonian_matrix)
            gap_ratios_by_pattern[kerr_index, pattern_index] = mean_gap_ratio(
                energies_khz, edge_fraction, gap_tolerance_khz
            )

    mean_gap_ratios = np.mean(gap_ratios_by_pattern, axis=1)
    if number_of_patterns > 1:
        standard_errors = np.std(gap_ratios_by_pattern, axis=1, ddof=1)
        standard_errors /= np.sqrt(number_of_patterns)
    else:
        standard_errors = np.full(len(kerr_values_khz), np.nan)
    return gap_ratios_by_pattern, mean_gap_ratios, standard_errors


def select_comparison_kerr_indices(kerr_values_khz,
                                   mean_gap_ratios):
    
    kerr_values_khz = np.asarray(kerr_values_khz)
    mean_gap_ratios = np.asarray(mean_gap_ratios)
    
    integrable_index = list(kerr_values_khz).index(0.0)
    maximum_gap_index = int(np.argmax(mean_gap_ratios))
    
    intermediate_target = (
        mean_gap_ratios[integrable_index] + mean_gap_ratios[maximum_gap_index]
    ) / 2
    
    distances_from_target = np.abs(mean_gap_ratios - intermediate_target)
    distances_from_target[integrable_index] = np.inf
    distances_from_target[maximum_gap_index] = np.inf
    intermediate_index = int(np.argmin(distances_from_target))
    selected_indices = [integrable_index, intermediate_index, maximum_gap_index]
    return selected_indices, float(intermediate_target)


def unfolded_spacings_from_ensemble(energy_spectra_khz,
                                    edge_fraction,
                                    bandwidth_in_spacings):
    """Unfold bulk spacings using the other disorder realizations as reference.

    Each row of energy_spectra_khz contains one sorted, complete spectrum.
    A Gaussian-smoothed level count is constructed from all levels of the
    other rows. Its bandwidth is bandwidth_in_spacings times their mean bulk
    spacing. The returned array has one row per pattern and one column per
    bulk spacing, normalized to unit mean across the complete ensemble.
    """
    energy_spectra_khz = np.asarray(energy_spectra_khz, dtype=float)
    if energy_spectra_khz.ndim != 2 or len(energy_spectra_khz) < 2:
        raise ValueError("Unfolding requires at least two complete spectra.")
    if not np.isfinite(bandwidth_in_spacings) or bandwidth_in_spacings <= 0:
        raise ValueError("The unfolding bandwidth must be finite and positive.")
    if not np.all(np.isfinite(energy_spectra_khz)):
        raise ValueError("Energy spectra must contain finite values.")
    if np.any(np.diff(energy_spectra_khz, axis=1) < 0):
        raise ValueError("Each energy spectrum must be sorted.")

    number_of_patterns, dimension = energy_spectra_khz.shape
    central_energies = energy_spectra_khz[:, bulk_slice(dimension, edge_fraction)]
    if central_energies.shape[1] < 3:
        raise ValueError("Keep at least three energy levels in the bulk window.")
    raw_spacings = np.diff(central_energies, axis=1)
    unfolded_spacings = np.zeros_like(raw_spacings)

    for pattern_index, energies in enumerate(central_energies):
        other_patterns = np.arange(number_of_patterns) != pattern_index
        reference_spectra = energy_spectra_khz[other_patterns]
        bandwidth_khz = bandwidth_in_spacings * np.mean(raw_spacings[other_patterns])
        if not np.isfinite(bandwidth_khz) or bandwidth_khz <= 0:
            raise ValueError("Reference spectra need a positive mean bulk spacing.")
        reference_levels = reference_spectra.flatten()
        energy_offsets = energies[:, None] - reference_levels
        smooth_counts = np.sum(norm.cdf(energy_offsets / bandwidth_khz), axis=1)
        smooth_counts /= len(reference_spectra)
        unfolded_spacings[pattern_index] = np.diff(smooth_counts)

    mean_unfolded_spacing = np.mean(unfolded_spacings)
    if not np.isfinite(mean_unfolded_spacing) or mean_unfolded_spacing <= 0:
        raise ValueError("The unfolded ensemble must have a positive mean spacing.")
    return unfolded_spacings / mean_unfolded_spacing
