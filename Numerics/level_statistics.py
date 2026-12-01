import numpy as np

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
