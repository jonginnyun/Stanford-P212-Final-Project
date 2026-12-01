import numpy as np


def make_disorder_patterns(number_of_patterns, mode_count, seed):
    """Draw leaf detunings with zero mean and unit RMS within each pattern."""
    number_of_leaves = mode_count - 1
    if number_of_leaves < 2:
        raise ValueError("Centered detunings with unit RMS require at least two leaf modes.")
    random = np.random.default_rng(seed)
    patterns = random.normal(size=(number_of_patterns, number_of_leaves))
    for pattern in patterns:
        pattern -= np.mean(pattern)
        pattern /= np.sqrt(np.mean(pattern**2))
    return patterns
