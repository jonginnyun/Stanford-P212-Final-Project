from concurrent.futures import Future
import json
from pathlib import Path
import sys

import numpy as np


class InlineExecutor:
    """Run the real trajectory integrator synchronously while retaining futures."""

    def __init__(self, max_workers):
        self.max_workers = max_workers

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        return False

    def submit(self, function, *args, **kwargs):
        future = Future()
        future.set_result(function(*args, **kwargs))
        return future


def test_paper_notebook_runs_all_analyses_and_exports_figures(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    for thread_setting in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(thread_setting, "1")

    from matplotlib import pyplot as plt

    numerics_directory = Path(__file__).resolve().parents[1]
    notebook_path = numerics_directory / "paper_analysis.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    monkeypatch.chdir(numerics_directory.parent)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(plt, "show", lambda: None)
    existing_figure_numbers = set(plt.get_fignums())

    pdf_directory = tmp_path / "figures"
    matched_pattern_count = 2
    observation_times_ms = np.array([0.008, 0.016, 0.024])
    namespace = {"__name__": "__main__"}
    tangent_count = 0
    code_cells = [
        (index, "".join(cell["source"])) for index, cell in enumerate(notebook["cells"])
        if cell["cell_type"] == "code"
    ]
    setup_index, setup_source = code_cells[0]

    with plt.rc_context():
        try:
            exec(compile(setup_source, f"{notebook_path}:cell_{setup_index}", "exec"), namespace)
            assert namespace["lyapunov_backend"] == "numba"
            initial_tangent = namespace["initial_tangent"]
            classical_dynamics = namespace["classical_dynamics"]
            monkeypatch.setattr(classical_dynamics, "DEFAULT_RNG", classical_dynamics.DEFAULT_RNG)

            def checked_initial_tangent(random, number_of_modes, state=None):
                nonlocal tangent_count
                assert state is not None, "The notebook must initialize a fixed-action tangent."
                tangent = initial_tangent(random, number_of_modes, state=state)
                np.testing.assert_allclose(np.vdot(state, state).real, namespace["total_action"])
                np.testing.assert_allclose(np.vdot(state, tangent), 0.0, atol=1e-12)
                tangent_count += 1
                return tangent

            namespace.update(
                number_of_matched_patterns=matched_pattern_count,
                number_of_gap_patterns=4,
                initial_conditions_per_pattern=1,
                observation_times_ms=observation_times_ms,
                maximum_workers=1,
                lyapunov_backend="numpy",
                number_of_trace_times=31,
                save_figures=True,
                figure_output_directory=pdf_directory,
                ProcessPoolExecutor=InlineExecutor,
                initial_tangent=checked_initial_tangent,
            )
            for cell_index, source in code_cells[1:]:
                exec(compile(source, f"{notebook_path}:cell_{cell_index}", "exec"), namespace)
        finally:
            for number in set(plt.get_fignums()) - existing_figure_numbers:
                plt.close(number)

    assert tangent_count == len(namespace["classical_points_khz"]) * matched_pattern_count
    assert namespace["dimension"] == 35
    for rates in namespace["classical_rates_by_point"].values():
        assert rates.shape == (matched_pattern_count, 1, len(observation_times_ms))
        assert np.all(np.isfinite(rates))
    clean_columns = namespace["map_disorder_values_khz"] == 0.0
    gap_ratio_map = namespace["gap_ratio_map"]
    assert np.all(np.isnan(gap_ratio_map[:, clean_columns]))
    assert np.all(np.isfinite(gap_ratio_map[:, ~clean_columns]))
    assert np.all(np.isfinite(namespace["eth_mean_map"]))
    for norms in namespace["agp_rms_by_point"].values():
        assert np.all(np.isfinite(norms))
        assert np.all(norms >= 0.0)
    assert len(namespace["occupation_results"]) == 3
    for result in namespace["occupation_results"]:
        trace = result["occupation_time_trace"]
        np.testing.assert_allclose(trace[0], namespace["initial_fock_state"][0])
        assert np.all(np.isfinite(trace))

    figures = namespace["figures_for_paper"]
    comparison = figures["eth_gap_agp_comparison"]
    assert len(comparison.axes) == 3
    assert all(
        axis.get_subplotspec().get_gridspec().get_geometry() == (1, 3)
        for axis in comparison.axes
    )
    disorder_values = namespace["line_cut_disorder_values_khz"]
    line_cut_points = [(namespace["line_cut_kerr_khz"], disorder) for disorder in disorder_values]
    primary_regularizer_index = list(namespace["regularizers_khz"]).index(5.915)
    expected_eth_agreement = 1.0 - np.array([
        namespace["eth_mean_by_point"][point] for point in line_cut_points
    ])
    expected_gap_ratios = [namespace["mean_gap_ratio_matched"][point] for point in line_cut_points]
    expected_agp = [
        namespace["agp_rms_by_point"][point][primary_regularizer_index]
        for point in line_cut_points
    ]
    expected_curves = (expected_eth_agreement, expected_gap_ratios, expected_agp)
    for axis, expected in zip(comparison.axes, expected_curves):
        np.testing.assert_allclose(axis.lines[0].get_xdata(orig=False), disorder_values)
        np.testing.assert_allclose(axis.lines[0].get_ydata(orig=False), expected)

    eth_error_bars = comparison.axes[0].containers[0].lines[2][0]
    eth_error_segments = np.asarray(eth_error_bars.get_segments())
    expected_eth_sem = np.array([namespace["eth_sem_by_point"][point] for point in line_cut_points])
    np.testing.assert_allclose(eth_error_segments[:, 0, 1], expected_eth_agreement - expected_eth_sem)
    np.testing.assert_allclose(eth_error_segments[:, 1, 1], expected_eth_agreement + expected_eth_sem)
    assert len(figures["agp_rms_maps"].axes) == 2
    assert len(figures["agp_rms_maps_NOT_VALID"].axes) == 4
    primary_agp_axis = figures["agp_lyapunov_cut"].axes[0]
    assert len(primary_agp_axis.lines) == 1
    np.testing.assert_allclose(primary_agp_axis.lines[0].get_ydata(), expected_agp)
    assert len(figures["agp_lyapunov_cut_NOT_VALID"].axes[0].lines) == 2

    expected_figures = {
        "agp_lyapunov_cut", "agp_lyapunov_cut_NOT_VALID", "agp_rms_maps", "agp_rms_maps_NOT_VALID",
        "chaos_comparison", "classical_convergence", "classical_map", "eth_deviation_map",
        "eth_eigenstates", "eth_gap_agp_comparison", "gap_ratio_map",
        "level_statistics", "occupation_time_trace", "representative_kerr_scan",
    }
    assert {pdf.stem for pdf in pdf_directory.glob("*.pdf")} == expected_figures
    for figure_name in expected_figures:
        assert (pdf_directory / f"{figure_name}.pdf").read_bytes().startswith(b"%PDF-")
