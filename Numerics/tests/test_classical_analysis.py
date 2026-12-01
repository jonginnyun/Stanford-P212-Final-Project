import os

import numpy as np
import pytest

from Numerics import classical_dynamics
from Numerics.classical_dynamics import classical_energy, individual_quadratic_matrix
from Numerics.lyapunov import initial_tangent, integrate, nonlinear_kick


@pytest.fixture
def require_numba(monkeypatch, tmp_path):
    if "NUMBA_CACHE_DIR" not in os.environ:
        monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path / "numba-cache"))
    pytest.importorskip("numba")


@pytest.fixture(params=["numpy", "numba"])
def lyapunov_backend(request):
    if request.param == "numba":
        request.getfixturevalue("require_numba")
    return request.param


def test_classical_energy_matches_action_angle_form_and_common_phase():
    matrix = individual_quadratic_matrix([0.75, -2.0], disorder_strength=4, g=1.5)
    np.testing.assert_array_equal(matrix, [[0, 1.5, 1.5], [1.5, 3, 0], [1.5, 0, -8]])

    state = np.array([1 + 1j, 2j, -1j])
    # The Kerr, leaf, and hopping contributions are -4, 4, and 3.
    assert classical_energy(state, matrix, kerr=-2) == pytest.approx(3)
    rotated_state = np.exp(0.37j) * state
    assert classical_energy(rotated_state, matrix, kerr=-2) == pytest.approx(3)


class SampleSequence:
    def __init__(self):
        self.samples = iter([[[1, 0], [0, 0]], [[0, 0], [0, 1]], [[1, 0], [0, 1]]])
        self.calls = 0

    def standard_normal(self, shape):
        sample = np.array(next(self.samples), dtype=float)
        assert sample.shape == shape
        self.calls += 1
        return sample


def test_microcanonical_sampler_retries_below_and_above_shell(monkeypatch):
    random = SampleSequence()
    monkeypatch.setattr(classical_dynamics, "DEFAULT_RNG", random)
    matrix = np.diag([0, 1])
    state = classical_dynamics.sample_random_state_in_microcanonical_shell(
        matrix, kerr=0, action=2, energy=1, energy_error=0.1, maximal_attempt=3
    )
    assert random.calls == 3
    assert np.vdot(state, state).real == pytest.approx(2)
    assert classical_energy(state, matrix, kerr=0) == pytest.approx(1)


def test_microcanonical_sampler_reports_exhausted_attempts(monkeypatch):
    random = SampleSequence()
    monkeypatch.setattr(classical_dynamics, "DEFAULT_RNG", random)
    with pytest.raises(ValueError, match="after 2 attempts"):
        classical_dynamics.sample_random_state_in_microcanonical_shell(
            np.diag([0, 1]), kerr=0, action=2, energy=1, energy_error=0.1, maximal_attempt=2
        )
    assert random.calls == 2


def test_initial_tangent_uses_supplied_rng_and_can_project_out_state():
    seed = 42
    reference = np.random.default_rng(seed)
    tangent = reference.standard_normal(3) + 1j * reference.standard_normal(3)
    tangent /= np.linalg.norm(tangent)
    np.testing.assert_allclose(initial_tangent(np.random.default_rng(seed), 3), tangent)

    state = np.array([1j, 0.5, -0.5j])
    projected = initial_tangent(np.random.default_rng(seed), 3, state=state)
    assert np.linalg.norm(projected) == pytest.approx(1)
    assert np.vdot(state, projected) == pytest.approx(0, abs=1e-14)


def test_kerr_kick_tangent_matches_centered_finite_difference():
    state = np.array([0.8 + 0.3j, -0.1 + 0.6j])
    tangent = np.array([0.4 - 0.2j, 0.3 + 0.7j])
    kerr = 1.7
    duration = -0.07

    def exact_kerr_flow(input_state):
        result = input_state.copy()
        result[0] *= np.exp(-2j * np.pi * duration * kerr * abs(input_state[0]) ** 2)
        return result

    epsilon = 1e-6
    reference_tangent = (
        exact_kerr_flow(state + epsilon * tangent) - exact_kerr_flow(state - epsilon * tangent)
    ) / (2 * epsilon)
    evolved_state = state.copy()
    evolved_tangent = tangent.copy()
    nonlinear_kick(evolved_state, evolved_tangent, kerr, duration)
    np.testing.assert_allclose(evolved_state, exact_kerr_flow(state), atol=1e-13)
    np.testing.assert_allclose(evolved_tangent, reference_tangent, atol=1e-9, rtol=0)


def test_quadratic_flow_preserves_action_energy_and_tangent_norm(lyapunov_backend):
    state = np.array([0.9j, -1, 0.4 + 0.3j])
    tangent = np.array([1, -0.4j, 0.1 + 0.6j])
    matrix = individual_quadratic_matrix([1, -1], disorder_strength=1.8, g=0.9)
    rates, energy_drift, action_drift = integrate(
        state, tangent, matrix, kerr=0, checkpoints=[0.4, 0.8], step=0.031,
        renormalize_interval=0.2, backend=lyapunov_backend,
    )
    np.testing.assert_allclose(rates, [0, 0], atol=1e-11)
    assert energy_drift < 1e-11
    assert action_drift < 1e-11


def test_pure_kerr_rate_uses_requested_elapsed_time_for_nondividing_step(lyapunov_backend):
    checkpoints = np.array([0.17, 0.34])
    rates, _, _ = integrate(
        [1, 1j], [1, 0], np.zeros((2, 2)), kerr=2,
        checkpoints=checkpoints, step=0.07, renormalize_interval=0.17, backend=lyapunov_backend,
    )
    # The radial derivative of the hub phase contributes 4πK t to the tangent.
    expected_rates = 0.5 * np.log1p((4 * np.pi * 2 * checkpoints) ** 2) / checkpoints
    np.testing.assert_allclose(rates, expected_rates, atol=1e-12, rtol=0)


def test_integrator_rejects_a_checkpoint_between_renormalizations():
    with pytest.raises(ValueError, match="positive multiples"):
        integrate(
            [1, 1j], [1, 0], np.zeros((2, 2)), kerr=2,
            checkpoints=[0.2], step=0.05, renormalize_interval=0.15,
        )


def test_integrator_rejects_an_unknown_backend():
    with pytest.raises(ValueError, match="backend"):
        integrate(
            [1, 1j], [1, 0], np.zeros((2, 2)), kerr=2,
            checkpoints=[0.2], step=0.05, renormalize_interval=0.1, backend="unknown",
        )


def test_noncommuting_split_agrees_with_direct_runge_kutta_tangent_evolution(lyapunov_backend):
    state = np.array([0.9 + 0.2j, -0.3 + 0.5j])
    tangent = np.array([0.2 + 0.3j, 0.7 - 0.1j])
    tangent /= np.linalg.norm(tangent)
    matrix = np.array([[0.0, 1.1], [1.1, -0.7]])
    kerr = 1.3
    duration = 0.24

    def right_hand_side(state_and_tangent):
        state, tangent = state_and_tangent
        state_derivative = matrix @ state
        tangent_derivative = matrix @ tangent
        occupation = abs(state[0]) ** 2
        occupation_derivative = 2 * np.real(state[0].conj() * tangent[0])
        state_derivative[0] += kerr * occupation * state[0]
        tangent_derivative[0] += kerr * (occupation * tangent[0] + occupation_derivative * state[0])
        return -2j * np.pi * np.array([state_derivative, tangent_derivative])

    direct_state_and_tangent = np.array([state, tangent])
    reference_step = duration / 1000
    for _ in range(1000):
        first = right_hand_side(direct_state_and_tangent)
        second = right_hand_side(direct_state_and_tangent + reference_step * first / 2)
        third = right_hand_side(direct_state_and_tangent + reference_step * second / 2)
        fourth = right_hand_side(direct_state_and_tangent + reference_step * third)
        direct_state_and_tangent += reference_step * (first + 2 * second + 2 * third + fourth) / 6
    expected_rate = np.log(np.linalg.norm(direct_state_and_tangent[1])) / duration

    errors = []
    for step in (0.02, 0.01):
        rates, _, action_drift = integrate(
            state, tangent, matrix, kerr, checkpoints=[duration], step=step,
            renormalize_interval=duration, backend=lyapunov_backend,
        )
        errors.append(abs(rates[0] - expected_rate))
        assert action_drift < 1e-11
    assert errors[1] < 1e-4
    assert errors[0] > 12 * errors[1]  # Fourth-order convergence gives a factor of 16.


@pytest.mark.parametrize("matrix_dtype", [np.float64, np.complex128, np.float32, np.complex64])
def test_numba_matches_numpy_for_a_seeded_nonlinear_trajectory(require_numba, matrix_dtype):
    from Numerics.lyapunov import warm_up_numba

    warm_up_numba()
    random = np.random.default_rng(212)
    state = random.standard_normal(5) + 1j * random.standard_normal(5)
    state *= np.sqrt(3) / np.linalg.norm(state)
    tangent = initial_tangent(random, len(state), state=state)
    disorder_pattern = np.array([-3, -1, 1, 3]) / np.sqrt(5)
    matrix = individual_quadratic_matrix(disorder_pattern, disorder_strength=40, g=20)
    if np.issubdtype(matrix_dtype, np.complexfloating):
        matrix = matrix.astype(complex)
        matrix[0, 1] *= np.exp(0.3j)
        matrix[1, 0] = matrix[0, 1].conjugate()
    matrix = matrix.astype(matrix_dtype)
    checkpoints = np.array([0.008, 0.024, 0.08])
    original_inputs = [array.copy() for array in (state, tangent, matrix, checkpoints)]

    numpy_rates, numpy_energy_drift, numpy_action_drift = integrate(
        state, tangent, matrix, -50, checkpoints, 0.00025, 0.008,
    )
    numba_rates, numba_energy_drift, numba_action_drift = integrate(
        state, tangent, matrix, -50, checkpoints, 0.00025, 0.008, backend="numba",
    )

    np.testing.assert_allclose(numba_rates, numpy_rates, rtol=1e-10, atol=1e-10)
    assert numba_energy_drift == pytest.approx(numpy_energy_drift, abs=1e-9)
    assert numba_action_drift == pytest.approx(numpy_action_drift, abs=1e-11)
    for array, original in zip((state, tangent, matrix, checkpoints), original_inputs):
        np.testing.assert_array_equal(array, original)
