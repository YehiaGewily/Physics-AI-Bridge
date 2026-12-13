"""Exact checks for the binary RBM and the separate spin/Gaussian marginal.

The sampler gate uses all visible states and a partition function computed in
log-space. Its fixed tolerances are TV < 0.02 and chi-square p > 0.001.
The Hopfield equivalence uses normalized N(0, I) hidden priors, so its
state-independent diagonal offset is P/2, without a Gaussian measure constant.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import expit, logsumexp
from scipy.stats import chisquare

from ising_simulation.hopfield.core import HopfieldNetwork
from ising_simulation.rbm.core import RBM


def _states(n: int) -> np.ndarray:
    return np.array(list(itertools.product((0.0, 1.0), repeat=n)))


def _tiny_model() -> RBM:
    model = RBM(6, 4, rng=np.random.default_rng(1))
    parameters = np.random.default_rng(0)
    model.W[:] = parameters.normal(0, 0.5, (6, 4))
    model.a[:] = parameters.normal(0, 0.3, 6)
    model.b[:] = parameters.normal(0, 0.3, 4)
    return model


def test_energy_conditionals_and_free_energy_by_enumeration() -> None:
    """Enumerate 64 x 16 joint states, independently checking all signs."""
    model = _tiny_model()
    visible, hidden = _states(6), _states(4)
    direct = np.array([
        [-model.a @ v - model.b @ h - v @ model.W @ h for h in hidden]
        for v in visible
    ])
    energies = model.energy(visible[:, None, :], hidden[None, :, :])
    np.testing.assert_allclose(energies, direct, rtol=0, atol=1e-12)
    error = float(np.max(np.abs(model.free_energy(visible) + logsumexp(-direct, axis=1))))
    print(f"free_energy_max_abs_error={error:.12g}")
    assert error < 1e-10
    conditional_h = np.exp(-direct - logsumexp(-direct, axis=1, keepdims=True)) @ hidden
    conditional_v = np.exp(-direct.T - logsumexp(-direct.T, axis=1, keepdims=True)) @ visible
    np.testing.assert_allclose(model.hidden_probabilities(visible), conditional_h, rtol=0, atol=1e-12)
    np.testing.assert_allclose(model.visible_probabilities(hidden), conditional_v, rtol=0, atol=1e-12)


@pytest.mark.slow
def test_sampler_matches_exact_boltzmann_distribution() -> None:
    """205,000 transitions: burn 5,000, retain every second of 200,000."""
    model = _tiny_model()
    visible = _states(6)
    log_weights = -model.free_energy(visible)
    exact = np.exp(log_weights - logsumexp(log_weights))
    state = np.zeros(6)
    counts = np.zeros(64, dtype=np.int64)
    powers = 2 ** np.arange(5, -1, -1)
    for step in range(205_000):
        state = model.gibbs_step(state)
        if step >= 5_000 and (step - 5_000) % 2 == 1:
            counts[int(state @ powers)] += 1
    assert counts.sum() == 100_000
    tv = float(0.5 * np.abs(counts / counts.sum() - exact).sum())
    p_value = float(chisquare(counts, counts.sum() * exact).pvalue)
    print(f"sampler_seed=1 parameter_seed=0 retained={counts.sum()} TV={tv:.8f} chi_square_p={p_value:.8f}")
    assert tv < 0.02
    assert p_value > 0.001


def test_free_energy_matches_enumerated_hidden_energy() -> None:
    """Test 2: F(v) = -log sum_h exp(-E(v,h)), for all 64 visible states."""
    model = _tiny_model()
    visible, hidden = _states(6), _states(4)
    joint_energy = model.energy(visible[:, None, :], hidden[None, :, :])
    enumerated = -logsumexp(-joint_energy, axis=1)
    error = float(np.max(np.abs(model.free_energy(visible) - enumerated)))
    print(f"enumerated_hidden_free_energy_max_abs_error={error:.12g}")
    assert error < 1e-10


def test_gaussian_hidden_marginal_equals_hopfield_up_to_diagonal_constant() -> None:
    """Test 3: normalized Gaussian hidden prior gives log weight = -E_H + P/2.

    Completing the square gives exp(m^2/2) times a Gaussian centered at m.
    Numerically integrate that shifted Gaussian independently in the test;
    compare both the integral and closed form with the production helper and
    the existing zero-diagonal HopfieldNetwork, over every visible spin state.
    """
    from ising_simulation.rbm.core import gaussian_hidden_log_weight

    seed, n, p = 0, 8, 3
    rng = np.random.default_rng(seed)
    patterns = rng.choice(np.array([-1, 1], dtype=np.int8), size=(p, n))
    weights = patterns.T.astype(float) / np.sqrt(n)
    visible = 2 * _states(n) - 1
    hopfield = HopfieldNetwork(n).train(list(patterns))
    hopfield_log_weight = -np.array([hopfield.compute_energy(v) for v in visible])

    # Reference fields use the patterns and explicit loops, independently of
    # the production helper's matrix multiplication and reduction.
    fields = np.array([[sum(float(patterns[mu, i]) * v[i] for i in range(n)) / np.sqrt(n)
                        for mu in range(p)] for v in visible])
    numerical = []
    for state_fields in fields:
        log_integral = 0.0
        for field in state_fields:
            mass, _ = quad(lambda h: np.exp(-0.5 * (h - field) ** 2),
                           -np.inf, np.inf, epsabs=1e-12, epsrel=1e-12)
            log_integral += 0.5 * field ** 2 + np.log(mass) - 0.5 * np.log(2 * np.pi)
        numerical.append(log_integral)
    numerical = np.array(numerical)
    closed_form = np.sum(fields ** 2, axis=1) / 2
    actual = gaussian_hidden_log_weight(visible, weights)
    integral_error = float(np.max(np.abs(actual - numerical)))
    assert integral_error < 1e-10
    assert np.max(np.abs(actual - closed_form)) < 1e-10
    np.testing.assert_allclose(gaussian_hidden_log_weight(visible[0], weights), actual[0],
                               rtol=0, atol=1e-10)

    offsets = actual - hopfield_log_weight
    offset_error = float(np.max(np.abs(offsets - p / 2)))
    spread = float(np.ptp(offsets))
    assert offset_error < 1e-10
    assert spread < 1e-10
    assert np.max(np.abs(numerical - hopfield_log_weight - p / 2)) < 1e-10
    # Removing the Hebbian diagonal removes exactly P/n at each visible site.
    np.testing.assert_allclose(np.diag(weights @ weights.T), p / n, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(np.diag(hopfield.W), np.zeros(n))
    print(f"gaussian_hidden_seed={seed} states={len(visible)} expected_offset={p / 2:.12g} "
          f"offset_max_abs_error={offset_error:.12g} offset_spread={spread:.12g} "
          f"numerical_integral_max_abs_error={integral_error:.12g}")


def test_gaussian_hidden_normalized_prior_and_input_validation() -> None:
    """The normalized prior integrates to one at zero coupling; reject bad inputs."""
    from ising_simulation.rbm.core import gaussian_hidden_log_weight

    visible = 2 * _states(8) - 1
    np.testing.assert_array_equal(gaussian_hidden_log_weight(visible, np.zeros((8, 3))), np.zeros(256))
    for invalid in (np.zeros((1, 8)), np.ones((2, 7)), np.full((1, 8), np.nan)):
        with pytest.raises(ValueError):
            gaussian_hidden_log_weight(invalid, np.zeros((8, 3)))
    for invalid in (np.zeros(8), np.zeros((7, 3)), np.zeros((8, 0)), np.full((8, 3), np.nan)):
        with pytest.raises(ValueError):
            gaussian_hidden_log_weight(visible, invalid)


@pytest.mark.parametrize("persistent", [False, True])
def test_one_minibatch_update_matches_independent_cd_calculation(persistent: bool) -> None:
    """Replay the RNG and both expectation terms; check all parameters exactly."""
    model = RBM(3, 2, rng=np.random.default_rng(27))
    reference_rng = np.random.default_rng(27)
    weights = reference_rng.normal(0, 0.01, (3, 2))
    a, b = np.zeros(3), np.zeros(2)
    data = np.array([[0., 1., 1.], [1., 0., 1.]])
    positive = expit(data @ weights + b)
    negative = reference_rng.integers(0, 2, size=data.shape).astype(float) if persistent else data.copy()
    for _ in range(3):
        h = (reference_rng.random((2, 2)) < expit(negative @ weights + b)).astype(float)
        negative = (reference_rng.random((2, 3)) < expit(h @ weights.T + a)).astype(float)
    negative_h = expit(negative @ weights + b)
    expected_w = weights + 0.07 * (data.T @ positive - negative.T @ negative_h) / 2
    expected_a = a + 0.07 * (data - negative).mean(axis=0)
    expected_b = b + 0.07 * (positive - negative_h).mean(axis=0)
    method = model.train_pcd if persistent else model.train_cd
    method(data, epochs=1, batch_size=2, k=3, learning_rate=0.07, shuffle=False)
    np.testing.assert_allclose(model.W, expected_w, rtol=0, atol=1e-14)
    np.testing.assert_allclose(model.a, expected_a, rtol=0, atol=1e-14)
    np.testing.assert_allclose(model.b, expected_b, rtol=0, atol=1e-14)
    if persistent:
        np.testing.assert_array_equal(model.persistent_visible, negative)


def test_pcd_chain_survives_training_calls_and_short_final_batch() -> None:
    """Fixed fantasy population persists, even when the final data batch is short."""
    model = RBM(3, 2, rng=np.random.default_rng(8))
    model.train_pcd(_states(3)[:5], epochs=1, batch_size=3, k=2, shuffle=False)
    assert model.persistent_visible.shape == (3, 3)
    reference_rng = np.random.default_rng(0)
    reference_rng.bit_generator.state = model.rng.bit_generator.state
    expected = model.persistent_visible.copy()
    for _ in range(2):
        h = reference_rng.random((3, 2)) < expit(expected @ model.W + model.b)
        expected = (reference_rng.random((3, 3)) < expit(h @ model.W.T + model.a)).astype(float)
    model.train_pcd(_states(3)[:2], epochs=1, batch_size=3, k=2, shuffle=False)
    np.testing.assert_array_equal(model.persistent_visible, expected)


@pytest.mark.parametrize("method_name", ["train_cd", "train_pcd"])
def test_training_is_seeded_binary_and_uses_all_minibatches(method_name: str) -> None:
    data = _states(3)[:5]
    models = [RBM(3, 2, rng=np.random.default_rng(11)) for _ in range(2)]
    for model in models:
        history = getattr(model, method_name)(data, epochs=3, batch_size=2, k=2)
        assert len(history) == 3
        assert [row["updates"] for row in history] == [3, 6, 9]
        assert all(np.isfinite(row["reconstruction_mse"]) for row in history)
        generated = model.sample(7, steps=4)
        assert generated.shape == (7, 3)
        assert np.isin(generated, [0, 1]).all()
    np.testing.assert_array_equal(models[0].W, models[1].W)
    np.testing.assert_array_equal(models[0].a, models[1].a)
    np.testing.assert_array_equal(models[0].b, models[1].b)


def test_zero_model_reconstruction_error_and_numerical_stability() -> None:
    model = RBM(3, 2, rng=np.random.default_rng(2))
    model.W[:] = 0
    assert model.reconstruction_error(_states(3)) == 0.25
    model.a[:] = [1000, -1000, 0]
    model.b[:] = [1000, -1000]
    model.W[:] = 1000
    with np.errstate(over="raise", invalid="raise"):
        assert np.isfinite(model.free_energy(_states(3))).all()
        assert np.isfinite(model.hidden_probabilities(_states(3))).all()
        assert np.isfinite(model.visible_probabilities(_states(2))).all()


def test_invalid_training_settings_fail_before_mutation() -> None:
    model = RBM(3, 2, rng=np.random.default_rng(4))
    original = model.W.copy()
    for kwargs in ({"k": 0}, {"epochs": 0}, {"batch_size": 0}, {"learning_rate": -1}):
        with pytest.raises(ValueError):
            model.train_cd(_states(3), **kwargs)
    for invalid in (np.empty((0, 3)), np.ones((2, 4)), np.full((2, 3), -1), np.full((2, 3), np.nan)):
        with pytest.raises(ValueError):
            model.train_pcd(invalid)
    np.testing.assert_array_equal(model.W, original)


def test_letter_data_are_phase2_patterns_with_seeded_pixel_flips() -> None:
    from experiments.rbm_train import make_letter_data
    from ising_simulation.hopfield.utils import create_letter_pattern

    clean = np.stack([(create_letter_pattern(c) + 1) / 2 for c in "NOVER"])
    data, labels = make_letter_data(np.random.default_rng(0), samples_per_letter=3, flip_probability=0)
    np.testing.assert_array_equal(data, np.repeat(clean, 3, axis=0))
    np.testing.assert_array_equal(labels, np.repeat(np.arange(5), 3))
    noisy, _ = make_letter_data(np.random.default_rng(12), samples_per_letter=3, flip_probability=0.05)
    reference = np.repeat(clean, 3, axis=0)
    mask = np.random.default_rng(12).random(reference.shape) < 0.05
    np.testing.assert_array_equal(noisy, np.where(mask, 1 - reference, reference))
