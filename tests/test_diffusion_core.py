"""Independent exact-result checks for continuous OU diffusion (Batch 1)."""
from __future__ import annotations

import numpy as np
import pytest
import torch
from scipy.stats import chisquare

from diffusion_memory.config import Gate1Config, load_config
from diffusion_memory.data import gaussian_mixture
from diffusion_memory.scores import EmpiricalScore, MixtureScore
from diffusion_memory.sde import delta, forward_sample, reverse_sde, time_grid


@pytest.fixture(autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def generator(seed=0):
    return torch.Generator(device="cpu").manual_seed(seed)


@pytest.mark.parametrize("t", [0.01, 0.5, 3.0])
def test_score_is_logpdf_gradient(t):
    means, _, _, _ = gaussian_mixture(8, 0.8, 3, 0.5, seed=0)
    model = MixtureScore(torch.tensor(means), 0.5)
    x = torch.randn((31, 8), dtype=torch.float64, generator=generator(1)).requires_grad_()
    reference = torch.autograd.grad(model.mixture_logpdf_t(x, t).sum(), x)[0]
    actual = model(x, t)
    assert ((actual-reference).abs() / reference.abs().clamp_min(1e-12)).max() < 1e-8


def test_empirical_one_point_and_seeded_forward_are_exact():
    point = torch.tensor([[1., -2., 3.]], dtype=torch.float64)
    x = torch.randn((11, 3), dtype=torch.float64, generator=generator(2))
    t = 0.5
    expected = (np.exp(-t)*point-x) / (-np.expm1(-2*t))
    torch.testing.assert_close(EmpiricalScore(point)(x, t), expected, rtol=0, atol=1e-14)
    z = torch.randn(x.shape, dtype=x.dtype, generator=generator(3))
    torch.testing.assert_close(forward_sample(x, t, generator(3)),
                               np.exp(-t)*x + np.sqrt(-np.expm1(-2*t))*z,
                               rtol=0, atol=1e-14)
    assert float(delta(1e-12)) == pytest.approx(-np.expm1(-2e-12), rel=1e-15)


def test_gaussian_geometry_and_nested_seeded_sampling():
    means, u, v, sample = gaussian_mixture(100, 0.95, 3., 0.5, seed=4)
    np.testing.assert_allclose(means @ means.T, [[9, 8.55], [8.55, 9]], atol=1e-12)
    assert abs(u @ v) < 1e-12
    other = gaussian_mixture(100, 0.95, 3., 0.5, seed=4)[3]
    np.testing.assert_array_equal(sample(40)[0], other(40)[0])


@pytest.mark.parametrize("d", [100, 400, 1600])
def test_gate_projection_is_the_exact_full_dimensional_score(d):
    means, _, v, _ = gaussian_mixture(d, .95, 3., .5, seed=12)
    x = torch.randn((40, d), dtype=torch.float64, generator=generator(13))
    direction = torch.tensor(v)
    centre = torch.tensor(means.mean(0))
    b = np.linalg.norm(means[0]-means[1])/2
    full = MixtureScore(torch.tensor(means), .5)
    projected = MixtureScore(torch.tensor([[b], [-b]], dtype=torch.float64), .5)
    t = .5
    y = ((x-np.exp(-t)*centre) @ direction)[:, None]
    torch.testing.assert_close((full(x, t) @ direction)[:, None], projected(y, t),
                               rtol=0, atol=1e-12)


def test_forward_marginal_against_analytic_moments():
    means, _, v, sample = gaussian_mixture(8, 0.5, 3., 0.5, seed=5)
    x0, _ = sample(200_000)
    x = forward_sample(torch.tensor(x0), 1., generator(6)).numpy()
    expected_mean = np.exp(-1)*means.mean(0)
    expected_var = np.exp(-2)*0.25 - np.expm1(-2) + np.exp(-2)*2.25*v**2
    se_mean = np.sqrt(expected_var/len(x))
    assert np.all(np.abs(x.mean(0)-expected_mean) < 4*se_mean)
    # Empirical fourth moment supplies the sampling SE of variance, independently of OU code.
    central = x-expected_mean
    se_var = np.sqrt((np.mean(central**4, axis=0)-expected_var**2)/len(x))
    assert np.all(np.abs(x.var(0)-expected_var) < 4*se_var)


def test_grid_storage_and_tweedie_single_point():
    grid = time_grid(1e-3, 10., 1000)
    assert grid[0] == 10 and grid[-1] == 1e-3
    assert torch.all(grid[1:] < grid[:-1])
    assert torch.max((grid[:-1]-grid[1:])/grid[:-1]) < 0.02
    point = torch.tensor([[1., -2.]], dtype=torch.float64)
    final, stored = reverse_sde(EmpiricalScore(point), torch.zeros((16, 2), dtype=torch.float64),
                                grid, generator(7), store_at=[0.7, 0.001])
    torch.testing.assert_close(final, point.expand_as(final), rtol=0, atol=1e-12)
    assert len(stored) == 2
    assert all(torch.min(torch.abs(grid-t)) == 0 for t in stored)


@pytest.mark.slow
def test_single_gaussian_round_trip():
    n, d = 20_000, 50
    gen = generator(8)
    x = torch.randn((n, d), dtype=torch.float64, generator=gen)
    score = MixtureScore(torch.zeros((1, d), dtype=torch.float64), 2.)
    final, _ = reverse_sde(score, x, time_grid(1e-3, 10., 1000), gen)
    assert abs(float(final.var(dim=0, unbiased=True).mean())-4) < 0.02*4
    assert torch.all(final.mean(0).abs() < 4*np.sqrt(4/n))


@pytest.mark.slow
def test_mixture_round_trip():
    n, d = 20_000, 100
    means, _, _, _ = gaussian_mixture(d, 0.5, 10., 1., seed=9)
    score = MixtureScore(torch.tensor(means), 1.)
    gen = generator(10)
    final, _ = reverse_sde(score, torch.randn((n, d), dtype=torch.float64, generator=gen),
                           time_grid(1e-3, 10., 1000), gen)
    labels = torch.cdist(final, score.means).argmin(1)
    assert abs(float((labels == 0).double().mean())-.5) < 4*np.sqrt(.25/n)
    for k in (0, 1):
        selected = final[labels == k]
        assert torch.all((selected.mean(0)-score.means[k]).abs() < 4/np.sqrt(len(selected)))
        assert abs(float(selected.var(dim=0, unbiased=True).mean())-1) < .02


@pytest.mark.slow
def test_empirical_score_memorizes_uniform_training_atoms():
    gen = generator(11)
    points = torch.randn((10, 20), dtype=torch.float64, generator=gen)
    final, _ = reverse_sde(EmpiricalScore(points),
                           torch.randn((1000, 20), dtype=torch.float64, generator=gen),
                           time_grid(1e-3, 10., 1000), gen)
    distances, nearest = torch.cdist(final, points).min(1)
    assert torch.all(distances/np.sqrt(20) < 1e-2)
    counts = torch.bincount(nearest, minlength=10).numpy()
    assert np.all(counts > 0)
    assert chisquare(counts).pvalue > .001


def test_config_round_trip_and_invalid_grid(tmp_path):
    path = tmp_path / "gate.yaml"
    path.write_text("seed: 7\nR: 3.0\nsigma: 0.5\n", encoding="utf-8")
    cfg = load_config(path)
    assert isinstance(cfg, Gate1Config) and cfg.seed == 7 and cfg.R == 3
    with pytest.raises(ValueError):
        time_grid(0, 10, 1000)
    with pytest.raises(ValueError):
        load_config(path, overrides={"sigma": -1})
