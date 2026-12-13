"""Exact-result tests for the Gaussian-matched speciation crossing (Letters t_S offset diagnostic)."""
import numpy as np
import pytest

from diffusion_memory.cloning import _latent_f, exact_crossing, latent_root
from experiments.diffusion_speciation_offset import (gaussian_latent_crossing, gaussian_latent_curve,
                                              pair_gaussian_model)


def test_isotropic_model_equals_exact_one_dimensional_latent_crossing():
    # Sigma = sigma^2 I and half-separation m: the closed form is 0.5 ln(m^2/u^2 + 1 - sigma^2).
    d, m, sigma = 20, 2.1213203435596424, 0.5
    D = np.zeros(d); D[3] = 2*m
    evals, evecs = np.full(d, sigma**2), np.eye(d)
    for level in (.75, .775):
        expected = exact_crossing(m, sigma, level, kind="latent")
        assert gaussian_latent_crossing(D, evals, evecs, level) == pytest.approx(expected, abs=1e-9)


def test_large_within_class_variance_gives_a_crossing_below_half_log_lambda():
    # sigma^2 > 1/2 along the separation: 0.5 ln(m^2/u^2+1-sigma^2) < 0.5 ln(m^2+sigma^2) for u ~ 1.
    m, sigma = 4.0, 2.0
    D = np.array([2*m, 0., 0.])
    t = gaussian_latent_crossing(D, np.array([sigma**2, 1., 1.]), np.eye(3), .775)
    assert t == pytest.approx(.5*np.log(m*m/latent_root(.775)**2+1-sigma*sigma), abs=1e-9)
    assert t < .5*np.log(m*m+sigma*sigma)


def test_directions_orthogonal_to_the_separation_do_not_matter():
    D = np.array([3., 0., 0., 0.])
    base = gaussian_latent_crossing(D, np.array([.7, .2, 5., 9.]), np.eye(4), .775)
    other = gaussian_latent_crossing(D, np.array([.7, 3., .1, 40.]), np.eye(4), .775)
    assert base == other


def test_curve_matches_the_latent_quadrature_and_hits_the_level_at_the_crossing():
    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
    evals = np.array([.3, .9, 1.7, 2.5, 4., 6.])
    D = rng.normal(size=6)*2
    t = gaussian_latent_crossing(D, evals, q, .775)
    assert gaussian_latent_curve(D, evals, q, t) == pytest.approx(.775, abs=1e-9)
    # At t, s_t^2 = e^{-2t} D^T Sigma_t^{-1} D and the curve is f(s_t/2).
    sigma_t = np.exp(-2*.4)*(q*evals)@q.T+(1-np.exp(-2*.4))*np.eye(6)
    s = np.sqrt(np.exp(-2*.4)*D@np.linalg.solve(sigma_t, D))
    assert gaussian_latent_curve(D, evals, q, .4) == pytest.approx(_latent_f(s/2), abs=1e-12)


def test_absent_crossing_is_nan():
    # s_0/2 below the 0.775 root: the agreement starts below the level.
    D = np.array([.5, 0.])
    assert np.isnan(gaussian_latent_crossing(D, np.array([1., 1.]), np.eye(2), .775))


def test_pair_gaussian_model_reproduces_lambda_sep_definition():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(50, 5))+np.array([1, 0, 0, 0, 0])
    B = rng.normal(size=(70, 5))*np.array([2, 1, 1, 1, 1])
    model = pair_gaussian_model(A, B)
    D = A.mean(0)-B.mean(0)
    S = .5*(np.cov(A.T, bias=True)+np.cov(B.T, bias=True))
    e = D/np.linalg.norm(D)
    assert model["half_separation"] == pytest.approx(np.linalg.norm(D)/2, abs=1e-12)
    assert model["sigma_sep"]**2 == pytest.approx(e@S@e, abs=1e-12)
    assert model["lambda_sep"] == pytest.approx(e@(S+np.outer(D, D)/4)@e, abs=1e-12)
    np.testing.assert_allclose((model["evecs"]*model["evals"])@model["evecs"].T, S, atol=1e-12)


def test_empirical_score_two_atoms_crosses_at_the_exact_zero_variance_latent_time():
    # Two atoms at +-b e are a two-Gaussian mixture with sigma -> 0. Endpoints recover the atoms, so the
    # sign label equals the latent label, and the exact crossing is 0.5 ln(b^2/u^2 + 1).
    import torch
    from experiments.diffusion_speciation_offset import empirical_score_crossings
    b = 2.
    points = torch.tensor([[b, 0., 0.], [-b, 0., 0.]], dtype=torch.float64)
    result = empirical_score_crossings(points, lambda x: (x[:, 0] > 0).long(), n_base=4000, grid_N=500,
                                       clone_times=np.geomspace(.01, 3., 25), seed=0, device="cpu",
                                       dtype=torch.float64, n_boot=200)
    expected = .5*np.log(b*b/latent_root(.775)**2+1)
    assert result["t_S"] == pytest.approx(expected, abs=.05)
    assert result["t_half"] == pytest.approx(.5*np.log(b*b/latent_root(.75)**2+1), abs=.05)
    assert result["phi_at_first_time"] == 1.
    assert result["ci95"][0] <= result["t_S"] <= result["ci95"][1]
    assert set(result["curve"].columns) >= {"t_clone", "phi", "se", "n"}
