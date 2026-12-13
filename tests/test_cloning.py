"""Analytical and sampling checks for both finite-separation clone observables."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.integrate import quad
from scipy.special import expit

from diffusion_memory.cloning import (
    exact_crossing, speciation_curve_Quadrature_2GMM,
    speciation_curve_sign_quadrature_2GMM, speciation_curve_cloning,
)
from diffusion_memory.metrics import agreement_curve, reference_eps, t_half, t_collapse
from diffusion_memory.scores import EmpiricalScore, MixtureScore


def test_latent_roots_and_finite_separation_inversion():
    for level, root in [(0.75, 0.922412292640), (0.775, 0.999367564588)]:
        pfun = lambda z: expit(2*(root*root+root*z))
        expected = quad(lambda z: (pfun(z)**2+(1-pfun(z))**2)*np.exp(-z*z/2)/np.sqrt(2*np.pi),
                        -12, 12, epsabs=1e-12)[0]
        assert expected == pytest.approx(level, abs=1e-12)
        for b in (1.5, 3., 7.):
            t = exact_crossing(b, 0.5, level, kind="latent")
            formula = .5*np.log(b*b/(root*root)+1-.25)
            assert t == pytest.approx(formula, abs=1e-10)
            assert speciation_curve_Quadrature_2GMM(t, b, .5) == pytest.approx(level, abs=1e-10)
    b = 3*np.sqrt((1-.95)/2)
    assert speciation_curve_Quadrature_2GMM(0, b, .5) == pytest.approx(.758670968776, abs=1e-11)
    assert np.isnan(exact_crossing(b, .5, .775, kind="latent"))


def test_sign_and_latent_limits_are_distinct_at_finite_overlap():
    b, sigma = .5, .5
    assert speciation_curve_sign_quadrature_2GMM(0, b, sigma) == 1
    assert .5 < speciation_curve_Quadrature_2GMM(0, b, sigma) < .9
    for fn in (speciation_curve_Quadrature_2GMM, speciation_curve_sign_quadrature_2GMM):
        assert fn(20, b, sigma) == pytest.approx(.5, abs=1e-12)
    for t in (.02, .2, 1.):
        crossing = exact_crossing(b, sigma, .775, kind="sign")
        assert crossing >= 0
        assert speciation_curve_sign_quadrature_2GMM(crossing, b, sigma) == pytest.approx(.775, abs=1e-10)
        # Soft posterior agreement depends only on instantaneous normalized separation.
        u = b*np.exp(-t)/np.sqrt(.25*np.exp(-2*t)-np.expm1(-2*t))
        assert speciation_curve_Quadrature_2GMM(t, b, sigma) == pytest.approx(
            speciation_curve_Quadrature_2GMM(0, u, 1), abs=1e-11)


def test_estimators_exact_interpolation_absence_and_reference():
    curve = pd.DataFrame({"t_clone": [1., np.e, np.e**2], "phi_sign": [.9, .7, .5]})
    assert t_half(curve, level=.8, column="phi_sign") == pytest.approx(np.exp(.5))
    assert np.isnan(t_half(curve, level=.95, column="phi_sign"))
    assert reference_eps(torch.tensor([[0., 0.], [3., 4.], [6., 8.]])) == pytest.approx(2.5/np.sqrt(2))
    df = pd.DataFrame({"t_clone": [1., 1., 2., 2.], "base_id": [0, 1, 0, 1],
                       "same_class": [1, 1, 1, 0], "phi_sign": [1., 1., 1., 0.],
                       "phi_latent": [.9, .9, .6, .6], "clone_dist": [.1, .1, 2., 2.],
                       "same_nn": [1, 1, 1, 0]})
    curve = agreement_curve(df)
    assert curve.phi_sign.tolist() == [1., .5]
    assert t_collapse(df, .5) == 1.


def test_gate1_predictions_and_regression_are_independent():
    from diffusion_memory.metrics import collapse_predictions
    from experiments.diffusion_speciation_check import regression_check
    for K in (16, 64, 256, 1024):
        predictions = collapse_predictions(K, 100, 1.)
        assert predictions["predicted_power"] == pytest.approx(.5*np.log(1+K**(-.02)))
        assert predictions["predicted_biroli_eq10"] == pytest.approx(.5*np.log(1+1/(K**.02-1)))
    passed = regression_check(np.array([1., 2., 3.]), np.array([1.1, 2.1, 3.1]))
    assert passed["pass"] and passed["slope"] == pytest.approx(1.)
    failed = regression_check(np.array([1., 2., 3.]), np.array([2., 4., 6.]))
    assert not failed["pass"]
    assert not regression_check(np.array([1., 2.]), np.array([np.nan, 1.]))["pass"]


def test_gate1_approved_policy_keeps_alternative_fit_diagnostic():
    from experiments.diffusion_speciation_check import apply_gate_policy
    original = {"seed": 0, "part_a_pass": True, "checks": [
        {"name": "A_curve", "pass": True},
        {"name": "B_K16_seed0_endpoints", "pass": True},
        {"name": "t_C_distance_vs_predicted_power", "pass": False},
        {"name": "t_C_same_nn_vs_predicted_power", "pass": False},
        {"name": "t_C_distance_vs_predicted_biroli_eq10", "pass": True},
        {"name": "t_C_same_nn_vs_predicted_biroli_eq10", "pass": True},
    ]}
    result = apply_gate_policy(original)
    assert result["gate1_pass"] and result["part_b_pass"]
    assert not result["checks"][2]["pass"]
    assert not result["checks"][2]["required_for_gate"]
    assert "required_for_gate" not in original["checks"][2]
    original["checks"][-1]["pass"] = False
    result = apply_gate_policy(original)
    assert not result["gate1_pass"] and not result["part_b_pass"]


@pytest.mark.slow
def test_cloning_simulation_matches_both_quadratures_and_crossings():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        b, sigma = .7, .5
        score = MixtureScore(torch.tensor([[b], [-b]], dtype=torch.float64), sigma)
        times = np.unique(np.r_[np.geomspace(.005, 3, 42), .05, .2, .5, 1., 3.])
        df = speciation_curve_cloning(score, 1, 12_000, times,
            lambda x: (x[:, 0] > 0).long(), grid_N=1000,
            gen=torch.Generator().manual_seed(17), batch_size=12_000)
        curve = agreement_curve(df)
        for column, fn in [("phi_sign", speciation_curve_sign_quadrature_2GMM),
                           ("phi_latent", speciation_curve_Quadrature_2GMM)]:
            expected = np.array([fn(t, b, sigma) for t in curve.t_clone])
            assert np.max(np.abs(curve[column]-expected)) < .03
            for level in (.75, .775):
                exact = exact_crossing(b, sigma, level, kind=column.removeprefix("phi_"))
                measured = t_half(curve, level, column=column)
                assert abs(measured-exact) < .05
        assert curve.iloc[0].clone_dist_median < curve.iloc[-1].clone_dist_median
        assert curve.iloc[0].clone_dist_median < .25
        assert curve.iloc[-1].clone_dist_median > .5
    finally:
        torch.set_num_threads(old)


@pytest.mark.slow
def test_empirical_collapse_definitions_on_a_fixed_reference():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        gen = torch.Generator().manual_seed(18)
        points = torch.randn((32, 50), dtype=torch.float64, generator=gen)
        times = np.geomspace(.01, 10, 45)
        df = speciation_curve_cloning(EmpiricalScore(points), 50, 1000, times,
            lambda x: (x[:, 0]>0).long(), train_points=points, grid_N=1000,
            gen=gen, batch_size=1000)
        distance_tc = t_collapse(df, reference_eps(points))
        nn_tc = t_collapse(df, method="same_nn", K=32)
        # These operational criteria need only coincide to the clone-observation grid resolution.
        actual_times = np.sort(df.t_clone.unique())
        i = int(np.clip(np.searchsorted(actual_times, nn_tc), 1, len(actual_times)-1))
        local_step = actual_times[i]-actual_times[i-1]
        assert abs(distance_tc-nn_tc) <= local_step
    finally:
        torch.set_num_threads(old)
