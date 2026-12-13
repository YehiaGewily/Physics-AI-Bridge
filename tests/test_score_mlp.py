"""Preregistered Batch 2 checks: direct OU scores, EMA, and learned score convergence."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from diffusion_memory.exact_scores import EmpiricalScore, MixtureScore, mixture_logpdf_t
from diffusion_memory.models import EMA, ScoreMLP, ScoreWithGMMPosterior
from diffusion_memory.train import TrainConfig, dsm_loss, train_score_model
from diffusion_memory.data import gaussian_mixture
from diffusion_memory.sde import delta
from diffusion_memory.metrics import collapse_predictions

ROOT = Path(__file__).resolve().parents[1]


def test_exact_score_reexports_are_identity_aliases():
    import diffusion_memory.scores as original
    assert EmpiricalScore is original.EmpiricalScore
    assert MixtureScore is original.MixtureScore
    assert mixture_logpdf_t is original.mixture_logpdf_t


def test_raw_cache_ignore_rules_preserve_small_outputs():
    for path in ("results/diffusion/speciation_check/cache.parquet", "results/diffusion/baseline_check/run/samples.pt"):
        result = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT)
        assert result.returncode == 0, path
    for suffix in ("csv", "json", "png"):
        result = subprocess.run(["git", "check-ignore", "-q", f"results/diffusion/baseline_check/check.{suffix}"], cwd=ROOT)
        assert result.returncode == 1, suffix


def test_mlp_shape_time_batch_and_delta_scaling():
    torch.manual_seed(0)
    model = ScoreMLP(5, width=512, blocks=3, time_dim=64)
    x = torch.ones((7, 5))
    t = torch.full((7,), .2)
    assert model(x, t).shape == x.shape
    torch.testing.assert_close(model(x, .2), model(x, t))
    # Constant final network vector must scale exactly as 1/sqrt(Delta), no hidden sign flip.
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.fill_(2.)
    expected = torch.full_like(x, 2/np.sqrt(-np.expm1(-.4)))
    torch.testing.assert_close(model(x, t), expected)
    assert len(model.blocks) == 3
    assert model.time_dim == 64


def test_ema_and_dsm_match_independent_exact_calculation():
    torch.manual_seed(1)
    model = ScoreMLP(3, width=16, blocks=3, time_dim=64)
    ema = EMA(model, decay=.999)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(2)
    ema.update(model)
    for name, value in ema.model.named_parameters():
        torch.testing.assert_close(value, before[name]+.002, rtol=1e-5, atol=1e-7)
    torch.testing.assert_close(ema.model.frequencies, model.frequencies, rtol=0, atol=0)
    score = torch.tensor([[1., -2.], [.5, 3.]])
    noise = torch.tensor([[.2, 1.], [-.1, 2.]])
    times = torch.tensor([.1, .5])
    expected = ((score*torch.sqrt(-torch.expm1(-2*times))[:, None]+noise)**2).mean()
    torch.testing.assert_close(dsm_loss(score, noise, times), expected, rtol=0, atol=0)


def test_gmm_posterior_wrapper_never_substitutes_an_exact_score():
    torch.manual_seed(2)
    model = ScoreMLP(2,width=16)
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.zero_()
    means = torch.tensor([[1.,0.],[-1.,0.]])
    wrapped = ScoreWithGMMPosterior(model,means,.5)
    x = torch.tensor([[1.,0.],[-1.,0.]])
    torch.testing.assert_close(wrapped(x,.5),torch.zeros_like(x),rtol=0,atol=0)
    torch.testing.assert_close(wrapped.posterior(x,0),MixtureScore(means,.5).posterior(x,0))


def test_cpu_training_determinism_and_prescribed_budget(tmp_path):
    config = TrainConfig(seed=3, batch_size=8, device="cpu", steps=20,
                         width=16, blocks=3, time_dim=64, log_every=5)
    points = torch.randn((4, 3), generator=torch.Generator().manual_seed(4))
    first = train_score_model(points, config, tmp_path/"a")
    second = train_score_model(points, config, tmp_path/"b")
    assert first["losses"] == second["losses"]
    assert first["optimizer_steps"] == 20
    assert TrainConfig().steps_for(2) == 20_000
    assert TrainConfig(batch_size=256).steps_for(50_000) == 39063
    for key, value in first["ema"].model.state_dict().items():
        torch.testing.assert_close(value, second["ema"].model.state_dict()[key], rtol=0, atol=0)


@pytest.mark.slow
@pytest.mark.parametrize("case", ["empirical_K2", "population_pool", "finite_K5000_biroli_regime"])
def test_score_convergence_against_exact_reference(case):
    """Three user-approved regimes; all absolute relative-error limits remain 0.10.

    K=2: empirical target at all five times. Population pool: 200,000 draws,
    population target at all five times. Static K=5000: population error <=.10
    above Eq.10's reference collapse time; below it the learned population error
    must be strictly smaller than the exact empirical-versus-population error.
    Every model uses the SAME explicit 20,000 optimizer steps, not steps_for(200000).
    """
    K = {"empirical_K2":2,"population_pool":200_000,"finite_K5000_biroli_regime":5000}[case]
    means, _, _, sample = gaussian_mixture(50, 0., 3., .5, seed=0)
    training, _ = sample(K)
    points = torch.tensor(training, dtype=torch.float32)
    config = TrainConfig(seed=0, device="cuda", batch_size=256, steps=20_000)
    destination = ROOT/"results"/"diffusion"/"baseline_check"/"exact_tests"/f"{case}_seed0"
    trained = train_score_model(points, config, destination, resume=True)
    model = trained["ema"].model.eval()
    device = next(model.parameters()).device
    population = MixtureScore(torch.tensor(means, device=device, dtype=torch.float32), .5)
    empirical = EmpiricalScore(points.to(device)) if K in (2,5000) else None
    target = empirical if K == 2 else population
    t_C = collapse_predictions(K,50,.5)["predicted_biroli_eq10"]
    gen = torch.Generator(device=device).manual_seed(101)
    if K == 2:
        clean = points.to(device)[torch.randint(K, (4096,), device=device, generator=gen)]
    else:
        probes, _ = sample(4096)
        clean = torch.tensor(probes, device=device, dtype=torch.float32)
    errors = []
    with torch.no_grad():
        for time in (.05, .1, .5, 1., 3.):
            noise = torch.randn(clean.shape, device=device, generator=gen)
            x = np.exp(-time)*clean+np.sqrt(-np.expm1(-2*time))*noise
            expected = target(x, time)
            prediction = model(x, time)
            error = float(torch.linalg.vector_norm(prediction-expected)/torch.linalg.vector_norm(expected))
            empirical_error = float("nan")
            finite_low_time = case=="finite_K5000_biroli_regime" and time<t_C
            if case=="finite_K5000_biroli_regime":
                empirical_error = float(torch.linalg.vector_norm(empirical(x,time)-expected)/torch.linalg.vector_norm(expected))
            passed = error < empirical_error if finite_low_time else error <= .1
            criterion = "mlp_pop < empirical_pop" if finite_low_time else "relative_l2 <= 0.10"
            errors.append({"seed":0,"probe_seed":101,"case":case,"K":K,"d":50,"sigma":.5,
                           "optimizer_steps":20_000,"t":time,"t_C_biroli_eq10":t_C,
                           "relative_l2":error,"empirical_vs_population_l2":empirical_error,
                           "limit":.1,"criterion":criterion,"pass":passed})
            print(f"seed=0 case={case} K={K} t={time:g} relative_L2={error:.8f} "
                  f"empirical_vs_population={empirical_error:.8f} criterion={criterion} pass={passed}",flush=True)
    import pandas as pd
    destination.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(errors).to_csv(destination/"score_convergence.csv", index=False)
    assert all(row["pass"] for row in errors), errors


def test_biroli_reference_boundary_separates_preregistered_times():
    """Eq.10 is an asymptotic reference scale, not a sharp finite-d identity."""
    expected = .5*np.log1p(.25/np.expm1(2*np.log(5000)/50))
    actual = collapse_predictions(5000,50,.5)["predicted_biroli_eq10"]
    assert actual == pytest.approx(expected,abs=1e-14)
    assert actual == pytest.approx(.23994411644047398,abs=1e-14)
    assert all(t<actual for t in (.05,.1))
    assert all(t>actual for t in (.5,1.,3.))
