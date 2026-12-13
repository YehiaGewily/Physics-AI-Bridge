"""Finite-separation Gaussian quadratures and stochastic reverse-SDE clones."""
from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import expit, ndtr

from diffusion_memory.metrics import agreement_curve
from diffusion_memory.scores import MixtureScore
from diffusion_memory.sde import reverse_sde, time_grid


@lru_cache(maxsize=2048)
def _latent_f(u: float) -> float:
    def integrand(z):
        p = expit(2*(u*u+u*z))
        return (p*p+(1-p)**2)*np.exp(-z*z/2)/np.sqrt(2*np.pi)
    # Adaptive 1D integration avoids unresolved sharp transitions at small t.
    return float(quad(integrand, -12, 12, epsabs=2e-12, epsrel=2e-12)[0])


def speciation_curve_Quadrature_2GMM(t: float, m_norm: float, sigma: float = 1.) -> float:
    """Exact soft latent-posterior agreement f(b*exp(-t)/sqrt(v_t))."""
    if t < 0 or m_norm < 0 or sigma <= 0:
        raise ValueError("require t,b >= 0 and sigma > 0")
    decay = np.exp(-t)
    variance = sigma*sigma*decay**2-np.expm1(-2*t)
    return _latent_f(float(m_norm*decay/np.sqrt(variance)))


def speciation_curve_sign_quadrature_2GMM(t: float, m_norm: float,
                                          sigma: float = 1.) -> float:
    """Exact agreement of endpoint half-space labels, integrating p(x_0|x_t).

    Reflection symmetry reduces the equal mixture to expectation over its plus
    component. At t=0 both endpoints are the same point, so agreement is one.
    """
    if t < 0 or m_norm < 0 or sigma <= 0:
        raise ValueError("require t,b >= 0 and sigma > 0")
    if t == 0:
        return 1.
    decay, diffusion = np.exp(-t), -np.expm1(-2*t)
    variance = sigma*sigma*decay**2+diffusion
    post_sigma = sigma*np.sqrt(diffusion/variance)
    u = m_norm*decay/np.sqrt(variance)

    def integrand(z):
        y = decay*m_norm+np.sqrt(variance)*z
        p = expit(2*(u*u+u*z))
        post_plus = (m_norm*diffusion+sigma*sigma*decay*y)/variance
        post_minus = (-m_norm*diffusion+sigma*sigma*decay*y)/variance
        q = p*ndtr(post_plus/post_sigma)+(1-p)*ndtr(post_minus/post_sigma)
        return (q*q+(1-q)**2)*np.exp(-z*z/2)/np.sqrt(2*np.pi)

    return float(quad(integrand, -12, 12, epsabs=2e-11, epsrel=2e-11,
                      points=[float(np.clip(-u, -11.9, 11.9))], limit=200)[0])


@lru_cache(maxsize=16)
def latent_root(level: float) -> float:
    """Solve f(u)=level independently of any simulation."""
    if not .5 < level < 1:
        raise ValueError("level must lie strictly between .5 and 1")
    return float(brentq(lambda u: _latent_f(u)-level, 1e-8, 20., xtol=1e-13))


def exact_crossing(m_norm: float, sigma: float, level: float = .75, *,
                    kind: str = "latent") -> float:
    """Return the nonnegative exact crossing, or NaN when the curve never reaches level."""
    if m_norm < 0 or sigma <= 0 or not .5 < level < 1:
        raise ValueError("invalid mixture or crossing level")
    if kind == "latent":
        argument = m_norm*m_norm/latent_root(level)**2+1-sigma*sigma
        return .5*float(np.log(argument)) if argument >= 1 else float("nan")
    if kind != "sign":
        raise ValueError("kind must be latent or sign")
    return float(brentq(lambda t: speciation_curve_sign_quadrature_2GMM(t, m_norm, sigma)-level,
                        0., max(10., np.log1p(m_norm)+5), xtol=1e-12))


def exact_phi(t: float, a: float) -> float:
    """Legacy sigma=1 soft-agreement alias, with a denoting half-separation."""
    return speciation_curve_Quadrature_2GMM(t, a, 1.)


def exact_t_half(a: float, level: float = .75) -> float:
    """Legacy sigma=1 exact crossing; nonexistent positive-time roots are NaN."""
    return exact_crossing(a, 1., level)


@torch.no_grad()
def speciation_curve_cloning(score_fn: Callable, d: int, n_base: int,
                             clone_times: Sequence[float], label_fn: Callable,
                             train_points: torch.Tensor | None = None, *,
                             grid_N: int = 1000, gen: torch.Generator,
                             batch_size: int = 1024, t_min: float = 1e-3, T: float = 10.,
                             device: str | torch.device = "cpu",
                             dtype: torch.dtype = torch.float64) -> pd.DataFrame:
    """Run stochastic bases and independent clones, retaining both agreement observables.

    Each pair uses the same stored base state and fresh nonoverlapping noise
    draws for its two continuations. Actual times are snapped once to the grid.
    Base IDs persist across times for the trajectory bootstrap.
    """
    if n_base < 1 or batch_size < 1 or d < 1:
        raise ValueError("d, n_base, batch_size must be positive")
    grid = time_grid(t_min, T, grid_N)
    requests = [float(t) for t in clone_times]
    frames = []
    for start in range(0, n_base, batch_size):
        n = min(batch_size, n_base-start)
        initial = torch.randn((n, d), dtype=dtype, device=device, generator=gen)
        _, stored = reverse_sde(score_fn, initial, grid, gen, store_at=requests)
        for t, state in sorted(stored.items()):
            index = int(torch.argmin(torch.abs(grid-t)))
            # Batch the two independent clone populations in one SDE integration.
            endpoints, _ = reverse_sde(score_fn, torch.cat([state, state]), grid[index:], gen)
            first, second = endpoints[:n], endpoints[n:]
            label1, label2 = label_fn(first), label_fn(second)
            same = label1 == label2
            soft = torch.full((n,), torch.nan, dtype=dtype, device=device)
            if isinstance(score_fn, MixtureScore) and len(score_fn.means) == 2:
                p1, p2 = score_fn.posterior(first, 0.), score_fn.posterior(second, 0.)
                soft = (p1*p2).sum(-1)
            same_nn = torch.full((n,), torch.nan, dtype=dtype, device=device)
            if train_points is not None:
                points = train_points.to(device=device, dtype=dtype)
                nn1 = torch.cdist(first, points).argmin(1)
                nn2 = torch.cdist(second, points).argmin(1)
                same_nn = (nn1 == nn2).to(dtype)
            frames.append(pd.DataFrame({
                "base_id": np.arange(start, start+n), "t_clone": t,
                "same_class": same.cpu().numpy(), "phi_sign": same.double().cpu().numpy(),
                "phi_latent": soft.cpu().numpy(),
                "clone_dist": ((first-second).square().mean(-1).sqrt()).cpu().numpy(),
                "same_nn": same_nn.cpu().numpy(), "label_1": label1.cpu().numpy(),
                "label_2": label2.cpu().numpy(),
            }))
    return pd.concat(frames, ignore_index=True)


def run_clones(*args, **kwargs) -> pd.DataFrame:
    """Alias for the original Prompt 4.2 entry point."""
    return speciation_curve_cloning(*args, **kwargs)
