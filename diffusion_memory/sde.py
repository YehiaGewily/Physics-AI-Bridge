"""Continuous OU forward process and stochastic Euler reverse SDE."""
from __future__ import annotations

from collections.abc import Callable, Sequence

import torch


def delta(t: float | torch.Tensor) -> torch.Tensor:
    """Return 1-exp(-2t), using expm1 to retain accuracy near zero."""
    return -torch.expm1(-2*torch.as_tensor(t, dtype=torch.float64) if not torch.is_tensor(t) else -2*t)


def _time(t: float | torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    value = torch.as_tensor(t, dtype=x.dtype, device=x.device)
    if value.ndim == 1:
        value = value[:, None]
    return value


def forward_sample(x0: torch.Tensor, t: float | torch.Tensor,
                   gen: torch.Generator) -> torch.Tensor:
    """Draw x_t=e^-t x_0+sqrt(1-e^-2t)z using only the supplied generator."""
    time = _time(t, x0)
    if torch.any(time < 0):
        raise ValueError("forward time must be nonnegative")
    z = torch.randn(x0.shape, dtype=x0.dtype, device=x0.device, generator=gen)
    return torch.exp(-time)*x0 + torch.sqrt(delta(time))*z


def time_grid(t_min: float, T: float, N: int) -> torch.Tensor:
    """Return N+1 strictly descending geometric OU times, including both endpoints."""
    if not 0 < t_min < T or not isinstance(N, int) or N < 1:
        raise ValueError("require 0 < t_min < T and integer N >= 1")
    grid = torch.exp(torch.linspace(torch.log(torch.tensor(T, dtype=torch.float64)),
                                    torch.log(torch.tensor(t_min, dtype=torch.float64)),
                                    N+1, dtype=torch.float64))
    grid[0], grid[-1] = T, t_min
    return grid


@torch.no_grad()
def reverse_sde(score_fn: Callable, x_T: torch.Tensor, grid: torch.Tensor,
                gen: torch.Generator, store_at: Sequence[float] | None = None
                ) -> tuple[torch.Tensor, dict[float, torch.Tensor]]:
    """Integrate dx_back=(x+2 score)h+sqrt(2h)z, then apply Tweedie's denoiser.

    Stored states are pre-denoising SDE states, keyed by their actual snapped
    grid times. Requests outside the supplied integration interval are rejected.
    A one-element grid applies only the terminal Tweedie map.
    """
    values = torch.as_tensor(grid, dtype=torch.float64, device="cpu")
    if values.ndim != 1 or not len(values) or values[-1] <= 0:
        raise ValueError("grid must be a positive one-dimensional sequence")
    if not torch.all(values[:-1] > values[1:]):
        raise ValueError("grid must be strictly decreasing")
    requested = list(store_at or [])
    if any(t < float(values[-1]) or t > float(values[0]) for t in requested):
        raise ValueError("store times must be within the integration grid")
    indices = {int(torch.argmin(torch.abs(values-t))) for t in requested}
    x = x_T.clone()
    stored: dict[float, torch.Tensor] = {}
    # Scalar host times avoid CUDA synchronization inside every score evaluation.
    times = values.tolist()
    for i, t in enumerate(times[:-1]):
        if i in indices:
            stored[t] = x.clone()
        h = t-times[i+1]
        noise = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=gen)
        x = x + h*(x+2*score_fn(x, t)) + (2*h)**.5*noise
    if len(times)-1 in indices:
        stored[times[-1]] = x.clone()
    t = torch.as_tensor(times[-1], dtype=x.dtype, device=x.device)
    final = torch.exp(t)*(x+delta(t)*score_fn(x, t))
    return final, stored

