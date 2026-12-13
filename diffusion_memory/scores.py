"""Log-space exact scores for Gaussian mixtures and empirical training measures."""
from __future__ import annotations

import math

import torch


class MixtureScore:
    """Equal-weight isotropic mixture score under the continuous OU process."""

    def __init__(self, means: torch.Tensor, sigma: float = 1.) -> None:
        self.means = torch.as_tensor(means)
        if not self.means.is_floating_point():
            self.means = self.means.to(torch.float64)
        if self.means.ndim != 2 or len(self.means) < 1 or not torch.isfinite(self.means).all():
            raise ValueError("means must be a nonempty finite (classes, d) matrix")
        if not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("sigma must be positive and finite")
        self.sigma = float(sigma)
        self._centre = self.means.mean(0)
        self._half = (self.means[0]-self.means[1])/2 if len(self.means)==2 else None

    def _terms(self, x: torch.Tensor, t: float | torch.Tensor):
        time = torch.as_tensor(t, dtype=x.dtype, device=x.device)
        if time.ndim == 1:
            time = time[:, None]
        decay = torch.exp(-time)
        variance = self.sigma**2*decay**2-torch.expm1(-2*time)
        means = self.means.to(dtype=x.dtype, device=x.device)
        logits = (decay*(x @ means.T)-.5*decay**2*means.square().sum(-1))/variance
        return means, decay, variance, logits

    def __call__(self, x: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
        """Evaluate the score without exponentiating unnormalized densities."""
        # Equivalent closed form for the common scalar-time two-component case.
        # It avoids a tiny GPU softmax and repeatedly launching scalar exp kernels.
        if isinstance(t, (float, int)) and len(self.means) <= 2:
            decay = math.exp(-t)
            variance = self.sigma**2*decay**2-math.expm1(-2*t)
            centre = self._centre.to(dtype=x.dtype, device=x.device)
            if self._half is None:
                return (decay*centre-x)/variance
            half = self._half.to(dtype=x.dtype, device=x.device)
            field = ((x-decay*centre)*half).sum(-1, keepdim=True)*decay/variance
            return (decay*(centre+torch.tanh(field)*half)-x)/variance
        means, decay, variance, logits = self._terms(x, t)
        return (decay*(torch.softmax(logits, dim=-1) @ means)-x)/variance

    def posterior(self, x: torch.Tensor, t: float = 0.) -> torch.Tensor:
        """Return latent-component posterior probabilities, including at time zero."""
        return torch.softmax(self._terms(x, t)[3], dim=-1)

    def mixture_logpdf_t(self, x: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
        """Normalized noised mixture log-density, differentiable in x."""
        _, _, variance, logits = self._terms(x, t)
        return (torch.logsumexp(logits, dim=-1)-math.log(len(self.means))
                -.5*x.square().sum(-1)/variance.squeeze(-1)
                -.5*x.shape[-1]*torch.log(2*math.pi*variance).squeeze(-1))


def mixture_logpdf_t(x: torch.Tensor, t: float, means: torch.Tensor,
                     sigma: float = 1.) -> torch.Tensor:
    """Functional form of the normalized OU mixture density."""
    return MixtureScore(means, sigma).mixture_logpdf_t(x, t)


class EmpiricalScore:
    """Exact OU score of K equally weighted atoms, with bounded query batches."""

    def __init__(self, points: torch.Tensor, query_batch_size: int = 2048) -> None:
        self.points = torch.as_tensor(points)
        if not self.points.is_floating_point():
            self.points = self.points.to(torch.float64)
        if self.points.ndim != 2 or not len(self.points) or not torch.isfinite(self.points).all():
            raise ValueError("points must be a finite nonempty (K,d) matrix")
        if query_batch_size < 1:
            raise ValueError("query_batch_size must be positive")
        self.query_batch_size = query_batch_size

    def __call__(self, x: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
        """Evaluate the empirical score with stable softmax of pairwise log weights."""
        time = torch.as_tensor(t, dtype=x.dtype, device=x.device)
        if time.numel() != 1 or time <= 0:
            raise ValueError("empirical score requires one positive time")
        decay, variance = torch.exp(-time), -torch.expm1(-2*time)
        points = self.points.to(dtype=x.dtype, device=x.device)
        norms = points.square().sum(-1)
        result = []
        for batch in x.split(self.query_batch_size):
            # The common -||x||^2 term cancels from softmax.
            logits = (decay*(batch @ points.T)-.5*decay**2*norms)/variance
            result.append((decay*(torch.softmax(logits, -1) @ points)-batch)/variance)
        return torch.cat(result)
