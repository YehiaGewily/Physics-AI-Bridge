"""Validated, seeded YAML configuration for the exact-score speciation check study."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import random

import numpy as np
import torch
import yaml


@dataclass
class Gate1Config:
    """Speciation check parameters; Part A uses the exact one-dimensional class projection."""

    seed: int = 0
    seeds: list[int] = field(default_factory=lambda: [0, 1, 2])
    d: int = 100
    R: float = 3.0
    sigma: float = 0.5
    correlations: list[float] = field(default_factory=lambda: [0., .5, .8, .9, .95])
    t_min: float = 1e-5
    T: float = 10.
    grid_N: int = 2000
    n_base: int = 20_000
    batch_size: int = 20_000
    n_clone_times: int = 55
    n_bootstrap: int = 1000
    part_b_K: list[int] = field(default_factory=lambda: [16, 64, 256, 1024])
    part_b_n_base: int = 1000
    part_b_sigma: float = 1.
    part_b_R: float = 10.
    part_b_clone_times: int = 65
    output: str = "results/diffusion/speciation_check"
    device: str = "cpu"

    def __post_init__(self) -> None:
        if self.sigma <= 0 or self.R <= 0 or not 0 < self.t_min < self.T:
            raise ValueError("positive sigma/R and 0 < t_min < T are required")
        if self.seed < 0 or not self.seeds or any(s < 0 for s in self.seeds):
            raise ValueError("nonnegative seeds are required")
        if len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be unique")
        if any(not -1 < c < 1 for c in self.correlations):
            raise ValueError("correlations must lie strictly between -1 and 1")
        for name in ("d", "grid_N", "n_base", "batch_size", "n_clone_times", "n_bootstrap",
                     "part_b_n_base", "part_b_clone_times"):
            if not isinstance(getattr(self, name), int) or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.d < 2 or self.part_b_sigma <= 0 or any(k < 2 for k in self.part_b_K):
            raise ValueError("d >= 2, positive Part B sigma, and K >= 2 are required")

    def to_dict(self) -> dict:
        """Return serializable parameters for provenance."""
        return asdict(self)


def load_config(path: str | Path, overrides: dict | None = None) -> Gate1Config:
    """Load a YAML mapping and apply explicit command-line overrides."""
    values = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(values, dict):
        raise ValueError("configuration must be a mapping")
    return Gate1Config(**(values | (overrides or {})))


def seed_everything(seed: int) -> None:
    """Seed Python, legacy NumPy, torch and all CUDA devices."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

