"""Shared-subspace synthetic MLP control: isolate inter-class manifold sharing from
intra-class dimension, variance, separation, and architecture.

Geometry (d=50, d_sub=10, d_shared in {0, 5, 10}):
  - Class means sit at +/- (3/sqrt(2)) e_0, strictly orthogonal to both active subspaces.
  - Class +1 active coordinates: {1, ..., d_sub}.
  - Class -1 active coordinates: {1 + (d_sub - d_shared), ..., 2*d_sub - d_shared}.
  - Per-class covariance: sigma_par^2 on the d_sub active coordinates, sigma_perp^2 on
    the remaining (d - d_sub) coordinates (including e_0).
  - Exact invariances across d_shared: identical per-class trace, participation ratio,
    within-class pairwise distance distribution, mean separation ||m||, separation-axis
    variance sigma_perp^2, ScoreMLP architecture, and 20,000-step OU training recipe.

Outputs go exclusively under results/diffusion/diagnostics/shared_subspace_control/.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diffusion_memory.config import seed_everything
from diffusion_memory.metrics import (
    _first_K_crossing,
    labels_pham,
    labels_pham_pools,
    labels_provisional,
    nearest_neighbours,
)
from diffusion_memory.sde import reverse_sde, time_grid
from diffusion_memory.train import TrainConfig, _source_hashes, train_score_model

DELTA_M_SENSITIVITY_GRID: tuple[float, ...] = (0.05, 0.075, 0.1, 0.15, 0.2, 0.25)


@dataclass
class SharedSubspaceConfig:
    """Configuration for the shared-subspace synthetic ScoreMLP control."""

    seed: int = 0
    seeds: list[int] = field(default_factory=lambda: [0])
    d_shared_values: list[int] = field(default_factory=lambda: [0, 5, 10])
    K: list[int] = field(default_factory=lambda: [32, 64, 128, 256, 512, 1024, 2048])
    d: int = 50
    d_sub: int = 10
    R_sep: float = 3.0 / math.sqrt(2.0)
    sigma_par: float = 0.5
    sigma_perp: float = 0.05
    steps: int = 20_000
    batch_size: int = 256
    width: int = 512
    blocks: int = 3
    time_dim: int = 64
    lr: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    gradient_clip: float = 1.0
    ema_decay: float = 0.999
    t_min: float = 1e-3
    T: float = 10.0
    grid_N: int = 1000
    n_gen: int = 2000
    tau_M_rms: float = 0.1
    tau_dup_rms: float = 0.1
    density_reference_n: int = 10_000
    device: str = "cuda"
    output: str = "results/diffusion/diagnostics/shared_subspace_control/pilot"

    def __post_init__(self) -> None:
        if any(k <= 0 or k % 2 != 0 for k in self.K):
            raise ValueError("every K must be a positive even integer for balanced classes")
        if self.n_gen != 2000:
            raise ValueError("labels_pham_pools requires n_gen == 2000")
        for ds in self.d_shared_values:
            shared_subspace_geometry(
                d=self.d, d_sub=self.d_sub, d_shared=ds,
                R_sep=self.R_sep, sigma_par=self.sigma_par, sigma_perp=self.sigma_perp,
            )


def shared_subspace_geometry(
    *,
    d: int = 50,
    d_sub: int = 10,
    d_shared: int = 0,
    R_sep: float = 3.0 / math.sqrt(2.0),
    sigma_par: float = 0.5,
    sigma_perp: float = 0.05,
) -> dict:
    """Return exact means, active coordinate indices, and diagonal variances for both classes."""
    if d_sub < 1 or d_shared < 0 or d_shared > d_sub:
        raise ValueError(f"invalid d_sub={d_sub}, d_shared={d_shared}")
    union_rank = 2 * d_sub - d_shared
    if 1 + union_rank > d:
        raise ValueError(f"ambient d={d} too small for 1 + (2*d_sub - d_shared) = {1 + union_rank}")
    if R_sep <= 0 or sigma_par <= 0 or sigma_perp <= 0:
        raise ValueError("R_sep, sigma_par, and sigma_perp must be positive")

    active_pos = list(range(1, 1 + d_sub))
    neg_start = 1 + (d_sub - d_shared)
    active_neg = list(range(neg_start, neg_start + d_sub))
    off_pos = [i for i in range(d) if i not in active_pos]
    off_neg = [i for i in range(d) if i not in active_neg]

    means = np.zeros((2, d), dtype=np.float64)
    means[0, 0] = +R_sep  # class +1 (label 1)
    means[1, 0] = -R_sep  # class -1 (label 0)

    var_pos = np.full(d, sigma_perp**2, dtype=np.float64)
    var_pos[active_pos] = sigma_par**2
    var_neg = np.full(d, sigma_perp**2, dtype=np.float64)
    var_neg[active_neg] = sigma_par**2

    trace = float(var_pos.sum())
    pr = float(trace**2 / np.square(var_pos).sum())

    return {
        "d": d,
        "d_sub": d_sub,
        "d_shared": d_shared,
        "union_rank": union_rank,
        "R_sep": float(R_sep),
        "sigma_par": float(sigma_par),
        "sigma_perp": float(sigma_perp),
        "means": means,
        "active_pos": active_pos,
        "active_neg": active_neg,
        "off_pos": off_pos,
        "off_neg": off_neg,
        "var_pos": var_pos,
        "var_neg": var_neg,
        "per_class_trace": trace,
        "per_class_pr": pr,
    }


def sample_shared_subspace(
    *,
    n_total: int,
    d_shared: int,
    seed: int,
    d: int = 50,
    d_sub: int = 10,
    R_sep: float = 3.0 / math.sqrt(2.0),
    sigma_par: float = 0.5,
    sigma_perp: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, str]:
    """Draw a balanced alternating dataset using paired class-local RNG streams.

    Because the same RNG generates class-local (active, off-subspace) standard normal
    coordinates before placing them into active_pos/active_neg, class -1 is an exact
    coordinate permutation across d_shared values, eliminating Monte Carlo sample drift.
    """
    if n_total <= 0 or n_total % 2 != 0:
        raise ValueError("n_total must be a positive even integer")
    geom = shared_subspace_geometry(
        d=d, d_sub=d_sub, d_shared=d_shared, R_sep=R_sep, sigma_par=sigma_par, sigma_perp=sigma_perp
    )
    rng = np.random.default_rng(seed)
    n_per = n_total // 2
    n_off = d - d_sub

    pos = np.empty((n_per, d), dtype=np.float64)
    pos[:, geom["active_pos"]] = rng.normal(0.0, sigma_par, size=(n_per, d_sub))
    pos[:, geom["off_pos"]] = rng.normal(0.0, sigma_perp, size=(n_per, n_off))
    pos += geom["means"][0]

    neg = np.empty((n_per, d), dtype=np.float64)
    neg[:, geom["active_neg"]] = rng.normal(0.0, sigma_par, size=(n_per, d_sub))
    neg[:, geom["off_neg"]] = rng.normal(0.0, sigma_perp, size=(n_per, n_off))
    neg += geom["means"][1]

    points = np.empty((n_total, d), dtype=np.float32)
    labels = np.empty(n_total, dtype=np.int64)
    points[0::2] = pos.astype(np.float32)
    points[1::2] = neg.astype(np.float32)
    labels[0::2] = 1
    labels[1::2] = 0
    data_sha256 = hashlib.sha256(np.ascontiguousarray(points).tobytes()).hexdigest()
    return points, labels, data_sha256


def anisotropic_mixture_logpdf(x: np.ndarray, geom: dict) -> np.ndarray:
    """Exact log p(x) for the equal-weight diagonal anisotropic 2-Gaussian mixture."""
    arr = np.asarray(x, dtype=np.float64)
    d = geom["d"]
    c_const = -0.5 * d * math.log(2.0 * math.pi)
    lp_pos = (
        c_const
        - 0.5 * float(np.log(geom["var_pos"]).sum())
        - 0.5 * np.sum(((arr - geom["means"][0]) ** 2) / geom["var_pos"], axis=1)
    )
    lp_neg = (
        c_const
        - 0.5 * float(np.log(geom["var_neg"]).sum())
        - 0.5 * np.sum(((arr - geom["means"][1]) ** 2) / geom["var_neg"], axis=1)
    )
    m = np.maximum(lp_pos, lp_neg)
    return m + np.log(0.5 * (np.exp(lp_pos - m) + np.exp(lp_neg - m)))


def compute_subspace_variances(samples: np.ndarray, geom: dict) -> dict[str, float]:
    """Decompose generated within-class variance into active subspace, off-subspace, and e_0."""
    arr = np.asarray(samples, dtype=np.float64)
    pos_mask = arr[:, 0] > 0.0
    neg_mask = ~pos_mask

    active_vars, off_vars, sep_vars = [], [], []
    if int(pos_mask.sum()) >= 2:
        p = arr[pos_mask]
        active_vars.append(float(np.var(p[:, geom["active_pos"]], axis=0, ddof=1).mean()))
        off_vars.append(float(np.var(p[:, geom["off_pos"]], axis=0, ddof=1).mean()))
        sep_vars.append(float(np.var(p[:, 0], ddof=1)))
    if int(neg_mask.sum()) >= 2:
        n = arr[neg_mask]
        active_vars.append(float(np.var(n[:, geom["active_neg"]], axis=0, ddof=1).mean()))
        off_vars.append(float(np.var(n[:, geom["off_neg"]], axis=0, ddof=1).mean()))
        sep_vars.append(float(np.var(n[:, 0], ddof=1)))

    act = float(np.mean(active_vars)) if active_vars else float("nan")
    off = float(np.mean(off_vars)) if off_vars else float("nan")
    sep = float(np.mean(sep_vars)) if sep_vars else float("nan")
    return {
        "class_pos_fraction": float(pos_mask.mean()),
        "active_var_generated": act,
        "active_var_exact": geom["sigma_par"] ** 2,
        "active_var_ratio": act / (geom["sigma_par"] ** 2),
        "off_subspace_var_generated": off,
        "off_subspace_var_exact": geom["sigma_perp"] ** 2,
        "off_subspace_var_ratio": off / (geom["sigma_perp"] ** 2),
        "sep_axis_var_generated": sep,
    }


def _write_json(path: Path, value: dict) -> None:
    def clean(item):
        if isinstance(item, dict):
            return {str(k): clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [clean(v) for v in item]
        if isinstance(item, np.ndarray):
            return clean(item.tolist())
        if isinstance(item, np.generic):
            return clean(item.item())
        if isinstance(item, float) and not np.isfinite(item):
            return None
        return item

    path.write_text(json.dumps(clean(value), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def summarize_pilot_transitions(
    summary: pd.DataFrame, *, delta_m_grid: tuple[float, ...] = DELTA_M_SENSITIVITY_GRID
) -> pd.DataFrame:
    """Compute K* per d_shared under pham_full, provisional, and every sensitivity delta_m."""
    rows = []
    for ds, g in summary.groupby("d_shared", sort=True):
        by_k = g.groupby("K", sort=True).mean(numeric_only=True)
        ks = by_k.index.to_numpy(dtype=float)
        row: dict[str, object] = {
            "d_shared": int(ds),
            "n_seeds": int(g["seed"].nunique()),
            "K_star_pham_full": _first_K_crossing(ks, by_k["pham_full_memorized_fraction"].to_numpy()),
            "K_star_provisional": _first_K_crossing(ks, by_k["provisional_memorized_fraction"].to_numpy()),
        }
        if "pham_full_spurious_fraction" in by_k:
            row["spurious_peak_pham_full"] = float(by_k["pham_full_spurious_fraction"].max())
            row["K_spur_pham_full"] = int(ks[int(np.argmax(by_k["pham_full_spurious_fraction"].to_numpy()))])
        for dm in delta_m_grid:
            col = f"sens_dm_{dm:.3f}_memorized_fraction"
            if col in by_k:
                row[f"K_star_dm_{dm:.3f}"] = _first_K_crossing(ks, by_k[col].to_numpy())
        rows.append(row)
    return pd.DataFrame(rows)


def fresh_null_spurious_rates(
    *,
    d_shared: int,
    K_values: list[int],
    seed: int = 0,
    n_gen: int = 2000,
    d: int = 50,
    d_sub: int = 10,
    R_sep: float = 3.0 / math.sqrt(2.0),
    sigma_par: float = 0.5,
    sigma_perp: float = 0.05,
    delta_m_grid: tuple[float, ...] = DELTA_M_SENSITIVITY_GRID,
) -> list[dict]:
    """Evaluate Pham memorized and spurious null rates on fresh true draws from the subspace mixture."""
    pool_n = max(4096, max(K_values))
    train_pool, _, _ = sample_shared_subspace(
        n_total=pool_n, d_shared=d_shared, seed=seed,
        d=d, d_sub=d_sub, R_sep=R_sep, sigma_par=sigma_par, sigma_perp=sigma_perp,
    )
    fresh, _, _ = sample_shared_subspace(
        n_total=n_gen, d_shared=d_shared, seed=seed + 500_000,
        d=d, d_sub=d_sub, R_sep=R_sep, sigma_par=sigma_par, sigma_perp=sigma_perp,
    )
    dgen, _ = nearest_neighbours(fresh, fresh, k=1, exclude_self=True)
    dgen_rms = dgen[:, 0] / math.sqrt(d)

    rows = []
    for K in K_values:
        d1, _ = nearest_neighbours(fresh, train_pool[:K], k=1)
        d1_rms = d1[:, 0] / math.sqrt(d)
        row: dict[str, object] = {
            "seed": seed,
            "d_shared": d_shared,
            "K": int(K),
            "n_gen": int(n_gen),
            "null_d1_rms_q50": float(np.median(d1_rms)),
            "null_dgen_rms_q50": float(np.median(dgen_rms)),
        }
        for dm in delta_m_grid:
            mem = d1_rms <= dm
            spur = (dgen_rms <= dm) & (~mem)
            row[f"null_memorized_{dm:.3f}"] = float(mem.mean())
            row[f"null_spurious_{dm:.3f}"] = float(spur.mean())
        rows.append(row)
    return rows


def reuse_verified_run(
    src_dir: Path, dst_dir: Path, *, config_hash: str, data_sha256: str
) -> dict | None:
    """Copy a completed run from src_dir to dst_dir only if config_hash and data_sha256 match."""
    metrics_path = src_dir / "metrics.json"
    required = ("metrics.json", "model.pt", "samples.pt", "config.json")
    if not all((src_dir / name).exists() for name in required):
        return None
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    if metrics.get("config_hash") != config_hash or metrics.get("data_sha256") != data_sha256:
        return None
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in ("metrics.json", "model.pt", "samples.pt", "config.json", "train_log.csv"):
        src_file = src_dir / name
        if src_file.exists():
            shutil.copy2(src_file, dst_dir / name)
    return metrics


def _expected_train_config_hash(train_cfg: TrainConfig, *, K: int, d: int, data_sha256: str) -> str:
    """Match diffusion_memory.train.train_score_model's config_hash byte-for-byte."""
    steps = train_cfg.steps_for(K)
    identity = {
        "seed": train_cfg.seed,
        "config": asdict(train_cfg),
        "K": K,
        "d": d,
        "optimizer_steps": steps,
        "data_sha256": data_sha256,
        "source_sha256": _source_hashes(),
        "loss": "mean((sqrt(Delta)*score+z)^2), per coordinate; t log-uniform",
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def summarize_seeded_transitions(
    summary: pd.DataFrame, *, seed: int = 0, n_boot: int = 1000
) -> dict:
    """Compute per-d_shared K* (pooled, whole-seed 95% CI, seed mean +/- SEM) and log-slope beta."""
    from experiments.diffusion_analysis import kstar_slope_bootstrap

    d_shared_vals = sorted(int(x) for x in summary["d_shared"].unique())
    seeds = sorted(int(x) for x in summary["seed"].unique())
    grid = sorted(int(x) for x in summary["K"].unique())
    K_arr = np.asarray(grid, dtype=float)
    policies = (("pham_full", "pham_full_memorized_fraction"), ("provisional", "provisional_memorized_fraction"))

    by_ds: list[dict] = []
    slopes: dict[str, dict] = {}

    for pol_name, col in policies:
        curves = {}
        for ds in d_shared_vals:
            sub = summary[summary["d_shared"] == ds]
            tab = sub.pivot(index="seed", columns="K", values=col).loc[seeds, grid].to_numpy(dtype=float)
            curves[ds] = tab
        slopes[pol_name] = kstar_slope_bootstrap(
            curves, K_arr, {ds: float(ds) for ds in d_shared_vals}, seed=seed, n_boot=n_boot
        )

    rng = np.random.default_rng(seed)
    for ds in d_shared_vals:
        entry: dict[str, object] = {"d_shared": ds, "n_seeds": len(seeds)}
        for pol_name, col in policies:
            sub = summary[summary["d_shared"] == ds]
            tab = sub.pivot(index="seed", columns="K", values=col).loc[seeds, grid].to_numpy(dtype=float)
            per_seed = np.array([_first_K_crossing(K_arr, row) for row in tab], dtype=float)
            pooled = _first_K_crossing(K_arr, tab.mean(axis=0))
            if len(seeds) > 1:
                idx = rng.integers(0, len(seeds), (n_boot, len(seeds)))
                draws = np.array([_first_K_crossing(K_arr, tab[i].mean(axis=0)) for i in idx], dtype=float)
                ci95 = np.quantile(draws, [0.025, 0.975]).tolist() if np.isfinite(draws).all() else [float("nan")] * 2
                sem = float(np.std(per_seed, ddof=1) / math.sqrt(len(seeds)))
            else:
                ci95 = [float("nan"), float("nan")]
                sem = float("nan")
            entry[pol_name] = {
                "pooled": float(pooled),
                "ci95": ci95,
                "seed_mean": float(np.mean(per_seed)),
                "seed_sem": sem,
                "per_seed": per_seed.tolist(),
            }
        by_ds.append(entry)

    return {"seed": seed, "n_boot": n_boot, "n_seeds": len(seeds), "by_d_shared": by_ds, "beta_vs_d_shared": slopes}


def _evaluate_run(
    model: torch.nn.Module,
    train_points: np.ndarray,
    geom: dict,
    cfg: SharedSubspaceConfig,
    *,
    seed: int,
    d_shared: int,
    density_q01: float,
    output_dir: Path,
    train_result: dict,
    data_sha256: str,
) -> dict:
    """Generate samples via reverse OU SDE, label under all policies, and record variance & loss."""
    model.eval()
    device = next(model.parameters()).device
    d, K = cfg.d, len(train_points)
    grid = time_grid(cfg.t_min, cfg.T, cfg.grid_N)
    gen = torch.Generator(device=device).manual_seed(seed + 1_000_003)

    t0 = time.perf_counter()
    with torch.no_grad():
        x = torch.randn((cfg.n_gen, d), device=device, generator=gen)
        samples_t, _ = reverse_sde(model, x, grid, gen)
    samples = samples_t.cpu().numpy().astype(np.float32)
    eval_seconds = time.perf_counter() - t0

    tau_M = cfg.tau_M_rms * math.sqrt(d)
    tau_dup = cfg.tau_dup_rms * math.sqrt(d)
    primary = labels_pham_pools(samples, train_points, tau_M, tau_dup)
    log_density = anisotropic_mixture_logpdf(samples, geom)
    secondary = labels_provisional(samples, train_points, log_density=log_density, q01=density_q01)
    distances, nearest = nearest_neighbours(samples, train_points, k=2)
    gen_distances, _ = nearest_neighbours(samples, samples, k=1, exclude_self=True)

    torch.save(
        {
            "seed": seed,
            "d_shared": d_shared,
            "K": K,
            "samples": torch.from_numpy(samples),
            "labels_pham_full": primary["pham_full_labels"].tolist(),
            "labels_provisional": secondary.tolist(),
            "d1": distances[:, 0],
            "d2": distances[:, 1],
            "d_gen": gen_distances[:, 0],
            "nearest_index": nearest[:, 0],
            "log_density": log_density,
        },
        output_dir / "samples.pt",
    )

    d1_rms = distances[:, 0] / math.sqrt(d)
    q_vals = np.quantile(d1_rms, [0.05, 0.25, 0.50, 0.75, 0.95])
    losses = np.asarray(train_result["losses"], dtype=np.float64)
    tail_n = min(1000, len(losses))
    mid_lo = min(15_000, max(0, len(losses) - tail_n))
    mid_hi = min(16_000, len(losses))

    metrics: dict[str, object] = {
        "seed": seed,
        "d_shared": d_shared,
        "union_rank": geom["union_rank"],
        "per_class_pr": geom["per_class_pr"],
        "K": K,
        "config_hash": train_result["config_hash"],
        "data_sha256": data_sha256,
        "optimizer_steps": train_result["optimizer_steps"],
        "training_seconds": float(train_result["elapsed_seconds"]),
        "evaluation_seconds": float(eval_seconds),
        "final_dsm_loss": float(losses[-1]),
        "final_1000_mean_dsm_loss": float(losses[-tail_n:].mean()),
        "mid_15k_16k_mean_dsm_loss": float(losses[mid_lo:mid_hi].mean()) if mid_hi > mid_lo else float(losses[-1]),
        "tau_M": float(tau_M),
        "tau_dup": float(tau_dup),
        "density_q01": float(density_q01),
        "n_gen": cfg.n_gen,
        "d1_rms_q05": float(q_vals[0]),
        "d1_rms_q25": float(q_vals[1]),
        "d1_rms_q50": float(q_vals[2]),
        "d1_rms_q75": float(q_vals[3]),
        "d1_rms_q95": float(q_vals[4]),
        **{k: v for k, v in primary.items() if not k.endswith("_labels")},
        **compute_subspace_variances(samples, geom),
    }

    for label in ("memorized", "spurious", "generalized"):
        cnt = int(np.count_nonzero(secondary == label))
        metrics[f"provisional_{label}_count"] = cnt
        metrics[f"provisional_{label}_fraction"] = cnt / cfg.n_gen

    for dm in DELTA_M_SENSITIVITY_GRID:
        tau = dm * math.sqrt(d)
        lbls = labels_pham(samples, train_points, tau, tau)
        for label in ("memorized", "spurious", "generalized"):
            metrics[f"sens_dm_{dm:.3f}_{label}_fraction"] = float(np.mean(lbls == label))

    _write_json(output_dir / "metrics.json", metrics)
    return metrics


def run_experiment(cfg: SharedSubspaceConfig, *, reuse_from: str | Path | None = None) -> dict:
    """Run all (d_shared, seed, K) models in cfg, resuming or reusing verified runs cleanly."""
    seed_everything(cfg.seed)
    out_root = Path(cfg.output)
    if not out_root.is_absolute():
        out_root = ROOT / out_root
    out_root.mkdir(parents=True, exist_ok=True)
    reuse_root: Path | None = None
    if reuse_from is not None:
        reuse_root = Path(reuse_from)
        if not reuse_root.is_absolute():
            reuse_root = ROOT / reuse_root
    _write_json(out_root / "experiment_config.json", asdict(cfg))

    pool_n = max(4096, max(cfg.K))
    rows = []
    null_rows = []
    t_all = time.perf_counter()

    for d_shared in cfg.d_shared_values:
        geom = shared_subspace_geometry(
            d=cfg.d, d_sub=cfg.d_sub, d_shared=d_shared,
            R_sep=cfg.R_sep, sigma_par=cfg.sigma_par, sigma_perp=cfg.sigma_perp,
        )
        null_rows.extend(
            fresh_null_spurious_rates(
                d_shared=d_shared, K_values=cfg.K, seed=cfg.seed, n_gen=cfg.n_gen,
                d=cfg.d, d_sub=cfg.d_sub, R_sep=cfg.R_sep,
                sigma_par=cfg.sigma_par, sigma_perp=cfg.sigma_perp,
            )
        )
        # Population density q01 on a dedicated seeded reference draw.
        ref_pts, _, _ = sample_shared_subspace(
            n_total=cfg.density_reference_n, d_shared=d_shared, seed=cfg.seed + 90_000,
            d=cfg.d, d_sub=cfg.d_sub, R_sep=cfg.R_sep, sigma_par=cfg.sigma_par, sigma_perp=cfg.sigma_perp,
        )
        density_q01 = float(np.quantile(anisotropic_mixture_logpdf(ref_pts, geom), 0.01))

        for seed in cfg.seeds:
            pool_pts, _, _ = sample_shared_subspace(
                n_total=pool_n, d_shared=d_shared, seed=seed,
                d=cfg.d, d_sub=cfg.d_sub, R_sep=cfg.R_sep, sigma_par=cfg.sigma_par, sigma_perp=cfg.sigma_perp,
            )
            for K in cfg.K:
                run_name = f"dshared{d_shared}_seed{seed}_K{K}"
                run_dir = out_root / run_name
                train_pts = np.ascontiguousarray(pool_pts[:K], dtype=np.float32)
                data_sha256 = hashlib.sha256(train_pts.tobytes()).hexdigest()
                train_cfg = TrainConfig(
                    seed=seed,
                    device=cfg.device,
                    batch_size=cfg.batch_size,
                    width=cfg.width,
                    blocks=cfg.blocks,
                    time_dim=cfg.time_dim,
                    lr=cfg.lr,
                    min_lr=cfg.min_lr,
                    weight_decay=cfg.weight_decay,
                    gradient_clip=cfg.gradient_clip,
                    ema_decay=cfg.ema_decay,
                    t_min=cfg.t_min,
                    T=cfg.T,
                    steps=cfg.steps,
                )
                expected_hash = _expected_train_config_hash(train_cfg, K=K, d=cfg.d, data_sha256=data_sha256)
                metrics_path = run_dir / "metrics.json"
                if not metrics_path.exists() and reuse_root is not None:
                    reused = reuse_verified_run(
                        reuse_root / run_name, run_dir,
                        config_hash=expected_hash, data_sha256=data_sha256,
                    )
                    if reused is not None:
                        print(f"REUSE d_shared={d_shared:2d} seed={seed} K={K:4d} from {reuse_root.name} (hash verified)", flush=True)
                        rows.append(reused)
                        continue
                train_result = train_score_model(train_pts, train_cfg, output_dir=run_dir, resume=True)
                if metrics_path.exists():
                    existing = json.loads(metrics_path.read_text(encoding="utf-8"))
                    if (
                        existing.get("config_hash") == train_result["config_hash"]
                        and existing.get("data_sha256") == data_sha256
                    ):
                        print(f"SKIP EVAL d_shared={d_shared} seed={seed} K={K} (verified)", flush=True)
                        rows.append(existing)
                        continue
                row = _evaluate_run(
                    train_result["ema"].model,
                    train_pts,
                    geom,
                    cfg,
                    seed=seed,
                    d_shared=d_shared,
                    density_q01=density_q01,
                    output_dir=run_dir,
                    train_result=train_result,
                    data_sha256=data_sha256,
                )
                print(
                    f"DONE d_shared={d_shared:2d} seed={seed} K={K:4d} | "
                    f"mem_pham={row['pham_full_memorized_fraction']:.3f} "
                    f"mem_prov={row['provisional_memorized_fraction']:.3f} "
                    f"act_var_ratio={row['active_var_ratio']:.3f} "
                    f"dsm1k={row['final_1000_mean_dsm_loss']:.5f}",
                    flush=True,
                )
                rows.append(row)

    summary_df = pd.DataFrame(rows).sort_values(["d_shared", "seed", "K"]).reset_index(drop=True)
    summary_df.to_csv(out_root / "summary.csv", index=False)
    transitions_df = summarize_pilot_transitions(summary_df)
    transitions_df.to_csv(out_root / "transitions.csv", index=False)
    null_df = pd.DataFrame(null_rows).sort_values(["d_shared", "K"]).reset_index(drop=True)
    null_df.to_csv(out_root / "null_rates.csv", index=False)
    seeded_summary = summarize_seeded_transitions(summary_df, seed=cfg.seed, n_boot=1000)

    report = {
        "seed": cfg.seed,
        "n_runs": len(rows),
        "elapsed_seconds": time.perf_counter() - t_all,
        "output": str(out_root),
        "transitions": json.loads(transitions_df.to_json(orient="records")),
        "seeded_transitions": seeded_summary,
    }
    _write_json(out_root / "report.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="Master seed for reference draws and report.")
    parser.add_argument("--pilot", action="store_true", help="Run 1-seed pilot (21 runs -> pilot/).")
    parser.add_argument("--full", action="store_true", help="Run 3-seed grid (63 runs -> grid/).")
    parser.add_argument("--dry-run", action="store_true", help="Print plan and GPU check without running.")
    parser.add_argument("--reuse-pilot", action="store_true", help="Reuse hash-verified seed-0 runs from pilot/ when running --full.")
    parser.add_argument("--device", default="cuda", help="Torch device (default: cuda).")
    args = parser.parse_args()

    if args.full and args.pilot:
        raise ValueError("choose at most one of --pilot and --full")

    is_full = bool(args.full)
    reuse_from = "results/diffusion/diagnostics/shared_subspace_control/pilot" if (is_full and args.reuse_pilot) else None
    cfg = SharedSubspaceConfig(
        seed=args.seed,
        seeds=[0, 1, 2] if is_full else [args.seed],
        d_shared_values=[0, 5, 10],
        K=[32, 64, 128, 256, 512, 1024, 2048],
        device=args.device,
        output=(
            "results/diffusion/diagnostics/shared_subspace_control/grid"
            if is_full
            else "results/diffusion/diagnostics/shared_subspace_control/pilot"
        ),
    )

    n_runs = len(cfg.seeds) * len(cfg.d_shared_values) * len(cfg.K)
    if args.dry_run:
        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        print("DRY RUN — Shared-Subspace ScoreMLP Control (no files written, no training started)")
        print(f"  Mode:            {'full (3 seeds)' if is_full else 'pilot (1 seed)'}")
        print(f"  Device:          {cfg.device} (CUDA available={torch.cuda.is_available()}, GPU={gpu_name})")
        print(f"  Output dir:      {cfg.output}")
        print(f"  d_shared grid:   {cfg.d_shared_values} (union ranks: {[2*cfg.d_sub - ds for ds in cfg.d_shared_values]})")
        print(f"  K grid:          {cfg.K}")
        print(f"  Seeds:           {cfg.seeds}")
        print(f"  Total runs:      {n_runs} (~{1.75 * n_runs:.0f} min estimated on RTX 3060)")
        g0 = shared_subspace_geometry(d=cfg.d, d_sub=cfg.d_sub, d_shared=0,
                                      R_sep=cfg.R_sep, sigma_par=cfg.sigma_par, sigma_perp=cfg.sigma_perp)
        print(f"  Invariants:      ||m||={cfg.R_sep:.4f}, per_class_trace={g0['per_class_trace']:.4f}, "
              f"per_class_PR={g0['per_class_pr']:.4f}, steps={cfg.steps}")
        return

    report = run_experiment(cfg, reuse_from=reuse_from)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
