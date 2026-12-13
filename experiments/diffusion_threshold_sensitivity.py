"""Mixtures: sensitivity of the Pham labels to delta_m / delta_s, plus a sample-variance diagnostic.

Read-only with respect to every training and evaluation output. The script reuses the 96
saved ``samples.pt`` pools listed in ``results/diffusion/gaussian_mixture/run_manifest.json``, regenerates
each training set from its seed, verifies its SHA-256, and checks that relabelling at the
stored thresholds reproduces the stored labels and the stored K* before sweeping anything.

Questions answered (05_step4_main_study.md section 0.7 asks for threshold sensitivity checks):
1. Does a spurious band (seed-mean spurious fraction > 0.1 for some K) appear at any
   threshold pair on the grid, and how often would a perfect generator (fresh true samples)
   be labelled spurious or memorized at that threshold?
2. Within-class variance per coordinate of the generated samples, by label, against the
   exact value sigma^2 and the training set; optional controls (``--controls``, CUDA) sample
   the exact mixture score and the saved 200,000-draw / K=5000 / K=2048 models.

Outputs: results/diffusion/diagnostics/gaussian_mixture_threshold_sensitivity/.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from diffusion_memory.paths import resolve_result_path
from diffusion_memory.config import seed_everything  # noqa: E402
from diffusion_memory.metrics import _first_K_crossing, nearest_neighbours  # noqa: E402
from experiments.diffusion_baseline_check import _write_json, baseline_data  # noqa: E402
from experiments.diffusion_sweep import load_armA_config  # noqa: E402

LABELS = ("memorized", "spurious", "generalized")
DELTA_M_RMS = (0.05, 0.10, 0.15, 0.20, 0.25)
DELTA_S_RMS = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50)
BAND_LEVEL = 0.1          # 05_step4 section 0.7: spurious band = K with spurious fraction > 0.1
H3_MIN_TRAJECTORIES = 30  # 05_step4 section 0.6 step 8
OUTPUT = ROOT / "results/diffusion/diagnostics/gaussian_mixture_threshold_sensitivity"

# Reference palette from the dataviz skill (references/palette.md). The first four categorical
# slots pass its validate_palette.js on the light surface (contrast WARN -> legends + CSV tables).
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")
ORDINAL_BLUE = ("#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281", "#0d366b")
INK, INK_2, MUTED, GRID, AXIS, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"


# --------------------------------------------------------------------------- pure functions
def pool_distances(generated: np.ndarray, training: np.ndarray, prefix: int) -> dict[str, np.ndarray]:
    """Nearest-training distance (all samples) and nearest-other-generated distance in the full
    pool and in its first ``prefix`` samples, using the same exact search as labels_pham."""
    generated = np.asarray(generated, dtype=np.float64)
    if not 2 <= prefix <= len(generated):
        raise ValueError("prefix must hold at least two samples and fit inside the pool")
    d_train, _ = nearest_neighbours(generated, training, k=1)
    d_full, _ = nearest_neighbours(generated, generated, k=1, exclude_self=True)
    head = generated[:prefix]
    d_prefix, _ = nearest_neighbours(head, head, k=1, exclude_self=True)
    return {"d_train": d_train[:, 0], "d_gen_full": d_full[:, 0], "d_gen_prefix": d_prefix[:, 0]}


def labels_from_distances(d_train: np.ndarray, d_gen: np.ndarray, tau_M: float, tau_dup: float) -> np.ndarray:
    """Pham Eqs. 9-11 from precomputed L2 distances: inclusive thresholds, memorized first."""
    if tau_M < 0 or tau_dup < 0 or not np.isfinite([tau_M, tau_dup]).all():
        raise ValueError("thresholds must be finite nonnegative L2 distances")
    memorized = np.asarray(d_train) <= tau_M
    duplicate = np.asarray(d_gen) <= tau_dup
    labels = np.full(len(memorized), "generalized", dtype="<U11")
    labels[duplicate & ~memorized] = "spurious"
    labels[memorized] = "memorized"
    return labels


def pooled_within_class_variance(x: np.ndarray, centre: np.ndarray, direction: np.ndarray) -> float:
    """Unbiased pooled within-class variance per coordinate.

    Classes are the two half-spaces sign((x - centre) . direction), as in the Mixtures label_fn.
    Returns sum_c sum_i |x_i - xbar_c|^2 / (d (n - C)), with C the number of non-empty classes.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 2 or len(x) == 0:
        return float("nan")
    side = (x - centre) @ direction > 0
    groups = [x[mask] for mask in (side, ~side) if mask.any()]
    dof = x.shape[1] * (len(x) - len(groups))
    if dof <= 0:
        return float("nan")
    return float(sum(((g - g.mean(0)) ** 2).sum() for g in groups) / dof)


def null_rates(fresh_to_train: np.ndarray, fresh_to_fresh: np.ndarray, tau_M: float, tau_dup: float) -> dict:
    """Label fractions a perfect generator (fresh true samples) would receive at these thresholds."""
    labels = labels_from_distances(fresh_to_train, fresh_to_fresh, tau_M, tau_dup)
    return {"null_memorized_rate": float(np.mean(labels == "memorized")),
            "null_spurious_rate": float(np.mean(labels == "spurious"))}


def band_summary(rows: list[dict] | pd.DataFrame) -> dict:
    """Seed-mean spurious curve over K: peak, SEM at the peak, band (> 0.1) and K*."""
    frame = pd.DataFrame(rows)
    spurious = frame.pivot(index="seed", columns="K", values="spurious_fraction").sort_index(axis=1)
    memorized = frame.pivot(index="seed", columns="K", values="memorized_fraction").sort_index(axis=1)
    if spurious.isna().any().any() or memorized.isna().any().any():
        raise ValueError("need every seed at every K")
    K = spurious.columns.to_numpy(dtype=float)
    # Fractions are count/n with n <= 2000, so distinct seed means differ by >= 1/(3*2000).
    # Rounding to 1e-12 removes only binary representation error, e.g. mean(0.1, 0.1, 0.1)
    # = 0.10000000000000002, which must NOT count as "> 0.1".
    mean = np.round(spurious.to_numpy().mean(0), 12)
    peak = int(np.argmax(mean))
    sem = float(np.std(spurious.to_numpy()[:, peak], ddof=1) / np.sqrt(len(spurious))) if len(spurious) > 1 else float("nan")
    band = K[mean > BAND_LEVEL]
    per_seed = [_first_K_crossing(K, row) for row in memorized.to_numpy()]
    finite = np.array([k for k in per_seed if np.isfinite(k)])
    return {"n_seeds": int(len(spurious)), "K_spur": float(K[peak]),
            "max_spurious_seed_mean": float(mean[peak]), "max_spurious_seed_sem": sem,
            "band_exists": bool(len(band)), "band_min_K": float(band.min()) if len(band) else float("nan"),
            "band_max_K": float(band.max()) if len(band) else float("nan"),
            "K_star_seed_mean_curve": _first_K_crossing(K, memorized.to_numpy().mean(0)),
            "K_star_per_seed_mean": float(finite.mean()) if len(finite) == len(per_seed) else float("nan"),
            "K_star_per_seed_sem": float(finite.std(ddof=1) / np.sqrt(len(finite)))
            if len(finite) == len(per_seed) and len(finite) > 1 else float("nan")}


# --------------------------------------------------------------------------- data access
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def _geometry(rho: float, seed: int, config: str = "configs/gaussian_mixture.yaml") -> tuple:
    cfg = replace(load_armA_config(ROOT / config), rho=rho)
    means, direction, pool, _, density = baseline_data(cfg, seed=seed)
    return cfg, means, direction, pool, density


def load_run(entry: dict, config: str = "configs/gaussian_mixture.yaml") -> dict:
    """Regenerate one run's training set, verify its hash, and compute its label distances."""
    cfg, means, direction, pool, density = _geometry(float(entry["rho"]), int(entry["seed"]), config)
    K = int(entry["K"])
    points = np.asarray(pool[:K], dtype=np.float32)
    digest = hashlib.sha256(points.tobytes()).hexdigest()
    run_dir = ROOT / resolve_result_path(entry["path"])
    checkpoint = json.loads((run_dir / "config.json").read_text())
    stored = torch.load(run_dir / "samples.pt", weights_only=False)
    samples = stored["samples"].numpy().astype(np.float64)
    prefix = min(len(samples), 4 * K)
    distances = pool_distances(samples, points.astype(np.float64), prefix)
    return {"entry": entry, "cfg": cfg, "means": means, "direction": direction, "points": points,
            "density": density, "samples": samples, "stored": stored, "prefix": prefix,
            "metrics": json.loads((run_dir / "metrics.json").read_text()),
            "data_sha256": digest,
            "data_sha256_verified": digest == entry["data_sha256"] == checkpoint["data_sha256"], **distances}


# --------------------------------------------------------------------------- sweep
def _verify(run: dict) -> dict:
    """Stop unless the saved run is reproduced exactly at its preregistered thresholds."""
    tau_M, tau_dup = run["metrics"]["tau_M"], run["metrics"]["tau_dup"]
    full = labels_from_distances(run["d_train"], run["d_gen_full"], tau_M, tau_dup)
    prop = labels_from_distances(run["d_train"][:run["prefix"]], run["d_gen_prefix"], tau_M, tau_dup)
    d1_diff = float(np.max(np.abs(run["d_train"] - np.asarray(run["stored"]["d1"]))))
    check = {"seed": run["entry"]["seed"], "rho": run["entry"]["rho"], "K": run["entry"]["K"],
             "path": run["entry"]["path"], "data_sha256_verified": run["data_sha256_verified"],
             "stored_full_labels_reproduced": bool(np.array_equal(full, np.array(run["stored"]["labels_pham_full"]))),
             "stored_prop4k_labels_reproduced": bool(np.array_equal(prop, np.array(run["stored"]["labels_pham_prop4k"]))),
             "stored_d1_max_abs_diff": d1_diff,
             "stored_spurious_fraction_reproduced": bool(np.mean(full == "spurious") == run["metrics"]["pham_full_spurious_fraction"])}
    if not all(check[k] for k in ("data_sha256_verified", "stored_full_labels_reproduced",
                                  "stored_prop4k_labels_reproduced", "stored_spurious_fraction_reproduced")) or d1_diff != 0:
        raise RuntimeError(f"saved run not reproduced exactly; stopping: {check}")
    return check


def _variance_row(run: dict, master_seed: int) -> dict:
    cfg, means, direction = run["cfg"], run["means"], run["direction"]
    centre = means.mean(0)
    labels = np.array(run["stored"]["labels_pham_full"])
    b = float(np.linalg.norm(means[0] - means[1]) / 2)
    row = {"master_seed": master_seed, "seed": run["entry"]["seed"], "rho": run["entry"]["rho"], "K": run["entry"]["K"],
           "sigma2_exact": cfg.sigma ** 2, "total_var_exact": (cfg.d * cfg.sigma ** 2 + b * b) / cfg.d,
           "total_var_generated": float(run["samples"].var(0, ddof=1).mean()),
           "within_var_training": pooled_within_class_variance(run["points"], centre, direction),
           "within_var_generated_all": pooled_within_class_variance(run["samples"], centre, direction)}
    for label in LABELS:
        selected = run["samples"][labels == label]
        row[f"n_{label}"] = int(len(selected))
        row[f"within_var_{label}"] = pooled_within_class_variance(selected, centre, direction) if len(selected) > 2 else float("nan")
    q01 = run["metrics"]["density_q01"]
    row["density_q01"] = q01
    row["fraction_below_true_q01"] = float(np.mean(np.asarray(run["stored"]["log_density"]) < q01))
    row["fraction_below_true_q01_expected"] = 0.01
    return row


def sweep(manifest_path: Path, master_seed: int, config: str) -> dict:
    entries = json.loads(manifest_path.read_text())["runs"]
    if len(entries) != 96:
        raise ValueError("expected the 96 Mixtures runs")
    checks, grid_rows, variance_rows, hist_rows, null_rows = [], [], [], [], []
    d = None
    edges = np.geomspace(1e-3, 2.0, 65)
    for entry in sorted(entries, key=lambda e: (e["rho"], e["seed"], e["K"])):
        run = load_run(entry, config)
        checks.append(_verify(run))
        d = run["cfg"].d
        n_base = run["cfg"].n_base
        rho, seed, K = entry["rho"], entry["seed"], entry["K"]
        # Fresh true samples (the density reference, never used in training) as a perfect generator.
        fresh = run["density"]
        fresh_full = pool_distances(fresh[:len(run["samples"])], run["points"].astype(np.float64), run["prefix"])
        for pool, d_train, d_gen in (("full", run["d_train"], run["d_gen_full"]),
                                      ("prop4k", run["d_train"][:run["prefix"]], run["d_gen_prefix"])):
            null_train = fresh_full["d_train"] if pool == "full" else fresh_full["d_train"][:run["prefix"]]
            null_gen = fresh_full["d_gen_full"] if pool == "full" else fresh_full["d_gen_prefix"]
            for dm in DELTA_M_RMS:
                for ds in DELTA_S_RMS:
                    tau_M, tau_dup = dm * np.sqrt(d), ds * np.sqrt(d)
                    labels = labels_from_distances(d_train, d_gen, tau_M, tau_dup)
                    row = {"master_seed": master_seed, "seed": seed, "rho": rho, "K": K, "pool": pool,
                           "n": len(labels), "delta_m_rms": dm, "delta_s_rms": ds, "tau_M_L2": tau_M, "tau_dup_L2": tau_dup}
                    for label in LABELS:
                        row[f"{label}_count"] = int(np.count_nonzero(labels == label))
                        row[f"{label}_fraction"] = row[f"{label}_count"] / len(labels)
                    row["base_spurious_count"] = int(np.count_nonzero(labels[:n_base] == "spurious")) if pool == "full" else -1
                    row.update(null_rates(null_train, null_gen, tau_M, tau_dup))
                    grid_rows.append(row)
        variance_rows.append(_variance_row(run, master_seed))
        root_d = np.sqrt(d)
        for kind, values in (("generated_to_training", run["d_train"]), ("generated_to_other_generated", run["d_gen_full"]),
                             ("fresh_true_to_training", fresh_full["d_train"]),
                             ("fresh_true_to_other_fresh", fresh_full["d_gen_full"])):
            counts, _ = np.histogram(np.clip(values / root_d, edges[0], edges[-1]), edges)
            hist_rows += [{"master_seed": master_seed, "seed": seed, "rho": rho, "K": K, "kind": kind,
                           "bin_low_rms": lo, "bin_high_rms": hi, "count": int(c)}
                          for lo, hi, c in zip(edges[:-1], edges[1:], counts)]
        print(f"VERIFIED+SWEPT rho={rho} seed={seed} K={K}", flush=True)
    return {"checks": pd.DataFrame(checks), "grid": pd.DataFrame(grid_rows), "variance": pd.DataFrame(variance_rows),
            "histograms": pd.DataFrame(hist_rows), "d": d}


def summarise(grid: pd.DataFrame, master_seed: int) -> pd.DataFrame:
    rows = []
    for (rho, pool, dm, ds), group in grid.groupby(["rho", "pool", "delta_m_rms", "delta_s_rms"]):
        summary = band_summary(group[["seed", "K", "spurious_fraction", "memorized_fraction"]].to_dict("records"))
        at_peak = group[group.K == summary["K_spur"]]
        row = {"master_seed": master_seed, "seeds": ";".join(map(str, sorted(group.seed.unique()))),
               "rho": rho, "pool": pool, "delta_m_rms": dm, "delta_s_rms": ds, **summary,
               "null_spurious_rate_at_K_spur": float(at_peak.null_spurious_rate.mean()),
               "null_memorized_rate_at_K_spur": float(at_peak.null_memorized_rate.mean()),
               "null_spurious_rate_max_over_K": float(group.groupby("K").null_spurious_rate.mean().max())}
        if pool == "full":
            feasible = group.groupby("K").base_spurious_count.min()
            row["h3_feasible_K"] = ";".join(str(int(k)) for k in feasible.index[feasible >= H3_MIN_TRAJECTORIES])
            row["h3_feasible_K_count"] = int((feasible >= H3_MIN_TRAJECTORIES).sum())
        else:
            row["h3_feasible_K"], row["h3_feasible_K_count"] = "", -1
        rows.append(row)
    return pd.DataFrame(rows)


def variance_summary(variance: pd.DataFrame, master_seed: int) -> pd.DataFrame:
    columns = [c for c in variance.columns if c.startswith(("within_var", "total_var", "fraction_below"))]
    rows = []
    for (rho, K), group in variance.groupby(["rho", "K"]):
        row = {"master_seed": master_seed, "seeds": ";".join(map(str, sorted(group.seed))), "rho": rho, "K": K,
               "sigma2_exact": float(group.sigma2_exact.iloc[0])}
        for column in columns:
            values = group[column].to_numpy(dtype=float)
            finite = values[np.isfinite(values)]
            row[f"{column}_mean"] = float(finite.mean()) if len(finite) else float("nan")
            row[f"{column}_sem"] = float(finite.std(ddof=1) / np.sqrt(len(finite))) if len(finite) > 1 else float("nan")
            row[f"{column}_n_seeds"] = int(len(finite))
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- controls (CUDA)
def run_controls(master_seed: int, config: str) -> pd.DataFrame:
    """Exact sampler and saved models at rho=0, seed 0, with the evaluation's own noise stream."""
    from diffusion_memory.models import ScoreMLP
    from diffusion_memory.scores import MixtureScore
    from diffusion_memory.sde import reverse_sde, time_grid
    if not torch.cuda.is_available():
        raise RuntimeError("--controls needs CUDA (the saved runs were sampled on CUDA)")
    cfg, means, direction, pool, _ = _geometry(0.0, 0, config)
    centre, grid, device = means.mean(0), time_grid(cfg.t_min, cfg.T, cfg.grid_N), "cuda"

    def sample(score) -> np.ndarray:
        gen = torch.Generator(device=device).manual_seed(0 + 1_000_003)  # evaluation stream of seed 0
        parts = []
        with torch.no_grad():
            for n in (cfg.n_base, cfg.n_gen - cfg.n_base):
                parts.append(reverse_sde(score, torch.randn((n, cfg.d), device=device, generator=gen), grid, gen)[0].cpu())
        return torch.cat(parts).numpy().astype(np.float64)

    def model(path: Path) -> torch.nn.Module:
        net = ScoreMLP(cfg.d, cfg.width, cfg.blocks, cfg.time_dim).to(device)
        net.load_state_dict(torch.load(path, map_location=device, weights_only=False)["ema"])
        return net.eval()

    b = float(np.linalg.norm(means[0] - means[1]) / 2)
    exact_total = (cfg.d * cfg.sigma ** 2 + b * b) / cfg.d
    cases = [("exact mixture score", float("nan"), "", MixtureScore(torch.tensor(means, dtype=torch.float32, device=device), cfg.sigma)),
             ("trained K=2048 (Mixtures run)", 2048, "results/diffusion/baseline_check/seed0_K2048/model.pt", None),
             ("trained K=5000 (convergence control)", 5000, "results/diffusion/baseline_check/exact_tests/finite_K5000_biroli_regime_seed0/model.pt", None),
             ("trained 200,000-draw pool (convergence control)", 200000, "results/diffusion/baseline_check/exact_tests/population_pool_seed0/model.pt", None)]
    rows = []
    saved = torch.load(ROOT / "results/diffusion/baseline_check/seed0_K2048/samples.pt", weights_only=False)["samples"].numpy()
    for name, K, path, score in cases:
        x = sample(score if score is not None else model(ROOT / path))
        steps = json.loads((ROOT / path).with_name("config.json").read_text())["optimizer_steps"] if path else 0
        row = {"master_seed": master_seed, "seed": 0, "rho": 0.0, "case": name, "K": K, "optimizer_steps": steps,
               "checkpoint": path, "checkpoint_sha256": _sha(ROOT / path) if path else "",
               "n": len(x), "within_var": pooled_within_class_variance(x, centre, direction),
               "total_var": float(x.var(0, ddof=1).mean()), "sigma2_exact": cfg.sigma ** 2, "total_var_exact": exact_total,
               "replay_max_abs_diff_vs_saved": float(np.abs(x - saved).max()) if K == 2048 else float("nan")}
        rows.append(row)
        print(f"CONTROL {name}: within-class var/coord={row['within_var']:.4f} (exact {cfg.sigma ** 2})", flush=True)
    frame = pd.DataFrame(rows)
    if frame.loc[frame.K == 2048, "replay_max_abs_diff_vs_saved"].iloc[0] != 0:
        raise RuntimeError("replaying the saved K=2048 evaluation did not reproduce samples.pt; stopping")
    return frame


# --------------------------------------------------------------------------- figures
def _style(ax, *, logx: bool = True) -> None:
    if logx:
        ax.set_xscale("log", base=2)
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelsize=8)


def figures(summary: pd.DataFrame, variance: pd.DataFrame, histograms: pd.DataFrame,
            controls: pd.DataFrame | None, out: Path, master_seed: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK})
    rhos = sorted(summary.rho.unique())

    # 1. Spurious fraction vs K at the preregistered delta_m = 0.1, one curve per delta_s.
    show = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40)
    fig, axes = plt.subplots(1, len(rhos), figsize=(13, 3.6), sharey=True)
    grid = pd.read_csv(out / "label_grid.csv")
    for ax, rho in zip(axes, rhos):
        _style(ax)
        for color, ds in zip(ORDINAL_BLUE, show):
            sel = grid[(grid.rho == rho) & (grid.pool == "full") & np.isclose(grid.delta_m_rms, .1) & np.isclose(grid.delta_s_rms, ds)]
            stats = sel.groupby("K").spurious_fraction.agg(["mean", "std", "count"])
            sem = stats["std"] / np.sqrt(stats["count"])
            ax.errorbar(stats.index, stats["mean"], yerr=sem, color=color, marker="o", markersize=4, linewidth=1.6,
                        capsize=2, label=f"δ_s = {ds:.2f}" + (" (preregistered)" if np.isclose(ds, .1) else ""))
        ax.axhline(BAND_LEVEL, color=MUTED, linestyle="--", linewidth=1)
        ax.set_title(f"ρ = {rho:g}")
        ax.set_xlabel("K (training points)")
    axes[0].set_ylabel("spurious fraction (seed mean ± SEM)")
    axes[0].text(16, BAND_LEVEL, " band threshold 0.1", color=INK_2, fontsize=7, va="bottom")
    axes[-1].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle(f"Mixtures: Pham spurious fraction vs K, δ_m = 0.10 RMS, full 2000-sample pool (seeds 0-2, master seed {master_seed})")
    fig.tight_layout()
    fig.savefig(out / "spurious_vs_K.png", dpi=150)
    plt.close(fig)

    # 2. Band map: max seed-mean spurious fraction over K for every (delta_m, delta_s).
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("blue_ramp", ["#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    fig, axes = plt.subplots(1, len(rhos), figsize=(15, 3.9))
    vmax = float(summary[summary.pool == "full"].max_spurious_seed_mean.max())
    for ax, rho in zip(axes, rhos):
        sel = summary[(summary.rho == rho) & (summary.pool == "full")]
        table = sel.pivot(index="delta_m_rms", columns="delta_s_rms", values="max_spurious_seed_mean")
        null = sel.groupby("delta_s_rms").null_spurious_rate_max_over_K.max()
        image = ax.imshow(table.to_numpy(), cmap=cmap, vmin=0, vmax=vmax, aspect="auto", origin="lower")
        for i, dm in enumerate(table.index):
            for j, ds in enumerate(table.columns):
                value = table.loc[dm, ds]
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if value > .55 * vmax else INK,
                        fontweight="bold" if value > BAND_LEVEL else "normal")
        ax.set_xticks(range(len(table.columns)), [f"{c:.2f}\n{100 * null[c]:.1f}%" for c in table.columns], fontsize=6.5)
        ax.set_yticks(range(len(table.index)), [f"{r:.2f}" for r in table.index], fontsize=7)
        ax.set_xlabel("δ_s (RMS) / null spurious rate", fontsize=8)
        ax.set_title(f"ρ = {rho:g}")
        for spine in ax.spines.values():
            spine.set_visible(False)
    axes[0].set_ylabel("δ_m (RMS)")
    fig.colorbar(image, ax=axes, fraction=0.015, pad=0.01, label="max over K of seed-mean spurious fraction")
    fig.suptitle("Mixtures band map (bold = band, > 0.1). Null rate = fresh true samples labelled spurious "
                 "(max over K), i.e. a perfect generator's false-positive rate", fontsize=9)
    fig.savefig(out / "band_map.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # 3. Distance histograms (RMS), pooled over seeds, with the preregistered 0.1 threshold.
    kinds = [("generated_to_training", "fresh_true_to_training", "nearest training point"),
             ("generated_to_other_generated", "fresh_true_to_other_fresh", "nearest other sample in the 2000 pool")]
    fig, axes = plt.subplots(2, len(rhos), figsize=(13, 6), sharex=True)
    for row, (kind, null_kind, title) in enumerate(kinds):
        for ax, rho in zip(axes[row], rhos):
            _style(ax, logx=False)
            ax.set_xscale("log")
            for color, K in zip(SERIES[:3], (64, 512, 2048)):
                sel = histograms[(histograms.rho == rho) & (histograms.K == K) & (histograms.kind == kind)]
                counts = sel.groupby("bin_low_rms")["count"].sum()
                ax.step(counts.index, counts.to_numpy(), where="post", color=color, linewidth=1.5, label=f"generated, K={K}")
            sel = histograms[(histograms.rho == rho) & (histograms.K == 2048) & (histograms.kind == null_kind)]
            counts = sel.groupby("bin_low_rms")["count"].sum()
            ax.step(counts.index, counts.to_numpy(), where="post", color=INK_2, linestyle="--", linewidth=1.3,
                    label="fresh true samples, K=2048")
            ax.axvline(.1, color=MUTED, linewidth=1)
            ax.set_title(f"ρ = {rho:g}: {title}", fontsize=8)
            if row == 1:
                ax.set_xlabel("distance (RMS per coordinate)")
        axes[row][0].set_ylabel("count (3 seeds pooled)")
    axes[0][-1].legend(frameon=False, fontsize=7)
    fig.suptitle("Mixtures distance histograms behind δ_m (top) and δ_s (bottom); grey line = preregistered 0.1 RMS")
    fig.tight_layout()
    fig.savefig(out / "distance_histograms.png", dpi=150)
    plt.close(fig)

    # 4. Within-class variance by label vs K, plus controls.
    panels = len(rhos) + (controls is not None)
    fig, axes = plt.subplots(1, panels, figsize=(3.2 * panels, 3.6), sharey=True)
    series = [("within_var_generated_all", "all generated", SERIES[0], "o"),
              ("within_var_generalized", "generalized-labelled", SERIES[1], "s"),
              ("within_var_memorized", "memorized-labelled", SERIES[2], "^"),
              ("within_var_training", "training set", SERIES[3], "D")]
    for ax, rho in zip(axes, rhos):
        _style(ax)
        sel = variance[variance.rho == rho]
        for column, label, color, marker in series:
            stats = sel.groupby("K")[column].agg(["mean", "std", "count"]).dropna(subset=["mean"])
            ax.errorbar(stats.index, stats["mean"], yerr=stats["std"] / np.sqrt(stats["count"]), color=color,
                        marker=marker, markersize=4, linewidth=1.5, capsize=2, label=label)
        ax.axhline(float(sel.sigma2_exact.iloc[0]), color=INK, linestyle="--", linewidth=1, label="exact σ² = 0.25")
        ax.set_title(f"ρ = {rho:g}")
        ax.set_xlabel("K (training points)")
    axes[0].set_ylabel("within-class variance per coordinate")
    axes[0].legend(frameon=False, fontsize=7, loc="lower left")
    if controls is not None:
        ax = axes[-1]
        _style(ax, logx=False)
        labels = ["exact\nscore", "K=2048", "K=5000", "200k\npool"]
        ax.bar(range(4), controls.within_var, color=[INK_2, SERIES[0], SERIES[0], SERIES[0]], width=0.6)
        for i, value in enumerate(controls.within_var):
            ax.text(i, value, f"{value:.3f}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.axhline(float(controls.sigma2_exact.iloc[0]), color=INK, linestyle="--", linewidth=1)
        ax.set_xticks(range(4), labels, fontsize=7)
        ax.set_title("controls: ρ = 0, seed 0, 20k steps")
    fig.suptitle("Mixtures generated-sample spread (seed mean ± SEM over seeds 0-2); labels at the preregistered 0.1 RMS thresholds")
    fig.tight_layout()
    fig.savefig(out / "within_class_variance.png", dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/gaussian_mixture.yaml")
    parser.add_argument("--seed", type=int, default=0, help="master seed (no random draws; recorded)")
    parser.add_argument("--controls", action="store_true", help="also sample the CUDA controls at rho=0 seed 0")
    parser.add_argument("--output", default=str(OUTPUT.relative_to(ROOT)))
    args = parser.parse_args()
    seed_everything(args.seed)
    # Same as every Part 4 driver: one CPU thread. Multi-threaded BLAS changes the cdist
    # summation order (seen: 1.9e-12 on stored d1), and the reproduction check is bit-exact.
    torch.set_num_threads(1)
    cfg = load_armA_config(ROOT / args.config)
    if cfg.seed != args.seed:
        raise ValueError("master seed must match the Mixtures config")
    out = (ROOT / args.output).resolve()
    if not out.is_relative_to((ROOT / "results/diffusion/diagnostics").resolve()):
        raise ValueError("diagnostic outputs must stay inside results/diffusion/diagnostics")
    out.mkdir(parents=True, exist_ok=True)

    result = sweep(ROOT / "results/diffusion/gaussian_mixture/run_manifest.json", args.seed, args.config)
    result["checks"].insert(0, "master_seed", args.seed)
    result["checks"].to_csv(out / "run_checks.csv", index=False)
    result["grid"].to_csv(out / "label_grid.csv", index=False)
    result["variance"].to_csv(out / "variance_by_run.csv", index=False)
    result["histograms"].to_csv(out / "distance_histograms.csv", index=False)
    summary = summarise(result["grid"], args.seed)
    summary.to_csv(out / "band_summary.csv", index=False, na_rep="NaN")
    var_summary = variance_summary(result["variance"], args.seed)
    var_summary.to_csv(out / "variance_summary.csv", index=False, na_rep="NaN")

    # K* at the preregistered thresholds must equal the archived transitions.csv value.
    archived = pd.read_csv(ROOT / "results/diffusion/gaussian_mixture/transitions.csv")
    k_star_checks = []
    for rho in sorted(summary.rho.unique()):
        mine = summary[(summary.rho == rho) & (summary.pool == "full") & np.isclose(summary.delta_m_rms, .1)
                       & np.isclose(summary.delta_s_rms, .1)].K_star_seed_mean_curve.iloc[0]
        theirs = float(archived[np.isclose(archived.rho, rho)].K_star.iloc[0])
        k_star_checks.append({"rho": rho, "recomputed": mine, "archived": theirs, "equal": bool(abs(mine - theirs) <= 1e-9 * theirs)})
    if not all(c["equal"] for c in k_star_checks):
        raise RuntimeError(f"K* at the preregistered thresholds differs from transitions.csv; stopping: {k_star_checks}")

    controls = None
    if args.controls:
        controls = run_controls(args.seed, args.config)
        controls.to_csv(out / "controls.csv", index=False, na_rep="NaN")
    figures(summary, result["variance"], result["histograms"], controls, out, args.seed)

    full = summary[summary.pool == "full"]
    headline = {}
    for rho in sorted(full.rho.unique()):
        sel = full[full.rho == rho]
        pre = sel[np.isclose(sel.delta_m_rms, .1) & np.isclose(sel.delta_s_rms, .1)].iloc[0]
        band = sel[sel.band_exists]
        at_dm = band[np.isclose(band.delta_m_rms, .1)].sort_values("delta_s_rms")
        first = at_dm.iloc[0] if len(at_dm) else None
        v = var_summary[(var_summary.rho == rho) & (var_summary.K == 2048)].iloc[0]
        headline[f"rho={rho:g}"] = {
            "preregistered_0.1_0.1": {"max_spurious_seed_mean": pre.max_spurious_seed_mean, "sem": pre.max_spurious_seed_sem,
                                      "K_spur": pre.K_spur, "band_exists": bool(pre.band_exists),
                                      "h3_feasible_K": pre.h3_feasible_K, "null_spurious_rate_max_over_K": pre.null_spurious_rate_max_over_K},
            "grid_pairs_with_band": int(len(band)), "grid_pairs_total": int(len(sel)),
            "smallest_delta_s_with_band_at_delta_m_0.1": None if first is None else {
                "delta_s_rms": first.delta_s_rms, "max_spurious_seed_mean": first.max_spurious_seed_mean,
                "band_K": [first.band_min_K, first.band_max_K], "null_spurious_rate_max_over_K": first.null_spurious_rate_max_over_K,
                "h3_feasible_K": first.h3_feasible_K},
            "K2048_within_var": {"generated_all": v.within_var_generated_all_mean, "generalized": v.within_var_generalized_mean,
                                 "training": v.within_var_training_mean, "exact": v.sigma2_exact,
                                 "fraction_below_true_q01": v.fraction_below_true_q01_mean, "expected_below_q01": 0.01}}
    sources = [Path(__file__).resolve(), ROOT / "diffusion_memory/metrics.py", ROOT / "diffusion_memory/data.py",
               ROOT / "experiments/diffusion_baseline_check.py", ROOT / "experiments/diffusion_sweep.py"]
    report = {"seed": args.seed, "config": args.config, "config_sha256": _sha(ROOT / args.config),
              "source_sha256": {str(p.relative_to(ROOT)).replace("\\", "/"): _sha(p) for p in sources},
              "torch": torch.__version__, "runs": int(len(result["checks"])),
              "all_runs_reproduced_exactly": bool(len(result["checks"]) == 96),
              "K_star_reproduced": k_star_checks, "delta_m_rms_grid": list(DELTA_M_RMS), "delta_s_rms_grid": list(DELTA_S_RMS),
              "band_level": BAND_LEVEL, "h3_min_trajectories": H3_MIN_TRAJECTORIES,
              "threshold_units": "RMS per coordinate; L2 = RMS * sqrt(d)", "d": result["d"],
              "null_reference": "first n density-reference draws of baseline_data (fresh true samples, never trained on)",
              "headline_full_pool": headline,
              "controls": None if controls is None else controls.to_dict("records")}
    _write_json(out / "report.json", report)
    print(json.dumps(headline, indent=1, default=float), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
