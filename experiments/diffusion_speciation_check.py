"""Speciation check: finite-overlap stochastic clones and empirical-score collapse.

Run: .venv/Scripts/python.exe experiments/diffusion_speciation_check.py --config configs/speciation_check.yaml --seed 0
The script records every criterion and exits nonzero on failure. It trains nothing.
"""
from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import linregress

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diffusion_memory.cloning import (
    exact_crossing, latent_root, speciation_curve_Quadrature_2GMM,
    speciation_curve_sign_quadrature_2GMM, speciation_curve_cloning,
)
from diffusion_memory.config import Gate1Config, load_config, seed_everything
from diffusion_memory.data import gaussian_mixture
from diffusion_memory.metrics import (
    agreement_curve, collapse_predictions, reference_eps, t_collapse, t_half,
)
from diffusion_memory.scores import EmpiricalScore, MixtureScore
from diffusion_memory.sde import reverse_sde, time_grid


def regression_check(predicted: np.ndarray, measured: np.ndarray) -> dict:
    """Fit measured on predicted with intercept, enforcing the approved slope and R²."""
    x, y = np.asarray(predicted, dtype=float), np.asarray(measured, dtype=float)
    if len(x)<3 or not np.isfinite(x).all() or not np.isfinite(y).all() or np.ptp(x)==0:
        return {"slope": None, "intercept": None, "r_squared": None, "pass": False,
                "reason": "need at least three finite observations with varying predictions"}
    result = linregress(x, y)
    return {"slope": float(result.slope), "intercept": float(result.intercept),
            "r_squared": float(result.rvalue**2),
            "pass": bool(.7 <= result.slope <= 1.3 and result.rvalue**2 >= .9)}


def apply_gate_policy(report: dict) -> dict:
    """Require Eq.10 fits and endpoints; preserve alternative-law fit failures as diagnostics.

    This is the user's approved Part B policy. It changes no measured values,
    regression coefficients, tolerances, or individual fit results.
    """
    result = copy.deepcopy(report)
    for check in result["checks"]:
        check["required_for_gate"] = "_vs_predicted_power" not in check["name"]
    required = [check for check in result["checks"] if check["required_for_gate"]]
    part_b = [check for check in required if check["name"].startswith(("B_", "t_C_"))]
    result["gate1_pass"] = all(check["pass"] for check in required)
    result["part_b_pass"] = all(check["pass"] for check in part_b)
    result["policy"] = "Biroli Eq.10 fits required; alternative power-law fits reported as diagnostics"
    return result


def _print_report(report: dict, out: Path) -> int:
    for check in report["checks"]:
        prefix = "" if check.get("required_for_gate", True) else "DIAGNOSTIC "
        print(f"{prefix}{'PASS' if check['pass'] else 'FAIL'} {check['name']}", flush=True)
    passed = report["gate1_pass"]
    print(f"GATE 1 {'PASS' if passed else 'FAIL'}; stopped before training; results: {out}", flush=True)
    return 0 if passed else 1


def _reassess(out: Path, config_hash: str) -> int:
    """Apply approved acceptance policy to completed data, preserving the collector's report."""
    path = out / "gate1_report.json"
    original = json.loads(path.read_text(encoding="utf-8"))
    if original["config_hash"] != config_hash:
        raise ValueError("reassessment configuration differs from the collection")
    backup = out / "gate1_report_original_policy.json"
    if backup.exists():
        raise FileExistsError("original-policy report already archived; refusing repeated reassessment")
    _json(backup, original)
    revised = apply_gate_policy(original)
    revised["original_policy_report"] = backup.name
    revised["simulation_source_manifest"] = "simulation_source_manifest.json"
    revised["evaluation_source_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    revised["policy_change"] = "User approved Eq.10-only acceptance while collection was running"
    _json(path, revised)
    _plots(out, pd.read_csv(out / "gate1_PartA.csv"), pd.read_csv(out / "curves.csv"),
           pd.read_csv(out / "gate1_PartB.csv"))
    return _print_report(revised, out)


def _json(path: Path, value: dict) -> None:
    """Write standards-compliant JSON; absent numerical values become null."""
    def clean(obj):
        if isinstance(obj, dict):
            return {key: clean(item) for key, item in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [clean(item) for item in obj]
        if isinstance(obj, (float, np.floating)) and not np.isfinite(obj):
            return None
        if isinstance(obj, np.generic):
            return obj.item()
        return obj
    path.write_text(json.dumps(clean(value), indent=2, allow_nan=False)+"\n", encoding="utf-8")


def _crossing_bootstrap(df: pd.DataFrame, seed: int, n_boot: int) -> dict:
    """Multinomial whole-base bootstrap, jointly across times and both observables."""
    tables = [df.pivot(index="base_id", columns="t_clone", values=col).sort_index(axis=1)
              for col in ("phi_sign", "phi_latent")]
    times = tables[0].columns.to_numpy(dtype=float)
    values = np.concatenate([table.to_numpy() for table in tables], axis=1)
    rng = np.random.default_rng(seed)
    results = {(col, level): [] for col in ("phi_sign", "phi_latent") for level in (.75, .775)}
    # Small blocks bound peak memory; one multinomial count per base preserves dependence.
    for start in range(0, n_boot, 50):
        weights = rng.multinomial(len(values), np.full(len(values), 1/len(values)),
                                  size=min(50, n_boot-start))
        means = weights @ values / len(values)
        for row in means:
            for j, column in enumerate(("phi_sign", "phi_latent")):
                curve = pd.DataFrame({"t_clone": times, column: row[j*len(times):(j+1)*len(times)]})
                for level in (.75, .775):
                    results[column, level].append(t_half(curve, level, column=column))
    summary = {}
    for (column, level), estimates in results.items():
        finite = np.asarray(estimates)[np.isfinite(estimates)]
        summary[f"{column}_{level}"] = {
            "seed": seed, "n_boot": n_boot, "valid_resamples": len(finite),
            "ci95": np.quantile(finite, [.025, .975]).tolist() if len(finite) else [np.nan, np.nan]}
    return summary


def _part_a(cfg: Gate1Config, out: Path, config_hash: str) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Simulate the closed class-axis OU marginal; retain raw independent clone pairs."""
    rows, curves, checks = [], [], []
    times = np.unique(np.r_[np.geomspace(cfg.t_min, .05, 22),
                             np.linspace(.05, 3., cfg.n_clone_times)])
    for seed in cfg.seeds:
        for rho in cfg.correlations:
            started = time.perf_counter()
            tag = f"A_rho{rho:g}_seed{seed}"
            raw_path, info_path = out / f"{tag}.parquet", out / f"{tag}.json"
            b = cfg.R*np.sqrt((1-rho)/2)
            covariance_time = .5*np.log(b*b+cfg.sigma**2)
            if raw_path.exists() and info_path.exists():
                info = json.loads(info_path.read_text(encoding="utf-8"))
                if info["config_hash"] != config_hash:
                    raise ValueError(f"resume config differs: {tag}")
                df = pd.read_parquet(raw_path)
                bootstrap = info["bootstrap"]
            else:
                seed_everything(seed)
                means = torch.tensor([[b], [-b]], dtype=torch.float64, device=cfg.device)
                score = MixtureScore(means, cfg.sigma)
                gen = torch.Generator(device=cfg.device).manual_seed(seed)
                df = speciation_curve_cloning(score, 1, cfg.n_base, times,
                    lambda x: (x[:, 0]>0).long(), grid_N=cfg.grid_N, gen=gen,
                    batch_size=cfg.batch_size, t_min=cfg.t_min, T=cfg.T, device=cfg.device)
                df["seed"], df["rho"] = seed, rho
                df.to_parquet(raw_path, index=False)
                bootstrap = _crossing_bootstrap(df, seed, cfg.n_bootstrap)
                _json(info_path, {"seed": seed, "rho": rho, "config_hash": config_hash,
                                  "bootstrap": bootstrap})
            curve = agreement_curve(df)
            curve["seed"], curve["rho"] = seed, rho
            curve["exact_latent"] = [speciation_curve_Quadrature_2GMM(t, b, cfg.sigma)
                                       for t in curve.t_clone]
            curve["exact_sign"] = [speciation_curve_sign_quadrature_2GMM(t, b, cfg.sigma)
                                     for t in curve.t_clone]
            domain = curve[(curve.t_clone >= .05*(1-1e-2)) & (curve.t_clone <= 3*(1+1e-2))]
            for kind in ("sign", "latent"):
                error = float(np.max(np.abs(domain[f"phi_{kind}"]-domain[f"exact_{kind}"])))
                checks.append({"name": f"{tag}_{kind}_curve", "seed": seed,
                               "max_abs_error": error, "limit": .03, "pass": error < .03})
                for level in (.75, .775):
                    exact = exact_crossing(b, cfg.sigma, level, kind=kind)
                    measured = t_half(curve, level, column=f"phi_{kind}")
                    # Near-zero interpolation uses the actual local observation spacing.
                    actual = curve.t_clone.to_numpy()
                    if np.isfinite(exact):
                        idx = np.clip(np.searchsorted(actual, exact), 1, len(actual)-1)
                        spacing = float(actual[idx]-actual[idx-1])
                        tolerance = max(.05, spacing) if exact < .05 else .05
                        passed = np.isfinite(measured) and abs(measured-exact) <= tolerance
                    else:
                        spacing, tolerance = np.nan, .05
                        passed = np.isnan(measured)
                    ci = bootstrap[f"phi_{kind}_{level}"]
                    row = {"seed": seed, "rho": rho, "d": cfg.d, "R": cfg.R,
                           "sigma": cfg.sigma, "m_norm": b, "Lambda": b*b+cfg.sigma**2,
                           "covariance_prediction": covariance_time, "kind": kind, "level": level,
                           "exact_crossing": exact, "measured_crossing": measured,
                           "crossing_absent_exact": not np.isfinite(exact),
                           "crossing_absent_measured": not np.isfinite(measured),
                           "exact_covariance_offset": exact-covariance_time,
                           "measured_covariance_offset": measured-covariance_time,
                           "ci95_low": ci["ci95"][0], "ci95_high": ci["ci95"][1],
                           "bootstrap_valid": ci["valid_resamples"], "local_grid_spacing": spacing,
                           "tolerance": tolerance, "pass": bool(passed)}
                    rows.append(row)
                    checks.append({"name": f"{tag}_{kind}_crossing_{level}", **row})
            curves.append(curve)
            print(f"Part A seed={seed} rho={rho:g}: "
                  f"max errors sign={np.max(abs(domain.phi_sign-domain.exact_sign)):.5f} "
                  f"latent={np.max(abs(domain.phi_latent-domain.exact_latent)):.5f}; "
                  f"{time.perf_counter()-started:.1f}s", flush=True)
            pd.DataFrame(rows).to_csv(out / "gate1_PartA.csv", index=False, na_rep="NaN")
            pd.concat(curves).to_csv(out / "curves.csv", index=False, na_rep="NaN")
    return pd.DataFrame(rows), pd.concat(curves), checks


def _part_b(cfg: Gate1Config, out: Path, config_hash: str) -> tuple[pd.DataFrame, list, dict]:
    """Measure collapse on empirical scores; fit both requested reference laws separately."""
    rows, checks = [], []
    for seed in cfg.seeds:
        means, _, v, sample = gaussian_mixture(cfg.d, 0., cfg.part_b_R, cfg.part_b_sigma, seed)
        pool, _ = sample(max(cfg.part_b_K)+2048)
        training_pool, reference = pool[:max(cfg.part_b_K)], pool[max(cfg.part_b_K):]
        eps = reference_eps(reference)
        for K in cfg.part_b_K:
            started = time.perf_counter()
            tag = f"B_K{K}_seed{seed}"
            info_path = out / f"{tag}.json"
            if info_path.exists():
                info = json.loads(info_path.read_text(encoding="utf-8"))
                if info["config_hash"] != config_hash:
                    raise ValueError(f"resume config differs: {tag}")
                row = {key: (np.nan if value is None else value) for key, value in info["row"].items()}
            else:
                seed_everything(seed)
                # Nested K prefixes and the disjoint reference suffix share fixed geometry.
                training = training_pool[:K]
                points = torch.tensor(training, dtype=torch.float64, device=cfg.device)
                direction = torch.tensor(v, dtype=torch.float64, device=cfg.device)
                centre = torch.tensor(means.mean(0), dtype=torch.float64, device=cfg.device)
                score = EmpiricalScore(points)
                gen = torch.Generator(device=cfg.device).manual_seed(seed)
                clone_times = np.geomspace(.01, cfg.T, cfg.part_b_clone_times)
                df = speciation_curve_cloning(score, cfg.d, cfg.part_b_n_base, clone_times,
                    lambda x: ((x-centre) @ direction > 0).long(), train_points=points,
                    grid_N=cfg.grid_N, gen=gen, batch_size=cfg.part_b_n_base,
                    t_min=cfg.t_min, T=cfg.T, device=cfg.device)
                df["seed"], df["K"] = seed, K
                df.to_parquet(out / f"{tag}.parquet", index=False)
                curve = agreement_curve(df)
                curve["seed"], curve["K"] = seed, K
                curve.to_csv(out / f"{tag}_curve.csv", index=False, na_rep="NaN")
                x_T = torch.randn((1000, cfg.d), dtype=torch.float64, device=cfg.device, generator=gen)
                endpoints, _ = reverse_sde(score, x_T, time_grid(cfg.t_min, cfg.T, cfg.grid_N), gen)
                nearest_rms = torch.cdist(endpoints, points).min(1).values/np.sqrt(cfg.d)
                row = {"seed": seed, "K": K, "d": cfg.d, "sigma": cfg.part_b_sigma,
                       "eps": eps, "t_C_distance": t_collapse(df, eps),
                       "t_C_same_nn": t_collapse(df, method="same_nn", K=K),
                       "t_sign_075": t_half(curve, .75), "t_sign_0775": t_half(curve, .775),
                       "endpoint_max_rms": float(nearest_rms.max()),
                       "endpoint_memorized_fraction": float((nearest_rms < .01).double().mean()),
                       **collapse_predictions(K, cfg.d, cfg.part_b_sigma)}
                _json(info_path, {"seed": seed, "config_hash": config_hash, "row": row})
            rows.append(row)
            checks.append({"name": f"{tag}_endpoints", "seed": seed,
                           "max_rms": row["endpoint_max_rms"],
                           "pass": row["endpoint_memorized_fraction"] == 1.})
            print(f"Part B seed={seed} K={K}: tC distance={row['t_C_distance']:.4f} "
                  f"same_nn={row['t_C_same_nn']:.4f}; {time.perf_counter()-started:.1f}s", flush=True)
            pd.DataFrame(rows).to_csv(out / "gate1_PartB.csv", index=False, na_rep="NaN")
    frame = pd.DataFrame(rows)
    aggregate = frame.groupby("K").mean(numeric_only=True)
    fits = {}
    for measured in ("t_C_distance", "t_C_same_nn"):
        for prediction in ("predicted_power", "predicted_biroli_eq10"):
            key = f"{measured}_vs_{prediction}"
            fits[key] = regression_check(aggregate[prediction].to_numpy(), aggregate[measured].to_numpy())
            checks.append({"name": key, "seed": cfg.seed, **fits[key]})
    sems = frame.groupby("K")[["t_C_distance", "t_C_same_nn"]].sem(ddof=1).add_suffix("_sem")
    aggregate = aggregate.drop(columns="seed").join(sems).reset_index()
    aggregate["seed"] = ";".join(map(str, cfg.seeds))
    aggregate.to_csv(out / "gate1_PartB_seed_summary.csv", index=False, na_rep="NaN")
    return frame, checks, fits


def _plots(out: Path, a: pd.DataFrame, curves: pd.DataFrame, b: pd.DataFrame) -> None:
    """Regenerate validation figures exclusively from saved numerical output."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    correlations = sorted(curves.rho.unique())
    fig, axes = plt.subplots(1, len(correlations), figsize=(17, 3.5), sharey=True)
    for ax, rho in zip(axes, correlations):
        grouped = curves[curves.rho == rho].groupby("t_clone")
        group = grouped.mean(numeric_only=True)
        seed_sem = grouped[["phi_sign", "phi_latent"]].sem(ddof=1)
        for kind, colour in (("sign", "#0072B2"), ("latent", "#D55E00")):
            ax.plot(group.index, group[f"exact_{kind}"], color=colour, label=f"exact {kind}")
            ax.errorbar(group.index, group[f"phi_{kind}"], yerr=seed_sem[f"phi_{kind}"],
                        fmt=".", ms=2, color=colour, alpha=.6)
        ax.set(xscale="log", xlabel="OU time", title=f"rho={rho:g}", ylim=(.47, 1.02))
    axes[0].set_ylabel("clone agreement")
    axes[-1].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "phi_sim_vs_exact.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7"]
    for colour, ((kind, level), group) in zip(palette, a.groupby(["kind", "level"])):
        mean = group.groupby("rho").mean(numeric_only=True)
        sem = group.groupby("rho").measured_crossing.sem(ddof=1)
        label = f"{kind}, level={level}"
        axes[0].plot(mean.index, mean.exact_crossing, "--", color=colour, alpha=.7)
        axes[0].errorbar(mean.index, mean.measured_crossing, yerr=sem,
                         marker="o", color=colour, label=label)
        axes[1].plot(mean.index, mean.exact_covariance_offset, "--", color=colour, alpha=.7)
        offset_sem = group.groupby("rho").measured_covariance_offset.sem(ddof=1)
        axes[1].errorbar(mean.index, mean.measured_covariance_offset,
                         yerr=offset_sem, marker="o", color=colour, label=label)
    axes[0].set(xlabel="rho", ylabel="crossing time")
    axes[1].set(xlabel="rho", ylabel="crossing - covariance prediction")
    axes[0].legend(fontsize=7)
    fig.suptitle("Dashed: exact; points and solid lines: simulation mean ± SEM", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "crossings_and_offsets.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    grouped = b.groupby("K")
    group = grouped.mean(numeric_only=True)
    sem = grouped[["t_C_distance", "t_C_same_nn"]].sem(ddof=1)
    for ax, prediction in zip(axes, ("predicted_power", "predicted_biroli_eq10")):
        for column, colour, label in (("t_C_distance", "#0072B2", "distance"),
                                      ("t_C_same_nn", "#D55E00", "same nearest atom")):
            fit = regression_check(group[prediction].to_numpy(), group[column].to_numpy())
            ax.errorbar(group[prediction], group[column], yerr=sem[column],
                        marker="o", linestyle="none", color=colour, label=label)
            xs = np.linspace(group[prediction].min(), group[prediction].max(), 50)
            ax.plot(xs, fit["intercept"]+fit["slope"]*xs, "--", color=colour,
                    label=f"slope={fit['slope']:.3f}, R²={fit['r_squared']:.3f}")
        ax.set(xlabel="Biroli Eq. 10 prediction" if prediction.endswith("eq10") else "Power-law prediction",
               ylabel="measured collapse time")
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_title("Eq.10: acceptance" if prediction.endswith("eq10") else "Alternative: diagnostic")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "empirical_collapse.png", dpi=180)
    plt.close(fig)


def main() -> int:
    """Execute speciation check only, persisting all results even when the gate fails."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/speciation_check.yaml")
    parser.add_argument("--seed", type=int, default=None, help="master/report seed; per-run seeds stay in config")
    parser.add_argument("--reassess", action="store_true",
                        help="apply approved Eq.10 policy to completed output, preserving original report")
    args = parser.parse_args()
    cfg = load_config(args.config, {"seed": args.seed} if args.seed is not None else None)
    torch.set_num_threads(1)
    seed_everything(cfg.seed)
    out = (ROOT / cfg.output).resolve()
    if not out.is_relative_to((ROOT / "results" / "diffusion").resolve()):
        raise ValueError("output must be inside results/diffusion")
    out.mkdir(parents=True, exist_ok=True)
    config_hash = hashlib.sha256(json.dumps(asdict(cfg), sort_keys=True).encode()).hexdigest()
    if args.reassess:
        return _reassess(out, config_hash)
    if (out / "gate1_report.json").exists():
        raise FileExistsError("completed speciation check report exists; refusing to overwrite")
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        status = subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT, text=True)
    except subprocess.CalledProcessError:
        commit, status = "unavailable", "unavailable"
    provenance = {"seed": cfg.seed, "config": cfg.to_dict(), "config_hash": config_hash,
                  "git_commit": commit, "git_worktree_dirty": bool(status.strip()),
                  "torch": torch.__version__, "device": cfg.device,
                  "part_a_projection": "exact closed class-axis reverse SDE; full-vector tests separate"}
    provenance["source_sha256"] = {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in [*sorted((ROOT / "diffusion_memory").glob("*.py")), Path(__file__).resolve(),
                     ROOT / "tests" / "test_diffusion_core.py", ROOT / "tests" / "test_cloning.py"]}
    _json(out / "config.json", provenance)
    roots = [{"seed": cfg.seed, "level": level, "u_star": latent_root(level),
              "minus_log_u_star": -np.log(latent_root(level))} for level in (.75, .775)]
    pd.DataFrame(roots).to_csv(out / "reference_roots.csv", index=False)
    started = time.perf_counter()
    a, curves, checks_a = _part_a(cfg, out, config_hash)
    b, checks_b, fits = _part_b(cfg, out, config_hash)
    checks = checks_a+checks_b
    passed = all(check["pass"] for check in checks)
    report = {**provenance, "gate1_pass": passed, "elapsed_seconds": time.perf_counter()-started,
              "part_a_pass": all(c["pass"] for c in checks_a),
              "part_b_pass": all(c["pass"] for c in checks_b), "checks": checks,
              "part_b_regressions": fits, "absent_crossings":
              a[a.crossing_absent_exact].to_dict(orient="records"),
              "policy": "all requested Part B fits must pass; no reference substitution",
              "outputs": ["gate1_PartA.csv", "curves.csv", "gate1_PartB.csv",
                          "gate1_PartB_seed_summary.csv", "reference_roots.csv"]}
    report = apply_gate_policy(report)
    _json(out / "gate1_report.json", report)
    _plots(out, a, curves, b)
    return _print_report(report, out)


if __name__ == "__main__":
    raise SystemExit(main())
