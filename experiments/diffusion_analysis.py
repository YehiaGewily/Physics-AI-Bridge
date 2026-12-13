"""Prompt 4.10: every Part 4 statistic, LaTeX number macro and paper figure (F1-F7), from saved outputs only.

Inputs (all produced by code; nothing is typed by hand):
- results/diffusion/speciation_check/{curves.csv, gate1_PartA.csv, gate1_PartB.csv, gate1_report.json}
- results/diffusion/gaussian_mixture/{summary.csv, seed_summary.csv, transitions.csv, run_manifest.json} and per-run
  metrics.json / agreement_curve.csv (per-regime H3 entries, phi(t) for F4)
- results/diffusion/emnist_pairs/{summary.csv, seed_summary.csv, transitions.csv} (experiments/diffusion_aggregate.py --arm B)
- results/diffusion/diagnostics/gaussian_mixture_threshold_sensitivity/{band_summary.csv, variance_summary.csv}
- results/diffusion/diagnostics/emnist_pairs_tS_offset/summary.json (Gaussian and exact EmpiricalScore references)
- paper-only inputs (Step 5.2 closure): configs/{armA,armB}.yaml, every Mixtures/B run config.json and
  metrics.json (optimizer steps, hyperparameters), results/diffusion/speciation_check/reference_roots.csv,
  results/diffusion/baseline_check/seed_summary.csv, results/diffusion/emnist_pairs/classifiers/summary.csv,
  results/diffusion/emnist_pairs/pilot_E_R_K256_seed0/pilot_report.json,
  results/diffusion/diagnostics/gaussian_mixture_threshold_sensitivity/controls.csv

Outputs: results/diffusion/analysis/{stats.json, numbers.tex, F1..F7 .pdf/.png}

Uncertainty for between-model claims resamples whole seeds (all levels of one seed together); within-model
H3 differences are paired per model, and their CIs also resample whole seeds.

Usage: python experiments/diffusion_analysis.py --seed 0
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diffusion_memory.paths import resolve_result_path
from diffusion_memory.metrics import _first_K_crossing, nearest_neighbours  # noqa: E402

OUT = ROOT/"results/diffusion/analysis"
LEVEL = .775
PAIR_ORDER = ["O/V", "T/X", "E/R"]
PAIR_CLASSES = {"O/V": ("O", "V"), "T/X": ("T", "X"), "E/R": ("E", "R")}
ARM_B_FIXED_TAU_GRID = (0.412, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 2.80, 3.0, 3.5, 4.0, 5.0, 6.0)
POLICIES = ("pham_full", "rms01", "provisional")
POLICY_PREFIX = {"pham_full": "pham_full", "rms01": "rms01_full", "provisional": "provisional"}
POLICY_LABEL = {"pham_full": r"Pham, pair $\tau_M$ (prereg.)", "rms01": r"Pham, $L_2=2.80$",
                "provisional": r"$d_1/d_2<1/3$"}
# Okabe-Ito colour-blind safe palette.
OI = {"black": "#000000", "orange": "#E69F00", "sky": "#56B4E9", "green": "#009E73", "yellow": "#F0E442",
      "blue": "#0072B2", "vermillion": "#D55E00", "purple": "#CC79A7", "grey": "#999999"}
LEVEL_COLOURS = [OI["blue"], OI["orange"], OI["green"], OI["vermillion"], OI["purple"]]
COL_W, FULL_W = 3.25, 6.75  # legacy widths (inches); the paper figures use PRINT_WIDTH_IN
# Figures are drawn at the width they are printed at (papers/research/main.tex includes them with
# width = fraction * \linewidth; \linewidth = 5.5 in for the ICLR style), so font sizes in points are print sizes.
LINEWIDTH_IN = 5.5
PRINT_FRACTION = {"F1": .82, "F2": .72, "F3": .86, "F4": .6, "F5": .76, "F6": .64, "F7": 1.0}
PRINT_WIDTH_IN = {name: LINEWIDTH_IN*fraction for name, fraction in PRINT_FRACTION.items()}
MIN_FONT_PT = 6.0

_DIGITS = ["Zero", "One", "Two", "Three", "Four", "Five", "Six", "Seven", "Eight", "Nine"]


# ----------------------------------------------------------------------------------------------- statistics
def _ols(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Least-squares (slope, intercept); NaN if any y is NaN."""
    if not np.isfinite(y).all():
        return float("nan"), float("nan")
    slope, intercept = np.polyfit(np.asarray(x, float), np.asarray(y, float), 1)
    return float(slope), float(intercept)


def _quantile_ci(values: np.ndarray) -> list[float]:
    """2.5/97.5% quantiles; censored (NaN) if any resample lacks an estimate, as in diffusion_aggregate."""
    values = np.asarray(values, float)
    return np.quantile(values, [.025, .975]).tolist() if np.isfinite(values).all() else [float("nan")]*2


def max_relative_change_pct(values) -> float:
    """(max - min) / min in percent: the largest relative spread of positive values (e.g. pooled K* over rho)."""
    v = np.asarray(values, float)
    if v.size == 0 or not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError("need finite positive values")
    return float(100*(v.max()-v.min())/v.min())


def endpoint_relative_change_pct(values) -> float:
    """100 * (last - first) / first: the signed change between the first and last level (e.g. rho = 0 -> 0.9)."""
    v = np.asarray(values, float)
    if v.size < 2 or not np.isfinite(v).all() or (v <= 0).any():
        raise ValueError("need at least two finite positive values")
    return float(100*(v[-1]-v[0])/v[0])


def t_critical(level: float, df: int) -> float:
    """Two-sided Student-t critical value t_{(1+level)/2, df}.

    scipy.stats.t.ppf is accurate only to ~3e-10 for small df (e.g. 4.302652729696 vs the exact 4.302652729749 at
    df = 2), so its value is polished with Newton steps on the CDF.
    """
    from scipy import stats as sps
    q = 1-(1-level)/2
    crit = float(sps.t.ppf(q, df))
    for _ in range(3):
        crit -= float((sps.t.cdf(crit, df)-q)/sps.t.pdf(crit, df))
    return crit


def t_interval(values, level: float = .95) -> dict:
    """Student-t interval over seeds: mean +- t_{(1+level)/2, n-1} * SEM, SEM = std(ddof=1)/sqrt(n).

    Censored (NaN interval, excludes_zero False) if any value is non-finite or n < 2. This is the interval the
    3-seed paper reports in place of a whole-seed bootstrap, which for n = 3 is just the per-seed min-max range.
    """
    v = np.asarray(values, float)
    n = int(v.size)
    out = {"values": v.tolist(), "n": n, "df": n-1, "level": float(level)}
    if n < 2 or not np.isfinite(v).all():
        nan = float("nan")
        return {**out, "mean": float(v.mean()) if n and np.isfinite(v).all() else nan, "sem": nan, "t_crit": nan,
                "half_width": nan, "low": nan, "high": nan, "excludes_zero": False}
    sem = float(v.std(ddof=1)/np.sqrt(n))
    crit = t_critical(level, n-1)
    mean = float(v.mean())
    low, high = mean-crit*sem, mean+crit*sem
    return {**out, "mean": mean, "sem": sem, "t_crit": crit, "half_width": crit*sem, "low": low, "high": high,
            "excludes_zero": bool(low > 0 or high < 0)}


def range_coverage_pct(n_seeds: int) -> float:
    """Nominal coverage (%) of the min-max range of n i.i.d. continuous draws for a new draw: 1 - 2 (1/2)^n.

    The whole-seed bootstrap interval with n = 3 seeds equals this range, so it covers 75%, not 95%.
    """
    return float(100*(1-2*0.5**int(n_seeds)))


def per_seed_kstar(table, K) -> np.ndarray:
    """K* of every seed: the first downward 0.5 crossing of that seed's memorized-fraction row, log-K interpolated.

    Uses diffusion_memory.metrics._first_K_crossing, exactly as estimate_K_star does for its ``per_seed`` field.
    """
    K = np.asarray(K, float)
    return np.array([_first_K_crossing(K, np.asarray(row, float)) for row in np.asarray(table, float)])


def kstar_slope_per_seed(curves: dict, K, x: dict) -> list[float]:
    """OLS slope of ln K* on x fitted separately to each seed (the ``beta_per_seed`` of kstar_slope_bootstrap)."""
    levels = list(curves)
    tables = [np.asarray(curves[level], float) for level in levels]
    xs = np.array([x[level] for level in levels], float)
    K = np.asarray(K, float)
    return [_ols(xs, np.log([_first_K_crossing(K, t[i]) for t in tables]))[0] for i in range(len(tables[0]))]


def add_t_interval(N: "Numbers", ci_name: str, mean_name: str | None, excl_name: str | None, interval: dict,
                   digits: int) -> None:
    """Emit a t-interval as the existing CI macro format, plus (optionally) its centre and a yes/no excludes-zero."""
    N.add_ci(ci_name, interval["low"], interval["high"], digits)
    if mean_name:
        N.add(mean_name, interval["mean"], digits)
    if excl_name:
        N.add_text(excl_name, "yes" if interval["excludes_zero"] else "no")


def spurious_band_summary(summary: pd.DataFrame, *, column: str, threshold: float = .1,
                          level_column: str = "d_shared") -> dict:
    """Seed-mean spurious fraction per level: peak (value, K, seed SEM there), value at the largest K, 10% band.

    The band is the set of K whose seed-mean fraction is strictly above ``threshold`` (the definition of
    experiments/diffusion_aggregate.policy_transitions: ``spur.mean(0) > .1``).
    """
    out = {}
    for level, group in summary.groupby(level_column, sort=True):
        table = group.pivot(index="seed", columns="K", values=column).sort_index(axis=1)
        K = table.columns.to_numpy(float)
        values = table.to_numpy(float)
        mean = values.mean(0)
        sem = values.std(0, ddof=1)/np.sqrt(len(values)) if len(values) > 1 else np.full(len(K), np.nan)
        j = int(np.argmax(mean))
        band = K[mean > threshold]
        out[str(int(level))] = {
            "n_seeds": int(len(values)), "threshold": float(threshold), "peak_mean": float(mean[j]),
            "peak_K": int(K[j]), "peak_sem": float(sem[j]), "top_K": int(K[-1]), "top_mean": float(mean[-1]),
            "top_sem": float(sem[-1]), "peak_exceeds_threshold": bool(mean[j] > threshold),
            "top_exceeds_threshold": bool(mean[-1] > threshold), "has_band": bool(len(band)),
            "band_K_range": [float(band[0]), float(band[-1])] if len(band) else None}
    return out


def pilot_memorization(B: pd.DataFrame, pilot: dict) -> dict:
    """Memorized fraction (Pham pair-tau_M labels and provisional d1/d2 labels) of the pilot run's grid twin vs the pilot.

    The grid twin is the Letters run with the pilot's pair, K and seed (10k steps); the pilot trained 60k steps.
    """
    pair = str(pilot.get("pair", "E_R")).replace("_", "/")
    rows = B[(B.pair == pair) & (B.K == pilot["K"]) & (B.seed == pilot["seed"])]
    if len(rows) != 1:
        raise ValueError(f"expected exactly one grid run for {pair} K={pilot['K']} seed={pilot['seed']}, got {len(rows)}")
    row = rows.iloc[0]
    return {"pair": pair, "K": int(pilot["K"]), "seed": int(pilot["seed"]),
            "grid_pham_full": float(row.pham_full_memorized_fraction),
            "grid_provisional": float(row.provisional_memorized_fraction),
            "pilot_pham_full": float(pilot["pham_full_memorized_fraction"]),
            "pilot_provisional": float(pilot["provisional_memorized_fraction"])}


def seed_level_gap_summary(per_run: pd.DataFrame, *, pairs, seed_column: str, references: dict) -> dict:
    """Per pair, the gap t_S(trained) - reference averaged over K within each training seed, then over seeds.

    ``references`` maps a gap name to a per_run column. Result[pair][name] has per_seed values (seed order), mean,
    SEM (std ddof=1 / sqrt(n seeds)) and run-level counts; Result["all"][name] pools every pair (per-seed mean
    over all that seed's runs) and counts runs with gap > 0. Runs of one seed share data subsets, so only the
    seed-level numbers are independent replicates.
    """
    def block(frame: pd.DataFrame, column: str) -> dict:
        gap = frame.t_S_classifier-frame[column]
        by_seed = gap.groupby(frame[seed_column]).mean().sort_index()
        v = by_seed.to_numpy(float)
        return {"seeds": [int(s) for s in by_seed.index], "per_seed": v.tolist(), "mean": float(v.mean()),
                "sem": float(v.std(ddof=1)/np.sqrt(len(v))) if len(v) > 1 else float("nan"),
                "n_runs": int(len(gap)), "n_runs_positive": int((gap > 0).sum()), "n_runs_negative": int((gap < 0).sum())}
    out = {p: {name: block(per_run[per_run.pair == p], col) for name, col in references.items()} for p in pairs}
    pooled = per_run[per_run.pair.isin(list(pairs))]
    out["all"] = {name: block(pooled, col) for name, col in references.items()}
    return out


def regime_t_C_by_eps(clones: pd.DataFrame, *, eps_ref: float, scales, regimes) -> dict:
    """t_C (distance definition, diffusion_memory.metrics.t_collapse) of each regime's bases at eps = scale * eps_ref.

    Scale 1 is the stored per-regime t_C_distance; other scales reuse the same saved clone trajectories.
    """
    from diffusion_memory.metrics import t_collapse
    out = {}
    for regime in regimes:
        selected = clones[clones.regime == regime]
        out[regime] = {float(s): (t_collapse(selected, float(s)*eps_ref) if len(selected) else float("nan"))
                       for s in scales}
    return out


def delta_t_C_by_eps(per_model: list, *, scales) -> dict:
    """{scale: array of (generalized - memorized) t_C over models}; NaN when either regime has no collapse time."""
    return {float(s): np.array([m[float(s)]["generalized"]-m[float(s)]["memorized"] for m in per_model], float)
            for s in scales}


def delta_sign_counts(delta) -> dict:
    """Counts of negative / zero / positive differences among the finite ones, plus the mean of the finite ones."""
    d = np.asarray(delta, float)
    finite = np.isfinite(d)
    return {"n_models": int(d.size), "n_finite": int(finite.sum()), "n_nan": int((~finite).sum()),
            "n_negative": int((d[finite] < 0).sum()), "n_zero": int((d[finite] == 0).sum()),
            "n_positive": int((d[finite] > 0).sum()),
            "mean": float(d[finite].mean()) if finite.any() else float("nan")}


def sci_tex(value: float) -> str:
    """Exact LaTeX scientific notation: 3e-4 -> 3\\times10^{-4}; a mantissa of 1 is dropped (10^{-5})."""
    value = float(value)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("sci_tex needs a positive finite value")
    exponent = math.floor(math.log10(value))
    mantissa = value/10**exponent
    if mantissa >= 10-1e-9:  # guard log10 rounding just below a power of ten
        mantissa, exponent = mantissa/10, exponent+1
    text = f"{mantissa:.6g}"
    body = f"10^{{{exponent}}}" if text == "1" else f"{text}\\times10^{{{exponent}}}"
    return f"\\ensuremath{{{body}}}"


def tex_text(text: str) -> str:
    """Make a plain string safe in LaTeX text mode (underscores only; no other specials occur here)."""
    return str(text).replace("_", "\\_")


def gate1_summary(report: dict) -> dict:
    """Maxima over the required speciation-check tests: curve errors, crossing errors (present crossings only), Eq. 10 fits."""
    req = [c for c in report["checks"] if c.get("required_for_gate")]
    curves = [c["max_abs_error"] for c in req if c["name"].endswith("_curve")]
    crossings = [abs(c["measured_crossing"]-c["exact_crossing"]) for c in req
                 if "_crossing_" in c["name"] and not c.get("crossing_absent_exact")
                 and c.get("exact_crossing") is not None and c.get("measured_crossing") is not None]
    reg = report["part_b_regressions"]
    dist, nn = reg["t_C_distance_vs_predicted_biroli_eq10"], reg["t_C_same_nn_vs_predicted_biroli_eq10"]
    absent = report.get("absent_crossings") or []
    rhos = sorted({a["rho"] for a in absent})
    if len(rhos) > 1:
        raise ValueError("more than one correlation level without a crossing")
    return {"n_required": len(req), "n_required_pass": sum(bool(c["pass"]) for c in req),
            "max_curve_error": float(max(curves)), "max_crossing_error": float(max(crossings)),
            "eq10_slope_distance": dist["slope"], "eq10_r2_distance": dist["r_squared"],
            "eq10_slope_same_nn": nn["slope"], "eq10_r2_same_nn": nn["r_squared"],
            "absent_rho": rhos[0] if rhos else None, "absent": absent}


def latent_agreement_at_zero(m_norm: float, sigma: float) -> float:
    """Exact soft latent agreement at t = 0: f(a(0)) with a(0) = |m|/sigma (diffusion_memory.cloning)."""
    from diffusion_memory.cloning import speciation_curve_Quadrature_2GMM
    return speciation_curve_Quadrature_2GMM(0., m_norm, sigma)


def delta_sensitivity(bands: pd.DataFrame, *, delta_m: float, delta_s: float,
                      delta_m_values=(.05, .25)) -> dict:
    """Mixtures threshold sensitivity from band_summary.csv (full pool only).

    K_star_range: [min, max] over rho of the seed-mean-curve K* at each delta_m in delta_m_values (delta_s fixed);
    band_onset_delta_s: the smallest delta_s with a >10% band at the preregistered delta_m (any rho), and the
    [min, max] over rho of the peak spurious fraction there; low_delta_m_band_peak_range: peaks at the smallest
    delta_m_values entry with the preregistered delta_s, if it has a band.
    """
    full = bands[bands["pool"] == "full"]
    at = lambda dm, ds: full[np.isclose(full.delta_m_rms, dm) & np.isclose(full.delta_s_rms, ds)]
    k_range = {}
    for dm in delta_m_values:
        rows = at(dm, delta_s)
        if rows.empty:
            raise ValueError(f"no rows at delta_m={dm}")
        k_range[dm] = [float(rows.K_star_seed_mean_curve.min()), float(rows.K_star_seed_mean_curve.max())]
    pre = full[np.isclose(full.delta_m_rms, delta_m)]
    banded = sorted(pre[pre.band_exists.astype(bool)].delta_s_rms.unique())
    onset = float(banded[0]) if banded else None
    peak = at(delta_m, onset).max_spurious_seed_mean if onset is not None else None
    low = at(min(delta_m_values), delta_s)
    return {"delta_m": delta_m, "delta_s": delta_s, "K_star_range": k_range, "band_onset_delta_s": onset,
            "band_onset_peak_range": None if peak is None else [float(peak.min()), float(peak.max())],
            "low_delta_m_band_peak_range": [float(low.max_spurious_seed_mean.min()),
                                            float(low.max_spurious_seed_mean.max())]
            if low.band_exists.astype(bool).any() else None}


def kstar_slope_bootstrap(curves: dict, K: np.ndarray, x: dict, *, seed: int, n_boot: int = 1000) -> dict:
    """Fit ln K* = alpha + beta x across correlation levels, with a whole-seed bootstrap CI for beta.

    ``curves[level]`` is a (n_seeds, n_K) memorized-fraction table whose row i is seed i at every level.
    K* per level is the first crossing of 0.5 of the seed-mean curve, log-K interpolated
    (diffusion_memory.metrics._first_K_crossing, as in estimate_K_star). Each bootstrap draw resamples seed
    indices once and applies them to every level.
    """
    levels = list(curves)
    tables = [np.asarray(curves[level], float) for level in levels]
    n_seeds = {len(t) for t in tables}
    if len(n_seeds) != 1:
        raise ValueError("every level needs the same seeds")
    n_seeds = n_seeds.pop()
    K = np.asarray(K, float)
    xs = np.array([x[level] for level in levels], float)

    def fit(index):
        stars = np.array([_first_K_crossing(K, t[index].mean(0)) for t in tables])
        return _ols(xs, np.log(stars)), stars

    (beta, alpha), stars = fit(np.arange(n_seeds))
    rng = np.random.default_rng(seed)
    draws = np.array([fit(rng.integers(0, n_seeds, n_seeds))[0][0] for _ in range(n_boot)])
    per_seed = [fit(np.array([i]))[0][0] for i in range(n_seeds)]
    return {"beta": beta, "alpha": alpha, "ci95": _quantile_ci(draws),
            "valid_resamples": int(np.isfinite(draws).sum()), "n_boot": n_boot, "n_seeds": n_seeds,
            "bootstrap_seed": seed, "K_star_by_level": dict(zip(map(str, levels), stars.tolist())),
            "x_by_level": dict(zip(map(str, levels), xs.tolist())), "beta_per_seed": per_seed,
            "ci_excludes_zero": bool(np.isfinite(draws).all() and (np.all(np.quantile(draws, [.025, .975]) > 0)
                                                                   or np.all(np.quantile(draws, [.025, .975]) < 0)))}


def slope_bootstrap(values: np.ndarray, x: np.ndarray, *, seed: int, n_boot: int = 1000) -> dict:
    """OLS slope of the seed-mean of ``values`` (n_seeds, n_levels) on x, with a whole-seed bootstrap CI.

    A NaN (absent crossing) censors the point estimate and every resample containing that seed; it is never
    dropped.
    """
    values, x = np.asarray(values, float), np.asarray(x, float)
    n = len(values)
    slope, intercept = _ols(x, values.mean(0))
    rng = np.random.default_rng(seed)
    draws = np.array([_ols(x, values[rng.integers(0, n, n)].mean(0))[0] for _ in range(n_boot)])
    ci = _quantile_ci(draws)
    return {"slope": slope, "intercept": intercept, "ci95": ci, "valid_resamples": int(np.isfinite(draws).sum()),
            "n_boot": n_boot, "n_seeds": n, "bootstrap_seed": seed,
            "slope_per_seed": [_ols(x, v)[0] for v in values],
            "ci_excludes_zero": bool(np.isfinite(ci).all() and (ci[0] > 0 or ci[1] < 0))}


def paired_regime_differences(rows: pd.DataFrame, *, group: str, min_n: int = 30, seed: int,
                              n_boot: int = 1000) -> dict:
    """Generalized-minus-memorized t_S and t_C within the same model, where both labels have >= min_n bases.

    ``rows`` has one row per model with columns group, seed, K, {memorized,generalized}_{n_base,t_S,t_C}.
    Cells (group, K) report the mean over seeds, SEM (ddof=1) and a whole-seed bootstrap CI (NaN with one
    seed). ``pooled`` averages every qualifying model, resampling whole seeds.
    """
    ok = (rows.memorized_n_base >= min_n) & (rows.generalized_n_base >= min_n)
    models = rows.loc[ok, [group, "seed", "K", "memorized_n_base", "generalized_n_base", "memorized_t_S",
                           "generalized_t_S", "memorized_t_C", "generalized_t_C"]].copy()
    models["diff_t_S"] = models.generalized_t_S-models.memorized_t_S
    models["diff_t_C"] = models.generalized_t_C-models.memorized_t_C
    models = models.sort_values([group, "K", "seed"]).reset_index(drop=True)
    rng = np.random.default_rng(seed)
    cells = []
    for (level, K), cell in models.groupby([group, "K"], sort=True):
        entry = {group: level, "K": int(K), "n_seeds": len(cell), "seeds": ";".join(map(str, cell.seed))}
        index = rng.integers(0, len(cell), (n_boot, len(cell)))
        for column in ("diff_t_S", "diff_t_C", "memorized_t_S", "generalized_t_S"):
            v = cell[column].to_numpy(float)
            entry[column+"_mean"] = float(v.mean())
            entry[column+"_sem"] = float(v.std(ddof=1)/np.sqrt(len(v))) if len(v) > 1 else float("nan")
            low, high = _quantile_ci(v[index].mean(1)) if len(v) > 1 else [float("nan")]*2
            entry[column+"_ci_low"], entry[column+"_ci_high"] = low, high
        cells.append(entry)
    cells = pd.DataFrame(cells)
    seeds = sorted(models.seed.unique())
    pooled = {"n_models": len(models), "n_seeds": len(seeds), "bootstrap_seed": seed, "n_boot": n_boot}
    for column in ("diff_t_S", "diff_t_C"):
        by_seed = [models.loc[models.seed == s, column].to_numpy(float) for s in seeds]
        pooled[column+"_mean"] = float(models[column].mean()) if len(models) else float("nan")
        draws = [np.concatenate([by_seed[i] for i in rng.integers(0, len(seeds), len(seeds))]).mean()
                 for _ in range(n_boot)] if len(seeds) > 1 else []
        pooled[column+"_ci95"] = _quantile_ci(draws) if len(draws) else [float("nan")]*2
        pooled[column+"_n_negative"] = int((models[column] < 0).sum())
    spurious = int((rows.get("spurious_n_base", pd.Series(0, index=rows.index)) >= min_n).sum())
    return {"min_n": min_n, "models": models, "cells": cells, "pooled": pooled,
            "spurious_models_with_n_base_ge_min": spurious}


def h3_seed_mean_intervals(models: pd.DataFrame) -> dict:
    """Student-t intervals of the H3 differences over the seeds: per-seed mean over that seed's qualifying models.

    ``models`` is the ``models`` frame of paired_regime_differences (columns seed, diff_t_S, diff_t_C). Each seed
    contributes one value (the mean difference over its qualifying models, in seed order); the interval is
    t_interval of those values, so it is centred on the mean of the per-seed means (which differs from the pooled
    mean over models when seeds have different numbers of qualifying models).
    """
    seeds = sorted(models.seed.unique())
    return {column: t_interval([float(models.loc[models.seed == s, column].mean()) for s in seeds])
            for column in ("diff_t_S", "diff_t_C")}


def band_entry(row: pd.Series) -> dict:
    """Spurious band at the preregistered 10% level, stated honestly, with the interior peak."""
    has = bool(row["has_band"])
    peak = float(row["spurious_peak_mean"])
    return {"band": "spurious band (>10%)" if has else "no >10% band",
            "band_K_range": [float(row["spurious_band_min_K"]), float(row["spurious_band_max_K"])] if has else None,
            "K_spur": int(row["K_spur"]), "spurious_peak_mean": peak,
            "spurious_peak_sem": float(row["spurious_peak_sem"]),
            "spurious_at_smallest_K": float(row["spurious_edge_min_K_mean"]),
            "spurious_at_largest_K": float(row["spurious_edge_max_K_mean"]),
            "interior_peak": bool(peak > row["spurious_edge_min_K_mean"] and peak > row["spurious_edge_max_K_mean"])}


def shared_subspace_summary(report: dict, summary: pd.DataFrame, transitions: pd.DataFrame,
                            null_rates: pd.DataFrame) -> dict:
    """Summarize the 63-run shared-subspace MLP control and verify internal consistency."""
    n_runs = int(report["n_runs"])
    if n_runs != len(summary):
        raise RuntimeError(f"shared-subspace report n_runs={n_runs} != summary rows {len(summary)}")
    seeded = report["seeded_transitions"]
    n_seeds = int(seeded["n_seeds"])
    by_ds_list = sorted(seeded["by_d_shared"], key=lambda r: int(r["d_shared"]))
    d_shared_values = [int(r["d_shared"]) for r in by_ds_list]
    if len(d_shared_values) < 2:
        raise ValueError("need at least two d_shared levels")
    pr_vals = summary["per_class_pr"].unique()
    if len(pr_vals) != 1:
        raise RuntimeError(f"shared-subspace per_class_pr differs across runs: {pr_vals!r}")
    per_class_pr = float(pr_vals[0])
    # Infer d_sub from union_rank = 2 * d_sub - d_shared and verify every row.
    d_sub_vals = ((summary["union_rank"] + summary["d_shared"]) // 2).unique()
    if len(d_sub_vals) != 1 or not ((2 * d_sub_vals[0] - summary["d_shared"]) == summary["union_rank"]).all():
        raise RuntimeError("shared-subspace union_rank != 2*d_sub - d_shared")
    d_sub = int(d_sub_vals[0])
    union_ranks = {str(ds): int(2 * d_sub - ds) for ds in d_shared_values}

    # Verify transitions.csv agrees with report.json pooled K*.
    tr_idx = transitions.set_index("d_shared")
    for entry in by_ds_list:
        ds = int(entry["d_shared"])
        for pol in ("pham_full", "provisional"):
            if not math.isclose(float(entry[pol]["pooled"]), float(tr_idx.loc[ds, f"K_star_{pol}"]), rel_tol=1e-9):
                raise RuntimeError(f"shared-subspace transitions.csv disagrees with report.json at d_shared={ds}, {pol}")

    out: dict = {
        "n_runs": n_runs,
        "n_seeds": n_seeds,
        "d_sub": d_sub,
        "d_shared_values": d_shared_values,
        "union_ranks": union_ranks,
        "per_class_pr": per_class_pr,
    }
    for pol in ("pham_full", "provisional"):
        k_star = {
            str(int(e["d_shared"])): {
                "pooled": float(e[pol]["pooled"]),
                "ci95": [float(e[pol]["ci95"][0]), float(e[pol]["ci95"][1])],
                "seed_mean": float(e[pol]["seed_mean"]),
                "seed_sem": float(e[pol]["seed_sem"]),
            }
            for e in by_ds_list
        }
        k_first = k_star[str(d_shared_values[0])]["pooled"]
        k_last = k_star[str(d_shared_values[-1])]["pooled"]
        b = seeded["beta_vs_d_shared"][pol]
        out[pol] = {
            "K_star": k_star,
            "rel_increase_pct": float(100.0 * (k_last - k_first) / k_first),
            "beta_vs_d_shared": {
                "beta": float(b["beta"]),
                "ci95": [float(b["ci95"][0]), float(b["ci95"][1])],
                "ci_excludes_zero": bool(b["ci_excludes_zero"]),
            },
        }
    # K=2048 active variance preservation by d_shared (seed mean +/- SEM).
    k2048 = summary[summary["K"] == 2048]
    if k2048.empty:
        raise ValueError("shared-subspace summary has no K=2048 rows")
    act_by_ds = {}
    for ds in d_shared_values:
        vals = k2048.loc[k2048["d_shared"] == ds, "active_var_ratio"].to_numpy(float)
        act_by_ds[str(ds)] = {
            "mean": float(vals.mean()),
            "sem": float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else float("nan"),
        }
    act_means = [act_by_ds[str(ds)]["mean"] for ds in d_shared_values]
    out["k2048_active_var_ratio"] = act_by_ds
    out["k2048_active_var_ratio_range"] = [float(min(act_means)), float(max(act_means))]
    # K=1024 final-1k mean DSM loss by d_shared.
    k1024 = summary[summary["K"] == 1024]
    if k1024.empty:
        raise ValueError("shared-subspace summary has no K=1024 rows")
    dsm_by_ds = {}
    for ds in d_shared_values:
        vals = k1024.loc[k1024["d_shared"] == ds, "final_1000_mean_dsm_loss"].to_numpy(float)
        dsm_by_ds[str(ds)] = {
            "mean": float(vals.mean()),
            "sem": float(vals.std(ddof=1) / np.sqrt(len(vals))) if len(vals) > 1 else float("nan"),
        }
    out["k1024_dsm_loss"] = dsm_by_ds
    # 10D fresh-sample null spurious rate at 0.1 RMS.
    null_vals = null_rates["null_spurious_0.100"].to_numpy(float)
    if not np.allclose(null_vals, null_vals[0], atol=1e-12):
        raise RuntimeError(f"null_spurious_0.100 varies across null_rates.csv: {np.unique(null_vals)!r}")
    out["null_spurious_rate_0100"] = float(null_vals[0])
    return out


def armb_calibration_provenance(refs: dict[str, dict]) -> dict:
    """Verify Letters histogram calibration metadata (bin 3, 0.01 RMS jitter, 128 bins) and extract edges."""
    by_pair = {}
    for pair in PAIR_ORDER:
        ref = refs[pair]
        sel_bin = int(ref["selected_bin"])
        jitter = float(ref["near_copy_jitter_rms"])
        ho = np.asarray(ref["held_out_counts"], dtype=int)
        edges = np.asarray(ref["edges"], dtype=float)
        if sel_bin != 3:
            raise RuntimeError(f"Letters {pair}: expected selected_bin == 3, got {sel_bin}")
        if not math.isclose(jitter, 0.01, rel_tol=0.0, abs_tol=1e-12):
            raise RuntimeError(f"Letters {pair}: expected near_copy_jitter_rms == 0.01, got {jitter}")
        if len(ho) != 128 or len(edges) != 129:
            raise RuntimeError(f"Letters {pair}: expected 128 bins (129 edges), got {len(ho)} / {len(edges)}")
        nz = np.flatnonzero(ho > 0)
        if len(nz) == 0:
            raise RuntimeError(f"Letters {pair}: no non-zero held-out histogram counts")
        first_bin = int(nz[0])
        by_pair[pair] = {
            "tau_M": float(ref["tau_M"]),
            "max_edge": float(edges[-1]),
            "earliest_held_out_bin": first_bin,
            "earliest_held_out_edge": float(edges[first_bin]),
            "earliest_held_out_bin_upper": float(edges[first_bin + 1]),
        }
    return {
        "selected_bin": 3,
        "n_bins": 128,
        "near_copy_jitter_rms": 0.01,
        "by_pair": by_pair,
    }


def bimodal_valley_l2(distances: np.ndarray, *, bin_width: float = 0.5, max_edge: float = 15.0,
                      near_max: float = 2.0, far_min: float = 5.0) -> dict:
    """Locate the histogram valley between the near-copy mode (< near_max) and far mode (>= far_min)."""
    vals = np.asarray(distances, dtype=float)
    edges = np.arange(0.0, max_edge + bin_width / 2.0, bin_width)
    counts, _ = np.histogram(vals, edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    near_idx = np.flatnonzero(centers < near_max)
    far_idx = np.flatnonzero(centers >= far_min)
    if len(near_idx) == 0 or len(far_idx) == 0:
        raise ValueError("empty near or far histogram range")
    i_near = int(near_idx[int(np.argmax(counts[near_idx]))])
    i_far = int(far_idx[int(np.argmax(counts[far_idx]))])
    if i_far <= i_near + 1:
        raise ValueError("no interior bins between near and far modes")
    i_val = i_near + 1 + int(np.argmin(counts[i_near + 1:i_far]))
    return {
        "near_mode_L2": float(centers[i_near]),
        "valley_L2": float(centers[i_val]),
        "far_mode_L2": float(centers[i_far]),
        "valley_count": int(counts[i_val]),
        "bin_width": float(bin_width),
    }


def armb_fixed_tau_sweep(d1_by_run: dict[tuple[str, int, int], np.ndarray], *, pairs=PAIR_ORDER,
                         seeds=(0, 1, 2), grid=(64, 256, 512, 1024, 4096),
                         tau_grid=ARM_B_FIXED_TAU_GRID) -> dict:
    """Evaluate pooled K* across pairs at every fixed L2 threshold tau_M and check O/V > T/X > E/R ordering."""
    K_arr = np.asarray(grid, dtype=float)
    rows = []
    for tau in tau_grid:
        row: dict = {"tau_L2": float(tau)}
        k_stars = []
        for p in pairs:
            tag = p.replace("/", "")
            curves = np.array([[(np.asarray(d1_by_run[(p, s, K)], float) <= tau).mean() for K in grid]
                               for s in seeds], dtype=float)
            pooled = float(_first_K_crossing(K_arr, curves.mean(0)))
            per_seed = np.array([_first_K_crossing(K_arr, c) for c in curves], dtype=float)
            row[f"K_star_{tag}"] = pooled
            row[f"K_star_{tag}_seed_mean"] = float(per_seed.mean())
            row[f"K_star_{tag}_seed_sem"] = (float(per_seed.std(ddof=1) / np.sqrt(len(per_seed)))
                                             if len(per_seed) > 1 else float("nan"))
            k_stars.append(pooled)
        row["monotone_decreasing"] = bool(np.isfinite(k_stars).all() and np.all(np.diff(k_stars) < 0))
        rows.append(row)
    mono_taus = [r["tau_L2"] for r in rows if r["monotone_decreasing"]]
    non_mono_taus = [r["tau_L2"] for r in rows if not r["monotone_decreasing"]]
    ge075 = [r for r in rows if r["tau_L2"] >= 0.75 - 1e-12]
    le050 = [r for r in rows if r["tau_L2"] <= 0.50 + 1e-12]
    return {
        "tau_grid": [float(t) for t in tau_grid],
        "rows": rows,
        "n_taus": len(rows),
        "n_monotone_taus": len(mono_taus),
        "monotone_taus": mono_taus,
        "non_monotone_taus": non_mono_taus,
        "monotone_min_tau_L2": float(min(mono_taus)) if mono_taus else float("nan"),
        "monotone_max_tau_L2": float(max(mono_taus)) if mono_taus else float("nan"),
        "non_monotone_max_tau_L2": float(max(non_mono_taus)) if non_mono_taus else float("nan"),
        "all_ge_075_monotone": bool(len(ge075) > 0 and all(r["monotone_decreasing"] for r in ge075)),
        "all_le_050_non_monotone": bool(len(le050) > 0 and all(not r["monotone_decreasing"] for r in le050)),
    }


def pair_complexity_metrics(X: np.ndarray, y: np.ndarray, class_names: tuple[str, str] | list[str]) -> dict:
    """Pooled PR, 90%-variance PCA dimension, per-letter PR, and within-class median 1-NN L2 distance."""
    flat = np.asarray(X, dtype=np.float64).reshape(len(X), -1)
    labels = np.asarray(y)
    Xc = flat - flat.mean(0, keepdims=True)
    cov = (Xc.T @ Xc) / len(flat)
    eig = np.maximum(np.linalg.eigvalsh(cov)[::-1], 0.0)
    total_var = float(eig.sum())
    if total_var <= 0:
        raise ValueError("zero variance in pair_complexity_metrics")
    pooled_pr = float(total_var ** 2 / np.square(eig).sum())
    pca90_dim = int(np.searchsorted(np.cumsum(eig) / total_var, 0.90) + 1)

    letter_pr = {}
    letter_med_nn = {}
    all_within_nn = []
    for ci, name in enumerate(class_names):
        sub = flat[labels == ci]
        if len(sub) < 2:
            raise ValueError(f"class {name!r} has fewer than 2 samples")
        sc = sub - sub.mean(0, keepdims=True)
        seig = np.maximum(np.linalg.eigvalsh((sc.T @ sc) / len(sub)), 0.0)
        letter_pr[str(name)] = float(seig.sum() ** 2 / np.square(seig).sum())
        d1, _ = nearest_neighbours(sub, sub, k=1, exclude_self=True)
        letter_med_nn[str(name)] = float(np.median(d1[:, 0]))
        all_within_nn.append(d1[:, 0])
    return {
        "n_samples": int(len(flat)),
        "pooled_pr": pooled_pr,
        "pca90_dim": pca90_dim,
        "within_class_median_nn_L2": float(np.median(np.concatenate(all_within_nn))),
        "letter_pr": letter_pr,
        "letter_median_nn_L2": letter_med_nn,
    }


# ---------------------------------------------------------------------------------------------- numbers.tex
def _word(part) -> str:
    text = f"{part:g}" if isinstance(part, (float, np.floating)) else str(part)
    out = []
    for ch in text:
        if ch.isdigit():
            out.append(_DIGITS[int(ch)])
        elif ch == ".":
            out.append("Point")
        elif ch == "-":
            out.append("Minus")
        elif ch.isalpha():
            out.append(ch)
    word = "".join(out)
    return word[:1].upper()+word[1:]


def macro_name(*parts) -> str:
    """A LaTeX-safe command name (letters only): digits become words, separators are dropped."""
    if not parts or not str(parts[0]):
        raise ValueError("empty macro name")
    first = _word(parts[0])
    first = str(parts[0])[0]+first[1:] if str(parts[0])[:1].isalpha() else first
    name = first+"".join(_word(p) for p in parts[1:])
    if not name or not name.isalpha() or not name.isascii():
        raise ValueError(f"invalid macro name from {parts!r}")
    return name


class Numbers:
    """Collect \\newcommand macros; every value is formatted from a computed number."""

    def __init__(self) -> None:
        self.entries: dict[str, str] = {}

    def _check(self, name: str) -> None:
        if not name or not name.isalpha() or not name.isascii():
            raise ValueError(f"macro names must be ASCII letters only: {name!r}")
        if name in self.entries:
            raise ValueError(f"duplicate macro {name}")

    @staticmethod
    def fmt(value: float, digits: int) -> str:
        value = float(value)
        if not math.isfinite(value):
            raise ValueError("non-finite value in numbers.tex")
        text = f"{value:.{digits}f}"
        return text[1:] if text.startswith("-") and float(text) == 0 else text

    def add(self, name: str, value: float, digits: int) -> None:
        self._check(name)
        text = self.fmt(value, digits)
        self.entries[name] = f"\\ensuremath{{{text}}}" if text.startswith("-") else text

    def add_pm(self, name: str, mean: float, sem: float, digits: int) -> None:
        self._check(name)
        self.entries[name] = f"\\ensuremath{{{self.fmt(mean, digits)} \\pm {self.fmt(sem, digits)}}}"

    def add_ci(self, name: str, low: float, high: float, digits: int) -> None:
        self._check(name)
        self.entries[name] = f"\\ensuremath{{[{self.fmt(low, digits)}, {self.fmt(high, digits)}]}}"

    def add_text(self, name: str, text: str) -> None:
        self._check(name)
        self.entries[name] = text

    def render(self, *, source: str) -> str:
        lines = [f"% Generated by {source}. Do not edit: rerun the script.",
                 "% Every value below is computed from saved Part 4 outputs (see stats.json -> sources)."]
        lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in self.entries.items()]
        return "\n".join(lines)+"\n"


# ------------------------------------------------------------------------------------------------- loading
def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT)).replace("\\", "/")
    except ValueError:  # an output directory outside the repository (tests)
        return str(path).replace("\\", "/")


def load_inputs(*, heavy: bool = True) -> dict:
    """Read every saved input; return frames plus the source list with hashes.

    ``heavy=False`` skips the Letters run-config scan and the EMNIST / samples.pt d1 rebuild (needed only for the
    statistics and macros, not for F1-F7), so figure code can be run quickly.
    """
    paths = {
        "armA_summary": ROOT/"results/diffusion/gaussian_mixture/summary.csv",
        "armA_seed_summary": ROOT/"results/diffusion/gaussian_mixture/seed_summary.csv",
        "armA_transitions": ROOT/"results/diffusion/gaussian_mixture/transitions.csv",
        "armA_manifest": ROOT/"results/diffusion/gaussian_mixture/run_manifest.json",
        "armB_summary": ROOT/"results/diffusion/emnist_pairs/summary.csv",
        "armB_seed_summary": ROOT/"results/diffusion/emnist_pairs/seed_summary.csv",
        "armB_transitions": ROOT/"results/diffusion/emnist_pairs/transitions.csv",
        "armA_bands": ROOT/"results/diffusion/diagnostics/gaussian_mixture_threshold_sensitivity/band_summary.csv",
        "armA_variance": ROOT/"results/diffusion/diagnostics/gaussian_mixture_threshold_sensitivity/variance_summary.csv",
        "armB_tS_offset": ROOT/"results/diffusion/diagnostics/emnist_pairs_tS_offset/summary.json",
        "gate1_curves": ROOT/"results/diffusion/speciation_check/curves.csv",
        "gate1_partA": ROOT/"results/diffusion/speciation_check/gate1_PartA.csv",
        "gate1_partB": ROOT/"results/diffusion/speciation_check/gate1_PartB.csv",
        "gate1_report": ROOT/"results/diffusion/speciation_check/gate1_report.json",
        "gate1_roots": ROOT/"results/diffusion/speciation_check/reference_roots.csv",
        "gate2_seed_summary": ROOT/"results/diffusion/baseline_check/seed_summary.csv",
        "armB_classifiers": ROOT/"results/diffusion/emnist_pairs/classifiers/summary.csv",
        "armB_ref_O_V": ROOT/"results/diffusion/emnist_pairs/classifiers/O_V_reference.json",
        "armB_ref_T_X": ROOT/"results/diffusion/emnist_pairs/classifiers/T_X_reference.json",
        "armB_ref_E_R": ROOT/"results/diffusion/emnist_pairs/classifiers/E_R_reference.json",
        "armB_pilot": ROOT/"results/diffusion/emnist_pairs/pilot_E_R_K256_seed0/pilot_report.json",
        "armA_controls": ROOT/"results/diffusion/diagnostics/gaussian_mixture_threshold_sensitivity/controls.csv",
        "ss_report": ROOT/"results/diffusion/diagnostics/shared_subspace_control/grid/report.json",
        "ss_summary": ROOT/"results/diffusion/diagnostics/shared_subspace_control/grid/summary.csv",
        "ss_transitions": ROOT/"results/diffusion/diagnostics/shared_subspace_control/grid/transitions.csv",
        "ss_null_rates": ROOT/"results/diffusion/diagnostics/shared_subspace_control/grid/null_rates.csv",
        "armA_config": ROOT/"configs/gaussian_mixture.yaml",
        "armB_config": ROOT/"configs/emnist_pairs.yaml",
        "armB_tS_offset_per_run": ROOT/"results/diffusion/diagnostics/emnist_pairs_tS_offset/per_run.csv"}
    import yaml
    data = {k: (json.loads(p.read_text()) if p.suffix == ".json" else
                yaml.safe_load(p.read_text()) if p.suffix == ".yaml" else pd.read_csv(p)) for k, p in paths.items()}
    data["sources"] = {k: {"path": _rel(p), "sha256": _sha(p)} for k, p in paths.items()}
    manifest = data["armA_manifest"]
    regime_rows = []
    curves = []
    for entry in manifest["runs"]:
        metrics = json.loads((ROOT/resolve_result_path(entry["path"])/"metrics.json").read_text())
        row = {"rho": entry["rho"], "seed": entry["seed"], "K": entry["K"]}
        for regime in ("memorized", "spurious", "generalized"):
            r = metrics["per_regime"].get(regime)
            row[f"{regime}_n_base"] = int(r["n_base"]) if r else 0
            row[f"{regime}_t_S"] = float(r["t_S_sign"]) if r else float("nan")
            row[f"{regime}_t_C"] = float(r["t_C_distance"]) if r else float("nan")
        for scale, value in metrics["collapse_sensitivity"].items():
            row[f"t_C_eps{scale}"] = value
        row["optimizer_steps"] = int(metrics["optimizer_steps"])
        run_config = json.loads((ROOT/resolve_result_path(entry["path"])/"config.json").read_text())
        row["config_json"] = json.dumps({k: v for k, v in run_config["config"].items() if k != "seed"}, sort_keys=True)
        row["d"] = int(run_config["d"])
        regime_rows.append(row)
        if entry["K"] == 2048:
            curve = pd.read_csv(ROOT/resolve_result_path(entry["path"])/"agreement_curve.csv")
            curve["rho"] = entry["rho"]
            curves.append(curve)
    data["armA_regimes"] = pd.DataFrame(regime_rows).sort_values(["rho", "seed", "K"]).reset_index(drop=True)
    data["armA_curves_K2048"] = pd.concat(curves, ignore_index=True)
    if not heavy:
        return data
    # Letters per-run training configs (hyperparameters must be identical across the 45 runs).
    b_configs = []
    for run in sorted((ROOT/"results/diffusion/emnist_pairs/grid").glob("*/seed*_K*/config.json")):
        cfg = json.loads(run.read_text())
        b_configs.append({k: cfg[k] for k in ("steps", "batch_size", "lr", "min_lr", "weight_decay", "ema_decay",
                                              "gradient_clip", "t_min", "T", "dtype")})
    data["armB_run_configs"] = pd.DataFrame(b_configs)
    data["sources"]["armB_run_configs"] = {"path": "results/diffusion/emnist_pairs/grid/<pair>/<run>/config.json",
                                           "n_runs": len(b_configs)}
    data["sources"]["armA_per_run"] = {"path": "results/diffusion/gaussian_mixture/<run>/metrics.json, agreement_curve.csv "
                                       "(paths in run_manifest.json)", "n_runs": len(manifest["runs"])}
    # Load EMNIST Balanced train pools once for Check 1 (hash-verified Letters d1) and Check 3 (pair complexity).
    import torch
    from diffusion_memory.data import load_emnist_letters, subsample_balanced
    emnist_root = str(ROOT/"data/emnist")
    emnist_pools: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    armb_d1_by_run: dict[tuple[str, int, int], np.ndarray] = {}
    n_samples_verified = 0
    B_sum = data["armB_summary"]
    seedsB = sorted(B_sum.seed.unique().tolist())
    gridB = sorted(B_sum.K.unique().tolist())
    for pair in PAIR_ORDER:
        classes = list(PAIR_CLASSES[pair])
        stem = "_".join(classes)
        pool, pool_y, _ = load_emnist_letters(classes, split="train", root=emnist_root, download=False)
        emnist_pools[pair] = (pool, pool_y)
        for s in seedsB:
            for K in gridB:
                run_dir = ROOT/"results/diffusion/emnist_pairs/grid"/stem/f"seed{s}_K{K}"
                m = json.loads((run_dir/"metrics.json").read_text())
                sub, _ = subsample_balanced(pool, pool_y, K, s)
                train = np.ascontiguousarray(sub.reshape(K, 784), dtype=np.float32)
                if hashlib.sha256(train.tobytes()).hexdigest() != m["identity"]["data_sha256"]:
                    raise RuntimeError(f"{run_dir}: rebuilt training subset does not match data_sha256")
                saved = torch.load(run_dir/"samples.pt", map_location="cpu", weights_only=False)
                samples = saved["samples"].numpy().astype(np.float64)
                d1, _ = nearest_neighbours(samples, train.astype(np.float64), k=1)
                armb_d1_by_run[(pair, int(s), int(K))] = d1[:, 0]
                n_samples_verified += 1
    data["emnist_pools"] = emnist_pools
    data["armB_d1_by_run"] = armb_d1_by_run
    data["sources"]["armB_samples"] = {"path": "results/diffusion/emnist_pairs/grid/<pair>/<run>/samples.pt (hash-verified against metrics.json data_sha256)",
                                       "n_runs": n_samples_verified}
    data["sources"]["emnist_balanced_train"] = {"path": "data/emnist (EMNIST Balanced train split, 2400 images/class)"}
    return data


# --------------------------------------------------------------------------------------------- the analysis
def _pivot(frame: pd.DataFrame, value: str, level_col: str, level, seeds, grid) -> np.ndarray:
    sub = frame[frame[level_col] == level]
    return sub.pivot(index="seed", columns="K", values=value).loc[seeds, grid].to_numpy(float)


def _pair_sort(frame: pd.DataFrame) -> pd.DataFrame:
    """Rows in PAIR_ORDER (O/V, T/X, E/R) and, where present, ascending K; stable."""
    keys = ["_o"]+(["K"] if "K" in frame else [])
    return (frame.assign(_o=frame.pair.map({p: i for i, p in enumerate(PAIR_ORDER)}))
            .sort_values(keys, kind="mergesort").drop(columns="_o").reset_index(drop=True))


def analyse(data: dict, *, seed: int, n_boot: int = 1000) -> tuple[dict, Numbers, dict]:
    """Compute stats.json content and the numbers.tex macros; return (stats, numbers, figure data)."""
    from experiments.diffusion_aggregate import policy_transitions

    N = Numbers()
    A, B = data["armA_summary"], data["armB_summary"]
    rhos = sorted(A.rho.unique())
    seedsA, gridA = sorted(A.seed.unique()), sorted(A.K.unique())
    seedsB, gridB = sorted(B.seed.unique()), sorted(B.K.unique())
    pair_x = _pair_sort(B.groupby("pair", as_index=False).first())[["pair", "binary_overlap", "centred_cosine",
                                                                     "overlap"]]
    q = dict(zip(pair_x.pair, pair_x.binary_overlap))
    cc = dict(zip(pair_x.pair, pair_x.centred_cosine))
    stats = {"seed": seed, "n_boot": n_boot, "level": LEVEL, "sources": data["sources"],
             "bootstrap_unit": "whole seeds (all correlation levels of a seed resampled together)",
             "arms": {"A": {"runs": len(A), "rho": rhos, "K": gridA, "seeds": seedsA,
                            "x": "rho = cosine between class means (d=50, R=3, sigma=0.5)"},
                      "B": {"runs": len(B), "pairs": PAIR_ORDER, "K": gridB, "seeds": seedsB,
                            "x_primary": "centred_cosine (cosine between centred class means, the analogue of "
                                         "rho; configs/emnist_pairs_letters.yaml)",
                            "x_secondary": "binary_overlap q (O/V 0.668 and T/X 0.673 are nearly tied)",
                            "binary_overlap": q, "centred_cosine": cc}}}
    N.add("NRunsArmA", len(A), 0)
    N.add("NRunsArmB", len(B), 0)
    N.add("NSeeds", len(seedsA), 0)
    N.add("NBoot", n_boot, 0)
    for p in PAIR_ORDER:
        N.add(macro_name("overlapQ", p), q[p], 3)
        N.add(macro_name("centredCos", p), cc[p], 3)
    rho_name = {r: macro_name("Rho", r)[3:] for r in rhos}  # "Zero", "ZeroPointFive", ...
    pair_name = {p: p.replace("/", "") for p in PAIR_ORDER}

    # ---------------------------------------------------------------- H1: K*, beta, spurious peaks
    h1 = {"armA": {}, "armB": {}}
    transA = policy_transitions(A, group="rho", policies=("pham_full", "provisional"), seed=seed, n_boot=n_boot)
    legacy = data["armA_transitions"].set_index("rho")
    for _, row in transA[transA.label_policy == "pham_full"].iterrows():
        if not np.isclose(row.K_star, legacy.loc[row.rho, "K_star"], rtol=1e-12):
            raise RuntimeError("Mixtures K* differs from results/diffusion/gaussian_mixture/transitions.csv")
    for policy in ("pham_full", "provisional"):
        rows = transA[transA.label_policy == policy].set_index("rho")
        curves = {r: _pivot(A, POLICY_PREFIX[policy]+"_memorized_fraction", "rho", r, seedsA, gridA) for r in rhos}
        beta = kstar_slope_bootstrap(curves, gridA, {r: r for r in rhos}, seed=seed, n_boot=n_boot)
        h1["armA"][policy] = {"K_star": {str(r): {"pooled": rows.loc[r, "K_star"],
                                                  "ci95": [rows.loc[r, "K_star_ci_low"], rows.loc[r, "K_star_ci_high"]],
                                                  "seed_mean": rows.loc[r, "K_star_seed_mean"],
                                                  "seed_sem": rows.loc[r, "K_star_seed_sem"]} for r in rhos},
                              "beta_ln_Kstar_vs_rho": beta,
                              "spurious": {str(r): band_entry(rows.loc[r]) for r in rhos}}
    for r in rhos:
        e = h1["armA"]["pham_full"]["K_star"][str(r)]
        N.add_pm(macro_name("KstarA", rho_name[r]), e["seed_mean"], e["seed_sem"], 1)
        N.add(macro_name("KstarPooledA", rho_name[r]), e["pooled"], 1)
        N.add_ci(macro_name("KstarCIA", rho_name[r]), *e["ci95"], 1)
        s = h1["armA"]["pham_full"]["spurious"][str(r)]
        N.add_pm(macro_name("SpurPeakA", rho_name[r]), s["spurious_peak_mean"], s["spurious_peak_sem"], 3)
        N.add(macro_name("KspurA", rho_name[r]), s["K_spur"], 0)
    bA = h1["armA"]["pham_full"]["beta_ln_Kstar_vs_rho"]
    N.add("BetaA", bA["beta"], 3)
    N.add_ci("BetaCIA", *bA["ci95"], 3)
    N.add_text("BandA", "no $>$10\\% band" if not any(v["band_K_range"] for v in
                                                    h1["armA"]["pham_full"]["spurious"].values()) else "band")

    transB = _pair_sort(data["armB_transitions"])
    for policy in POLICIES:
        rows = transB[transB.label_policy == policy].set_index("pair")
        curves = {p: _pivot(B, POLICY_PREFIX[policy]+"_memorized_fraction", "pair", p, seedsB, gridB)
                  for p in PAIR_ORDER}
        entry = {"description": rows.policy_description.iloc[0],
                 "K_star": {p: {"pooled": rows.loc[p, "K_star"], "ci95": [rows.loc[p, "K_star_ci_low"],
                                                                          rows.loc[p, "K_star_ci_high"]],
                                "seed_mean": rows.loc[p, "K_star_seed_mean"], "seed_sem": rows.loc[p, "K_star_seed_sem"]}
                            for p in PAIR_ORDER},
                 "beta_ln_Kstar_vs_binary_overlap": kstar_slope_bootstrap(curves, gridB, q, seed=seed, n_boot=n_boot),
                 "beta_ln_Kstar_vs_centred_cosine": kstar_slope_bootstrap(curves, gridB, cc, seed=seed, n_boot=n_boot),
                 "spurious": {p: band_entry(rows.loc[p]) for p in PAIR_ORDER},
                 "monotone_decreasing_in_overlap": bool(np.all(np.diff([rows.loc[p, "K_star"] for p in PAIR_ORDER]) < 0))}
        if policy == "provisional":
            entry["spurious_meaning"] = "classifier max probability < 0.7 (ambiguous class), not a duplicate"
        h1["armB"][policy] = entry
        pol = {"pham_full": "Pham", "rms01": "Rms", "provisional": "Prov"}[policy]
        for p in PAIR_ORDER:
            e = entry["K_star"][p]
            N.add_pm(macro_name("KstarB", pol, pair_name[p]), e["seed_mean"], e["seed_sem"], 1)
            N.add(macro_name("KstarPooledB", pol, pair_name[p]), e["pooled"], 1)
            N.add_ci(macro_name("KstarCIB", pol, pair_name[p]), *e["ci95"], 1)
            s = entry["spurious"][p]
            N.add_pm(macro_name("SpurPeakB", pol, pair_name[p]), s["spurious_peak_mean"], s["spurious_peak_sem"], 3)
            N.add(macro_name("KspurB", pol, pair_name[p]), s["K_spur"], 0)
        for xname, key in (("Q", "beta_ln_Kstar_vs_binary_overlap"), ("Cos", "beta_ln_Kstar_vs_centred_cosine")):
            N.add(macro_name("BetaB", pol, xname), entry[key]["beta"], 3)
            N.add_ci(macro_name("BetaCIB", pol, xname), *entry[key]["ci95"], 3)
    tau = B.groupby("pair").tau_M.first()
    for p in PAIR_ORDER:
        N.add(macro_name("TauM", pair_name[p]), tau[p], 3)
    N.add("RmsThresholdLtwo", B.rms01_threshold_L2.iloc[0], 2)
    N.add_text("BandB", "no $>$10\\% band" if not transB.has_band.any() else "band")
    h1["armB"]["any_band_any_policy"] = bool(transB.has_band.any())
    h1["statement"] = ("Preregistered thresholds: no >10% spurious band in Mixtures or Letters (any policy). Interior "
                       "spurious peaks are reported per level.")
    stats["H1"] = h1

    # ---------------------------------------------------------------- H2: t_S vs correlation
    h2 = {"armA": {"by_K": {}}, "armB": {"by_K": {}}}
    refA = A.groupby("rho")[["t_S_exact_sign", "t_S_exact_latent", "t_S_covariance"]].first()
    for K in gridA:
        tab = {kind: np.column_stack([_pivot(A, f"t_S_{kind}", "rho", r, seedsA, [K])[:, 0] for r in rhos])
               for kind in ("sign", "latent")}
        entry = {}
        for kind in ("sign", "latent"):
            gap = tab[kind]-refA[f"t_S_exact_{kind}"].to_numpy()[None, :]
            entry[kind] = {"mean": np.nanmean(tab[kind], 0).tolist() if np.isfinite(tab[kind]).any(0).all() else
                           [float(np.mean(c)) if np.isfinite(c).all() else float("nan") for c in tab[kind].T],
                           "sem": [float(np.std(c, ddof=1)/np.sqrt(len(c))) if np.isfinite(c).all() else float("nan")
                                   for c in tab[kind].T],
                           "n_absent": int((~np.isfinite(tab[kind])).sum()),
                           "slope_vs_rho": slope_bootstrap(tab[kind], np.array(rhos), seed=seed, n_boot=n_boot),
                           "gap_vs_exact_mean": [float(np.mean(c)) if np.isfinite(c).all() else float("nan") for c in gap.T]}
        h2["armA"]["by_K"][str(K)] = entry
    h2["armA"]["references"] = {"rho": rhos, "exact_sign": refA.t_S_exact_sign.tolist(),
                                "exact_latent": refA.t_S_exact_latent.tolist(),
                                "half_ln_Lambda": refA.t_S_covariance.tolist(),
                                "exact_sign_slope": _ols(np.array(rhos), refA.t_S_exact_sign.to_numpy())[0],
                                "half_ln_Lambda_slope": _ols(np.array(rhos), refA.t_S_covariance.to_numpy())[0]}
    Ktop_A = gridA[-1]
    topA = h2["armA"]["by_K"][str(Ktop_A)]["sign"]
    for i, r in enumerate(rhos):
        N.add_pm(macro_name("tSA", rho_name[r]), topA["mean"][i], topA["sem"][i], 3)
        N.add(macro_name("tSExactSignA", rho_name[r]), refA.t_S_exact_sign.iloc[i], 3)
        N.add(macro_name("tSExactLatentA", rho_name[r]), refA.t_S_exact_latent.iloc[i], 3)
        N.add(macro_name("tSHalfLnLambdaA", rho_name[r]), refA.t_S_covariance.iloc[i], 3)
    N.add("KtopA", Ktop_A, 0)
    N.add("tSSlopeA", topA["slope_vs_rho"]["slope"], 3)
    N.add_ci("tSSlopeCIA", *topA["slope_vs_rho"]["ci95"], 3)
    N.add("tSSlopeExactSignA", h2["armA"]["references"]["exact_sign_slope"], 3)

    offset = data["armB_tS_offset"]
    pool = offset["pool"]
    emp = offset["empirical_score"]["by_pair"]
    refB = {"t_S_predicted_cov": {p: float(B[B.pair == p].t_S_predicted_spectrum.iloc[0]) for p in PAIR_ORDER},
            "t_S_predicted_signal": {p: float(B[B.pair == p].t_S_predicted_signal.iloc[0]) for p in PAIR_ORDER},
            "gaussian_one_d_sign": {p: pool[p]["pool_one_d_sign"] for p in PAIR_ORDER},
            "gaussian_one_d_latent": {p: pool[p]["pool_one_d_latent"] for p in PAIR_ORDER},
            "gaussian_full_latent": {p: pool[p]["pool_full_latent"] for p in PAIR_ORDER},
            "empirical_score_K4096": {p: emp[p]["t_S"] for p in PAIR_ORDER}}
    h2["armB"]["references"] = {"definitions": {
        "t_S_predicted_cov": "0.5 ln(lambda_1), top eigenvalue of the pair covariance (Biroli scaling)",
        "t_S_predicted_signal": "0.5 ln(lambda_sep), variance along the mean difference (Biroli scaling)",
        "gaussian_one_d_sign": "exact 0.775 hard-sign crossing of a 1D two-Gaussian model (m, sigma_sep), pool",
        "gaussian_one_d_latent": "exact 0.775 latent crossing of the same 1D model, pool",
        "gaussian_full_latent": "exact 0.775 latent crossing, two Gaussians with the 784x784 pooled covariance",
        "empirical_score_K4096": "exact EmpiricalScore of the K=4096 seed-0 subset, Letters cloning, classifier labels"},
        **refB, "empirical_score_K4096_ci95": {p: emp[p]["ci95"] for p in PAIR_ORDER},
        "source": data["sources"]["armB_tS_offset"]["path"]}
    xq = np.array([q[p] for p in PAIR_ORDER])
    xc = np.array([cc[p] for p in PAIR_ORDER])
    for K in gridB:
        tab = np.column_stack([_pivot(B, "t_S_classifier", "pair", p, seedsB, [K])[:, 0] for p in PAIR_ORDER])
        entry = {"mean": tab.mean(0).tolist(), "sem": (tab.std(0, ddof=1)/np.sqrt(len(tab))).tolist(),
                 "slope_vs_binary_overlap": slope_bootstrap(tab, xq, seed=seed, n_boot=n_boot),
                 "slope_vs_centred_cosine": slope_bootstrap(tab, xc, seed=seed, n_boot=n_boot),
                 "strictly_decreasing_in_overlap": bool(np.all(np.diff(tab.mean(0)) < 0))}
        if K == gridB[-1]:
            entry["gap_vs_reference"] = {name: {p: {"mean": float((tab[:, i]-ref[p]).mean()),
                                                    "sem": float(tab[:, i].std(ddof=1)/np.sqrt(len(tab)))}
                                                for i, p in enumerate(PAIR_ORDER)} for name, ref in refB.items()}
        h2["armB"]["by_K"][str(K)] = entry
    Ktop_B = gridB[-1]
    topB = h2["armB"]["by_K"][str(Ktop_B)]
    N.add("KtopB", Ktop_B, 0)
    for i, p in enumerate(PAIR_ORDER):
        N.add_pm(macro_name("tSB", pair_name[p]), topB["mean"][i], topB["sem"][i], 3)
        for name, ref in refB.items():
            label = {"t_S_predicted_cov": "HalfLnLambdaOne", "t_S_predicted_signal": "HalfLnLambdaSep",
                     "gaussian_one_d_sign": "GaussSign", "gaussian_one_d_latent": "GaussLatent",
                     "gaussian_full_latent": "GaussFullLatent", "empirical_score_K4096": "Empirical"}[name]
            N.add(macro_name("tSRef", label, pair_name[p]), ref[p], 3)
            N.add(macro_name("tSGap", label, pair_name[p]), topB["gap_vs_reference"][name][p]["mean"], 3)
        N.add_ci(macro_name("tSEmpiricalCI", pair_name[p]), *emp[p]["ci95"], 3)
        N.add(macro_name("EmpiricalSubsetAccuracy", pair_name[p]), 100*emp[p]["classifier_accuracy_on_subset_t0"], 2)
        N.add(macro_name("GaussOverlapPct", pair_name[p]), 100*emp[p]["gaussian_one_d_overlap_t0"], 1)
        N.add(macro_name("MOverSigma", pair_name[p]), emp[p]["m_over_sigma_sep"], 2)
    for xname, key in (("Q", "slope_vs_binary_overlap"), ("Cos", "slope_vs_centred_cosine")):
        N.add(macro_name("tSSlopeB", xname), topB[key]["slope"], 3)
        N.add_ci(macro_name("tSSlopeCIB", xname), *topB[key]["ci95"], 3)
    gaps = offset["gaps"]
    N.add_pm("tSGapSignalAllB", gaps["t_S_predicted_signal"]["mean_gap"], gaps["t_S_predicted_signal"]["sem_gap"], 3)
    N.add_pm("tSGapGaussSignAllB", gaps["pool_one_d_sign"]["mean_gap"], gaps["pool_one_d_sign"]["sem_gap"], 3)
    stats["H2"] = h2

    # ---------------------------------------------------------------- H3: within-model regimes, trajectories, variance
    h3 = {}
    regA = paired_regime_differences(data["armA_regimes"], group="rho", min_n=30, seed=seed, n_boot=n_boot)
    regB = paired_regime_differences(B, group="pair", min_n=30, seed=seed, n_boot=n_boot)
    for arm, reg in (("armA", regA), ("armB", regB)):
        h3[arm] = {"definition": "generalized minus memorized, same model; both labels n_base >= 30",
                   "observable": "t_S_sign (0.775), t_C_distance" if arm == "armA" else
                   "t_S_classifier (0.775), t_C_distance",
                   "models": json.loads(reg["models"].to_json(orient="records")),
                   "cells": json.loads(reg["cells"].to_json(orient="records")), "pooled": reg["pooled"],
                   "qualifying_K": sorted(map(int, reg["models"].K.unique())),
                   "spurious_models_with_n_base_ge_30": reg["spurious_models_with_n_base_ge_min"],
                   "spurious_regime": "no model has >= 30 spurious base trajectories; spurious H3 not estimable"
                   if reg["spurious_models_with_n_base_ge_min"] == 0 else "see models"}
        tag = "A" if arm == "armA" else "B"
        pooled = reg["pooled"]
        N.add(macro_name("HThreeModels", tag), pooled["n_models"], 0)
        N.add(macro_name("HThreeDiffTS", tag), pooled["diff_t_S_mean"], 3)
        N.add_ci(macro_name("HThreeDiffTSCI", tag), *pooled["diff_t_S_ci95"], 3)
        N.add(macro_name("HThreeDiffTC", tag), pooled["diff_t_C_mean"], 3)
        N.add_ci(macro_name("HThreeDiffTCCI", tag), *pooled["diff_t_C_ci95"], 3)
    # Across-K trajectories (seed mean +/- SEM).
    sA, sB = data["armA_seed_summary"], _pair_sort(data["armB_seed_summary"])
    h3["trajectories"] = {
        "armA": {str(r): {"K": g.K.tolist(), "t_S_sign_mean": g.t_S_sign_mean.tolist(), "t_S_sign_sem": g.t_S_sign_sem.tolist(),
                          "t_C_mean": g.t_C_distance_mean.tolist(), "t_C_sem": g.t_C_distance_sem.tolist()}
                 for r, g in sA.groupby("rho")},
        "armB": {p: {"K": g.K.tolist(), "t_S_mean": g.t_S_classifier_mean.tolist(), "t_S_sem": g.t_S_classifier_sem.tolist(),
                     "t_C_mean": g.t_C_distance_mean.tolist(), "t_C_sem": g.t_C_distance_sem.tolist()}
                 for p, g in sB.groupby("pair")}}
    # Within-class variance preservation.
    vA = data["armA_variance"]
    vtop = vA[vA.K == Ktop_A].set_index("rho")
    varA = {str(r): {"within_var_generated": vtop.loc[r, "within_var_generated_all_mean"],
                     "within_var_generated_sem": vtop.loc[r, "within_var_generated_all_sem"],
                     "sigma2_exact": vtop.loc[r, "sigma2_exact"],
                     "ratio": vtop.loc[r, "within_var_generated_all_mean"]/vtop.loc[r, "sigma2_exact"]} for r in rhos}
    btop = B[B.K == Ktop_B]
    varB = {p: {"within_var_generated_mean": float(g.within_var_generated.mean()),
                "within_var_generated_sem": float(g.within_var_generated.std(ddof=1)/np.sqrt(len(g))),
                "within_var_population": float(g.within_var_population.iloc[0]),
                "ratio_mean": float(g.within_var_ratio.mean()),
                "ratio_sem": float(g.within_var_ratio.std(ddof=1)/np.sqrt(len(g)))} for p, g in btop.groupby("pair")}
    ratiosA = np.array([v["ratio"] for v in varA.values()])
    ratiosB = np.array([varB[p]["ratio_mean"] for p in PAIR_ORDER])
    h3["variance_preservation"] = {"armA_K": Ktop_A, "armA": varA, "armB_K": Ktop_B, "armB": varB,
                                   "armA_ratio_range": [float(ratiosA.min()), float(ratiosA.max())],
                                   "armB_ratio_range": [float(ratiosB.min()), float(ratiosB.max())],
                                   "armA_source": data["sources"]["armA_variance"]["path"],
                                   "armB_source": "results/diffusion/emnist_pairs/summary.csv (variance from each metrics.json)"}
    N.add("VarRatioMinA", 100*ratiosA.min(), 1)
    N.add("VarRatioMaxA", 100*ratiosA.max(), 1)
    N.add("VarRatioMinB", 100*ratiosB.min(), 1)
    N.add("VarRatioMaxB", 100*ratiosB.max(), 1)
    for r in rhos:
        N.add(macro_name("WithinVarA", rho_name[r]), varA[str(r)]["within_var_generated"], 4)
    N.add("SigmaSqA", vtop.sigma2_exact.iloc[0], 2)
    for p in PAIR_ORDER:
        N.add_pm(macro_name("WithinVarB", pair_name[p]), varB[p]["within_var_generated_mean"],
                 varB[p]["within_var_generated_sem"], 3)
        N.add(macro_name("WithinVarPopB", pair_name[p]), varB[p]["within_var_population"], 3)
    stats["H3"] = h3

    # ---------------------------------------------------------------- arm agreement
    agree = {"beta": {}, "dtS_dc": {}}
    signA = np.sign(bA["beta"])
    for policy in POLICIES:
        bB = h1["armB"][policy]["beta_ln_Kstar_vs_centred_cosine"]
        bq = h1["armB"][policy]["beta_ln_Kstar_vs_binary_overlap"]
        agree["beta"][policy] = {"armA": bA["beta"], "armA_ci95": bA["ci95"], "armB": bB["beta"], "armB_ci95": bB["ci95"],
                                 "same_sign": bool(np.sign(bB["beta"]) == signA),
                                 "armA_ci_excludes_zero": bA["ci_excludes_zero"],
                                 "armB_ci_excludes_zero": bB["ci_excludes_zero"],
                                 "armB_vs_binary_overlap": bq["beta"], "armB_vs_binary_overlap_ci95": bq["ci95"],
                                 "same_sign_vs_binary_overlap": bool(np.sign(bq["beta"]) == signA)}
    sa, sb = topA["slope_vs_rho"], topB["slope_vs_centred_cosine"]
    sq = topB["slope_vs_binary_overlap"]
    agree["dtS_dc"] = {"armA_K": Ktop_A, "armB_K": Ktop_B, "armA": sa["slope"], "armA_ci95": sa["ci95"],
                       "armB": sb["slope"], "armB_ci95": sb["ci95"], "same_sign": bool(np.sign(sa["slope"]) == np.sign(sb["slope"])),
                       "armA_ci_excludes_zero": sa["ci_excludes_zero"], "armB_ci_excludes_zero": sb["ci_excludes_zero"],
                       "armB_vs_binary_overlap": sq["slope"], "armB_vs_binary_overlap_ci95": sq["ci95"]}
    disagree = [f"beta ({policy})" for policy, v in agree["beta"].items() if not v["same_sign"]]
    if not agree["dtS_dc"]["same_sign"]:
        disagree.append("dt_S/dc")
    agree["arms_disagree"] = disagree
    agree["note"] = ("Signs of point estimates are compared; ci_excludes_zero says whether each arm's whole-seed "
                     "95% CI excludes zero (3 seeds: a whole-seed bootstrap over 3 seeds has at most 10 distinct "
                     "resamples and understates uncertainty). Mixtures x = rho; Letters x = centred cosine (primary) and "
                     "binary overlap q (secondary).")
    stats["arm_agreement"] = agree
    N.add_text("ArmsDisagree", tex_text(", ".join(disagree) if disagree else "none"))
    stats["paper"] = paper_extras(data, stats, N, rho_name=rho_name, pair_name=pair_name)
    stats.update(robustness_extras(data, stats, N, regA=regA, regB=regB, rho_name=rho_name, pair_name=pair_name))

    figdata = {"transA": transA, "transB": transB, "regA": regA, "regB": regB, "refB": refB, "emp": emp,
               "rhos": rhos, "q": q, "gridA": gridA, "gridB": gridB}
    return stats, N, figdata


def _unique(series: pd.Series, what: str):
    values = series.unique()
    if len(values) != 1:
        raise RuntimeError(f"{what} differs across runs: {values!r}")
    return values[0]


def paper_extras(data: dict, stats: dict, N: Numbers, *, rho_name: dict, pair_name: dict) -> dict:
    """Numbers the Step 5 paper quotes that are not H1-H3 statistics: design, speciation and baseline checks, controls, sensitivity."""
    out = {}
    A, B = data["armA_summary"], data["armB_summary"]
    # ---- Mixtures design and training (configs/gaussian_mixture.yaml, checked against every run's config.json / metrics.json)
    cfgA, regs = data["armA_config"], data["armA_regimes"]
    stepsA = int(_unique(regs.optimizer_steps, "Mixtures optimizer steps"))
    run_cfg = json.loads(_unique(regs.config_json, "Mixtures run config"))
    for key in ("batch_size", "width", "blocks", "lr", "weight_decay", "ema_decay"):
        if run_cfg[key] != cfgA[key]:
            raise RuntimeError(f"Mixtures {key}: run config {run_cfg[key]} != configs/gaussian_mixture.yaml {cfgA[key]}")
    if int(_unique(regs.d, "Mixtures d")) != cfgA["d"]:
        raise RuntimeError("Mixtures d differs from configs/gaussian_mixture.yaml")
    out["armA_design"] = {k: cfgA[k] for k in ("d", "R", "sigma", "width", "blocks", "batch_size", "lr", "min_lr",
                                                "weight_decay", "ema_decay", "T", "t_min", "grid_N", "n_gen",
                                                "n_base", "n_clone_times", "tau_M_rms", "K")}
    out["armA_design"]["optimizer_steps"] = stepsA
    N.add("DimA", cfgA["d"], 0)
    N.add("RadiusA", cfgA["R"], 0 if float(cfgA["R"]).is_integer() else 2)
    N.add("SigmaA", cfgA["sigma"], 1)
    N.add("WidthA", cfgA["width"], 0)
    N.add("BlocksA", cfgA["blocks"], 0)
    N.add("BatchA", cfgA["batch_size"], 0)
    N.add("StepsA", stepsA, 0)
    N.add_text("LrA", sci_tex(cfgA["lr"]))
    N.add_text("MinLrA", sci_tex(cfgA["min_lr"]))
    N.add_text("WeightDecayA", sci_tex(cfgA["weight_decay"]))
    N.add("EmaDecay", cfgA["ema_decay"], 3)
    N.add("TMax", cfgA["T"], 0)
    N.add_text("TMinA", sci_tex(cfgA["t_min"]))
    N.add("GridNA", cfgA["grid_N"], 0)
    N.add("NGen", cfgA["n_gen"], 0)
    N.add("NBase", cfgA["n_base"], 0)
    N.add("NCloneTimesA", cfgA["n_clone_times"], 0)
    N.add("TauMRmsA", cfgA["tau_M_rms"], 1)
    N.add("KMinA", min(cfgA["K"]), 0)
    N.add("KMaxA", max(cfgA["K"]), 0)
    N.add("NKA", len(cfgA["K"]), 0)
    N.add("NRhoA", len(cfgA["correlations"]), 0)
    # ---- Letters design and training (configs/emnist_pairs.yaml and the 45 run config.json files)
    cfgB, rcB = data["armB_config"], data["armB_run_configs"]
    for key in ("steps", "batch_size", "lr"):
        if _unique(rcB[key], f"Letters {key}") != cfgB[key]:
            raise RuntimeError(f"Letters {key} differs from configs/emnist_pairs.yaml")
    params = int(_unique(B.parameter_count, "Letters parameter count"))
    if int(_unique(B.optimizer_steps, "Letters optimizer steps")) != cfgB["steps"]:
        raise RuntimeError("Letters optimizer steps differ from configs/emnist_pairs.yaml")
    out["armB_design"] = {"steps": cfgB["steps"], "batch_size": cfgB["batch_size"], "lr": cfgB["lr"],
                          "min_lr": float(_unique(rcB.min_lr, "Letters min_lr")),
                          "weight_decay": float(_unique(rcB.weight_decay, "Letters weight decay")),
                          "ema_decay": float(_unique(rcB.ema_decay, "Letters EMA")), "grid_N": cfgB["grid_N"],
                          "n_gen": cfgB["n_gen"], "n_base": cfgB["n_base"], "n_clone_times": cfgB["n_clone_times"],
                          "K": cfgB["K"], "parameter_count": params, "n_runs_checked": len(rcB)}
    if out["armB_design"]["ema_decay"] != cfgA["ema_decay"] or cfgB["n_gen"] != cfgA["n_gen"] \
            or cfgB["n_base"] != cfgA["n_base"] or float(_unique(rcB["T"], "Letters T")) != cfgA["T"]:
        raise RuntimeError("shared macros (EMA, n_gen, n_base, T) differ between arms")
    N.add("DimB", 28*28, 0)
    N.add("StepsB", cfgB["steps"], 0)
    N.add("BatchB", cfgB["batch_size"], 0)
    N.add_text("LrB", sci_tex(cfgB["lr"]))
    N.add("UNetParamsM", params/1e6, 2)
    N.add("GridNB", cfgB["grid_N"], 0)
    N.add("NCloneTimesB", cfgB["n_clone_times"], 0)
    N.add("KMinB", min(cfgB["K"]), 0)
    N.add("KMaxB", max(cfgB["K"]), 0)
    N.add("NKB", len(cfgB["K"]), 0)
    # ---- classifiers (held-out test set, evaluated once)
    clf = data["armB_classifiers"]
    if not (clf.test_evaluations == 1).all() or not clf["pass"].all():
        raise RuntimeError("classifier summary: each test set must be evaluated exactly once and pass")
    out["classifier_test_accuracy"] = {}
    for _, row in clf.iterrows():
        pair = row.pair.replace("_", "/")
        out["classifier_test_accuracy"][pair] = float(row.test_accuracy)
        N.add(macro_name("ClassifierAcc", pair_name[pair]), 100*row.test_accuracy, 2)
    N.add("ClassifierTestN", _unique(clf.test_n, "classifier test size"), 0)
    # ---- exact latent roots u_l and the absent latent crossing (speciation check)
    roots = data["gate1_roots"].set_index("level").u_star
    out["latent_roots"] = {str(k): float(v) for k, v in roots.items()}
    N.add("ULevelLow", roots.loc[.75], 4)
    N.add("ULevelHigh", roots.loc[.775], 5)
    g1 = gate1_summary(data["gate1_report"])
    out["gate1"] = {k: v for k, v in g1.items() if k != "absent"}
    a0 = g1["absent"][0]
    f0 = latent_agreement_at_zero(a0["m_norm"], a0["sigma"])
    out["gate1"]["absent_latent_agreement_at_zero"] = f0
    out["gate1"]["absent_m_norm"] = a0["m_norm"]
    cfg1 = data["gate1_report"]["config"]
    limits = {c["limit"] for c in data["gate1_report"]["checks"] if c["name"].endswith("_curve")}
    tols = {c["tolerance"] for c in data["gate1_report"]["checks"] if "_crossing_" in c["name"]}
    if len(limits) != 1 or len(tols) != 1:
        raise RuntimeError("Speciation check tolerances are not uniform")
    N.add("GateOneNRequired", g1["n_required"], 0)
    N.add("GateOneNPass", g1["n_required_pass"], 0)
    N.add("GateOneMaxCurveErr", g1["max_curve_error"], 4)
    N.add("GateOneCurveTol", limits.pop(), 2)
    N.add("GateOneMaxCrossErr", g1["max_crossing_error"], 4)
    N.add("GateOneCrossTol", tols.pop(), 2)
    N.add("GateOneDim", cfg1["d"], 0)
    N.add("EqTenSlopeDist", g1["eq10_slope_distance"], 3)
    N.add("EqTenRTwoDist", g1["eq10_r2_distance"], 3)
    N.add("EqTenSlopeNN", g1["eq10_slope_same_nn"], 3)
    N.add("EqTenRTwoNN", g1["eq10_r2_same_nn"], 3)
    N.add("AbsentRho", g1["absent_rho"], 2)
    N.add("AbsentMNorm", a0["m_norm"], 3)
    N.add("AbsentLatentAgreeZero", f0, 3)
    # ---- baseline check endpoints (rho = 0, seed mean +/- SEM over 3 seeds)
    g2 = data["gate2_seed_summary"].sort_values("K")
    lo, hi = g2.iloc[0], g2.iloc[-1]
    out["gate2"] = {"K_min": int(lo.K), "memorized_at_K_min": float(lo.pham_full_memorized_fraction_mean),
                    "K_max": int(hi.K), "generalized_at_K_max": float(hi.pham_full_generalized_fraction_mean),
                    "generalized_at_K_max_sem": float(hi.pham_full_generalized_fraction_sem)}
    N.add("GateTwoKMin", lo.K, 0)
    N.add("GateTwoMemKMin", 100*lo.pham_full_memorized_fraction_mean, 1)
    N.add("GateTwoKMax", hi.K, 0)
    N.add_pm("GateTwoGenKMax", 100*hi.pham_full_generalized_fraction_mean, 100*hi.pham_full_generalized_fraction_sem, 2)
    # ---- Letters separation geometry (pool values, armB_tS_offset/summary.json)
    pool = data["armB_tS_offset"]["pool"]
    out["sigma_sep"] = {p: pool[p]["pool_sigma_sep"] for p in PAIR_ORDER}
    for p in PAIR_ORDER:
        N.add(macro_name("SigmaSep", pair_name[p]), pool[p]["pool_sigma_sep"], 2)
        N.add(macro_name("HalfSep", pair_name[p]), pool[p]["pool_half_separation"], 2)
    sig2 = np.array([pool[p]["pool_sigma_sep"]**2 for p in PAIR_ORDER])
    N.add("SigmaSepSqMin", sig2.min(), 1)
    N.add("SigmaSepSqMax", sig2.max(), 1)
    # ---- 60k-step E/R pilot vs the 10k-step grid at the same pair and K
    pilot = data["armB_pilot"]
    sB = data["armB_seed_summary"]
    row = sB[(sB.pair == "E/R") & (sB.K == pilot["K"])].iloc[0]
    run0 = B[(B.pair == "E/R") & (B.K == pilot["K"]) & (B.seed == pilot["seed"])].iloc[0]
    out["pilot"] = {"steps": pilot["optimizer_steps"], "K": pilot["K"], "t_S": pilot["t_S_bootstrap"]["estimate"],
                    "ci95": pilot["t_S_bootstrap"]["ci95"], "grid_t_S_mean": float(row.t_S_classifier_mean),
                    "grid_t_S_sem": float(row.t_S_classifier_sem), "grid_seed0_t_S": float(run0.t_S_classifier)}
    N.add("PilotSteps", pilot["optimizer_steps"], 0)
    N.add("PilotK", pilot["K"], 0)
    N.add("PilottS", pilot["t_S_bootstrap"]["estimate"], 3)
    N.add_ci("PilottSCI", *pilot["t_S_bootstrap"]["ci95"], 3)
    N.add_pm("GridtSERPilotK", row.t_S_classifier_mean, row.t_S_classifier_sem, 3)
    N.add("GridtSERPilotKSeedZero", run0.t_S_classifier, 3)
    # ---- H3 sign counts
    for arm, tag in (("armA", "A"), ("armB", "B")):
        pooled = stats["H3"][arm]["pooled"]
        N.add(macro_name("HThreeNegTC", tag), pooled["diff_t_C_n_negative"], 0)
        N.add(macro_name("HThreeNegTS", tag), pooled["diff_t_S_n_negative"], 0)
    N.add("HThreeModelsTotal", stats["H3"]["armA"]["pooled"]["n_models"]+stats["H3"]["armB"]["pooled"]["n_models"], 0)
    N.add("HThreeNegTCTotal", stats["H3"]["armA"]["pooled"]["diff_t_C_n_negative"]
          + stats["H3"]["armB"]["pooled"]["diff_t_C_n_negative"], 0)
    # ---- Mixtures variance controls (controls.csv, seed 0, rho = 0)
    ctl = data["armA_controls"]
    pick = lambda key: ctl[ctl.case.str.contains(key, regex=False)].iloc[0]
    exact, trained, poolrow = pick("exact mixture score"), pick("trained K=2048"), pick("pool")
    large = ctl[ctl.case.str.startswith("trained K=") & (ctl.K != trained.K)].iloc[0]
    out["controls"] = {"exact": float(exact.within_var), "trained_K": float(trained.K),
                       "trained": float(trained.within_var), "large_K": float(large.K), "large": float(large.within_var),
                       "pool_n": float(poolrow.K), "pool": float(poolrow.within_var),
                       "replay_max_abs_diff": float(trained.replay_max_abs_diff_vs_saved)}
    N.add("VarCtlExact", exact.within_var, 4)
    N.add("VarCtlTrained", trained.within_var, 4)
    N.add("VarCtlLargeK", large.K, 0)
    N.add("VarCtlLarge", large.within_var, 4)
    N.add("VarCtlPoolN", poolrow.K, 0)
    N.add("VarCtlPool", poolrow.within_var, 4)
    # ---- Mixtures threshold sensitivity (band_summary.csv)
    sens = delta_sensitivity(data["armA_bands"], delta_m=cfgA["tau_M_rms"], delta_s=cfgA["tau_dup_rms"])
    out["sensitivity"] = {"K_star_range": {str(k): v for k, v in sens["K_star_range"].items()},
                          **{k: v for k, v in sens.items() if k != "K_star_range"}}
    (dlo, rlo), (dhi, rhi) = sorted(sens["K_star_range"].items())
    N.add("DeltaMLow", dlo, 2)
    N.add("DeltaMHigh", dhi, 2)
    N.add("KstarDeltaMLowMin", rlo[0], 0)
    N.add("KstarDeltaMLowMax", rlo[1], 0)
    N.add("KstarDeltaMHighMin", rhi[0], 0)
    N.add("KstarDeltaMHighMax", rhi[1], 0)
    N.add("BandOnsetDeltaS", sens["band_onset_delta_s"], 2)
    N.add("BandOnsetPeakMin", 100*sens["band_onset_peak_range"][0], 1)
    N.add("BandOnsetPeakMax", 100*sens["band_onset_peak_range"][1], 1)
    N.add("LowDeltaMBandPeakMin", 100*sens["low_delta_m_band_peak_range"][0], 1)
    N.add("LowDeltaMBandPeakMax", 100*sens["low_delta_m_band_peak_range"][1], 1)
    # ---- total relative change of pooled K* across rho (Mixtures, preregistered labels)
    pooledK = [v["pooled"] for v in stats["H1"]["armA"]["pham_full"]["K_star"].values()]
    out["max_rel_change_Kstar_A_pct"] = max_relative_change_pct(pooledK)
    N.add("MaxRelChangeKstarA", out["max_rel_change_Kstar_A_pct"], 1)

    # ---- Shared-Subspace Control (63 models, 3 seeds)
    ss = shared_subspace_summary(data["ss_report"], data["ss_summary"], data["ss_transitions"], data["ss_null_rates"])
    out["shared_subspace_control"] = ss
    N.add("SSNRuns", ss["n_runs"], 0)
    N.add("SSNSeeds", ss["n_seeds"], 0)
    N.add("SSDSub", ss["d_sub"], 0)
    N.add("SSPerClassPR", ss["per_class_pr"], 2)
    ds_tag = {ds: macro_name("D", ds)[1:] for ds in ss["d_shared_values"]}
    for ds in ss["d_shared_values"]:
        N.add(macro_name("SSUnionRank", ds_tag[ds]), ss["union_ranks"][str(ds)], 0)
        for pol, ptag in (("pham_full", "Pham"), ("provisional", "Prov")):
            e = ss[pol]["K_star"][str(ds)]
            N.add(macro_name("SSKstarPooled", ptag, ds_tag[ds]), e["pooled"], 1)
            N.add_ci(macro_name("SSKstarCI", ptag, ds_tag[ds]), *e["ci95"], 1)
            N.add_pm(macro_name("SSKstar", ptag, ds_tag[ds]), e["seed_mean"], e["seed_sem"], 1)
        N.add(macro_name("SSActiveVarRatio", ds_tag[ds], "Pct"), 100.0 * ss["k2048_active_var_ratio"][str(ds)]["mean"], 1)
        N.add(macro_name("SSDsmLossKOneZeroTwoFour", ds_tag[ds]), ss["k1024_dsm_loss"][str(ds)]["mean"], 5)
    N.add("SSRelIncPhamPct", ss["pham_full"]["rel_increase_pct"], 1)
    N.add("SSRelIncProvPct", ss["provisional"]["rel_increase_pct"], 1)
    N.add("SSBetaPham", ss["pham_full"]["beta_vs_d_shared"]["beta"], 4)
    N.add_ci("SSBetaCIPham", *ss["pham_full"]["beta_vs_d_shared"]["ci95"], 4)
    N.add("SSBetaProv", ss["provisional"]["beta_vs_d_shared"]["beta"], 4)
    N.add_ci("SSBetaCIProv", *ss["provisional"]["beta_vs_d_shared"]["ci95"], 4)
    N.add("SSActiveVarRatioMinPct", 100.0 * ss["k2048_active_var_ratio_range"][0], 1)
    N.add("SSActiveVarRatioMaxPct", 100.0 * ss["k2048_active_var_ratio_range"][1], 1)
    N.add("SSNullSpuriousPct", 100.0 * ss["null_spurious_rate_0100"], 1)

    # ---- Letters calibration provenance & fixed-tau_M sweep (Check 1)
    refsB = {"O/V": data["armB_ref_O_V"], "T/X": data["armB_ref_T_X"], "E/R": data["armB_ref_E_R"]}
    prov = armb_calibration_provenance(refsB)
    out["armB_calibration_provenance"] = prov
    N.add("ArmBRefSelectedBin", prov["selected_bin"], 0)
    N.add("ArmBRefNBins", prov["n_bins"], 0)
    N.add("ArmBRefJitterRms", prov["near_copy_jitter_rms"], 2)
    for p in PAIR_ORDER:
        bp = prov["by_pair"][p]
        N.add(macro_name("ArmBRefMaxEdge", pair_name[p]), bp["max_edge"], 1)
        N.add(macro_name("ArmBRefFirstHeldOutBin", pair_name[p]), bp["earliest_held_out_bin"], 0)
        N.add(macro_name("ArmBRefFirstHeldOutEdge", pair_name[p]), bp["earliest_held_out_edge"], 2)

    seedsB = sorted(B.seed.unique().tolist())
    gridB = sorted(B.K.unique().tolist())
    sweep = armb_fixed_tau_sweep(data["armB_d1_by_run"], pairs=PAIR_ORDER, seeds=seedsB, grid=gridB,
                                 tau_grid=ARM_B_FIXED_TAU_GRID)
    if not sweep["all_ge_075_monotone"] or not sweep["all_le_050_non_monotone"]:
        raise RuntimeError("Letters fixed-tau_M sweep monotonicity pattern disagrees with expected [0.75, 6.0] vs <= 0.50")
    valleys = {}
    for p in PAIR_ORDER:
        d1_512 = np.concatenate([data["armB_d1_by_run"][(p, s, 512)] for s in seedsB])
        valleys[p] = bimodal_valley_l2(d1_512, bin_width=0.5, max_edge=15.0, near_max=2.0, far_min=5.0)
        valleys[p]["valley_1L2_bin"] = bimodal_valley_l2(d1_512, bin_width=1.0, max_edge=15.0, near_max=2.0, far_min=5.0)["valley_L2"]
    sweep["k512_valleys"] = valleys
    out["armB_fixed_tau_sweep"] = sweep
    N.add("ArmBFixedTauNGrid", sweep["n_taus"], 0)
    N.add("ArmBFixedTauNMono", sweep["n_monotone_taus"], 0)
    N.add("ArmBFixedTauMonoMin", sweep["monotone_min_tau_L2"], 2)
    N.add("ArmBFixedTauMonoMax", sweep["monotone_max_tau_L2"], 1)
    N.add("ArmBFixedTauNonMonoMax", sweep["non_monotone_max_tau_L2"], 2)
    for tau_val, tag in ((0.5, "ZeroPointFive"), (0.75, "ZeroPointSevenFive"), (6.0, "Six")):
        r = [row for row in sweep["rows"] if math.isclose(row["tau_L2"], tau_val, abs_tol=1e-9)][0]
        for p in PAIR_ORDER:
            N.add(macro_name("ArmBFixedTau", tag, pair_name[p]), r[f"K_star_{pair_name[p]}"], 1)
    val_l2 = [valleys[p]["valley_L2"] for p in PAIR_ORDER]
    for p in PAIR_ORDER:
        N.add(macro_name("ArmBValleyKFiveOneTwo", pair_name[p]), valleys[p]["valley_L2"], 2)
    N.add("ArmBValleyKFiveOneTwoMin", min(val_l2), 2)
    N.add("ArmBValleyKFiveOneTwoMax", max(val_l2), 2)

    # ---- EMNIST pair effective dimension / intra-class complexity (Check 3)
    comp = {}
    for p in PAIR_ORDER:
        pool, pool_y = data["emnist_pools"][p]
        comp[p] = pair_complexity_metrics(pool, pool_y, PAIR_CLASSES[p])
    # Verify merged O/V has strictly lower effective dimension than uppercase-only E/R.
    ov_max_pr = max(comp["O/V"]["letter_pr"].values())
    er_min_pr = min(comp["E/R"]["letter_pr"].values())
    if not (comp["O/V"]["pooled_pr"] < comp["T/X"]["pooled_pr"] < comp["E/R"]["pooled_pr"] and ov_max_pr < er_min_pr):
        raise RuntimeError("EMNIST complexity ordering check failed (expected O/V < T/X < E/R and max PR(O,V) < min PR(E,R))")
    out["emnist_pair_complexity"] = {
        "split": "EMNIST Balanced train (2400 images/class, 4800/pair)",
        "ov_lower_than_er_verified": True,
        "by_pair": comp,
    }
    for p in PAIR_ORDER:
        c = comp[p]
        N.add(macro_name("EmnistPooledPR", pair_name[p]), c["pooled_pr"], 1)
        N.add(macro_name("EmnistPcaNinety", pair_name[p]), c["pca90_dim"], 0)
        N.add(macro_name("EmnistWithinMedianNn", pair_name[p]), c["within_class_median_nn_L2"], 2)
        for ch, pr in c["letter_pr"].items():
            N.add(macro_name("EmnistLetterPR", ch), pr, 1)
    return out


EPS_SCALES = (.25, .5, 1.)  # the collapse-sensitivity multiples of eps_ref saved by every run
BAND_THRESHOLD = .1         # diffusion_aggregate.policy_transitions: band = seed-mean spurious fraction > .1


def robustness_extras(data: dict, stats: dict, N: Numbers, *, regA: dict, regB: dict, rho_name: dict,
                      pair_name: dict) -> dict:
    """Step 5.4 additions (audit A3): t-intervals, control spurious band, pilot fractions, endpoint change,
    seed-level H2 gaps and per-epsilon Delta t_C. It only adds macros and stats keys; nothing existing changes."""
    out = {}
    A, B = data["armA_summary"], data["armB_summary"]
    h1, h2 = stats["H1"], stats["H2"]
    rhos = sorted(A.rho.unique())
    seedsA, gridA = sorted(A.seed.unique()), sorted(A.K.unique())
    seedsB, gridB = sorted(B.seed.unique()), sorted(B.K.unique())
    pol_tag = {"pham_full": "Pham", "rms01": "Rms", "provisional": "Prov"}

    # ------------------------------------------------------------ 1. Student-t intervals over the 3 seeds
    ti = {"level": .95, "t_crit_df2": t_critical(.95, 2),
          "nominal_range_coverage_pct_3_seeds": range_coverage_pct(3),
          "note": ("mean of the per-seed estimates +- t_{0.975,n-1} * SEM, SEM = std(ddof=1)/sqrt(n). The bootstrap "
                   "intervals elsewhere resample 3 whole seeds and equal the per-seed min-max range. A slope "
                   "t-interval is centred on the mean of the per-seed slopes (BetaTMean...), which differs from the "
                   "slope of the seed-mean curve."),
          "slopes": {}, "kstar": {"armA": {}, "armB": {}, "control": {}}}
    N.add("TCritTwo", ti["t_crit_df2"], 3)
    N.add("RangeCoverageThreeSeedsPct", ti["nominal_range_coverage_pct_3_seeds"], 0)

    def slope(key: str, per_seed, old_ci, names: tuple, digits: int) -> None:
        entry = t_interval(per_seed)
        entry["old_bootstrap_ci95"] = [float(old_ci[0]), float(old_ci[1])]
        entry["n_positive"] = int((np.asarray(per_seed, float) > 0).sum())
        ti["slopes"][key] = entry
        add_t_interval(N, *names, entry, digits)

    bA = h1["armA"]["pham_full"]["beta_ln_Kstar_vs_rho"]
    slope("BetaA", bA["beta_per_seed"], bA["ci95"], ("BetaTCIA", "BetaTMeanA", "BetaTExclZeroA"), 3)
    N.add("BetaPerSeedPositiveA", ti["slopes"]["BetaA"]["n_positive"], 0)
    for policy in POLICIES:
        for xname, key in (("Q", "beta_ln_Kstar_vs_binary_overlap"), ("Cos", "beta_ln_Kstar_vs_centred_cosine")):
            b = h1["armB"][policy][key]
            slope(f"BetaB{pol_tag[policy]}{xname}", b["beta_per_seed"], b["ci95"],
                  (macro_name("BetaTCIB", pol_tag[policy], xname), macro_name("BetaTMeanB", pol_tag[policy], xname),
                   macro_name("BetaTExclZeroB", pol_tag[policy], xname)), 3)
    topA = h2["armA"]["by_K"][str(gridA[-1])]["sign"]["slope_vs_rho"]
    slope("tSSlopeA", topA["slope_per_seed"], topA["ci95"], ("tSSlopeTCIA", "tSSlopeTMeanA", "tSSlopeTExclZeroA"), 3)
    topB = h2["armB"]["by_K"][str(gridB[-1])]
    for xname, key in (("Q", "slope_vs_binary_overlap"), ("Cos", "slope_vs_centred_cosine")):
        s = topB[key]
        slope(f"tSSlopeB{xname}", s["slope_per_seed"], s["ci95"],
              (macro_name("tSSlopeTCIB", xname), macro_name("tSSlopeTMeanB", xname),
               macro_name("tSSlopeTExclZeroB", xname)), 3)

    # H3 Delta t_S / Delta t_C: per-seed mean over each seed's qualifying models, then mean +- t*SEM over the seeds.
    ti["h3"] = {}
    for tag, arm, reg in (("A", "armA", regA), ("B", "armB", regB)):
        ti["h3"][arm] = h3_seed_mean_intervals(reg["models"])
        for quantity, label in (("diff_t_S", "TS"), ("diff_t_C", "TC")):
            e = ti["h3"][arm][quantity]
            add_t_interval(N, macro_name("HThreeDiff", label, "TCI", tag), macro_name("HThreeDiff", label, "TMean", tag),
                           None, e, 3)

    # t_S at the top K of each arm, per level (the points drawn in F5): mean +- t*SEM over the seeds.
    ti["tS"] = {"armA_K": int(gridA[-1]), "armB_K": int(gridB[-1]), "armA": {}, "armB": {}}
    for r in rhos:
        e = t_interval(_pivot(A, "t_S_sign", "rho", r, seedsA, [gridA[-1]])[:, 0])
        ti["tS"]["armA"][str(r)] = e
        N.add_ci(macro_name("tSTCIA", rho_name[r]), e["low"], e["high"], 3)
    for p in PAIR_ORDER:
        e = t_interval(_pivot(B, "t_S_classifier", "pair", p, seedsB, [gridB[-1]])[:, 0])
        ti["tS"]["armB"][p] = e
        N.add_ci(macro_name("tSTCIB", pair_name[p]), e["low"], e["high"], 3)

    def kstar(store: dict, key: str, curves_table, K, seed_mean: float, old_ci, name: str) -> None:
        stars = per_seed_kstar(curves_table, K)
        if not math.isclose(float(stars.mean()), float(seed_mean), rel_tol=1e-9):
            raise RuntimeError(f"per-seed K* mean {stars.mean()} != saved seed_mean {seed_mean} ({key})")
        entry = t_interval(stars)
        entry["old_bootstrap_ci95"] = [float(old_ci[0]), float(old_ci[1])]
        store[key] = entry
        add_t_interval(N, name, None, None, entry, 1)

    for r in rhos:
        e = h1["armA"]["pham_full"]["K_star"][str(r)]
        kstar(ti["kstar"]["armA"], str(r), _pivot(A, "pham_full_memorized_fraction", "rho", r, seedsA, gridA), gridA,
              e["seed_mean"], e["ci95"], macro_name("KstarTCIA", rho_name[r]))
    for policy in POLICIES:
        ti["kstar"]["armB"][policy] = {}
        for p in PAIR_ORDER:
            e = h1["armB"][policy]["K_star"][p]
            kstar(ti["kstar"]["armB"][policy], p,
                  _pivot(B, POLICY_PREFIX[policy]+"_memorized_fraction", "pair", p, seedsB, gridB), gridB,
                  e["seed_mean"], e["ci95"], macro_name("KstarTCIB", pol_tag[policy], pair_name[p]))

    # Shared-subspace control: per-seed K* and per-seed slopes from the 63-run summary.
    ss_summary = data["ss_summary"]
    ss_stats = stats["paper"]["shared_subspace_control"]
    ds_values = ss_stats["d_shared_values"]
    ds_tag = {ds: macro_name("D", ds)[1:] for ds in ds_values}
    seedsS, gridS = sorted(ss_summary.seed.unique()), sorted(ss_summary.K.unique())
    by_ds_report = {int(e["d_shared"]): e for e in data["ss_report"]["seeded_transitions"]["by_d_shared"]}
    for pol, ptag in (("pham_full", "Pham"), ("provisional", "Prov")):
        ti["kstar"]["control"][pol] = {}
        curves = {}
        for ds in ds_values:
            sub = ss_summary[ss_summary.d_shared == ds]
            table = sub.pivot(index="seed", columns="K", values=pol+"_memorized_fraction").loc[seedsS, gridS].to_numpy(float)
            curves[ds] = table
            e = ss_stats[pol]["K_star"][str(ds)]
            kstar(ti["kstar"]["control"][pol], str(ds), table, gridS, e["seed_mean"], e["ci95"],
                  macro_name("SSKstarTCI", ptag, ds_tag[ds]))
            if not np.allclose(per_seed_kstar(table, gridS), by_ds_report[ds][pol]["per_seed"], rtol=1e-9):
                raise RuntimeError(f"control per-seed K* differs from report.json (d_shared={ds}, {pol})")
        b = data["ss_report"]["seeded_transitions"]["beta_vs_d_shared"][pol]
        per_seed = kstar_slope_per_seed(curves, gridS, {ds: float(ds) for ds in ds_values})
        if not np.allclose(per_seed, b["beta_per_seed"], rtol=1e-9):
            raise RuntimeError(f"control per-seed beta differs from report.json ({pol})")
        slope(f"SSBeta{ptag}", per_seed, b["ci95"], (f"SSBetaTCI{ptag}", f"SSBetaTMean{ptag}", f"SSBetaTExclZero{ptag}"), 4)
    out["t_intervals"] = ti

    # ------------------------------------------------------------ 2. control spurious band (audit 6)
    spur = {"threshold": BAND_THRESHOLD,
            "definition": "seed-mean spurious fraction > 0.1 at any K (experiments/diffusion_aggregate.policy_transitions)",
            "source": data["sources"]["ss_summary"]["path"], "n_seeds": len(seedsS),
            "pham_full": spurious_band_summary(ss_summary, column="pham_full_spurious_fraction", threshold=BAND_THRESHOLD),
            "provisional": spurious_band_summary(ss_summary, column="provisional_spurious_fraction",
                                                 threshold=BAND_THRESHOLD),
            "null_spurious_rate_0100": ss_stats["null_spurious_rate_0100"],
            "null_macro": "SSNullSpuriousPct (existing)"}
    transitions = data["ss_transitions"].set_index("d_shared")
    for ds in ds_values:
        peak = spur["pham_full"][str(ds)]["peak_mean"]
        if not math.isclose(peak, float(transitions.loc[ds, "spurious_peak_pham_full"]), rel_tol=1e-9):
            raise RuntimeError(f"control spurious peak differs from transitions.csv (d_shared={ds})")
    N.add("SSSpurBandThresholdPct", 100*BAND_THRESHOLD, 0)
    N.add("SSSpurKTop", spur["pham_full"][str(ds_values[0])]["top_K"], 0)
    for ds in ds_values:
        e, pr = spur["pham_full"][str(ds)], spur["provisional"][str(ds)]
        N.add(macro_name("SSSpurPeakPct", ds_tag[ds]), 100*e["peak_mean"], 1)
        N.add(macro_name("SSSpurPeakSemPct", ds_tag[ds]), 100*e["peak_sem"], 1)
        N.add(macro_name("SSSpurPeakK", ds_tag[ds]), e["peak_K"], 0)
        N.add(macro_name("SSSpurKTopPct", ds_tag[ds]), 100*e["top_mean"], 1)
        N.add(macro_name("SSSpurKTopSemPct", ds_tag[ds]), 100*e["top_sem"], 1)
        N.add_text(macro_name("SSSpurPeakBand", ds_tag[ds]), "yes" if e["peak_exceeds_threshold"] else "no")
        N.add_text(macro_name("SSSpurKTopBand", ds_tag[ds]), "yes" if e["top_exceeds_threshold"] else "no")
        N.add(macro_name("SSSpurBandKMin", ds_tag[ds]), e["band_K_range"][0], 0)
        N.add(macro_name("SSSpurBandKMax", ds_tag[ds]), e["band_K_range"][1], 0)
        N.add(macro_name("SSSpurProvPeakPct", ds_tag[ds]), 100*pr["peak_mean"], 2)
    out["shared_subspace_spurious"] = spur

    # ------------------------------------------------------------ 3. pilot vs grid memorized fractions (audit 2b)
    pm = pilot_memorization(B, data["armB_pilot"])
    out["pilot_memorization"] = pm
    N.add("PilotGridMemPctPham", 100*pm["grid_pham_full"], 1)
    N.add("PilotGridMemPctProv", 100*pm["grid_provisional"], 1)
    N.add("PilotMemPctPham", 100*pm["pilot_pham_full"], 1)
    N.add("PilotMemPctProv", 100*pm["pilot_provisional"], 1)

    # ------------------------------------------------------------ 4. Mixtures endpoint change (audit 4b)
    pooled = [h1["armA"]["pham_full"]["K_star"][str(r)]["pooled"] for r in rhos]
    endpoint = endpoint_relative_change_pct(pooled)
    spread = max_relative_change_pct(pooled)
    out["endpoint_change"] = {
        "rho_first": float(rhos[0]), "rho_last": float(rhos[-1]), "pooled_Kstar_first": float(pooled[0]),
        "pooled_Kstar_last": float(pooled[-1]), "endpoint_change_Kstar_A_pct": endpoint,
        "max_rel_change_Kstar_A_pct": spread,
        "max_rel_change_definition": "100*(max-min)/min of pooled K* over rho (spread, not the endpoint change)",
        "max_rel_change_is_max_minus_min_over_min": bool(math.isclose(spread, 100*(max(pooled)-min(pooled))/min(pooled),
                                                                       rel_tol=1e-12)),
        "per_seed_beta_all_positive": bool(all(v > 0 for v in bA["beta_per_seed"]))}
    N.add("EndpointChangeKstarA", endpoint, 1)

    # ------------------------------------------------------------ 5. H2 gaps at the seed level (audit 15)
    per_run = data["armB_tS_offset_per_run"]
    gaps = seed_level_gap_summary(per_run, pairs=PAIR_ORDER, seed_column="run_seed",
                                  references={"signal": "t_S_predicted_signal", "gauss_sign": "pool_one_d_sign"})
    saved = data["armB_tS_offset"]["gaps"]
    for name, key in (("signal", "t_S_predicted_signal"), ("gauss_sign", "pool_one_d_sign")):
        run_gap = per_run.t_S_classifier-per_run["t_S_predicted_signal" if name == "signal" else "pool_one_d_sign"]
        if not math.isclose(float(run_gap.mean()), saved[key]["mean_gap"], rel_tol=1e-9) or \
                int((run_gap > 0).sum()) != int(saved[key]["runs_above_prediction"]):
            raise RuntimeError(f"seed-level gap table disagrees with armB_tS_offset/summary.json ({key})")
    out["H2_seed_level_gaps"] = {"seed_column": "run_seed", "source": data["sources"]["armB_tS_offset_per_run"]["path"],
                                 "definition": "per pair: gap averaged over K within a training seed, then mean +- "
                                               "SEM over the seeds (the 15 runs of a pair are not independent)",
                                 "gaps": gaps}
    for name, tag in (("signal", "Signal"), ("gauss_sign", "GaussSign")):
        for p in PAIR_ORDER:
            g = gaps[p][name]
            N.add_pm(macro_name("tSGapSeed", tag, pair_name[p]), g["mean"], g["sem"], 3)
            N.add(macro_name(tag+"RunsAbove", pair_name[p]), g["n_runs_positive"], 0)
        g = gaps["all"][name]
        N.add_pm(macro_name("tSGapSeed", tag, "All"), g["mean"], g["sem"], 3)
        N.add(tag+"RunsAboveAll", g["n_runs_positive"], 0)
    N.add("GapRunsTotal", gaps["all"]["signal"]["n_runs"], 0)
    N.add("GapRunsPerPair", gaps[PAIR_ORDER[0]]["signal"]["n_runs"], 0)

    # ------------------------------------------------------------ 6. Delta t_C across epsilon (audit 23)
    runs_A = {(float(e["rho"]), int(e["seed"]), int(e["K"])): ROOT/resolve_result_path(e["path"]) for e in data["armA_manifest"]["runs"]}
    eps_ref_B = B.set_index(["pair", "seed", "K"]).eps_ref
    per_arm = {}
    for arm, reg, group in (("A", regA, "rho"), ("B", regB, "pair")):
        models = reg["models"]
        per_model, stored = [], []
        for _, m in models.iterrows():
            if arm == "A":
                run = runs_A[(float(m.rho), int(m.seed), int(m.K))]
                eps_ref = float(json.loads((run/"metrics.json").read_text())["eps"])
            else:
                run = ROOT/"results/diffusion/emnist_pairs/grid"/m.pair.replace("/", "_")/f"seed{int(m.seed)}_K{int(m.K)}"
                eps_ref = float(eps_ref_B.loc[(m.pair, int(m.seed), int(m.K))])
            clones = pd.read_parquet(run/"clones.parquet")
            by_regime = regime_t_C_by_eps(clones, eps_ref=eps_ref, scales=EPS_SCALES,
                                          regimes=("memorized", "generalized"))
            per_model.append({s: {r: by_regime[r][s] for r in by_regime} for s in map(float, EPS_SCALES)})
            stored.append((m.memorized_t_C, m.generalized_t_C))
        deltas = delta_t_C_by_eps(per_model, scales=EPS_SCALES)
        recomputed = np.array([[pm_[1.]["memorized"], pm_[1.]["generalized"]] for pm_ in per_model], float)
        if not np.allclose(recomputed, np.array(stored, float), rtol=1e-12, atol=0, equal_nan=True):
            raise RuntimeError(f"Arm {arm}: t_C at eps scale 1 does not reproduce the stored per-regime t_C_distance")
        per_arm[arm] = {s: delta_sign_counts(d) for s, d in deltas.items()}
        per_arm[arm]["_delta"] = deltas
    eps_out = {"available": True, "scales": [float(s) for s in EPS_SCALES],
               "source": ("per-run clones.parquet (saved clone trajectories, regime-labelled); t_C recomputed with "
                          "diffusion_memory.metrics.t_collapse at eps = scale * eps_ref; scale 1 reproduces the "
                          "stored per-regime t_C_distance exactly (checked)"),
               "definition": "Delta t_C = t_C(generalized bases) - t_C(memorized bases), same model, both n_base >= 30",
               "by_scale": {}}
    for s in map(float, EPS_SCALES):
        tot = delta_sign_counts(np.concatenate([per_arm["A"]["_delta"][s], per_arm["B"]["_delta"][s]]))
        eps_out["by_scale"][str(s)] = {"A": per_arm["A"][s], "B": per_arm["B"][s], "total": tot}
        for tag, c in (("A", per_arm["A"][s]), ("B", per_arm["B"][s]), ("Total", tot)):
            N.add(macro_name("HThreeNegTCEps", s, tag), c["n_negative"], 0)
            N.add(macro_name("HThreeNTCEps", s, tag), c["n_finite"], 0)
            N.add(macro_name("HThreeNanTCEps", s, tag), c["n_nan"], 0)
            N.add(macro_name("HThreeZeroTCEps", s, tag), c["n_zero"], 0)
            if math.isfinite(c["mean"]):
                N.add(macro_name("HThreeDiffTCEps", s, tag), c["mean"], 3)
            else:  # no model has a finite t_C at this epsilon (no clone time with median distance below it)
                N.add_text(macro_name("HThreeDiffTCEps", s, tag), "n/a")
    one = eps_out["by_scale"]["1.0"]
    if one["total"]["n_negative"] != stats["H3"]["armA"]["pooled"]["diff_t_C_n_negative"]+\
            stats["H3"]["armB"]["pooled"]["diff_t_C_n_negative"]:
        raise RuntimeError("Delta t_C negative count at eps scale 1 differs from H3 pooled counts")
    out["dtC_eps_robustness"] = eps_out
    return out


# ------------------------------------------------------------------------------------------------- figures
def pdf_font_sizes(path) -> dict:
    """Page width (inches) and every font size (pt) drawn in a matplotlib-written PDF, read from its files.

    ``sizes`` are the ``/Fn size Tf`` operands of the page content streams, so they include the smaller glyphs of
    mathtext sub/superscripts, which ``Text.get_fontsize()`` (the base size) does not show.
    """
    import re
    import zlib
    data = Path(path).read_bytes()
    x0, y0, x1, y1 = map(float, re.search(rb"/MediaBox\s*\[\s*([-0-9. ]+)\]", data).group(1).split())
    sizes = set()
    for stream in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, re.S):
        try:
            content = zlib.decompress(stream.group(1))
        except zlib.error:
            continue
        sizes |= {float(m.group(1)) for m in re.finditer(rb"/F\d+ ([0-9.]+) Tf", content)}
    return {"width_in": (x1-x0)/72., "sizes": sorted(sizes)}


def full_size_mathtext_scripts() -> None:
    """Draw mathtext sub/superscripts at the base font size (matplotlib shrinks them to 0.7x by default).

    With 6 pt labels the default would print scripts (tick exponents 10^2, t_S, d_1, ...) at 4.2 pt, below the 6 pt
    minimum. This sets matplotlib's private mathtext constant SHRINK_FACTOR to 1, so scripts keep their raised or
    lowered position but not the smaller size. It is global to the process; tests read the saved PDFs to check it.
    """
    import matplotlib._mathtext as mathtext
    mathtext.SHRINK_FACTOR = 1.0


def _style():
    """Matplotlib defaults for figures drawn at their printed width: every size here is a print size in points."""
    import matplotlib
    matplotlib.use("Agg")
    full_size_mathtext_scripts()
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 6.5, "axes.titlesize": 6.5, "axes.labelsize": 6.5, "legend.fontsize": MIN_FONT_PT,
                         "legend.title_fontsize": MIN_FONT_PT, "xtick.labelsize": MIN_FONT_PT,
                         "ytick.labelsize": MIN_FONT_PT, "lines.linewidth": 1.0, "lines.markersize": 3.0,
                         "axes.linewidth": .6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
                         "xtick.major.width": .5, "ytick.major.width": .5, "xtick.major.pad": 2, "ytick.major.pad": 2,
                         "axes.labelpad": 2, "axes.titlepad": 3, "pdf.fonttype": 42, "ps.fonttype": 42,
                         "savefig.bbox": "standard", "savefig.pad_inches": 0, "font.family": "DejaVu Sans"})
    return plt


def _save(fig, name: str) -> list[str]:
    """Write pdf and png at the figure's own size (no cropping), so the file width is the printed width."""
    paths = []
    for ext in ("pdf", "png"):
        path = OUT/f"{name}.{ext}"
        fig.savefig(path, dpi=300)
        paths.append(_rel(path))
    return paths


def figure_F1(data: dict, plt) -> list[str]:
    from diffusion_memory.metrics import collapse_predictions  # noqa: F401  (documents the Eq. 10 source)
    curves, partA, partB = data["gate1_curves"], data["gate1_partA"], data["gate1_partB"]
    fig, ax = plt.subplots(1, 3, figsize=(PRINT_WIDTH_IN["F1"], 2.35), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    for i, (rho, g) in enumerate(curves[curves.seed == 0].groupby("rho")):
        g = g[(g.t_clone >= .02) & (g.t_clone <= 3)]
        c = LEVEL_COLOURS[i]
        ax[0].plot(g.t_clone, g.exact_sign, color=c, lw=1)
        ax[0].plot(g.t_clone, g.exact_latent, color=c, lw=1, ls="--")
        sub = g.iloc[::3]
        ax[0].plot(sub.t_clone, sub.phi_sign, "o", color=c, ms=2.6, mfc="none", mew=.7, label=f"{rho:g}")
        ax[0].plot(sub.t_clone, sub.phi_latent, "^", color=c, ms=2.4, mew=0)
    ax[0].axhline(LEVEL, color=OI["grey"], lw=.6, ls=":")
    ax[0].set_yticks(np.arange(.3, 1.01, .1))
    ax[0].set(xscale="log", xlabel="clone time $t$", ylabel=r"agreement $\phi(t)$", ylim=(.3, 1.14),
              title="(a) exact score:\nsimulation vs quadrature")
    ax[0].legend(title=r"$\rho$", loc="lower left", ncol=3, frameon=False, handlelength=.8,
                 columnspacing=.8, handletextpad=.3)
    ax[0].text(.98, .985, "solid/o: hard sign\ndashed/^: latent", transform=ax[0].transAxes, ha="right", va="top",
               fontsize=MIN_FONT_PT)
    ok = partA.dropna(subset=["exact_crossing", "measured_crossing"])
    for kind, marker, colour in (("sign", "o", OI["blue"]), ("latent", "^", OI["orange"])):
        s = ok[ok.kind == kind]
        ax[1].errorbar(s.exact_crossing, s.measured_crossing,
                       yerr=[s.measured_crossing-s.ci95_low, s.ci95_high-s.measured_crossing], fmt=marker,
                       color=colour, ms=2.6, elinewidth=.5, capsize=0, label=kind)
    lim = [0, ok[["exact_crossing", "measured_crossing"]].to_numpy().max()*1.08]
    ax[1].plot(lim, lim, color=OI["grey"], lw=.6)
    ax[1].set(xlim=lim, ylim=lim, xlabel="exact crossing", ylabel="measured crossing",
              title="(b) crossings,\nlevels 0.75 and 0.775")
    ax[1].legend(frameon=False, loc="upper left")
    for i, (K, g) in enumerate(partB.groupby("K")):
        ax[2].plot(g.predicted_biroli_eq10, g.t_C_distance, "o", color=LEVEL_COLOURS[i], label=f"K={K}")
        ax[2].plot(g.predicted_biroli_eq10, g.t_C_same_nn, "s", color=LEVEL_COLOURS[i], mfc="none", mew=.7)
    reg = data["gate1_report"]["part_b_regressions"]
    span = np.array([partB.predicted_biroli_eq10.min()*.9, partB.predicted_biroli_eq10.max()*1.05])
    ax[2].plot(span, span, color=OI["grey"], lw=.6, ls=":")
    ax[2].set(xlabel="Biroli Eq. 10 $t_C$", ylabel="measured $t_C$", title="(c) empirical-score\ncollapse")
    ax[2].legend(frameon=False, loc="upper left", handlelength=1.)
    ax[2].text(.98, .03, "o: distance\n□: same nn", transform=ax[2].transAxes, ha="right", va="bottom",
               fontsize=MIN_FONT_PT)
    fig.tight_layout(w_pad=.8, pad=.3)
    paths = _save(fig, "F1_speciation_check")
    plt.close(fig)
    _ = reg
    return paths


def figure_F2(data: dict, plt) -> list[str]:
    from matplotlib.ticker import NullFormatter
    s = data["armA_seed_summary"]
    rhos = sorted(s.rho.unique())
    fig, axes = plt.subplots(1, len(rhos), figsize=(PRINT_WIDTH_IN["F2"], 1.9), sharey=True)
    colours = {"memorized": OI["blue"], "spurious": OI["vermillion"], "generalized": OI["green"]}
    for ax, rho in zip(axes, rhos):
        g = s[s.rho == rho]
        for label, c in colours.items():
            m, e = g[f"pham_full_{label}_fraction_mean"], g[f"pham_full_{label}_fraction_sem"]
            ax.plot(g.K, m, "o-", color=c, label=label, ms=2.6)
            ax.fill_between(g.K, m-e, m+e, color=c, alpha=.25, lw=0)
        ax.axhline(.1, color=OI["grey"], lw=.6, ls=":")
        ax.set(xscale="log", title=rf"$\rho={rho:g}$", xlabel="$K$", ylim=(-.03, 1.03))
        ax.set_xticks([16, 256, 2048])
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xticklabels(["16", "256", "2048"])
        ax.set_xlim(12, 2800)
    axes[0].set_ylabel("fraction (Pham labels)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="upper center", ncol=3, handlelength=1.4, columnspacing=1.6,
               bbox_to_anchor=(.5, 1.0))
    axes[-1].text(.03, .125, "10%", transform=axes[-1].transAxes, ha="left", fontsize=MIN_FONT_PT,
                  color=OI["grey"])
    fig.tight_layout(w_pad=.4, pad=.3, rect=(0, 0, 1, .9))
    paths = _save(fig, "F2_mixtures_fractions_vs_K")
    plt.close(fig)
    return paths


def figure_F3(stats: dict, plt) -> list[str]:
    fig, ax = plt.subplots(1, 3, figsize=(PRINT_WIDTH_IN["F3"], 2.6), sharey=True)
    # (a) Mixtures: isotropic class means (flat K*)
    # Every interval is a Student-t interval over the 3 seeds around the per-seed mean
    # (stats["t_intervals"]; mean +- t_{0.975,2} * SEM), not a whole-seed bootstrap.
    tk = stats["t_intervals"]["kstar"]

    def bars(entries):
        y = np.array([e["mean"] for e in entries])
        return y, [y-np.array([e["low"] for e in entries]), np.array([e["high"] for e in entries])-y]
    a = tk["armA"]
    rhos = [float(r) for r in a]
    y, yerr = bars([a[r] for r in a])
    ax[0].errorbar(rhos, y, yerr=yerr, fmt="o-", color=OI["blue"], capsize=2, ms=3.3, label="Pham (0.1 RMS)")
    beta = stats["t_intervals"]["slopes"]["BetaA"]
    ax[0].set(xlabel=r"mean cosine $\rho$", ylabel=r"$K^*$ (mean $\pm$ $t$$\cdot$SEM, 3 seeds)", yscale="log",
              title="(a) Mixtures:\nisotropic means", xlim=(-0.06, 0.96))
    ax[0].text(.5, .95, rf"$\beta={beta['mean']:.3f}$"+"\n"+f"[{beta['low']:.3f}, {beta['high']:.3f}]",
               transform=ax[0].transAxes, ha="center", va="top", fontsize=MIN_FONT_PT)
    ax[0].legend(frameon=False, loc="lower left", handlelength=1.4)

    # (b) Letters: EMNIST letter pairs (three label policies)
    markers = {"pham_full": "o", "rms01": "s", "provisional": "D"}
    colours = {"pham_full": OI["blue"], "rms01": OI["vermillion"], "provisional": OI["green"]}
    short_label = {"pham_full": r"Pham, pair $\tau_M$", "rms01": r"Pham, $L_2=2.80$", "provisional": r"$d_1/d_2<1/3$"}
    cos = stats["arms"]["B"]["centred_cosine"]
    xs = np.array([cos[p] for p in PAIR_ORDER])
    for j, policy in enumerate(POLICIES):
        yy, yerr = bars([tk["armB"][policy][p] for p in PAIR_ORDER])
        off = (j-1)*.016
        ax[1].errorbar(xs+off, yy, yerr=yerr, fmt=markers[policy]+"-", color=colours[policy],
                       capsize=2, ms=3.0, label=short_label[policy])
    for p, x in zip(PAIR_ORDER, xs):
        ax[1].annotate(p, (x, 315), ha="center", fontsize=MIN_FONT_PT, color=OI["black"])
    ax[1].set(xlabel="centred class-mean cosine", title="(b) Letters:\nEMNIST pairs",
              xlim=(xs.min()-.08, xs.max()+.08))
    ax[1].legend(frameon=False, loc="upper right", handlelength=1.2, fontsize=MIN_FONT_PT)

    # (c) Shared-Subspace ScoreMLP control (63 models, 3 seeds)
    ss = stats["paper"]["shared_subspace_control"]
    ds_vals = np.array(ss["d_shared_values"], float)
    ss_style = [("pham_full", "o", OI["blue"], "Pham (0.1 RMS)", -0.18),
                ("provisional", "D", OI["green"], r"$d_1/d_2<1/3$", 0.18)]
    for pol, marker, col, lbl, off in ss_style:
        yy, yerr = bars([tk["control"][pol][str(int(d))] for d in ds_vals])
        ax[2].errorbar(ds_vals+off, yy, yerr=yerr, fmt=marker+"-", color=col,
                       capsize=2, ms=3.2, label=lbl)
    b_ph = stats["t_intervals"]["slopes"]["SSBetaPham"]["mean"]
    b_pr = stats["t_intervals"]["slopes"]["SSBetaProv"]["mean"]
    ax[2].set_xticks(ds_vals)
    ax[2].set_xticklabels([f"{int(d)}\n(rank {ss['union_ranks'][str(int(d))]})" for d in ds_vals], fontsize=MIN_FONT_PT)
    ax[2].set(xlabel=r"shared dimensions $d_{\mathrm{shared}}$", title="(c) Shared-subspace\ncontrol",
              xlim=(-1.2, 11.2))
    ax[2].text(.04, .97, rf"$\beta_{{\mathrm{{Pham}}}}={b_ph:.3f}$"+"\n"+rf"$\beta_{{d_1/d_2}}={b_pr:.3f}$",
               transform=ax[2].transAxes, ha="left", va="top", fontsize=MIN_FONT_PT)
    ax[2].legend(frameon=False, loc="lower right", handlelength=1.2, fontsize=MIN_FONT_PT)

    ax[0].set_ylim(290, 1900)
    from matplotlib.ticker import FixedLocator, NullFormatter
    ticks = [300, 400, 500, 700, 1000, 1400]
    for axis in ax:
        axis.yaxis.set_major_locator(FixedLocator(ticks))
        axis.yaxis.set_minor_formatter(NullFormatter())
        axis.set_yticklabels([str(t) for t in ticks])
    fig.tight_layout(w_pad=.5, pad=.3)
    paths = _save(fig, "F3_Kstar_vs_correlation")
    plt.close(fig)
    return paths


def figure_F4(data: dict, plt) -> list[str]:
    from diffusion_memory.cloning import speciation_curve_sign_quadrature_2GMM
    cfg = data["armA_manifest"]["config"]
    R, sigma = cfg["R"], cfg["sigma"]
    curves = data["armA_curves_K2048"]
    fig, ax = plt.subplots(figsize=(PRINT_WIDTH_IN["F4"], 2.4))
    t_dense = np.geomspace(.01, 3, 120)
    ref = data["armA_summary"].groupby("rho").t_S_covariance.first()
    for i, (rho, g) in enumerate(curves.groupby("rho")):
        c = LEVEL_COLOURS[i]
        agg = g.groupby("t_clone").phi_sign.agg(["mean", "std", "count"]).reset_index()
        sem = agg["std"]/np.sqrt(agg["count"])
        b = R*np.sqrt((1-rho)/2)
        exact = [speciation_curve_sign_quadrature_2GMM(t, b, sigma) for t in t_dense]
        ax.plot(t_dense, exact, color=c, lw=1, label=rf"$\rho={rho:g}$")
        ax.errorbar(agg.t_clone, agg["mean"], yerr=sem, fmt="o", color=c, ms=2.2, elinewidth=.5, mfc="none", mew=.6)
        ax.axvline(ref.loc[rho], color=c, ls=":", lw=.8)
    ax.axhline(LEVEL, color=OI["grey"], lw=.6, ls="--")
    ax.set(xscale="log", xlabel="clone time $t$", ylabel=r"hard-sign agreement $\phi(t)$", ylim=(.45, 1.03),
           title=r"Mixtures, $K=2048$: trained (o, mean$\pm$SEM) vs exact (line)")
    ax.legend(frameon=False, loc="lower left", handlelength=1.2)
    ax.text(.99, .93, "dotted: \u00bd$\\ln\\Lambda$; dashed: 0.775", transform=ax.transAxes, ha="right",
            fontsize=MIN_FONT_PT)
    fig.tight_layout(pad=.3)
    paths = _save(fig, "F4_mixtures_agreement_K2048")
    plt.close(fig)
    return paths


def figure_F5(stats: dict, data: dict, plt) -> list[str]:
    from diffusion_memory.cloning import exact_crossing
    cfg = data["armA_manifest"]["config"]
    R, sigma = cfg["R"], cfg["sigma"]
    fig, ax = plt.subplots(1, 2, figsize=(PRINT_WIDTH_IN["F5"], 3.1))
    h2 = stats["H2"]
    rhos = h2["armA"]["references"]["rho"]
    Ktop = str(stats["arms"]["A"]["K"][-1])
    dense = np.linspace(0, .95, 60)
    ax[0].plot(dense, [exact_crossing(R*np.sqrt((1-r)/2), sigma, LEVEL, kind="sign") for r in dense],
               color=OI["blue"], label="exact hard sign")
    lat = [exact_crossing(R*np.sqrt((1-r)/2), sigma, LEVEL, kind="latent") for r in dense]
    ax[0].plot(dense, lat, color=OI["orange"], ls="--", label="exact latent")
    ax[0].plot(dense, [.5*np.log(R*R*(1-r)/2+sigma**2) for r in dense], color=OI["grey"], ls=":",
               label="\u00bd$\\ln\\Lambda$")
    tsA = stats["t_intervals"]["tS"]["armA"]
    yA = np.array([tsA[str(r)]["mean"] for r in rhos])
    ax[0].errorbar(rhos, yA, yerr=[yA-[tsA[str(r)]["low"] for r in rhos], [tsA[str(r)]["high"] for r in rhos]-yA],
                   fmt="o", color=OI["black"], capsize=2, label=f"trained, $K={Ktop}$ (mean$\\pm t\\cdot$SEM)")
    sl = stats["t_intervals"]["slopes"]["tSSlopeA"]
    ax[0].set(xlabel=r"$\rho$", ylabel=r"$t_S$ (0.775 crossing)",
              title="(a) Mixtures:\n"+rf"$dt_S/d\rho={sl['mean']:.2f}$ [{sl['low']:.2f}, {sl['high']:.2f}]")
    ax[0].legend(frameon=False, loc="lower left", handlelength=1.4, labelspacing=.3)
    refs = h2["armB"]["references"]
    cos = stats["arms"]["B"]["centred_cosine"]
    xs = np.array([cos[p] for p in PAIR_ORDER])
    KtopB = str(stats["arms"]["B"]["K"][-1])
    style = [("t_S_predicted_cov", "\u00bd$\\ln\\lambda_1$", OI["grey"], "v", ":"),
             ("t_S_predicted_signal", "\u00bd$\\ln\\lambda_{sep}$", OI["black"], "^", ":"),
             ("gaussian_one_d_sign", "Gaussian 1D sign", OI["blue"], "s", "-"),
             ("gaussian_one_d_latent", "Gaussian 1D latent", OI["orange"], "s", "--"),
             ("gaussian_full_latent", "Gaussian 784D latent", OI["purple"], "D", "--"),
             ("empirical_score_K4096", "EmpiricalScore, $K=4096$", OI["green"], "P", "-")]
    for key, label, colour, marker, ls in style:
        y = [refs[key][p] for p in PAIR_ORDER]
        if key == "empirical_score_K4096":
            ci = np.array([refs["empirical_score_K4096_ci95"][p] for p in PAIR_ORDER])
            ax[1].errorbar(xs+.008, y, yerr=[y-ci[:, 0], ci[:, 1]-y], fmt=marker+ls, color=colour, capsize=2,
                           ms=3.5, label=label, lw=.9)
        else:
            ax[1].plot(xs, y, marker=marker, ls=ls, color=colour, ms=3, label=label, lw=.9)
    tsB = stats["t_intervals"]["tS"]["armB"]
    yB = np.array([tsB[p]["mean"] for p in PAIR_ORDER])
    ax[1].errorbar(xs-.008, yB, yerr=[yB-[tsB[p]["low"] for p in PAIR_ORDER], [tsB[p]["high"] for p in PAIR_ORDER]-yB],
                   fmt="o-", color=OI["vermillion"], capsize=2, ms=3.8, lw=1.3,
                   label=f"trained U-Net, $K={KtopB}$ (mean$\\pm t\\cdot$SEM)")
    for p, x in zip(PAIR_ORDER, xs):
        ax[1].annotate(p, (x, .74), ha="center", fontsize=MIN_FONT_PT)
    slB = stats["t_intervals"]["slopes"]["tSSlopeBCos"]
    ax[1].set(xlabel="centred cosine of the class means", ylabel=r"$t_S$ (0.775 crossing)", ylim=(.68, 2.1),
              xlim=(xs.min()-.06, xs.max()+.06),
              title="(b) Letters:\n"+rf"$dt_S/d\cos={slB['mean']:.2f}$ [{slB['low']:.2f}, {slB['high']:.2f}]")
    handles, labels = ax[1].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="lower center", ncol=3, handlelength=1.6, columnspacing=.7,
               labelspacing=.3, bbox_to_anchor=(.5, 0.0))
    fig.tight_layout(w_pad=.8, pad=.3, rect=(0, .19, 1, 1))
    paths = _save(fig, "F5_tS_vs_correlation")
    plt.close(fig)
    return paths


def figure_F6(stats: dict, data: dict, figdata: dict, plt) -> list[str]:
    fig, axes = plt.subplots(4, 2, figsize=(PRINT_WIDTH_IN["F6"], 5.1))
    regA, regB = data["armA_regimes"], data["armB_summary"]
    traj = stats["H3"]["trajectories"]
    panels = [("A", r, traj["armA"][str(r)], "t_S_sign", stats["H1"]["armA"]["pham_full"]["spurious"][str(r)])
              for r in figdata["rhos"]]
    panels += [("B", p, traj["armB"][p], "t_S", stats["H1"]["armB"]["pham_full"]["spurious"][p]) for p in PAIR_ORDER]
    slots = [axes[0, 0], axes[0, 1], axes[1, 0], axes[1, 1], axes[2, 0], axes[2, 1], axes[3, 0]]
    for ax, (arm, level, t, key, spur) in zip(slots, panels):
        K = np.array(t["K"])
        ax.errorbar(K, t[key+"_mean"], yerr=t[key+"_sem"], fmt="-", color=OI["blue"], lw=1, capsize=1.5)
        ax.errorbar(K, t["t_C_mean"], yerr=t["t_C_sem"], fmt="-", color=OI["vermillion"], lw=1, capsize=1.5)
        reg = regA[regA.rho == level] if arm == "A" else regB[regB.pair == level]
        for regime, marker in (("memorized", "o"), ("generalized", "^")):
            ok = reg[reg[f"{regime}_n_base"] >= 30]
            if len(ok):
                g = ok.groupby("K")[[f"{regime}_t_S", f"{regime}_t_C"]].mean()
                ax.plot(g.index, g[f"{regime}_t_S"], marker, color=OI["blue"], ms=3, mfc="none" if regime == "memorized"
                        else OI["blue"], mew=.7)
                ax.plot(g.index, g[f"{regime}_t_C"], marker, color=OI["vermillion"], ms=3,
                        mfc="none" if regime == "memorized" else OI["vermillion"], mew=.7)
        if spur["band_K_range"]:
            ax.axvspan(*spur["band_K_range"], color=OI["yellow"], alpha=.35, lw=0)
        ax.axvline(spur["K_spur"], color=OI["grey"], ls=":", lw=.8)
        head = rf"Mixtures, $\rho={level:g}$" if arm == "A" else f"Letters, {level}"
        note = (f"no >10% band (peak {spur['spurious_peak_mean']:.3f})" if not spur["band_K_range"]
                else "spurious band shaded")
        ax.set_xscale("log")
        ax.set_title(head+"\n"+note, fontsize=MIN_FONT_PT, linespacing=1.2)
        ax.set_ylim(bottom=0)
    for ax in axes[:, 0]:
        ax.set_ylabel("time")
    for ax in slots:
        ax.set_xlabel("$K$")
    legend_ax = axes[3, 1]
    legend_ax.axis("off")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=OI["blue"], label=r"$t_S$ (all bases, mean$\pm$SEM)"),
               Line2D([], [], color=OI["vermillion"], label=r"$t_C$ (distance, $\epsilon$)"),
               Line2D([], [], color=OI["black"], marker="o", ls="", mfc="none", label=r"memorized bases ($n\geq30$)"),
               Line2D([], [], color=OI["black"], marker="^", ls="", label=r"generalized bases ($n\geq30$)"),
               Line2D([], [], color=OI["grey"], ls=":", label="$K_{spur}$ (Pham labels)")]
    legend_ax.legend(handles=handles, frameon=False, loc="center", fontsize=MIN_FONT_PT, handlelength=1.4, labelspacing=.5)
    fig.tight_layout(w_pad=.8, h_pad=.6, pad=.3)
    paths = _save(fig, "F6_tS_tC_vs_K")
    plt.close(fig)
    return paths


def figure_F7(stats: dict, data: dict, plt) -> list[str]:
    from matplotlib.gridspec import GridSpec
    from matplotlib.ticker import FixedLocator, NullFormatter
    fig = plt.figure(figsize=(PRINT_WIDTH_IN["F7"], 4.4))
    outer = GridSpec(2, 1, figure=fig, hspace=.5, left=.095, right=.985, top=.955, bottom=.08)
    top_gs = outer[0].subgridspec(1, 2, wspace=.32)
    bot_gs = outer[1].subgridspec(1, 3, wspace=.62)
    ax00 = fig.add_subplot(top_gs[0, 0])
    ax01 = fig.add_subplot(top_gs[0, 1])
    ax10 = fig.add_subplot(bot_gs[0, 0])
    ax11 = fig.add_subplot(bot_gs[0, 1])
    ax12 = fig.add_subplot(bot_gs[0, 2])

    eps_colour = {"0.25": OI["sky"], "0.5": OI["blue"], "1.0": OI["vermillion"]}
    regA = data["armA_regimes"]
    for rho, ls in ((0., "-"), (.9, "--")):
        g = regA[regA.rho == rho].groupby("K")
        for scale, c in eps_colour.items():
            m = g[f"t_C_eps{scale}"].mean()
            e = g[f"t_C_eps{scale}"].std(ddof=1)/np.sqrt(g.size())
            ax00.errorbar(m.index, m, yerr=e, color=c, ls=ls, lw=.9, capsize=1.2)
    ax00.set(xscale="log", xlabel="$K$", ylabel="$t_C$ (distance)", title=r"(a) Mixtures: $t_C$ vs $\epsilon$")
    from matplotlib.lines import Line2D
    eps_handles = [Line2D([], [], color=c, lw=.9, label=rf"$\epsilon\times${float(scale):g}")
                   for scale, c in eps_colour.items()]
    ax00.legend(handles=eps_handles+[Line2D([], [], color="k", lw=.9, ls="-", label=r"$\rho=0$"),
                                     Line2D([], [], color="k", lw=.9, ls="--", label=r"$\rho=0.9$")],
                frameon=False, fontsize=MIN_FONT_PT, loc="upper right", handlelength=1.6, labelspacing=.25)

    B = data["armB_summary"]
    for p, ls in (("O/V", "-"), ("E/R", "--")):
        g = B[B.pair == p].groupby("K")
        for scale, c in eps_colour.items():
            m = g[f"t_C_eps{scale}"].mean()
            e = g[f"t_C_eps{scale}"].std(ddof=1)/np.sqrt(g.size())
            ax01.errorbar(m.index, m, yerr=e, color=c, ls=ls, lw=.9, capsize=1.2)
    ax01.set(xscale="log", xlabel="$K$", ylabel="$t_C$ (distance)", title=r"(b) Letters: $t_C$ vs $\epsilon$")
    ax01.legend(handles=eps_handles+[Line2D([], [], color="k", lw=.9, ls="-", label="O/V"),
                                     Line2D([], [], color="k", lw=.9, ls="--", label="E/R")],
                frameon=False, fontsize=MIN_FONT_PT, loc="upper right", handlelength=1.6, labelspacing=.25)

    bands = data["armA_bands"]
    sel = bands[(bands.pool == "full") & np.isclose(bands.delta_s_rms, .1)]
    for i, (rho, g) in enumerate(sel.groupby("rho")):
        ax10.plot(g.delta_m_rms, g.K_star_seed_mean_curve, "o-", color=LEVEL_COLOURS[i], ms=2.6, label=rf"$\rho={rho:g}$")
    ax10.axvline(.1, color=OI["grey"], ls=":", lw=.8)
    ax10.set(xlabel=r"$\delta_m$ (RMS)", ylabel="$K^*$ (seed-mean)",
             title=r"(c) Mixtures: $K^*$ vs $\delta_m$")
    ax10.legend(frameon=False, loc="upper left", fontsize=MIN_FONT_PT, handlelength=1.2)

    # (d) Letters: fixed-tau_M sweep (strictly monotone O/V > T/X > E/R for tau_M in [0.75, 6.0] L2)
    sweep_df = pd.DataFrame(stats["paper"]["armB_fixed_tau_sweep"]["rows"])
    pair_style = [("O/V", "OV", OI["blue"], "o"), ("T/X", "TX", OI["orange"], "s"), ("E/R", "ER", OI["vermillion"], "^")]
    for p, tag, col, mk in pair_style:
        ax11.plot(sweep_df["tau_L2"], sweep_df[f"K_star_{tag}"], mk+"-", color=col, ms=2.4, lw=1.0, label=p)
    ax11.axvline(2.80, color=OI["grey"], ls=":", lw=.8)
    ax11.axvspan(0.75, 6.0, color=OI["sky"], alpha=.08, lw=0)
    ax11.set(xlabel=r"fixed $\tau_M$ ($L_2$)", ylabel="$K^*$ (pooled)", yscale="log",
             title=r"(d) Letters: $K^*$ vs fixed $\tau_M$", xlim=(0.2, 6.2), ylim=(320, 1550))
    ticks_d = [400, 600, 1000, 1400]
    ax11.yaxis.set_major_locator(FixedLocator(ticks_d))
    ax11.yaxis.set_minor_formatter(NullFormatter())
    ax11.set_yticklabels([str(t) for t in ticks_d])
    ax11.text(.97, .05, "O/V>T/X>E/R\nfor [0.75, 6.0]", transform=ax11.transAxes, ha="right", va="bottom",
              fontsize=MIN_FONT_PT, color=OI["black"])
    ax11.legend(frameon=False, loc="upper left", fontsize=MIN_FONT_PT, handlelength=1.2)

    colours = {"pham_full": OI["blue"], "rms01": OI["vermillion"], "provisional": OI["green"]}
    short_lbl = {"pham_full": r"pair $\tau_M$", "rms01": r"$L_2{=}2.80$", "provisional": r"$d_1/d_2$"}
    width = .26
    for j, policy in enumerate(POLICIES):
        e = stats["H1"]["armB"][policy]["K_star"]
        y = np.array([e[p]["seed_mean"] for p in PAIR_ORDER])
        s = np.array([e[p]["seed_sem"] for p in PAIR_ORDER])
        ax12.bar(np.arange(3)+(j-1)*width, y, width, yerr=s, color=colours[policy], capsize=1.2,
                 label=short_lbl[policy], error_kw={"elinewidth": .6})
    ax12.set_xticks(np.arange(3))
    ax12.set_xticklabels(PAIR_ORDER)
    ax12.set(ylabel=r"$K^*$ (mean$\pm$SEM)", title="(e) Letters: label policy", ylim=(0, 920))
    ax12.legend(frameon=False, loc="upper right", fontsize=MIN_FONT_PT, ncol=1, handlelength=1.1, labelspacing=.25)

    paths = _save(fig, "F7_sensitivity")
    plt.close(fig)
    return paths


def make_figures(stats: dict, data: dict, figdata: dict) -> dict:
    plt = _style()
    return {"F1": figure_F1(data, plt), "F2": figure_F2(data, plt), "F3": figure_F3(stats, plt),
            "F4": figure_F4(data, plt), "F5": figure_F5(stats, data, plt), "F6": figure_F6(stats, data, figdata, plt),
            "F7": figure_F7(stats, data, plt)}


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def main(seed: int = 0, n_boot: int = 1000, figures: bool = True) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass
    OUT.mkdir(parents=True, exist_ok=True)
    data = load_inputs()
    stats, numbers, figdata = analyse(data, seed=seed, n_boot=n_boot)
    if figures:
        stats["figures"] = make_figures(stats, data, figdata)
    (OUT/"stats.json").write_text(json.dumps(_jsonable(stats), indent=2)+"\n", encoding="utf-8")
    (OUT/"numbers.tex").write_text(numbers.render(source=f"experiments/diffusion_analysis.py --seed {seed}"),
                                   encoding="utf-8")
    sweep_csv = pd.DataFrame(stats["paper"]["armB_fixed_tau_sweep"]["rows"])
    sweep_csv.insert(0, "seed", seed)
    sweep_csv.to_csv(OUT/"armB_fixed_tau_sweep.csv", index=False)
    print(f"wrote {len(numbers.entries)} macros, stats.json, figures: {sorted(stats.get('figures', {}))}")
    print("arms_disagree:", stats["arm_agreement"]["arms_disagree"])
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    main(seed=args.seed, n_boot=args.n_boot, figures=not args.no_figures)
