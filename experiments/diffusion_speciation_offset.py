"""Letters diagnostic: why is the measured t_S below t_S_predicted_signal = 0.5 ln(lambda_sep) in all 45 runs?

t_S_classifier is the 0.775 crossing of the clone-agreement curve. 0.5 ln(lambda_sep) is Biroli's scaling
estimate, not that crossing. This script computes the 0.775 crossing that a Gaussian model of the same pair
predicts, so the two can be compared at the same level:

- one_d: the exact two-Gaussian crossing along the separation direction e, using the half-separation
  m = ||mu_a - mu_b||/2 and the within-class spread sigma_sep^2 = e^T S e. It has two observables:
  latent 0.5 ln(m^2/u^2 + 1 - sigma^2) and sign (root finding).
- full: the exact latent crossing for two Gaussians with the pooled 784x784 within-class covariance S.
  Its agreement is f(s_t/2) with s_t^2 = e^{-2t} D^T (e^{-2t} S + (1-e^{-2t}) I)^{-1} D.

Each is computed from the full training pool of the pair, and also from each run's own training subset,
which is rebuilt with subsample_balanced and checked against the run's data_sha256.

Non-Gaussian reference (``empirical_score`` in summary.json): the exact EmpiricalScore of the K=4096 seed-``--seed``
training subset of each pair (the subset of run seed{seed}_K4096, hash-checked), cloned with the Letters protocol
(grid_N=500, 25 clone times geomspace(0.01, 3), t_min=1e-3, Tweedie endpoint) and labelled by the frozen
PairClassifier. It keeps the real, bounded stroke geometry that the Gaussian models above replace by an
unbounded Gaussian.

Usage: python experiments/diffusion_speciation_offset.py --seed 0
Outputs: results/diffusion/diagnostics/emnist_pairs_tS_offset/{per_run.csv, summary.json, empirical_score_curves.csv}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diffusion_memory.cloning import _latent_f, exact_crossing, latent_root  # noqa: E402

LEVEL = .775


def pair_gaussian_model(A: np.ndarray, B: np.ndarray) -> dict:
    """Two-class Gaussian model with the step-2 conventions (pooled covariance (S_a+S_b)/2, biased).

    Returns the mean difference D, its half-length, sigma_sep (spread along D), lambda_sep
    (= e^T (S + D D^T/4) e, as in diffusion_memory.data.pair_statistics) and the eigenpairs of S
    (eigenvalues clipped at 0).
    """
    A = np.asarray(A, dtype=np.float64).reshape(len(A), -1)
    B = np.asarray(B, dtype=np.float64).reshape(len(B), -1)
    mu_a, mu_b = A.mean(0), B.mean(0)
    Ac, Bc = A-mu_a, B-mu_b
    S = .5*(Ac.T@Ac/len(A)+Bc.T@Bc/len(B))
    D = mu_a-mu_b
    e = D/np.linalg.norm(D)
    evals, evecs = np.linalg.eigh(S)
    sigma_sep2 = float(e@S@e)
    return {"D": D, "half_separation": float(np.linalg.norm(D)/2), "sigma_sep": float(np.sqrt(sigma_sep2)),
            "lambda_sep": sigma_sep2+float(np.linalg.norm(D)**2/4), "evals": np.clip(evals, 0., None),
            "evecs": evecs}


def _s_t(D: np.ndarray, evals: np.ndarray, evecs: np.ndarray, t: float) -> float:
    c2 = (evecs.T@D)**2
    decay = np.exp(-2*t)
    return float(np.sqrt(decay*np.sum(c2/(decay*evals+1-decay))))


def gaussian_latent_curve(D: np.ndarray, evals: np.ndarray, evecs: np.ndarray, t: float) -> float:
    """Exact latent agreement f(s_t/2) of two equal-weight Gaussians N(+-D/2, S) under the OU process."""
    return _latent_f(_s_t(D, evals, evecs, t)/2)


def gaussian_latent_crossing(D: np.ndarray, evals: np.ndarray, evecs: np.ndarray, level: float = LEVEL,
                             t_lo: float = 1e-8, t_hi: float = 30.) -> float:
    """Time at which the exact latent agreement falls to ``level``; NaN when it starts below it."""
    u = latent_root(level)
    g = lambda t: _s_t(D, evals, evecs, t)/2-u  # noqa: E731
    if g(t_lo) < 0:
        return float("nan")
    return float(brentq(g, t_lo, t_hi, xtol=1e-13, rtol=1e-13))


def _predictions(model: dict, prefix: str) -> dict:
    m, s = model["half_separation"], model["sigma_sep"]
    return {f"{prefix}_half_separation": m, f"{prefix}_sigma_sep": s, f"{prefix}_lambda_sep": model["lambda_sep"],
            f"{prefix}_half_ln_lambda_sep": .5*np.log(model["lambda_sep"]),
            f"{prefix}_one_d_latent": exact_crossing(m, s, LEVEL, kind="latent"),
            f"{prefix}_one_d_sign": exact_crossing(m, s, LEVEL, kind="sign"),
            f"{prefix}_full_latent": gaussian_latent_crossing(model["D"], model["evals"], model["evecs"], LEVEL)}


def empirical_score_crossings(points, label_fn, *, n_base: int, grid_N: int, clone_times, seed: int,
                              device: str = "cpu", dtype=None, batch_size: int | None = None,
                              n_boot: int = 1000) -> dict:
    """Clone-agreement crossings of the exact empirical score of ``points`` (Letters cloning protocol).

    Runs ``n_base`` reverse-SDE base trajectories from T=10 to t_min=1e-3 on a geometric grid of ``grid_N``
    steps, two fresh-noise clones from each stored state, Tweedie endpoints, and labels them with
    ``label_fn``. Returns the agreement curve, the 0.775 (``t_S``) and 0.75 (``t_half``) crossings
    interpolated in ln t, a whole-trajectory bootstrap CI for t_S, the same_nn collapse time, and the
    agreement at the smallest clone time. The noise generator is seeded with ``seed + 1_000_003``, as in
    the trained-model evaluation.
    """
    import torch
    from diffusion_memory.cloning import speciation_curve_cloning
    from diffusion_memory.metrics import agreement_curve, bootstrap_crossing, t_collapse, t_half
    from diffusion_memory.scores import EmpiricalScore

    dtype = dtype or torch.float64
    points = torch.as_tensor(points).to(device=device, dtype=dtype)
    gen = torch.Generator(device=device).manual_seed(seed+1_000_003)
    clones = speciation_curve_cloning(EmpiricalScore(points), points.shape[1], n_base, clone_times, label_fn,
                                      train_points=points, grid_N=grid_N, gen=gen,
                                      batch_size=batch_size or n_base, t_min=1e-3, T=10., device=device,
                                      dtype=dtype)
    curve = agreement_curve(clones)
    boot = bootstrap_crossing(clones, LEVEL, seed=seed, n_boot=n_boot)
    return {"seed": seed, "K": len(points), "n_base": n_base, "grid_N": grid_N, "curve": curve,
            "t_S": t_half(curve, LEVEL), "t_half": t_half(curve, .75), "ci95": boot["ci95"],
            "valid_resamples": boot["valid_resamples"], "n_boot": n_boot,
            "t_C_same_nn": t_collapse(clones, method="same_nn", K=len(points)) if len(points) > 1 else float("nan"),
            "phi_at_first_time": float(curve.phi.iloc[0]), "first_clone_time": float(curve.t_clone.iloc[0])}


def _empirical_reference(pairs: dict, pool: dict, grid_dir: Path, seed: int, n_base: int, grid_N: int,
                         n_clone_times: int) -> tuple[dict, pd.DataFrame]:
    """Exact EmpiricalScore crossings on each pair's K=4096 subset of run seed{seed}_K4096."""
    import torch
    from scipy.stats import norm
    from diffusion_memory.data import subsample_balanced
    from diffusion_memory.models import PairClassifier

    K, out, curves = 4096, {}, []
    for name, (images, labels, pool_pred) in pool.items():
        stem = name.replace("/", "_")
        subset, sub_labels = subsample_balanced(images, labels, K, seed)
        flat = np.ascontiguousarray(subset.reshape(K, 784), dtype=np.float32)
        metrics = json.loads((grid_dir/stem/f"seed{seed}_K{K}"/"metrics.json").read_text())
        if metrics["identity"]["data_sha256"] != hashlib.sha256(flat.tobytes()).hexdigest():
            raise RuntimeError(f"{name}: rebuilt K={K} subset does not match seed{seed}_K{K} data_sha256")
        checkpoint = ROOT/"results/diffusion/emnist_pairs/classifiers"/f"{stem}.pt"
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != metrics["identity"]["classifier_sha256"]:
            raise RuntimeError(f"{name}: classifier checkpoint differs from the one used by the grid")
        classifier = PairClassifier().cuda().eval()
        classifier.load_state_dict(torch.load(checkpoint, map_location="cuda", weights_only=False)["model"])

        def label_fn(x):
            return torch.cat([classifier(b.reshape(-1, 1, 28, 28).float()).argmax(-1) for b in x.split(512)])

        points = torch.tensor(flat, device="cuda")
        with torch.no_grad():
            accuracy = float((label_fn(points).cpu().numpy() == sub_labels).mean())
            result = empirical_score_crossings(points, label_fn, n_base=n_base, grid_N=grid_N,
                                               clone_times=np.geomspace(.01, 3., n_clone_times), seed=seed,
                                               device="cuda", dtype=torch.float32)
        curve = result.pop("curve")
        curve.insert(0, "pair", name)
        curve.insert(0, "seed", seed)
        curves.append(curve)
        m, s = pool_pred["pool_half_separation"], pool_pred["pool_sigma_sep"]
        out[name] = result | {"classifier_accuracy_on_subset_t0": accuracy,
                              "classifier_sha256": metrics["identity"]["classifier_sha256"],
                              "data_sha256": metrics["identity"]["data_sha256"],
                              "gaussian_one_d_overlap_t0": float(norm.cdf(-m/s)), "m_over_sigma_sep": m/s,
                              "pool_one_d_sign": pool_pred["pool_one_d_sign"],
                              "pool_one_d_latent": pool_pred["pool_one_d_latent"],
                              "pool_full_latent": pool_pred["pool_full_latent"],
                              "pool_half_ln_lambda_sep": pool_pred["pool_half_ln_lambda_sep"],
                              "dtype": "float32", "device": "cuda"}
        print(f"EmpiricalScore {name}: t_S {result['t_S']:.4f} CI [{result['ci95'][0]:.4f}, {result['ci95'][1]:.4f}]"
              f"  t_half {result['t_half']:.4f}  subset accuracy {accuracy:.4f}", flush=True)
    return out, pd.concat(curves, ignore_index=True)


def _sem(x: np.ndarray) -> float:
    return float(np.std(x, ddof=1)/np.sqrt(len(x)))


def main(seed: int = 0, emnist_root: str | None = None, grid: str = "results/diffusion/emnist_pairs/grid",
         output: str = "results/diffusion/diagnostics/emnist_pairs_tS_offset", empirical_n_base: int = 400,
         empirical_grid_N: int = 500) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    from diffusion_memory.data import load_emnist_letters, subsample_balanced
    from experiments.diffusion_sweep import armB_runs, load_armB_config

    cfg = load_armB_config(str(ROOT/"configs/emnist_pairs.yaml"))
    pairs = {p["name"]: p for p in __import__("yaml").safe_load((ROOT/"configs/emnist_pairs_letters.yaml").read_text())["pairs"]}
    root = emnist_root or str(ROOT/cfg.emnist_root)
    grid_dir, out = ROOT/grid, ROOT/output
    out.mkdir(parents=True, exist_ok=True)
    pool, rows = {}, []
    for run in armB_runs(cfg):
        name, run_seed, K = run["pair"], run["seed"], run["K"]
        if name not in pool:
            images, labels, _ = load_emnist_letters(pairs[name]["classes"], split="train", root=root, download=False)
            model = pair_gaussian_model(images[labels == 0], images[labels == 1])
            if not np.isclose(model["lambda_sep"], pairs[name]["lambda_sep"], rtol=1e-9):
                raise RuntimeError(f"{name}: pool lambda_sep {model['lambda_sep']} != armB_pairs.yaml")
            pool[name] = (images, labels, _predictions(model, "pool"))
        images, labels, pool_pred = pool[name]
        subset, sub_labels = subsample_balanced(images, labels, K, run_seed)
        data_hash = hashlib.sha256(np.ascontiguousarray(subset.reshape(K, 784), dtype=np.float32).tobytes()).hexdigest()
        metrics = json.loads((grid_dir/run["pair_dir"]/f"seed{run_seed}_K{K}"/"metrics.json").read_text())
        if metrics["identity"]["data_sha256"] != data_hash:
            raise RuntimeError(f"{name} seed{run_seed} K{K}: rebuilt subset does not match the run's data_sha256")
        sub_pred = _predictions(pair_gaussian_model(subset[sub_labels == 0], subset[sub_labels == 1]), "subset")
        rows.append({"seed": seed, "pair": name, "run_seed": run_seed, "K": K,
                     "memorized_fraction": metrics["pham_full_memorized_fraction"],
                     "t_S_classifier": metrics["t_S_classifier"],
                     "ci95_low": metrics["t_S_bootstrap"]["ci95"][0], "ci95_high": metrics["t_S_bootstrap"]["ci95"][1],
                     "t_S_predicted_signal": metrics["t_S_predicted_signal"]} | pool_pred | sub_pred)
    df = pd.DataFrame(rows)
    df.to_csv(out/"per_run.csv", index=False)
    predictors = ["t_S_predicted_signal", "pool_one_d_latent", "pool_one_d_sign", "pool_full_latent",
                  "subset_one_d_sign", "subset_full_latent"]
    summary = {"seed": seed, "level": LEVEL, "n_runs": len(df), "source_grid": grid,
               "pool": {name: {k: v for k, v in p[2].items()} for name, p in pool.items()}, "gaps": {}}
    for col in predictors:
        gap = (df.t_S_classifier-df[col]).to_numpy()
        inside = ((df.ci95_low <= df[col]) & (df[col] <= df.ci95_high)).to_numpy()
        entry = {"mean_gap": float(np.nanmean(gap)), "sem_gap": _sem(gap[np.isfinite(gap)]),
                 "min_gap": float(np.nanmin(gap)), "max_gap": float(np.nanmax(gap)),
                 "runs_above_prediction": int(np.sum(gap > 0)), "runs_with_prediction_inside_ci95": int(inside.sum()),
                 "by_pair": {}}
        for name, g in df.groupby("pair"):
            pg = (g.t_S_classifier-g[col]).to_numpy()
            entry["by_pair"][name] = {"mean_gap": float(pg.mean()), "sem_gap": _sem(pg)}
        summary["gaps"][col] = entry
    empirical, curves = _empirical_reference(pairs, pool, grid_dir, seed, empirical_n_base, empirical_grid_N,
                                             cfg.n_clone_times)
    curves.to_csv(out/"empirical_score_curves.csv", index=False)
    for name, entry in empirical.items():
        trained = df[(df.pair == name) & (df.K == 4096)].t_S_classifier.to_numpy()
        entry["unet_K4096_t_S_mean"], entry["unet_K4096_t_S_sem"] = float(trained.mean()), _sem(trained)
        entry["unet_K4096_minus_empirical"] = float(trained.mean()-entry["t_S"])
    summary["empirical_score"] = {"description": "exact EmpiricalScore of the K=4096 seed-{seed} subset, Letters "
                                  "cloning protocol, frozen PairClassifier labels".format(seed=seed),
                                  "level": LEVEL, "by_pair": empirical}
    (out/"summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    for col in predictors:
        e = summary["gaps"][col]
        print(f"{col:22s} gap mean {e['mean_gap']:+.3f} ± {e['sem_gap']:.3f}  range [{e['min_gap']:+.3f}, "
              f"{e['max_gap']:+.3f}]  above {e['runs_above_prediction']}/45  inside CI {e['runs_with_prediction_inside_ci95']}/45")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--emnist-root", default=None)
    parser.add_argument("--empirical-n-base", type=int, default=400)
    parser.add_argument("--empirical-grid-N", type=int, default=500)
    args = parser.parse_args()
    main(seed=args.seed, emnist_root=args.emnist_root, empirical_n_base=args.empirical_n_base,
         empirical_grid_N=args.empirical_grid_N)
