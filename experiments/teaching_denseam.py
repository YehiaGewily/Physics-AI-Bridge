"""Teaching paper (Prompt 5.7): dense associative memory capacity on the 26 EMNIST uppercase letters.

Model (Krotov & Hopfield 2016): E(sigma) = -sum_mu F(xi^mu . sigma), F(x) = x^n, spins +1/-1.
n = 2 is the classical Hebbian Hopfield model up to constants: E_dense = -sigma^T W sigma with
W = sum_mu xi xi^T (diagonal included) = 2 E_Hopfield(W) = 2 E_Hopfield(W, zero diagonal) - N*P.

Asynchronous rule, polynomial form (used as is also for odd n; for n = 3 this is the literature's convention,
F is then odd and the inverted pattern -xi is NOT an attractor):
    sigma_i <- sign( sum_mu [F(xi^mu . sigma^(i+)) - F(xi^mu . sigma^(i-))] ),   tie -> keep sigma_i,
where sigma^(i+-) is sigma with spin i set to +-1. The rule moves to the lower-energy state, so E never rises.
All arithmetic is exact int64 (|xi.sigma| <= N = 100, so (xi.sigma)^4 <= 1e8).

Patterns: one prototype per letter A-Z = class mean over the EMNIST *Balanced* train split (the split used by
experiments/emnist_pair_selection.py), upright, ink = +1. Pipeline per letter:
  1. mean image in [0, 1] (28x28);
  2. zero-pad one pixel on every side (30x30; background = 0) and average 3x3 blocks -> 10x10, N = 100
     (Part 2's letter convention: 10x10 grid, spins +1/-1, flattened to 100);
  3. min-max scale the 10x10 mean to [0, 1] and threshold at 0.5: +1 if strictly above, else -1.
(Choice of 0.5-after-min-max over the median: the median forces every prototype to exactly 50% ink, which
fattens the thin strokes of letters; 0.5 of the peak keeps strokes. The choice was fixed before looking at results.)
Note: EMNIST Balanced merges upper- and lower-case for several letters, so those class means mix both cases.

Capacity run (per seed in --seeds): the letters are added in a seeded random order; for each n in {2, 3, 4} and
P = 1..26 the first P letters are stored. Measured: (a) fraction of stored patterns that are fixed points;
(b) retrieval = fraction of stored patterns recovered exactly (overlap 1) from a cue with 10% of spins flipped
(10 of 100, seeded), by asynchronous sweeps in a seeded random order until a full sweep changes nothing
(cap --max-sweeps; non-converged cues are counted). The cues and sweep orders depend on (seed, letter) only, so the
same cue is used for every n and every P (paired comparison; only the model changes).
Reported: mean +- SEM over seeds, SEM = std(ddof=1)/sqrt(n_seeds).

Control pattern sets (same N, same paired cues/sweep orders, same seeds and P = 1..26, same n): the column
``pattern_set`` is "letters" (above), "random" (i.i.d. +-1 with p = 1/2: uncorrelated) or "sparse" (i.i.d. with
P(+1) = the letters' mean ink fraction: same sparsity, no pixel structure). Control patterns are drawn per seed from
np.random.default_rng([seed, code]) with code 1001 (random) / 1002 (sparse), a stream independent of the one that
draws letter order, cue flips and sweep orders (np.random.default_rng(seed)); row k of a control set plays the role of
letter k, so the cue flips and sweep orders are shared with the letters.
Crude cross-talk estimate (an ESTIMATE, not a fit): with typical overlap q the other P-1 patterns add cross-talk
~ P q^n against the signal ~ 1 (in units of N^n), so stability is lost at P ~ q^-(n-1); q = measured mean |overlap| of
the letters.

Outputs (results/teaching/): denseam_capacity.csv, denseam_capacity_summary.csv, denseam_summary.json,
prototype_overlaps.csv, control_overlaps.csv, F_denseam_capacity.{pdf,png}, F_prototypes.{pdf,png},
numbers_teaching.tex.
Every output carries the seed(s). Needs torch + torchvision only to read EMNIST (no download by default).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import string
import sys
from typing import Optional, Sequence

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

OUT = os.path.join("results", "teaching")
LETTERS = list(string.ascii_uppercase)
NS = (2, 3, 4)
N_WORDS = {2: "Two", 3: "Three", 4: "Four"}
RETRIEVAL_THRESHOLD = 0.9
PATTERN_SETS = ("letters", "random", "sparse")
CONTROL_CODES = {"random": 1001, "sparse": 1002}
SET_LABELS = {"letters": "EMNIST letters", "random": "random, $p=1/2$", "sparse": "random, letter sparsity"}
SET_TAGS = {"random": "Rand", "sparse": "Sparse"}  # macro name infixes (letters keep the original names)
FIG_WIDTH_IN = 3.4  # single AJP column
FIG_MIN_FONT_PT = 7.0
BINARIZATION = ("class mean over EMNIST Balanced train -> [0,1] -> zero-pad 1px, 3x3 block average to 10x10 -> "
                "min-max scale to [0,1] -> +1 if > 0.5 else -1 (ink = +1)")


# ------------------------------------------------------------------------------------------- the model
def energy(xi: np.ndarray, sigma: np.ndarray, n: int) -> int:
    """E(sigma) = -sum_mu (xi^mu . sigma)^n for integer patterns ``xi`` (P, N) and spins ``sigma`` (N,)."""
    m = np.asarray(xi, dtype=np.int64) @ np.asarray(sigma, dtype=np.int64)
    return -int(np.sum(m ** n))


def local_field(xi: np.ndarray, sigma: np.ndarray, n: int) -> np.ndarray:
    """Field h_i = sum_mu [F(xi.sigma^(i+)) - F(xi.sigma^(i-))] for every spin i (exact int64, shape (N,))."""
    xi = np.asarray(xi, dtype=np.int64)
    sigma = np.asarray(sigma, dtype=np.int64)
    s0 = (xi @ sigma)[:, None] - xi * sigma[None, :]  # overlap with spin i removed, (P, N)
    return np.sum((s0 + xi) ** n - (s0 - xi) ** n, axis=0)


def update_spin(xi: np.ndarray, sigma: np.ndarray, i: int, n: int) -> bool:
    """Asynchronous update of spin ``i`` in place (tie -> keep). Returns True if the spin flipped."""
    xi = np.asarray(xi, dtype=np.int64)
    col = xi[:, i]
    s0 = xi @ sigma - col * sigma[i]
    field = int(np.sum((s0 + col) ** n - (s0 - col) ** n))
    if field == 0:
        return False
    new = 1 if field > 0 else -1
    if new == sigma[i]:
        return False
    sigma[i] = new
    return True


def is_fixed_point(xi: np.ndarray, sigma: np.ndarray, n: int) -> bool:
    """True iff no single-spin update changes ``sigma`` (sigma_i = sign(h_i) or h_i = 0 for every i)."""
    h = local_field(xi, sigma, n)
    sigma = np.asarray(sigma, dtype=np.int64)
    return bool(np.all((h == 0) | (np.sign(h) == sigma)))


def fixed_point_fraction(xi: np.ndarray, n: int) -> float:
    """Fraction of the stored patterns (rows of ``xi``) that are fixed points of the dynamics."""
    xi = np.asarray(xi, dtype=np.int64)
    return float(np.mean([is_fixed_point(xi, xi[mu], n) for mu in range(len(xi))]))


def run_to_convergence(xi: np.ndarray, cue: np.ndarray, n: int, rng: Optional[np.random.Generator] = None,
                       max_sweeps: int = 100, sweep_orders: Optional[np.ndarray] = None
                       ) -> tuple[np.ndarray, bool, int]:
    """Asynchronous sweeps (random spin order per sweep) until a full sweep changes nothing.

    Returns (final state, converged, number of sweeps run). The sweep orders are either given
    (``sweep_orders`` of shape (>= max_sweeps, N), row = one permutation) or drawn from ``rng``.
    A sweep without any flip proves a fixed point, so ``converged`` is exact.
    """
    xi = np.asarray(xi, dtype=np.int64)
    sigma = np.asarray(cue, dtype=np.int64).copy()
    N = sigma.size
    for sweep in range(max_sweeps):
        order = sweep_orders[sweep] if sweep_orders is not None else rng.permutation(N)
        changed = False
        for i in order:
            changed |= update_spin(xi, sigma, int(i), n)
        if not changed:
            return sigma, True, sweep + 1
    return sigma, False, max_sweeps


# -------------------------------------------------------------------------------------- data preparation
def downsample_to_10x10(img: np.ndarray) -> np.ndarray:
    """28x28 image in [0, 1] (background 0) -> 10x10: zero-pad one pixel per side (30x30), average 3x3 blocks."""
    img = np.asarray(img, dtype=float)
    if img.shape != (28, 28):
        raise ValueError("expected a 28x28 image")
    padded = np.pad(img, 1, mode="constant", constant_values=0.0)
    return padded.reshape(10, 3, 10, 3).mean(axis=(1, 3))


def binarize_prototype(mean_img: np.ndarray) -> np.ndarray:
    """Min-max scale to [0, 1], then +1 if strictly above 0.5 else -1 (int64, same shape)."""
    v = np.asarray(mean_img, dtype=float)
    lo, hi = v.min(), v.max()
    scaled = (v - lo) / (hi - lo) if hi > lo else np.zeros_like(v)
    return np.where(scaled > 0.5, 1, -1).astype(np.int64)


def load_prototypes(root: str = "data/emnist", download: bool = False) -> tuple[np.ndarray, dict]:
    """The 26 binarized 10x10 letter prototypes, flattened to (26, 100) in +-1 (int64), and the EMNIST class info."""
    from diffusion_memory.data import load_emnist_letters

    X, y, info = load_emnist_letters(LETTERS, "train", root, download=download)
    protos = []
    for k in range(len(LETTERS)):
        mean01 = ((X[y == k] + 1.0) / 2.0).mean(axis=0).astype(float)  # loader gives [-1, 1]; back to [0, 1]
        protos.append(binarize_prototype(downsample_to_10x10(mean01)).reshape(-1))
    info = dict(info)
    info["n_train_per_letter"] = np.bincount(y, minlength=26).tolist()
    return np.stack(protos), info


def overlap_matrix(xi: np.ndarray) -> np.ndarray:
    """Q_ab = xi^a . xi^b / N (Part 2 overlap metric)."""
    xi = np.asarray(xi, dtype=np.int64)
    return (xi @ xi.T) / xi.shape[1]


def mean_abs_offdiagonal(Q: np.ndarray) -> float:
    """Mean of |Q_ab| over a != b."""
    Q = np.asarray(Q, dtype=float)
    mask = ~np.eye(len(Q), dtype=bool)
    return float(np.abs(Q[mask]).mean())


# ----------------------------------------------------------------------------------------- capacity run
def draw_trial_randomness(seed: int, n_letters: int, N: int, n_flip: int, max_sweeps: int
                          ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All randomness of one seed: (letter order (L,), cue flip positions (L, n_flip), sweep orders (L, S, N))."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(n_letters)
    flips = np.stack([rng.choice(N, n_flip, replace=False) for _ in range(n_letters)])
    sweeps = np.argsort(rng.random((n_letters, max_sweeps, N)), axis=-1)
    return order, flips, sweeps


def control_patterns(kind: str, seed: int, n_letters: int, N: int, ink_fraction: float) -> np.ndarray:
    """Control pattern set (n_letters, N) in +-1 (int64), i.i.d. entries from np.random.default_rng([seed, code]).

    kind "random": P(+1) = 1/2 (uncorrelated, mean |overlap| ~ sqrt(2/pi)/sqrt(N));
    kind "sparse": P(+1) = ``ink_fraction`` (letters' sparsity, no pixel structure; E q_ab = (2p-1)^2).
    """
    if kind not in CONTROL_CODES:
        raise ValueError(f"kind must be one of {sorted(CONTROL_CODES)}")
    p = 0.5 if kind == "random" else float(ink_fraction)
    rng = np.random.default_rng([int(seed), CONTROL_CODES[kind]])
    return np.where(rng.random((n_letters, N)) < p, 1, -1).astype(np.int64)


def run_capacity(seeds: Sequence[int], prototypes: np.ndarray, ns: Sequence[int] = NS,
                 flip_fraction: float = 0.1, max_sweeps: int = 100,
                 pattern_sets: Sequence[str] = PATTERN_SETS) -> pd.DataFrame:
    """Capacity runs for every seed, pattern set, n and P = 1..L. One row per (seed, pattern_set, n, P).

    "letters" uses ``prototypes``; "random"/"sparse" are control sets of the same shape (see
    :func:`control_patterns`; sparse uses the mean ink fraction of ``prototypes``). All sets of a seed share the
    letter order, cue flip positions and sweep orders of :func:`draw_trial_randomness`.
    """
    protos0 = np.asarray(prototypes, dtype=np.int64)
    L, N = protos0.shape
    ink = float(np.mean(protos0 == 1))
    n_flip = int(round(flip_fraction * N))
    rows = []
    for seed in seeds:
        order, flips, sweeps = draw_trial_randomness(int(seed), L, N, n_flip, max_sweeps)
        for pset in pattern_sets:
            protos = protos0 if pset == "letters" else control_patterns(pset, int(seed), L, N, ink)
            cues = protos.copy()
            for k in range(L):
                cues[k, flips[k]] *= -1
            for n in ns:
                for P in range(1, L + 1):
                    letters = order[:P]
                    xi = protos[letters]
                    fixed = fixed_point_fraction(xi, n)
                    ok, conv, nsw = [], [], []
                    for k in letters:
                        out, converged, ns_ = run_to_convergence(xi, cues[k], n, max_sweeps=max_sweeps,
                                                                 sweep_orders=sweeps[k])
                        ok.append(bool(np.array_equal(out, protos[k])))  # overlap exactly 1
                        conv.append(converged)
                        nsw.append(ns_)
                    rows.append({"seed": int(seed), "pattern_set": pset, "n": int(n), "P": P,
                                 "fixed_point_frac": fixed, "retrieval_frac": float(np.mean(ok)),
                                 "nonconverged_frac": float(1.0 - np.mean(conv)),
                                 "mean_sweeps": float(np.mean(nsw))})
    return pd.DataFrame(rows)


def sem(x: np.ndarray) -> float:
    """std(ddof=1)/sqrt(n); NaN for a single seed."""
    x = np.asarray(x, dtype=float)
    return float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Mean and SEM over seeds of each metric, per (pattern_set, n, P)."""
    rows = []
    for (pset, n, P), g in df.groupby(["pattern_set", "n", "P"], sort=False):
        row = {"pattern_set": pset, "n": int(n), "P": int(P), "n_seeds": int(g["seed"].nunique())}
        for col in ("fixed_point_frac", "retrieval_frac", "nonconverged_frac", "mean_sweeps"):
            row[col + "_mean"] = float(g[col].mean())
            row[col + "_sem"] = sem(g[col].to_numpy())
        rows.append(row)
    return pd.DataFrame(rows)


def p_star(summary: pd.DataFrame, n: int, col: str, threshold: float = RETRIEVAL_THRESHOLD,
           pattern_set: str = "letters") -> tuple[int, int]:
    """(largest P with mean >= threshold, largest P such that mean >= threshold for all P' <= P); 0 if none."""
    g = summary[(summary["n"] == n) & (summary["pattern_set"] == pattern_set)].sort_values("P")
    ok = (g[col + "_mean"].to_numpy() >= threshold - 1e-12)
    Ps = g["P"].to_numpy()
    literal = int(Ps[ok].max()) if ok.any() else 0
    prefix = 0
    for p, good in zip(Ps, ok):
        if not good:
            break
        prefix = int(p)
    return literal, prefix


# ------------------------------------------------------------------------------------------- outputs
def _fmt(x: float, d: int = 3) -> str:
    return f"{x:.{d}f}"


def write_tex(path: str, summary: pd.DataFrame, js: dict) -> None:
    """numbers_teaching.tex: one \\newcommand per quoted number (macro names: letters only).

    The original letter macros (DamN, DamPstar*, DamRetAll*, ...) are unchanged; control-set macros use the
    infixes Rand / Sparse (e.g. DamRandPstarTwo, DamSparseRetAllFourSem).
    """
    lines = ["% Generated by experiments/teaching_denseam.py from denseam_summary.json and denseam_capacity.csv.",
             "% Do not edit by hand."]

    def add(name: str, value) -> None:
        lines.append(f"\\newcommand{{\\{name}}}{{{value}}}")

    Pmax = js["P_max"]
    add("DamN", js["N"])
    add("DamNumLetters", Pmax)
    add("DamFlipFrac", _fmt(js["flip_fraction"], 2))
    add("DamNumFlips", js["n_flip"])
    add("DamNumSeeds", len(js["seeds"]))
    add("DamMaxSweeps", js["max_sweeps"])
    add("DamThreshold", _fmt(js["retrieval_threshold"], 2))
    add("DamMeanAbsOverlap", _fmt(js["mean_abs_offdiagonal_overlap"]))
    add("DamMaxAbsOverlap", _fmt(js["max_abs_offdiagonal_overlap"]))
    add("DamMaxOverlapLetters", js["max_overlap_pair"])
    add("DamMeanInkFraction", _fmt(js["mean_ink_fraction"]))
    for n in NS:
        w = N_WORDS[n]
        add(f"DamPstar{w}", js["Pstar_retrieval"][str(n)])
        add(f"DamPstarPrefix{w}", js["Pstar_retrieval_prefix"][str(n)])
        add(f"DamFixPstar{w}", js["Pstar_fixed_point"][str(n)])
        add(f"DamFixPstarPrefix{w}", js["Pstar_fixed_point_prefix"][str(n)])
        r = js["at_Pmax"][str(n)]
        add(f"DamRetAll{w}", _fmt(r["retrieval_mean"]))
        add(f"DamRetAll{w}Sem", _fmt(r["retrieval_sem"]))
        add(f"DamFixAll{w}", _fmt(r["fixed_point_mean"]))
        add(f"DamFixAll{w}Sem", _fmt(r["fixed_point_sem"]))
    add("DamNonconvergedMax", js["nonconverged_cue_fraction_overall_max"])
    # ---- control sets (random: p = 1/2; sparse: letters' ink fraction)
    lines.append("% Control pattern sets: Rand = i.i.d. +-1 with p = 1/2; Sparse = i.i.d. with P(+1) = DamMeanInkFraction.")
    for pset, tag in SET_TAGS.items():
        ps = js["pattern_sets"][pset]
        add(f"Dam{tag}MeanAbsOverlap", _fmt(ps["mean_abs_offdiagonal_overlap"]))
        add(f"Dam{tag}MeanAbsOverlapSem", _fmt(ps["mean_abs_offdiagonal_overlap_sem"]))
        for n in NS:
            w = N_WORDS[n]
            add(f"Dam{tag}Pstar{w}", ps["Pstar_retrieval"][str(n)])
            add(f"Dam{tag}PstarPrefix{w}", ps["Pstar_retrieval_prefix"][str(n)])
            add(f"Dam{tag}FixPstar{w}", ps["Pstar_fixed_point"][str(n)])
            add(f"Dam{tag}FixPstarPrefix{w}", ps["Pstar_fixed_point_prefix"][str(n)])
            r = ps["at_Pmax"][str(n)]
            add(f"Dam{tag}RetAll{w}", _fmt(r["retrieval_mean"]))
            add(f"Dam{tag}RetAll{w}Sem", _fmt(r["retrieval_sem"]))
            add(f"Dam{tag}FixAll{w}", _fmt(r["fixed_point_mean"]))
            add(f"Dam{tag}FixAll{w}Sem", _fmt(r["fixed_point_sem"]))
    lines.append("% ESTIMATE (not a fit): P ~ q^-(n-1) with q = DamMeanAbsOverlap, the measured mean |overlap| of the letters.")
    for n in NS:
        add(f"DamCrosstalkEst{N_WORDS[n]}", _fmt(js["crosstalk_estimate_P"][str(n)], 1))
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def capacity_figure(summary: pd.DataFrame, n_letters: int, seeds: Sequence[int]):
    """Single-column (3.4 in) figure: one panel per pattern set, retrieval (solid, SEM band) and fixed-point
    fraction (dashed) vs P, one colour per n. All text >= FIG_MIN_FONT_PT."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {2: "#0072B2", 3: "#E69F00", 4: "#D55E00"}  # Okabe-Ito, colour-blind safe
    rc = {"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7,
          "ytick.labelsize": 7, "legend.fontsize": 7}
    with plt.rc_context(rc):  # scoped: must not leak into other figures/tests
        return _capacity_figure(summary, n_letters, colors)


def _capacity_figure(summary: pd.DataFrame, n_letters: int, colors: dict):
    """Body of :func:`capacity_figure` (runs inside its rc_context)."""
    import matplotlib.pyplot as plt

    sets = [ps for ps in PATTERN_SETS if ps in set(summary["pattern_set"])]
    fig, axes = plt.subplots(len(sets), 1, figsize=(FIG_WIDTH_IN, 1.45 * len(sets) + 0.55), sharex=True, sharey=True,
                             constrained_layout=True)
    axes = np.atleast_1d(axes)
    for ax, pset in zip(axes, sets):
        for n in NS:
            g = summary[(summary["n"] == n) & (summary["pattern_set"] == pset)].sort_values("P")
            m, e = g["retrieval_frac_mean"].to_numpy(), np.nan_to_num(g["retrieval_frac_sem"].to_numpy())
            ax.plot(g["P"], m, "-o", ms=2.2, lw=1.1, color=colors[n], label=f"$n={n}$")
            ax.fill_between(g["P"], m - e, m + e, color=colors[n], alpha=0.25, linewidth=0)
            ax.plot(g["P"], g["fixed_point_frac_mean"], "--", lw=0.8, color=colors[n])
        ax.axhline(RETRIEVAL_THRESHOLD, color="gray", ls=":", lw=0.7)
        ax.set_title(SET_LABELS[pset], loc="left", pad=2)
        ax.set_xlim(1, n_letters)
        ax.set_ylim(-0.04, 1.04)
        ax.set_ylabel("fraction")
    axes[-1].set_xlabel("stored patterns $P$")
    h, lab = axes[0].get_legend_handles_labels()
    from matplotlib.lines import Line2D
    h += [Line2D([], [], color="k", lw=1.1), Line2D([], [], color="k", lw=0.8, ls="--")]
    lab += ["retrieval", "fixed pts"]
    axes[0].legend(h, lab, frameon=False, ncol=1, loc="upper right", handlelength=1.6, borderaxespad=0.2,
                   labelspacing=0.2)
    return fig


def make_figures(out_dir: str, summary: pd.DataFrame, protos: np.ndarray, letters: Sequence[str],
                 seeds: Sequence[int]) -> None:
    """F_denseam_capacity.{pdf,png} (all pattern sets) and F_prototypes.{pdf,png}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = capacity_figure(summary, len(protos), seeds)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"F_denseam_capacity.{ext}"), dpi=300)
    plt.close(fig)

    ncol = 9
    nrow = int(np.ceil(len(protos) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 0.9, nrow * 1.0))
    for k, ax in enumerate(axes.ravel()):
        ax.axis("off")
        if k < len(protos):
            ax.imshow(protos[k].reshape(10, 10), cmap="gray_r", vmin=-1, vmax=1)
            ax.set_title(letters[k], fontsize=8, pad=1)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out_dir, f"F_prototypes.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def _set_block(summary: pd.DataFrame, pset: str, L: int) -> dict:
    """P*, values at P = L for one pattern set (JSON block)."""
    ps_r = {n: p_star(summary, n, "retrieval_frac", pattern_set=pset) for n in NS}
    ps_f = {n: p_star(summary, n, "fixed_point_frac", pattern_set=pset) for n in NS}
    at_max = {}
    for n in NS:
        g = summary[(summary["pattern_set"] == pset) & (summary["n"] == n) & (summary["P"] == L)].iloc[0]
        at_max[str(n)] = {"retrieval_mean": float(g["retrieval_frac_mean"]), "retrieval_sem": g["retrieval_frac_sem"],
                          "fixed_point_mean": g["fixed_point_frac_mean"], "fixed_point_sem": g["fixed_point_frac_sem"]}
    return {"Pstar_retrieval": {str(n): ps_r[n][0] for n in NS},
            "Pstar_retrieval_prefix": {str(n): ps_r[n][1] for n in NS},
            "Pstar_fixed_point": {str(n): ps_f[n][0] for n in NS},
            "Pstar_fixed_point_prefix": {str(n): ps_f[n][1] for n in NS},
            "at_Pmax": at_max}


def run_all(seed: int = 0, seeds: Sequence[int] = (0, 1, 2, 3, 4), out_dir: str = OUT,
            prototypes: Optional[np.ndarray] = None, letters: Optional[Sequence[str]] = None,
            flip_fraction: float = 0.1, max_sweeps: int = 100, root: str = "data/emnist",
            make_figures_flag: bool = True, **kwargs) -> dict:
    """Run everything and write all outputs to ``out_dir``. Returns the summary dict (denseam_summary.json).

    ``seed`` seeds the global RNGs (random, numpy, torch) and is stamped on the seed-independent outputs;
    ``seeds`` are the replicate seeds of the capacity run. ``prototypes``/``letters`` override the EMNIST load
    (used by the tests). ``make_figures=False`` is accepted as a keyword for the same purpose.
    """
    make_fig = kwargs.pop("make_figures", make_figures_flag)
    if kwargs:
        raise TypeError(f"unexpected arguments: {sorted(kwargs)}")
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    os.makedirs(out_dir, exist_ok=True)

    info: dict = {}
    if prototypes is None:
        prototypes, info = load_prototypes(root)
        letters = LETTERS
    protos = np.asarray(prototypes, dtype=np.int64)
    letters = list(letters) if letters is not None else [str(i) for i in range(len(protos))]
    L, N = protos.shape
    n_flip = int(round(flip_fraction * N))
    ink = float(np.mean(protos == 1))

    df = run_capacity(list(seeds), protos, NS, flip_fraction, max_sweeps)
    df.to_csv(os.path.join(out_dir, "denseam_capacity.csv"), index=False)
    summary = summarize(df)
    out_summary = summary.copy()
    out_summary.insert(0, "seeds", " ".join(str(s) for s in seeds))
    out_summary.insert(0, "seed", seed)
    out_summary.to_csv(os.path.join(out_dir, "denseam_capacity_summary.csv"), index=False)

    Q = overlap_matrix(protos)
    ov = pd.DataFrame(Q, columns=letters)
    ov.insert(0, "letter", letters)
    ov["seed"] = seed
    ov.to_csv(os.path.join(out_dir, "prototype_overlaps.csv"), index=False)
    off = np.abs(Q) + np.where(np.eye(L, dtype=bool), -1.0, 0.0)
    a, b = np.unravel_index(int(np.argmax(off)), off.shape)

    # overlaps of the control sets, per replicate seed
    crows = []
    for s in seeds:
        for kind in ("random", "sparse"):
            Qc = overlap_matrix(control_patterns(kind, int(s), L, N, ink))
            offc = np.abs(Qc)[~np.eye(L, dtype=bool)]
            crows.append({"seed": int(s), "pattern_set": kind, "ink_fraction": float(np.mean(
                control_patterns(kind, int(s), L, N, ink) == 1)), "mean_abs_offdiagonal_overlap": float(offc.mean()),
                "max_abs_offdiagonal_overlap": float(offc.max())})
    cdf = pd.DataFrame(crows)
    cdf.to_csv(os.path.join(out_dir, "control_overlaps.csv"), index=False)

    q = mean_abs_offdiagonal(Q)
    blocks = {"letters": _set_block(summary, "letters", L)}
    blocks["letters"]["mean_abs_offdiagonal_overlap"] = q
    blocks["letters"]["mean_abs_offdiagonal_overlap_sem"] = None
    for kind in ("random", "sparse"):
        blocks[kind] = _set_block(summary, kind, L)
        v = cdf[cdf["pattern_set"] == kind]["mean_abs_offdiagonal_overlap"].to_numpy()
        blocks[kind]["mean_abs_offdiagonal_overlap"] = float(v.mean())
        blocks[kind]["mean_abs_offdiagonal_overlap_sem"] = sem(v)
        blocks[kind]["mean_ink_fraction"] = float(cdf[cdf["pattern_set"] == kind]["ink_fraction"].mean())
    js = {
        "seed": int(seed), "seeds": [int(s) for s in seeds],
        "model": "Krotov-Hopfield dense associative memory, E = -sum_mu (xi.sigma)^n, polynomial-form async update, "
                 "tie keeps the spin (n = 3 uses the same polynomial rule)",
        "ns": list(NS), "N": int(N), "grid": "10x10", "P_max": int(L), "letters": list(letters),
        "flip_fraction": flip_fraction, "n_flip": n_flip, "max_sweeps": int(max_sweeps),
        "binarization": BINARIZATION, "emnist_split": "balanced/train",
        "emnist_merged_classes": info.get("merged"), "emnist_uppercase_only_classes": info.get("uppercase_only"),
        "retrieval_threshold": RETRIEVAL_THRESHOLD,
        "Pstar_definition": "largest P with mean over seeds >= threshold (0 if none); *_prefix: largest P such that "
                            "the mean is >= threshold for every P' <= P",
        # top-level P*/at_Pmax = letters (unchanged keys); all three sets are under "pattern_sets"
        **{k: blocks["letters"][k] for k in ("Pstar_retrieval", "Pstar_retrieval_prefix", "Pstar_fixed_point",
                                             "Pstar_fixed_point_prefix", "at_Pmax")},
        "mean_abs_offdiagonal_overlap": q,
        "max_abs_offdiagonal_overlap": float(off[a, b]),
        "max_overlap_pair": f"{letters[a]}--{letters[b]}",
        "mean_ink_fraction": ink,
        "pattern_sets": blocks,
        "control_sets": {"random": "i.i.d. +-1, P(+1)=1/2; np.random.default_rng([seed, 1001])",
                         "sparse": "i.i.d. +-1, P(+1)=mean_ink_fraction of the letters; np.random.default_rng([seed, 1002])",
                         "pairing": "same letter order, cue flip positions and sweep orders as the letters (per seed)"},
        "crosstalk_estimate_P": {str(n): q ** (-(n - 1)) for n in NS},
        "crosstalk_estimate_note": "ESTIMATE, not a fit: P ~ q^-(n-1) with q = mean_abs_offdiagonal_overlap of the "
                                   "letters (cross-talk ~ P q^n against signal ~ 1 in units of N^n)",
        "nonconverged_cue_fraction_overall_max": float(df["nonconverged_frac"].max()),
        "letter_order_per_seed": {str(s): [letters[k] for k in draw_trial_randomness(int(s), L, N, n_flip, max_sweeps)[0]]
                                  for s in seeds},
        "sem": "std(ddof=1)/sqrt(n_seeds)",
    }
    with open(os.path.join(out_dir, "denseam_summary.json"), "w", encoding="utf-8") as f:
        json.dump(js, f, indent=2)
    write_tex(os.path.join(out_dir, "numbers_teaching.tex"), summary, js)
    if make_fig:
        make_figures(out_dir, summary, protos, letters, seeds)
    return js


def main() -> None:
    """CLI."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=0, help="master seed (global RNGs; stamped on seed-independent outputs)")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4], help="replicate seeds of the capacity run")
    p.add_argument("--flip-fraction", type=float, default=0.1)
    p.add_argument("--max-sweeps", type=int, default=100)
    p.add_argument("--root", default="data/emnist", help="EMNIST directory (read only, no download)")
    p.add_argument("--out", default=OUT)
    a = p.parse_args()
    js = run_all(seed=a.seed, seeds=a.seeds, out_dir=a.out, flip_fraction=a.flip_fraction,
                 max_sweeps=a.max_sweeps, root=a.root)
    keys = ("Pstar_retrieval", "Pstar_fixed_point", "at_Pmax")
    print(json.dumps({"seed": js["seed"], "seeds": js["seeds"],
                      "letters": {k: js[k] for k in keys},
                      "mean_abs_offdiagonal_overlap": js["mean_abs_offdiagonal_overlap"],
                      "random": {k: js["pattern_sets"]["random"][k] for k in keys + ("mean_abs_offdiagonal_overlap",)},
                      "sparse": {k: js["pattern_sets"]["sparse"][k] for k in keys + ("mean_abs_offdiagonal_overlap",)},
                      "crosstalk_estimate_P": js["crosstalk_estimate_P"]}, indent=1))


if __name__ == "__main__":
    main()
