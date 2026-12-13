"""Part 4 (Prompt 2.1): EMNIST Balanced uppercase class statistics and pair overlaps.

For all 26 uppercase letters (train split): class sizes (train and test), exact duplicates per class,
the global mean image M, and for every pair (a, b) the statistics of diffusion_memory.data.pair_statistics
(centred cosine, separation ratio, Phase-2-style binary overlap, pooled spectrum, t_S predictions).

Outputs (results/diffusion/emnist_pair_selection/): emnist_pairs.csv, emnist_class_sizes.csv (both with a seed column),
emnist_check.png (5x5 grid, check letters are upright), heatmap_centred_cosine.png,
heatmap_separation_ratio.png, tS_pred_vs_cosine.png.

Needs torch + torchvision and downloads EMNIST (~0.5 GB) into --root on first run.
The computation is deterministic; --seed only picks the images shown in the check grid.
"""
from __future__ import annotations

import argparse
import itertools
import os
import random
import string
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from diffusion_memory.data import count_exact_duplicates, load_emnist_letters, pair_statistics  # noqa: E402

OUT = os.path.join("results", "diffusion", "emnist_pair_selection")
LETTERS = list(string.ascii_uppercase)


def main(seed: int = 0, root: str = "data/emnist") -> None:
    """Compute and save all Part 4 statistics and figures."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    os.makedirs(OUT, exist_ok=True)

    X, y, info = load_emnist_letters(LETTERS, "train", root)
    X_test, y_test, _ = load_emnist_letters(LETTERS, "test", root)
    print(f"Uppercase-only classes: {info['uppercase_only']}")
    print(f"Merged upper/lower classes: {info['merged']}")

    sizes = pd.DataFrame({
        "letter": LETTERS,
        "class_index": [info["index"][c] for c in LETTERS],
        "uppercase_only": [c in info["uppercase_only"] for c in LETTERS],
        "n_train": np.bincount(y, minlength=26), "n_test": np.bincount(y_test, minlength=26),
        "exact_duplicates_train": [count_exact_duplicates(X[y == k]) for k in range(26)],
        "seed": seed,
    })
    sizes.to_csv(os.path.join(OUT, "emnist_class_sizes.csv"), index=False)
    print(sizes.to_string(index=False))

    # Check grid: 5 letters x 5 random examples, must look upright.
    fig, axes = plt.subplots(5, 5, figsize=(6, 6))
    for r, letter in enumerate(["N", "O", "V", "E", "R"]):
        k = LETTERS.index(letter)
        for c, i in enumerate(rng.choice(np.flatnonzero(y == k), 5, replace=False)):
            axes[r, c].imshow(X[i], cmap="gray")
            axes[r, c].axis("off")
        axes[r, 0].set_title(letter, fontsize=8, loc="left")
    fig.savefig(os.path.join(OUT, "emnist_check.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)

    M = X.reshape(len(X), -1).mean(axis=0)
    rows = []
    for a, b in itertools.combinations(range(26), 2):
        s = pair_statistics(X[y == a], X[y == b], M)
        rows.append({"a": LETTERS[a], "b": LETTERS[b],
                     "both_uppercase_only": LETTERS[a] in info["uppercase_only"] and LETTERS[b] in info["uppercase_only"],
                     **s, "seed": seed})
    pairs = pd.DataFrame(rows)
    pairs.to_csv(os.path.join(OUT, "emnist_pairs.csv"), index=False)

    for col, fname in (("centred_cosine", "heatmap_centred_cosine.png"),
                       ("separation_ratio", "heatmap_separation_ratio.png")):
        mat = np.full((26, 26), np.nan)
        for _, r in pairs.iterrows():
            i, j = LETTERS.index(r.a), LETTERS.index(r.b)
            mat[i, j] = mat[j, i] = r[col]
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(mat, cmap="viridis")
        ax.set_xticks(range(26), LETTERS, fontsize=6)
        ax.set_yticks(range(26), LETTERS, fontsize=6)
        fig.colorbar(im, ax=ax, label=col)
        ax.set_title(f"EMNIST Balanced uppercase: {col}")
        fig.savefig(os.path.join(OUT, fname), dpi=150, bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(pairs.centred_cosine, pairs.t_S_pred_sep, s=8)
    for _, r in pairs.iterrows():
        if f"{r.a}{r.b}" in ("ER", "OV", "EN", "NR"):
            ax.annotate(f"{r.a}/{r.b}", (r.centred_cosine, r.t_S_pred_sep), fontsize=7)
    ax.set_xlabel("centred cosine of class means")
    ax.set_ylabel(r"$t_S^{pred} = \frac{1}{2}\ln\Lambda_{sep}$")
    fig.savefig(os.path.join(OUT, "tS_pred_vs_cosine.png"), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved results to {OUT}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="seed (only the check-grid examples depend on it)")
    parser.add_argument("--root", default="data/emnist", help="EMNIST download/cache directory")
    a = parser.parse_args()
    main(seed=a.seed, root=a.root)
