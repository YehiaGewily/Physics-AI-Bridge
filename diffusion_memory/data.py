"""Data utilities for Step 2/4: EMNIST Balanced uppercase letters and pair statistics.

EMNIST is loaded through torchvision (imported lazily, so the rest of this module works without torch).
"""
from __future__ import annotations

import string
from typing import Callable, Sequence

import numpy as np


def gaussian_mixture(d: int, c: float, R: float, sigma: float, seed: int
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray,
                                Callable[[int], tuple[np.ndarray, np.ndarray]]]:
    """Return equal-norm means, orthonormal u/v, and a seeded two-Gaussian sampler.

    The half-separation is R*sqrt((1-c)/2); the shared centre is along u.
    The returned sampler(n) returns float64 vectors and integer component labels.
    Geometry and samples use independent explicit NumPy Generator streams.
    """
    if d < 2 or not -1 < c < 1 or R <= 0 or sigma <= 0:
        raise ValueError("require d >= 2, -1 < c < 1 and positive R/sigma")
    geometry_rng = np.random.default_rng(np.random.SeedSequence([seed, 0]))
    sample_rng = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    basis, _ = np.linalg.qr(geometry_rng.standard_normal((d, 2)))
    u, v = basis[:, 0], basis[:, 1]
    centre = R*np.sqrt((1+c)/2)*u
    half_separation = R*np.sqrt((1-c)/2)*v
    means = np.stack([centre+half_separation, centre-half_separation])

    def sample(n: int) -> tuple[np.ndarray, np.ndarray]:
        """Draw n independent observations with latent labels 0 and 1."""
        if not isinstance(n, int) or n < 1:
            raise ValueError("n must be a positive integer")
        labels = sample_rng.integers(0, 2, size=n)
        return means[labels]+sigma*sample_rng.standard_normal((n, d)), labels

    return means, u, v, sample


# ------------------------------------------------------------------------------------------- loading
def emnist_class_info(classes: Sequence[str]) -> dict:
    """Map each uppercase letter to its class index in the dataset's own ``classes`` list.

    In EMNIST Balanced, a letter has an uppercase-only class when its lowercase form has a class of its
    own; otherwise upper and lower case are merged into one class. Returns {'index': {...},
    'uppercase_only': [...], 'merged': [...]} computed from ``classes`` (no hard-coded table).
    """
    classes = list(classes)
    index = {c: classes.index(c) for c in string.ascii_uppercase if c in classes}
    uppercase_only = [c for c in index if c.lower() in classes]
    merged = [c for c in index if c.lower() not in classes]
    return {"index": index, "uppercase_only": uppercase_only, "merged": merged}


def load_emnist_letters(letters: Sequence[str], split: str = "train", root: str = "data/emnist",
                        download: bool = True) -> tuple[np.ndarray, np.ndarray, dict]:
    """Load the given uppercase letters from EMNIST Balanced.

    Returns images as float32 (n, 28, 28) in [-1, 1] (x / 127.5 - 1), upright (EMNIST stores images
    transposed, so each image is transposed here), integer labels 0..len(letters)-1 in the order of
    ``letters``, and the class info from :func:`emnist_class_info`.
    Asserts that E, N and R are uppercase-only classes, as the plan requires.
    """
    from torchvision.datasets import EMNIST  # lazy: torch is only needed for loading

    if split not in ("train", "test"):
        raise ValueError("split must be 'train' or 'test'")
    ds = EMNIST(root=root, split="balanced", train=(split == "train"), download=download)
    info = emnist_class_info(ds.classes)
    for c in ("E", "N", "R"):
        assert c in info["uppercase_only"], f"{c} is not an uppercase-only class in EMNIST Balanced"
    data = ds.data.numpy()
    targets = ds.targets.numpy()
    X_parts, y_parts = [], []
    for new_label, letter in enumerate(letters):
        imgs = data[targets == info["index"][letter]]
        X_parts.append(np.transpose(imgs, (0, 2, 1)))  # upright
        y_parts.append(np.full(len(imgs), new_label, dtype=np.int64))
    X = np.concatenate(X_parts).astype(np.float32) / 127.5 - 1.0
    return X, np.concatenate(y_parts), info


def subsample_balanced(X: np.ndarray, y: np.ndarray, K_total: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """K_total/2 samples per class for a 2-class set, without replacement, nested in K.

    One fixed permutation per class is drawn from ``np.random.default_rng(seed)``; the first K/2
    entries are taken, so for a fixed seed the K=64 set is a subset of the K=128 set.
    """
    if K_total % 2:
        raise ValueError("K_total must be even")
    rng = np.random.default_rng(seed)
    half = K_total // 2
    idx = []
    for c in (0, 1):
        members = np.flatnonzero(y == c)
        if half > len(members):
            raise ValueError(f"class {c} has {len(members)} samples, fewer than K/2 = {half}")
        idx.append(members[rng.permutation(len(members))[:half]])
    idx = np.concatenate(idx)
    return X[idx], y[idx]


def count_exact_duplicates(X: np.ndarray) -> int:
    """Number of rows that exactly repeat an earlier row."""
    flat = np.ascontiguousarray(X.reshape(len(X), -1))
    return int(len(flat) - len(np.unique(flat, axis=0)))


# ------------------------------------------------------------------------------------- pair statistics
def _binarize_at_median(v: np.ndarray) -> np.ndarray:
    """+1 above the vector's own median, -1 otherwise (ties go to -1)."""
    return np.where(v > np.median(v), 1.0, -1.0)


def pair_statistics(Xa: np.ndarray, Xb: np.ndarray, global_mean: np.ndarray) -> dict:
    """Overlap and spectrum statistics of two classes (images or vectors; flattened internally).

    - centred_cosine: cos(mu_a - M, mu_b - M), M = ``global_mean``.
    - separation_ratio: ||mu_a - mu_b|| / sqrt((tr S_a + tr S_b) / 2), S = class covariance.
    - binary_overlap: (1/d) sum_i s_a,i s_b,i with s = mean image binarized at its own median (Phase 2 style).
    - Pooled equal-weight covariance C = (S_a + S_b)/2 + D D^T / 4 with D = mu_a - mu_b (exact for the
      equal mixture, no data dropped): lambda_1 and u_1 its top eigenpair; lambda_sep = e^T C e with
      e = D/||D||; u1_dot_dir = |<u_1, e>|.
    - t_S_pred_sep = 0.5 ln(lambda_sep) and t_S_pred_1 = 0.5 ln(lambda_1) (Biroli et al. 2024, Eq. 4).
    """
    A = np.asarray(Xa, dtype=np.float64).reshape(len(Xa), -1)
    B = np.asarray(Xb, dtype=np.float64).reshape(len(Xb), -1)
    M = np.asarray(global_mean, dtype=np.float64).reshape(-1)
    mu_a, mu_b = A.mean(axis=0), B.mean(axis=0)
    Ac, Bc = A - mu_a, B - mu_b
    S_a = Ac.T @ Ac / len(A)
    S_b = Bc.T @ Bc / len(B)
    D = mu_a - mu_b
    dist = float(np.linalg.norm(D))
    e = D / dist
    C = 0.5 * (S_a + S_b) + np.outer(D, D) / 4.0
    evals, evecs = np.linalg.eigh(C)
    lam1, u1 = float(evals[-1]), evecs[:, -1]
    lam_sep = float(e @ C @ e)
    ca, cb = mu_a - M, mu_b - M
    return {
        "centred_cosine": float(ca @ cb / (np.linalg.norm(ca) * np.linalg.norm(cb))),
        "separation_ratio": dist / float(np.sqrt(0.5 * (np.trace(S_a) + np.trace(S_b)))),
        "binary_overlap": float(np.mean(_binarize_at_median(mu_a) * _binarize_at_median(mu_b))),
        "mean_distance": dist,
        "lambda_1": lam1,
        "lambda_sep": lam_sep,
        "u1_dot_dir": float(abs(u1 @ e)),
        "t_S_pred_sep": 0.5 * float(np.log(lam_sep)),
        "t_S_pred_1": 0.5 * float(np.log(lam1)),
    }
