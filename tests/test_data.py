"""Exact checks for the Step 2 data utilities (Prompt 2.1). No EMNIST download needed.

Pair statistics on synthetic data. Two equal-weight classes N(mu_a, I) and N(mu_b, I) in d dimensions,
with D = mu_a - mu_b:
  * separation ratio  ||D|| / sqrt((tr S_a + tr S_b)/2) = ||D|| / sqrt(d), since tr S = d;
  * Lambda_sep = variance of the pooled data along e = D/||D||. Each class contributes variance 1 along e,
    and the two class means sit at +-||D||/2 from the pooled mean, so Lambda_sep = 1 + ||D||^2 / 4;
  * the top eigenvector u_1 of the pooled covariance is e (all other directions have variance 1), so
    Lambda_1 = Lambda_sep and |<u_1, e>| = 1;
  * t_S_pred = 0.5 * ln(Lambda_sep).
"""
from __future__ import annotations

import numpy as np
import pytest

from diffusion_memory.data import pair_statistics, subsample_balanced


@pytest.fixture(scope="module")
def two_gaussians():
    d, n, dist = 784, 20_000, 6.0
    rng = np.random.default_rng(0)
    e = rng.standard_normal(d)
    e /= np.linalg.norm(e)
    mu_a = rng.standard_normal(d) * 0.1
    mu_b = mu_a - dist * e
    Xa = (mu_a + rng.standard_normal((n, d))).astype(np.float32)
    Xb = (mu_b + rng.standard_normal((n, d))).astype(np.float32)
    return Xa, Xb, dist, d


def test_pair_statistics_two_identity_gaussians(two_gaussians):
    Xa, Xb, dist, d = two_gaussians
    stats = pair_statistics(Xa, Xb, global_mean=np.zeros(d))
    lam_sep_exact = 1.0 + dist ** 2 / 4.0  # = 10
    print(stats)
    assert stats["separation_ratio"] == pytest.approx(dist / np.sqrt(d), rel=0.02)
    assert stats["lambda_sep"] == pytest.approx(lam_sep_exact, rel=0.02)
    assert stats["lambda_1"] == pytest.approx(lam_sep_exact, rel=0.02)
    assert stats["u1_dot_dir"] == pytest.approx(1.0, abs=0.01)
    assert stats["t_S_pred_sep"] == pytest.approx(0.5 * np.log(lam_sep_exact), abs=0.01)


def test_centred_cosine_and_binary_overlap_exact():
    """Hand-made means: centred cosine and the Phase-2-style overlap have closed forms."""
    a = np.array([1.0, 2.0, 0.0, 0.0])
    b = np.array([0.0, 2.0, 1.0, 0.0])
    delta = np.array([0.1, -0.1, 0.1, -0.1])  # rows mean +/- delta: class means stay exactly a and b,
    A = np.stack([a + delta, a - delta])        # within-class variance is non-zero (separation ratio defined)
    B = np.stack([b + delta, b - delta])
    stats = pair_statistics(A, B, global_mean=np.array([0.0, 1.0, 0.0, 0.0]))
    # centred: (1,1,0,0) and (0,1,1,0) -> cos = 1/2
    assert stats["centred_cosine"] == pytest.approx(0.5, abs=1e-12)
    # median-binarized: a -> [+, +, -, -], b -> [-, +, +, -] (ties at the median map to -1) -> q = 0
    assert stats["binary_overlap"] == pytest.approx(0.0, abs=1e-12)


def test_subsample_balanced_is_nested_and_balanced():
    rng = np.random.default_rng(1)
    y = np.repeat([0, 1], [500, 700])
    X = rng.standard_normal((len(y), 3)).astype(np.float32)
    X[:, 0] = np.arange(len(y))  # unique id per row
    idx64 = set(subsample_balanced(X, y, 64, seed=5)[0][:, 0].tolist())
    X128, y128 = subsample_balanced(X, y, 128, seed=5)
    assert idx64 <= set(X128[:, 0].tolist())
    assert np.bincount(y128).tolist() == [64, 64]
    assert len(set(X128[:, 0].tolist())) == 128  # without replacement
    other = set(subsample_balanced(X, y, 64, seed=6)[0][:, 0].tolist())
    assert other != idx64  # the seed matters
    with pytest.raises(ValueError):
        subsample_balanced(X, y, 63, seed=5)  # K must be even
    with pytest.raises(ValueError):
        subsample_balanced(X, y, 1002, seed=5)  # more than the smaller class
