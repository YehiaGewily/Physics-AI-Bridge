"""Exact-result tests for the shared-subspace synthetic MLP control (Rule 1: tests first)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from experiments.diffusion_shared_subspace import (
    SharedSubspaceConfig,
    anisotropic_mixture_logpdf,
    compute_subspace_variances,
    fresh_null_spurious_rates,
    reuse_verified_run,
    sample_shared_subspace,
    shared_subspace_geometry,
    summarize_pilot_transitions,
    summarize_seeded_transitions,
)


def test_geometry_invariances_across_d_shared():
    """Trace, PR, mean separation, and orthogonality are strictly identical for d_shared in {0, 5, 10}."""
    d, d_sub = 50, 10
    sigma_par, sigma_perp = 0.5, 0.05
    expected_trace = d_sub * sigma_par**2 + (d - d_sub) * sigma_perp**2
    expected_pr = expected_trace**2 / (d_sub * sigma_par**4 + (d - d_sub) * sigma_perp**4)
    expected_m_norm = 3.0 / math.sqrt(2.0)

    for d_shared in (0, 5, 10):
        g = shared_subspace_geometry(d=d, d_sub=d_sub, d_shared=d_shared,
                                     sigma_par=sigma_par, sigma_perp=sigma_perp)
        # Means sit along e_0 with exact norm 3/sqrt(2), strictly orthogonal to active subspaces.
        assert np.allclose(g["means"][0], np.r_[expected_m_norm, np.zeros(d - 1)])
        assert np.allclose(g["means"][1], np.r_[-expected_m_norm, np.zeros(d - 1)])
        assert 0 not in g["active_pos"] and 0 not in g["active_neg"]
        assert len(g["active_pos"]) == d_sub and len(g["active_neg"]) == d_sub
        assert len(set(g["active_pos"]) & set(g["active_neg"])) == d_shared
        assert g["union_rank"] == 2 * d_sub - d_shared

        # Identical per-class trace, participation ratio, and separation-axis variance.
        for key in ("var_pos", "var_neg"):
            v = g[key]
            assert v.shape == (d,)
            assert math.isclose(float(v.sum()), expected_trace, rel_tol=0.0, abs_tol=1e-12)
            pr = float(v.sum() ** 2 / np.square(v).sum())
            assert math.isclose(pr, expected_pr, rel_tol=0.0, abs_tol=1e-12)
            assert math.isclose(float(v[0]), sigma_perp**2, rel_tol=0.0, abs_tol=1e-15)


def test_geometry_rejects_invalid_dimensions():
    with pytest.raises(ValueError):
        shared_subspace_geometry(d=15, d_sub=10, d_shared=0)  # needs 1 + 20 = 21 dims
    with pytest.raises(ValueError):
        shared_subspace_geometry(d=50, d_sub=10, d_shared=11)
    with pytest.raises(ValueError):
        shared_subspace_geometry(d=50, d_sub=10, d_shared=-1)


def test_within_class_distance_distribution_is_unitarily_equivalent():
    """Within-class pairwise distances have identical distributions across d_shared = 0, 5, 10."""
    medians = []
    for d_shared in (0, 5, 10):
        # Use identical seed: class +1 draws are bit-identical, class -1 differs only by coordinate permutation.
        points, labels, _ = sample_shared_subspace(
            n_total=1000, d_shared=d_shared, seed=7, d=50, d_sub=10, sigma_par=0.5, sigma_perp=0.05
        )
        assert len(points) == 1000
        # Alternating balanced layout: every even prefix K is strictly K/2 per class.
        for K in (32, 64, 128, 256, 512):
            assert int((labels[:K] == 1).sum()) == K // 2
            assert int((labels[:K] == 0).sum()) == K // 2
        neg = points[labels == 0][:200]
        diff = neg[:, None, :] - neg[None, :, :]
        dist = np.sqrt(np.sum(diff * diff, axis=-1))
        medians.append(float(np.median(dist[np.triu_indices(len(neg), 1)])))
    # Because the same RNG stream generates sorted class-local Gaussian coordinates before permuting into
    # active_neg, the Euclidean pairwise distances of class -1 are IDENTICAL to floating-point precision!
    assert math.isclose(medians[0], medians[1], rel_tol=0.0, abs_tol=1e-12)
    assert math.isclose(medians[0], medians[2], rel_tol=0.0, abs_tol=1e-12)


def test_sampling_reproducibility_and_data_hash():
    p1, l1, h1 = sample_shared_subspace(n_total=128, d_shared=5, seed=42)
    p2, l2, h2 = sample_shared_subspace(n_total=128, d_shared=5, seed=42)
    p3, _, h3 = sample_shared_subspace(n_total=128, d_shared=5, seed=43)
    assert np.array_equal(p1, p2)
    assert np.array_equal(l1, l2)
    assert h1 == h2
    assert h1 != h3
    assert not np.array_equal(p1, p3)


def test_anisotropic_mixture_logpdf_matches_exact_formula():
    """Verify exact log-density of equal-weight diagonal anisotropic 2-Gaussian mixture at known points."""
    g = shared_subspace_geometry(d=10, d_sub=3, d_shared=1, R_sep=2.0, sigma_par=0.5, sigma_perp=0.1)
    # At x = +m, component +1 has quadratic form 0; component -1 has (4.0 / 0.1)^2 = 1600 -> negligible.
    x = g["means"][:1]
    lp = anisotropic_mixture_logpdf(x, g)
    expected = (
        -math.log(2.0)
        - 0.5 * (10 * math.log(2.0 * math.pi) + float(np.log(g["var_pos"]).sum()))
    )
    assert math.isclose(float(lp[0]), expected, rel_tol=0.0, abs_tol=1e-12)

    # At x = 0 (midpoint), both components contribute identically since sum(log var) and ||m||^2/sigma_perp^2 match.
    lp0 = anisotropic_mixture_logpdf(np.zeros((1, 10)), g)
    expected0 = -0.5 * (
        10 * math.log(2.0 * math.pi)
        + float(np.log(g["var_pos"]).sum())
        + (2.0**2) / (0.1**2)
    )
    assert math.isclose(float(lp0[0]), expected0, rel_tol=0.0, abs_tol=1e-12)


def test_compute_subspace_variances_recovers_exact_population():
    """Large population draw recovers active var = 0.25 and off-subspace var = 0.0025 tightly."""
    for d_shared in (0, 5, 10):
        g = shared_subspace_geometry(d=50, d_sub=10, d_shared=d_shared, sigma_par=0.5, sigma_perp=0.05)
        pts, _, _ = sample_shared_subspace(n_total=20000, d_shared=d_shared, seed=0)
        v = compute_subspace_variances(pts, g)
        assert abs(v["active_var_generated"] - 0.25) < 0.006
        assert abs(v["active_var_ratio"] - 1.0) < 0.025
        assert abs(v["off_subspace_var_generated"] - 0.0025) < 0.0001
        assert abs(v["off_subspace_var_ratio"] - 1.0) < 0.04
        assert abs(v["class_pos_fraction"] - 0.5) < 0.01


def test_summarize_pilot_transitions_exact_crossing():
    """Exact log-K interpolation recovers K* = sqrt(256 * 512) when mem drops 0.75 -> 0.25."""
    import pandas as pd

    rows = []
    for ds in (0, 5, 10):
        for K, mem in ((64, 1.0), (128, 1.0), (256, 0.75), (512, 0.25), (1024, 0.0)):
            rows.append({
                "seed": 0,
                "d_shared": ds,
                "K": K,
                "pham_full_memorized_fraction": mem,
                "provisional_memorized_fraction": mem,
                "sens_dm_0.050_memorized_fraction": mem,
                "sens_dm_0.100_memorized_fraction": mem,
            })
    df = pd.DataFrame(rows)
    out = summarize_pilot_transitions(df, delta_m_grid=(0.05, 0.10))
    expected_k = math.sqrt(256.0 * 512.0)
    for _, r in out.iterrows():
        assert math.isclose(r["K_star_pham_full"], expected_k, rel_tol=1e-12)
        assert math.isclose(r["K_star_provisional"], expected_k, rel_tol=1e-12)


def test_smoke_end_to_end_in_tmp_dir(tmp_path: Path):
    """Tiny CPU 2-step smoke check verifies full save/load/metrics/seed provenance without touching results/."""
    from experiments.diffusion_shared_subspace import run_experiment

    cfg = SharedSubspaceConfig(
        seed=0,
        seeds=[0],
        d_shared_values=[0, 10],
        K=[16, 32],
        steps=2,
        batch_size=8,
        width=32,
        blocks=1,
        time_dim=16,
        grid_N=10,
        n_gen=2000,  # labels_pham_pools requires n_gen=2000; fast with width=32, grid_N=10 on CPU
        density_reference_n=200,
        device="cpu",
        output=str(tmp_path / "smoke"),
    )
    report = run_experiment(cfg)
    assert report["seed"] == 0
    assert report["n_runs"] == 4
    summary_path = tmp_path / "smoke" / "summary.csv"
    assert summary_path.exists()
    # Check metrics.json and config.json exist for every run and record seed.
    for ds in (0, 10):
        for K in (16, 32):
            rdir = tmp_path / "smoke" / f"dshared{ds}_seed0_K{K}"
            m = json.loads((rdir / "metrics.json").read_text(encoding="utf-8"))
            assert m["seed"] == 0 and m["d_shared"] == ds and m["K"] == K
            assert (rdir / "samples.pt").exists()
            assert (rdir / "config.json").exists()


def test_fresh_null_spurious_rates_invariant_across_d_shared():
    """Fresh true draws have identical null rates across d_shared due to unitary equivalence."""
    r0 = fresh_null_spurious_rates(d_shared=0, K_values=[256, 1024], seed=0, n_gen=200)
    r10 = fresh_null_spurious_rates(d_shared=10, K_values=[256, 1024], seed=0, n_gen=200)
    assert len(r0) == 2 and len(r10) == 2
    for a, b in zip(r0, r10):
        assert a["seed"] == 0 and b["seed"] == 0
        # Because each class's within-class distribution is identical and separation 2||m||=4.24 >> tau,
        # fresh null rates at tau=0.1 RMS (0.707 L2) match identically across d_shared!
        assert math.isclose(a["null_memorized_0.100"], b["null_memorized_0.100"], abs_tol=1e-12)
        assert math.isclose(a["null_spurious_0.100"], b["null_spurious_0.100"], abs_tol=1e-12)


def test_reuse_verified_run_checks_hashes(tmp_path: Path):
    """reuse_verified_run copies a completed run ONLY when both config_hash and data_sha256 match."""
    src = tmp_path / "src_run"
    dst = tmp_path / "dst_run"
    src.mkdir()
    metrics = {"seed": 0, "config_hash": "abc123", "data_sha256": "def456", "K": 64}
    (src / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (src / "model.pt").write_bytes(b"fake-ckpt")
    (src / "samples.pt").write_bytes(b"fake-samples")
    (src / "config.json").write_text(json.dumps({"config_hash": "abc123"}), encoding="utf-8")

    # Wrong hash must NOT reuse.
    assert reuse_verified_run(src, dst, config_hash="WRONG", data_sha256="def456") is None
    assert not dst.exists()
    assert reuse_verified_run(src, dst, config_hash="abc123", data_sha256="WRONG") is None
    assert not dst.exists()

    # Matching hashes copy cleanly and return the verified metrics dict.
    reused = reuse_verified_run(src, dst, config_hash="abc123", data_sha256="def456")
    assert reused == metrics
    assert (dst / "metrics.json").exists() and (dst / "model.pt").exists() and (dst / "samples.pt").exists()


def test_summarize_seeded_transitions_exact_sem_and_slope():
    """Exact 3-seed summary recovers seed_mean, SEM (ddof=1), pooled K*, and exact log-slope beta."""
    import pandas as pd

    # Construct 3 identical-slope seeds with exact K* = 256 * 2^(d_shared/10) (so beta = ln(2)/10).
    rows = []
    expected_beta = math.log(2.0) / 10.0
    for seed, mult in ((0, 0.9), (1, 1.0), (2, 1.1)):
        for ds in (0, 5, 10):
            k_target = 256.0 * mult * (2.0 ** (ds / 10.0))
            for K in (64, 128, 256, 512, 1024, 2048):
                # Piecewise linear in log K crossing 0.5 at exact k_target.
                mem = float(np.clip(0.5 - 0.5 * math.log2(K / k_target), 0.0, 1.0))
                rows.append({
                    "seed": seed,
                    "d_shared": ds,
                    "K": K,
                    "pham_full_memorized_fraction": mem,
                    "provisional_memorized_fraction": mem,
                    "pham_full_spurious_fraction": 0.0,
                })
    df = pd.DataFrame(rows)
    res = summarize_seeded_transitions(df, seed=0, n_boot=200)
    assert len(res["by_d_shared"]) == 3
    # At d_shared=0, per-seed K* are [230.4, 256.0, 281.6] -> mean 256.0, SEM = std(ddof=1)/sqrt(3).
    row0 = res["by_d_shared"][0]
    expected_sem = float(np.std([230.4, 256.0, 281.6], ddof=1) / math.sqrt(3))
    assert math.isclose(row0["pham_full"]["seed_mean"], 256.0, rel_tol=1e-6)
    assert math.isclose(row0["pham_full"]["seed_sem"], expected_sem, rel_tol=1e-6)
    assert math.isclose(res["beta_vs_d_shared"]["pham_full"]["beta"], expected_beta, rel_tol=1e-3)
    assert res["beta_vs_d_shared"]["pham_full"]["ci_excludes_zero"] is True

