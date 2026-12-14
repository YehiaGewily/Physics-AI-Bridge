"""Exact tests for the Mixtures label-threshold sensitivity and sample-variance diagnostic.

Every expected value is a closed form or the output of the independent reference
implementation ``diffusion_memory.metrics.labels_pham``; nothing is compared with the
script's own earlier output.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from diffusion_memory.metrics import labels_pham
from diffusion_memory.paths import resolve_result_path
from experiments.diffusion_threshold_sensitivity import (
    band_summary, labels_from_distances, null_rates, pool_distances, pooled_within_class_variance,
)

ROOT = Path(__file__).resolve().parents[1]


def test_labels_from_distances_equal_reference_labels_on_random_data():
    """Precomputed-distance labels must equal metrics.labels_pham exactly, for both pools."""
    rng = np.random.default_rng(0)
    training = rng.normal(size=(40, 6))
    copies = training[rng.integers(0, 40, 30)] + rng.normal(scale=.05, size=(30, 6))
    twins = np.repeat(rng.normal(size=(10, 6)) + 4, 2, axis=0) + rng.normal(scale=.05, size=(20, 6))
    generated = np.concatenate([copies, twins, rng.normal(size=(50, 6))])
    distances = pool_distances(generated, training, prefix=64)
    for tau_M, tau_dup in [(.1, .1), (.2, .05), (.05, .3), (0., 0.)]:
        np.testing.assert_array_equal(
            labels_from_distances(distances["d_train"], distances["d_gen_full"], tau_M, tau_dup),
            labels_pham(generated, training, tau_M, tau_dup))
        np.testing.assert_array_equal(
            labels_from_distances(distances["d_train"][:64], distances["d_gen_prefix"], tau_M, tau_dup),
            labels_pham(generated[:64], training, tau_M, tau_dup))


def test_labels_from_distances_keep_inclusive_thresholds_and_memorization_priority():
    """Integer geometry gives exact distances: d <= tau is inclusive; memorized wins over spurious."""
    d_train = np.array([1., 1., 3., 3., 3.])
    d_gen = np.array([2., 2., 2., 5., 2.000001])
    labels = labels_from_distances(d_train, d_gen, tau_M=1., tau_dup=2.)
    assert labels.tolist() == ["memorized", "memorized", "spurious", "generalized", "generalized"]


def test_pool_distances_match_brute_force():
    rng = np.random.default_rng(1)
    generated, training = rng.normal(size=(30, 4)), rng.normal(size=(9, 4))
    distances = pool_distances(generated, training, prefix=12)
    pairwise_train = np.linalg.norm(generated[:, None] - training[None], axis=-1)
    pairwise_gen = np.linalg.norm(generated[:, None] - generated[None], axis=-1)
    np.fill_diagonal(pairwise_gen, np.inf)
    np.testing.assert_allclose(distances["d_train"], pairwise_train.min(1), rtol=0, atol=1e-12)
    np.testing.assert_allclose(distances["d_gen_full"], pairwise_gen.min(1), rtol=0, atol=1e-12)
    prefix = pairwise_gen[:12, :12]
    np.testing.assert_allclose(distances["d_gen_prefix"], prefix.min(1), rtol=0, atol=1e-12)


def test_pooled_within_class_variance_is_exact_for_constructed_classes():
    """Two classes along axis v with known spread; class split by sign of the projection."""
    d = 4
    centre = np.array([0., 0., 5., 0.])
    direction = np.array([1., 0., 0., 0.])
    offsets = np.array([[0., 1., 0., 0.], [0., -1., 0., 0.], [0., 0., 0., 3.], [0., 0., 0., -3.]])
    class0 = centre + 2 * direction + offsets
    class1 = centre - 2 * direction + 0.5 * offsets
    x = np.concatenate([class0, class1])
    # Unbiased pooled estimate: sum of squared deviations / (d * (n - number_of_classes)).
    expected = (np.sum(offsets ** 2) + np.sum((0.5 * offsets) ** 2)) / (d * (len(x) - 2))
    assert pooled_within_class_variance(x, centre, direction) == pytest.approx(expected, rel=0, abs=1e-15)


def test_pooled_within_class_variance_recovers_sigma_squared_for_large_gaussian_sample():
    rng = np.random.default_rng(2)
    d, sigma, n = 50, .5, 40_000
    direction = np.eye(d)[0]
    labels = rng.integers(0, 2, n)
    x = np.where(labels[:, None] == 0, 3., -3.) * direction + sigma * rng.normal(size=(n, d))
    # SE of the pooled variance per coordinate is sigma^2 * sqrt(2 / (d n)) = 2.5e-4; allow 4 SE.
    assert abs(pooled_within_class_variance(x, np.zeros(d), direction) - sigma ** 2) < 4 * sigma ** 2 * np.sqrt(2 / (d * n))


def test_band_summary_finds_band_peak_and_absent_band():
    K = [16, 64, 256, 1024]
    rows = []
    for seed, spurious in enumerate([[0., .05, .2, .02], [0., .07, .14, .0], [0., .03, .11, .04]]):
        rows += [{"seed": seed, "K": k, "spurious_fraction": s, "memorized_fraction": m}
                 for k, s, m in zip(K, spurious, [1., .8, .3, 0.])]
    summary = band_summary(rows)
    assert summary["K_spur"] == 256
    assert summary["max_spurious_seed_mean"] == pytest.approx(.15, abs=1e-15)
    assert summary["max_spurious_seed_sem"] == pytest.approx(np.std([.2, .14, .11], ddof=1) / np.sqrt(3), abs=1e-15)
    # Band = K with seed-mean spurious fraction strictly above 0.1 (05_step4 section 0.7).
    assert (summary["band_min_K"], summary["band_max_K"]) == (256, 256)
    assert summary["band_exists"] is True
    # K* by log-K interpolation of the seed-mean memorized fraction between K=64 (0.8) and 256 (0.3).
    assert summary["K_star_seed_mean_curve"] == pytest.approx(np.exp(np.log(64) + .6 * np.log(4)), rel=1e-12)
    flat = band_summary([{**row, "spurious_fraction": .1} for row in rows])
    assert flat["band_exists"] is False and np.isnan(flat["band_min_K"]) and np.isnan(flat["band_max_K"])


def test_null_rates_count_inclusive_threshold_hits_exactly():
    """A perfect generator's false-label rate, with the same Pham logic (memorized wins)."""
    fresh_to_train = np.array([.5, 1., 1.5, 2.])
    fresh_to_fresh = np.array([1., 3., 1., 3.])
    rates = null_rates(fresh_to_train, fresh_to_fresh, tau_M=1., tau_dup=1.)
    assert rates == {"null_memorized_rate": .5, "null_spurious_rate": .25}


@pytest.fixture
def mixture_entry() -> dict:
    """Select the archived run used for the label comparison."""
    manifest = json.loads((ROOT / "results/diffusion/gaussian_mixture/run_manifest.json").read_text())
    return next(e for e in manifest["runs"] if e["rho"] == .5 and e["seed"] == 1 and e["K"] == 512)


def test_real_run_training_data_and_thresholds(mixture_entry: dict) -> None:
    """Verify tracked inputs without relying on the generated samples."""
    from experiments.diffusion_threshold_sensitivity import _geometry
    entry = mixture_entry
    cfg, _, _, pool, _ = _geometry(entry["rho"], entry["seed"])
    run = ROOT / resolve_result_path(entry["path"])
    config = json.loads((run / "config.json").read_text())
    metrics = json.loads((run / "metrics.json").read_text())
    digest = hashlib.sha256(pool[:entry["K"]].astype(np.float32).tobytes()).hexdigest()
    assert digest == entry["data_sha256"] == config["data_sha256"]
    assert metrics["config_hash"] == entry["evaluation_config_hash"]
    assert metrics["tau_M"] == cfg.tau_M_rms * np.sqrt(cfg.d)
    assert metrics["tau_dup"] == cfg.tau_dup_rms * np.sqrt(cfg.d)


def test_real_run_relabelled_at_stored_thresholds_reproduces_stored_labels(mixture_entry: dict):
    """Integration check on saved data: regenerated training set hash and stored labels must match."""
    from experiments.diffusion_threshold_sensitivity import load_run
    entry = mixture_entry
    samples = ROOT / resolve_result_path(entry["path"]) / "samples.pt"
    if not samples.is_file():
        pytest.skip(f"Local {samples.relative_to(ROOT)} absent (excluded from Git)")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # the Part 4 drivers evaluate with one thread; distances are then bit-exact
    try:
        run = load_run(entry)
    finally:
        torch.set_num_threads(threads)
    assert run["data_sha256_verified"]
    stored = torch.load(samples, weights_only=False)
    np.testing.assert_array_equal(run["d_train"], np.asarray(stored["d1"]))
    tau = json.loads((ROOT / resolve_result_path(entry["path"]) / "metrics.json").read_text())["tau_M"]
    np.testing.assert_array_equal(
        labels_from_distances(run["d_train"], run["d_gen_full"], tau, tau), np.array(stored["labels_pham_full"]))
    np.testing.assert_array_equal(
        labels_from_distances(run["d_train"][:len(run["d_gen_prefix"])], run["d_gen_prefix"], tau, tau),
        np.array(stored["labels_pham_prop4k"])[:len(run["d_gen_prefix"])])
