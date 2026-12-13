"""Exact-result tests for the Letters aggregation (three label policies) in experiments/diffusion_aggregate.py."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
GRID = ROOT/"results/diffusion/emnist_pairs/grid"


def _synthetic(peaks=(.1, .2, .3)):
    """Memorized fractions that cross 0.5 exactly at a known K per seed, for three policies."""
    rows = []
    stars = {"pham_full": (64., 128., 256.), "rms01_full": (128., 256., 512.), "provisional": (32., 64., 128.)}
    for pair in ("O/V", "E/R"):
        for seed in range(3):
            for K in (16, 64, 256, 512, 1024, 4096):
                row = {"pair": pair, "seed": seed, "K": K, "t_S_classifier": 1.+.1*seed}
                for prefix, star in stars.items():
                    m = float(np.clip(.5+.25*np.log2(star[seed]/K), 0, 1))
                    s = peaks[seed] if K == 512 else 0.
                    row |= {f"{prefix}_memorized_fraction": m, f"{prefix}_spurious_fraction": s,
                            f"{prefix}_generalized_fraction": 1-m-s}
                rows.append(row)
    return pd.DataFrame(rows)


def test_policy_transitions_exact_K_star_K_spur_peak_and_band_for_every_policy():
    from experiments.diffusion_aggregate import ARM_B_POLICIES, policy_transitions
    table = policy_transitions(_synthetic(), group="pair", policies=ARM_B_POLICIES, seed=0, n_boot=1000)
    assert len(table) == 6
    assert set(table.label_policy) == {"pham_full", "rms01", "provisional"}
    expected = {"pham_full": (128., 64., 256.), "rms01": (256., 128., 512.), "provisional": (64., 32., 128.)}
    for _, row in table.iterrows():
        star, low, high = expected[row.label_policy]
        # The seed-mean curve is .5 + .25 mean(log2(star/K)) -> geometric mean of the per-seed stars.
        assert row.K_star == pytest.approx(star)
        assert row.K_star_ci_low == pytest.approx(low) and row.K_star_ci_high == pytest.approx(high)
        assert row.K_star_seed_mean == pytest.approx(np.mean([low, star, high]))
        assert row.K_star_seed_sem == pytest.approx(np.std([low, star, high], ddof=1)/np.sqrt(3))
        assert row.K_spur == 512 and row.K_spur_ci_low == 512 and row.K_spur_ci_high == 512
        assert row.spurious_peak_mean == pytest.approx(.2)
        assert row.spurious_peak_sem == pytest.approx(.1/np.sqrt(3))
        assert row.spurious_edge_min_K_mean == 0 and row.spurious_edge_max_K_mean == 0
        assert bool(row.has_band) and row.spurious_band_min_K == 512 and row.spurious_band_max_K == 512


def test_policy_transitions_reports_no_band_when_the_seed_mean_peak_is_at_most_ten_percent():
    from experiments.diffusion_aggregate import policy_transitions
    table = policy_transitions(_synthetic(peaks=(.06, .09, .09)), group="pair", policies=("pham_full",),
                               seed=0, n_boot=200)
    # Seed-mean peak 0.08 at K=512 (one seed at 0.09): the band needs a seed mean > 0.1.
    assert table.spurious_peak_mean.to_numpy() == pytest.approx([.08, .08])
    assert not table.has_band.any()
    assert table.spurious_band_min_K.isna().all() and (table.spurious_band_width_decades == 0).all()
    assert table.band_statement.eq("no >10% band").all()


def test_policy_transitions_agrees_with_the_arm_A_aggregate_frame_primary_policy():
    from experiments.diffusion_aggregate import aggregate_frame, policy_transitions
    frame = _synthetic().rename(columns={"pair": "rho"})
    frame["rho"] = frame.rho.map({"O/V": 0., "E/R": .5})
    _, legacy = aggregate_frame(frame, seed=0, n_boot=1000)
    new = policy_transitions(frame, group="rho", policies=("pham_full",), seed=0, n_boot=1000)
    for column in ("K_star", "K_star_ci_low", "K_star_ci_high", "K_star_seed_mean", "K_star_seed_sem", "K_spur",
                   "K_spur_ci_low", "K_spur_ci_high"):
        np.testing.assert_allclose(new[column].to_numpy(dtype=float), legacy[column].to_numpy(dtype=float))


def test_aggregate_frame_accepts_a_string_group_column():
    from experiments.diffusion_aggregate import aggregate_frame
    summary, transitions = aggregate_frame(_synthetic(), seed=0, n_boot=200, group="pair")
    assert sorted(transitions.pair) == ["E/R", "O/V"]
    assert len(summary) == 12
    row = summary[(summary.pair == "O/V") & (summary.K == 64)].iloc[0]
    assert row.t_S_classifier_mean == pytest.approx(1.1)
    assert row.t_S_classifier_sem == pytest.approx(.1/np.sqrt(3))


def test_flatten_armB_metrics_keeps_nested_values_under_exact_names():
    from experiments.diffusion_aggregate import flatten_armB_metrics
    metrics = {"seed": 1, "K": 512, "pair": "E_R", "t_S_classifier": 1.2,
               "t_S_bootstrap": {"seed": 1, "estimate": 1.2, "ci95": [1.0, 1.4], "valid_resamples": 999,
                                 "n_boot": 1000},
               "collapse_sensitivity": {"0.25": .3, "0.5": .4, "1.0": .5},
               "per_regime": {"memorized": {"seed": 1, "n_base": 120, "t_S_classifier": 1.1, "t_C_distance": .2},
                              "generalized": {"seed": 1, "n_base": 31, "t_S_classifier": 1.3,
                                              "t_C_distance": .6}},
               "variance": {"within_var_generated": .25, "within_var_population": .3,
                            "generated_classes_by": "classifier argmax"},
               "training": {"seed": 1, "training_seconds": 900., "gpu": "Tesla T4"},
               "identity": {"data_sha256": "abc", "config_hash": "h"}}
    row = flatten_armB_metrics(metrics)
    assert row["t_S_ci95_low"] == 1.0 and row["t_S_ci95_high"] == 1.4 and row["t_S_valid_resamples"] == 999
    assert row["t_C_eps0.25"] == .3 and row["t_C_eps0.5"] == .4 and row["t_C_eps1.0"] == .5
    assert row["memorized_n_base"] == 120 and row["memorized_t_S"] == 1.1 and row["memorized_t_C"] == .2
    assert row["generalized_n_base"] == 31 and row["generalized_t_S"] == 1.3
    assert row["spurious_n_base"] == 0 and np.isnan(row["spurious_t_S"])
    assert row["within_var_generated"] == .25 and row["within_var_population"] == .3
    assert row["within_var_ratio"] == pytest.approx(.25/.3)
    assert row["training_seconds"] == 900. and row["data_sha256"] == "abc"
    assert row["pair"] == "E/R"
    assert "per_regime" not in row and "variance" not in row


@pytest.mark.skipif(not (GRID/"E_R/seed2_K4096/metrics.json").exists(), reason="Letters grid not present")
def test_load_armB_grid_finds_45_distinct_hash_checked_runs():
    from experiments.diffusion_aggregate import load_armB_grid
    frame = load_armB_grid(GRID)
    assert len(frame) == 45
    assert not frame.duplicated(["pair", "seed", "K"]).any()
    assert sorted(frame.pair.unique()) == ["E/R", "O/V", "T/X"]
    assert sorted(frame.K.unique()) == [64, 256, 512, 1024, 4096]
    assert frame.groupby(["pair", "K"]).size().eq(3).all()
    # One grid recipe (manifest config_hash 9774e803...) for all runs; per-run identity hashes differ.
    assert frame.grid_config_hash.nunique() == 1
    assert frame.config_hash.nunique() == 45
