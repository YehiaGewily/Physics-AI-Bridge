"""Exact-result tests for experiments/diffusion_analysis.py (Prompt 4.10).

Covered: whole-seed bootstrap of the between-model slopes beta (ln K* on x) and dt_S/dx, paired within-model
memorized-vs-generalized differences (n_base >= 30 for both labels), honest "no >10% band" reporting, and
the numbers.tex macro formatting.
"""
import numpy as np
import pandas as pd
import pytest

K_GRID = np.array([16., 64., 256., 1024., 4096.])


def _memorized_curves(log_stars: np.ndarray) -> np.ndarray:
    """Memorized fraction .5 + .1 log2(K*/K) per seed (rows) and K (columns), clipped to [0, 1].

    With these K* values no grid point next to a crossing is clipped, so seed means stay linear in log K.
    """
    return np.clip(.5+.1*(log_stars[:, None]-np.log(K_GRID)[None, :])/np.log(2), 0, 1)


def test_kstar_slope_is_exact_and_its_whole_seed_ci_collapses_when_every_seed_has_the_same_beta():
    from experiments.diffusion_analysis import kstar_slope_bootstrap
    x = np.array([0., .5, .8])
    alpha_by_seed, beta = np.log([100., 150., 200.]), -1.3
    curves = {level: _memorized_curves(alpha_by_seed+beta*xi) for level, xi in zip(("a", "b", "c"), x)}
    out = kstar_slope_bootstrap(curves, K_GRID, dict(zip(("a", "b", "c"), x)), seed=0, n_boot=1000)
    assert out["beta"] == pytest.approx(beta, abs=1e-10)
    assert out["ci95"] == pytest.approx([beta, beta], abs=1e-10)
    assert out["valid_resamples"] == 1000 and out["n_seeds"] == 3
    # The intercept is the mean log K* at x = 0 (the geometric mean of the per-seed K*).
    assert out["alpha"] == pytest.approx(alpha_by_seed.mean(), abs=1e-10)


def test_kstar_slope_ci_spans_exactly_the_single_seed_slopes_because_seeds_are_resampled_whole():
    from experiments.diffusion_analysis import kstar_slope_bootstrap
    x = {"a": 0., "b": 1.}
    betas = np.array([-1., 0., .5])
    base = np.log(200.)
    curves = {"a": _memorized_curves(np.full(3, base)), "b": _memorized_curves(base+betas)}
    out = kstar_slope_bootstrap(curves, K_GRID, x, seed=0, n_boot=1000)
    # Seed-mean curves are linear in log K here, so the pooled K* is the geometric mean: beta = mean(betas).
    assert out["beta"] == pytest.approx(betas.mean(), abs=1e-10)
    # A resample of one seed three times gives that seed's slope; with bootstrap seed 0 and 1000 draws there are
    # enough of them that the 2.5/97.5% quantiles are the extreme single-seed slopes.
    assert out["ci95"] == pytest.approx([betas.min(), betas.max()], abs=1e-10)


def test_ts_slope_bootstrap_is_ols_on_seed_means_with_whole_seed_resampling():
    from experiments.diffusion_analysis import slope_bootstrap
    x = np.array([0., .5, .8, .9])
    slopes = np.array([-.8, -.6, -.4])
    t = 1.+slopes[:, None]*x[None, :]
    out = slope_bootstrap(t, x, seed=0, n_boot=1000)
    assert out["slope"] == pytest.approx(slopes.mean(), abs=1e-12)
    assert out["ci95"] == pytest.approx([slopes.min(), slopes.max()], abs=1e-12)
    assert out["intercept"] == pytest.approx(1., abs=1e-12)
    # A NaN crossing in one seed censors every resample that includes it; it is never dropped.
    t[1, 2] = np.nan
    censored = slope_bootstrap(t, x, seed=0, n_boot=1000)
    assert np.isnan(censored["slope"])
    assert censored["valid_resamples"] < 1000 and np.isnan(censored["ci95"]).all()


def _regime_rows():
    rows = []
    for seed in range(3):
        rows.append({"level": "E/R", "seed": seed, "K": 512, "memorized_n_base": 40, "generalized_n_base": 150,
                     "memorized_t_S": 1.2+.1*seed, "generalized_t_S": 1.0+.1*seed+.05*seed,
                     "memorized_t_C": .4, "generalized_t_C": .5})
        # Generalized n_base 29: below 30, must be excluded although the values exist.
        rows.append({"level": "E/R", "seed": seed, "K": 256, "memorized_n_base": 170,
                     "generalized_n_base": 29 if seed else 30, "memorized_t_S": 1.3, "generalized_t_S": 1.0,
                     "memorized_t_C": .7, "generalized_t_C": .6})
        rows.append({"level": "E/R", "seed": seed, "K": 4096, "memorized_n_base": 0, "generalized_n_base": 200,
                     "memorized_t_S": np.nan, "generalized_t_S": 1.3, "memorized_t_C": np.nan,
                     "generalized_t_C": .2})
    return pd.DataFrame(rows)


def test_paired_regime_differences_use_only_models_where_both_labels_have_30_trajectories():
    from experiments.diffusion_analysis import paired_regime_differences
    out = paired_regime_differences(_regime_rows(), group="level", min_n=30, seed=0, n_boot=1000)
    models = out["models"]
    # K=512 for seeds 0,1,2 and K=256 for seed 0 only (n=30 included, n=29 excluded).
    assert sorted(zip(models.K, models.seed)) == [(256, 0), (512, 0), (512, 1), (512, 2)]
    m512 = models[models.K == 512].sort_values("seed")
    np.testing.assert_allclose(m512.diff_t_S, [-.2, -.15, -.1], atol=1e-12)
    np.testing.assert_allclose(m512.diff_t_C, [.1, .1, .1], atol=1e-12)
    cell = out["cells"].set_index("K").loc[512]
    assert cell.n_seeds == 3
    assert cell.diff_t_S_mean == pytest.approx(-.15, abs=1e-12)
    assert cell.diff_t_S_sem == pytest.approx(np.std([-.2, -.15, -.1], ddof=1)/np.sqrt(3), abs=1e-12)
    assert [cell.diff_t_S_ci_low, cell.diff_t_S_ci_high] == pytest.approx([-.2, -.1], abs=1e-12)
    assert cell.diff_t_C_mean == pytest.approx(.1) and cell.diff_t_C_ci_low == pytest.approx(.1)
    single = out["cells"].set_index("K").loc[256]
    assert single.n_seeds == 1 and np.isnan(single.diff_t_S_sem) and np.isnan(single.diff_t_S_ci_low)
    assert out["spurious_models_with_n_base_ge_min"] == 0


def test_pooled_paired_difference_resamples_whole_seeds():
    from experiments.diffusion_analysis import paired_regime_differences
    # Seed 0 has two models with differences -1 and +1 (seed mean 0); seeds 1 and 2 have 0 and 0.
    # Resampling whole seeds keeps both seed-0 models together, so every resample mean is exactly 0.
    # Resampling single models would not.
    rows = []
    for seed, diffs in ((0, (-1., 1.)), (1, (0., 0.)), (2, (0., 0.))):
        for K, diff in zip((256, 512), diffs):
            rows.append({"level": "x", "seed": seed, "K": K, "memorized_n_base": 50, "generalized_n_base": 50,
                         "memorized_t_S": 1., "generalized_t_S": 1.+diff, "memorized_t_C": .5,
                         "generalized_t_C": .5+2*diff})
    out = paired_regime_differences(pd.DataFrame(rows), group="level", min_n=30, seed=0, n_boot=1000)
    pooled = out["pooled"]
    assert pooled["n_models"] == 6 and pooled["n_seeds"] == 3
    assert pooled["diff_t_S_mean"] == 0.
    assert pooled["diff_t_S_ci95"] == [0., 0.]
    assert pooled["diff_t_C_ci95"] == [0., 0.]
    assert pooled["diff_t_S_n_negative"] == 1


def test_band_entry_reports_no_band_honestly_with_the_interior_peak():
    from experiments.diffusion_analysis import band_entry
    row = pd.Series({"K_spur": 512, "spurious_peak_mean": .0668, "spurious_peak_sem": .006, "has_band": False,
                     "spurious_band_min_K": np.nan, "spurious_band_max_K": np.nan,
                     "spurious_edge_min_K_mean": 0., "spurious_edge_max_K_mean": .001})
    entry = band_entry(row)
    assert entry["band"] == "no >10% band"
    assert entry["band_K_range"] is None
    assert entry["K_spur"] == 512 and entry["spurious_peak_mean"] == .0668
    assert entry["interior_peak"] is True
    banded = row.copy()
    banded["has_band"], banded["spurious_band_min_K"], banded["spurious_band_max_K"] = True, 512., 1024.
    banded["spurious_peak_mean"] = .2
    banded = band_entry(banded)
    assert banded["band"] == "spurious band (>10%)" and banded["band_K_range"] == [512., 1024.]


def test_macro_names_contain_letters_only_and_digits_become_words():
    from experiments.diffusion_analysis import macro_name
    assert macro_name("Kstar", "A", "rho", 0.5) == "KstarARhoZeroPointFive"
    assert macro_name("tS", "B", "E/R", "K4096") == "tSBERKFourZeroNineSix"
    assert macro_name("beta", "B", "rms01") == "betaBRmsZeroOne"
    with pytest.raises(ValueError):
        macro_name("")


def test_numbers_tex_formatting_is_exact_and_rejects_duplicates_and_non_finite_values():
    from experiments.diffusion_analysis import Numbers
    numbers = Numbers()
    numbers.add("KstarARhoZero", 551.5271967747805, 1)
    numbers.add_pm("KstarARhoZeroPM", 551.5271967747805, 16.865928907850034, 1)
    numbers.add("NRuns", 45, 0)
    numbers.add_text("BandArmA", "no >10\\% band")
    numbers.add("NegSlope", -0.0004, 3)
    text = numbers.render(source="test")
    assert "\\newcommand{\\KstarARhoZero}{551.5}" in text
    assert "\\newcommand{\\KstarARhoZeroPM}{\\ensuremath{551.5 \\pm 16.9}}" in text
    assert "\\newcommand{\\NRuns}{45}" in text
    assert "\\newcommand{\\BandArmA}{no >10\\% band}" in text
    assert "\\newcommand{\\NegSlope}{-0.000}" not in text and "\\newcommand{\\NegSlope}{0.000}" in text
    assert text.startswith("% Generated by test")
    with pytest.raises(ValueError):
        numbers.add("KstarARhoZero", 1., 1)
    with pytest.raises(ValueError):
        numbers.add("Bad", float("nan"), 2)
    with pytest.raises(ValueError):
        numbers.add("Bad1", 1., 2)


# ------------------------------------------------------------------ Step 5.2 closure: paper macros (2026-12-05)
def test_pooled_paired_difference_counts_negative_t_c_differences_too():
    from experiments.diffusion_analysis import paired_regime_differences
    rows = []
    for seed, diffs in ((0, (-1., 1.)), (1, (-.5, -.5)), (2, (0., -2.))):
        for K, diff in zip((256, 512), diffs):
            rows.append({"level": "x", "seed": seed, "K": K, "memorized_n_base": 50, "generalized_n_base": 50,
                         "memorized_t_S": 1., "generalized_t_S": 1.+diff, "memorized_t_C": .5,
                         "generalized_t_C": .5+2*diff})
    pooled = paired_regime_differences(pd.DataFrame(rows), group="level", min_n=30, seed=0, n_boot=1000)["pooled"]
    # Differences -1, 1, -.5, -.5, 0, -2: four strictly negative (zero is not negative), for t_S and for t_C.
    assert pooled["diff_t_S_n_negative"] == 4 and pooled["diff_t_C_n_negative"] == 4


def test_max_relative_change_is_range_over_minimum_in_percent():
    from experiments.diffusion_analysis import max_relative_change_pct
    assert max_relative_change_pct([552.8, 560.3, 572.8, 564.3]) == pytest.approx(100*20/552.8, abs=1e-12)
    assert max_relative_change_pct([4., 2., 3.]) == pytest.approx(100., abs=1e-12)
    assert max_relative_change_pct([7., 7.]) == 0.
    with pytest.raises(ValueError):
        max_relative_change_pct([0., 1.])


def test_sci_tex_writes_exact_powers_of_ten():
    from experiments.diffusion_analysis import sci_tex
    assert sci_tex(3e-4) == "\\ensuremath{3\\times10^{-4}}"
    assert sci_tex(0.0002) == "\\ensuremath{2\\times10^{-4}}"
    assert sci_tex(1e-5) == "\\ensuremath{10^{-5}}"
    assert sci_tex(2.5e-3) == "\\ensuremath{2.5\\times10^{-3}}"
    assert sci_tex(20000) == "\\ensuremath{2\\times10^{4}}"


def test_tex_text_escapes_underscores_for_text_mode():
    from experiments.diffusion_analysis import tex_text
    assert tex_text("beta (pham_full), beta (rms01)") == "beta (pham\\_full), beta (rms01)"
    assert tex_text("dt_S/dc") == "dt\\_S/dc"
    assert tex_text("none") == "none"


def _gate1_report():
    checks = [
        {"name": "A_rho0_seed0_sign_curve", "max_abs_error": .010, "required_for_gate": True, "pass": True},
        {"name": "A_rho0_seed1_latent_curve", "max_abs_error": .014, "required_for_gate": True, "pass": True},
        {"name": "A_rho0_seed0_sign_crossing_0.775", "exact_crossing": .83, "measured_crossing": .84,
         "crossing_absent_exact": False, "required_for_gate": True, "pass": True},
        {"name": "A_rho0.95_seed0_latent_crossing_0.775", "exact_crossing": None, "measured_crossing": None,
         "crossing_absent_exact": True, "required_for_gate": True, "pass": True},
        {"name": "A_rho0.5_seed2_latent_crossing_0.75", "exact_crossing": .50, "measured_crossing": .48,
         "crossing_absent_exact": False, "required_for_gate": True, "pass": True},
        {"name": "B_K16_seed0_endpoints", "max_rms": 1e-8, "required_for_gate": True, "pass": True},
        {"name": "t_C_distance_vs_predicted_power", "required_for_gate": False, "pass": False}]
    regressions = {"t_C_distance_vs_predicted_biroli_eq10": {"slope": 1.25, "r_squared": .98},
                   "t_C_same_nn_vs_predicted_biroli_eq10": {"slope": 1.24, "r_squared": .999}}
    absent = [{"rho": .95, "m_norm": .4, "sigma": .5, "kind": "latent", "level": .775}]
    return {"checks": checks, "part_b_regressions": regressions, "absent_crossings": absent}


def test_gate1_summary_takes_maxima_over_required_checks_and_skips_absent_crossings():
    from experiments.diffusion_analysis import gate1_summary
    out = gate1_summary(_gate1_report())
    assert out["n_required"] == 6 and out["n_required_pass"] == 6
    assert out["max_curve_error"] == pytest.approx(.014, abs=1e-15)
    # |.84-.83| and |.48-.50|; the absent crossing has no error and is not counted.
    assert out["max_crossing_error"] == pytest.approx(.02, abs=1e-12)
    assert out["eq10_slope_distance"] == 1.25 and out["eq10_r2_distance"] == .98
    assert out["eq10_slope_same_nn"] == 1.24 and out["eq10_r2_same_nn"] == .999
    assert out["absent_rho"] == .95


def test_latent_agreement_at_zero_is_one_half_without_separation_and_hits_the_level_at_the_latent_root():
    from diffusion_memory.cloning import latent_root
    from experiments.diffusion_analysis import latent_agreement_at_zero
    assert latent_agreement_at_zero(0., .5) == pytest.approx(.5, abs=1e-12)
    u = latent_root(.775)
    # a(0) = |m|/sigma, so |m| = u*sigma gives f(a(0)) = 0.775 exactly.
    assert latent_agreement_at_zero(u*.5, .5) == pytest.approx(.775, abs=1e-10)
    assert latent_agreement_at_zero(.4743416490252571, .5) < .775


def _bands():
    rows = []
    for rho in (0., .9):
        for dm in (.05, .1, .25):
            for ds in (.1, .15, .2):
                band = (dm == .05 and ds >= .1) or (dm == .1 and ds >= .15)
                rows.append({"pool": "full", "rho": rho, "delta_m_rms": dm, "delta_s_rms": ds,
                             "K_star_seed_mean_curve": {.05: 400., .1: 550., .25: 1070.}[dm]+10*rho,
                             "band_exists": band, "max_spurious_seed_mean": .05+ds-dm+rho/100})
    rows.append({"pool": "prop4k", "rho": 0., "delta_m_rms": .1, "delta_s_rms": .1, "K_star_seed_mean_curve": 1.,
                 "band_exists": True, "max_spurious_seed_mean": .9})
    return pd.DataFrame(rows)


def test_delta_sensitivity_reads_kstar_ranges_and_the_band_onset_from_the_full_pool():
    from experiments.diffusion_analysis import delta_sensitivity
    out = delta_sensitivity(_bands(), delta_m=.1, delta_s=.1, delta_m_values=(.05, .25))
    assert out["K_star_range"][.05] == [400., 409.] and out["K_star_range"][.25] == [1070., 1079.]
    # At the preregistered delta_m = .1 the first delta_s with a band (any rho) is .15; peaks .1+rho/100.
    assert out["band_onset_delta_s"] == .15
    assert out["band_onset_peak_range"] == pytest.approx([.10, .109], abs=1e-12)
    # The prop4k row is ignored; delta_m = .05 at the preregistered delta_s = .1 already has a band.
    assert out["low_delta_m_band_peak_range"] == pytest.approx([.10, .109], abs=1e-12)


# ------------------------------------------------------------------ Step 5.3 additions: math minus, SS, Check 1, Check 3
def test_numbers_add_wraps_negative_scalars_in_ensuremath_and_keeps_positives_plain():
    from experiments.diffusion_analysis import Numbers
    numbers = Numbers()
    numbers.add("PosVal", 0.668, 3)
    numbers.add("ZeroVal", 0.0, 2)
    numbers.add("NegZero", -0.0004, 3)
    numbers.add("NegFloat", -0.1431, 3)
    numbers.add("NegSlope", -1.8394, 3)
    numbers.add("NegInt", -5, 0)
    text = numbers.render(source="test")
    assert "\\newcommand{\\PosVal}{0.668}" in text
    assert "\\newcommand{\\ZeroVal}{0.00}" in text
    assert "\\newcommand{\\NegZero}{0.000}" in text
    assert "\\newcommand{\\NegFloat}{\\ensuremath{-0.143}}" in text
    assert "\\newcommand{\\NegSlope}{\\ensuremath{-1.839}}" in text
    assert "\\newcommand{\\NegInt}{\\ensuremath{-5}}" in text


def test_shared_subspace_summary_extracts_exact_metrics_and_verifies_consistency():
    from experiments.diffusion_analysis import shared_subspace_summary
    d_shared_vals = [0, 5, 10]
    union_ranks = {0: 20, 5: 15, 10: 10}
    k_pham = {0: 900.0, 5: 1080.0, 10: 1260.0}  # +40.0%
    k_prov = {0: 400.0, 5: 480.0, 10: 540.0}    # +35.0%
    by_ds = []
    trans_rows = []
    for ds in d_shared_vals:
        by_ds.append({
            "d_shared": ds,
            "n_seeds": 3,
            "pham_full": {
                "pooled": k_pham[ds],
                "ci95": [k_pham[ds] - 20.0, k_pham[ds] + 20.0],
                "seed_mean": k_pham[ds] + 1.0,
                "seed_sem": 10.0,
            },
            "provisional": {
                "pooled": k_prov[ds],
                "ci95": [k_prov[ds] - 5.0, k_prov[ds] + 5.0],
                "seed_mean": k_prov[ds] + 0.5,
                "seed_sem": 2.0,
            },
        })
        trans_rows.append({
            "d_shared": ds, "n_seeds": 3,
            "K_star_pham_full": k_pham[ds], "K_star_provisional": k_prov[ds],
            "spurious_peak_pham_full": 0.30 - 0.01 * ds, "K_spur_pham_full": 1024,
        })
    report = {
        "seed": 0,
        "n_runs": 18,
        "seeded_transitions": {
            "seed": 0, "n_boot": 1000, "n_seeds": 3,
            "by_d_shared": by_ds,
            "beta_vs_d_shared": {
                "pham_full": {"beta": 0.03365, "ci95": [0.0320, 0.0350], "ci_excludes_zero": True},
                "provisional": {"beta": 0.03001, "ci95": [0.0280, 0.0320], "ci_excludes_zero": True},
            },
        },
    }
    sum_rows = []
    act_ratios = {0: 0.875, 5: 0.865, 10: 0.854}
    dsm_1024 = {0: 0.08676, 5: 0.08133, 10: 0.07258}
    for seed in (0, 1, 2):
        for ds in d_shared_vals:
            for K in (1024, 2048):
                sum_rows.append({
                    "seed": seed, "d_shared": ds, "union_rank": union_ranks[ds],
                    "per_class_pr": 10.811675329868049, "K": K,
                    "active_var_ratio": act_ratios[ds] + (seed - 1) * 0.005,
                    "final_1000_mean_dsm_loss": dsm_1024[ds] + (seed - 1) * 0.0001 if K == 1024 else 0.12,
                })
    null_df = pd.DataFrame([
        {"seed": 0, "d_shared": ds, "K": K, "null_spurious_0.100": 0.015}
        for ds in d_shared_vals for K in (1024, 2048)
    ])
    out = shared_subspace_summary(report, pd.DataFrame(sum_rows), pd.DataFrame(trans_rows), null_df)
    assert out["n_runs"] == 18 and out["n_seeds"] == 3 and out["d_sub"] == 10
    assert out["union_ranks"] == {"0": 20, "5": 15, "10": 10}
    assert out["per_class_pr"] == pytest.approx(10.811675329868049, abs=1e-12)
    assert out["pham_full"]["rel_increase_pct"] == pytest.approx(40.0, abs=1e-12)
    assert out["provisional"]["rel_increase_pct"] == pytest.approx(35.0, abs=1e-12)
    assert out["pham_full"]["beta_vs_d_shared"]["beta"] == pytest.approx(0.03365, abs=1e-12)
    assert out["provisional"]["beta_vs_d_shared"]["beta"] == pytest.approx(0.03001, abs=1e-12)
    assert out["k2048_active_var_ratio_range"] == pytest.approx([0.854, 0.875], abs=1e-12)
    assert out["k1024_dsm_loss"]["0"]["mean"] == pytest.approx(0.08676, abs=1e-12)
    assert out["k1024_dsm_loss"]["5"]["mean"] == pytest.approx(0.08133, abs=1e-12)
    assert out["k1024_dsm_loss"]["10"]["mean"] == pytest.approx(0.07258, abs=1e-12)
    assert out["null_spurious_rate_0100"] == pytest.approx(0.015, abs=1e-12)
    # Inconsistent run count must raise.
    bad = dict(report, n_runs=99)
    with pytest.raises((ValueError, RuntimeError)):
        shared_subspace_summary(bad, pd.DataFrame(sum_rows), pd.DataFrame(trans_rows), null_df)


def test_armb_calibration_provenance_verifies_bin_jitter_and_extracts_edges():
    from experiments.diffusion_analysis import armb_calibration_provenance

    def _ref(pair_stem, max_edge, first_nz):
        edges = np.linspace(0.0, max_edge, 129).tolist()
        ho = [0] * 128
        ho[first_nz] = 2
        return {
            "seed": 0, "pair": pair_stem, "tau_M": 0.5 * (edges[3] + edges[4]),
            "near_copy_jitter_rms": 0.01, "selected_bin": 3,
            "edges": edges, "held_out_counts": ho,
        }

    refs = {"O/V": _ref("O_V", 15.1, 44), "T/X": _ref("T_X", 19.3, 27), "E/R": _ref("E_R", 17.9, 48)}
    out = armb_calibration_provenance(refs)
    assert out["selected_bin"] == 3 and out["n_bins"] == 128
    assert out["near_copy_jitter_rms"] == pytest.approx(0.01, abs=1e-15)
    assert out["by_pair"]["O/V"]["max_edge"] == pytest.approx(15.1, abs=1e-12)
    assert out["by_pair"]["T/X"]["max_edge"] == pytest.approx(19.3, abs=1e-12)
    assert out["by_pair"]["E/R"]["max_edge"] == pytest.approx(17.9, abs=1e-12)
    assert out["by_pair"]["O/V"]["earliest_held_out_bin"] == 44
    assert out["by_pair"]["O/V"]["earliest_held_out_edge"] == pytest.approx(15.1 * 44 / 128, abs=1e-12)
    assert out["by_pair"]["T/X"]["earliest_held_out_edge"] == pytest.approx(19.3 * 27 / 128, abs=1e-12)
    assert out["by_pair"]["E/R"]["earliest_held_out_edge"] == pytest.approx(17.9 * 48 / 128, abs=1e-12)
    bad = dict(refs)
    bad["O/V"] = dict(refs["O/V"], selected_bin=4)
    with pytest.raises((ValueError, RuntimeError)):
        armb_calibration_provenance(bad)


def test_armb_fixed_tau_sweep_and_bimodal_valley_exact():
    from experiments.diffusion_analysis import armb_fixed_tau_sweep, bimodal_valley_l2
    ks = (64, 256, 512, 1024, 4096)
    taus = (0.412, 0.5, 0.75, 2.80, 6.0)
    # Build exact 100-sample d1 arrays per (pair, seed, K) so we know the exact memorized fraction at every tau.
    # For K=64, 256: all samples <= 0.3 (mem=1.0). For K=1024, 4096: all samples = 9.0 (mem=0.0).
    # At K=512: put specific fractions below each tau so K* crosses 0.5 between 256 and 512 (if mem<0.5)
    # or between 512 and 1024 (if mem>0.5).
    # Specifically, at K=512:
    #   O/V: 30 at 0.30, 30 at 0.60, 40 at 9.0 -> mem(<=0.5)=0.30, mem(>=0.75)=0.60
    #   T/X: 40 at 0.30, 15 at 0.60, 45 at 9.0 -> mem(<=0.5)=0.40, mem(>=0.75)=0.55
    #   E/R: 20 at 0.30, 10 at 0.60, 70 at 9.0 -> mem(<=0.5)=0.20, mem(>=0.75)=0.30
    # Hence at tau <= 0.50: T/X (0.40) > O/V (0.30) > E/R (0.20) -> non-monotone!
    # At tau >= 0.75: O/V (0.60) > T/X (0.55) > E/R (0.30) -> strictly monotone O/V > T/X > E/R!
    k512_d1 = {
        "O/V": np.array([0.3] * 30 + [0.6] * 30 + [9.0] * 40),
        "T/X": np.array([0.3] * 40 + [0.6] * 15 + [9.0] * 45),
        "E/R": np.array([0.3] * 20 + [0.6] * 10 + [9.0] * 70),
    }
    d1_by_run = {}
    for p in ("O/V", "T/X", "E/R"):
        for s in (0, 1, 2):
            for K in ks:
                if K <= 256:
                    d1_by_run[(p, s, K)] = np.full(100, 0.2)
                elif K == 512:
                    d1_by_run[(p, s, K)] = k512_d1[p].copy()
                else:
                    d1_by_run[(p, s, K)] = np.full(100, 9.0)
    out = armb_fixed_tau_sweep(d1_by_run, seeds=(0, 1, 2), grid=ks, tau_grid=taus)
    assert out["all_ge_075_monotone"] is True
    assert out["all_le_050_non_monotone"] is True
    assert out["monotone_min_tau_L2"] == pytest.approx(0.75, abs=1e-12)
    assert out["monotone_max_tau_L2"] == pytest.approx(6.0, abs=1e-12)
    assert out["n_taus"] == 5 and out["n_monotone_taus"] == 3
    # Verify exact log-K crossing at tau=0.75 for O/V (mem drops 0.60 at 512 -> 0.0 at 1024):
    # fraction = (0.5 - 0.6) / (0.0 - 0.6) = 1/6 -> K* = 512 * 2^(1/6)
    row075 = [r for r in out["rows"] if np.isclose(r["tau_L2"], 0.75)][0]
    assert row075["K_star_OV"] == pytest.approx(512.0 * (2.0 ** (1.0 / 6.0)), rel=1e-12)
    assert row075["monotone_decreasing"] is True
    # Bimodal valley check: strong near peak at 0.25, strictly populated interior bins with minimum at 4.75,
    # and strong far peak at 7.25.
    vals = np.concatenate([
        np.full(200, 0.25), np.full(140, 0.75), np.full(80, 1.25), np.full(60, 1.75),
        np.full(40, 2.25), np.full(35, 2.75), np.full(30, 3.25), np.full(25, 3.75),
        np.full(20, 4.25), np.full(5, 4.75), np.full(30, 5.25), np.full(45, 5.75),
        np.full(60, 6.25), np.full(100, 6.75), np.full(150, 7.25), np.full(50, 7.75),
    ])
    v = bimodal_valley_l2(vals, bin_width=0.5, max_edge=15.0, near_max=2.0, far_min=5.0)
    assert v["near_mode_L2"] == pytest.approx(0.25, abs=1e-12)
    assert v["valley_L2"] == pytest.approx(4.75, abs=1e-12)
    assert v["far_mode_L2"] == pytest.approx(7.25, abs=1e-12)
    assert v["valley_count"] == 5


def test_pair_complexity_metrics_exact_pr_pca90_and_within_class_nn():
    from experiments.diffusion_analysis import pair_complexity_metrics
    # Class A: 4 points at (+-1, 0, ...) and (0, +-1, ...) in R^6 -> cov diag = [0.5, 0.5, 0, 0, 0, 0],
    # PR = (1.0)^2 / (0.25 + 0.25) = 2.0, within-class 1-NN = sqrt(2) for every point!
    Xa = np.array([
        [1., 0., 0., 0., 0., 0.],
        [-1., 0., 0., 0., 0., 0.],
        [0., 1., 0., 0., 0., 0.],
        [0., -1., 0., 0., 0., 0.],
    ])
    # Class B: 8 points at +-2 along axes 2, 3, 4, 5 -> cov diag = [0, 0, 1, 1, 1, 1],
    # PR = 4.0, within-class 1-NN = sqrt(8) = 2*sqrt(2) for every point!
    Xb = np.zeros((8, 6))
    for i in range(4):
        Xb[2 * i, 2 + i] = 2.0
        Xb[2 * i + 1, 2 + i] = -2.0
    X = np.vstack([Xa, Xb])
    y = np.array([0] * 4 + [1] * 8)
    # Pooled covariance: 12 points, zero mean, diag = [2/12, 2/12, 8/12, 8/12, 8/12, 8/12] = [1/6, 1/6, 2/3, 2/3, 2/3, 2/3].
    # sum = 3.0, sum_sq = 2*(1/36) + 4*(4/9) = 1/18 + 32/18 = 33/18 = 11/6 -> pooled PR = 9 / (11/6) = 54/11.
    # Sorted cumsum / 3.0: [2/9, 4/9, 6/9, 8/9=0.8889, 8.5/9=0.9444, 1.0] -> pca90_dim = 5!
    # Within-class 1-NN: 4 values of sqrt(2) and 8 values of 2*sqrt(2) -> median = 2*sqrt(2)!
    out = pair_complexity_metrics(X, y, ("A", "B"))
    assert out["letter_pr"]["A"] == pytest.approx(2.0, abs=1e-12)
    assert out["letter_pr"]["B"] == pytest.approx(4.0, abs=1e-12)
    assert out["pooled_pr"] == pytest.approx(54.0 / 11.0, abs=1e-12)
    assert out["pca90_dim"] == 5
    assert out["within_class_median_nn_L2"] == pytest.approx(2.0 * np.sqrt(2.0), abs=1e-12)
    assert out["letter_median_nn_L2"]["A"] == pytest.approx(np.sqrt(2.0), abs=1e-12)
    assert out["letter_median_nn_L2"]["B"] == pytest.approx(2.0 * np.sqrt(2.0), abs=1e-12)



# ------------------------------------------------------------------ Step 5.4 additions: t-intervals, control band,
# pilot fractions, endpoint change, seed-level H2 gaps, per-epsilon Delta t_C, print-size figures
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
from pathlib import Path  # noqa: E402

# Exact closed forms (not scipy): df = 2 has CDF 1/2 + t/(2 sqrt(2+t^2)), so t_{p,2} = a sqrt(2/(1-a^2)), a = 2p-1;
# df = 1 is Cauchy, t_{p,1} = tan(pi (p - 1/2)). (scipy.stats.t.ppf alone is off by ~1e-10 here; t_critical polishes it.)
T_CRIT_DF2 = 0.95*math.sqrt(2./(1.-0.95**2))
T_CRIT_DF1 = math.tan(math.pi*.475)
T_TOL = 1e-12


def test_t_interval_is_mean_plus_minus_student_t_times_sem_exactly_for_one_two_three():
    from experiments.diffusion_analysis import t_interval
    out = t_interval([1., 2., 3.])
    sem = 1./math.sqrt(3)  # std(ddof=1) = 1, n = 3
    half = T_CRIT_DF2*sem
    assert out["n"] == 3 and out["df"] == 2 and out["level"] == .95
    assert out["mean"] == pytest.approx(2., abs=1e-15)
    assert out["sem"] == pytest.approx(sem, abs=1e-15)
    assert T_CRIT_DF2 == pytest.approx(4.302652729911275, abs=1e-9)  # the familiar 4.30265273
    assert out["t_crit"] == pytest.approx(T_CRIT_DF2, abs=T_TOL)
    assert out["half_width"] == pytest.approx(half, abs=T_TOL)
    assert [out["low"], out["high"]] == pytest.approx([2.-half, 2.+half], abs=T_TOL)
    assert out["excludes_zero"] is False
    # An interval that excludes zero: mean 10, sd 1.
    far = t_interval([9., 10., 11.])
    assert far["excludes_zero"] is True and far["low"] > 0
    neg = t_interval([-9., -10., -11.])
    assert neg["excludes_zero"] is True and neg["high"] < 0
    # Two seeds: t_{0.975,1} = 12.706204736432095.
    two = t_interval([0., 2.])
    assert two["half_width"] == pytest.approx(T_CRIT_DF1, abs=T_TOL)  # sd = sqrt(2), SEM = 1
    # Other level: 90% with n=3 uses t_{0.95,2} = 0.9 sqrt(2/(1-0.81)).
    assert t_interval([1., 2., 3.], level=.90)["t_crit"] == pytest.approx(0.9*math.sqrt(2./(1.-.81)), abs=T_TOL)


def test_t_interval_is_censored_by_a_nan_or_a_single_seed():
    from experiments.diffusion_analysis import t_interval
    for values in ([1., np.nan, 3.], [1.]):
        out = t_interval(values)
        assert np.isnan(out["low"]) and np.isnan(out["high"]) and out["excludes_zero"] is False


def test_nominal_range_coverage_of_n_seeds_is_one_minus_two_times_half_to_the_n():
    from experiments.diffusion_analysis import range_coverage_pct
    assert range_coverage_pct(3) == pytest.approx(75., abs=1e-12)
    assert range_coverage_pct(2) == pytest.approx(50., abs=1e-12)
    assert range_coverage_pct(4) == pytest.approx(87.5, abs=1e-12)


def test_per_seed_kstar_reuses_the_estimate_K_star_interpolation_and_per_seed_slopes_match_the_bootstrap_helper():
    from diffusion_memory.metrics import estimate_K_star
    from experiments.diffusion_analysis import kstar_slope_bootstrap, kstar_slope_per_seed, per_seed_kstar
    log_stars = np.log([100., 150., 200.])
    table = _memorized_curves(log_stars)
    mine = per_seed_kstar(table, K_GRID)
    frame = pd.DataFrame([{"seed": s, "K": k, "memorized_fraction": table[s, j]}
                          for s in range(3) for j, k in enumerate(K_GRID)])
    ref = estimate_K_star(frame, seed=0, n_boot=5)["per_seed"]
    assert mine == pytest.approx([ref[0], ref[1], ref[2]], abs=1e-12)
    assert mine == pytest.approx(np.exp(log_stars), rel=1e-9)
    x = {"a": 0., "b": 1.}
    betas = np.array([-1., 0., .5])
    curves = {"a": _memorized_curves(np.full(3, np.log(200.))), "b": _memorized_curves(np.log(200.)+betas)}
    assert kstar_slope_per_seed(curves, K_GRID, x) == pytest.approx(betas, abs=1e-10)
    assert kstar_slope_per_seed(curves, K_GRID, x) == pytest.approx(
        kstar_slope_bootstrap(curves, K_GRID, x, seed=0, n_boot=10)["beta_per_seed"], abs=1e-15)


def test_t_interval_macros_use_the_t_suffix_and_the_existing_ci_format():
    from experiments.diffusion_analysis import Numbers, add_t_interval, t_interval
    N = Numbers()
    add_t_interval(N, "BetaTCIA", "BetaTMeanA", "BetaTExclZeroA", t_interval([1., 2., 3.]), 3)
    half = T_CRIT_DF2/math.sqrt(3)  # 2.484...
    assert N.entries["BetaTCIA"] == f"\\ensuremath{{[{2-half:.3f}, {2+half:.3f}]}}"
    assert N.entries["BetaTMeanA"] == "2.000"
    assert N.entries["BetaTExclZeroA"] == "no"
    add_t_interval(N, "XTCI", "XTMean", "XTExclZero", t_interval([9., 10., 11.]), 1)
    assert N.entries["XTExclZero"] == "yes"


def _spur_frame():
    """Two d_shared levels, 3 seeds, K in (32, 1024, 2048); pham_full and provisional spurious fractions."""
    rows = []
    peak_k = {0: [.30, .32, .34], 5: [.05, .06, .07]}          # K = 1024 per seed
    top_k = {0: [.07, .09, .11], 5: [.20, .20, .20]}           # K = 2048 per seed
    for ds in (0, 5):
        for s in range(3):
            for K, val in ((32, .0), (1024, peak_k[ds][s]), (2048, top_k[ds][s])):
                rows.append({"d_shared": ds, "seed": s, "K": K, "pham_full_spurious_fraction": val,
                             "provisional_spurious_fraction": .001*s})
    return pd.DataFrame(rows)


def test_spurious_band_summary_peak_k_sem_top_k_and_the_ten_percent_band_use_the_seed_mean_strictly_above():
    from experiments.diffusion_analysis import spurious_band_summary
    out = spurious_band_summary(_spur_frame(), column="pham_full_spurious_fraction", threshold=.1)
    z, f = out["0"], out["5"]
    assert z["peak_mean"] == pytest.approx(.32, abs=1e-12) and z["peak_K"] == 1024
    assert z["peak_sem"] == pytest.approx(np.std([.30, .32, .34], ddof=1)/np.sqrt(3), abs=1e-12)
    assert z["top_K"] == 2048
    assert z["top_mean"] == pytest.approx(.09, abs=1e-12)
    assert z["top_sem"] == pytest.approx(np.std([.07, .09, .11], ddof=1)/np.sqrt(3), abs=1e-12)
    assert z["peak_exceeds_threshold"] is True
    # The K = 2048 seed mean (.09) is below the threshold, so only K = 1024 is in the band.
    assert z["top_exceeds_threshold"] is False
    assert z["band_K_range"] == [1024.0, 1024.0] and z["has_band"] is True
    assert f["peak_K"] == 2048 and f["peak_mean"] == pytest.approx(.20, abs=1e-12)
    assert f["band_K_range"] == [2048.0, 2048.0] and f["top_exceeds_threshold"] is True
    prov = spurious_band_summary(_spur_frame(), column="provisional_spurious_fraction", threshold=.1)
    assert prov["0"]["has_band"] is False and prov["0"]["band_K_range"] is None
    assert prov["0"]["peak_exceeds_threshold"] is False


def test_pilot_memorization_reads_the_seed_zero_grid_row_and_the_pilot_report():
    from experiments.diffusion_analysis import pilot_memorization
    B = pd.DataFrame([
        {"pair": "E/R", "K": 256, "seed": 0, "pham_full_memorized_fraction": .851, "provisional_memorized_fraction": .933},
        {"pair": "E/R", "K": 256, "seed": 1, "pham_full_memorized_fraction": .5, "provisional_memorized_fraction": .5},
        {"pair": "E/R", "K": 512, "seed": 0, "pham_full_memorized_fraction": .1, "provisional_memorized_fraction": .2},
        {"pair": "O/V", "K": 256, "seed": 0, "pham_full_memorized_fraction": .9, "provisional_memorized_fraction": .9}])
    pilot = {"K": 256, "seed": 0, "pham_full_memorized_fraction": 1.0, "provisional_memorized_fraction": .99}
    out = pilot_memorization(B, pilot)
    assert out == {"pair": "E/R", "K": 256, "seed": 0, "grid_pham_full": .851, "grid_provisional": .933,
                   "pilot_pham_full": 1.0, "pilot_provisional": .99}
    with pytest.raises(ValueError):
        pilot_memorization(B[B.seed != 0], pilot)


def test_endpoint_change_is_last_minus_first_over_first_and_differs_from_the_max_minus_min_spread():
    from experiments.diffusion_analysis import endpoint_relative_change_pct, max_relative_change_pct
    values = [100., 103.6, 101., 102.1]  # rho = 0 ... 0.9
    assert endpoint_relative_change_pct(values) == pytest.approx(2.1, abs=1e-12)
    assert max_relative_change_pct(values) == pytest.approx(3.6, abs=1e-12)  # (max - min)/min = (103.6 - 100)/100
    assert endpoint_relative_change_pct([100., 97.]) == pytest.approx(-3., abs=1e-12)
    with pytest.raises(ValueError):
        endpoint_relative_change_pct([0., 1.])


def test_seed_level_gaps_average_over_K_per_seed_then_over_the_three_seeds():
    from experiments.diffusion_analysis import seed_level_gap_summary
    rows = []
    # pair P: signal reference 2.0, Gaussian-sign reference 1.0. Gaps (t_S - ref) by (seed, K):
    t_S = {(0, 64): 1.5, (0, 256): 1.9, (1, 64): 1.8, (1, 256): 2.2, (2, 64): 1.0, (2, 256): 2.0}
    for (seed, K), v in t_S.items():
        rows.append({"pair": "P", "seed": 0, "run_seed": seed, "K": K, "t_S_classifier": v,
                     "t_S_predicted_signal": 2.0, "pool_one_d_sign": 1.0})
    out = seed_level_gap_summary(pd.DataFrame(rows), pairs=["P"], seed_column="run_seed",
                                 references={"signal": "t_S_predicted_signal", "gauss_sign": "pool_one_d_sign"})
    sig = [np.mean([-.5, -.1]), np.mean([-.2, .2]), np.mean([-1., 0.])]   # [-.3, 0, -.5]
    gs = [np.mean([.5, .9]), np.mean([.8, 1.2]), np.mean([0., 1.])]       # [.7, 1.0, .5]
    assert out["P"]["signal"]["per_seed"] == pytest.approx(sig, abs=1e-12)
    assert out["P"]["signal"]["mean"] == pytest.approx(np.mean(sig), abs=1e-12)
    assert out["P"]["signal"]["sem"] == pytest.approx(np.std(sig, ddof=1)/np.sqrt(3), abs=1e-12)
    assert out["P"]["gauss_sign"]["mean"] == pytest.approx(np.mean(gs), abs=1e-12)
    assert out["P"]["gauss_sign"]["sem"] == pytest.approx(np.std(gs, ddof=1)/np.sqrt(3), abs=1e-12)
    # Run-level counts: signal gaps > 0 in 1 of 6 runs (2.2 - 2.0), Gaussian-sign gaps > 0 in 5 of 6 (0 is not > 0).
    assert out["P"]["signal"]["n_runs_positive"] == 1 and out["P"]["signal"]["n_runs"] == 6
    assert out["P"]["gauss_sign"]["n_runs_positive"] == 5
    assert out["all"]["signal"]["per_seed"] == pytest.approx(sig, abs=1e-12)
    assert out["all"]["signal"]["sem"] == pytest.approx(np.std(sig, ddof=1)/np.sqrt(3), abs=1e-12)
    assert out["all"]["gauss_sign"]["n_runs_positive"] == 5 and out["all"]["gauss_sign"]["n_runs"] == 6


def _clone_frame():
    """Two regimes x 2 bases x 3 clone times; the median clone distance per (regime, time) is exact."""
    dist = {"memorized": [.1, .3, .9], "generalized": [.05, .15, 1.2]}
    rows = []
    for regime, vals in dist.items():
        for base in range(2):
            for t, d in zip((.1, .2, .4), vals):
                rows.append({"base_id": base+(10 if regime == "generalized" else 0), "t_clone": t,
                             "same_class": True, "clone_dist": d, "regime": regime})
    return pd.DataFrame(rows)


def test_regime_t_C_by_eps_scales_eps_ref_and_scale_one_is_the_stored_definition():
    from diffusion_memory.metrics import t_collapse
    from experiments.diffusion_analysis import regime_t_C_by_eps
    clones = _clone_frame()
    out = regime_t_C_by_eps(clones, eps_ref=1., scales=(.25, .5, 1.), regimes=("memorized", "generalized"))
    # t_C = largest time whose median clone distance is < eps.
    assert out["memorized"] == {.25: .1, .5: .2, 1.: .4}
    assert out["generalized"] == {.25: .2, .5: .2, 1.: .2}
    assert out["generalized"][1.] == t_collapse(clones[clones.regime == "generalized"], 1.)


def test_delta_sign_counts_report_negative_positive_zero_and_missing():
    from experiments.diffusion_analysis import delta_sign_counts
    out = delta_sign_counts([-.2, 0., .1, np.nan, -.01])
    assert out == {"n_models": 5, "n_finite": 4, "n_nan": 1, "n_negative": 2, "n_zero": 1, "n_positive": 1,
                   "mean": pytest.approx(np.mean([-.2, 0., .1, -.01]), abs=1e-12)}


def test_delta_t_C_by_eps_from_regime_t_C_is_generalized_minus_memorized_per_model():
    from experiments.diffusion_analysis import delta_t_C_by_eps
    per_model = [{(.25): {"memorized": .1, "generalized": .2}, 1.: {"memorized": .4, "generalized": .2}},
                 {.25: {"memorized": np.nan, "generalized": .2}, 1.: {"memorized": .3, "generalized": .1}}]
    out = delta_t_C_by_eps(per_model, scales=(.25, 1.))
    assert out[.25][0] == pytest.approx(.1, abs=1e-12) and np.isnan(out[.25][1])
    assert out[1.] == pytest.approx([-.2, -.2], abs=1e-12)


# ---- figures at print size (audit 29)
LINEWIDTH_IN = 5.5
MAIN_TEX = Path(__file__).resolve().parents[1]/"papers"/"research"/"main.tex"


def _tex_width_fractions() -> dict:
    text = re.sub(r"(?<!\\)%.*", "", MAIN_TEX.read_text(encoding="utf-8"))
    out = {}
    for m in re.finditer(r"\\includegraphics\[width=([0-9.]*)\\linewidth\]\{(F\d)_", text):
        out[m.group(2)] = float(m.group(1) or 1.)
    return out


def _errorbars(ax) -> list:
    """(y, low, high) arrays of every vertical error-bar container of an axes, read back from the artists."""
    from matplotlib.container import ErrorbarContainer
    out = []
    for c in ax.containers:
        if isinstance(c, ErrorbarContainer) and c.lines[0] is not None:  # bar-chart error bars have no data line
            segs = [sg for sg in c.lines[2][0].get_segments() if len(sg) == 2]
            out.append((np.asarray(c.lines[0].get_ydata(), float), np.array([sg[0][1] for sg in segs], float),
                        np.array([sg[1][1] for sg in segs], float)))
    return out


@pytest.fixture(scope="module")
def printed_figures(tmp_path_factory):
    """Run every F1-F7 function once against the saved inputs, writing to a temp dir, and record each figure."""
    import matplotlib.image as mpimg
    import matplotlib.text
    import experiments.diffusion_analysis as sa
    data = sa.load_inputs(heavy=False)
    stats = json.loads((sa.OUT/"stats.json").read_text())
    stats_for_f6 = {"rhos": sorted(data["armA_summary"].rho.unique())}
    out = tmp_path_factory.mktemp("figures")
    records = {}
    real_save, real_out = sa._save, sa.OUT

    def spy(fig, name):
        fig.canvas.draw()
        texts = [t for t in fig.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
        smallest = min(texts, key=lambda t: t.get_fontsize())
        records[name.split("_")[0]] = {"width_in": fig.get_figwidth(), "min_font": smallest.get_fontsize(),
                                       "smallest_text": smallest.get_text(),
                                       "errorbars": [_errorbars(ax) for ax in fig.axes],
                                       "texts": [[t.get_text() for t in ax.texts] for ax in fig.axes],
                                       "titles": [ax.get_title() for ax in fig.axes],
                                       "ylabels": [ax.get_ylabel() for ax in fig.axes]}
        paths = real_save(fig, name)
        records[name.split("_")[0]]["png_width_in"] = mpimg.imread(out/f"{name}.png").shape[1]/300.
        records[name.split("_")[0]]["pdf"] = sa.pdf_font_sizes(out/f"{name}.pdf")
        return paths
    sa._save, sa.OUT = spy, out
    try:
        plt = sa._style()
        sa.figure_F1(data, plt)
        sa.figure_F2(data, plt)
        sa.figure_F3(stats, plt)
        sa.figure_F4(data, plt)
        sa.figure_F5(stats, data, plt)
        sa.figure_F6(stats, data, stats_for_f6, plt)
        sa.figure_F7(stats, data, plt)
    finally:
        sa._save, sa.OUT = real_save, real_out
    return records


@pytest.mark.parametrize("name", ["F1", "F2", "F3", "F4", "F5", "F6", "F7"])
def test_figure_is_saved_at_its_print_width_with_every_font_at_least_six_points(printed_figures, name):
    from experiments.diffusion_analysis import MIN_FONT_PT, PRINT_WIDTH_IN
    rec = printed_figures[name]
    assert rec["width_in"] == pytest.approx(PRINT_WIDTH_IN[name], abs=.01)
    assert rec["png_width_in"] == pytest.approx(PRINT_WIDTH_IN[name], abs=.01), "saved file must not be cropped"
    assert rec["min_font"] >= MIN_FONT_PT, f"{name}: {rec['smallest_text']!r} is {rec['min_font']} pt"


@pytest.mark.parametrize("name", ["F1", "F2", "F3", "F4", "F5", "F6", "F7"])
def test_saved_pdf_glyphs_are_at_least_six_points_at_print_size_including_mathtext_scripts(printed_figures, name):
    """Text.get_fontsize() is the base size; mathtext sub/superscripts are drawn smaller (0.7x by default)."""
    from experiments.diffusion_analysis import MIN_FONT_PT, PRINT_WIDTH_IN
    pdf = printed_figures[name]["pdf"]
    printed = min(pdf["sizes"])*PRINT_WIDTH_IN[name]/pdf["width_in"]
    assert pdf["width_in"] == pytest.approx(PRINT_WIDTH_IN[name], abs=.01)
    assert printed >= MIN_FONT_PT-1e-9, f"{name}: smallest glyph in the saved PDF prints at {printed:.2f} pt ({sorted(pdf['sizes'])})"


def test_pdf_font_sizes_reads_media_box_and_every_tf_size_from_a_saved_figure(tmp_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.diffusion_analysis import pdf_font_sizes
    fig = plt.figure(figsize=(2., 1.))
    fig.text(.1, .5, "abc", fontsize=7.)
    fig.text(.5, .5, "xyz", fontsize=9.)
    fig.savefig(tmp_path/"t.pdf")
    plt.close(fig)
    out = pdf_font_sizes(tmp_path/"t.pdf")
    assert out["width_in"] == pytest.approx(2., abs=1e-9)
    assert sorted(out["sizes"]) == [7., 9.]


@pytest.mark.skipif(not MAIN_TEX.exists(), reason="papers/ is private (gitignored) and absent from public clones")
def test_print_widths_match_the_includegraphics_widths_in_main_tex():
    from experiments.diffusion_analysis import PRINT_WIDTH_IN, MIN_FONT_PT
    assert MIN_FONT_PT == 6.
    fractions = _tex_width_fractions()
    assert set(fractions) >= {"F1", "F2", "F3", "F4", "F5", "F6", "F7"}, fractions
    for name, fraction in fractions.items():
        if name in PRINT_WIDTH_IN:
            assert PRINT_WIDTH_IN[name] == pytest.approx(fraction*LINEWIDTH_IN, abs=1e-9), name


# ---- F3 / F5 draw Student-t intervals (mean +- t*SEM over the 3 seeds), not the bootstrap range
def _stats():
    import experiments.diffusion_analysis as sa
    return json.loads((sa.OUT/"stats.json").read_text())


def _assert_bars(bars, entries):
    y, lo, hi = bars
    assert y == pytest.approx([e["mean"] for e in entries], rel=1e-12)
    assert lo == pytest.approx([e["low"] for e in entries], rel=1e-12)
    assert hi == pytest.approx([e["high"] for e in entries], rel=1e-12)


def test_t_S_t_intervals_are_stored_per_level_at_the_top_K():
    ti = _stats()["t_intervals"]["tS"]
    assert set(ti["armA"]) == {"0.0", "0.5", "0.8", "0.9"} and set(ti["armB"]) == {"O/V", "T/X", "E/R"}
    e = ti["armA"]["0.0"]
    assert e["n"] == 3 and e["low"] < e["mean"] < e["high"]
    assert e["half_width"] == pytest.approx(e["t_crit"]*e["sem"], rel=1e-12)


def test_F3_error_bars_are_the_stored_t_intervals_around_the_per_seed_mean(printed_figures):
    from experiments.diffusion_analysis import PAIR_ORDER, POLICIES
    st = _stats()
    ti, rec = st["t_intervals"], printed_figures["F3"]
    a0 = [ti["kstar"]["armA"][r] for r in ti["kstar"]["armA"]]
    _assert_bars(rec["errorbars"][0][0], a0)
    for j, policy in enumerate(POLICIES):
        _assert_bars(rec["errorbars"][1][j], [ti["kstar"]["armB"][policy][p] for p in PAIR_ORDER])
    for j, pol in enumerate(("pham_full", "provisional")):
        _assert_bars(rec["errorbars"][2][j], [ti["kstar"]["control"][pol][d] for d in ("0", "5", "10")])
    assert all("t$\\cdot$SEM" in yl or "SEM" in yl for yl in rec["ylabels"][:1]) and "95% CI" not in rec["ylabels"][0]
    beta = ti["slopes"]["BetaA"]
    text = rec["texts"][0][0]
    assert f"{beta['mean']:.3f}" in text and f"{beta['low']:.3f}" in text and f"{beta['high']:.3f}" in text


def test_F5_error_bars_and_slope_titles_are_the_stored_t_intervals(printed_figures):
    from experiments.diffusion_analysis import PAIR_ORDER
    st = _stats()
    ti, rec = st["t_intervals"], printed_figures["F5"]
    _assert_bars(rec["errorbars"][0][0], [ti["tS"]["armA"][r] for r in ti["tS"]["armA"]])
    _assert_bars(rec["errorbars"][1][-1], [ti["tS"]["armB"][p] for p in PAIR_ORDER])  # trained U-Net (last container)
    for title, key in ((rec["titles"][0], "tSSlopeA"), (rec["titles"][1], "tSSlopeBCos")):
        e = ti["slopes"][key]
        assert f"{e['mean']:.2f}" in title and f"{e['low']:.2f}" in title and f"{e['high']:.2f}" in title


# ---- H3 Delta t intervals: Student-t over the 3 seeds, centred on the mean of the per-seed mean differences
def _h3_models_frame():
    """Seed 0: diffs [1, 3]; seed 1: [2]; seed 2: [6, 10] -> per-seed means 2, 2, 8 (pooled model mean is 4.4)."""
    rows = [(0, 1., -1.), (0, 3., -3.), (1, 2., -2.), (2, 6., -6.), (2, 10., -10.)]
    return pd.DataFrame(rows, columns=["seed", "diff_t_S", "diff_t_C"])


def test_h3_seed_mean_t_intervals_are_t_intervals_of_the_per_seed_mean_differences():
    from experiments.diffusion_analysis import h3_seed_mean_intervals
    out = h3_seed_mean_intervals(_h3_models_frame())
    assert set(out) == {"diff_t_S", "diff_t_C"}
    e = out["diff_t_S"]
    # per-seed means 2, 2, 8: mean 4, SEM = sqrt(12)/sqrt(3) = 2, so 4 +- t_{0.975,2} * 2 (not the pooled 4.4)
    assert e["values"] == pytest.approx([2., 2., 8.], abs=1e-15) and e["n"] == 3 and e["df"] == 2
    assert e["mean"] == pytest.approx(4., abs=1e-15) and e["sem"] == pytest.approx(2., abs=1e-15)
    assert e["low"] == pytest.approx(4.-2.*T_CRIT_DF2, abs=T_TOL) and e["high"] == pytest.approx(4.+2.*T_CRIT_DF2, abs=T_TOL)
    assert out["diff_t_C"]["mean"] == pytest.approx(-4., abs=1e-15)
    assert out["diff_t_C"]["high"] == pytest.approx(-4.+2.*T_CRIT_DF2, abs=T_TOL)


def test_h3_seed_mean_intervals_are_censored_when_a_seed_has_no_qualifying_model():
    from experiments.diffusion_analysis import h3_seed_mean_intervals
    frame = _h3_models_frame()
    out = h3_seed_mean_intervals(frame[frame.seed != 1])
    assert out["diff_t_S"]["n"] == 2 and out["diff_t_S"]["values"] == pytest.approx([2., 8.], abs=1e-15)


def _macro_text(name: str) -> str:
    path = Path(__file__).resolve().parents[1]/"results"/"diffusion"/"analysis"/"numbers.tex"
    m = re.search(r"\\newcommand\{\\"+name+r"\}\{(.*)\}", path.read_text(encoding="utf-8"))
    assert m, f"macro {name} missing from numbers.tex"
    return m.group(1)


def test_h3_t_interval_macros_and_stats_come_from_the_saved_model_differences():
    from experiments.diffusion_analysis import Numbers, t_interval
    st = _stats()
    h3 = st["t_intervals"]["h3"]
    for tag, arm in (("A", "armA"), ("B", "armB")):
        models = pd.DataFrame(st["H3"][arm]["models"])
        for quantity, label in (("diff_t_S", "TS"), ("diff_t_C", "TC")):
            # independent recomputation: mean difference per seed, then mean +- t * SEM over the seeds
            per_seed = [float(models.loc[models.seed == s, quantity].mean()) for s in sorted(models.seed.unique())]
            e = h3[arm][quantity]
            # stats.json stores the model rows through DataFrame.to_json (10 decimals), hence 1e-9 here, not 1e-15
            assert e["n"] == 3 and e["values"] == pytest.approx(per_seed, abs=1e-9)
            ref = t_interval(per_seed)
            assert e["low"] == pytest.approx(ref["low"], abs=1e-9) and e["high"] == pytest.approx(ref["high"], abs=1e-9)
            fmt = Numbers.fmt
            assert _macro_text(f"HThreeDiff{label}TCI{tag}") == f"\\ensuremath{{[{fmt(e['low'], 3)}, {fmt(e['high'], 3)}]}}"
            mean_text = fmt(e["mean"], 3)
            assert _macro_text(f"HThreeDiff{label}TMean{tag}") == (f"\\ensuremath{{{mean_text}}}" if mean_text.startswith("-") else mean_text)
            # the old pooled macros are untouched: the pooled mean is over models, the new centre over seeds
            assert st["H3"][arm]["pooled"][quantity+"_mean"] == pytest.approx(float(models[quantity].mean()), abs=1e-9)
