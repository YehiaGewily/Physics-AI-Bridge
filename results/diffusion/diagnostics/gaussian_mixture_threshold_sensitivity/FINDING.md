# Arm A: no spurious band (recorded finding)

Decision 2026-11-16 (Yehia): report the absence of a spurious band in Arm A as a result.
The thresholds stay at the preregistered δ_m = δ_s = 0.1 RMS. The Gate 2 fallback
(power-law covariance, `05_step4_main_study.md`, "Gate 2 fallback") is **not** applied.
Every number below is read from a file written by
`experiments/step4_armA_threshold_sensitivity.py --seed 0 --controls`, or by the Step 4 drivers.
Each one names its file.

## What was found

1. **No band at the preregistered thresholds.** The band is the set of K where the seed-mean
   spurious fraction is above 0.1. The peak seed-mean spurious fraction (full pool, K_spur = 1024)
   is 0.0552 ± 0.0085 at ρ = 0, 0.0480 ± 0.0045 at ρ = 0.5, 0.0472 ± 0.0092 at ρ = 0.8 and
   0.0412 ± 0.0051 at ρ = 0.9 (mean ± SEM over 3 seeds; `band_summary.csv`, `report.json`
   → `headline_full_pool`). The largest single-seed value at ρ = 0 is 0.072 (seed 2, K = 1024;
   `label_grid.csv`).
2. **Gate 2 bookkeeping.** Prompt 4.6 criterion (2) asks for an interior peak at least twice the
   value at K = 16 and K = 2048. That holds, because both end values are 0 (`label_grid.csv`, ρ = 0).
   The Gate 2 row in `00_README.md` and the fallback trigger, though, ask for a *band* (> 0.1).
   That never happens. `results/step4/gate2/gate2_report.json` has no band check.
3. **δ_m = 0.1 is justified by the data.** The nearest-training distance histogram has a valley
   there (`distance_histograms.png`, `distance_histograms.csv`). Varying δ_m moves K\* (about 404
   at 0.05 and 1069 at 0.25, ρ = 0). K\* stays flat across ρ at every δ_m (`band_summary.csv`,
   column `K_star_seed_mean_curve`).
4. **δ_s has no natural value, and any band depends on the threshold pair.** The
   nearest-generated distance histogram has no valley. At δ_m = 0.1 a band appears from
   δ_s = 0.15. Its peak is 0.1845 / 0.1717 / 0.1740 / 0.1610 at K = 1024 for
   ρ = 0 / 0.5 / 0.8 / 0.9. At δ_m = 0.05, which is below the histogram valley, δ_s = 0.1 already
   gives a band: the peak is 0.127–0.146 at K = 512, and the band covers K = 512–1024. Every sample
   it adds over the preregistered pair has its nearest training point 0.05–0.1 RMS away, so the
   preregistered rule calls it memorized (`band_summary.csv`). From δ_s = 0.30 on, the fraction rises up to K = 2048
   (0.8558–0.8662 at 0.30 and 0.9855–0.9912 at 0.35). The null rate for fresh true samples stays 0
   throughout (`band_summary.csv`, column `null_spurious_rate_max_over_K`). So a larger δ_s
   mostly counts the under-dispersion in item 5. The δ_s = 0.15–0.2 band is reported only as
   sensitivity, not used for H3. A contraction-matched null was not run, so that band cannot be
   told apart from a uniform shrinking of the samples.
5. **"Generalized" samples are novel but under-dispersed.** At K = 2048 the within-class variance
   per coordinate is 0.0998 / 0.0986 / 0.0977 / 0.0986 (ρ = 0 / 0.5 / 0.8 / 0.9). The training sets
   give about 0.249, and the exact value is 0.25. Generalized-labelled samples sit at 0.079–0.105
   for K = 256–2048 at every ρ (`variance_summary.csv`). No generated sample at K ≥ 1024 falls
   below the true 1% log-density level, where 1% would be expected (`variance_summary.csv`).
   The controls in `controls.csv` (seed 0, 20,000 steps each) rule out the sampler and pipeline:
   the exact score gives 0.2487, a 200,000-draw pool model 0.2485, K = 5000 gives 0.1780 and
   K = 2048 gives 0.0990. The K = 2048 replay is bit-identical to the saved samples.
6. **Reproduction.** All 96 runs were relabelled at the stored thresholds and reproduce their
   saved labels and distances exactly (`report.json` → `all_runs_reproduced_exactly`,
   `run_checks.csv`). K\* matches `results/step4/armA/transitions.csv` exactly for every ρ
   (`report.json` → `K_star_reproduced`).

## Consequences for later prompts

- **H3 in Arm A becomes memorized vs generalized within the same model.** Both labels have
  ≥ 30 of 200 base trajectories at K = 256, 512 and 1024, for every ρ and every seed (36 models).
  Source: `per_regime.*.n_base` in each run's `metrics.json` (paths in
  `results/step4/armA/run_manifest.json`). No model has any spurious-labelled per-regime entry.
- **Prompt 4.10.** The spurious-band parts of H1 (K_spur, band width) and H3, and the shading in
  F6, report "no band" for Arm A instead of using a retuned threshold. Wherever "generalized"
  appears it must say what item 5 shows: novel, but with about 40% of the true within-class
  variance at K = 2048.
- **Arm B (Prompt 4.9)** runs with its preregistered labels and is not tuned to make a band appear.
  Check it for the same under-dispersion before reading its "generalized" fraction as
  population-like.
