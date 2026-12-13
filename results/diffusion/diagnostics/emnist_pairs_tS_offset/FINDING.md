# Arm B: why is measured t_S below 0.5 ln(lambda_sep)? (2026-12-04)

Script: `experiments/step4_armB_tS_offset.py --seed 0`. Tests: `tests/test_tS_offset.py` (7 exact-result tests).
Numbers below come from `per_run.csv` and `summary.json` in this folder. Those files were built from the 45
`results/step4/armB/grid/*/*/metrics.json` files, plus each run's training subset, rebuilt and checked against its
`data_sha256`.

## Short answer

The two numbers measure different things. `t_S_predicted_signal` = 0.5 ln(lambda_sep) is Biroli's scaling
estimate. `t_S_classifier` is the time where clone agreement falls to 0.775. For two Gaussians with
half-separation m and within-class spread sigma along the separation, the exact latent 0.775 crossing is
0.5 ln(m^2/u^2 + 1 - sigma^2), with u = 0.99937. That is below 0.5 ln(m^2 + sigma^2) whenever sigma^2 > 1/2.

In EMNIST (pixels in [-1, 1]), sigma_sep is 3.04 for O/V, 2.57 for T/X and 2.76 for E/R (pool values), so
sigma_sep^2 is about 7-9. The level-matched prediction therefore lies about 0.2 below 0.5 ln(lambda_sep).

Arm A used sigma = 0.5 (sigma^2 = 0.25 < 1/2), and there Gate 1 recorded **positive** offsets of the exact
crossings from 0.5 ln Lambda (`results/step4/gate1/gate1_PartA.csv`). Both arms follow the same formula.

## Numbers (measured t_S_classifier minus each prediction, 45 runs, mean ± SEM)

| Prediction (0.775 level unless noted) | Gap | Runs above | Prediction inside the run's 95% CI |
|---|---|---|---|
| 0.5 ln(lambda_sep) (current `t_S_predicted_signal`) | -0.194 ± 0.013 | 0/45 | 15/45 |
| Gaussian 1D sign, pool | +0.058 ± 0.018 | 28/45 | 36/45 |
| Gaussian 1D sign, run's own subset | +0.044 ± 0.015 | 30/45 | 39/45 |
| Gaussian full-covariance latent, run's own subset | +0.070 ± 0.019 | 31/45 | 33/45 |

By pair, against the pool 1D sign prediction:

| Pair | Gap |
|---|---|
| O/V | -0.040 ± 0.019 |
| T/X | +0.051 ± 0.018 |
| E/R | +0.162 ± 0.028 |

The pool predictions per pair were:

| Pair | 0.5 ln lambda_sep | 1D latent | 1D sign | Full latent |
|---|---|---|---|---|
| O/V | 1.977 | 1.775 | 1.787 | 1.782 |
| T/X | 1.742 | 1.507 | 1.530 | 1.523 |
| E/R | 1.501 | 0.885 | 1.146 | 1.021 |

## What this settles and what it does not

- **Settled:** the uniform negative gap is not a bug in the cloning or classifier pipeline. It is the expected
  finite-separation offset of the 0.775 crossing from 0.5 ln(lambda_sep). For O/V and T/X the measured t_S
  agrees with the level-matched Gaussian prediction to within about 0.05.
- **Not settled: E/R sits 0.16 ± 0.03 above the 1D Gaussian sign prediction.** E/R is the pair where the
  separation direction is not the top principal direction (`u1_dot_dir` = 0.53 in configs/armB_pairs.yaml) and
  m/sigma is smallest (3.53/2.76). There the hard-sign and latent observables differ a lot: 1.146 vs 0.885 for
  the 1D model. A full-covariance **sign** prediction was not computed (only latent). See the EmpiricalScore
  section below: the Gaussian model is the wrong reference for E/R, and the residual is now explained in
  direction, though not in size (the U-Net gap to the empirical score is open).
- **For H2 (Prompt 4.10):** 0.5 ln Lambda is a scaling estimate, with offsets around 0.2. Compare measured t_S
  with level-matched references, record the offsets (the plan already asks for "finite-separation offsets from
  0.5 ln Lambda without a constancy requirement"), and do not read the raw gap as a failure of the theory.

## EmpiricalScore reference: why E/R sits above the Gaussian sign crossing (added 2026-12-04)

Function `empirical_score_crossings` in the same script; test
`test_empirical_score_two_atoms_crosses_at_the_exact_zero_variance_latent_time` (two atoms at +-2e: crossing
within 0.05 of 0.5 ln(b^2/u^2 + 1) at both levels). Numbers below are from `summary.json -> empirical_score` and
`empirical_score_curves.csv` in this folder.

Protocol: the exact score of the K = 4096 seed-0 training subset (`EmpiricalScore`, the score of 4096 atoms; the
subset is rebuilt and checked against `data_sha256` of `armB/grid/<pair>/seed0_K4096`), the Arm B cloning
protocol (n_base = 400, grid_N = 500, seed 0), and labels from the same frozen `PairClassifier` (sha256 checked)
that labelled the U-Net runs. t_S is the 0.775 crossing, CI from 1000 trajectory bootstraps.

| Pair | Gaussian 1D overlap Phi(-m/sigma) at t=0 | Classifier accuracy on the subset at t=0 | Gaussian 1D sign (pool) | EmpiricalScore t_S [95% CI] | U-Net K=4096 t_S (3 seeds, mean ± SEM) | U-Net minus empirical |
|---|---|---|---|---|---|---|
| O/V | 0.0154 | 0.9985 | 1.787 | 1.793 [1.715, 1.915] | 1.753 ± 0.015 | -0.040 |
| T/X | 0.0239 | 0.9998 | 1.530 | 1.688 [1.620, 1.786] | 1.580 ± 0.019 | -0.108 |
| E/R | 0.1004 | 0.9976 | 1.146 | 1.529 [1.444, 1.608] | 1.327 ± 0.039 | -0.202 |

What this says:

- **The Gaussian model misdescribes E/R near t = 0.** A Gaussian with E/R's m/sigma_sep = 1.28 (subset value)
  puts 10.0% of each class across the boundary at t = 0. The real E/R images are 99.76% separable by the frozen
  classifier. E and R live on a bounded stroke manifold (pixels in [-1, 1], strokes in fixed places), with no
  tails reaching the other class. Unbounded Gaussian tails make the class decision ambiguous earlier in the
  backward process, so the Gaussian sign crossing (1.146) is too early. O/V and T/X overlap little even in the
  Gaussian model (1.5% and 2.4%), which is why the Gaussian prediction worked for them and failed only for E/R.
- **The exact K = 4096 empirical score crosses at O/V 1.79, T/X 1.69, E/R 1.53.** For E/R this is 0.38 above
  the Gaussian sign crossing and above the measured U-Net value. For O/V it equals the Gaussian prediction
  (1.793 vs 1.787).
- **The 10k-step U-Nets sit below the empirical score in every pair and keep its ordering**
  (O/V > T/X > E/R: 1.753 > 1.580 > 1.327 against 1.793 > 1.688 > 1.529). The gap is not small for E/R:
  -0.20, with the U-Net mean outside the empirical CI for T/X and E/R (inside for O/V). The gap grows as m/sigma
  falls (-0.04, -0.11, -0.20).

Limits, stated plainly:

- The empirical score is the memorizing limit of a model trained on these 4096 images, not the population
  score. Its collapse time `t_C_same_nn` is 1.00 / 1.10 / 1.21 (O/V / T/X / E/R), below each t_S, so the
  crossing is measured before atom collapse. It is still one subset (seed 0) and one sampling seed; the CI covers
  trajectory resampling only, not subset or training variation.
- **Open:** why the U-Nets fall below the empirical score, and why by more for less separable pairs. Under-
  training (10k steps) or the U-Net smoothing the class boundary are candidates; neither was tested. Per project
  rule 5 this is reported, not explained away.
- The full-covariance Gaussian **sign** crossing is still not computed.
- For H2: `results/step4/analysis/stats.json` keeps four references apart. They are `t_S_predicted_cov`,
  `t_S_predicted_signal`, the Gaussian level-matched crossings, and these EmpiricalScore crossings.

