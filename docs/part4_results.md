# Part 4: full results and number provenance

Every number below is copied from a file written by code. `numbers.tex` = `results/diffusion/analysis/numbers.tex` (written by `experiments/diffusion_analysis.py --seed 0`); `numbers_bridge.tex` = `results/diffusion/analysis/numbers_bridge.tex` (`experiments/hopfield_diffusion_bridge.py --seed 0`); `numbers_teaching.tex` = `results/teaching/numbers_teaching.tex` (`experiments/teaching_denseam.py --seed 0`). The Source column gives the LaTeX macro that holds each value; `results/diffusion/analysis/stats.json` holds the same values with their input files under `sources`.

Intervals are 95% Student-t intervals over 3 seeds (mean ± t(0.975, 2) × SEM); "±" in per-configuration values is mean ± SEM over 3 seeds. Three seeds give wide intervals.

## What was run

| Item | Value | Source (`numbers.tex`) |
|------|-------|--------|
| Mixtures: MLPs on 2-class isotropic Gaussian mixtures, d = 50, rotated means | 96 models | `\NRunsArmA` |
| Letters: U-Nets on 3 EMNIST letter pairs (O/V, T/X, E/R) | 45 models | `\NRunsArmB` |
| Shared-subspace control: matched MLPs, 3 seeds | 63 models | `\SSNRuns`, `\SSNSeeds` |
| Total trained diffusion models | 204 = 96 + 45 + 63 | sum of the three macros above; no macro stores the total |
| Speciation check (exact scores, no training): checks passed | 104 of 104 | `\GateOneNPass`, `\GateOneNRequired` |
| Speciation check: largest curve error / largest crossing error | 0.0143 (tolerance 0.03) / 0.0102 (tolerance 0.05) | `\GateOneMaxCurveErr`, `\GateOneCurveTol`, `\GateOneMaxCrossErr`, `\GateOneCrossTol` |
| Speciation check: regression slope of simulated collapse time against Eq. 10 (distance / nearest-atom labels) | 1.259 / 1.249 | `\EqTenSlopeDist`, `\EqTenSlopeNN` |
| Baseline check, Mixtures at rho = 0: memorized fraction at K = 2; generalized fraction at K = 2048 | 100.0% at K = 2; 99.88 ± 0.07% at K = 2048 | `\GateTwoMemKMin`, `\GateTwoKMin`, `\GateTwoGenKMax`, `\GateTwoKMax` |

The speciation check slopes are not 1: the simulated collapse times follow the K-dependence of Eq. 10 of Biroli et al., not its absolute scale. The check reports are in `results/diffusion/speciation_check/` and `results/diffusion/baseline_check/`.

## Results

| Question | Result | Source |
|----------|--------|--------|
| Mixtures: does K* move with class correlation rho? | Nearly flat. Pooled K* = 552.8, 560.3, 572.8, 564.3 at rho = 0, 0.5, 0.8, 0.9; pooled spread 3.6%. Slope beta = d ln K* / d rho = 0.034, interval [-0.010, 0.077], which includes zero. | `numbers.tex`: `\KstarPooledAZero`, `\KstarPooledAZeroPointFive`, `\KstarPooledAZeroPointEight`, `\KstarPooledAZeroPointNine`, `\MaxRelChangeKstarA`, `\BetaTMeanA`, `\BetaTCIA` |
| Shared-subspace control: K* as axes are shared (union rank 20, 15, 10) | K* rises. Pham criterion: 947.4, 1134.9, 1332.4 (+40.6%); d1/d2 < 1/3 criterion: 421.1, 489.6, 578.2 (+37.3%). Active variance kept: 85.4 to 87.5%. | `numbers.tex`: `\SSUnionRankZero`, `\SSUnionRankFive`, `\SSUnionRankOneZero`, `\SSKstarPooledPhamZero`, `\SSKstarPooledPhamFive`, `\SSKstarPooledPhamOneZero`, `\SSRelIncPhamPct`, `\SSKstarPooledProvZero`, `\SSKstarPooledProvFive`, `\SSKstarPooledProvOneZero`, `\SSRelIncProvPct`, `\SSActiveVarRatioMinPct`, `\SSActiveVarRatioMaxPct` |
| Letters, per-pair calibrated Pham radii: K* for O/V, T/X, E/R and slope against centred cosine | K* = 382.9, 419.9, 373.4. No monotone trend: beta = -0.023, interval [-0.105, 0.060], which includes zero (T/X is the outlier). | `numbers.tex`: `\KstarPooledBPhamOV`, `\KstarPooledBPhamTX`, `\KstarPooledBPhamER`, `\BetaTMeanBPhamCos`, `\BetaTCIBPhamCos` |
| Letters, fixed radius 0.1 RMS (2.80 L2) | K* falls with correlation: 682.4, 615.7, 530.9; beta = -0.520, interval [-0.675, -0.364]. | `numbers.tex`: `\KstarPooledBRmsOV`, `\KstarPooledBRmsTX`, `\KstarPooledBRmsER`, `\TauMRmsA`, `\RmsThresholdLtwo`, `\BetaTMeanBRmsCos`, `\BetaTCIBRmsCos` |
| Letters, scale-free d1/d2 < 1/3 criterion | K* falls: 672.6, 621.0, 558.3; beta = -0.386, interval [-0.484, -0.287]. | `numbers.tex`: `\KstarPooledBProvOV`, `\KstarPooledBProvTX`, `\KstarPooledBProvER`, `\BetaTMeanBProvCos`, `\BetaTCIBProvCos` |
| Letters, sweep over fixed radii | Of 13 radii tested, the 11 in [0.75, 6.0] L2 all give K* falling with correlation (O/V > T/X > E/R); the two below 0.75 L2 do not. | `numbers.tex`: `\ArmBFixedTauNMono`, `\ArmBFixedTauNGrid`, `\ArmBFixedTauMonoMin`, `\ArmBFixedTauMonoMax`, `\ArmBFixedTauNonMonoMax` |
| Spurious band (generated samples that are neither copies nor generalized) | Mixtures and Letters: no band above 10%. The shared-subspace control does form one: Pham peak 21.0 to 31.6%, against a 1.5% rate for independent ground-truth draws. | `numbers.tex`: `\BandA`, `\BandB`, `\SSSpurPeakPctOneZero`, `\SSSpurPeakPctZero`, `\SSNullSpuriousPct` |
| Speciation time against correlation | t_S decreases (speciation happens later in generation) in both Mixtures and Letters. Mixtures slope at K = 2048: -0.715, interval [-1.062, -0.367]. Letters slope at K = 4096: -0.875, interval [-1.117, -0.634]. | `numbers.tex`: `\tSSlopeTMeanA`, `\tSSlopeTCIA`, `\KtopA`, `\tSSlopeTMeanBCos`, `\tSSlopeTCIBCos`, `\KtopB` |
| Inside one model: do generalized trajectories collapse later than memorized ones? | Yes in 46 of 46 qualifying models at the preregistered clone-distance threshold epsilon, and in 45 of 45 with finite t_C at epsilon/2 (1 undefined). At epsilon/4 all 10 Letters models still show it, but t_C is undefined in all 36 Mixtures models. | `numbers.tex`: `\HThreeNegTCTotal`, `\HThreeModelsTotal`, `\HThreeNegTCEpsZeroPointFiveTotal`, `\HThreeNTCEpsZeroPointFiveTotal`, `\HThreeNanTCEpsZeroPointFiveTotal`, `\HThreeNegTCEpsZeroPointTwoFiveB`, `\HThreeNanTCEpsZeroPointTwoFiveA` |

## Caveats, with sources

- **Pooled dimension is a hypothesis, not a finding.** The EMNIST pooled participation ratio grows from O/V to T/X to E/R (12.2, 19.1, 25.2; `numbers.tex`: `\EmnistPooledPROV`, `\EmnistPooledPRTX`, `\EmnistPooledPRER`), but class overlap, per-letter complexity and the fixed-radius scale change together, so the data cannot separate them. In the shared-subspace control, union rank and class overlap also change together.
- **Mixtures samples are under-dispersed.** Within-class variance of generated samples at K = 2048 is 39.1 to 39.9% of the true value (`\VarRatioMinA`, `\VarRatioMaxA`, `\KtopA`); the sampler is not the cause (exact score gives 0.2487 against 0.25: `\VarCtlExact`, `\SigmaSqA`), and the cause is untested.
- **E/R is undertrained at 10,000 steps.** A 60,000-step pilot (seed 0, K = 256) raises the memorized fraction from 85.1% to 100.0% (Pham criterion; `\PilotGridMemPctPham`, `\PilotMemPctPham`, `\PilotSteps`, `\PilotK`, `\StepsB`). How much this explains the falling Letters K* is not known.
- Letters has three pairs; its within-model comparison rests mainly on K = 512.

## Dense associative memory experiment

`experiments/teaching_denseam.py` stores up to 26 uppercase EMNIST letter prototypes (N = 100 spins, 10 spin flips, 5 seeds) in dense associative memories with energy -sum (xi . x)^n. P* is the largest number of stored patterns with mean retrieval of at least 0.90. For letters, P* = 2, 2, 3 at n = 2, 3, 4; for random patterns, P* = 11, 26, 26 (26 is the largest set tested). Source: `numbers_teaching.tex`: `\DamPstarTwo`, `\DamPstarThree`, `\DamPstarFour`, `\DamRandPstarTwo`, `\DamRandPstarThree`, `\DamRandPstarFour`, `\DamN`, `\DamNumFlips`, `\DamNumSeeds`, `\DamThreshold`, `\DamNumLetters`. Capacity depends on the overlap structure of the pattern set, not only on n; this is a known result, shown here for teaching.

`experiments/teaching_numbers.py --seed 0` writes the Part 1-3 numbers used in teaching material to `results/teaching/numbers_phases.tex`, with the source file and key beside each value.
