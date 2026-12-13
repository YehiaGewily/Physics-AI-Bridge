# Arm B laptop probe: decision (2026-12-01)

Run: `configs/armB_probe.yaml` (E/R, seed 0, K = 256, 1024, 4096, 10 000 steps, approved pilot recipe),
code at commit 33f4930, laptop RTX 3060. Every number below is copied from
`E_R/seed0_K{256,1024,4096}/metrics.json` in this folder.

## Preregistered rule (set before the run)

- M(256) > 0.5 and M(4096) < 0.5: keep steps = 10 000 and K = [64, 256, 512, 1024, 4096].
- M(4096) >= 0.5: fewer steps or a larger top K (at most 4800), then probe again.
- M(256) < 0.5: check K = 64; maybe add K = 128.

M is `pham_full_memorized_fraction`.

## Result

| K | M (Pham) | S | G | M (rms01, 2.8 L2) |
|---|---|---|---|---|
| 256 | 0.8295 | 0.0220 | 0.1485 | 0.918 |
| 1024 | 0.0 | 0.0 | 1.0 | 0.039 |
| 4096 | 0.0 | 0.0 | 1.0 | 0.0 |

**Decision: both conditions hold, so `configs/armB.yaml` stays as written (10 000 steps, same K list).**
The grid runs on Kaggle T4 GPUs; these laptop runs stay a separate diagnostic and are not merged into the grid.

## Other checks (same files)

- The samples_grid.png pictures show clean E and R letters at all three K.
- Within-class variance, generated vs training (`variance`): K=256 0.2663 vs 0.2973; K=1024 0.2555 vs 0.2950;
  K=4096 0.2878 vs 0.3018 (population 0.3021). This is far milder than Arm A's under-dispersion.
- t_S_classifier (bootstrap 95% CI): K=256 1.3516 [1.2631, 1.4892]; K=1024 1.2464 [1.1046, 1.3806];
  K=4096 1.5057 [1.1588, 1.6106]. Predicted: t_S_predicted_signal 1.5008, t_S_predicted_spectrum 1.6835.
- t_C_distance: K=256 0.5649; K=1024 0.3565; K=4096 0.2805 (falls as K grows).
- Time per run (training_seconds + evaluation_seconds): 1617 s, 1478 s, 2027 s. Disk: 34 MB per run.

## Open doubts

1. For this pair and seed, K* lies between 256 and 1024. The grid has only K = 512 inside that bracket.
2. At K = 1024, t_S (CI 1.10-1.38) sits below t_S_predicted_signal (1.50). This is one seed. Check it in
   Prompt 4.10 across 3 seeds before saying anything about H2.
3. In the generalized regime, t_C depends strongly on the collapse threshold (`collapse_sensitivity` at K=1024:
   0.052 / 0.137 / 0.356; at K=4096: 0.013 / 0.067 / 0.281).
4. Laptop training ran at 86-130 s per 1000 steps, against 72 s in the pilot on the same GPU (probably heat).
