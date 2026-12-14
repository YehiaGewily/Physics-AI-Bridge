# Physics-AI Bridge

A four-part study of one idea: the energy landscapes of statistical physics also describe how neural networks store and recall memories. Parts 1-3 rebuild that link from the 2D Ising model to Hopfield networks and restricted Boltzmann machines, each checked against exact results. Part 4 trains 204 diffusion models to test how the correlation between data classes moves the point where a model stops copying its training data, and when a sample commits to a class.

Every number in this README is written by code into a results file, and the file is named next to the number.

## At a glance

| Part | Question | Headline result | Source |
|------|----------|-----------------|--------|
| 1. [2D Ising model](#part-1-2d-ising-model) | Does a Metropolis simulation recover the exact critical point? | Tc = 2.2710 ± 0.0027 (Onsager: 2.2692); γ/ν = 1.740 ± 0.011 (exact: 1.75) | `results/ising/fss_replicas/fss_errors.json` |
| 2. [Hopfield networks](#part-2-hopfield-networks) | Does Ising-style energy descent work as associative memory? | 100% strict recall at 25% corruption (single pattern); stored vs inverted attractors 206 vs 201, as Z₂ symmetry predicts | `results/hopfield/exp1_results.csv`, `results/hopfield/exp2b_summary.txt` |
| 3. [RBMs](#part-3-restricted-boltzmann-machines) | Do Gibbs sampling and free energies match exact enumeration? | All 13 exact-enumeration tests pass | `results/rbm/exact_tests/rbm_pytest.txt` |
| 4. [Diffusion models](#part-4-class-correlation-in-diffusion-models) | Does class correlation shift memorization and speciation? | Mixed: K* is nearly flat for Gaussian mixtures, rises in a shared-subspace control, falls for EMNIST pairs only under some criteria; speciation happens later as classes become more correlated | `results/diffusion/analysis/numbers.tex` |

Parts 5 (neural network Gaussian processes) and 6 (the link to quantum field theory) are not started.

## Part 1: 2D Ising model

Metropolis Monte Carlo of the 2D Ising model (J = 1, k_B = 1) with finite-size scaling, compared with Onsager's exact solution.

| Metric | Measured | Exact | Source |
|--------|----------|-------|--------|
| Critical temperature Tc | 2.2710 ± 0.0027 | 2.2692 | `results/ising/fss_replicas/fss_errors.json` |
| Exponent ratio γ/ν | 1.740 ± 0.011 | 1.75 | `results/ising/fss_replicas/fss_errors.json` |
| Autocorrelation time τ_exp at T = 2.269 vs T = 1.0 | 84.9 vs 0.54 sweeps | — | `results/equilibration_stats.csv` |

Tc and γ/ν come from L = 16-96 with 8 replicas per L (seed 42; errors from 1,000 bootstrap resamples). The original report and the figures below come from an earlier run with L = 16-64 and no error bars, which gave Tc = 2.2677 and γ/ν = 1.672 (`results/critical_exponents.csv`).

- **Report:** [`docs/part1_ising/ising_report.pdf`](docs/part1_ising/ising_report.pdf)
- **Interactive dashboard:** adjust temperature, coupling and field in real time (see [Reproduce](#reproduce)).

![Thermodynamic transition overview](results/ising/Fig1_Transition_Overview.png)

<details>
<summary><b>More Part 1 figures: lattice evolution, hysteresis, finite-size scaling, critical slowing down</b></summary>

![Lattice evolution animation](results/animations/ising_evolution.gif)

![Lattice snapshots across temperature](results/ising/lattice_evolution.png)

![Specific heat and susceptibility near Tc](results/ising/Fig2_Critical_Detail.png)

![Hysteresis loops](results/ising/hysteresis_loops.png)

![Peak susceptibility scaling](results/ising/Fig_FSS_Peak_Scaling.png)

![Tc extrapolation](results/ising/Fig_FSS_Tc_Scaling.png)

![Susceptibility scaling collapse](results/ising/Fig_FSS_Chi_Collapse.png)
![Magnetization scaling collapse](results/ising/Fig_FSS_M_Collapse.png)

![Spatial correlation decay](results/ising/Fig_C_r_Decay.png)

![Equilibration curves](results/ising/Fig_Equilibration_Curves.png)

![Autocorrelation and relaxation times](results/ising/Fig_Autocorrelation_Functions.png)

</details>

## Part 2: Hopfield networks

A Hopfield network (N = 100 spins) stores five 10 × 10 letter patterns (N, O, V, E, R) and recalls them by the same energy descent as the Ising model.

| Metric | Value |
|--------|-------|
| Strict recall at 25% corruption (single pattern) | 100% (50/50 trials) |
| Strict / inversion-tolerant recall at 50% corruption | 50.0% ± 7.1% / 100% |
| Mean convergence sweeps at 25% corruption | 4.1 |
| Capacity: perfect recall | up to P = 3 |
| Capacity: first drop (E-R correlation) | 67.2% ± 2.3% at P = 5 |
| Capacity: accuracy below 50% | between P = 10 and P = 12 |
| Stored vs inverted attractors (500 trials) | 206 vs 201 |
| Energy gap, spurious vs stored | 10.39 |

Sources: `results/hopfield/exp1_results.csv` (recall), `results/hopfield/exp2_results.csv` (capacity), `results/hopfield/exp2b_summary.txt` (attractors, energy gap). The theoretical capacity 0.138N = 13.8 patterns is the Amit-Gutfreund-Sompolinsky result.

An earlier version stopped recall before full convergence and under-reported recall (68% instead of 100%). All numbers and figures here come from the corrected code.

- **Report:** [`docs/part2_hopfield/hopfield_report.pdf`](docs/part2_hopfield/hopfield_report.pdf), with its LaTeX source, figures and data in [`docs/part2_hopfield/`](docs/part2_hopfield/)

![Ising-Hopfield isomorphism](results/hopfield/comparison_ising_hopfield.png)

<details>
<summary><b>More Part 2 figures: recall animation, patterns, energy landscape, capacity, spurious states</b></summary>

![Recall animation](results/hopfield/recall_animation.gif)

![Stored letter patterns](results/hopfield/letter_patterns_verified.png)

![PCA energy landscape](results/hopfield/exp3_energy_landscape.png)
![Recall trajectories](results/hopfield/exp3_recall_trajectories.png)

![Recall vs corruption](results/hopfield/exp1_single_pattern_results.png)

![Storage capacity](results/hopfield/exp2_capacity_results.png)

![Spurious attractors](results/hopfield/exp2b_spurious_states.png)

</details>

## Part 3: Restricted Boltzmann machines

Adding hidden units turns the Hopfield network into a restricted Boltzmann machine. On models small enough to enumerate every state, the Gibbs sampler's distribution and the free energy agree with exact enumeration, and Gaussian hidden units reproduce the Hopfield energy up to the predicted offset. All 13 exact-enumeration tests pass (`results/rbm/exact_tests/rbm_pytest.txt`).

- **Report:** [`docs/part3_rbm/rbm_report.pdf`](docs/part3_rbm/rbm_report.pdf)
- **Training runs:** `results/rbm/runs.csv`, `results/rbm/summary.csv`

## Part 4: Class correlation in diffusion models

A diffusion model trained on few examples reproduces its training set; trained on many, it generates new samples. Two transitions are measured:

- **K\*** is the training-set size at which most generated samples stop being copies of training points.
- **t_S** (speciation time) is the point in the reverse process at which a sample commits to a class. A smaller t_S means a later commitment.

Three experiments vary how similar the two classes are:

- **Mixtures:** 96 MLPs on two-class Gaussian mixtures in 50 dimensions, with class-mean cosine rho = 0, 0.5, 0.8, 0.9.
- **Shared-subspace control:** 63 MLPs where the two classes share 0, 5 or 10 of their active axes.
- **Letters:** 45 U-Nets on three EMNIST letter pairs (O/V, T/X, E/R), from least to most correlated.

All models use the Ornstein-Uhlenbeck forward process dx = -x dt + sqrt(2) dW, 3 seeds per setting, 95% Student-t intervals.

### Results

| Question | Result |
|----------|--------|
| Mixtures: does K* move with rho? | Nearly flat: pooled K* = 552.8, 560.3, 572.8, 564.3 (spread 3.6%); slope interval [-0.010, 0.077] includes zero. |
| Shared-subspace control | K* rises as axes are shared: 947.4, 1134.9, 1332.4 (+40.6%, Pham criterion). |
| Letters | Depends on the memorization criterion. With per-pair calibrated radii, no trend (slope interval [-0.105, 0.060]). With a fixed radius or the scale-free d1/d2 < 1/3 criterion, K* falls from O/V to E/R (672.6, 621.0, 558.3 for d1/d2). |
| Speciation time | More correlated classes commit later in both Mixtures and Letters (slope intervals [-1.062, -0.367] and [-1.117, -0.634]). |
| Inside one model | At the preregistered clone-distance threshold epsilon (ε), generalized trajectories collapse later than memorized ones in 46 of 46 qualifying models. |

Source for every value: `results/diffusion/analysis/numbers.tex`. The full tables, with the macro behind each number, are in [`docs/part4_results.md`](docs/part4_results.md).

**What these results do not show.** In the Letters experiment, class overlap, per-letter complexity and the scale of the fixed radius change together, so the falling K* cannot be assigned to any one of them. E/R is also undertrained at 10,000 steps: a 60,000-step pilot raises its memorized fraction from 85.1% to 100.0%. Mixtures samples are under-dispersed (39.1-39.9% of the true within-class variance) for a reason that is untested. Details and sources are in [`docs/part4_results.md`](docs/part4_results.md#caveats-with-sources).

![K* against class correlation](results/diffusion/analysis/F3_Kstar_vs_correlation.png)

*K\* against class correlation, mean ± t-interval over 3 seeds. Left: Mixtures. Right: Letters under three memorization criteria.*

![Speciation time against class correlation](results/diffusion/analysis/F5_tS_vs_correlation.png)

*Speciation time against class correlation for trained models and exact references.*

<details>
<summary><b>More Part 4 figures: validation, label fractions, collapse times, sensitivity, Hopfield-diffusion comparison</b></summary>

![Speciation check](results/diffusion/analysis/F1_speciation_check.png)

![Mixtures label fractions against K](results/diffusion/analysis/F2_mixtures_fractions_vs_K.png)

![Mixtures agreement curves at K = 2048](results/diffusion/analysis/F4_mixtures_agreement_K2048.png)

![Speciation and collapse times against K](results/diffusion/analysis/F6_tS_tC_vs_K.png)

![Threshold sensitivity](results/diffusion/analysis/F7_sensitivity.png)

![Hopfield network and diffusion models side by side](results/diffusion/analysis/F8_bridge_hopfield_diffusion.png)

</details>

A smaller experiment, dense associative memory on EMNIST letters, shows that 26 correlated letter prototypes store far fewer patterns than random ones (see [`docs/part4_results.md`](docs/part4_results.md#dense-associative-memory-experiment)).

## Reproduce

### Set up the environment

Run these commands from the repository root with Git and Conda installed. [`environment.yml`](environment.yml) specifies Python 3.10 and the package versions used for all four parts, including the dashboard and tests.

```bash
conda env create -f environment.yml
conda activate physics-ai-bridge
python -m pip check
```

The diffusion training configs and GPU convergence tests require CUDA. To match the CUDA 12.1 build used here on an NVIDIA machine, run the following in the activated environment. Check that the last command prints `True` before starting GPU work.

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cu121 torch==2.5.1+cu121 torchvision==0.20.1+cu121
python -c "import torch; print(torch.cuda.is_available())"
```

### Run Parts 1–3

Use a separate checkout for experiments that regenerate tracked figures and tables. The RBM trainer protects existing outputs. The command below writes to a new directory under `results/rbm/`. Choose another unused directory for each repeat.

```bash
# Part 1: interactive dashboard
streamlit run spin-equilibrium/viz/dashboard.py

# Part 1
python experiments/ising_run_simulation.py            # thermodynamic sweep
python experiments/ising_hysteresis.py                # hysteresis loops
python experiments/ising_fss_run.py                   # finite-size scaling replicas
python experiments/ising_fss_analyze.py --errors      # Tc and gamma/nu with errors

# Part 2
python experiments/hopfield_single_pattern.py --seed 42
python experiments/hopfield_capacity.py --seed 42
python experiments/hopfield_spurious_states.py --seed 42
python experiments/hopfield_energy_landscape.py

# Part 3
python experiments/rbm_train.py --seed 0 1 2 --output-dir results/rbm/reproduction
```

### Run Part 4

**Rebuild the tables without training.** The [results tables](docs/part4_results.md), figures and per-run metrics are in Git. These commands read the tracked manifests and rewrite the summary tables and plots. Run them in a separate checkout to preserve the published files.

```bash
python experiments/diffusion_aggregate.py --arm A --seed 0
python experiments/diffusion_aggregate.py --arm B --seed 0
```

**Retrain on a GPU.** Full figure regeneration needs generated samples and Parquet files, which Git excludes. For a fresh training run, copy `configs/`, `experiments/`, `diffusion_memory/` and `ising_simulation/` to a new directory. Keep the original checkout intact. Run the commands below from the new directory with an empty `results/` tree. The drivers reuse existing runs or reject conflicting manifests.

```bash
python experiments/emnist_pair_selection.py --root data/emnist --seed 0                # download EMNIST Balanced
python experiments/diffusion_speciation_check.py --config configs/speciation_check.yaml --seed 0
python experiments/diffusion_baseline_check.py --config configs/baseline_check.yaml --seed 0
```

After the baseline finishes, copy [`gate2_report_K512.json`](results/diffusion/baseline_check/gate2_report_K512.json) from the original checkout into `results/diffusion/baseline_check/` alongside the new `gate2_report.json`. The Mixtures sweep checks both reports for baseline provenance. The Letters pilot prepares the classifiers and establishes the evaluation settings for the grid. Use `--shard` and `--num-shards` on the Letters sweep to distribute it across GPUs.

```bash
python experiments/diffusion_sweep.py --config configs/gaussian_mixture.yaml --seed 0   # Mixtures, 96 models
python experiments/diffusion_sweep.py --pilot --seed 0                                 # E/R pilot
python experiments/diffusion_sweep.py --config configs/emnist_pairs.yaml --seed 0       # Letters, 45 models (GPU)
python experiments/diffusion_shared_subspace.py --full --seed 0                        # control, 63 models
python experiments/diffusion_aggregate.py --arm A --seed 0                             # Mixtures tables
python experiments/diffusion_aggregate.py --arm B --seed 0                             # Letters tables
python experiments/diffusion_threshold_sensitivity.py --controls --seed 0
python experiments/diffusion_speciation_offset.py --seed 0
python experiments/diffusion_analysis.py --seed 0                                      # numbers.tex, F1-F7
python experiments/hopfield_diffusion_bridge.py --seed 0                               # F8
python experiments/teaching_denseam.py --seed 0                                        # dense associative memory
```

### Check the results

Run tests from the checkout with the tracked results. The fast suite checks exact results, training data hashes and saved metrics. On a fresh clone, pytest reports skips for private paper sources, baseline checkpoints and Mixtures samples that are absent. The full suite includes CUDA training and can write convergence files under `results/diffusion/`. The E/R pilot comparison also needs EMNIST and the local pilot checkpoint and samples.

```bash
python -m pytest -q -rs -m "not slow"   # fast suite
python -m pytest -q -rs                 # includes slow tests
```

## Repository structure

```
Physics-AI-Bridge/
├── docs/                 # Reports for Parts 1-3 and the full Part 4 results tables
├── spin-equilibrium/     # Part 1 Ising engine and interactive dashboard
├── ising_simulation/     # Ising, Hopfield and RBM models (Parts 1-3)
├── diffusion_memory/     # Part 4: forward process, exact scores, models, cloning, metrics
├── experiments/          # One script per experiment, prefixed by part (ising_, hopfield_, rbm_, diffusion_)
├── configs/              # Part 4 YAML configs
├── tests/                # pytest suite with exact-result tests
├── legacy/               # Early scripts kept for reference
└── results/              # Outputs by part: ising/, hopfield/, rbm/, diffusion/, teaching/
```

## Authors

- **Yehia Gewily**: all parts
- **Omar Hosney Mahmoud**: Part 2 co-author

## Acknowledgments

Inspired by the ScienceClic English video "The Physics of A.I.", which sketches the bridge from statistical mechanics to modern AI.

## License

[MIT](LICENSE)

## Contact

Yehia Gewily: [yehiasaidgewily@gmail.com](mailto:yehiasaidgewily@gmail.com)
