# Physics-AI Bridge

A structured research project tracing the mathematical foundation of artificial intelligence back to its roots in statistical mechanics. Each part demonstrates and reproduces a known connection: the same energy minimization principle that governs physical systems also appears in neural computation.

## The Big Idea

Inspired by the ScienceClic English video "The Physics of A.I.", this project explores the idea that AI is not "just code" but builds on the laws of statistical mechanics. We trace a single mathematical thread from 19th-century physics through modern deep learning to quantum field theory.

```
Ising Model (Part 1)
↓ Replace fixed coupling J with learned weights Wᵢⱼ
Hopfield Networks (Part 2)
↓ Add hidden units and stochasticity
Restricted Boltzmann Machines (Part 3)
↓ Learn the score of the data instead of an energy
Diffusion Models as Associative Memory (Part 4)
↓ Take width to infinity
Neural Network Gaussian Processes (Part 5, planned)
↓ Recognize as free quantum field
Quantum Field Theory Connection (Part 6, planned)
```

## Progress Tracker

| Part | Title | Status | Key Result |
|------|-------|--------|------------|
| 1 | 2D Ising Model | Complete | Tc = 2.2710 ± 0.0027 (0.08% from Onsager's exact 2.2692) |
| 2 | Hopfield Networks | Complete | 100% strict recall at 25% corruption (single pattern); stored/inverted split 206 vs 201, consistent with Z₂ symmetry |
| 3 | [Restricted Boltzmann Machines](docs/part3_rbm/rbm_report.pdf) | Complete | Gibbs sampler agrees with enumerated Boltzmann distribution; free energy agrees with hidden-state enumeration ([test log](results/rbm/exact_tests/rbm_pytest.txt)) |
| 4 | [Class correlation in diffusion models](#part-4-class-correlation-memorization-and-speciation-in-diffusion-models) | Complete | Mixtures K* nearly flat; shared-subspace control K* rises with shared axes; Letters K* falls under fixed radii; see the Part 4 section for numbers and sources |
| 5 | Neural Network Gaussian Processes | Planned | Finite → infinite width convergence |
| 6 | Quantum Field Theory Connection | Planned | NN ↔ Free quantum field theory |

## Roadmap

Parts 1 (2D Ising), 2 (Hopfield) and 3 (RBM) are finished. Part 4 asks how the correlation between data classes shifts the two transitions of a diffusion model: memorization to generalization as the training set grows, and speciation (class commitment) during generation. It has three experiments: **Mixtures** (a synthetic Gaussian mixture), a **shared-subspace control**, and **Letters** (EMNIST letter pairs). Results are in the [Part 4 section](#part-4-class-correlation-memorization-and-speciation-in-diffusion-models) below.


Two manuscripts based on this code are in preparation: a research paper on the Part 4 results, and a teaching paper that takes students from the Ising model to diffusion models. Their sources are not in this repository while they are under review. Links will be added here once they are public.

## Technical Reports

### Part 1: 2D Ising Model

- **PDF:** [`docs/part1_ising/ising_report.pdf`](docs/part1_ising/ising_report.pdf)
- Tc = 2.2677 from finite-size scaling, 0.07% from Onsager's exact 2.2692 (results/critical_exponents.csv)
- 60 FPS real-time simulation of 65,536 spins
- γ/ν = 1.672 vs exact 1.75 in the report (L = 16–64, no error bars); a rerun with 8 replicas and L up to 96 gives γ/ν = 1.740 ± 0.011 and Tc = 2.2710 ± 0.0027 (results/ising/fss_replicas/fss_errors.json)

### Part 2: Hopfield Networks

- **PDF:** [`docs/part2_hopfield/hopfield_report.pdf`](docs/part2_hopfield/hopfield_report.pdf)
- **LaTeX source:** [`docs/part2_hopfield/`](docs/part2_hopfield/)
- Demonstrated formal Ising–Hopfield isomorphism
- Stored/inverted split of 206 vs 201 in a 500-trial spurious states analysis, consistent with Z₂ symmetry
- 10.39-unit energy gap between stored attractors and spurious states
- Revised: an earlier version stopped recall before full convergence and under-reported recall rates (e.g. 68% instead of 100%); all Part 2 numbers and figures come from the corrected code

## Authors

- **Yehia Gewily** — Software & Data Engineer, Machine Learning  
  [yehiasaidgewily@gmail.com](mailto:yehiasaidgewily@gmail.com)
- **Omar Hosney Mahmoud** (Part 2 co-author) — Co-founder and CTO, Nover Studio  
  [omar@nover.studio](mailto:omar@nover.studio)

The five stored memory patterns used in Part 2 (N, O, V, E, R) spell "NOVER" — the authors' AI-driven media production startup.

## Repository Structure

```
Physics-AI-Bridge/
├── docs/                                   # Published reports
│   ├── part1_ising/ising_report.pdf        # Part 1 report
│   ├── part2_hopfield/                     # Part 2 report (PDF) and its LaTeX source, figures, data
│   └── part3_rbm/                          # Part 3 report (PDF) and its LaTeX source
├── spin-equilibrium/                       # Part 1 Ising engine and interactive dashboard
├── ising_simulation/                       # Ising, Hopfield and RBM models (Parts 1-3)
├── diffusion_memory/                       # Part 4: OU forward process, exact scores, models, cloning, metrics
├── experiments/                            # One script per experiment, prefixed by part
│   ├── ising_*.py                          # Part 1: thermodynamics, hysteresis, correlations, finite-size scaling
│   ├── hopfield_*.py                       # Part 2: recall, capacity, spurious states, energy landscape
│   ├── rbm_train.py                        # Part 3
│   ├── diffusion_*.py, emnist_pair_selection.py   # Part 4: checks, sweeps, aggregation, analysis
│   ├── hopfield_diffusion_bridge.py        # Hopfield vs diffusion comparison figure
│   └── teaching_*.py                       # Dense associative memory experiment and teaching numbers
├── configs/                                # Part 4 YAML configs (one per experiment)
├── scripts/                                # sync_paper_assets.py
├── tests/                                  # pytest suite (exact-result tests)
├── legacy/                                 # Early scripts kept for reference; not used by the pipeline
└── results/
    ├── ising/                              # Part 1 figures and finite-size-scaling replicas
    ├── hopfield/                           # Part 2 figures, CSVs, GIF
    ├── rbm/                                # Part 3 runs and exact-test logs
    ├── diffusion/                          # Part 4: speciation_check/, baseline_check/, gaussian_mixture/,
    │                                       #   emnist_pairs/, emnist_pair_selection/, diagnostics/, analysis/
    ├── teaching/                           # Dense associative memory runs and teaching numbers
    └── animations/                         # MP4 + GIF animations
```

## Quick Start

### Run the Part 1 Interactive Dashboard

```bash
pip install -r spin-equilibrium/requirements.txt
streamlit run spin-equilibrium/viz/dashboard.py
```

The dashboard lets you adjust temperature, coupling, and external field in real time, and overlays your simulation against the exact Onsager solution.

### Reproduce Part 1 Results

```bash
python experiments/ising_run_simulation.py        # Full thermodynamic suite
python experiments/ising_hysteresis.py       # Hysteresis loops
python experiments/ising_fss_run.py               # Finite-size scaling data
python experiments/ising_fss_analyze.py           # Critical exponents
```

### Reproduce Part 2 Results

```bash
python experiments/hopfield_single_pattern.py    # Single pattern robustness
python experiments/hopfield_capacity.py           # Storage capacity
python experiments/hopfield_spurious_states.py          # Spurious states
python experiments/hopfield_energy_landscape.py   # Energy landscape
python experiments/hopfield_vs_ising_comparison.py       # Isomorphism comparison
python experiments/hopfield_recall_gif.py             # Recall animation
```

### Compile the Part 2 LaTeX Paper

```bash
cd docs/part2_hopfield
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Output: `docs/part2_hopfield/main.pdf`

## Part 4: Class Correlation, Memorization and Speciation in Diffusion Models

Diffusion models use the Ornstein-Uhlenbeck forward process dx = -x dt + sqrt(2) dW (continuous time, no DDPM beta schedule). Two transitions are measured: the memorization threshold K* (training-set size at which most generated samples stop being copies) and the speciation time t_S (class commitment during generation; "later" means smaller t).

**Source of every number below.** `numbers.tex` = `results/diffusion/analysis/numbers.tex` (written by `experiments/diffusion_analysis.py --seed 0`); `numbers_bridge.tex` = `results/diffusion/analysis/numbers_bridge.tex` (`experiments/hopfield_diffusion_bridge.py --seed 0`); `numbers_teaching.tex` = `results/teaching/numbers_teaching.tex`. The macro name is given in the Source column. Intervals are 95% Student-t intervals over 3 seeds (mean ± t(0.975, 2) × SEM); "±" in per-configuration values is mean ± SEM over 3 seeds. Three seeds give wide intervals.

### What was run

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

The speciation check slopes are not 1: the simulated collapse times follow the K-dependence of Eq. 10 of Biroli et al., not its absolute scale. The speciation check and baseline check reports are in `results/diffusion/speciation_check/` and `results/diffusion/baseline_check/`.

### Results

Intervals are 95% Student-t over 3 seeds.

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

### How to read these results

- **Hypothesis, not a finding.** The paper hypothesizes that K* decreases as the pooled effective dimension of the training data increases. The EMNIST pooled participation ratio does grow from O/V to T/X to E/R (12.2, 19.1, 25.2; `numbers.tex`: `\EmnistPooledPROV`, `\EmnistPooledPRTX`, `\EmnistPooledPRER`), but class overlap, per-letter complexity and the fixed-radius scale change together, so the data cannot separate them. In the shared-subspace control, union rank and class overlap also change together.
- **Mixtures samples are under-dispersed.** Within-class variance of generated samples at K = 2048 is 39.1 to 39.9% of the true value (`numbers.tex`: `\VarRatioMinA`, `\VarRatioMaxA`, `\KtopA`); the sampler is not the cause (exact score gives 0.2487 against 0.25: `\VarCtlExact`, `\SigmaSqA`), and the cause is untested.
- **E/R is undertrained at 10,000 steps.** A 60,000-step pilot (seed 0, K = 256) raises the memorized fraction from 85.1% to 100.0% (Pham criterion; `numbers.tex`: `\PilotGridMemPctPham`, `\PilotMemPctPham`, `\PilotSteps`, `\PilotK`, `\StepsB`). How much this explains the falling Letters K* is not known.
- Letters has three pairs; its H3 comparison rests mainly on K = 512.

### Teaching experiment: dense associative memory on EMNIST letters

`experiments/teaching_denseam.py` stores up to 26 uppercase EMNIST letter prototypes (N = 100 spins, 10 spin flips, 5 seeds) in dense associative memories with energy -sum (xi . x)^n. P* is the largest number of stored patterns with mean retrieval of at least 0.90. For letters, P* = 2, 2, 3 at n = 2, 3, 4; for random patterns, P* = 11, 26, 26 (26 is the largest set tested). Source: `results/teaching/numbers_teaching.tex`: `\DamPstarTwo`, `\DamPstarThree`, `\DamPstarFour`, `\DamRandPstarTwo`, `\DamRandPstarThree`, `\DamRandPstarFour`, `\DamN`, `\DamNumFlips`, `\DamNumSeeds`, `\DamThreshold`, `\DamNumLetters`. Capacity depends on the overlap structure of the pattern set, not only on n; this is a known result presented as a teaching lesson.

Part 1-3 numbers quoted in the teaching paper are written by `experiments/teaching_numbers.py --seed 0` into `results/teaching/numbers_phases.tex`, with the source file and key beside each value.

### Reproduce Part 4

Python 3.10, numpy, scipy, pandas, matplotlib, PyYAML and torch are needed; the `environment.yml` in the repository root covers only Parts 1 and 2. Letters needs the EMNIST download in `data/emnist` and a GPU (the committed 45-run grid was produced in shards on Kaggle with `--shard` and `--num-shards`). Every script takes `--seed` and writes it into its outputs.

```bash
python experiments/diffusion_speciation_check.py --config configs/speciation_check.yaml --seed 0   # Speciation check, exact scores
python experiments/diffusion_baseline_check.py --config configs/baseline_check.yaml --seed 0     # Baseline check, baseline training
python experiments/diffusion_sweep.py --config configs/gaussian_mixture.yaml --seed 0               # Mixtures grid (96 models)
python experiments/diffusion_sweep.py --config configs/emnist_pairs.yaml --seed 0               # Letters grid (45 models)
python experiments/diffusion_shared_subspace.py --full --seed 0                         # shared-subspace control (63 models)
python experiments/diffusion_aggregate.py --arm A --seed 0                              # K* and t_S tables, Mixtures
python experiments/diffusion_aggregate.py --arm B --seed 0                              # K* and t_S tables, Letters
python experiments/diffusion_analysis.py --seed 0                                       # figures F1-F7, numbers.tex
python experiments/hopfield_diffusion_bridge.py --seed 0                                  # figure F8, numbers_bridge.tex
python experiments/teaching_denseam.py --seed 0                                     # dense associative memory
python experiments/teaching_numbers.py --seed 0                                     # Part 1-3 numbers for the teaching paper
```

Tests:

```bash
pytest -q -m "not slow"                                   # fast test suite
pytest -q                                                  # includes the slow tests
```

## Key Results & Visualizations

### Part 1: 2D Ising Model

| Metric | Measured | Theory | Error |
|--------|----------|--------|-------|
| Critical temperature Tc | 2.2710 ± 0.0027 | 2.2692 | 0.08% (+0.7σ) |
| Critical exponent γ/ν | 1.740 ± 0.011 | 1.75 | 0.6% (−0.9σ) |
| Peak susceptibility | 63.2 at T=2.269 | — | — |
| Autocorrelation at Tc | ~85 sweeps | — | 160× from T=1.0 |

Tc and γ/ν: `results/ising/fss_replicas/fss_errors.json` (L = 16, 32, 48, 64, 96; 8 replicas per L; seed 42; errors from 1,000 bootstrap resamples of replicas). The original Part 1 report used L = 16–64 without error bars: Tc = 2.2677 (0.07% from Onsager) and γ/ν = 1.672 (`results/critical_exponents.csv`). The figures below are from that original run.

#### Part 1 Core Visualizations

- **Lattice Real-Time Simulation** (`results/animations/ising_evolution.gif`)
  Full Metropolis-Hastings evolution animation showing domain formation, critical fluctuations near $T_c$, and relaxation to ferromagnetic order on a $256 \times 256$ grid.
  
  ![Lattice Real-Time Simulation](results/animations/ising_evolution.gif)

- **Lattice Spin Evolution (Static Snapshots)** (`results/ising/lattice_evolution.png`)
  Displays grid configurations at different temperatures, illustrating the transition from high-temperature disorder to low-temperature ferromagnetic order.
  
  ![Lattice Evolution](results/ising/lattice_evolution.png)

- **Thermodynamic Transition Overview** (`results/ising/Fig1_Transition_Overview.png`)
  Plots the order parameters and response functions against temperature, illustrating the diverging susceptibility ($\chi$) and specific heat ($C_v$) peaks at $T_c \approx 2.269$.
  
  ![Thermodynamic Transition Overview](results/ising/Fig1_Transition_Overview.png)

- **Critical Divergence near $T_c$** (`results/ising/Fig2_Critical_Detail.png`)
  Detailed view of the specific heat and magnetic susceptibility in the critical region $T \in [2.0, 2.5]$, showing peak alignment with the Onsager exact critical temperature (dashed line).
  
  ![Critical Divergence near Tc](results/ising/Fig2_Critical_Detail.png)

- **Magnetic Hysteresis Loops** (`results/ising/hysteresis_loops.png`)
  Demonstrates magnetic memory retention under cycles of external field $B$ across different temperatures, showing coercivity collapse as temperature increases.
  
  ![Hysteresis Loops](results/ising/hysteresis_loops.png)

<details>
<summary><b>View Advanced Finite-Size Scaling & Universality Analysis</b></summary>

- **Peak Susceptibility scaling** (`results/ising/Fig_FSS_Peak_Scaling.png`)
  Log-log plot of peak susceptibility versus lattice size $L$. The power-law fit $\chi_{max} \sim L^{\gamma/\nu}$ yields a critical exponent ratio of $1.672$ for the original run (L = 16–64), $4.5\%$ below the exact 2D Ising value $1.75$. The rerun with error bars gives $1.740 \pm 0.011$ (`results/ising/fss_replicas/fss_errors.json`).
  
  ![Peak Susceptibility Scaling](results/ising/Fig_FSS_Peak_Scaling.png)

- **Critical Temperature Extrapolation** (`results/ising/Fig_FSS_Tc_Scaling.png`)
  Pseudo-critical temperatures $T_{\chi}(L)$ plotted against inverse lattice size $1/L$. Linear extrapolation to the thermodynamic limit ($1/L \to 0$) yields $T_c(\infty) = 2.2677$ for the original run (0.07% from Onsager's 2.2692). The rerun with error bars gives $T_c(\infty) = 2.2710 \pm 0.0027$ (`results/ising/fss_replicas/fss_errors.json`).
  
  ![Critical Temperature Extrapolation](results/ising/Fig_FSS_Tc_Scaling.png)

- **Scaling Collapse master curves** (`results/ising/Fig_FSS_Chi_Collapse.png` & `results/ising/Fig_FSS_M_Collapse.png`)
  Scaling collapse of susceptibility ($\chi L^{-\gamma/\nu}$) and magnetization ($|M| L^{\beta/\nu}$) against scaled reduced temperature $t L^{1/\nu}$ for different grid sizes. The collapse onto single master curves validates the scaling hypothesis and confirms the simulated system's universality class.
  
  ![Susceptibility Scaling Collapse](results/ising/Fig_FSS_Chi_Collapse.png)
  ![Magnetization Scaling Collapse](results/ising/Fig_FSS_M_Collapse.png)

</details>

<details>
<summary><b>View Correlation & Relaxation Dynamics (Critical Slowing Down)</b></summary>

- **Spatial Spin-Spin Correlation Decay** (`results/ising/Fig_C_r_Decay.png`)
  The correlation function $G(r)$ as a function of distance $r$ across multiple temperatures, showing the transition from fast exponential decay (disordered phase) to slow power-law decay (near critical temperature $T_c$).
  
  ![Spatial Correlation Decay](results/ising/Fig_C_r_Decay.png)

- **Thermal Equilibration Curves** (`results/ising/Fig_Equilibration_Curves.png`)
  Magnetization and energy time evolution starting from ordered (cold) vs. disordered (hot) configurations, illustrating the severe divergence in convergence times near the critical point.
  
  ![Thermal Equilibration Curves](results/ising/Fig_Equilibration_Curves.png)

- **Autocorrelation & Relaxation Times** (`results/ising/Fig_Autocorrelation_Functions.png`)
  (Top) Magnetization autocorrelation function $A(t)$ vs. sweep lag. (Bottom) Integrated relaxation time $\tau$ peaking sharply at $T_c$, validating critical slowing down.
  
  ![Autocorrelation & Relaxation Times](results/ising/Fig_Autocorrelation_Functions.png)

</details>

---

### Part 2: Hopfield Networks

| Metric | Value |
|--------|-------|
| Strict recall at 25% corruption (single pattern) | 100% (50/50 trials) |
| Strict / inversion-tolerant recall at 50% corruption | 50.0% ± 7.1% / 100% |
| Convergence sweeps at 25% corruption (avg) | 4.1 |
| Capacity: perfect recall | Up to P=3 |
| Capacity: first drop (E–R correlation) | 67.2% ± 2.3% at P=5 |
| Capacity: accuracy below 50% | Between P=10 and P=12 |
| Theoretical capacity (AGS) | 0.138N = 13.8 patterns |
| Stored vs Inverted convergence | 206 vs 201 (consistent with Z₂ symmetry) |
| Energy gap (spurious vs stored) | 10.39 units |

#### Part 2 Core Visualizations

- **Ising–Hopfield Isomorphism** (`results/hopfield/comparison_ising_hopfield.png`)
  A side-by-side dynamical comparison showing how the Ising relaxation (top) and Hopfield error correction (bottom) both minimize quadratic spin Hamiltonian systems to achieve stable attractors.
  
  ![Ising-Hopfield Isomorphism](results/hopfield/comparison_ising_hopfield.png)

- **Associative Memory Recall** (`results/hopfield/recall_animation.gif`)
  An animation showing the step-by-step asynchronous energy descent correcting 25% random corruption in the stored patterns.
  
  ![Memory Recall Animation](results/hopfield/recall_animation.gif)

- **Stored Memory Templates** (`results/hopfield/letter_patterns_verified.png`)
  Visualizes the five $10 \times 10$ binary letter patterns (N, O, V, E, R) used as training memories, spelling out the authors' startup "NOVER".
  
  ![Stored Memory Templates](results/hopfield/letter_patterns_verified.png)

- **PCA Energy Landscape & Recall Trajectories** (`results/hopfield/exp3_energy_landscape.png` & `results/hopfield/exp3_recall_trajectories.png`)
  Left: 2D PCA projection of the 100-dimensional state space showing a ~49 unit energy gap between the disordered state cloud and the stored attractors. Right: 10 random initial states successfully tracing energy descent paths to the stored/inverted basins.
  
  ![PCA Energy Landscape](results/hopfield/exp3_energy_landscape.png)
  ![Recall Trajectories](results/hopfield/exp3_recall_trajectories.png)

<details>
<summary><b>View Robustness, Storage Capacity, & Spurious Attractors Analysis</b></summary>

- **Corruption Robustness Metrics** (`results/hopfield/exp1_single_pattern_results.png`)
  Recall success rate and mean convergence steps vs. noise corruption level. The network maintains perfect recall at 10% and 25% noise, splits evenly between the pattern and its inverse at 50%, and converges in under 5 sweeps.
  
  ![Corruption Robustness Metrics](results/hopfield/exp1_single_pattern_results.png)

- **Storage Capacity Limits** (`results/hopfield/exp2_capacity_results.png`)
  Recall accuracy as a function of the number of stored patterns $P$. Recall is perfect up to $P=3$, first drops at $P=5$ due to cross-correlation between E and R (detailed in the inset correlation matrix), and falls below 50% just under the theoretical limit $0.138N$.
  
  ![Storage Capacity Limits](results/hopfield/exp2_capacity_results.png)

- **Spurious Attractors & Energy Distribution** (`results/hopfield/exp2b_spurious_states.png`)
  Detailed analysis of 500 random initializations, classifying terminal states (stored, inverted, mixture, and unknown), graphing the energy gap between stored and spurious states, and presenting stable spurious mixture configurations.
  
  ![Spurious Attractors](results/hopfield/exp2b_spurious_states.png)

</details>

## Inspiration & Acknowledgments

This project was inspired by the YouTube channel **ScienceClic English** and their video "The Physics of A.I." which sketches the conceptual bridge from statistical mechanics to modern AI.

## License

MIT License.

## Contact

For questions, collaborations, or discussion:
- Yehia Gewily: [yehiasaidgewily@gmail.com](mailto:yehiasaidgewily@gmail.com)
- Omar Hosney Mahmoud: [omar@nover.studio](mailto:omar@nover.studio)
