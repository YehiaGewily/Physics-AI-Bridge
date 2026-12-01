# Physics-AI Bridge

A structured research project tracing the mathematical foundation of artificial intelligence back to its roots in statistical mechanics. Each phase demonstrates and reproduces a known connection: the same energy minimization principle that governs physical systems also appears in neural computation.

## The Big Idea

Inspired by the ScienceClic English video "The Physics of A.I.", this project explores the idea that AI is not "just code" but builds on the laws of statistical mechanics. We trace a single mathematical thread from 19th-century physics through modern deep learning to quantum field theory.

```
Ising Model (Phase 1)
↓ Replace fixed coupling J with learned weights Wᵢⱼ
Hopfield Networks (Phase 2)
↓ Add hidden units and stochasticity
Boltzmann Machines (Phase 2.5)
↓ Stack layers + backpropagation
Deep Belief Networks
↓ Take width to infinity
Neural Network Gaussian Processes (Phase 3)
↓ Recognize as free quantum field
Quantum Field Theory Connection (Phase 4)
```

## Progress Tracker

| Phase | Title | Status | Key Result |
|-------|-------|--------|------------|
| 1 | 2D Ising Model | Complete | Tc = 2.2710 ± 0.0027 (0.08% from Onsager's exact 2.2692) |
| 2 | Hopfield Networks | Complete | 100% strict recall at 25% corruption (single pattern); stored/inverted split 206 vs 201, consistent with Z₂ symmetry |
| 2.5 | [Restricted Boltzmann Machines](results/rbm/phase25_report.pdf) | Complete | Gibbs sampler agrees with enumerated Boltzmann distribution; free energy agrees with hidden-state enumeration ([test log](results/rbm/exact_tests/rbm_pytest.txt)) |
| 3 | Neural Network Gaussian Processes | Planned | Finite → infinite width convergence |
| 4 | Quantum Field Theory Connection | Planned | NN ↔ Free quantum field theory |

## Roadmap

Next step (Step 4, in progress): how does the correlation between data classes shift the two transitions of a diffusion model — memorization to generalization as the training set grows, and speciation during generation? Phase 2 showed that correlated letters break Hopfield recall early; Step 4 asks whether class correlation moves these transitions, using a synthetic Gaussian mixture and EMNIST letter pairs.

## Technical Reports

### Phase 1: 2D Ising Model

- **PDF:** [`docs/Computational_2D_Ising_Simulation_Phase1.pdf`](docs/Computational_2D_Ising_Simulation_Phase1.pdf)
- Tc = 2.2677 from finite-size scaling, 0.07% from Onsager's exact 2.2692 (results/critical_exponents.csv)
- 60 FPS real-time simulation of 65,536 spins
- γ/ν = 1.672 vs exact 1.75 in the report (L = 16–64, no error bars); a rerun with 8 replicas and L up to 96 gives γ/ν = 1.740 ± 0.011 and Tc = 2.2710 ± 0.0027 (results/phase1/fss_errors.json)

### Phase 2: Hopfield Networks

- **PDF:** [`docs/Hopfield Networks as Learnable Ising Models - Phase 2.pdf`](docs/Hopfield%20Networks%20as%20Learnable%20Ising%20Models%20-%20Phase%202.pdf)
- **LaTeX source:** [`docs/phase2_project/`](docs/phase2_project/)
- Demonstrated formal Ising–Hopfield isomorphism
- Stored/inverted split of 206 vs 201 in a 500-trial spurious states analysis, consistent with Z₂ symmetry
- 10.39-unit energy gap between stored attractors and spurious states
- Revised: an earlier version stopped recall before full convergence and under-reported recall rates (e.g. 68% instead of 100%); all Phase 2 numbers and figures come from the corrected code

## Authors

- **Yehia Said Gewily** — Software & Data Engineer, Machine Learning  
  [yehia@nover.studio](mailto:yehia@nover.studio)
- **Omar Hosney Mahmoud** (Phase 2 co-author) — Co-founder and CTO, Nover Studio  
  [omar@nover.studio](mailto:omar@nover.studio)

The five stored memory patterns used in Phase 2 (N, O, V, E, R) spell "NOVER" — the authors' AI-driven media production startup.

## Repository Structure

```
Physics-AI-Bridge/
├── docs/                                    # Papers and documentation
│   ├── Computational_2D_Ising_Simulation_Phase1.pdf
│   ├── Hopfield Networks as Learnable Ising Models - Phase 2.pdf
│   ├── Physics_of_AI_Research_Project.pdf  # Original project guide
│   └── phase2_project/                     # Phase 2 LaTeX project
│       ├── main.tex                        # LaTeX source
│       ├── main.pdf                        # Compiled paper
│       ├── references.bib                  # Bibliography
│       ├── README.md                       # Build instructions
│       ├── figures/                        # All 8 paper figures (PNG, 300 DPI)
│       └── data/                           # Raw experimental data (CSVs)
├── spin-equilibrium/                       # Phase 1: Interactive dashboard
│   ├── core/ising_model.py                 # IsingSimulation class
│   └── viz/                                # Streamlit + Pygame visualizers
├── ising_simulation/                       # Modular simulation package
│   ├── ising/                              # Phase 1: Modular Ising components
│   │   ├── core.py                         # SimulationParams, IsingLattice
│   │   └── simulation.py                   # MetropolisEngine
│   └── hopfield/                           # Phase 2: Hopfield Network
│       ├── core.py                         # HopfieldNetwork class
│       ├── utils.py                        # Pattern utilities (NOVER letters)
│       └── visualization.py               # Visualization tools
├── experiments/                            # Reproducible experiments
│   ├── # Phase 1 experiments
│   ├── run_simulation.py                   # Full thermodynamic suite
│   ├── hysteresis_loop.py                  # Hysteresis analysis
│   ├── correlation_analysis.py             # Spatial correlations
│   ├── equilibration_analysis.py           # Equilibration dynamics
│   ├── fss_run.py / fss_analyze.py         # Finite-size scaling
│   ├── # Phase 2 experiments
│   ├── experiment_1_single_pattern.py      # Robustness vs corruption
│   ├── experiment_2_capacity.py            # Storage capacity
│   ├── experiment_2b_spurious.py           # Spurious states + Z₂ symmetry
│   ├── experiment_3_energy_landscape.py    # PCA energy landscape
│   ├── comparison_ising_hopfield.py        # Isomorphism figure
│   └── generate_recall_gif.py             # Recall animation
└── results/
    ├── ising/                              # Phase 1 figures
    ├── hopfield/                           # Phase 2 figures, CSVs, GIF
    └── animations/                         # MP4 + GIF animations
```

## Quick Start

### Run the Phase 1 Interactive Dashboard

```bash
pip install -r spin-equilibrium/requirements.txt
streamlit run spin-equilibrium/viz/dashboard.py
```

The dashboard lets you adjust temperature, coupling, and external field in real time, and overlays your simulation against the exact Onsager solution.

### Reproduce Phase 1 Results

```bash
python experiments/run_simulation.py        # Full thermodynamic suite
python experiments/hysteresis_loop.py       # Hysteresis loops
python experiments/fss_run.py               # Finite-size scaling data
python experiments/fss_analyze.py           # Critical exponents
```

### Reproduce Phase 2 Results

```bash
python experiments/experiment_1_single_pattern.py    # Single pattern robustness
python experiments/experiment_2_capacity.py           # Storage capacity
python experiments/experiment_2b_spurious.py          # Spurious states
python experiments/experiment_3_energy_landscape.py   # Energy landscape
python experiments/comparison_ising_hopfield.py       # Isomorphism comparison
python experiments/generate_recall_gif.py             # Recall animation
```

### Compile the Phase 2 LaTeX Paper

```bash
cd docs/phase2_project
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Output: `docs/phase2_project/main.pdf`

## Key Results & Visualizations

### Phase 1: 2D Ising Model

| Metric | Measured | Theory | Error |
|--------|----------|--------|-------|
| Critical temperature Tc | 2.2710 ± 0.0027 | 2.2692 | 0.08% (+0.7σ) |
| Critical exponent γ/ν | 1.740 ± 0.011 | 1.75 | 0.6% (−0.9σ) |
| Peak susceptibility | 63.2 at T=2.269 | — | — |
| Autocorrelation at Tc | ~85 sweeps | — | 160× from T=1.0 |

Tc and γ/ν: `results/phase1/fss_errors.json` (L = 16, 32, 48, 64, 96; 8 replicas per L; seed 42; errors from 1,000 bootstrap resamples of replicas). The original Phase 1 report used L = 16–64 without error bars: Tc = 2.2677 (0.07% from Onsager) and γ/ν = 1.672 (`results/critical_exponents.csv`). The figures below are from that original run.

#### Phase 1 Core Visualizations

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
  Log-log plot of peak susceptibility versus lattice size $L$. The power-law fit $\chi_{max} \sim L^{\gamma/\nu}$ yields a critical exponent ratio of $1.672$ for the original run (L = 16–64), $4.5\%$ below the exact 2D Ising value $1.75$. The rerun with error bars gives $1.740 \pm 0.011$ (`results/phase1/fss_errors.json`).
  
  ![Peak Susceptibility Scaling](results/ising/Fig_FSS_Peak_Scaling.png)

- **Critical Temperature Extrapolation** (`results/ising/Fig_FSS_Tc_Scaling.png`)
  Pseudo-critical temperatures $T_{\chi}(L)$ plotted against inverse lattice size $1/L$. Linear extrapolation to the thermodynamic limit ($1/L \to 0$) yields $T_c(\infty) = 2.2677$ for the original run (0.07% from Onsager's 2.2692). The rerun with error bars gives $T_c(\infty) = 2.2710 \pm 0.0027$ (`results/phase1/fss_errors.json`).
  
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

### Phase 2: Hopfield Networks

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

#### Phase 2 Core Visualizations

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
- Yehia Said Gewily: [yehia@nover.studio](mailto:yehia@nover.studio)
- Omar Hosney Mahmoud: [omar@nover.studio](mailto:omar@nover.studio)
