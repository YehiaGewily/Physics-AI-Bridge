"""Part 1 finite-size-scaling runner: independent replicas per lattice size.

Every (L, replica) pair is an independent task with its own child seed of ``--seed``
(numpy ``SeedSequence(seed).spawn``, taken in a fixed L-major order), so the results do not
depend on the number of workers or on the order in which tasks finish. Each replica anneals
through the temperature grid exactly as the original runner did (one random start, initial
equilibration, then sequential T with re-equilibration at each T) and records, per T:
    chi = beta * Var(|M|) / N,   Cv = beta^2 * Var(E) / N,   <|M|>/N,   <E>/N.

Outputs (the original Part 1 data in results/fss_data.pkl is never touched):
    results/ising/fss_replicas/fss_replicas.pkl        per-replica curves + metadata (all seeds)
    results/ising/fss_replicas/fss_replicas_meta.json  the same metadata, human-readable

Analyse with:  python experiments/ising_fss_analyze.py --errors
"""
import argparse
import json
import os
import pickle
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from tqdm import tqdm

# Add path to spin-equilibrium root
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'spin-equilibrium')))
from core.ising_model import IsingSimulation

# Same temperature grid and sweep budget as the original Part 1 run.
T_GRID = np.linspace(2.15, 2.40, 26)
SWEEPS_EQUIL = 2000
SWEEPS_MEAS = 10000
SAMPLE_INTERVAL = 10
DEFAULT_LS = [16, 32, 48, 64, 96]  # L=96 added: one replica takes ~2 min (timed, see NOTES.md)
DEFAULT_N_REP = 8
DEFAULT_OUT = os.path.join("results", "ising", "fss_replicas", "fss_replicas.pkl")


def run_replica(task):
    """One independent replica for one lattice size.

    task: (L, rep, temps, sweeps_equil, sweeps_meas, sample_interval, worker_seed)
    Returns a dict with the per-temperature curves and the seed used.
    """
    L, rep, temps, sweeps_equil, sweeps_meas, sample_interval, worker_seed = task
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    t0 = time.perf_counter()

    sim = IsingSimulation(size=L, temperature=temps[0])
    sim.metropolis_step(steps_per_sweep=sweeps_equil)  # initial equilibration
    N = L * L
    n_samples = sweeps_meas // sample_interval
    chi, cv, m_mean, e_mean = [], [], [], []
    for T in temps:
        sim.set_temperature(T)
        sim.metropolis_step(steps_per_sweep=sweeps_equil // 2)  # re-equilibrate at the new T
        m_arr = np.empty(n_samples)
        e_arr = np.empty(n_samples)
        for k in range(n_samples):
            sim.metropolis_step(steps_per_sweep=sample_interval)
            m_arr[k] = abs(sim.magnetization)
            e_arr[k] = sim.energy()
        beta = 1.0 / T
        chi.append(beta * np.var(m_arr) / N)
        cv.append(beta ** 2 * np.var(e_arr) / N)
        m_mean.append(np.mean(m_arr) / N)
        e_mean.append(np.mean(e_arr) / N)

    return {
        "L": int(L), "rep": int(rep), "seed": int(worker_seed), "T": np.asarray(temps, dtype=float),
        "Chi": np.array(chi), "Cv": np.array(cv), "M": np.array(m_mean), "E": np.array(e_mean),
        "seconds": time.perf_counter() - t0,
    }


def main(seed: int = 42, Ls=None, n_rep: int = DEFAULT_N_REP, workers=None, out: str = DEFAULT_OUT):
    """Run n_rep independent replicas for every L. Each task gets a SeedSequence child of ``seed``."""
    random.seed(seed)
    np.random.seed(seed)
    Ls = [int(L) for L in (Ls or DEFAULT_LS)]
    workers = workers or max(1, min(16, (os.cpu_count() or 2) - 4))

    children = np.random.SeedSequence(seed).spawn(len(Ls) * n_rep)
    tasks = []
    for i, L in enumerate(Ls):
        for r in range(n_rep):
            worker_seed = int(children[i * n_rep + r].generate_state(1)[0])
            tasks.append((L, r, T_GRID, SWEEPS_EQUIL, SWEEPS_MEAS, SAMPLE_INTERVAL, worker_seed))

    print("=========================================")
    print(" Finite-Size Scaling Simulation Runner")
    print("=========================================")
    print(f"Lattices: {Ls}   replicas per L: {n_rep}   workers: {workers}")
    print(f"Temperatures: {len(T_GRID)} points in [{T_GRID[0]:.2f}, {T_GRID[-1]:.2f}]")
    print(f"Sweeps: equil {SWEEPS_EQUIL} (+{SWEEPS_EQUIL // 2} per T), meas {SWEEPS_MEAS}, "
          f"sample every {SAMPLE_INTERVAL}")
    print(f"Seed: {seed}")

    start = time.time()
    ordered = sorted(tasks, key=lambda t: -t[0])  # largest L first so the long tasks start early
    runs = []
    if workers == 1:
        for task in tqdm(ordered, desc="replicas"):
            runs.append(run_replica(task))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(run_replica, task) for task in ordered]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="replicas"):
                runs.append(fut.result())
    runs.sort(key=lambda r: (r["L"], r["rep"]))
    elapsed = time.time() - start

    meta = {
        "script": "experiments/ising_fss_run.py",
        "run_seed": seed,
        "worker_seeds": {f"L{r['L']}_rep{r['rep']}": r["seed"] for r in runs},
        "Ls": Ls, "n_rep": n_rep, "workers": workers,
        "T_grid": [float(T_GRID[0]), float(T_GRID[-1]), int(len(T_GRID))],
        "sweeps_equil": SWEEPS_EQUIL, "sweeps_meas": SWEEPS_MEAS, "sample_interval": SAMPLE_INTERVAL,
        "replica_seconds": {f"L{r['L']}_rep{r['rep']}": round(r["seconds"], 1) for r in runs},
        "wall_seconds": round(elapsed, 1),
    }
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump({"meta": meta, "runs": runs}, f)
    meta_path = os.path.splitext(out)[0] + "_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"\nCompleted {len(runs)} replicas in {elapsed:.1f} s.")
    print(f"Data saved to {out} and {meta_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Part 1 finite-size scaling: independent replicas per L.")
    parser.add_argument("--seed", type=int, default=42, help="run seed; one SeedSequence child per task (default 42)")
    parser.add_argument("--Ls", type=int, nargs="+", default=DEFAULT_LS, help="lattice sizes")
    parser.add_argument("--n-rep", type=int, default=DEFAULT_N_REP, help="replicas per L (default 8)")
    parser.add_argument("--workers", type=int, default=None, help="parallel processes (default min(16, cpus-4))")
    parser.add_argument("--out", default=DEFAULT_OUT, help="output pickle (default results/ising/fss_replicas/fss_replicas.pkl)")
    a = parser.parse_args()
    main(seed=a.seed, Ls=a.Ls, n_rep=a.n_rep, workers=a.workers, out=a.out)
