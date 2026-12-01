"""Rebuild Phase 2.5: binary NOVER letters, PCD-10, and free-running samples.

Default: 1,000 independently augmented images per letter (each pixel flips with
probability 0.05), hidden widths 5/10/25, 200 epochs, lr 0.01, seeds 0/1/2.
Reconstruction is deterministic mean-activation pixel MSE, measured on training
data and clean templates; neither is a held-out generalization metric.

Run from any directory: python experiments/rbm_train.py --seed 0 1 2
Use --epochs and --samples-per-letter for a short smoke run and give that run a
separate --output-dir under results/rbm/. Existing model outputs are refused.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ising_simulation.hopfield.utils import create_letter_pattern
from ising_simulation.rbm.core import RBM

LETTERS = "NOVER"


def make_letter_data(rng: np.random.Generator, *, samples_per_letter: int = 1000,
                     flip_probability: float = 0.05) -> tuple[np.ndarray, np.ndarray]:
    """Map Phase 2 spins to {0,1}, repeat, and flip pixels independently."""
    if samples_per_letter < 1 or not isinstance(samples_per_letter, (int, np.integer)):
        raise ValueError("samples_per_letter must be a positive integer")
    if not 0 <= flip_probability <= 1:
        raise ValueError("flip_probability must lie in [0,1]")
    templates = np.stack([(create_letter_pattern(letter).astype(float) + 1) / 2 for letter in LETTERS])
    data = np.repeat(templates, samples_per_letter, axis=0)
    flips = rng.random(data.shape) < flip_probability
    return np.where(flips, 1.0 - data, data), np.repeat(np.arange(len(LETTERS)), samples_per_letter)


def seed_everything(seed: int) -> None:
    """Seed Python, legacy NumPy, and torch/CUDA if torch is installed.

    The RBM and augmentation themselves use explicit default_rng generators;
    torch is optional and is never used for RBM mathematics.
    """
    random.seed(seed)
    np.random.seed(seed)
    if importlib.util.find_spec("torch") is not None:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save_grid(samples: np.ndarray, destination: Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ncols = min(8, len(samples))
    nrows = (len(samples) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols, nrows), squeeze=False)
    for index, axis in enumerate(axes.flat):
        if index < len(samples):
            axis.imshow(samples[index].reshape(10, 10), cmap="gray", vmin=0, vmax=1,
                        interpolation="nearest")
        axis.axis("off")
    fig.suptitle(title, fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.96), pad=0.15)
    fig.savefig(destination, dpi=150, metadata={"Software": "Physics-AI-Bridge rbm_train.py"})
    plt.close(fig)


def run_experiment(*, seeds: list[int], hidden_sizes: list[int], epochs: int = 200,
                   samples_per_letter: int = 1000, batch_size: int = 100,
                   n_samples: int = 64, gibbs_steps: int = 1000,
                   output_dir: Path = ROOT / "results" / "rbm") -> list[dict]:
    """Train the specified grid, save per-seed artifacts, and aggregate mean +/- SEM.

    Separate SeedSequence streams control data [seed,0], training
    [seed,width,1], and sampling [seed,width,2]. Widths share the same dataset
    within a seed; running one model separately reproduces that model.
    """
    positive = {"epochs": epochs, "samples_per_letter": samples_per_letter,
                "batch_size": batch_size, "n_samples": n_samples, "gibbs_steps": gibbs_steps}
    for name, value in positive.items():
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not seeds or len(set(seeds)) != len(seeds) or any(seed < 0 or seed >= 2 ** 32 for seed in seeds):
        raise ValueError("seeds must be distinct integers in [0, 2^32)")
    if not hidden_sizes or len(set(hidden_sizes)) != len(hidden_sizes) or any(width < 1 for width in hidden_sizes):
        raise ValueError("hidden_sizes must be distinct positive integers")
    output_dir = Path(output_dir).resolve()
    if not output_dir.is_relative_to((ROOT / "results" / "rbm").resolve()):
        raise ValueError("output_dir must be inside this repository's results/rbm/")
    destinations = [output_dir / f"seed_{seed}" / f"hidden_{width}"
                    for seed in seeds for width in hidden_sizes]
    existing = [path for path in destinations if path.exists()]
    if existing or (output_dir / "summary.csv").exists() or (output_dir / "runs.csv").exists():
        raise FileExistsError(f"refusing to overwrite an existing RBM run in {output_dir}")

    templates, _ = make_letter_data(np.random.default_rng(0), samples_per_letter=1, flip_probability=0)
    output_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in seeds:
        seed_everything(seed)
        data, _ = make_letter_data(np.random.default_rng(np.random.SeedSequence([seed, 0])),
                                   samples_per_letter=samples_per_letter)
        observed_flip_fraction = float(np.mean(data != np.repeat(templates, samples_per_letter, axis=0)))
        for width in hidden_sizes:
            destination = output_dir / f"seed_{seed}" / f"hidden_{width}"
            destination.mkdir(parents=True)
            model = RBM(100, width, rng=np.random.default_rng(np.random.SeedSequence([seed, width, 1])))
            initial_error = model.reconstruction_error(data)
            history = []
            print(f"seed={seed} hidden={width} initial_train_mse={initial_error:.8f}", flush=True)
            for epoch in range(1, epochs + 1):
                row = model.train_pcd(data, epochs=1, batch_size=batch_size, k=10, learning_rate=0.01)[0]
                history.append({"seed": seed, "n_hidden": width, **row, "epoch": epoch,
                                "clean_reconstruction_mse": model.reconstruction_error(templates)})
                if epoch % 20 == 0 or epoch == epochs:
                    print(f"seed={seed} hidden={width} epoch={epoch}/{epochs} "
                          f"train_mse={row['reconstruction_mse']:.8f}", flush=True)
            _write_csv(destination / "history.csv", history)
            np.savez_compressed(destination / "model.npz", seed=seed, W=model.W, a=model.a, b=model.b,
                                persistent_visible=model.persistent_visible)
            model.rng = np.random.default_rng(np.random.SeedSequence([seed, width, 2]))
            samples = model.sample(n_samples, steps=gibbs_steps)
            _write_csv(destination / "samples.csv", [
                {"seed": seed, "n_hidden": width, "sample": index,
                 **{f"pixel_{pixel:03d}": int(value) for pixel, value in enumerate(sample)}}
                for index, sample in enumerate(samples)
            ])
            _save_grid(samples, destination / "samples.png",
                       f"Binary RBM | hidden={width} | seed={seed} | {gibbs_steps} Gibbs steps")
            config = {"seed": seed, "dataset": "Phase 2 NOVER 10x10 templates mapped (spin+1)/2",
                      "letters": list(LETTERS), "n_visible": 100, "n_hidden": width,
                      "samples_per_letter": samples_per_letter, "flip_probability": 0.05,
                      "observed_flip_fraction": observed_flip_fraction, "sampler": "PCD-10",
                      "learning_rate": 0.01, "epochs": epochs, "batch_size": batch_size,
                      "n_generated": n_samples, "generation_gibbs_steps": gibbs_steps,
                      "initialization_weight_std": 0.01, "initialization_bias": 0.0,
                      "data_seed_sequence": [seed, 0], "training_seed_sequence": [seed, width, 1],
                      "generation_seed_sequence": [seed, width, 2],
                      "reconstruction_definition": "mean((v-sigmoid(a+sigmoid(b+v@W)@W.T))**2)",
                      "metric_scope": "training augmentation and clean templates; no held-out evaluation",
                      "numpy_version": np.__version__}
            metrics = {"seed": seed, "n_hidden": width, "epochs": epochs,
                       "initial_train_reconstruction_mse": initial_error,
                       "train_reconstruction_mse": history[-1]["reconstruction_mse"],
                       "clean_reconstruction_mse": history[-1]["clean_reconstruction_mse"]}
            (destination / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
            (destination / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
            runs.append(metrics)
            print(f"Saved {destination.relative_to(ROOT)}", flush=True)

    _write_csv(output_dir / "runs.csv", runs)
    summary = []
    for width in hidden_sizes:
        selected = [row for row in runs if row["n_hidden"] == width]
        row = {"seed": ";".join(map(str, seeds)), "n_seeds": len(seeds), "n_hidden": width, "epochs": epochs}
        for metric in ("initial_train_reconstruction_mse", "train_reconstruction_mse", "clean_reconstruction_mse"):
            values = np.array([record[metric] for record in selected])
            row[f"{metric}_mean"] = float(values.mean())
            row[f"{metric}_sem"] = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else ""
        summary.append(row)
        sem = row["train_reconstruction_mse_sem"]
        sem_text = f"{sem:.8f}" if sem != "" else "undefined (one seed)"
        print(f"hidden={width}: train reconstruction MSE = {row['train_reconstruction_mse_mean']:.8f} "
              f"+/- {sem_text}", flush=True)
    _write_csv(output_dir / "summary.csv", summary)
    return runs


def main() -> None:
    """Parse the reproducible experiment grid and run it."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--hidden", type=int, nargs="+", default=[5, 10, 25])
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--samples-per-letter", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--n-samples", type=int, default=64)
    parser.add_argument("--gibbs-steps", type=int, default=1000)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "rbm")
    args = parser.parse_args()
    run_experiment(seeds=args.seed, hidden_sizes=args.hidden, epochs=args.epochs,
                   samples_per_letter=args.samples_per_letter, batch_size=args.batch_size,
                   n_samples=args.n_samples, gibbs_steps=args.gibbs_steps, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
