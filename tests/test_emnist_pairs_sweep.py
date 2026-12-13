"""Exact tests for the Letters grid driver (Prompt 4.9).

Expected values are closed forms, set-partition identities, or the archived E/R pilot
(results/diffusion/emnist_pairs/pilot_E_R_K256_seed0), which used the approved Letters evaluation recipe.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.diffusion_sweep import (
    ArmBConfig, armB_run_identity, armB_runs, existing_run_status, load_armB_config,
    pooled_within_class_variance_labeled, projected_seconds, shard_runs,
)

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "results/diffusion/emnist_pairs/pilot_E_R_K256_seed0"


def _grid_values() -> dict:
    return asdict(load_armB_config(ROOT / "configs/emnist_pairs.yaml"))


def test_armB_grid_config_keeps_the_approved_pilot_recipe():
    cfg = load_armB_config(ROOT / "configs/emnist_pairs.yaml")
    pilot = json.loads((PILOT / "pilot_report.json").read_text())
    trained = json.loads((PILOT / "config.json").read_text())
    assert cfg.arm == "B" and cfg.pairs == ["O/V", "T/X", "E/R"] and cfg.seeds == [0, 1, 2]
    assert (cfg.batch_size, cfg.lr) == (trained["batch_size"], trained["lr"])
    assert (cfg.grid_N, cfg.n_gen, cfg.n_base, cfg.n_clone_times, cfg.inference_chunk_size) == (
        pilot["grid_N"], pilot["n_gen"], pilot["n_base"], pilot["n_clone_times"], pilot["inference_chunk_size"])
    assert len(armB_runs(cfg)) == len(cfg.pairs) * len(cfg.seeds) * len(cfg.K)


def test_armB_probe_runs_are_grid_runs_with_the_same_recipe():
    grid = load_armB_config(ROOT / "configs/emnist_pairs.yaml")
    probe = load_armB_config(ROOT / "configs/emnist_pairs_probe.yaml")
    recipe = lambda c: {k: v for k, v in asdict(c).items() if k not in ("pairs", "seeds", "K", "output")}
    assert recipe(probe) == recipe(grid)
    grid_keys = {(r["pair"], r["seed"], r["K"]) for r in armB_runs(grid)}
    assert {(r["pair"], r["seed"], r["K"]) for r in armB_runs(probe)} <= grid_keys
    assert probe.output != grid.output


@pytest.mark.parametrize("change", [
    {"pairs": ["O/V", "A/B"]},                       # pair not in configs/emnist_pairs_letters.yaml
    {"K": [64, 255]},                                # K must be even (K/2 images per class)
    {"K": [64, 64]},                                 # duplicate K
    {"seeds": [0, 0]},                               # duplicate seed
    {"seeds": [-1]},                                 # negative seed
    {"steps": 0},                                    # no training
    {"n_clone_times": 30},                           # evaluation recipe differs from the pilot
    {"lr": 3e-4},                                    # training recipe differs from the pilot
    {"output": "results/diffusion/gaussian_mixture/grid"},           # outside results/diffusion/emnist_pairs
    {"output": "results/diffusion/emnist_pairs/pilot_E_R_K256_seed0"},  # would mix with the pilot
    {"arm": "A"},
])
def test_armB_config_rejects_invalid_values(change):
    with pytest.raises(ValueError):
        ArmBConfig(**(_grid_values() | change))


def test_armB_runs_are_seed_major_and_shards_partition_them_exactly():
    cfg = ArmBConfig(**(_grid_values() | {"pairs": ["O/V", "E/R"], "seeds": [0, 1], "K": [64, 4096]}))
    runs = armB_runs(cfg)
    assert [(r["seed"], r["pair"], r["K"]) for r in runs] == [
        (0, "O/V", 64), (0, "O/V", 4096), (0, "E/R", 64), (0, "E/R", 4096),
        (1, "O/V", 64), (1, "O/V", 4096), (1, "E/R", 64), (1, "E/R", 4096)]
    assert runs[2]["pair_dir"] == "E_R"
    grid = armB_runs(load_armB_config(ROOT / "configs/emnist_pairs.yaml"))
    for count in (1, 2, 3, 4):
        shards = [shard_runs(grid, index, count) for index in range(count)]
        keys = [(r["pair"], r["seed"], r["K"]) for shard in shards for r in shard]
        assert sorted(keys) == sorted((r["pair"], r["seed"], r["K"]) for r in grid)
        assert len(keys) == len(set(keys))
        assert max(map(len, shards)) - min(map(len, shards)) <= 1
    with pytest.raises(ValueError):
        shard_runs(grid, 2, 2)


def test_run_identity_depends_on_the_run_recipe_only():
    cfg = load_armB_config(ROOT / "configs/emnist_pairs.yaml")
    base = dict(pair="E/R", seed=0, K=256, data_sha256="a" * 64, classifier_sha256="b" * 64,
                source_sha256={"x.py": "c" * 64})
    digest = armB_run_identity(cfg, **base)["config_hash"]
    assert armB_run_identity(cfg, **base)["config_hash"] == digest
    # Changing the grid lists or the output folder must not invalidate finished runs.
    wider = ArmBConfig(**(asdict(cfg) | {"K": cfg.K + [2048], "output": "results/diffusion/emnist_pairs/other"}))
    assert armB_run_identity(wider, **base)["config_hash"] == digest
    for key, value in [("pair", "O/V"), ("seed", 1), ("K", 512), ("data_sha256", "d" * 64),
                       ("classifier_sha256", "e" * 64), ("source_sha256", {"x.py": "f" * 64})]:
        assert armB_run_identity(cfg, **(base | {key: value}))["config_hash"] != digest
    longer = ArmBConfig(**(asdict(cfg) | {"steps": cfg.steps + 1}))
    assert armB_run_identity(longer, **base)["config_hash"] != digest


def test_existing_run_status_resumes_only_identical_runs(tmp_path):
    assert existing_run_status(tmp_path / "missing", "h") == "todo"
    run = tmp_path / "run"
    run.mkdir()
    assert existing_run_status(run, "h") == "todo"
    (run / "metrics.json").write_text(json.dumps({"config_hash": "h"}))
    assert existing_run_status(run, "h") == "done"
    with pytest.raises(ValueError):
        existing_run_status(run, "other")


def test_pooled_within_class_variance_labeled_is_exact():
    d = 3
    class0 = np.array([[1., 0., 0.], [-1., 0., 0.], [0., 2., 0.], [0., -2., 0.]]) + 10.
    class1 = np.array([[0., 0., 3.], [0., 0., -3.]]) - 4.
    x = np.concatenate([class0, class1])
    labels = np.array([0, 0, 0, 0, 1, 1])
    # Sum of squared deviations (1+1+4+4) + (9+9), divided by d * (n - number_of_classes).
    assert pooled_within_class_variance_labeled(x, labels) == pytest.approx(28 / (d * (6 - 2)), rel=0, abs=1e-15)
    # A class absent from the labels does not count towards the degrees of freedom.
    assert pooled_within_class_variance_labeled(class0, np.zeros(4, dtype=int)) == pytest.approx(10 / (d * 3), abs=1e-15)
    with pytest.raises(ValueError):
        pooled_within_class_variance_labeled(x[:2], np.array([0, 1]))  # no degrees of freedom left


def test_projected_seconds_is_runs_times_training_plus_evaluation():
    assert projected_seconds(3, steps=2000, seconds_per_1000_steps=10., evaluation_seconds=5.) == 75.
    assert projected_seconds(0, steps=2000, seconds_per_1000_steps=10., evaluation_seconds=5.) == 0.


def test_run_armB_trains_each_run_once_resumes_and_shards(tmp_path, monkeypatch):
    """Driver bookkeeping with stand-ins for data, training and evaluation (no GPU, temp folder)."""
    import hashlib
    from types import SimpleNamespace
    import experiments.diffusion_sweep as sweep

    cfg = ArmBConfig(**(_grid_values() | {"pairs": ["E/R"], "seeds": [0, 1], "K": [4, 8],
                                         "output": "results/diffusion/emnist_pairs/orchestration"}))
    rng = np.random.default_rng(0)
    images = rng.uniform(-1, 1, size=(20, 28, 28)).astype(np.float32)
    labels = np.repeat([0, 1], 10)
    trained_runs, evaluated = [], []

    def fake_train(subset, *, seed, steps, batch_size, lr, output_dir):
        output_dir.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256(np.ascontiguousarray(subset.reshape(-1, 784), dtype=np.float32).tobytes()).hexdigest()
        (output_dir / "config.json").write_text(json.dumps({"data_sha256": digest}))
        trained_runs.append((output_dir.name, steps))
        return {"ema": SimpleNamespace(model=SimpleNamespace(eval=lambda: "model")), "config_hash": "t",
                "benchmark": {"training_seconds": 1.0}}

    def fake_evaluate(model, subset, subset_labels, *, pair, K, seed, **kwargs):
        evaluated.append((pair, seed, K, len(subset), int(subset_labels.sum())))
        return {"pham_full_memorized_fraction": 1., "pham_full_spurious_fraction": 0.,
                "pham_full_generalized_fraction": 0., "variance": {"within_var_generated": .1}}

    monkeypatch.setattr(sweep, "ROOT", tmp_path)
    monkeypatch.setattr(sweep, "_armB_sources", lambda: {"x.py": "s" * 64})
    monkeypatch.setattr(sweep, "load_pair_reference", lambda name: {"classes": ["E", "R"], "classifier_sha256": "c" * 64})
    monkeypatch.setattr(sweep, "load_emnist_letters", lambda *a, **k: (images, labels, {}))
    monkeypatch.setattr(sweep, "train_image_score", fake_train)
    monkeypatch.setattr(sweep, "evaluate_armB_model", fake_evaluate)

    halves = [sweep.run_armB(cfg, index, 2) for index in (0, 1)]
    assert sorted(trained_runs) == [("seed0_K4", cfg.steps), ("seed0_K8", cfg.steps),
                                    ("seed1_K4", cfg.steps), ("seed1_K8", cfg.steps)]
    assert sorted(evaluated) == [("E/R", 0, 4, 4, 2), ("E/R", 0, 8, 8, 4), ("E/R", 1, 4, 4, 2), ("E/R", 1, 8, 8, 4)]
    assert [len(h["runs"]) for h in halves] == [2, 2]
    out = tmp_path / cfg.output
    for half, index in zip(halves, (0, 1)):
        on_disk = json.loads((out / f"run_manifest_shard{index}of2.json").read_text())
        assert on_disk["runs"] == half["runs"] and on_disk["seed"] == cfg.seed
    finished = json.loads((out / "E_R/seed1_K8/metrics.json").read_text())
    assert finished["master_seed"] == 0 and finished["identity"]["seed"] == 1 and finished["identity"]["K"] == 8
    assert not list(out.rglob("*.tmp"))
    # A second pass resumes everything and trains nothing.
    trained_runs.clear()
    evaluated.clear()
    again = sweep.run_armB(cfg, 0, 1)
    assert trained_runs == [] and evaluated == [] and len(again["runs"]) == 4


@pytest.mark.slow
@pytest.mark.skipif(not (PILOT / "model.pt").exists() or not torch.cuda.is_available(),
                    reason="needs the archived E/R pilot checkpoint and CUDA")
def test_armB_evaluation_reproduces_the_archived_pilot_exactly(tmp_path):
    """The grid's evaluation must be the approved pilot evaluation, sample for sample."""
    import hashlib
    from diffusion_memory.config import seed_everything
    from diffusion_memory.data import load_emnist_letters, subsample_balanced
    from diffusion_memory.models import UNetDenoiser
    from experiments.diffusion_sweep import evaluate_armB_model, load_pair_reference

    cfg = load_armB_config(ROOT / "configs/emnist_pairs.yaml")
    images, labels, _ = load_emnist_letters(["E", "R"], split="train", root=str(ROOT / "data/emnist"), download=False)
    subset, subset_labels = subsample_balanced(images, labels, 256, 0)
    trained_config = json.loads((PILOT / "config.json").read_text())
    assert hashlib.sha256(np.ascontiguousarray(subset.reshape(256, 784)).tobytes()).hexdigest() == trained_config["data_sha256"]
    # Read-only load of the pilot's EMA weights; nothing is written to the pilot folder.
    saved = torch.load(PILOT / "model.pt", map_location="cuda", weights_only=False)
    assert saved["config_hash"] == trained_config["config_hash"]
    model = UNetDenoiser().cuda()
    model.load_state_dict(saved["ema"])
    model.requires_grad_(False)  # as models.EMA builds its frozen sampling copy
    threads = torch.get_num_threads()
    try:
        seed_everything(0)
        torch.set_num_threads(1)  # the pilot evaluated with one thread (set inside train_image_score)
        report = evaluate_armB_model(model.eval(), subset, subset_labels, pair="E/R", K=256,
                                     seed=0, cfg=cfg, reference=load_pair_reference("E/R"), output_dir=tmp_path,
                                     population=images, population_labels=labels)
    finally:
        torch.set_num_threads(threads)
    saved = torch.load(PILOT / "samples.pt", weights_only=False)
    mine = torch.load(tmp_path / "samples.pt", weights_only=False)
    assert torch.equal(mine["samples"], saved["samples"])
    assert torch.equal(mine["confidence"], saved["confidence"])
    assert mine["labels_pham_full"] == saved["labels_pham_full"]
    assert mine["labels_provisional"] == saved["labels_provisional"]
    pilot = json.loads((PILOT / "pilot_report.json").read_text())
    for key in ("t_S_classifier", "t_half_classifier", "t_S_bootstrap", "t_C_distance", "t_C_same_nn",
                "collapse_sensitivity", "eps_ref", "tau_M", "tau_dup", "pham_full_memorized_count",
                "pham_full_spurious_count", "pham_full_generalized_count", "pham_prop4k_n",
                "pham_prop4k_memorized_count", "provisional_memorized_fraction"):
        assert json.loads(json.dumps(report[key])) == pilot[key], key
    assert {k: v["n_base"] for k, v in report["per_regime"].items()} == {k: v["n_base"] for k, v in pilot["per_regime"].items()}
    for regime, values in pilot["per_regime"].items():
        assert report["per_regime"][regime]["t_S_classifier"] == values["t_S_classifier"]
        assert report["per_regime"][regime]["t_C_distance"] == values["t_C_distance"]
