"""Exact checks for diffusion_memory.paths.resolve_result_path.

Run manifests written before the 2026-12-13 rename store paths such as results/step4/armA/rho0.5/seed0_K16.
Those records are raw provenance and are not edited; the loaders translate them to the renamed folders.
"""
from __future__ import annotations

from pathlib import PurePosixPath

import pytest

from diffusion_memory.paths import LEGACY_RESULT_PREFIXES, resolve_result_path


@pytest.mark.parametrize("old,new", [
    ("results/step4/armA/rho0.5/seed0_K16", "results/diffusion/gaussian_mixture/rho0.5/seed0_K16"),
    ("results/step4/armB/grid/O_V/seed1_K256", "results/diffusion/emnist_pairs/grid/O_V/seed1_K256"),
    ("results/step4/gate1/curves.csv", "results/diffusion/speciation_check/curves.csv"),
    ("results/step4/gate2/seed0_K16", "results/diffusion/baseline_check/seed0_K16"),
    ("results/step4/diagnostics/armA_threshold_sensitivity/controls.csv",
     "results/diffusion/diagnostics/gaussian_mixture_threshold_sensitivity/controls.csv"),
    ("results/step4/diagnostics/armB_tS_offset/per_run.csv",
     "results/diffusion/diagnostics/emnist_pairs_tS_offset/per_run.csv"),
    ("results/step4/diagnostics/shared_subspace_control/grid",
     "results/diffusion/diagnostics/shared_subspace_control/grid"),
    ("results/step4/analysis/numbers.tex", "results/diffusion/analysis/numbers.tex"),
    ("results/step4", "results/diffusion"),
    ("results/step2/emnist_pairs.csv", "results/diffusion/emnist_pair_selection/emnist_pairs.csv"),
    ("results/phase1/fss_errors.json", "results/ising/fss_replicas/fss_errors.json"),
])
def test_legacy_paths_map_to_renamed_folders(old, new):
    assert resolve_result_path(old) == PurePosixPath(new)


def test_windows_separators_are_accepted():
    assert resolve_result_path("results\\step4\\armA\\x") == PurePosixPath("results/diffusion/gaussian_mixture/x")


@pytest.mark.parametrize("path", [
    "results/diffusion/gaussian_mixture/rho0.5/seed0_K16",   # already new
    "results/hopfield/exp1_results.csv",                     # never renamed
    "results/step40/armA",                                   # prefix must match whole path components
    "results/step4armA",
])
def test_other_paths_are_unchanged(path):
    assert resolve_result_path(path) == PurePosixPath(path)


def test_resolution_is_idempotent():
    for old, _ in LEGACY_RESULT_PREFIXES:
        once = resolve_result_path(old + "/x")
        assert resolve_result_path(once) == once


def test_longest_prefix_wins():
    prefixes = [old for old, _ in LEGACY_RESULT_PREFIXES]
    assert prefixes == sorted(prefixes, key=lambda p: -p.count("/")) or all(
        not b.startswith(a + "/") for i, a in enumerate(prefixes) for b in prefixes[i + 1:])
