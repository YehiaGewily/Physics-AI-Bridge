"""Translate result paths recorded before the 2026-12-13 folder rename.

Run manifests and reports written by earlier runs store paths such as ``results/step4/armA/...``.
They are raw provenance records and stay as written; code that opens a stored path passes it
through :func:`resolve_result_path` first.
"""
from __future__ import annotations

from pathlib import PurePosixPath

# (old prefix, new prefix); a more specific prefix comes before any prefix it extends.
LEGACY_RESULT_PREFIXES: tuple[tuple[str, str], ...] = (
    ("results/step4/diagnostics/armA_threshold_sensitivity",
     "results/diffusion/diagnostics/gaussian_mixture_threshold_sensitivity"),
    ("results/step4/diagnostics/armB_tS_offset", "results/diffusion/diagnostics/emnist_pairs_tS_offset"),
    ("results/step4/armA", "results/diffusion/gaussian_mixture"),
    ("results/step4/armB", "results/diffusion/emnist_pairs"),
    ("results/step4/gate1", "results/diffusion/speciation_check"),
    ("results/step4/gate2", "results/diffusion/baseline_check"),
    ("results/step4", "results/diffusion"),
    ("results/step2", "results/diffusion/emnist_pair_selection"),
    ("results/phase1", "results/ising/fss_replicas"),
)


def resolve_result_path(path: str | PurePosixPath) -> PurePosixPath:
    """Return ``path`` (relative to the repository root) with a legacy results prefix replaced.

    Matching is on whole path components, so ``results/step40`` is left alone. Paths that are
    already new, or were never renamed, come back unchanged.
    """
    text = str(path).replace("\\", "/")
    for old, new in LEGACY_RESULT_PREFIXES:
        if text == old or text.startswith(old + "/"):
            return PurePosixPath(new + text[len(old):])
    return PurePosixPath(text)
