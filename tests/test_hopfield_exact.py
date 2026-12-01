"""Exact-result tests for Phase 2 (Hopfield network, spins +1/-1, N = 100).

``HopfieldNetwork.update``/``recall`` and ``corrupt_pattern`` draw from the global
numpy RNG, so each trial calls ``np.random.seed(seed)`` first. Randomness that
belongs to the test itself (random patterns, random start states) uses
``np.random.default_rng(seed)``.

Reference values:
  * one stored pattern, W = (xi xi^T - I)/N  ->  E(xi) = -(N - 1)/2 = -49.5 exactly;
  * a fixed point is a state with s_i = sign(h_i) for every i (checked with
    ``is_fixed_point``), never "the state did not change since the last check";
  * W symmetric with zero diagonal  ->  asynchronous updates never raise the energy.
"""
from __future__ import annotations

import numpy as np
import pytest

from ising_simulation.hopfield.core import HopfieldNetwork
from ising_simulation.hopfield.utils import corrupt_pattern, create_letter_pattern

N = 100


def _letters_net(letters: str) -> tuple[HopfieldNetwork, list[np.ndarray]]:
    patterns = [create_letter_pattern(c) for c in letters]
    return HopfieldNetwork(N).train(patterns), patterns


# --------------------------------------------------------------------------- 1. single pattern
@pytest.mark.parametrize("corruption", [0.10, 0.25, 0.40])
def test_single_pattern_recall_is_exact(corruption):
    """Letter 'N' alone: 20 seeds each at 10/25/40% corruption give Hamming distance 0
    to the stored pattern in 100% of trials, with final energy exactly -(N-1)/2."""
    xi = create_letter_pattern("N")
    net = HopfieldNetwork(N).train([xi])
    expected_energy = -(N - 1) / 2  # -49.5
    for seed in range(20):
        np.random.seed(seed)
        cue = corrupt_pattern(xi, corruption)
        assert np.count_nonzero(cue != xi) == round(N * corruption)  # corruption was applied
        out = net.recall(cue)
        assert np.count_nonzero(out != xi) == 0, f"corruption={corruption} seed={seed}"
        assert abs(net.compute_energy(out) - expected_energy) < 1e-9


@pytest.mark.parametrize("corruption", [0.60, 0.75, 0.90])
def test_single_pattern_recall_returns_inverted_pattern_above_half(corruption):
    """At 60%+ corruption the cue is closer to -xi, so recall returns -xi (Z2 symmetry),
    again at energy exactly -(N-1)/2."""
    xi = create_letter_pattern("N")
    net = HopfieldNetwork(N).train([xi])
    expected_energy = -(N - 1) / 2
    for seed in range(20):
        np.random.seed(seed)
        cue = corrupt_pattern(xi, corruption)
        assert np.count_nonzero(cue != xi) == round(N * corruption)
        out = net.recall(cue)
        assert np.count_nonzero(out != -xi) == 0, f"corruption={corruption} seed={seed}"
        assert abs(net.compute_energy(out) - expected_energy) < 1e-9


# --------------------------------------------------------------------------- 2. fixed points
@pytest.mark.parametrize("P", [1, 2, 3, 4, 5])
def test_stored_patterns_are_fixed_points_when_overlaps_small(P):
    """Random +/-1 patterns, N=100, P = 1..5. For 20 seeded pattern sets whose pairwise
    overlaps |xi_a . xi_b| / N are all below 0.3, every stored pattern is a fixed point.

    The overlap bound alone does not strictly guarantee stability (worst-case cross-talk
    is (P-1)*(0.3 + 1/N), which exceeds the signal (N-1)/N for P = 5), so the test also
    checks the typical-case claim; the pattern sets are built from a seeded rng and
    resampled until the overlap condition holds.
    """
    for seed in range(20):
        rng = np.random.default_rng(1000 * P + seed)
        for _ in range(10_000):
            X = rng.choice(np.array([-1, 1], dtype=np.int8), size=(P, N))
            overlaps = np.abs(X.astype(int) @ X.astype(int).T) / N
            np.fill_diagonal(overlaps, 0.0)
            if overlaps.max() < 0.3:
                break
        else:  # pragma: no cover
            pytest.fail("could not draw a pattern set with all overlaps < 0.3")
        net = HopfieldNetwork(N).train(list(X))
        for a in range(P):
            assert net.is_fixed_point(X[a]), f"P={P} seed={seed} pattern {a}"


def test_is_fixed_point_discriminates():
    """Control for the checks above: a 25%-corrupted cue is NOT a fixed point."""
    xi = create_letter_pattern("N")
    net = HopfieldNetwork(N).train([xi])
    assert net.is_fixed_point(xi)
    assert net.is_fixed_point(-xi)
    np.random.seed(0)
    assert not net.is_fixed_point(corrupt_pattern(xi, 0.25))


# --------------------------------------------------------------------------- 3. energy monotone
def test_energy_never_increases_under_async_updates():
    """Five letters (N,O,V,E,R), 10 random start states. After each single async update the
    energy is recorded; it never rises by more than 1e-12, and it does fall overall."""
    net, _ = _letters_net("NOVER")
    n_updates = 20 * N
    strict_decreases = 0
    for seed in range(10):
        np.random.seed(seed)
        rng = np.random.default_rng(seed)
        state = rng.choice(np.array([-1, 1], dtype=np.int8), size=N)
        e_start = e_prev = net.compute_energy(state)
        worst_increase = -np.inf
        for _ in range(n_updates):
            net.update(state, mode="async")
            e_now = net.compute_energy(state)
            worst_increase = max(worst_increase, e_now - e_prev)
            if e_now < e_prev - 1e-12:
                strict_decreases += 1
            e_prev = e_now
        assert worst_increase <= 1e-12, f"seed={seed}: energy rose by {worst_increase}"
        assert e_prev < e_start, f"seed={seed}: energy did not decrease at all"
    assert strict_decreases > 0


# --------------------------------------------------------------------------- 4. regression
def test_recall_returns_true_fixed_point_N_O_V_25pct():
    """Regression for the Phase 2 bug (recall stopped when a window of N random updates
    changed nothing, which misses ~37% of neurons). Letters N, O, V stored; 200 seeded
    trials at 25% corruption; the state returned by recall() must satisfy
    is_fixed_point(state) in 100% of trials. Comparing with the previous state is the bug.
    """
    net, patterns = _letters_net("NOV")
    n_trials = 200
    not_fixed_before = 0
    not_fixed_after = []
    for trial in range(n_trials):
        np.random.seed(trial)
        xi = patterns[trial % 3]
        cue = corrupt_pattern(xi, 0.25)
        not_fixed_before += int(not net.is_fixed_point(cue))
        out = net.recall(cue)
        if not net.is_fixed_point(out):
            not_fixed_after.append(trial)
    print(f"cues that were not fixed points: {not_fixed_before}/{n_trials}; "
          f"recalls ending off a fixed point: {len(not_fixed_after)}/{n_trials}")
    assert not_fixed_before >= 0.95 * n_trials, "cues were already fixed points: test is vacuous"
    assert not_fixed_after == [], f"recall stopped at a non-fixed point in trials {not_fixed_after}"


# --------------------------------------------------------------------------- 5. capacity (slow)
def _mean_final_overlap(N_: int, P: int, corruption: float, n_trials: int, seed0: int) -> float:
    """Mean overlap (s . xi^1)/N of the recalled state with the pattern the cue came from."""
    overlaps = []
    for trial in range(n_trials):
        rng = np.random.default_rng(seed0 + trial)
        X = rng.choice(np.array([-1, 1], dtype=np.int8), size=(P, N_))
        net = HopfieldNetwork(N_).train(list(X))
        np.random.seed(seed0 + trial)
        out = net.recall(corrupt_pattern(X[0], corruption))
        overlaps.append(float(out.astype(int) @ X[0].astype(int)) / N_)
    return float(np.mean(overlaps))


@pytest.mark.slow
def test_capacity_sanity_N200():
    """Random patterns, N=200, 10% corruption, 50 trials each: well below capacity
    (P/N = 0.05) the mean final overlap exceeds 0.97; beyond the Amit-Gutfreund-Sompolinsky
    limit 0.138 (P/N = 0.25) it is below 0.9."""
    N_ = 200
    low = _mean_final_overlap(N_, P=10, corruption=0.10, n_trials=50, seed0=5_000)
    high = _mean_final_overlap(N_, P=50, corruption=0.10, n_trials=50, seed0=6_000)
    print(f"N={N_}: P/N=0.05 mean overlap={low:.4f}; P/N=0.25 mean overlap={high:.4f}")
    assert low > 0.97
    assert high < 0.9
