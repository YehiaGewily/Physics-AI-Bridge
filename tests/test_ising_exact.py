"""Exact-result tests for Phase 1 (2D Ising model, J = 1, k_B = 1).

Every expected value is a closed form (Onsager), an enumeration done inside this
file (L = 4, all 2**16 states), or a brute-force energy difference computed from
``IsingLattice.energy``. Nothing is compared against stored output of earlier runs.

Randomness: ``MetropolisEngine`` and ``IsingLattice`` draw from the global numpy
RNG, so each test calls ``np.random.seed(seed)`` before using them. Randomness
that belongs to the test itself uses ``np.random.default_rng(seed)``.
"""
from __future__ import annotations

import numpy as np
import pytest

from ising_simulation.ising.core import IsingLattice
from ising_simulation.ising.simulation import MetropolisEngine

BLOCK = 500  # sweeps per block for the blocking error estimate


# --------------------------------------------------------------------------- helpers
def _block_mean_se(x: np.ndarray, block: int = BLOCK) -> tuple[float, float]:
    """Mean and standard error of a correlated series, by blocking.

    The series is cut into non-overlapping blocks of ``block`` sweeps; the SE is
    std(block means, ddof=1) / sqrt(n_blocks).
    """
    n_blocks = len(x) // block
    means = np.asarray(x[: n_blocks * block], dtype=float).reshape(n_blocks, block).mean(axis=1)
    return float(means.mean()), float(means.std(ddof=1) / np.sqrt(n_blocks))


def _all_states_L4() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Enumerate all 2**16 states of the 4x4 periodic lattice.

    Returns spins (65536, 4, 4) as int8, total energies E = -sum_<ij> s_i s_j
    (J = 1, B = 0) and total magnetizations M = sum_i s_i.

    Energies use the bond formula with one 'right' and one 'down' bond per site,
    which counts each of the 2N = 32 bonds of the periodic 4x4 lattice exactly once.
    This is written independently of ``IsingLattice.energy``.
    """
    n_sites = 16
    bits = (np.arange(2 ** n_sites)[:, None] >> np.arange(n_sites)) & 1
    spins = (2 * bits - 1).astype(np.int8).reshape(-1, 4, 4)
    s = spins.astype(np.int64)
    bonds = s * np.roll(s, 1, axis=1) + s * np.roll(s, 1, axis=2)
    energy = -bonds.sum(axis=(1, 2)).astype(float)
    magnetization = s.sum(axis=(1, 2)).astype(float)
    return spins, energy, magnetization


def _exact_L4_averages(T: float) -> tuple[float, float]:
    """Exact <|m|> and <e> per spin of the 4x4 periodic Ising model at temperature T."""
    _, energy, magnetization = _all_states_L4()
    log_w = -energy / T
    w = np.exp(log_w - log_w.max())
    w /= w.sum()
    n_sites = 16
    return float((w * np.abs(magnetization)).sum() / n_sites), float((w * energy).sum() / n_sites)


def _onsager_m(T: float, J: float = 1.0) -> float:
    """Onsager spontaneous magnetization (1 - sinh(2*beta*J)^-4)^(1/8), beta = 1/T."""
    return float((1.0 - np.sinh(2.0 * J / T) ** -4) ** 0.125)


def _abs_m_series(L: int, T: float, start: str, n_burn: int, n_meas: int, seed: int) -> np.ndarray:
    """|m| per spin after each sweep of the Metropolis engine."""
    np.random.seed(seed)
    lattice = IsingLattice(L, T, initial_state=start)
    engine = MetropolisEngine(lattice)
    engine.step(n_burn)
    out = np.empty(n_meas)
    for k in range(n_meas):
        engine.step(1)
        out[k] = abs(lattice.magnetization) / L ** 2
    return out


# --------------------------------------------------------------------------- 1. ground state
def test_ground_state_energy_and_magnetization():
    """L=8, all spins +1, J=1, B=0: e = -2 per spin and m = 1 per spin, exactly."""
    L = 8
    lattice = IsingLattice(L, T=1.0, J=1.0, B=0.0, initial_state="cold")
    assert lattice.energy() / L ** 2 == -2.0
    assert lattice.magnetization / L ** 2 == 1.0


# --------------------------------------------------------------------------- 2. exact small system
def test_enumeration_matches_lattice_energy():
    """The enumerated energies agree with IsingLattice.energy() on 300 random 4x4 states.

    This ties the reference used in the next test to the code under test: the bond
    formula above and ``IsingLattice.energy`` are two independent implementations.
    """
    spins, energy, _ = _all_states_L4()
    rng = np.random.default_rng(0)
    lattice = IsingLattice(4, T=2.0, initial_state="cold")
    for k in rng.integers(0, len(spins), size=300):
        lattice.grid = spins[k].copy()
        assert lattice.energy() == energy[k]
    # Boundary states: all up / all down are the two ground states with e = -2.
    assert energy[(2 ** 16) - 1] == -32.0 and energy[0] == -32.0


@pytest.mark.parametrize("T", [2.0, 3.0])
def test_metropolis_matches_exact_enumeration_L4(T):
    """Metropolis <|m|> and <e> on L=4 agree with exact enumeration within 4 blocking SEs.

    20,000 measured sweeps after 2,000 burn-in; blocks of 500 sweeps (40 blocks).
    """
    exact_absm, exact_e = _exact_L4_averages(T)

    np.random.seed(2024)
    lattice = IsingLattice(4, T, initial_state="random")
    engine = MetropolisEngine(lattice)
    engine.step(2_000)
    n_meas = 20_000
    absm = np.empty(n_meas)
    e = np.empty(n_meas)
    for k in range(n_meas):
        engine.step(1)
        absm[k] = abs(lattice.magnetization) / 16
        e[k] = lattice.energy() / 16

    for name, series, exact in (("<|m|>", absm, exact_absm), ("<e>", e, exact_e)):
        est, se = _block_mean_se(series)
        print(f"L=4 T={T}: {name} exact={exact:.6f} estimate={est:.6f} SE={se:.6f} "
              f"|diff|/SE={abs(est - exact) / se:.2f}")
        assert abs(est - exact) < 4.0 * se, f"{name} at T={T}: {est} vs exact {exact} (SE {se})"


# --------------------------------------------------------------------------- 3. Onsager (slow)
@pytest.mark.slow
def test_onsager_spontaneous_magnetization_below_Tc():
    """L=32, T=1.5: <|m|> within 1% of Onsager (1 - sinh(2/T)^-4)^(1/8)."""
    L, T = 32, 1.5
    absm = _abs_m_series(L, T, start="cold", n_burn=2_000, n_meas=10_000, seed=11)
    est, se = _block_mean_se(absm)
    exact = _onsager_m(T)
    rel = abs(est - exact) / exact
    print(f"L={L} T={T}: Onsager m={exact:.6f} estimate={est:.6f} SE={se:.6f} rel.err={rel:.4%}")
    assert rel < 0.01


@pytest.mark.slow
def test_no_spontaneous_magnetization_above_Tc():
    """L=32, T=3.5: <|m|> < 0.1 (paramagnet; only finite-size fluctuations remain)."""
    L, T = 32, 3.5
    absm = _abs_m_series(L, T, start="random", n_burn=2_000, n_meas=10_000, seed=12)
    est, se = _block_mean_se(absm)
    print(f"L={L} T={T}: <|m|>={est:.6f} SE={se:.6f}")
    assert est < 0.1


# --------------------------------------------------------------------------- 4. detailed balance
@pytest.mark.parametrize("T,B", [(2.0, 0.0), (1.5, 0.5)])
def test_metropolis_acceptance_probability(T, B):
    """Single-spin flip frequency equals min(1, exp(-dE/T)).

    The engine has no stand-alone acceptance function (the rule is inline in
    ``_update_subgrid``), so this measures flip statistics of single spins in a
    fixed environment. For a fixed 8x8 configuration, ``dE`` of every even-sublattice
    site is computed by brute force (flip the spin, recompute ``IsingLattice.energy``,
    subtract). ``_update_subgrid(mask_even)`` is then called 4,000 times from that same
    configuration, giving 32 sites x 4,000 = 128,000 independent flip trials. Sites
    are pooled by their exact dE. Classes with dE <= 0 must flip every time; the others
    must match exp(-dE/T) within 4 binomial standard errors.

    Odd sites must never change during an even-sublattice update.
    """
    L, n_calls = 8, 4_000
    rng = np.random.default_rng(2024)
    base = rng.choice(np.array([-1, 1], dtype=np.int8), size=(L, L))

    np.random.seed(7)
    lattice = IsingLattice(L, T, J=1.0, B=B, initial_state="cold")
    engine = MetropolisEngine(lattice)
    even, odd = lattice.mask_even, lattice.mask_odd

    # Brute-force dE for each even site, independent of the engine's formula.
    lattice.grid = base.copy()
    e0 = lattice.energy()
    sites = np.argwhere(even)  # row-major, the same order as boolean indexing grid[even]
    dE = np.empty(len(sites))
    for n, (i, j) in enumerate(sites):
        g = base.copy()
        g[i, j] *= -1
        lattice.grid = g
        dE[n] = lattice.energy() - e0

    flips = np.zeros(len(sites))
    odd_changed = 0
    for _ in range(n_calls):
        lattice.grid = base.copy()
        engine._update_subgrid(even)
        flips += (lattice.grid != base)[even]
        odd_changed += int(np.count_nonzero(lattice.grid[odd] != base[odd]))
    assert odd_changed == 0, "an even-sublattice update changed odd-sublattice spins"

    classes = np.unique(np.round(dE, 9))
    print(f"T={T} B={B}: dE classes present = {classes.tolist()}; "
          f"{len(sites) * n_calls} trials")
    assert len(classes) >= 4, "test configuration does not cover enough dE values"
    assert (classes > 0).any() and (classes <= 0).any()

    for c in classes:
        sel = np.round(dE, 9) == c
        n_trials = int(sel.sum()) * n_calls
        k = float(flips[sel].sum())
        p = min(1.0, float(np.exp(-c / T)))
        if p == 1.0:
            assert k == n_trials, f"dE={c}: expected every flip accepted, got {k}/{n_trials}"
        else:
            se = np.sqrt(p * (1.0 - p) / n_trials)
            print(f"  dE={c:+.3f}: p_exact={p:.5f} measured={k / n_trials:.5f} "
                  f"SE={se:.5f} n={n_trials}")
            assert abs(k / n_trials - p) < 4.0 * se
