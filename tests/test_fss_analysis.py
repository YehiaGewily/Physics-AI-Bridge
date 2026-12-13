"""Exact checks for the Part 1 finite-size-scaling error analysis (Prompt 0.6).

1. Synthetic peaks chi_max = L^1.75 * (1 + 2% noise) must give gamma/nu = 1.75 +/- 0.05.
2. Synthetic pseudo-critical temperatures T(L) = Tc + a/L + noise must give Tc back.
3. The parabolic peak finder is exact on an exact parabola.
4. The engine the FSS run actually uses (spin-equilibrium IsingSimulation, not the
   ising_simulation package tested in test_ising_exact.py) matches exact enumeration on L=4.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "spin-equilibrium"))

import ising_fss_analyze  # noqa: E402
from core.ising_model import IsingSimulation  # noqa: E402
from test_ising_exact import _block_mean_se, _exact_L4_averages  # noqa: E402

LS = np.array([16, 32, 48, 64, 96])
N_REP = 8


def test_gamma_over_nu_recovered_from_synthetic_peaks():
    """chi_max(L, r) = L^1.75 * (1 + 0.02 * N(0,1)), 8 replicas per L -> 1.75 +/- 0.05."""
    rng = np.random.default_rng(0)
    heights = {int(L): L ** 1.75 * (1.0 + 0.02 * rng.standard_normal(N_REP)) for L in LS}
    value = ising_fss_analyze.fit_gamma_over_nu(LS, heights)
    err = ising_fss_analyze.bootstrap_std(LS, heights, ising_fss_analyze.fit_gamma_over_nu, n_boot=1000,
                                    rng=np.random.default_rng(1))
    print(f"synthetic gamma/nu = {value:.4f} +/- {err:.4f} (exact 1.75)")
    assert abs(value - 1.75) < 0.05
    assert 0 < err < 0.05


def test_tc_recovered_from_synthetic_pseudocritical_temperatures():
    """T(L, r) = 2.2692 + 0.4/L + N(0, 0.002): the nu=1 extrapolation returns Tc within 4 bootstrap SE."""
    rng = np.random.default_rng(2)
    tc_true = 2.2692
    tpeaks = {int(L): tc_true + 0.4 / L + 0.002 * rng.standard_normal(N_REP) for L in LS}
    value = ising_fss_analyze.fit_tc(LS, tpeaks)
    err = ising_fss_analyze.bootstrap_std(LS, tpeaks, ising_fss_analyze.fit_tc, n_boot=1000,
                                    rng=np.random.default_rng(3))
    print(f"synthetic Tc = {value:.5f} +/- {err:.5f} (exact {tc_true})")
    assert abs(value - tc_true) < 4 * err
    assert err < 0.01


def test_wls_line_is_exact_on_a_line():
    x = np.array([1.0, 2.0, 3.0, 5.0])
    slope, intercept = ising_fss_analyze.wls_line(x, 0.5 - 2.0 * x, np.array([1.0, 0.1, 2.0, 0.5]))
    assert slope == pytest.approx(-2.0, abs=1e-12)
    assert intercept == pytest.approx(0.5, abs=1e-12)


def test_parabolic_peak_is_exact_on_a_parabola():
    T = np.linspace(2.15, 2.40, 26)
    Y = 5.0 - 30.0 * (T - 2.3037) ** 2
    t_peak, y_peak = ising_fss_analyze.parabolic_fit_peak(T, Y)
    assert t_peak == pytest.approx(2.3037, abs=1e-9)
    assert y_peak == pytest.approx(5.0, abs=1e-9)


@pytest.mark.parametrize("T", [2.0, 3.0])
def test_fss_engine_matches_exact_enumeration_L4(T):
    """IsingSimulation (used by ising_fss_run.py) on L=4: <|m|> and <e> within 4 blocking SEs of
    exact enumeration. 20,000 measured sweeps after 2,000 burn-in, blocks of 500."""
    exact_absm, exact_e = _exact_L4_averages(T)
    np.random.seed(2025)
    sim = IsingSimulation(size=4, temperature=T)
    sim.metropolis_step(steps_per_sweep=2_000)
    absm, e = np.empty(20_000), np.empty(20_000)
    for k in range(20_000):
        sim.metropolis_step(steps_per_sweep=1)
        absm[k] = abs(sim.magnetization) / 16
        e[k] = sim.energy() / 16
    for name, series, exact in (("<|m|>", absm, exact_absm), ("<e>", e, exact_e)):
        est, se = _block_mean_se(series)
        print(f"IsingSimulation L=4 T={T}: {name} exact={exact:.6f} estimate={est:.6f} SE={se:.6f}")
        assert abs(est - exact) < 4.0 * se
