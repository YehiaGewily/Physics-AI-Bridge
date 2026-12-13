"""Exact-result tests for experiments/teaching_denseam.py (Prompt 5.7, dense associative memory).

Model (Krotov-Hopfield): E(sigma) = -sum_mu F(xi^mu . sigma), F(x) = x^n, spins +1/-1.
Asynchronous rule (polynomial form, also for odd n; for n = 3 this is the literature's convention):
    sigma_i <- sign( sum_mu [F(xi^mu . sigma^(i+)) - F(xi^mu . sigma^(i-))] ),  tie -> keep sigma_i.

Reference results:
  * the rule picks the lower-energy of the two states differing in spin i  ->  E never increases;
  * Sylvester-Hadamard rows are mutually orthogonal: sigma = xi^0 has m_0 = N, m_mu = 0, so the field
    at spin i is positive iff N-1 beats the cross-talk (P-1)*..., and every pattern is a fixed point;
  * n = 2: E_dense = -sum_mu (xi.sigma)^2 = -sigma^T W sigma = 2 E_Hopfield(W incl. diagonal)
    = 2 E_Hopfield(W with zero diagonal) - N*P  (the diagonal gives sum_mu sum_i xi_i^2 sigma_i^2 = N*P).
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.linalg import hadamard


def _rand_patterns(P: int, N: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).choice(np.array([-1, 1], dtype=np.int64), size=(P, N))


# ------------------------------------------------------------------ 1. energy never increases
@pytest.mark.parametrize("n", [2, 3, 4])
def test_energy_never_increases_under_each_single_spin_update(n):
    from experiments.teaching_denseam import energy, update_spin
    N, P = 40, 12
    for seed in range(5):
        rng = np.random.default_rng(seed)
        xi = _rand_patterns(P, N, 100 + seed)
        sigma = rng.choice(np.array([-1, 1], dtype=np.int64), size=N)
        e = energy(xi, sigma, n)
        n_changes = 0
        for sweep in range(4):
            for i in rng.permutation(N):
                before = sigma.copy()
                update_spin(xi, sigma, int(i), n)
                e_new = energy(xi, sigma, n)
                assert e_new <= e, f"n={n} seed={seed}: energy rose {e} -> {e_new} at spin {i}"
                if not np.array_equal(before, sigma):
                    n_changes += 1
                    assert e_new < e  # a flip only happens when it strictly lowers the energy
                e = e_new
        assert n_changes > 0  # the check above was not vacuous


def test_update_spin_matches_the_polynomial_rule_by_brute_force():
    from experiments.teaching_denseam import update_spin
    N, P = 12, 5
    xi = _rand_patterns(P, N, 7)
    rng = np.random.default_rng(8)
    for n in (2, 3, 4):
        for _ in range(30):
            sigma = rng.choice(np.array([-1, 1], dtype=np.int64), size=N)
            i = int(rng.integers(N))
            plus, minus = sigma.copy(), sigma.copy()
            plus[i], minus[i] = 1, -1
            field = int(np.sum((xi @ plus) ** n - (xi @ minus) ** n))
            expected = sigma[i] if field == 0 else (1 if field > 0 else -1)
            out = sigma.copy()
            update_spin(xi, out, i, n)
            assert out[i] == expected
            assert np.array_equal(np.delete(out, i), np.delete(sigma, i))


# ------------------------------------------------------------------ 2. orthogonal patterns
@pytest.mark.parametrize("n", [2, 3, 4])
@pytest.mark.parametrize("P", [1, 2, 4, 8, 16, 32])
def test_orthogonal_hadamard_patterns_are_fixed_points(n, P):
    from experiments.teaching_denseam import is_fixed_point
    H = hadamard(64).astype(np.int64)
    xi = H[1:P + 1]  # skip the all-ones row
    assert np.array_equal(xi @ xi.T, 64 * np.eye(P, dtype=np.int64))
    for mu in range(P):
        assert is_fixed_point(xi, xi[mu], n), f"n={n} P={P} mu={mu}"


@pytest.mark.parametrize("n", [2, 3, 4])
def test_orthogonal_patterns_with_4_of_64_flips_are_recovered_exactly(n):
    from experiments.teaching_denseam import run_to_convergence
    H = hadamard(64).astype(np.int64)
    P, k = 4, 4
    xi = H[1:P + 1]
    for mu in range(P):
        for seed in range(5):
            rng = np.random.default_rng(10 * mu + seed)
            cue = xi[mu].copy()
            cue[rng.choice(64, k, replace=False)] *= -1
            assert np.count_nonzero(cue != xi[mu]) == k
            out, converged, _ = run_to_convergence(xi, cue, n, rng)
            assert converged
            assert np.array_equal(out, xi[mu]), f"n={n} mu={mu} seed={seed}"


# ------------------------------------------------------------------ 3. n = 2 is the Hebbian Hopfield model
def test_n2_energy_equals_hebbian_hopfield_energy_up_to_known_constant():
    from experiments.teaching_denseam import energy
    from ising_simulation.hopfield.core import HopfieldNetwork
    N, P = 30, 6
    xi = _rand_patterns(P, N, 3)
    W_full = (xi.T @ xi).astype(float)  # sum_mu xi xi^T, diagonal included (= P on the diagonal)
    W_off = W_full - np.diag(np.diag(W_full))
    net = HopfieldNetwork(N).train([x.astype(float) for x in xi])  # W = Hebb/N, zero diagonal
    rng = np.random.default_rng(4)
    for _ in range(25):
        s = rng.choice(np.array([-1, 1], dtype=np.int64), size=N)
        e_dense = energy(xi, s, 2)
        sf = s.astype(float)
        e_full = -0.5 * sf @ W_full @ sf
        e_off = -0.5 * sf @ W_off @ sf
        assert e_dense == -float(np.sum((xi @ s) ** 2))
        assert e_dense == pytest.approx(2.0 * e_full, abs=1e-9, rel=0)  # E_dense = -s^T W s
        assert e_dense == pytest.approx(2.0 * e_off - N * P, abs=1e-9, rel=0)
        assert e_dense == pytest.approx(2.0 * N * net.compute_energy(sf) - N * P, abs=1e-9, rel=0)


def test_n2_update_equals_hebbian_local_field_sign():
    from experiments.teaching_denseam import local_field
    N, P = 25, 5
    xi = _rand_patterns(P, N, 5)
    W_off = (xi.T @ xi).astype(float)
    np.fill_diagonal(W_off, 0.0)
    rng = np.random.default_rng(6)
    for _ in range(20):
        s = rng.choice(np.array([-1, 1], dtype=np.int64), size=N)
        # F(s0+x) - F(s0-x) = 4 s0 x for n = 2, so the dense field is 4 * (Hebbian field without diagonal)
        np.testing.assert_array_equal(local_field(xi, s, 2), 4 * (W_off @ s))


# ------------------------------------------------------------------ 4. capacity ordering
def _p_all_stable(N: int, n: int, seed: int, P_cap: int) -> int:
    """Largest P such that, for the first P rows of a fixed random pool, every P' <= P has all patterns stable."""
    from experiments.teaching_denseam import fixed_point_fraction
    pool = _rand_patterns(P_cap, N, seed)
    best = 0
    for P in range(1, P_cap + 1):
        if fixed_point_fraction(pool[:P], n) < 1.0:
            break
        best = P
    return best


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_capacity_is_nondecreasing_in_n_on_random_patterns(seed):
    N = 50
    p2, p3, p4 = (_p_all_stable(N, n, seed, 80) for n in (2, 3, 4))
    assert p4 >= p3 >= p2, (p2, p3, p4)
    assert p4 > p2, (p2, p3, p4)  # strict gain from n = 2 to n = 4
    assert p2 < N  # classical Hopfield loses stability well before P = N


def test_n4_stable_where_n2_fails():
    from experiments.teaching_denseam import fixed_point_fraction
    N, P = 50, 50
    for seed in range(3):
        xi = _rand_patterns(P, N, seed)
        assert fixed_point_fraction(xi, 2) < 1.0
        assert fixed_point_fraction(xi, 4) == 1.0


# ------------------------------------------------------------------ 5. data preparation (exact)
def test_downsample_28_to_10_pads_one_pixel_and_averages_3x3_blocks():
    from experiments.teaching_denseam import downsample_to_10x10
    img = np.zeros((28, 28))
    img[0, 0] = 1.0  # lands at (1, 1) of the 30x30 padded image, i.e. in block (0, 0)
    img[27, 27] = 0.5  # lands at (28, 28), block (9, 9)
    out = downsample_to_10x10(img)
    assert out.shape == (10, 10)
    assert out[0, 0] == pytest.approx(1.0 / 9.0)
    assert out[9, 9] == pytest.approx(0.5 / 9.0)
    assert np.count_nonzero(out) == 2
    ones = downsample_to_10x10(np.ones((28, 28)))
    assert ones[4, 4] == pytest.approx(1.0) and ones[0, 0] == pytest.approx(4.0 / 9.0)  # padded border is background


def test_binarize_minmax_threshold_half():
    from experiments.teaching_denseam import binarize_prototype
    m = np.array([[0.0, 0.25, 0.5, 0.75, 1.0]])
    # min-max scaled value is v itself; strictly above 0.5 -> +1, otherwise -1 (the tie 0.5 -> -1)
    np.testing.assert_array_equal(binarize_prototype(m), np.array([[-1, -1, -1, 1, 1]]))
    shifted = binarize_prototype(0.2 + 0.4 * m)  # affine invariance of min-max scaling
    np.testing.assert_array_equal(shifted, np.array([[-1, -1, -1, 1, 1]]))


def test_overlap_matrix_is_normalised_dot_product():
    from experiments.teaching_denseam import overlap_matrix, mean_abs_offdiagonal
    xi = np.array([[1, 1, -1, -1], [1, -1, 1, -1], [1, 1, -1, 1]])
    Q = overlap_matrix(xi)
    expected = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, -0.5], [0.5, -0.5, 1.0]])
    np.testing.assert_array_equal(Q, expected)
    assert mean_abs_offdiagonal(Q) == pytest.approx((0.0 + 0.5 + 0.5) / 3)


# ------------------------------------------------------------------ 6. seeds and reproducibility
def _synthetic_prototypes(P: int = 8, N: int = 100) -> np.ndarray:
    return _rand_patterns(P, N, 999)


def test_same_seed_gives_byte_identical_outputs_and_different_seed_differs(tmp_path):
    from experiments.teaching_denseam import run_capacity, draw_trial_randomness
    protos = _synthetic_prototypes()
    kw = dict(prototypes=protos, ns=(2, 3, 4), flip_fraction=0.1, max_sweeps=50)
    a = run_capacity(seeds=[0, 1], **kw)
    b = run_capacity(seeds=[0, 1], **kw)
    pa, pb = tmp_path / "a.csv", tmp_path / "b.csv"
    a.to_csv(pa, index=False)
    b.to_csv(pb, index=False)
    assert pa.read_bytes() == pb.read_bytes()
    assert set(a["seed"]) == {0, 1}
    r0 = draw_trial_randomness(0, 8, 100, 10, 50)
    r0b = draw_trial_randomness(0, 8, 100, 10, 50)
    r1 = draw_trial_randomness(1, 8, 100, 10, 50)
    for x, y in zip(r0, r0b):
        np.testing.assert_array_equal(x, y)
    assert any(not np.array_equal(x, y) for x, y in zip(r0, r1))  # order / flips / sweep orders differ


def test_cues_have_exactly_the_requested_number_of_flips_and_n_is_paired():
    from experiments.teaching_denseam import draw_trial_randomness
    order, flips, sweeps = draw_trial_randomness(3, 26, 100, 10, 50)
    assert sorted(order.tolist()) == list(range(26))
    assert flips.shape == (26, 10)
    assert all(len(set(row.tolist())) == 10 for row in flips)  # 10 distinct spins = 10% of N=100
    assert sweeps.shape == (26, 50, 100)
    assert all(sorted(sweeps[0, s].tolist()) == list(range(100)) for s in range(3))


def test_summary_json_contains_seed_and_choices(tmp_path):
    from experiments.teaching_denseam import run_all
    protos = _synthetic_prototypes(6)
    run_all(seed=7, seeds=[0, 1], out_dir=tmp_path, prototypes=protos, letters=list("ABCDEF"), make_figures=False)
    import json
    s = json.loads((tmp_path / "denseam_summary.json").read_text())
    assert s["seed"] == 7 and s["seeds"] == [0, 1]
    assert {"Pstar_retrieval", "Pstar_fixed_point", "N", "flip_fraction", "binarization"} <= set(s)
    assert (tmp_path / "numbers_teaching.tex").exists()
    assert "seed" in (tmp_path / "prototype_overlaps.csv").read_text().splitlines()[0]
    assert "seed" in (tmp_path / "denseam_capacity.csv").read_text().splitlines()[0]


# ================================================================== control pattern sets (random / sparse)
# Statistics used below (all derived a priori):
#  * random: xi_i = +-1 with p = 1/2 i.i.d.  =>  q_ab = (1/N) sum_i xi_a,i xi_b,i has mean 0, std 1/sqrt(N) = 0.1 (N=100),
#    E|q| = sqrt(2/pi)/sqrt(N) = 0.0798, sd(|q|) = sqrt(1-2/pi)/sqrt(N) = 0.0603. Mean of |q| over the 325 pairs of
#    one 26-pattern draw (pairs are uncorrelated for +-1 patterns): sd = 0.0603/sqrt(325) = 0.0033. Tolerance: 5 sd = 0.0167.
#  * sparse: P(xi_i = +1) = p (the letters' ink fraction). Number of ink pixels in L*N = 2600 pixels is Binomial(2600, p),
#    sd of the fraction = sqrt(p(1-p)/2600) ~ 0.0080. Tolerance: 5 sd.
#  * sparse overlaps: E q_ab = m^2 with m = 2p-1; the fluctuation of the pair-mean comes from the per-pattern
#    magnetisation, sd(m_a) = sqrt(1-m^2)/sqrt(N) = 0.082, so mean_{a!=b} q ~ (mean_a m_a)^2 has sd ~ 2|m| 0.082/sqrt(26)
#    = 0.018 per draw; averaged over 5 seeds 0.008. Tolerance 0.04 (5 sd).
CTRL_P_INK = 0.2130769230769231  # the letters' mean ink fraction (results/teaching/denseam_summary.json)


def test_random_control_overlap_scale_is_one_over_sqrt_n():
    from experiments.teaching_denseam import control_patterns, mean_abs_offdiagonal, overlap_matrix
    N, L = 100, 26
    expect = np.sqrt(2 / np.pi) / np.sqrt(N)
    sd = np.sqrt(1 - 2 / np.pi) / np.sqrt(N) / np.sqrt(L * (L - 1) / 2)
    for seed in range(5):
        xi = control_patterns("random", seed, L, N, CTRL_P_INK)
        assert xi.shape == (L, N) and set(np.unique(xi)) <= {-1, 1}
        assert abs(mean_abs_offdiagonal(overlap_matrix(xi)) - expect) < 5 * sd
        assert abs(np.mean(xi == 1) - 0.5) < 5 * np.sqrt(0.25 / (L * N))


def test_sparse_control_ink_fraction_matches_target_within_binomial_tolerance():
    from experiments.teaching_denseam import control_patterns
    N, L, p = 100, 26, CTRL_P_INK
    tol = 5 * np.sqrt(p * (1 - p) / (L * N))
    for seed in range(5):
        xi = control_patterns("sparse", seed, L, N, p)
        assert set(np.unique(xi)) <= {-1, 1}
        assert abs(np.mean(xi == 1) - p) < tol


def test_sparse_control_overlap_is_the_squared_magnetisation_with_no_pixel_structure():
    from experiments.teaching_denseam import control_patterns, mean_abs_offdiagonal, overlap_matrix
    N, L, p = 100, 26, CTRL_P_INK
    m2 = (2 * p - 1) ** 2
    vals = [mean_abs_offdiagonal(overlap_matrix(control_patterns("sparse", s, L, N, p))) for s in range(5)]
    assert abs(np.mean(vals) - m2) < 0.04


def test_control_patterns_are_deterministic_seed_dependent_and_kind_dependent():
    from experiments.teaching_denseam import control_patterns
    a = control_patterns("random", 0, 8, 100, 0.2)
    assert np.array_equal(a, control_patterns("random", 0, 8, 100, 0.2))
    assert not np.array_equal(a, control_patterns("random", 1, 8, 100, 0.2))
    assert not np.array_equal(a, control_patterns("sparse", 0, 8, 100, 0.2))
    with pytest.raises(ValueError):
        control_patterns("letters", 0, 8, 100, 0.2)


def test_theory_ordering_on_random_control_at_P26_for_fixed_points():
    """Random +-1 patterns, N=100, P=26 (alpha = 0.26 > 0.138): classical n=2 loses stability, n=3, 4 keep it."""
    from experiments.teaching_denseam import control_patterns, fixed_point_fraction
    stable = {n: 0 for n in (2, 3, 4)}
    for seed in range(5):
        xi = control_patterns("random", seed, 26, 100, CTRL_P_INK)
        for n in (2, 3, 4):
            stable[n] += int(fixed_point_fraction(xi, n) == 1.0)
    assert stable[3] > stable[2] and stable[4] > stable[2], stable
    assert stable[2] < 5


def test_run_capacity_has_pattern_set_column_and_letter_rows_are_unchanged_by_adding_controls():
    from experiments.teaching_denseam import run_capacity
    protos = _synthetic_prototypes(8)
    kw = dict(seeds=[0, 1], prototypes=protos, ns=(2, 3, 4), flip_fraction=0.1, max_sweeps=50)
    both = run_capacity(**kw)
    only = run_capacity(pattern_sets=("letters",), **kw)
    assert set(both["pattern_set"]) == {"letters", "random", "sparse"} and set(only["pattern_set"]) == {"letters"}
    assert list(both.columns)[:3] == ["seed", "pattern_set", "n"]
    pd_eq = both[both["pattern_set"] == "letters"].reset_index(drop=True)
    assert pd_eq.equals(only.reset_index(drop=True))
    assert len(both) == 3 * len(only)


def test_controls_use_the_same_cues_and_sweep_orders_as_the_letters():
    """Paired design: for a single stored pattern (P=1, n=2) retrieval is exact for any pattern set, and the cue is
    built from the shared draw_trial_randomness flips, so nonconverged/sweep counts are reproducible per set."""
    from experiments.teaching_denseam import run_capacity
    df = run_capacity(seeds=[3], prototypes=_synthetic_prototypes(4), ns=(2,), flip_fraction=0.1, max_sweeps=50)
    p1 = df[df["P"] == 1]
    assert set(p1["pattern_set"]) == {"letters", "random", "sparse"}
    assert (p1["retrieval_frac"] == 1.0).all() and (p1["fixed_point_frac"] == 1.0).all()


def test_summary_json_and_tex_contain_controls_and_the_crosstalk_estimate(tmp_path):
    import json
    from experiments.teaching_denseam import run_all
    protos = _synthetic_prototypes(6)
    js = run_all(seed=1, seeds=[0, 1], out_dir=tmp_path, prototypes=protos, letters=list("ABCDEF"), make_figures=False)
    s = json.loads((tmp_path / "denseam_summary.json").read_text())
    assert set(s["pattern_sets"]) == {"letters", "random", "sparse"}
    for name in ("letters", "random", "sparse"):
        assert {"Pstar_retrieval", "Pstar_fixed_point", "at_Pmax", "mean_abs_offdiagonal_overlap"} <= set(s["pattern_sets"][name])
    q = s["mean_abs_offdiagonal_overlap"]
    for n in (2, 3, 4):
        assert s["crosstalk_estimate_P"][str(n)] == pytest.approx(q ** (-(n - 1)), rel=1e-12)
    assert "estimate" in s["crosstalk_estimate_note"].lower()
    tex = (tmp_path / "numbers_teaching.tex").read_text()
    for w in ("Two", "Three", "Four"):
        for pre in ("Rand", "Sparse"):
            for name in ("Pstar", "FixPstar", "RetAll", "RetAll%sSem" % w, "FixAll", "FixAll%sSem" % w):
                macro = f"Dam{pre}{name}" if name.endswith("Sem") else f"Dam{pre}{name}{w}"
                assert "\\newcommand{\\%s}" % macro in tex, macro
        assert "\\newcommand{\\DamCrosstalkEst%s}" % w in tex
    for macro in ("DamRandMeanAbsOverlap", "DamSparseMeanAbsOverlap", "DamPstarTwo", "DamRetAllFour"):
        assert "\\newcommand{\\%s}" % macro in tex
    assert (tmp_path / "control_overlaps.csv").exists()
    assert "seed" in (tmp_path / "control_overlaps.csv").read_text().splitlines()[0]
    assert "pattern_set" in (tmp_path / "denseam_capacity_summary.csv").read_text().splitlines()[0]


def test_capacity_figure_is_single_column_width_with_fonts_of_at_least_7pt():
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.text import Text
    from experiments.teaching_denseam import capacity_figure, run_capacity, summarize
    df = run_capacity(seeds=[0, 1], prototypes=_synthetic_prototypes(5), ns=(2, 3, 4), max_sweeps=20)
    fig = capacity_figure(summarize(df), n_letters=5, seeds=[0, 1])
    assert tuple(np.round(fig.get_size_inches()[0], 6).ravel()) == (3.4,)
    fig.canvas.draw()
    sizes = [t.get_fontsize() for t in fig.findobj(Text) if t.get_text().strip()]
    assert sizes and min(sizes) >= 7.0, min(sizes)
    assert len([ax for ax in fig.axes if ax.get_visible()]) == 3  # one panel per pattern set


def test_capacity_figure_does_not_leak_rcparams():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from experiments.teaching_denseam import capacity_figure, run_capacity, summarize
    before = dict(matplotlib.rcParams)
    df = run_capacity(seeds=[0], prototypes=_synthetic_prototypes(3), ns=(2, 3, 4), max_sweeps=10)
    plt.close(capacity_figure(summarize(df), n_letters=3, seeds=[0]))
    assert dict(matplotlib.rcParams) == before
