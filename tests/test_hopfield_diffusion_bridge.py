"""Exact-result tests for experiments/hopfield_diffusion_bridge.py (Prompt 4.11, Hopfield <-> diffusion bridge)."""
import numpy as np
import pytest


def _random_patterns(n, p, seed):
    return np.random.default_rng(seed).choice([-1., 1.], size=(p, n))


def test_centred_prototypes_are_signs_of_class_means_minus_the_mean_of_all_classes():
    from experiments.hopfield_diffusion_bridge import centred_prototypes
    means = np.array([[.5, -.25, .25, -1.], [0., .5, .25, -1.], [-.5, -.25, .5, -1.]])
    xi = centred_prototypes(means)
    # Centre [0, 0, 1/3, -1] (exact binary fractions except 1/3, which is never tied). Ties (no excess ink, e.g.
    # column 0 of class 1 and column 3, a pixel that is background in every image) are -1.
    expected = np.array([[1., -1., -1., -1.], [-1., 1., -1., -1.], [-1., -1., 1., -1.]])
    np.testing.assert_array_equal(xi, expected)
    assert set(np.unique(xi)) <= {-1., 1.}


def test_hebbian_weights_match_the_phase_two_network():
    from experiments.hopfield_diffusion_bridge import hebbian_weights
    from ising_simulation.hopfield.core import HopfieldNetwork
    xi = _random_patterns(50, 3, 0)
    np.testing.assert_allclose(hebbian_weights(xi), HopfieldNetwork(50).train(list(xi)).W, atol=1e-15)


def test_async_recall_retrieves_a_stored_pattern_and_energy_never_increases():
    from experiments.hopfield_diffusion_bridge import async_recall, energy, hebbian_weights
    xi = _random_patterns(400, 3, 1)
    W = hebbian_weights(xi)
    rng = np.random.default_rng(2)
    cue = xi[1].copy()
    flip = rng.choice(400, 40, replace=False)
    cue[flip] *= -1
    state, energies = async_recall(W, cue, rng=np.random.default_rng(3), return_energy=True)
    np.testing.assert_array_equal(state, xi[1])
    assert np.all(np.diff(energies) <= 1e-12)
    assert energy(W, state) == pytest.approx(energies[-1])


def test_symmetric_three_mixture_is_a_fixed_point_at_low_load_and_is_classified_as_a_mixture():
    from experiments.hopfield_diffusion_bridge import classify_state, hebbian_weights, is_fixed_point
    xi = _random_patterns(1001, 3, 4)
    W = hebbian_weights(xi)
    mix = np.sign(xi.sum(0))
    assert is_fixed_point(W, mix)
    label, detail = classify_state(mix, xi)
    assert label == "mixture" and sorted(detail["patterns"]) == [0, 1, 2]
    assert not is_fixed_point(W, -xi[0]*np.where(np.arange(1001) < 300, -1, 1))


def test_classify_state_retrieval_inverted_mixture_other():
    from experiments.hopfield_diffusion_bridge import classify_state
    xi = _random_patterns(500, 4, 5)
    assert classify_state(xi[2], xi)[0] == "retrieval" and classify_state(xi[2], xi)[1]["patterns"] == [2]
    assert classify_state(-xi[3], xi)[0] == "inverted"
    mix = np.sign(xi[0]-xi[1]+xi[3])
    label, detail = classify_state(mix, xi)
    assert label == "mixture" and detail["patterns"] == [0, 1, 3] and detail["signs"] == [1, -1, 1]
    other = _random_patterns(500, 1, 6)[0]
    assert classify_state(other, xi)[0] == "other"


def test_choose_pair_mixture_returns_the_fixed_point_mixture_with_the_largest_smaller_pair_overlap():
    from experiments.hopfield_diffusion_bridge import choose_pair_mixture, hebbian_weights, is_fixed_point
    xi = _random_patterns(999, 5, 7)
    W = hebbian_weights(xi)
    chosen = choose_pair_mixture(W, xi, 1, 3)
    candidates = []
    for c in (0, 2, 4):
        for s in (1., -1.):
            mix = np.sign(xi[1]+xi[3]+s*xi[c])
            if is_fixed_point(W, mix):
                m = xi@mix/999
                candidates.append((min(m[1], m[3]), c, s))
    best = max(candidates)
    assert chosen["third"] == best[1] and chosen["third_sign"] == best[2]
    np.testing.assert_array_equal(chosen["state"], np.sign(xi[1]+xi[3]+best[2]*xi[best[1]]))
    assert chosen["fixed_point"] and is_fixed_point(W, chosen["state"])


def test_select_examples_uses_saved_labels_and_deterministic_ordering():
    from experiments.hopfield_diffusion_bridge import select_examples
    labels = np.array(["memorized", "spurious", "generalized", "memorized", "spurious", "generalized", "spurious"])
    confidence = np.array([.99, .70, .95, .97, .55, .98, .60])
    predicted = np.array([0, 1, 0, 1, 0, 1, 1])
    d1 = np.array([.1, 5., 6., .2, 4., 7., 3.])
    assert select_examples(labels, confidence, predicted, d1, "memorized", 2) == [0, 3]
    # Spurious: the least confident (most hybrid) first.
    assert select_examples(labels, confidence, predicted, d1, "spurious", 2) == [4, 6]
    # "lowest_confidence": any label, least confident first.
    assert select_examples(labels, confidence, predicted, d1, "lowest_confidence", 3) == [4, 6, 1]
    # Generalized: the most confident sample of each predicted class.
    assert select_examples(labels, confidence, predicted, d1, "generalized", 2) == [2, 5]
    assert select_examples(labels, confidence, predicted, d1, "spurious", 5) == [4, 6, 1]


def test_sample_summary_reports_spurious_distances_and_low_confidence_hybrids():
    from experiments.hopfield_diffusion_bridge import sample_summary
    labels = np.array(["memorized", "spurious", "spurious", "generalized", "generalized", "generalized"])
    provisional = np.array(["memorized", "memorized", "spurious", "spurious", "generalized", "generalized"])
    confidence = np.array([.99, .95, .65, .55, .98, .90])
    d1_rms = np.array([.001, .017, .022, .40, .30, .20])
    out = sample_summary(labels, provisional, confidence, d1_rms, tau_M_rms=.015, low_confidence=.7)
    assert out["n"] == 6 and out["n_spurious"] == 2
    assert out["spurious_d1_rms"] == pytest.approx([.017, .022])
    assert out["spurious_d1_over_tau"] == pytest.approx([.017/.015, .022/.015])
    # Low confidence (p < .7): samples 2 and 3; sample 3 is generalized under the Pham labels.
    assert out["low_confidence_fraction"] == pytest.approx(2/6)
    assert out["low_confidence_generalized_fraction"] == pytest.approx(1/6)
    assert out["low_confidence_d1_rms"] == pytest.approx([.022, .40])
    assert out["low_confidence_min_p"] == pytest.approx(.55)
    assert out["provisional_spurious_fraction"] == pytest.approx(2/6)
    assert out["generalized_d1_rms_median"] == pytest.approx(.30)
    # Medians in units of tau_M and the share of spurious samples within 2 tau_M of a training image.
    assert out["spurious_d1_over_tau_median"] == pytest.approx(np.median([.017, .022])/.015)
    assert out["spurious_within_two_tau_fraction"] == pytest.approx(1.)  # .022/.015 = 1.47 < 2
    assert out["generalized_d1_over_tau_median"] == pytest.approx(.30/.015)
    edge = sample_summary(labels, provisional, confidence, np.array([.001, .017, .031, .4, .3, .2]),
                          tau_M_rms=.015, low_confidence=.7)
    assert edge["spurious_within_two_tau_fraction"] == pytest.approx(.5)  # .031/.015 = 2.07 >= 2


def test_sample_summary_conditional_low_confidence_generalized_fraction_and_counts():
    from experiments.hopfield_diffusion_bridge import sample_summary
    # 10 samples: 4 with confidence < 0.7 (3 generalized, 1 spurious), 6 with confidence >= 0.7.
    labels = np.array([
        "memorized", "memorized", "spurious", "spurious",
        "generalized", "generalized", "generalized", "generalized", "generalized", "generalized",
    ])
    provisional = np.array([
        "memorized", "memorized", "memorized", "spurious",
        "spurious", "spurious", "spurious", "generalized", "generalized", "generalized",
    ])
    confidence = np.array([.99, .95, .85, .62, .55, .68, .51, .98, .92, .88])
    d1_rms = np.array([.005, .008, .020, .025, .20, .30, .40, .25, .28, .35])
    out = sample_summary(labels, provisional, confidence, d1_rms, tau_M_rms=.015, low_confidence=.7)
    assert out["n_low_confidence"] == 4
    assert out["n_low_confidence_generalized"] == 3
    assert out["low_confidence_fraction"] == pytest.approx(4 / 10)
    assert out["low_confidence_generalized_fraction"] == pytest.approx(3 / 10)
    assert out["low_confidence_conditional_generalized_fraction"] == pytest.approx(3 / 4)
    # No low-confidence samples: counts are 0 and conditional fraction is None.
    hi = sample_summary(labels, provisional, np.full(10, .95), d1_rms, tau_M_rms=.015, low_confidence=.7)
    assert hi["n_low_confidence"] == 0 and hi["n_low_confidence_generalized"] == 0
    assert hi["low_confidence_conditional_generalized_fraction"] is None


def test_bridge_numbers_emits_conditional_generalized_macros_and_totals():
    from experiments.hopfield_diffusion_bridge import PAIRS, REGIMES, _numbers
    hop = {
        "N": 784, "P": 6,
        "random_start_census": {"n_random": 1000, "fractions": {"retrieval": .3, "inverted": .3, "mixture": .3, "other": .1}},
        "pair_mixture": {
            name: {"third": "E" if name != "E/R" else "O", "third_sign": 1.0,
                   "overlaps": {c: 0.5 for c in ("O", "V", "T", "X", "E", "R")}}
            for name, _ in PAIRS
        },
    }
    # At K=512: O/V has 5/5 (100%), T/X has 10/11 (90.909% -> 91%), E/R has 24/24 (100%); total 39 of 40.
    k512_counts = {"O/V": (5, 5), "T/X": (11, 10), "E/R": (24, 24)}
    diff = {}
    for name, _ in PAIRS:
        for K, regime in REGIMES:
            nl, nlg = k512_counts[name] if regime == "spurious" else (0, 0)
            diff[f"{name}|{K}"] = {
                "fractions": {"memorized": .2, "spurious": .05, "generalized": .75},
                "all_samples": {
                    "n": 2000, "n_spurious": 100, "tau_M_rms": .015,
                    "spurious_d1_rms": [.016, .08], "spurious_d1_over_tau": [1.05, 5.0],
                    "low_confidence_threshold": .7,
                    "n_low_confidence": nl, "n_low_confidence_generalized": nlg,
                    "low_confidence_fraction": nl / 2000,
                    "low_confidence_generalized_fraction": nlg / 2000,
                    "low_confidence_conditional_generalized_fraction": (nlg / nl) if nl else None,
                    "low_confidence_d1_rms": [.02, .50], "low_confidence_min_p": .50,
                    "provisional_spurious_fraction": nl / 2000,
                    "generalized_d1_rms_median": .10, "spurious_d1_over_tau_median": 1.3,
                    "spurious_within_two_tau_fraction": .85, "generalized_d1_over_tau_median": 6.0,
                },
            }
    tex = _numbers(hop, diff, seed=0)
    assert "\\newcommand{\\BridgeLowPCondGenMin}{91}" in tex
    assert "\\newcommand{\\BridgeLowPCondGenMax}{100}" in tex
    assert "\\newcommand{\\BridgeLowPGenCountTotal}{39}" in tex
    assert "\\newcommand{\\BridgeLowPCountTotal}{40}" in tex



def test_f8_is_saved_at_the_print_width_with_every_font_at_least_six_points(tmp_path, monkeypatch):
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    import matplotlib.text
    import experiments.hopfield_diffusion_bridge as bf
    from experiments.diffusion_analysis import MIN_FONT_PT
    rng = np.random.default_rng(0)
    img = lambda: np.where(rng.random(784) > .5, 1., -1.)
    letters = bf.LETTERS
    hop = {"pair_mixture": {name: {"third": "E" if name != "E/R" else "O", "third_sign": 1.0,
                                   "overlaps": {c: .5 for c in letters}} for name, _ in bf.PAIRS}}
    hop_img = {"recalled": {c: img() for c in letters}, "xi": np.stack([img() for _ in letters]),
               "mixture": {name: img() for name, _ in bf.PAIRS}}
    diff, diff_img = {}, {}
    for name, _ in bf.PAIRS:
        for K, regime in bf.REGIMES:
            diff[f"{name}|{K}"] = {"predicted_class": ["O", "V"], "d1_rms": [.004, .02], "labels": ["memorized", "spurious"],
                                   "confidence": [.99, .55]}
            diff_img[f"{name}|{K}"] = {"samples": np.stack([img(), img()]), "nearest_train": np.stack([img(), img()])}
    monkeypatch.setattr(bf, "OUT", tmp_path)
    monkeypatch.setattr(bf, "ROOT", tmp_path)
    captured = {}
    real_savefig = plt.Figure.savefig

    def spy(self, *args, **kwargs):
        if "fig" not in captured:
            self.canvas.draw()
            texts = [t for t in self.findobj(matplotlib.text.Text) if t.get_visible() and t.get_text().strip()]
            smallest = min(texts, key=lambda t: t.get_fontsize())
            captured["fig"] = {"width_in": self.get_figwidth(), "min_font": smallest.get_fontsize(),
                               "smallest_text": smallest.get_text()}
            captured["figure"] = self
        return real_savefig(self, *args, **kwargs)
    monkeypatch.setattr(plt.Figure, "savefig", spy)
    bf._figure(hop, hop_img, diff, diff_img)
    rec = captured["fig"]
    assert rec["width_in"] == pytest.approx(bf.PRINT_WIDTH_IN, abs=.01) and bf.PRINT_WIDTH_IN == pytest.approx(5.5)
    assert mpimg.imread(tmp_path/"F8_bridge_hopfield_diffusion.png").shape[1]/300. == pytest.approx(5.5, abs=.01)
    assert rec["min_font"] >= MIN_FONT_PT, f"F8: {rec['smallest_text']!r} is {rec['min_font']} pt"
    from experiments.diffusion_analysis import pdf_font_sizes
    pdf = pdf_font_sizes(tmp_path/"F8_bridge_hopfield_diffusion.pdf")  # glyph sizes actually drawn, mathtext scripts included
    printed = min(pdf["sizes"])*bf.PRINT_WIDTH_IN/pdf["width_in"]
    assert pdf["width_in"] == pytest.approx(5.5, abs=.01)
    assert printed >= MIN_FONT_PT-1e-9, f"F8: smallest glyph in the saved PDF prints at {printed:.2f} pt ({sorted(pdf['sizes'])})"

    # no two panel titles / header texts may overlap on the saved figure (full-size mathtext scripts are wider)
    fig = captured["figure"]
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    items = [(t.get_text().replace("\n", " | "), t.get_window_extent(renderer)) for ax in fig.axes
             for t in (ax.title, ax._left_title, ax._right_title) if t.get_visible() and t.get_text().strip()]
    items += [(t.get_text().replace("\n", " | "), t.get_window_extent(renderer)) for t in fig.texts if t.get_text().strip()]
    clashes = [(a, b) for i, (a, ba) in enumerate(items) for b, bb in items[i+1:] if ba.overlaps(bb)]
    assert not clashes, f"overlapping F8 texts: {clashes[:3]}"
