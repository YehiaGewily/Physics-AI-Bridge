"""Prompt 4.11: the Hopfield <-> diffusion associative-memory bridge figure (F8), from saved outputs only.

Left: a Hopfield network (Hebbian, +-1 spins, N = 784) that stores the six EMNIST pair prototypes O, V, T, X,
E, R. A prototype is sign(class mean - mean of the six class means) over the full EMNIST Balanced train split
(images in [-1, 1]; exact ties -> -1); the NOVER font set is not used. For each pair the figure shows the two retrieval
attractors (recalled from cues with 20% of spins flipped) and the spurious 3-mixture attractor
sign(xi_a + xi_b +- xi_c) that is an exact fixed point and has the largest smaller overlap with the pair.
A seeded census of random starts gives the basin fractions of retrieval, inverted, mixture and other states.

Right: samples of the trained Letters U-Nets (seed 0) for each pair at K = 64 (memorized regime), K = 512
(transitional, at K_spur) and K = 4096 (generalized), read from each run's samples.pt with the saved
pham_full labels and classifier confidences. Nearest-training distances use the run's training subset,
rebuilt and checked against its data_sha256.

Usage: python experiments/hopfield_diffusion_bridge.py --seed 0
Outputs: results/diffusion/analysis/{F8_bridge_hopfield_diffusion.pdf, .png, F8_bridge_data.json, numbers_bridge.tex}
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

OUT = ROOT/"results/diffusion/analysis"
PAIRS = [("O/V", ("O", "V")), ("T/X", ("T", "X")), ("E/R", ("E", "R"))]
LETTERS = [c for _, pair in PAIRS for c in pair]
REGIMES = [(64, "memorized"), (512, "spurious"), (4096, "generalized")]
PRINT_WIDTH_IN = 5.5  # F8 is included at width=\linewidth in papers/research/main.tex (\linewidth = 5.5 in)
MIN_FONT_PT = 6.0
RETRIEVAL_OVERLAP = .9
MIXTURE_CORRELATION = .9


# ------------------------------------------------------------------------------------------------- Hopfield
def centred_prototypes(class_means: np.ndarray) -> np.ndarray:
    """+-1 prototypes: +1 where a class has more ink than the mean over classes, else -1.

    Ties (exactly zero, e.g. pixels that are background in every image) are -1 ("no excess ink").
    """
    means = np.asarray(class_means, float)
    return np.where(means-means.mean(0) > 0, 1., -1.)


def hebbian_weights(patterns: np.ndarray) -> np.ndarray:
    """W = X^T X / N with zero diagonal (the Part 2 HopfieldNetwork.train rule)."""
    X = np.asarray(patterns, float)
    W = X.T@X/X.shape[1]
    np.fill_diagonal(W, 0.)
    return W


def energy(W: np.ndarray, state: np.ndarray) -> float:
    """E = -1/2 s^T W s."""
    return float(-.5*state@W@state)


def is_fixed_point(W: np.ndarray, state: np.ndarray) -> bool:
    """True when every spin agrees with its local field (field 0 -> +1, as in HopfieldNetwork.update)."""
    return bool(np.array_equal(np.where(W@state >= 0, 1., -1.), state))


def async_recall(W: np.ndarray, cue: np.ndarray, *, rng: np.random.Generator, max_sweeps: int = 500,
                 return_energy: bool = False):
    """Asynchronous updates in random-permutation sweeps until a sweep changes no spin."""
    state = np.asarray(cue, float).copy()
    energies = [energy(W, state)]
    field = W@state
    for _ in range(max_sweeps):
        changed = False
        for i in rng.permutation(len(state)):
            new = 1. if field[i] >= 0 else -1.
            if new != state[i]:
                field += W[:, i]*(new-state[i])
                state[i] = new
                changed = True
                if return_energy:
                    energies.append(energy(W, state))
        if not changed:
            break
    else:
        raise RuntimeError("asynchronous dynamics did not converge")
    return (state, np.array(energies)) if return_energy else state


def classify_state(state: np.ndarray, patterns: np.ndarray) -> tuple[str, dict]:
    """retrieval / inverted (|overlap| > 0.9 with one pattern), mixture (correlation > 0.9 with some
    sign(+-xi_a +- xi_b +- xi_c)), or other."""
    n = len(state)
    m = patterns@state/n
    j = int(np.argmax(np.abs(m)))
    if abs(m[j]) > RETRIEVAL_OVERLAP:
        return ("retrieval" if m[j] > 0 else "inverted"), {"patterns": [j], "overlaps": m.tolist()}
    best = (-np.inf, None, None)
    for subset in itertools.combinations(range(len(patterns)), 3):
        for signs in itertools.product((1, -1), repeat=3):
            mix = np.sign(np.asarray(signs, float)@patterns[list(subset)])
            corr = float(mix@state/n)
            if corr > best[0]:
                best = (corr, list(subset), list(signs))
    if best[0] > MIXTURE_CORRELATION:
        return "mixture", {"patterns": best[1], "signs": best[2], "correlation": best[0], "overlaps": m.tolist()}
    return "other", {"overlaps": m.tolist(), "best_mixture_correlation": best[0]}


def choose_pair_mixture(W: np.ndarray, patterns: np.ndarray, a: int, b: int) -> dict:
    """Among sign(xi_a + xi_b + s xi_c) (c not in {a, b}, s = +-1), the exact fixed point with the largest
    min(m_a, m_b); ties go to the larger (min overlap, c, s) tuple."""
    n = patterns.shape[1]
    candidates = []
    for c in range(len(patterns)):
        if c in (a, b):
            continue
        for s in (1., -1.):
            mix = np.sign(patterns[a]+patterns[b]+s*patterns[c])
            m = patterns@mix/n
            candidates.append({"fixed_point": is_fixed_point(W, mix), "key": (float(min(m[a], m[b])), c, s),
                               "state": mix, "overlaps": m.tolist(), "third": c, "third_sign": s})
    fixed = [x for x in candidates if x["fixed_point"]]
    if not fixed:
        raise RuntimeError("no 3-mixture containing the pair is a fixed point")
    chosen = max(fixed, key=lambda x: x["key"])
    return {k: v for k, v in chosen.items() if k != "key"} | {"min_pair_overlap": chosen["key"][0],
                                                               "n_fixed_candidates": len(fixed),
                                                               "n_candidates": len(candidates)}


# ------------------------------------------------------------------------------------------------ diffusion
def select_examples(labels, confidence, predicted, d1, regime: str, n: int) -> list[int]:
    """Indices of saved samples to show for one regime label.

    memorized / generalized: the most confident sample of each predicted class, alternating classes;
    spurious: the least confident (most hybrid-looking) samples first; lowest_confidence: the least
    confident samples of any label. Ties keep the lower index.
    """
    labels, confidence, predicted = np.asarray(labels), np.asarray(confidence, float), np.asarray(predicted)
    idx = np.arange(len(labels)) if regime == "lowest_confidence" else np.flatnonzero(labels == regime)
    if regime in ("spurious", "lowest_confidence"):
        return [int(i) for i in idx[np.argsort(confidence[idx], kind="stable")][:n]]
    queues = [list(idx[predicted[idx] == c][np.argsort(-confidence[idx[predicted[idx] == c]], kind="stable")])
              for c in sorted(np.unique(predicted))]
    out = []
    while len(out) < n and any(queues):
        for q in queues:
            if q and len(out) < n:
                out.append(int(q.pop(0)))
    return out


LOW_CONFIDENCE = .7  # the classifier pmax threshold of the provisional labels (diffusion_memory.metrics)


def sample_summary(labels, provisional, confidence, d1_rms, *, tau_M_rms: float,
                   low_confidence: float = LOW_CONFIDENCE) -> dict:
    """What the saved samples of one run look like: Pham-spurious distances and low-confidence (hybrid) samples.

    spurious_d1_rms: [min, max] nearest-training RMS distance over pham_full-spurious samples (and / tau_M);
    low_confidence: samples with classifier pmax < low_confidence (any label), their fraction, the fraction that is
    also pham_full-generalized, their [min, max] d1 and the smallest pmax; provisional_spurious_fraction from the
    saved provisional labels; generalized_d1_rms_median for comparison.
    """
    labels, provisional = np.asarray(labels), np.asarray(provisional)
    confidence, d1_rms = np.asarray(confidence, float), np.asarray(d1_rms, float)
    n = len(labels)
    spur = labels == "spurious"
    low = confidence < low_confidence
    gen = labels == "generalized"
    rng = lambda x: [float(x.min()), float(x.max())] if len(x) else None
    return {"n": int(n), "n_spurious": int(spur.sum()), "tau_M_rms": float(tau_M_rms),
            "spurious_d1_rms": rng(d1_rms[spur]), "spurious_d1_over_tau": rng(d1_rms[spur]/tau_M_rms),
            "low_confidence_threshold": float(low_confidence),
            "n_low_confidence": int(low.sum()),
            "n_low_confidence_generalized": int((low & gen).sum()),
            "low_confidence_fraction": float(low.mean()),
            "low_confidence_generalized_fraction": float((low & gen).mean()),
            "low_confidence_conditional_generalized_fraction": float((low & gen).sum()/low.sum()) if low.any() else None,
            "low_confidence_d1_rms": rng(d1_rms[low]),
            "low_confidence_min_p": float(confidence.min()) if n else None,
            "provisional_spurious_fraction": float((provisional == "spurious").mean()),
            "generalized_d1_rms_median": float(np.median(d1_rms[gen])) if gen.any() else None,
            "spurious_d1_over_tau_median": float(np.median(d1_rms[spur]/tau_M_rms)) if spur.any() else None,
            "spurious_within_two_tau_fraction": float((d1_rms[spur] < 2*tau_M_rms).mean()) if spur.any() else None,
            "generalized_d1_over_tau_median": float(np.median(d1_rms[gen]/tau_M_rms)) if gen.any() else None}


def _nearest_training(samples: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    d2 = (samples**2).sum(1)[:, None]+(train**2).sum(1)[None, :]-2*samples@train.T
    j = np.argmin(d2, 1)
    return np.sqrt(np.maximum(d2[np.arange(len(samples)), j], 0)), j


def _diffusion_panels(seed: int, root: str) -> tuple[dict, dict]:
    import torch
    from diffusion_memory.data import load_emnist_letters, subsample_balanced
    data, images = {}, {}
    for name, classes in PAIRS:
        stem = name.replace("/", "_")
        pool, pool_labels, _ = load_emnist_letters(list(classes), split="train", root=root, download=False)
        for K, regime in REGIMES:
            run = ROOT/"results/diffusion/emnist_pairs/grid"/stem/f"seed{seed}_K{K}"
            metrics = json.loads((run/"metrics.json").read_text())
            subset, _ = subsample_balanced(pool, pool_labels, K, seed)
            train = np.ascontiguousarray(subset.reshape(K, 784), dtype=np.float32)
            if hashlib.sha256(train.tobytes()).hexdigest() != metrics["identity"]["data_sha256"]:
                raise RuntimeError(f"{run}: rebuilt training subset does not match data_sha256")
            saved = torch.load(run/"samples.pt", map_location="cpu", weights_only=False)
            samples = saved["samples"].numpy().astype(np.float64)
            labels = np.asarray(saved["labels_pham_full"])
            confidence = saved["confidence"].numpy()
            predicted = saved["predicted_labels"].numpy()
            d1, nn = _nearest_training(samples, train.astype(np.float64))
            if regime == "spurious":
                # One Pham-spurious sample, then the least confident sample of any label (most hybrid).
                chosen = select_examples(labels, confidence, predicted, d1, "spurious", 1)
                chosen += [i for i in select_examples(labels, confidence, predicted, d1, "lowest_confidence", 2)
                           if i not in chosen][:1]
            else:
                chosen = select_examples(labels, confidence, predicted, d1, regime, 2)
            if len(chosen) < 2:
                raise RuntimeError(f"{run}: fewer than two {regime} samples")
            provisional = np.asarray(saved["labels_provisional"])
            key = f"{name}|{K}"
            summary = sample_summary(labels, provisional, confidence, d1/np.sqrt(784),
                                     tau_M_rms=metrics["tau_M"]/np.sqrt(784))
            images[key] = {"samples": samples[chosen], "nearest_train": train[nn[chosen]]}
            data[key] = {"pair": name, "K": K, "seed": seed, "regime_shown": regime, "run": str(run.relative_to(ROOT)).replace("\\", "/"),
                         "indices": chosen, "labels": labels[chosen].tolist(),
                         "labels_provisional": provisional[chosen].tolist(),
                         "selection": ("first: least confident pham_full-spurious sample; second: least confident "
                                       "sample of any label" if regime == "spurious" else
                                       "first memorized sample (most confident) and its nearest training image"
                                       if regime == "memorized" else "most confident generalized sample per class"),
                         "tau_M_rms": metrics["tau_M"]/np.sqrt(784),
                         "predicted_class": [classes[int(c)] for c in predicted[chosen]],
                         "confidence": confidence[chosen].tolist(), "d1_L2": d1[chosen].tolist(),
                         "d1_rms": (d1[chosen]/np.sqrt(784)).tolist(), "tau_M": metrics["tau_M"],
                         "fractions": {r: metrics[f"pham_full_{r}_fraction"] for r in ("memorized", "spurious", "generalized")},
                         "counts": {r: metrics[f"pham_full_{r}_count"] for r in ("memorized", "spurious", "generalized")},
                         "data_sha256": metrics["identity"]["data_sha256"], "all_samples": summary}
    return data, images


def _hopfield(seed: int, root: str, n_random: int) -> tuple[dict, dict]:
    from diffusion_memory.data import load_emnist_letters
    pool, labels, _ = load_emnist_letters(LETTERS, split="train", root=root, download=False)
    means = np.stack([pool[labels == i].reshape(-1, 784).astype(np.float64).mean(0) for i in range(len(LETTERS))])
    xi = centred_prototypes(means)
    W = hebbian_weights(xi)
    rng = np.random.default_rng(seed)
    recalled = []
    for k in range(len(LETTERS)):
        cue = xi[k].copy()
        cue[rng.choice(784, int(.2*784), replace=False)] *= -1
        state = async_recall(W, cue, rng=rng)
        recalled.append({"letter": LETTERS[k], "exact": bool(np.array_equal(state, xi[k])),
                         "overlap": float(state@xi[k]/784), "state": state})
    census = {"retrieval": 0, "inverted": 0, "mixture": 0, "other": 0}
    mixtures_seen = {}
    for _ in range(n_random):
        state = async_recall(W, rng.choice([-1., 1.], 784), rng=rng)
        label, detail = classify_state(state, xi)
        census[label] += 1
        if label == "mixture":
            key = "".join(("+" if s > 0 else "-")+LETTERS[p] for p, s in zip(detail["patterns"], detail["signs"]))
            mixtures_seen[key] = mixtures_seen.get(key, 0)+1
    pairs = {}
    for name, (a, b) in PAIRS:
        ia, ib = LETTERS.index(a), LETTERS.index(b)
        mix = choose_pair_mixture(W, xi, ia, ib)
        pairs[name] = {"third": LETTERS[mix["third"]], "third_sign": mix["third_sign"],
                       "overlaps": dict(zip(LETTERS, mix["overlaps"])), "min_pair_overlap": mix["min_pair_overlap"],
                       "fixed_point": mix["fixed_point"], "n_fixed_candidates": mix["n_fixed_candidates"],
                       "n_candidates": mix["n_candidates"], "state": mix["state"]}
    data = {"seed": seed, "N": 784, "P": len(LETTERS), "letters": LETTERS,
            "prototype": "sign(class mean - mean of the six class means), EMNIST Balanced train split, [-1,1] pixels",
            "pattern_overlaps": np.round(xi@xi.T/784, 6).tolist(), "cue_flip_fraction": .2,
            "recall": [{k: v for k, v in r.items() if k != "state"} for r in recalled],
            "random_start_census": census | {"n_random": n_random,
                                             "fractions": {k: v/n_random for k, v in census.items()}},
            "mixtures_seen": dict(sorted(mixtures_seen.items(), key=lambda kv: -kv[1])),
            "pair_mixture": {k: {kk: vv for kk, vv in v.items() if kk != "state"} for k, v in pairs.items()},
            "classification": {"retrieval_overlap": RETRIEVAL_OVERLAP, "mixture_correlation": MIXTURE_CORRELATION}}
    images = {"xi": xi, "recalled": {r["letter"]: r["state"] for r in recalled},
              "mixture": {k: v["state"] for k, v in pairs.items()}}
    return data, images


# --------------------------------------------------------------------------------------------------- figure
def _figure(hop: dict, hop_img: dict, diff: dict, diff_img: dict) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    from experiments.diffusion_analysis import full_size_mathtext_scripts
    full_size_mathtext_scripts()  # mathtext scripts ($d_1$, $m_E$) otherwise print at 0.7 x 6 pt = 4.2 pt
    plt.rcParams.update({"font.size": MIN_FONT_PT, "pdf.fonttype": 42, "font.family": "DejaVu Sans",
                         "savefig.bbox": "standard", "savefig.pad_inches": 0})
    fig = plt.figure(figsize=(PRINT_WIDTH_IN, 3.75))
    gs = GridSpec(3, 10, figure=fig, width_ratios=[1, 1, 1, .3, 1, 1, 1, 1, 1, 1], wspace=.1, hspace=.85,
                  left=.05, right=.998, top=.68, bottom=.003)
    show = dict(cmap="gray_r", vmin=-1, vmax=1, interpolation="nearest")
    colours = {"memorized": "#0072B2", "spurious": "#D55E00", "generalized": "#009E73", "low": "#E69F00",
               "mix": "#CC79A7", "hop": "#000000"}
    axes = {}

    def cell(r, c, img, text, colour="black", title_loc="center"):
        ax = fig.add_subplot(gs[r, c])
        ax.imshow(np.asarray(img).reshape(28, 28), **show)
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(colour)
            spine.set_linewidth(1.1)
        ax.set_title(text, fontsize=MIN_FONT_PT, pad=1.5, color=colour, linespacing=1.1, loc=title_loc)
        axes[(r, c)] = ax
        return ax

    for r, (name, (a, b)) in enumerate(PAIRS):
        for c, letter in enumerate((a, b)):
            ov = hop_img["recalled"][letter]@hop_img["xi"][LETTERS.index(letter)]/784
            ax = cell(r, c, hop_img["recalled"][letter], f"attractor {letter}\n$m_{{{letter}}}$={ov:.2f}")
            if c == 0:
                ax.set_ylabel(name, fontsize=7.5, rotation=0, labelpad=9, va="center")
        mix = hop["pair_mixture"][name]
        sign = "+" if mix["third_sign"] > 0 else "-"
        cell(r, 2, hop_img["mixture"][name],
             f"mixture {a}+{b}{sign}{mix['third']}\n$m_{{{a}}}$={mix['overlaps'][a]:.2f}\n$m_{{{b}}}$={mix['overlaps'][b]:.2f}",
             colours["mix"], title_loc="left")
        col = 4
        for K, regime in REGIMES:
            e, img = diff[f"{name}|{K}"], diff_img[f"{name}|{K}"]
            if regime == "memorized":
                cell(r, col, img["samples"][0], f"mem., {e['predicted_class'][0]}\n$d_1$={e['d1_rms'][0]:.3f}",
                     colours["memorized"])
                cell(r, col+1, img["nearest_train"][0], "nearest\ntraining\nimage", colours["memorized"])
            elif regime == "spurious":
                cell(r, col, img["samples"][0], f"spur., {e['predicted_class'][0]}\n$d_1$={e['d1_rms'][0]:.3f}",
                     colours["spurious"])
                short = {"memorized": "mem.", "spurious": "spur.", "generalized": "gen."}[e["labels"][1]]
                cell(r, col+1, img["samples"][1], f"min $p$={e['confidence'][1]:.2f}\n{short}\n$d_1$={e['d1_rms'][1]:.3f}",
                     colours["low"])
            else:
                for j in range(2):
                    cell(r, col+j, img["samples"][j], f"gen., {e['predicted_class'][j]}\n$d_1$={e['d1_rms'][j]:.3f}",
                         colours["generalized"])
            col += 2

    def x0(c):
        return axes[(0, c)].get_position().x0

    def x1(c):
        return axes[(0, c)].get_position().x1
    fig.text(x0(0), .997, "Hopfield network, N=784", fontsize=7.4, weight="bold", va="top")
    fig.text(x0(0), .965, "6 EMNIST prototypes: retrieval\nattractors and the spurious\n3-mixture", fontsize=MIN_FONT_PT,
             va="top", linespacing=1.15)
    fig.text(x0(4), .997, "Diffusion U-Net, Letters, seed 0", fontsize=7.4, weight="bold", va="top")
    fig.text(x0(4), .965, "Pham labels (mem. = memorized, spur. = spurious, gen. = generalized);\n"
                          "classifier confidence $p$ from the saved run files; $d_1$ in RMS",
             fontsize=MIN_FONT_PT, va="top", linespacing=1.15)
    for c, text in ((4, "K=64:\nmemorized"), (6, "K=512:\ntransitional"), (8, "K=4096:\ngeneralized")):
        fig.text((x0(c)+x1(c+1))/2, .84, text, fontsize=MIN_FONT_PT, va="top", ha="center", weight="bold",
                 linespacing=1.1)
    paths = []
    for ext in ("pdf", "png"):
        path = OUT/f"F8_bridge_hopfield_diffusion.{ext}"
        fig.savefig(path, dpi=300)
        paths.append(str(path.relative_to(ROOT)).replace("\\", "/"))
    plt.close(fig)
    return paths


def _numbers(hop: dict, diff: dict, seed: int) -> str:
    from experiments.diffusion_analysis import Numbers, macro_name
    N = Numbers()
    census = hop["random_start_census"]
    N.add("BridgeHopfieldN", hop["N"], 0)
    N.add("BridgeHopfieldP", hop["P"], 0)
    N.add("BridgeRandomStarts", census["n_random"], 0)
    for k in ("retrieval", "inverted", "mixture", "other"):
        N.add(macro_name("BridgeFrac", k), 100*census["fractions"][k], 1)
    for name, (a, b) in PAIRS:
        mix = hop["pair_mixture"][name]
        p = name.replace("/", "")
        N.add(macro_name("BridgeMixOverlap", p, a), mix["overlaps"][a], 2)
        N.add(macro_name("BridgeMixOverlap", p, b), mix["overlaps"][b], 2)
        N.add(macro_name("BridgeMixOverlapThird", p), mix["overlaps"][mix["third"]], 2)
        N.add_text(macro_name("BridgeMixThird", p), ("+" if mix["third_sign"] > 0 else "-")+mix["third"])
        for K, regime in REGIMES:
            e = diff[f"{name}|{K}"]
            for r in ("memorized", "spurious", "generalized"):
                N.add(macro_name("BridgeFrac", p, f"K{K}", r), 100*e["fractions"][r], 1)
    # All saved samples at K_spur (seed 0), ranges over the three pairs.
    at = [diff[f"{name}|{K}"]["all_samples"] for name, _ in PAIRS for K, regime in REGIMES if regime == "spurious"]
    span = lambda key, i=None: [min(a[key][0] if i is None else a[key] for a in at),
                                max(a[key][1] if i is None else a[key] for a in at)]
    N.add("BridgeKSpur", [K for K, r in REGIMES if r == "spurious"][0], 0)
    N.add("BridgeLowConfidence", at[0]["low_confidence_threshold"], 1)
    lo, hi = span("spurious_d1_rms")
    N.add("BridgeSpurDOneMin", lo, 3)
    N.add("BridgeSpurDOneMax", hi, 3)
    lo, hi = span("spurious_d1_over_tau")
    N.add("BridgeSpurDOneOverTauMax", hi, 1)
    lo, hi = span("tau_M_rms", 0)
    N.add("BridgeTauMRmsMin", lo, 3)
    N.add("BridgeTauMRmsMax", hi, 3)
    for key, macro, scale, digits in (("low_confidence_fraction", "BridgeLowPFrac", 100, 1),
                                      ("low_confidence_generalized_fraction", "BridgeLowPGenFrac", 100, 1),
                                      ("low_confidence_conditional_generalized_fraction", "BridgeLowPCondGen", 100, 0),
                                      ("provisional_spurious_fraction", "BridgeProvSpurFrac", 100, 1),
                                      ("generalized_d1_rms_median", "BridgeGenDOneMedian", 1, 3),
                                      ("spurious_d1_over_tau_median", "BridgeSpurDOneOverTauMedian", 1, 2),
                                      ("spurious_within_two_tau_fraction", "BridgeSpurWithinTwoTau", 100, 0),
                                      ("generalized_d1_over_tau_median", "BridgeGenDOneOverTauMedian", 1, 1)):
        lo, hi = span(key, 0)
        N.add(macro+"Min", scale*lo, digits)
        N.add(macro+"Max", scale*hi, digits)
    n_low_tot = sum(a["n_low_confidence"] for a in at)
    n_low_gen_tot = sum(a["n_low_confidence_generalized"] for a in at)
    N.add("BridgeLowPCountTotal", n_low_tot, 0)
    N.add("BridgeLowPGenCountTotal", n_low_gen_tot, 0)
    if n_low_tot > 0:
        N.add("BridgeLowPCondGenTotal", 100.0 * n_low_gen_tot / n_low_tot, 1)
    lo, hi = span("low_confidence_d1_rms")
    N.add("BridgeLowPDOneMin", lo, 3)
    N.add("BridgeLowPDOneMax", hi, 3)
    N.add("BridgeLowPMinP", min(a["low_confidence_min_p"] for a in at), 2)
    return N.render(source=f"experiments/hopfield_diffusion_bridge.py --seed {seed}")


def main(seed: int = 0, n_random: int = 1000, emnist_root: str | None = None) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    root = emnist_root or str(ROOT/"data/emnist")
    OUT.mkdir(parents=True, exist_ok=True)
    hop, hop_img = _hopfield(seed, root, n_random)
    diff, diff_img = _diffusion_panels(seed, root)
    figures = _figure(hop, hop_img, diff, diff_img)
    report = {"seed": seed, "hopfield": hop, "diffusion": diff, "figures": figures,
              "note": "Hopfield prototypes are EMNIST class means, not the NOVER font set."}
    (OUT/"F8_bridge_data.json").write_text(json.dumps(report, indent=2, default=float)+"\n", encoding="utf-8")
    (OUT/"numbers_bridge.tex").write_text(_numbers(hop, diff, seed), encoding="utf-8")
    print("recall exact:", [r["exact"] for r in hop["recall"]], "census:", hop["random_start_census"]["fractions"])
    for name, mix in hop["pair_mixture"].items():
        print(name, "mixture third", ("+" if mix["third_sign"] > 0 else "-")+mix["third"],
              {k: round(v, 3) for k, v in mix["overlaps"].items()})
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-random", type=int, default=1000)
    parser.add_argument("--emnist-root", default=None)
    args = parser.parse_args()
    main(seed=args.seed, n_random=args.n_random, emnist_root=args.emnist_root)
