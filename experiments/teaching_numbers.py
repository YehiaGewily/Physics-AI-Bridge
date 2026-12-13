"""Teaching paper (Prompt 5.7): LaTeX macros for the Part 1-3 numbers.

Reads ONLY existing result files (no simulation is run):
  * Part 1 (2D Ising, finite-size scaling): results/ising/fss_replicas/fss_errors.json, results/ising/fss_replicas/fss_replicas_meta.json
  * Part 2 (Hopfield, corrected CSVs of commit 9539b9d): results/hopfield/exp1_results.csv,
    results/hopfield/exp2_results.csv, results/hopfield/exp2b_results.csv, results/hopfield/exp2b_summary.txt
  * Part 3 (RBM = Hopfield with hidden units, exact tests): results/rbm/exact_tests/rbm_pytest.txt

Writes results/teaching/numbers_phases.tex (one \\newcommand per line, each followed by
"% source: <file> :: <key>") and results/teaching/numbers_phases.json (seed, values, sources).

Formatting rules (also tested in tests/test_teaching_numbers.py):
  fixed(x, d) = f"{x:.{d}f}"; pct(x, d) = fixed(100 x, d); int -> str(int);
  sci(x, d)   = mantissa f"{x:.{d}e}" written as \\ensuremath{M\\times10^{E}};
  a value starting with "-" is wrapped in \\ensuremath{...}.
SEM = std(ddof=1)/sqrt(n). Part 2 capacity: per-trial strict accuracy (mean over the P stored patterns of one
trial), SEM over the 50 trials, exactly as experiments/hopfield_capacity.py computes it.

The output does not depend on the seed (no randomness); --seed exists by convention and is written to both files.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from typing import Optional, Sequence

import numpy as np
import pandas as pd

SOURCES: dict[str, str] = {
    "fss": "results/ising/fss_replicas/fss_errors.json",
    "fss_meta": "results/ising/fss_replicas/fss_replicas_meta.json",
    "exp1": "results/hopfield/exp1_results.csv",
    "exp2": "results/hopfield/exp2_results.csv",
    "exp2b": "results/hopfield/exp2b_results.csv",
    "exp2b_txt": "results/hopfield/exp2b_summary.txt",
    "rbm": "results/rbm/exact_tests/rbm_pytest.txt",
    "script": "experiments/teaching_numbers.py",  # source of the --seed value only
}

WORD = {1: "One", 2: "Two", 3: "Three", 5: "Five", 7: "Seven", 10: "Ten", 12: "Twelve", 14: "Fourteen",
        16: "Sixteen", 32: "ThirtyTwo", 48: "FortyEight", 64: "SixtyFour", 96: "NinetySix"}


def fixed(x: float, d: int) -> str:
    """Fixed-point string with d decimals; negative values are wrapped in \\ensuremath."""
    s = f"{float(x):.{d}f}"
    return "\\ensuremath{" + s + "}" if s.startswith("-") else s


def pct(x: float, d: int) -> str:
    """A fraction written as a percentage with d decimals (no % sign)."""
    return fixed(100.0 * float(x), d)


def sci(x: float, d: int) -> str:
    """Scientific notation M x 10^E with d mantissa decimals, in math mode."""
    mant, exp = f"{float(x):.{d}e}".split("e")
    return "\\ensuremath{" + mant + "\\times10^{" + str(int(exp)) + "}}"


def sem(x: np.ndarray) -> float:
    """Standard error of the mean, std(ddof=1)/sqrt(n)."""
    x = np.asarray(x, dtype=float)
    return float(x.std(ddof=1) / math.sqrt(len(x)))


class Macros:
    """Ordered collection of (name, value, source file, key)."""

    def __init__(self) -> None:
        self.items: list[tuple[str, str, str, str]] = []
        self.raw: dict[str, object] = {}

    def add(self, name: str, value: str, src: str, key: str, raw: object = None) -> None:
        if not re.fullmatch(r"Ph[A-Za-z]+", name):
            raise ValueError(f"bad macro name {name}")
        if any(n == name for n, *_ in self.items):
            raise ValueError(f"duplicate macro {name}")
        self.items.append((name, value, src, key))
        self.raw[name] = value if raw is None else raw


def phase1(root: str, M: Macros) -> None:
    """Part 1: Tc and gamma/nu from finite-size scaling, with bootstrap errors."""
    src = SOURCES["fss"]
    j = json.load(open(os.path.join(root, src), encoding="utf-8"))
    a, b = j["fits"]["all_L"], j["fits"]["exclude_L16"]
    M.add("PhOneTc", fixed(a["Tc"], 4), src, "fits.all_L.Tc", a["Tc"])
    M.add("PhOneTcErr", fixed(a["Tc_err"], 4), src, "fits.all_L.Tc_err (bootstrap std)", a["Tc_err"])
    M.add("PhOneTcCILo", fixed(a["Tc_ci95"][0], 4), src, "fits.all_L.Tc_ci95[0]", a["Tc_ci95"][0])
    M.add("PhOneTcCIHi", fixed(a["Tc_ci95"][1], 4), src, "fits.all_L.Tc_ci95[1]", a["Tc_ci95"][1])
    M.add("PhOneTcOnsager", fixed(j["exact"]["Tc_onsager"], 4), src, "exact.Tc_onsager", j["exact"]["Tc_onsager"])
    M.add("PhOneTcSigma", fixed(a["Tc_minus_onsager_in_sigma"], 2), src, "fits.all_L.Tc_minus_onsager_in_sigma",
          a["Tc_minus_onsager_in_sigma"])
    M.add("PhOneTcRelErrPct", pct(a["Tc_rel_error_vs_onsager"], 3), src,
          "100 * fits.all_L.Tc_rel_error_vs_onsager", a["Tc_rel_error_vs_onsager"])
    M.add("PhOneGammaNu", fixed(a["gamma_over_nu"], 3), src, "fits.all_L.gamma_over_nu", a["gamma_over_nu"])
    M.add("PhOneGammaNuErr", fixed(a["gamma_over_nu_err"], 3), src, "fits.all_L.gamma_over_nu_err",
          a["gamma_over_nu_err"])
    M.add("PhOneGammaNuExact", fixed(j["exact"]["gamma_over_nu"], 2), src, "exact.gamma_over_nu",
          j["exact"]["gamma_over_nu"])
    M.add("PhOneGammaNuSigma", fixed(a["gamma_over_nu_minus_exact_in_sigma"], 2), src,
          "fits.all_L.gamma_over_nu_minus_exact_in_sigma", a["gamma_over_nu_minus_exact_in_sigma"])
    M.add("PhOneTcNoSixteen", fixed(b["Tc"], 4), src, "fits.exclude_L16.Tc", b["Tc"])
    M.add("PhOneTcNoSixteenErr", fixed(b["Tc_err"], 4), src, "fits.exclude_L16.Tc_err", b["Tc_err"])
    M.add("PhOneGammaNuNoSixteen", fixed(b["gamma_over_nu"], 3), src, "fits.exclude_L16.gamma_over_nu",
          b["gamma_over_nu"])
    M.add("PhOneGammaNuNoSixteenErr", fixed(b["gamma_over_nu_err"], 3), src, "fits.exclude_L16.gamma_over_nu_err",
          b["gamma_over_nu_err"])
    Ls = [int(L) for L in j["L"]]
    M.add("PhOneLList", ", ".join(str(L) for L in Ls), src, "L", Ls)
    M.add("PhOneLMin", str(min(Ls)), src, "min(L)")
    M.add("PhOneLMax", str(max(Ls)), src, "max(L)")
    M.add("PhOneNL", str(len(Ls)), src, "len(L)")
    M.add("PhOneNRep", str(int(j["n_rep"])), src, "n_rep")
    M.add("PhOneNBoot", str(int(j["n_boot"])), src, "n_boot")
    M.add("PhOneSweepsEquil", str(int(j["sweeps_equil"])), src, "sweeps_equil")
    M.add("PhOneSweepsMeas", str(int(j["sweeps_meas"])), src, "sweeps_meas")
    M.add("PhOneTMin", fixed(j["T_grid"][0], 2), src, "T_grid[0]", j["T_grid"][0])
    M.add("PhOneTMax", fixed(j["T_grid"][1], 2), src, "T_grid[1]", j["T_grid"][1])
    M.add("PhOneNT", str(int(j["T_grid"][2])), src, "T_grid[2] (number of temperatures)")
    M.add("PhOneRunSeed", str(int(j["run_seed"])), src, "run_seed")
    chi: dict[int, float] = {}
    for row in j["per_L"]:
        L = int(row["L"])
        w = WORD[L]
        M.add(f"PhOneTpeak{w}", fixed(row["T_peak_mean"], 4), src, f"per_L[L={L}].T_peak_mean", row["T_peak_mean"])
        M.add(f"PhOneTpeakSem{w}", fixed(row["T_peak_sem"], 4), src, f"per_L[L={L}].T_peak_sem", row["T_peak_sem"])
        M.add(f"PhOneChiMax{w}", fixed(row["chi_max_mean"], 2), src, f"per_L[L={L}].chi_max_mean",
              row["chi_max_mean"])
        M.add(f"PhOneChiMaxSem{w}", fixed(row["chi_max_sem"], 2), src, f"per_L[L={L}].chi_max_sem",
              row["chi_max_sem"])
        chi[L] = float(row["chi_max_mean"])
    lo, hi = min(Ls), max(Ls)
    two = math.log(chi[hi] / chi[lo]) / math.log(hi / lo)
    M.add("PhOneGammaNuTwoPoint", fixed(two, 2), src,
          f"ln(chi_max_mean[L={hi}]/chi_max_mean[L={lo}]) / ln({hi}/{lo}) (derived)", two)
    msrc = SOURCES["fss_meta"]
    meta = json.load(open(os.path.join(root, msrc), encoding="utf-8"))
    M.add("PhOneWallSeconds", fixed(meta["wall_seconds"], 0), msrc, "wall_seconds", meta["wall_seconds"])


def phase2(root: str, M: Macros) -> None:
    """Part 2: Hopfield single-pattern recall, capacity and spurious states (corrected post-9539b9d CSVs)."""
    s1 = SOURCES["exp1"]
    e = pd.read_csv(os.path.join(root, s1))
    g = e.groupby("corruption_level")
    sizes = g.size()
    if sizes.nunique() != 1:
        raise ValueError("exp1: unequal trial counts per corruption level")
    M.add("PhTwoOneTrials", str(int(sizes.iloc[0])), s1, "rows per corruption_level")
    ms, mt, st = g["strict_success"].mean(), g["inversion_tolerant_success"].mean(), g["steps_to_converge"].mean()
    M.add("PhTwoOneStrictTwentyFive", pct(ms[0.25], 1), s1, "mean strict_success at corruption_level 0.25", ms[0.25])
    M.add("PhTwoOneStrictFifty", pct(ms[0.5], 1), s1, "mean strict_success at corruption_level 0.5", ms[0.5])
    M.add("PhTwoOneTolFifty", pct(mt[0.5], 1), s1, "mean inversion_tolerant_success at corruption_level 0.5",
          mt[0.5])
    M.add("PhTwoOneStepsTwentyFive", fixed(st[0.25], 1), s1, "mean steps_to_converge at corruption_level 0.25",
          st[0.25])

    s2 = SOURCES["exp2"]
    d = pd.read_csv(os.path.join(root, s2))
    per_trial = d.groupby(["n_patterns", "trial"])["strict_success"].mean()
    Ps = sorted(int(P) for P in d["n_patterns"].unique())
    ntr = {len(per_trial.loc[P]) for P in Ps}
    if len(ntr) != 1:
        raise ValueError("exp2: unequal trial counts")
    M.add("PhTwoCapTrials", str(ntr.pop()), s2, "trials per n_patterns")
    M.add("PhTwoCapPList", ", ".join(str(P) for P in Ps), s2, "n_patterns values", Ps)
    for P in Ps:
        x = per_trial.loc[P].to_numpy(float)
        M.add(f"PhTwoCap{WORD[P]}", pct(x.mean(), 1), s2,
              f"mean over trials of per-trial strict_success, n_patterns={P} (percent)", float(x.mean()))
        M.add(f"PhTwoCapSem{WORD[P]}", pct(sem(x), 1), s2,
              f"SEM over trials of per-trial strict_success, n_patterns={P} (percent)", sem(x))

    s3 = SOURCES["exp2b"]
    b = pd.read_csv(os.path.join(root, s3))
    n = len(b)
    c = b["classification"].value_counts()
    M.add("PhTwoBTrials", str(n), s3, "rows (random initial states)")
    for key, cls in [("Stored", "Stored"), ("Inverted", "Inverted"), ("Mixture", "Mixture"),
                     ("Unknown", "Unknown Attractor")]:
        M.add(f"PhTwoB{key}", str(int(c[cls])), s3, f"count classification == '{cls}'")
        M.add(f"PhTwoB{key}Pct", pct(c[cls] / n, 1), s3, f"percent classification == '{cls}'", float(c[cls] / n))
    S, I = int(c["Stored"]), int(c["Inverted"])
    M.add("PhTwoBLegitPct", pct((S + I) / n, 1), s3, "percent Stored + Inverted", (S + I) / n)
    z = (S - I) / math.sqrt(S + I)
    M.add("PhTwoBStoredInvZ", fixed(z, 2), s3, "(Stored - Inverted)/sqrt(Stored + Inverted) (derived)", z)
    spur = b[b["classification"].isin(["Mixture", "Unknown Attractor"])]["final_energy"].to_numpy(float)
    leg = b[b["classification"].isin(["Stored", "Inverted"])]["final_energy"].to_numpy(float)
    M.add("PhTwoBESpur", fixed(spur.mean(), 2), s3, "mean final_energy of Mixture + Unknown Attractor",
          float(spur.mean()))
    M.add("PhTwoBESpurSem", fixed(sem(spur), 2), s3, "SEM final_energy of Mixture + Unknown Attractor", sem(spur))
    M.add("PhTwoBELegit", fixed(leg.mean(), 2), s3, "mean final_energy of Stored + Inverted", float(leg.mean()))
    M.add("PhTwoBELegitSem", fixed(sem(leg), 2), s3, "SEM final_energy of Stored + Inverted", sem(leg))
    gap = float(spur.mean() - leg.mean())
    M.add("PhTwoBEGap", fixed(gap, 2), s3, "mean spurious - mean stored/inverted final_energy", gap)

    s4 = SOURCES["exp2b_txt"]
    txt = open(os.path.join(root, s4), encoding="utf-8").read()
    M.add("PhTwoBUniqueSpurious", re.search(r"unique spurious attractors:\s*(\d+)", txt).group(1), s4,
          "Number of unique spurious attractors")
    for L in "NOV":
        val = float(re.search(rf"^\s*{L}: E = (-?[\d.]+)", txt, re.M).group(1))
        M.add(f"PhTwoBEStored{L}", fixed(val, 2), s4, f"Energy of stored patterns, {L}", val)


def phase25(root: str, M: Macros) -> None:
    """Part 3: exact RBM tests, including the Gaussian-hidden = Hopfield equivalence check."""
    src = SOURCES["rbm"]
    txt = open(os.path.join(root, src), encoding="utf-8").read()
    kv = dict(re.findall(r"(\w+)=([-\w.+]+)", txt))
    states = int(kv["states"])
    off = float(kv["expected_offset"])
    M.add("PhRbmStates", str(states), src, "states")
    M.add("PhRbmNVisible", str(int(round(math.log2(states)))), src, "log2(states) (derived)")
    M.add("PhRbmOffset", fixed(off, 1), src, "expected_offset (= P/2)", off)
    M.add("PhRbmP", str(int(round(2 * off))), src, "2 * expected_offset (derived)")
    M.add("PhRbmOffsetErr", sci(float(kv["offset_max_abs_error"]), 1), src, "offset_max_abs_error",
          float(kv["offset_max_abs_error"]))
    M.add("PhRbmFreeEnergyErr", sci(float(kv["free_energy_max_abs_error"]), 1), src, "free_energy_max_abs_error",
          float(kv["free_energy_max_abs_error"]))
    M.add("PhRbmTV", fixed(float(kv["TV"]), 4), src, "TV (Gibbs vs enumerated)", float(kv["TV"]))
    M.add("PhRbmChiP", fixed(float(kv["chi_square_p"]), 3), src, "chi_square_p", float(kv["chi_square_p"]))
    M.add("PhRbmRetained", kv["retained"], src, "retained (Gibbs samples)")
    M.add("PhRbmTestsPassed", re.search(r"(\d+) passed", txt).group(1), src, "'N passed' line")


def collect(root: str, seed: int) -> Macros:
    """Build every macro from the result files under ``root``."""
    M = Macros()
    M.add("PhNumbersSeed", str(int(seed)), SOURCES["script"], "--seed", int(seed))
    phase1(root, M)
    phase2(root, M)
    phase25(root, M)
    return M


def render(M: Macros) -> str:
    """LaTeX text: header plus one '\\newcommand{\\X}{v}  % source: file :: key' line per macro."""
    lines = ["% Generated by experiments/teaching_numbers.py from Part 1-3 result files. Do not edit by hand.",
             "% Each line: \\newcommand{\\Name}{value}  % source: <file> :: <key>"]
    for name, val, src, key in M.items:
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}  % source: {src} :: {key}")
    return "\n".join(lines) + "\n"


def main(argv: Optional[Sequence[str]] = None) -> None:
    """CLI: python experiments/teaching_numbers.py --seed 0."""
    here = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=0, help="seed (no randomness is used; written to the outputs)")
    p.add_argument("--root", default=here, help="repository root")
    p.add_argument("--out-tex", default=None)
    p.add_argument("--out-json", default=None)
    a = p.parse_args(argv)
    random.seed(a.seed)
    np.random.seed(a.seed)
    try:  # convention (AGENTS.md rule 3); torch is optional here
        import torch
        torch.manual_seed(a.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(a.seed)
    except ImportError:
        pass
    out_tex = a.out_tex or os.path.join(a.root, "results", "teaching", "numbers_phases.tex")
    out_json = a.out_json or os.path.join(a.root, "results", "teaching", "numbers_phases.json")
    M = collect(a.root, a.seed)
    with open(out_tex, "w", encoding="utf-8", newline="\n") as f:
        f.write(render(M))
    js = {"seed": int(a.seed), "script": "experiments/teaching_numbers.py", "sources": SOURCES,
          "macros": {n: {"value": v, "source": s, "key": k, "raw": M.raw[n]} for n, v, s, k in M.items}}
    with open(out_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(js, f, indent=2, sort_keys=False, default=float)
        f.write("\n")
    print(f"wrote {out_tex} ({len(M.items)} macros) and {out_json}")


if __name__ == "__main__":
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
    main()
