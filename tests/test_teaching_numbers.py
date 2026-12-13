"""Exact-result tests for experiments/teaching_numbers.py (Prompt 5.7, teaching paper numbers).

The script reads ONLY existing result files of Part 1 (Ising FSS), Part 2 (Hopfield, the corrected
post-9539b9d CSVs) and Part 3 (RBM exact-test log) and writes results/teaching/numbers_phases.tex
(one \\newcommand per number, each followed by "% source: <file> :: <key>") plus numbers_phases.json.

Formatting rules (tested literally below):
  * fixed(x, d)  = Python f"{x:.{d}f}"                         e.g. Tc -> "2.2710"
  * pct(x, d)    = f"{100*x:.{d}f}"   (fractions -> percent)    e.g. 0.672 -> "67.2"
  * int          = str(int(x))
  * sci(x, d)    = mantissa f"{x:.{d}e}" -> "\\ensuremath{M\\times10^{E}}" (exponent without leading zeros)
  * a value that starts with "-" is wrapped as "\\ensuremath{-...}"
  * SEMs are std(ddof=1)/sqrt(n) over the unit named in the comment (Part 2 capacity: over trials).

Reference values from the reports (exact strings): Tc = 2.2710 +/- 0.0027, gamma/nu = 1.740 +/- 0.011
(results/ising/fss_replicas/fss_errors.json); capacity P = 5: 67.2 +/- 2.3 %, stored/inverted 206/201 of 500
(docs/part2_hopfield/main.tex, corrected numbers of commit 9539b9d); Gaussian-hidden offset P/2 = 1.5 over
256 states (results/rbm/exact_tests/rbm_pytest.txt).
"""
from __future__ import annotations

import json
import math
import pathlib
import re

import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MACRO_RE = re.compile(r"^\\newcommand\{\\([A-Za-z]+)\}\{(.*)\}\s*% source: (\S+) :: (.+)$")


def _run(tmp_path: pathlib.Path, name: str = "a") -> tuple[pathlib.Path, pathlib.Path]:
    from experiments.teaching_numbers import main
    tex = tmp_path / f"{name}.tex"
    js = tmp_path / f"{name}.json"
    main(["--seed", "0", "--root", str(ROOT), "--out-tex", str(tex), "--out-json", str(js)])
    return tex, js


def _macros(tex: pathlib.Path) -> dict[str, tuple[str, str, str]]:
    out: dict[str, tuple[str, str, str]] = {}
    for line in tex.read_text(encoding="utf-8").splitlines():
        if line.startswith("\\newcommand"):
            m = MACRO_RE.match(line)
            assert m, f"macro line without '% source: <file> :: <key>' comment: {line}"
            name, val, src, key = m.groups()
            assert name not in out, f"duplicate macro {name}"
            out[name] = (val, src, key)
    return out


def _fixed(x: float, d: int) -> str:
    s = f"{x:.{d}f}"
    return "\\ensuremath{" + s + "}" if s.startswith("-") else s


def _pct(x: float, d: int) -> str:
    return _fixed(100.0 * x, d)


def _sci(x: float, d: int) -> str:
    mant, exp = f"{x:.{d}e}".split("e")
    return "\\ensuremath{" + mant + "\\times10^{" + str(int(exp)) + "}}"


WORD = {1: "One", 2: "Two", 3: "Three", 5: "Five", 7: "Seven", 10: "Ten", 12: "Twelve", 14: "Fourteen",
        16: "Sixteen", 32: "ThirtyTwo", 48: "FortyEight", 64: "SixtyFour", 96: "NinetySix"}


@pytest.fixture(scope="module")
def generated(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("tn")
    tex, js = _run(tmp)
    return tex, js, _macros(tex)


# ------------------------------------------------------------------ 1. sources exist
def test_every_source_file_exists():
    from experiments.teaching_numbers import SOURCES
    assert SOURCES, "SOURCES must list the input files"
    for rel in SOURCES.values():
        assert (ROOT / rel).is_file(), rel


def test_every_macro_names_an_existing_source_file(generated):
    from experiments.teaching_numbers import SOURCES
    _, _, mac = generated
    assert len(mac) >= 60
    for name, (_, src, key) in mac.items():
        assert src in SOURCES.values(), (name, src)
        assert (ROOT / src).is_file(), (name, src)
        assert key.strip(), name
        assert name.startswith("Ph"), f"{name}: prefix Ph avoids clashes with Dam*/Part 4 macros"


# ------------------------------------------------------------------ 2. Part 1 values
def test_phase1_macros_match_fss_errors_json(generated):
    _, _, mac = generated
    j = json.loads((ROOT / "results/ising/fss_replicas/fss_errors.json").read_text())
    a, b = j["fits"]["all_L"], j["fits"]["exclude_L16"]
    exp = {
        "PhOneTc": _fixed(a["Tc"], 4), "PhOneTcErr": _fixed(a["Tc_err"], 4),
        "PhOneTcCILo": _fixed(a["Tc_ci95"][0], 4), "PhOneTcCIHi": _fixed(a["Tc_ci95"][1], 4),
        "PhOneTcOnsager": _fixed(j["exact"]["Tc_onsager"], 4),
        "PhOneTcSigma": _fixed(a["Tc_minus_onsager_in_sigma"], 2),
        "PhOneTcRelErrPct": _pct(a["Tc_rel_error_vs_onsager"], 3),
        "PhOneGammaNu": _fixed(a["gamma_over_nu"], 3), "PhOneGammaNuErr": _fixed(a["gamma_over_nu_err"], 3),
        "PhOneGammaNuExact": _fixed(j["exact"]["gamma_over_nu"], 2),
        "PhOneGammaNuSigma": _fixed(a["gamma_over_nu_minus_exact_in_sigma"], 2),
        "PhOneTcNoSixteen": _fixed(b["Tc"], 4), "PhOneTcNoSixteenErr": _fixed(b["Tc_err"], 4),
        "PhOneGammaNuNoSixteen": _fixed(b["gamma_over_nu"], 3),
        "PhOneGammaNuNoSixteenErr": _fixed(b["gamma_over_nu_err"], 3),
        "PhOneLList": ", ".join(str(L) for L in j["L"]),
        "PhOneLMin": str(min(j["L"])), "PhOneLMax": str(max(j["L"])), "PhOneNL": str(len(j["L"])),
        "PhOneNRep": str(j["n_rep"]), "PhOneNBoot": str(j["n_boot"]),
        "PhOneSweepsEquil": str(j["sweeps_equil"]), "PhOneSweepsMeas": str(j["sweeps_meas"]),
        "PhOneTMin": _fixed(j["T_grid"][0], 2), "PhOneTMax": _fixed(j["T_grid"][1], 2),
        "PhOneNT": str(int(j["T_grid"][2])), "PhOneRunSeed": str(j["run_seed"]),
    }
    chi = {}
    for row in j["per_L"]:
        w = WORD[row["L"]]
        exp[f"PhOneTpeak{w}"] = _fixed(row["T_peak_mean"], 4)
        exp[f"PhOneTpeakSem{w}"] = _fixed(row["T_peak_sem"], 4)
        exp[f"PhOneChiMax{w}"] = _fixed(row["chi_max_mean"], 2)
        exp[f"PhOneChiMaxSem{w}"] = _fixed(row["chi_max_sem"], 2)
        chi[row["L"]] = row["chi_max_mean"]
    Lmin, Lmax = min(j["L"]), max(j["L"])
    exp["PhOneGammaNuTwoPoint"] = _fixed(math.log(chi[Lmax] / chi[Lmin]) / math.log(Lmax / Lmin), 2)
    meta = json.loads((ROOT / "results/ising/fss_replicas/fss_replicas_meta.json").read_text())
    exp["PhOneWallSeconds"] = _fixed(meta["wall_seconds"], 0)
    for k, v in exp.items():
        assert k in mac, k
        assert mac[k][0] == v, (k, mac[k][0], v)


def test_phase1_reference_strings(generated):
    _, _, mac = generated
    assert mac["PhOneTc"][0] == "2.2710" and mac["PhOneTcErr"][0] == "0.0027"
    assert mac["PhOneGammaNu"][0] == "1.740" and mac["PhOneGammaNuErr"][0] == "0.011"
    assert mac["PhOneTcOnsager"][0] == "2.2692"
    assert mac["PhOneGammaNuSigma"][0] == "\\ensuremath{-0.86}"


# ------------------------------------------------------------------ 3. Part 2 values
def test_phase2_capacity_macros_match_exp2_csv(generated):
    _, _, mac = generated
    d = pd.read_csv(ROOT / "results/hopfield/exp2_results.csv")
    per_trial = d.groupby(["n_patterns", "trial"])["strict_success"].mean()
    Ps = sorted(d["n_patterns"].unique())
    assert Ps == [1, 2, 3, 5, 7, 10, 12, 14]
    for P in Ps:
        x = per_trial.loc[P].to_numpy(float)
        sem = x.std(ddof=1) / math.sqrt(len(x))
        assert mac[f"PhTwoCap{WORD[P]}"][0] == _pct(x.mean(), 1)
        assert mac[f"PhTwoCapSem{WORD[P]}"][0] == _pct(sem, 1)
    n_trials = {len(per_trial.loc[P]) for P in Ps}
    assert n_trials == {50} and mac["PhTwoCapTrials"][0] == "50"
    assert mac["PhTwoCapFive"][0] == "67.2" and mac["PhTwoCapSemFive"][0] == "2.3"
    assert mac["PhTwoCapTen"][0] == "52.0" and mac["PhTwoCapTwelve"][0] == "37.5"
    assert mac["PhTwoCapFourteen"][0] == "24.9"
    # strict and inversion-tolerant agree at 25% corruption (report, Sec. capacity)
    assert (d["strict_success"] == d["inversion_tolerant_success"]).all()


def test_phase2_single_pattern_macros_match_exp1_csv(generated):
    _, _, mac = generated
    e = pd.read_csv(ROOT / "results/hopfield/exp1_results.csv")
    g = e.groupby("corruption_level")
    assert mac["PhTwoOneTrials"][0] == str(int(g.size().iloc[0])) == "50"
    assert mac["PhTwoOneStrictTwentyFive"][0] == _pct(g["strict_success"].mean()[0.25], 1) == "100.0"
    assert mac["PhTwoOneStrictFifty"][0] == _pct(g["strict_success"].mean()[0.5], 1) == "50.0"
    assert mac["PhTwoOneTolFifty"][0] == _pct(g["inversion_tolerant_success"].mean()[0.5], 1) == "100.0"
    assert mac["PhTwoOneStepsTwentyFive"][0] == _fixed(g["steps_to_converge"].mean()[0.25], 1) == "4.1"


def test_phase2_spurious_macros_match_exp2b_csv_and_summary(generated):
    _, _, mac = generated
    b = pd.read_csv(ROOT / "results/hopfield/exp2b_results.csv")
    n = len(b)
    c = b["classification"].value_counts()
    assert mac["PhTwoBTrials"][0] == str(n) == "500"
    for key, cls in [("Stored", "Stored"), ("Inverted", "Inverted"), ("Mixture", "Mixture"),
                     ("Unknown", "Unknown Attractor")]:
        assert mac[f"PhTwoB{key}"][0] == str(int(c[cls]))
        assert mac[f"PhTwoB{key}Pct"][0] == _pct(c[cls] / n, 1)
    assert (mac["PhTwoBStored"][0], mac["PhTwoBInverted"][0]) == ("206", "201")
    assert mac["PhTwoBLegitPct"][0] == _pct((c["Stored"] + c["Inverted"]) / n, 1) == "81.4"
    S, I = int(c["Stored"]), int(c["Inverted"])
    assert mac["PhTwoBStoredInvZ"][0] == _fixed((S - I) / math.sqrt(S + I), 2)
    spur = b[b["classification"].isin(["Mixture", "Unknown Attractor"])]["final_energy"].to_numpy(float)
    leg = b[b["classification"].isin(["Stored", "Inverted"])]["final_energy"].to_numpy(float)
    assert mac["PhTwoBESpur"][0] == _fixed(spur.mean(), 2) == "\\ensuremath{-39.23}"
    assert mac["PhTwoBESpurSem"][0] == _fixed(spur.std(ddof=1) / math.sqrt(len(spur)), 2) == "0.46"
    assert mac["PhTwoBELegit"][0] == _fixed(leg.mean(), 2) == "\\ensuremath{-49.62}"
    assert mac["PhTwoBELegitSem"][0] == _fixed(leg.std(ddof=1) / math.sqrt(len(leg)), 2) == "0.03"
    assert mac["PhTwoBEGap"][0] == _fixed(spur.mean() - leg.mean(), 2) == "10.39"
    txt = (ROOT / "results/hopfield/exp2b_summary.txt").read_text(encoding="utf-8")
    assert mac["PhTwoBUniqueSpurious"][0] == re.search(r"unique spurious attractors:\s*(\d+)", txt).group(1)
    for L in "NOV":
        val = re.search(rf"^\s*{L}: E = (-?[\d.]+)", txt, re.M).group(1)
        assert mac[f"PhTwoBEStored{L}"][0] == _fixed(float(val), 2)


# ------------------------------------------------------------------ 4. Part 3 values
def test_phase25_macros_match_rbm_exact_log(generated):
    _, _, mac = generated
    txt = (ROOT / "results/rbm/exact_tests/rbm_pytest.txt").read_text(encoding="utf-8")
    kv = dict(re.findall(r"(\w+)=([-\w.+]+)", txt))
    assert mac["PhRbmStates"][0] == kv["states"] == "256"
    assert mac["PhRbmNVisible"][0] == str(int(round(math.log2(int(kv["states"]))))) == "8"
    assert mac["PhRbmOffset"][0] == _fixed(float(kv["expected_offset"]), 1) == "1.5"
    assert mac["PhRbmP"][0] == str(int(round(2 * float(kv["expected_offset"])))) == "3"
    assert mac["PhRbmOffsetErr"][0] == _sci(float(kv["offset_max_abs_error"]), 1)
    assert mac["PhRbmOffsetErr"][0] == "\\ensuremath{1.8\\times10^{-15}}"
    assert mac["PhRbmFreeEnergyErr"][0] == _sci(float(kv["free_energy_max_abs_error"]), 1)
    assert mac["PhRbmTV"][0] == _fixed(float(kv["TV"]), 4)
    assert mac["PhRbmChiP"][0] == _fixed(float(kv["chi_square_p"]), 3)
    assert mac["PhRbmRetained"][0] == kv["retained"]
    assert mac["PhRbmTestsPassed"][0] == re.search(r"(\d+) passed", txt).group(1)


# ------------------------------------------------------------------ 5. determinism, seed, committed copy
def test_output_is_deterministic(tmp_path):
    t1, j1 = _run(tmp_path, "a")
    t2, j2 = _run(tmp_path, "b")
    assert t1.read_bytes() == t2.read_bytes()
    assert j1.read_bytes() == j2.read_bytes()


def test_seed_is_written(generated):
    tex, js, mac = generated
    assert mac["PhNumbersSeed"][0] == "0"
    data = json.loads(js.read_text())
    assert data["seed"] == 0
    assert set(data["macros"]) == set(mac)


def test_committed_file_equals_fresh_output(generated):
    tex, js, _ = generated
    committed = ROOT / "results/teaching/numbers_phases.tex"
    assert committed.is_file(), "run: python experiments/teaching_numbers.py --seed 0"
    assert committed.read_bytes() == tex.read_bytes()
    assert (ROOT / "results/teaching/numbers_phases.json").read_bytes() == js.read_bytes()


def test_no_name_clash_with_other_number_files(generated):
    _, _, mac = generated
    names = set()
    for f in ["results/teaching/numbers_teaching.tex", "results/diffusion/analysis/numbers.tex",
              "results/diffusion/analysis/numbers_bridge.tex"]:
        p = ROOT / f
        if p.is_file():
            names |= set(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}", p.read_text(encoding="utf-8")))
    assert not (set(mac) & names)
