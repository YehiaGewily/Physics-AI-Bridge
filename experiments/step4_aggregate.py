"""Aggregate the complete Arm A grid with whole-seed bootstrap intervals."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from diffusion_memory.config import seed_everything
from diffusion_memory.metrics import estimate_K_star
from experiments.step4_gate2_baseline import _write_json


def _ci(values: np.ndarray) -> tuple[float,float]:
    """Return a censored interval if any whole-seed resample lacks an estimate."""
    return tuple(np.quantile(values,[.025,.975])) if np.isfinite(values).all() else (np.nan,np.nan)


def aggregate_frame(frame: pd.DataFrame, *, seed: int, n_boot: int=1000) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Return per-rho/K means, SEMs, CIs and per-rho transition/peak summaries.

    Bootstrap resamples independent seeds jointly across the complete K grid.
    Peak ties use the smallest K. Missing crossings remain censored.
    """
    if frame.duplicated(["rho","seed","K"]).any():
        raise ValueError("duplicate rho/seed/K observations")
    rng=np.random.default_rng(seed)
    summaries=[]
    transitions=[]
    for rho,group in frame.groupby("rho",sort=True):
        seeds=sorted(group.seed.unique())
        grid=sorted(group.K.unique())
        if len(group)!=len(seeds)*len(grid):
            raise ValueError("aggregation requires a complete seed-by-K grid")
        indices=rng.integers(0,len(seeds),(n_boot,len(seeds)))
        columns=[c for c in group.select_dtypes(include=np.number) if c not in ("seed","rho","K")]
        row_by_K={K:{"seed":";".join(map(str,seeds)),"bootstrap_seed":seed,"rho":rho,"K":K} for K in grid}
        for column in columns:
            values=group.pivot(index="seed",columns="K",values=column).loc[seeds,grid].to_numpy()
            bootstrap=values[indices].mean(axis=1)
            for j,K in enumerate(grid):
                sample=values[:,j]
                # No dropna: an absent seed crossing is a censored aggregate.
                low,high=_ci(bootstrap[:,j])
                row_by_K[K].update({column+"_mean":float(sample.mean()),
                    column+"_sem":float(np.std(sample,ddof=1)/np.sqrt(len(sample))) if len(sample)>1 else np.nan,
                    column+"_ci_low":low,column+"_ci_high":high})
        star=estimate_K_star(group[["seed","K","pham_full_memorized_fraction"]].rename(
            columns={"pham_full_memorized_fraction":"memorized_fraction"}),seed=seed,n_boot=n_boot)
        spur=group.pivot(index="seed",columns="K",values="pham_full_spurious_fraction").loc[seeds,grid].to_numpy()
        peaks=np.asarray(grid)[np.argmax(spur[indices].mean(1),axis=1)]
        peak=int(grid[int(np.argmax(spur.mean(0)))])
        per_seed_peaks=np.asarray(grid)[np.argmax(spur,axis=1)]
        per_seed_stars=np.asarray(list(star["per_seed"].values()),dtype=float)
        band=np.asarray(grid)[spur.mean(0)>.1]
        transition={"seed":";".join(map(str,seeds)),"bootstrap_seed":seed,"rho":rho,
            "K_star":star["estimate"],"K_star_ci_low":star["ci95"][0],"K_star_ci_high":star["ci95"][1],
            "K_star_seed_mean":float(per_seed_stars.mean()),
            "K_star_seed_sem":float(per_seed_stars.std(ddof=1)/np.sqrt(len(seeds))),
            "K_star_ci_width_decades":star["ci_width_decades"],"K_star_bootstrap_valid":star["bootstrap_valid"],
            "K_spur":peak,"K_spur_ci_low":_ci(peaks)[0],"K_spur_ci_high":_ci(peaks)[1],
            "K_spur_seed_mean":float(per_seed_peaks.mean()),
            "K_spur_seed_sem":float(per_seed_peaks.std(ddof=1)/np.sqrt(len(seeds))),
            "spurious_band_min_K":float(band[0]) if len(band) else np.nan,
            "spurious_band_max_K":float(band[-1]) if len(band) else np.nan,
            "spurious_band_width_decades":float(np.log10(band[-1]/band[0])) if len(band) else 0.,
            "n_boot":n_boot}
        transitions.append(transition)
        for row in row_by_K.values():
            row.update({k:v for k,v in transition.items() if k not in ("seed","rho")})
            summaries.append(row)
    return pd.DataFrame(summaries),pd.DataFrame(transitions)


def aggregate_armA(*, seed: int=0, output: Path | None=None) -> dict:
    """Read hash-verified manifest entries and aggregate all 96 completed models."""
    out=output or ROOT/"results/step4/armA"
    manifest=json.loads((out/"run_manifest.json").read_text())
    entries=manifest["runs"]
    if len(entries)!=96 or len({(r["rho"],r["seed"],r["K"]) for r in entries})!=96:
        raise ValueError("Arm A must contain exactly 96 distinct completed models")
    rows=[]
    for entry in entries:
        path=ROOT/entry["path"]
        metrics=json.loads((path/"metrics.json").read_text())
        if metrics["config_hash"]!=entry["evaluation_config_hash"]:
            raise ValueError(f"evaluation identity changed: {path}")
        row={k:v for k,v in metrics.items() if not isinstance(v,(dict,list))}
        row.update(rho=entry["rho"],source_run=entry["path"],reused=entry["reused"])
        rows.append(row)
    frame=pd.DataFrame(rows).sort_values(["rho","seed","K"])
    frame.to_csv(out/"summary.csv",index=False,na_rep="NaN")
    summary,transitions=aggregate_frame(frame,seed=seed,n_boot=manifest["config"]["n_bootstrap"])
    summary.to_csv(out/"seed_summary.csv",index=False,na_rep="NaN")
    transitions.to_csv(out/"transitions.csv",index=False,na_rep="NaN")
    report={"seed":seed,"run_count":len(frame),"reused_runs":int(frame.reused.sum()),
        "trained_runs":int((~frame.reused).sum()),"transition_policy":"primary pham_full; log-K interpolation",
        "uncertainty":"whole-seed bootstrap; mean +/- SEM with ddof=1; no omitted absent crossings",
        "transitions":transitions.to_dict("records"),
        "training_seconds_total_new":float(frame.loc[~frame.reused,"training_seconds"].sum())}
    _write_json(out/"armA_report.json",report)
    _plot(summary,out)
    print(transitions.to_string(index=False),flush=True)
    return report


def _plot(summary: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(2,4,figsize=(16,7))
    for j,(rho,group) in enumerate(summary.groupby("rho",sort=True)):
        for label in ("memorized","spurious","generalized"):
            key="pham_full_"+label+"_fraction"
            axes[0,j].errorbar(group.K,group[key+"_mean"],yerr=group[key+"_sem"],marker="o",label=label)
        for kind in ("sign","latent"):
            key="t_S_"+kind
            axes[1,j].errorbar(group.K,group[key+"_mean"],yerr=group[key+"_sem"],marker="o",label=kind)
            axes[1,j].axhline(group["t_S_exact_"+kind+"_mean"].iloc[0],ls="--",alpha=.6)
        axes[0,j].set(title=f"rho={rho:g}",xscale="log",ylim=(-.03,1.03),ylabel="primary fraction")
        axes[1,j].set(xscale="log",xlabel="K",ylabel="OU tS at 0.775")
    axes[0,0].legend(fontsize=8)
    axes[1,0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/"armA_grid.png",dpi=160)
    plt.close(fig)


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm",choices=["A"],default="A")
    parser.add_argument("--seed",type=int,default=0)
    args=parser.parse_args()
    seed_everything(args.seed)
    aggregate_armA(seed=args.seed)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
