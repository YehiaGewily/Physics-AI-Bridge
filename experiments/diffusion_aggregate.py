"""Aggregate the complete Mixtures (96 runs) or Letters (45 runs) grid with whole-seed bootstrap intervals.

Letters stores three label policies per run, and K*, K_spur and the spurious peak are computed for each:
pham_full (preregistered, pair-calibrated tau_M), rms01 (fixed L2 = 0.1 sqrt(784) = 2.80 for every pair) and
provisional (d1/d2 < 1/3, then classifier confidence < 0.7 for "spurious").

Usage: python experiments/diffusion_aggregate.py --arm A|B --seed 0
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import yaml

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from diffusion_memory.paths import resolve_result_path
from diffusion_memory.config import seed_everything
from diffusion_memory.metrics import estimate_K_star
from experiments.diffusion_baseline_check import _write_json


def _ci(values: np.ndarray) -> tuple[float,float]:
    """Return a censored interval if any whole-seed resample lacks an estimate."""
    return tuple(np.quantile(values,[.025,.975])) if np.isfinite(values).all() else (np.nan,np.nan)


def aggregate_frame(frame: pd.DataFrame, *, seed: int, n_boot: int=1000,
                    group: str="rho") -> tuple[pd.DataFrame,pd.DataFrame]:
    """Return per-level/K means, SEMs, CIs and per-level transition/peak summaries (primary pham_full labels).

    ``group`` names the correlation-level column ("rho" in Mixtures, "pair" in Letters).
    Bootstrap resamples independent seeds jointly across the complete K grid.
    Peak ties use the smallest K. Missing crossings remain censored.
    """
    level_name=group
    if frame.duplicated([level_name,"seed","K"]).any():
        raise ValueError(f"duplicate {level_name}/seed/K observations")
    rng=np.random.default_rng(seed)
    summaries=[]
    transitions=[]
    for rho,group in frame.groupby(level_name,sort=True):
        seeds=sorted(group.seed.unique())
        grid=sorted(group.K.unique())
        if len(group)!=len(seeds)*len(grid):
            raise ValueError("aggregation requires a complete seed-by-K grid")
        indices=rng.integers(0,len(seeds),(n_boot,len(seeds)))
        columns=[c for c in group.select_dtypes(include=np.number) if c not in ("seed",level_name,"K")]
        row_by_K={K:{"seed":";".join(map(str,seeds)),"bootstrap_seed":seed,level_name:rho,"K":K} for K in grid}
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
        transition={"seed":";".join(map(str,seeds)),"bootstrap_seed":seed,level_name:rho,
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
            row.update({k:v for k,v in transition.items() if k not in ("seed",level_name)})
            summaries.append(row)
    return pd.DataFrame(summaries),pd.DataFrame(transitions)


ARM_B_POLICIES=("pham_full","rms01","provisional")
POLICY_PREFIX={"pham_full":"pham_full","rms01":"rms01_full","provisional":"provisional"}
POLICY_DESCRIPTION={
    "pham_full":"preregistered Pham et al. Eqs. 9-11 on the full 2000 pool; pair-calibrated histogram tau_M",
    "rms01":"Pham et al. Eqs. 9-11 on the full 2000 pool; fixed L2 threshold 0.1*sqrt(784)=2.80 for every pair",
    "provisional":"d1/d2 < 1/3 (Gu et al. 2023) memorized; otherwise classifier max probability < 0.7 spurious"}


def policy_transitions(frame: pd.DataFrame, *, group: str, policies=ARM_B_POLICIES, seed: int,
                       n_boot: int=1000) -> pd.DataFrame:
    """K*, K_spur, spurious peak and band per (correlation level, label policy), long format.

    K* is the first seed-mean memorized-fraction crossing of 0.5, log-K interpolated; its CI resamples whole
    seeds (diffusion_memory.metrics.estimate_K_star, same seed). K_spur is the argmax of the seed-mean spurious
    curve (ties: smallest K); its CI uses one whole-seed bootstrap index table per level, drawn from
    np.random.default_rng(seed) in level order, as in aggregate_frame. The band is the set of K whose seed-mean
    spurious fraction is > 0.1; "no >10% band" is reported when it is empty.
    """
    if frame.duplicated([group,"seed","K"]).any():
        raise ValueError(f"duplicate {group}/seed/K observations")
    rng=np.random.default_rng(seed)
    rows=[]
    for level,level_frame in frame.groupby(group,sort=True):
        seeds=sorted(level_frame.seed.unique())
        grid=sorted(level_frame.K.unique())
        if len(level_frame)!=len(seeds)*len(grid):
            raise ValueError("aggregation requires a complete seed-by-K grid")
        indices=rng.integers(0,len(seeds),(n_boot,len(seeds)))
        K=np.asarray(grid)
        for policy in policies:
            prefix=POLICY_PREFIX.get(policy,policy)
            star=estimate_K_star(level_frame[["seed","K",prefix+"_memorized_fraction"]].rename(
                columns={prefix+"_memorized_fraction":"memorized_fraction"}),seed=seed,n_boot=n_boot)
            stars=np.asarray(list(star["per_seed"].values()),dtype=float)
            spur=level_frame.pivot(index="seed",columns="K",values=prefix+"_spurious_fraction").loc[seeds,grid].to_numpy()
            mean_curve=spur.mean(0)
            j=int(np.argmax(mean_curve))
            peaks=K[np.argmax(spur[indices].mean(1),axis=1)]
            per_seed_peaks=K[np.argmax(spur,axis=1)]
            band=K[mean_curve>.1]
            rows.append({group:level,"label_policy":policy,"policy_description":POLICY_DESCRIPTION.get(policy,policy),
                "seed":";".join(map(str,seeds)),"bootstrap_seed":seed,"n_boot":n_boot,
                "K_star":star["estimate"],"K_star_ci_low":star["ci95"][0],"K_star_ci_high":star["ci95"][1],
                "K_star_seed_mean":float(stars.mean()),"K_star_seed_sem":float(stars.std(ddof=1)/np.sqrt(len(stars))),
                "K_star_bootstrap_valid":star["bootstrap_valid"],
                "K_spur":int(K[j]),"K_spur_ci_low":_ci(peaks)[0],"K_spur_ci_high":_ci(peaks)[1],
                "K_spur_seed_mean":float(per_seed_peaks.mean()),
                "K_spur_seed_sem":float(per_seed_peaks.std(ddof=1)/np.sqrt(len(seeds))),
                "spurious_peak_mean":float(mean_curve[j]),
                "spurious_peak_sem":float(spur[:,j].std(ddof=1)/np.sqrt(len(seeds))),
                "spurious_peak_max_single_seed":float(spur.max()),
                "spurious_edge_min_K_mean":float(mean_curve[0]),"spurious_edge_max_K_mean":float(mean_curve[-1]),
                "has_band":bool(len(band)),"band_statement":"spurious band (>10%)" if len(band) else "no >10% band",
                "spurious_band_min_K":float(band[0]) if len(band) else np.nan,
                "spurious_band_max_K":float(band[-1]) if len(band) else np.nan,
                "spurious_band_width_decades":float(np.log10(band[-1]/band[0])) if len(band) else 0.})
    return pd.DataFrame(rows)


def flatten_armB_metrics(metrics: dict) -> dict:
    """One flat row per Letters run: scalars plus t_S CI, eps sensitivity, per-regime and variance fields."""
    row={k:v for k,v in metrics.items() if not isinstance(v,(dict,list))}
    row["pair"]=str(metrics["pair"]).replace("_","/")
    boot=metrics.get("t_S_bootstrap",{})
    row["t_S_ci95_low"],row["t_S_ci95_high"]=(boot.get("ci95") or [np.nan,np.nan])
    row["t_S_valid_resamples"]=boot.get("valid_resamples",np.nan)
    for scale,value in metrics.get("collapse_sensitivity",{}).items():
        row[f"t_C_eps{scale}"]=value
    regimes=metrics.get("per_regime",{})
    for regime in ("memorized","spurious","generalized"):
        entry=regimes.get(regime)
        row[f"{regime}_n_base"]=int(entry["n_base"]) if entry else 0
        row[f"{regime}_t_S"]=float(entry["t_S_classifier"]) if entry else np.nan
        row[f"{regime}_t_C"]=float(entry["t_C_distance"]) if entry else np.nan
    for key,value in metrics.get("variance",{}).items():
        if not isinstance(value,str):
            row[key]=value
    variance=metrics.get("variance",{})
    if "within_var_generated" in variance and "within_var_population" in variance:
        row["within_var_ratio"]=variance["within_var_generated"]/variance["within_var_population"]
    for key,value in metrics.get("training",{}).items():
        if key!="seed" and not isinstance(value,str):
            row[key]=value
    row["data_sha256"]=metrics.get("identity",{}).get("data_sha256")
    return row


def load_armB_grid(grid: Path) -> pd.DataFrame:
    """Read every run_manifest_shard*of*.json, check each run's metrics against its manifest entry."""
    pairs={p["name"]:p for p in yaml.safe_load((ROOT/"configs/emnist_pairs_letters.yaml").read_text())["pairs"]}
    rows=[]
    for path in sorted(Path(grid).glob("run_manifest_shard*of*.json")):
        manifest=json.loads(path.read_text())
        for entry in manifest["runs"]:
            run=ROOT/resolve_result_path(entry["path"])
            metrics=json.loads((run/"metrics.json").read_text())
            if metrics["config_hash"]!=entry["config_hash"] or metrics["identity"]["data_sha256"]!=entry["data_sha256"]:
                raise ValueError(f"metrics.json does not match its manifest entry: {run}")
            row=flatten_armB_metrics(metrics)
            meta=pairs[row["pair"]]
            row.update(grid_config_hash=manifest["config_hash"],manifest=path.name,source_run=entry["path"],
                       binary_overlap=meta["binary_overlap"],separation_ratio=meta["separation_ratio"],
                       lambda_sep=meta["lambda_sep"],lambda_1=meta["lambda_1"],u1_dot_dir=meta["u1_dot_dir"])
            rows.append(row)
    frame=pd.DataFrame(rows)
    if frame.duplicated(["pair","seed","K"]).any():
        raise ValueError("a pair/seed/K run appears in more than one manifest")
    order={p:i for i,p in enumerate(pairs)}
    return frame.sort_values(["pair","seed","K"],key=lambda c:c.map(order) if c.name=="pair" else c).reset_index(drop=True)


def aggregate_armB(*, seed: int=0, n_boot: int=1000, grid: Path | None=None, output: Path | None=None) -> dict:
    """Aggregate the 45 Letters runs into summary, seed_summary, transitions (3 policies) and armB_report.json."""
    grid=grid or ROOT/"results/diffusion/emnist_pairs/grid"
    out=output or ROOT/"results/diffusion/emnist_pairs"
    frame=load_armB_grid(grid)
    if len(frame)!=45:
        raise ValueError(f"Letters must contain exactly 45 runs, found {len(frame)}")
    frame.to_csv(out/"summary.csv",index=False,na_rep="NaN")
    numeric=frame.drop(columns=[c for c in ("master_seed","classifier_seed","grid_N","n_gen","n_base","n_clone_times",
                                           "inference_chunk_size","steps","batch_size","lr") if c in frame])
    summary,_=aggregate_frame(numeric,seed=seed,n_boot=n_boot,group="pair")
    transitions=policy_transitions(frame,group="pair",policies=ARM_B_POLICIES,seed=seed,n_boot=n_boot)
    level=frame.groupby("pair").first()[["overlap","centred_cosine","binary_overlap","separation_ratio",
                                          "lambda_sep","u1_dot_dir"]]
    transitions=transitions.merge(level,left_on="pair",right_index=True)
    summary=summary.merge(level[["overlap","centred_cosine","binary_overlap"]],left_on="pair",right_index=True)
    summary.to_csv(out/"seed_summary.csv",index=False,na_rep="NaN")
    transitions.to_csv(out/"transitions.csv",index=False,na_rep="NaN")
    report={"seed":seed,"run_count":len(frame),"pairs":sorted(frame.pair.unique()),"K":sorted(map(int,frame.K.unique())),
        "seeds":sorted(map(int,frame.seed.unique())),"grid_config_hash":sorted(frame.grid_config_hash.unique()),
        "label_policies":POLICY_DESCRIPTION,"primary_policy":"pham_full",
        "transition_policy":"first seed-mean crossing of 0.5, log-K interpolation; band = seed-mean spurious > 0.1",
        "uncertainty":"whole-seed bootstrap (n_boot={}); mean +/- SEM with ddof=1".format(n_boot),
        "transitions":json.loads(transitions.to_json(orient="records")),
        "training_seconds_total":float(frame.training_seconds.sum()),
        "evaluation_seconds_total":float(frame.evaluation_seconds.sum())}
    _write_json(out/"armB_report.json",report)
    print(transitions[["pair","label_policy","K_star","K_star_seed_mean","K_star_seed_sem","K_spur",
                       "spurious_peak_mean","band_statement"]].to_string(index=False),flush=True)
    return report


def aggregate_armA(*, seed: int=0, output: Path | None=None) -> dict:
    """Read hash-verified manifest entries and aggregate all 96 completed models."""
    out=output or ROOT/"results/diffusion/gaussian_mixture"
    manifest=json.loads((out/"run_manifest.json").read_text())
    entries=manifest["runs"]
    if len(entries)!=96 or len({(r["rho"],r["seed"],r["K"]) for r in entries})!=96:
        raise ValueError("Mixtures must contain exactly 96 distinct completed models")
    rows=[]
    for entry in entries:
        path=ROOT/resolve_result_path(entry["path"])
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
    parser.add_argument("--arm",choices=["A","B"],default="A")
    parser.add_argument("--seed",type=int,default=0)
    args=parser.parse_args()
    seed_everything(args.seed)
    if args.arm=="B":
        aggregate_armB(seed=args.seed)
    else:
        aggregate_armA(seed=args.seed)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
