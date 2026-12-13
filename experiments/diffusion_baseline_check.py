"""Baseline check: trained OU scores at rho=0; primary duplication metrics and exact t_S check."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import time
import sys

import numpy as np
import pandas as pd
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))

from diffusion_memory.cloning import exact_crossing
from diffusion_memory.config import seed_everything
from diffusion_memory.data import gaussian_mixture
from diffusion_memory.metrics import (
    agreement_curve, bootstrap_crossing, collapse_time_cloning, estimate_K_star,
    labels_pham_pools, labels_provisional, nearest_neighbours, reference_eps, t_half,
)
from diffusion_memory.models import ScoreWithGMMPosterior
from diffusion_memory.scores import MixtureScore
from diffusion_memory.sde import reverse_sde, time_grid
from diffusion_memory.train import TrainConfig, train_score_model


def evaluate_gate2_summary(frame: pd.DataFrame, *, seed: int, n_boot: int = 1000) -> dict:
    """Evaluate exactly the four approved criteria on seed-mean primary full-pool fractions."""
    required={"seed","K","pham_full_memorized_fraction","pham_full_generalized_fraction",
              "t_S_sign","t_S_exact_sign"}
    if not required <= set(frame.columns) or frame.duplicated(["seed","K"]).any():
        raise ValueError("summary requires unique seed/K rows and primary full-pool metrics")
    means=frame.groupby("K").mean(numeric_only=True)
    if 2 not in means.index or 512 not in means.index:
        raise ValueError("gate endpoints K=2 and K=512 are required")
    grid=sorted(means.index)
    K_max=int(grid[-1])
    transition=frame[["seed","K","pham_full_memorized_fraction"]].rename(
        columns={"pham_full_memorized_fraction":"memorized_fraction"})
    star=estimate_K_star(transition,seed=seed,n_boot=n_boot)
    small=float(means.loc[2,"pham_full_memorized_fraction"])
    large_mem=float(means.loc[K_max,"pham_full_memorized_fraction"])
    large_gen=float(means.loc[K_max,"pham_full_generalized_fraction"])
    model_time=float(means.loc[K_max,"t_S_sign"])
    exact_time=float(means.loc[K_max,"t_S_exact_sign"])
    finite_times=bool(np.isfinite(frame.loc[frame.K==K_max,"t_S_sign"]).all())
    checks=[
        {"name":"memorization_at_K2","seed":seed,"memorized_fraction":small,
         "minimum":.85,"pass":small>=.85},
        {"name":f"generalization_at_K{K_max}","seed":seed,"K":K_max,"generalized_fraction":large_gen,
         "memorized_fraction":large_mem,"minimum_generalized":.75,"maximum_memorized":.15,
         "pass":large_gen>=.75 and large_mem<=.15},
        {"name":"interior_transition_and_CI","seed":seed,"estimate":star["estimate"],
         "ci_width_decades":star["ci_width_decades"],
         "minimum_K":int(grid[1]),"maximum_K":int(grid[-2]),"maximum_ci_width_decades":1.5,
         "pass":bool(grid[1]<=star["estimate"]<=grid[-2] and star["ci_width_decades"]<=1.5)},
        {"name":f"trained_speciation_at_K{K_max}","seed":seed,"K":K_max,"measured":model_time,
         "exact":exact_time,"absolute_error":abs(model_time-exact_time),"limit":.25,
         "pass":finite_times and abs(model_time-exact_time)<=.25},
    ]
    return {"seed":seed,"gate2_pass":all(c["pass"] for c in checks),"checks":checks,
            "K_max":K_max,"K512_comparison":{"seed":seed,"K":512,
                "memorized_fraction":float(means.loc[512,"pham_full_memorized_fraction"]),
                "generalized_fraction":float(means.loc[512,"pham_full_generalized_fraction"]),
                "t_S_sign":float(means.loc[512,"t_S_sign"]),
                "t_S_exact_sign":float(means.loc[512,"t_S_exact_sign"])},
            "primary_policy":"pham_full","K_star":star,
            "speciation_observable":"hard nearest-mean labels, agreement level 0.775",
            "aggregation":"mean over independent seeds; SEM ddof=1; K* bootstrap over seeds"}


@dataclass
class Gate2Config:
    """Batch 2 recipe fixed before training and evaluation."""
    seed: int
    seeds: list[int]
    K: list[int]
    d: int=50
    R: float=3.
    sigma: float=.5
    rho: float=0.
    batch_size: int=256
    width: int=512
    blocks: int=3
    time_dim: int=64
    lr: float=3e-4
    min_lr: float=1e-5
    weight_decay: float=1e-4
    gradient_clip: float=1.
    ema_decay: float=.999
    t_min: float=1e-3
    T: float=10.
    grid_N: int=1000
    n_gen: int=2000
    n_base: int=200
    n_clone_times: int=30
    n_bootstrap: int=1000
    tau_M_rms: float=.1
    tau_dup_rms: float=.1
    density_reference_n: int=10_000
    device: str="cuda"
    output: str="results/diffusion/baseline_check"

    def __post_init__(self) -> None:
        if self.d!=50 or self.R!=3 or self.sigma!=.5 or self.rho!=0:
            raise ValueError("Baseline check data must match the approved d=50,R=3,sigma=.5,rho=0 baseline")
        if self.K!=[2,4,8,16,32,64,128,256,512,1024,2048] or self.seeds!=[0,1,2]:
            raise ValueError("Baseline check requires the approved eleven K values and three seeds")
        if self.n_gen!=2000 or not 0<self.n_base<=self.n_gen:
            raise ValueError("need exactly 2000 generations and a positive base subset")
        if self.tau_M_rms!=.1 or self.tau_dup_rms!=.1:
            raise ValueError("duplicate thresholds were preregistered at RMS 0.1")


def legacy_grid_hash(cfg: Gate2Config, report: dict) -> str:
    """Accept the archived nine-point configuration only when K alone was extended."""
    old=report["config"]
    expected=asdict(cfg)
    expected["K"]=[2,4,8,16,32,64,128,256,512]
    digest=hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest()
    if old!=expected or report["config_hash"]!=digest:
        raise ValueError("legacy resume requires identical settings except the approved K extension")
    return digest


def baseline_data(cfg: Gate2Config, *, seed: int) -> tuple:
    """Keep the original 4096-draw RNG stream and extend balanced nested prefixes."""
    means,_,direction,sample=gaussian_mixture(cfg.d,cfg.rho,cfg.R,cfg.sigma,seed)
    pool,labels=sample(4096)
    per_class=max(cfg.K)//2
    if any(np.count_nonzero(labels==c)<per_class for c in (0,1)):
        raise ValueError("fixed pool has too few points for the requested balanced prefix")
    ids=np.column_stack([np.flatnonzero(labels==c)[:per_class] for c in (0,1)]).ravel()
    reference,_=sample(2048)
    density_reference,_=sample(cfg.density_reference_n)
    return means,direction,pool[ids],reference,density_reference


def _write_json(path: Path, value: dict) -> None:
    def clean(item):
        if isinstance(item,dict):
            return {str(k):clean(v) for k,v in item.items()}
        if isinstance(item,(list,tuple)):
            return [clean(v) for v in item]
        if isinstance(item,np.ndarray):
            return clean(item.tolist())
        if isinstance(item,np.generic):
            return clean(item.item())
        if isinstance(item,float) and not np.isfinite(item):
            return None
        return item
    path.write_text(json.dumps(clean(value),indent=2,allow_nan=False)+"\n",encoding="utf-8")


def evaluate_score_model(model: torch.nn.Module, points: torch.Tensor, means: np.ndarray,
                         direction: np.ndarray, cfg: Gate2Config, *, seed: int,
                         reference: np.ndarray, density_q01: float, output_dir: Path,
                         config_hash: str) -> dict:
    """Generate one fixed pool, label it under both policies, and run stochastic clones.

    The first n_base generated samples are the actual base trajectories replayed
    by the clone protocol. Replaying an explicit generator state preserves H3's
    within-model base labels without changing the Batch 1 cloning implementation.
    """
    model.eval()
    device=next(model.parameters()).device
    d,K=cfg.d,len(points)
    teacher=MixtureScore(torch.tensor(means,dtype=torch.float32,device=device),cfg.sigma)
    score=ScoreWithGMMPosterior(model,teacher.means,cfg.sigma)
    centre=teacher.means.mean(0)
    axis=torch.tensor(direction,dtype=torch.float32,device=device)
    label_fn=lambda x: ((x-centre)@axis>0).long()
    grid=time_grid(cfg.t_min,cfg.T,cfg.grid_N)
    gen=torch.Generator(device=device).manual_seed(seed+1_000_003)
    initial_state=gen.get_state()
    generated=[]
    with torch.no_grad():
        for n in (cfg.n_base,cfg.n_gen-cfg.n_base):
            if n:
                x=torch.randn((n,d),device=device,generator=gen)
                final,_=reverse_sde(score,x,grid,gen)
                generated.append(final.cpu())
    samples=torch.cat(generated)
    tau_M,tau_dup=cfg.tau_M_rms*np.sqrt(d),cfg.tau_dup_rms*np.sqrt(d)
    primary=labels_pham_pools(samples,points,tau_M,tau_dup)
    with torch.no_grad():
        log_density=teacher.mixture_logpdf_t(samples.to(device),0.).cpu().numpy()
    secondary=labels_provisional(samples,points,log_density=log_density,q01=density_q01)
    distances,nearest=nearest_neighbours(samples,points,k=2)
    sample_state={"seed":seed,"samples":samples,"labels_pham_full":primary["pham_full_labels"].tolist(),
                  "labels_pham_prop4k":primary["pham_prop4k_labels"].tolist(),
                  "labels_provisional":secondary.tolist(),"d1":distances[:,0],"d2":distances[:,1],
                  "nearest_index":nearest[:,0],"log_density":log_density}
    torch.save(sample_state,output_dir/"samples.pt")
    eps=reference_eps(reference)
    clone_gen=torch.Generator(device=device)
    clone_gen.set_state(initial_state)
    times=np.unique(np.r_[np.geomspace(.01,3.,cfg.n_clone_times),.6,.7,.8,.9,1.0,1.1])
    collapsed=collapse_time_cloning(eps=eps,K=K,score_fn=score,d=d,n_base=cfg.n_base,
        clone_times=times,label_fn=label_fn,train_points=points.to(device=device,dtype=torch.float32),
        grid_N=cfg.grid_N,gen=clone_gen,batch_size=cfg.n_base,t_min=cfg.t_min,T=cfg.T,
        device=str(device),dtype=torch.float32)
    clones=collapsed["clones"]
    base_labels=primary["pham_full_labels"][:cfg.n_base]
    clones["regime"]=base_labels[clones.base_id.to_numpy(dtype=int)]
    clones["seed"],clones["K"]=seed,K
    clones.to_parquet(output_dir/"clones.parquet",index=False)
    curve=agreement_curve(clones)
    curve["seed"],curve["K"]=seed,K
    curve.to_csv(output_dir/"agreement_curve.csv",index=False,na_rep="NaN")
    b=float(np.linalg.norm(means[0]-means[1])/2)
    result={"seed":seed,"K":K,"config_hash":config_hash,"tau_M":tau_M,"tau_dup":tau_dup,
            "threshold_units":"Euclidean L2; fixed RMS 0.1 times sqrt(d)",
            "density_q01":density_q01,"n_gen":cfg.n_gen,"eps":eps,
            **{k:v for k,v in primary.items() if not k.endswith("_labels")},
            "t_S_sign":t_half(curve,.775,column="phi_sign"),
            "t_S_latent":t_half(curve,.775,column="phi_latent"),
            "t_half_sign":t_half(curve,.75,column="phi_sign"),
            "t_half_latent":t_half(curve,.75,column="phi_latent"),
            "t_S_exact_sign":exact_crossing(b,cfg.sigma,.775,kind="sign"),
            "t_S_exact_latent":exact_crossing(b,cfg.sigma,.775,kind="latent"),
            "t_S_covariance":.5*np.log(b*b+cfg.sigma**2),
            "t_C_distance":collapsed["distance"],"t_C_same_nn":collapsed["same_nn"]}
    for label in ("memorized","spurious","generalized"):
        count=int(np.count_nonzero(secondary==label))
        result[f"provisional_{label}_count"]=count
        result[f"provisional_{label}_fraction"]=count/cfg.n_gen
    result["t_S_sign_bootstrap"]=bootstrap_crossing(clones,.775,column="phi_sign",seed=seed,
                                                     n_boot=cfg.n_bootstrap)
    result["collapse_sensitivity"]={str(scale):collapse_time_cloning(clones,eps=scale*eps,K=K)["distance"]
                                     for scale in (.25,.5,1.)}
    result["per_regime"]={}
    for regime in ("memorized","spurious","generalized"):
        ids=np.flatnonzero(base_labels==regime)
        if len(ids)>=30:
            selected=clones[clones.base_id.isin(ids)]
            selected_curve=agreement_curve(selected)
            result["per_regime"][regime]={"n_base":len(ids),"t_S_sign":t_half(selected_curve,.775),
                "t_C_distance":collapse_time_cloning(selected,eps=eps,K=K)["distance"]}
    _write_json(output_dir/"metrics.json",result)
    return result


def _plots(frame: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    grouped=frame.groupby("K")
    means=grouped.mean(numeric_only=True)
    sem=grouped.sem(numeric_only=True,ddof=1)
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for label,colour in (("memorized","#0072B2"),("spurious","#D55E00"),("generalized","#009E73")):
        column=f"pham_full_{label}_fraction"
        axes[0].errorbar(means.index,means[column],yerr=sem[column],marker="o",color=colour,label=label)
    axes[0].set(xscale="log",xlabel="training size K",ylabel="primary full-pool fraction",ylim=(-.03,1.03))
    axes[0].legend(fontsize=8)
    axes[1].errorbar(means.index,means.t_S_sign,yerr=sem.t_S_sign,marker="o",label="trained hard-sign tS")
    axes[1].axhline(means.t_S_exact_sign.iloc[0],linestyle="--",color="#D55E00",label="exact GMM tS")
    axes[1].set(xscale="log",xlabel="training size K",ylabel="OU time at agreement 0.775")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out/"gate2_baseline.png",dpi=180)
    plt.close(fig)


def main() -> int:
    """Train/evaluate the approved baseline grid, print each gate, and stop."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/baseline_check.yaml")
    parser.add_argument("--seed",type=int,default=None)
    args=parser.parse_args()
    parameters=yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if args.seed is not None:
        parameters["seed"]=args.seed
    cfg=Gate2Config(**parameters)
    seed_everything(cfg.seed)
    torch.set_num_threads(1)
    out=(ROOT/cfg.output).resolve()
    if not out.is_relative_to((ROOT/"results"/"diffusion"/"baseline_check").resolve()):
        raise ValueError("Baseline check outputs must remain inside results/diffusion/baseline_check")
    out.mkdir(parents=True,exist_ok=True)
    archive=out/"gate2_report_K512.json"
    completed=out/"gate2_report.json"
    if completed.exists():
        previous=json.loads(completed.read_text(encoding="utf-8"))
        legacy_grid_hash(cfg,previous)
        if archive.exists():
            raise FileExistsError("legacy archive already exists; refusing overwrite")
        completed.rename(archive)
    legacy_hash=legacy_grid_hash(cfg,json.loads(archive.read_text(encoding="utf-8"))) if archive.exists() else None
    config_hash=hashlib.sha256(json.dumps(asdict(cfg),sort_keys=True).encode()).hexdigest()
    _write_json(out/"config.json",{"seed":cfg.seed,"config":asdict(cfg),"config_hash":config_hash,
        "training_steps":"max(20000,ceil(200*K/batch_size))",
        "training_sets":"balanced nested prefixes, fixed geometry per seed",
        "source_sha256":{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
                         for p in [Path(__file__).resolve(),*sorted((ROOT/"diffusion_memory").glob("*.py"))]}})
    started=time.perf_counter()
    results=[]
    reused=[]
    evaluated=[]
    for seed in cfg.seeds:
        means,direction,training_pool,reference,density_reference=baseline_data(cfg,seed=seed)
        teacher=MixtureScore(torch.tensor(means,dtype=torch.float64),cfg.sigma)
        log_density=teacher.mixture_logpdf_t(torch.tensor(density_reference),0.).numpy()
        q01=float(np.quantile(log_density,.01))
        _write_json(out/f"reference_seed{seed}.json",{"seed":seed,"density_q01":q01,
            "density_reference_n":cfg.density_reference_n,"eps":reference_eps(reference),
            "tau_M":cfg.tau_M_rms*np.sqrt(cfg.d),"tau_dup":cfg.tau_dup_rms*np.sqrt(cfg.d)})
        for K in cfg.K:
            run=out/f"seed{seed}_K{K}"
            run.mkdir(parents=True,exist_ok=True)
            if (run/"metrics.json").exists():
                result=json.loads((run/"metrics.json").read_text(encoding="utf-8"))
                accepted={config_hash}
                if legacy_hash is not None and K<=512:
                    accepted.add(legacy_hash)
                if result["config_hash"] not in accepted or result["seed"]!=seed or result["K"]!=K:
                    raise ValueError("incompatible completed evaluation; refusing resume")
                checkpoint=json.loads((run/"config.json").read_text(encoding="utf-8"))
                points=np.asarray(training_pool[:K],dtype=np.float32)
                if checkpoint["data_sha256"]!=hashlib.sha256(points.tobytes()).hexdigest():
                    raise ValueError("training data hash changed; refusing resume")
                reused.append(run.name)
                print(f"RESUME EVAL {run.name}; training-data SHA256 verified",flush=True)
            else:
                points=torch.tensor(training_pool[:K],dtype=torch.float32)
                train_cfg=TrainConfig(seed=seed,device=cfg.device,batch_size=cfg.batch_size,width=cfg.width,
                    blocks=cfg.blocks,time_dim=cfg.time_dim,lr=cfg.lr,min_lr=cfg.min_lr,
                    weight_decay=cfg.weight_decay,gradient_clip=cfg.gradient_clip,ema_decay=cfg.ema_decay,
                    t_min=cfg.t_min,T=cfg.T)
                trained=train_score_model(points,train_cfg,run,resume=True)
                result=evaluate_score_model(trained["ema"].model,points,means,direction,cfg,seed=seed,
                    reference=reference,density_q01=q01,output_dir=run,config_hash=config_hash)
                result["training_seconds"]=trained["elapsed_seconds"]
                result["optimizer_steps"]=trained["optimizer_steps"]
                _write_json(run/"metrics.json",result)
                evaluated.append(run.name)
                del trained
                torch.cuda.empty_cache()
            results.append({key:value for key,value in result.items() if not isinstance(value,(dict,list))})
            frame=pd.DataFrame(results)
            frame.to_csv(out/"summary.csv",index=False,na_rep="NaN")
            print(f"EVAL seed={seed} K={K} primary M/S/G="
                  f"{result['pham_full_memorized_fraction']:.3f}/"
                  f"{result['pham_full_spurious_fraction']:.3f}/"
                  f"{result['pham_full_generalized_fraction']:.3f}",flush=True)
    report=evaluate_gate2_summary(frame,seed=cfg.seed,n_boot=cfg.n_bootstrap)
    report.update({"config":asdict(cfg),"config_hash":config_hash,
                   "resume":{"seed":cfg.seed,"legacy_report":archive.name if legacy_hash else None,
                             "legacy_config_hash":legacy_hash,"reused_runs":reused,"evaluated_runs":evaluated},
                   "elapsed_seconds":time.perf_counter()-started})
    _write_json(out/"gate2_report.json",report)
    columns=[column for column in frame.select_dtypes(include=np.number) if column not in ("seed","K")]
    mean=frame.groupby("K")[columns].mean().add_suffix("_mean")
    sem=frame.groupby("K")[columns].sem(ddof=1).add_suffix("_sem")
    summary=mean.join(sem).reset_index()
    summary["seed"]=";".join(map(str,cfg.seeds))
    summary.to_csv(out/"seed_summary.csv",index=False,na_rep="NaN")
    _plots(frame,out)
    for check in report["checks"]:
        print(f"{'PASS' if check['pass'] else 'FAIL'} {check['name']}: {check}",flush=True)
    print(f"GATE 2 {'PASS' if report['gate2_pass'] else 'FAIL'}; stop after Prompt 4.6",flush=True)
    return 0 if report["gate2_pass"] else 1


if __name__=="__main__":
    raise SystemExit(main())
