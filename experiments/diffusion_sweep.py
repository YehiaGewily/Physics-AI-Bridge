"""Hash-verified Mixtures sweep, Letters classifiers, and the single E/R pilot."""
from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict, field, replace
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml

ROOT=Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0,str(ROOT))
from diffusion_memory.paths import resolve_result_path
from diffusion_memory.config import seed_everything
from diffusion_memory.data import load_emnist_letters,subsample_balanced
from diffusion_memory.metrics import (nearest_neighbours,reference_eps,labels_pham_pools,
    labels_provisional,agreement_curve,bootstrap_crossing,t_half,collapse_time_cloning)
from diffusion_memory.models import PairClassifier
from diffusion_memory.train import (TrainConfig,train_score_model,train_image_score,
    train_pair_classifier,evaluate_classifier,_source_hashes)
from diffusion_memory.sde import reverse_sde,time_grid
from experiments.diffusion_baseline_check import Gate2Config,baseline_data,evaluate_score_model,_write_json


@dataclass
class ArmAConfig(Gate2Config):
    """Approved baseline check recipe with the four-correlation Mixtures grid."""
    correlations: list[float]=field(default_factory=lambda:[0.,.5,.8,.9])
    output: str="results/diffusion/gaussian_mixture"

    def __post_init__(self) -> None:
        if self.K!=[16,32,64,128,256,512,1024,2048] or self.seeds!=[0,1,2]:
            raise ValueError("Mixtures requires eight K values and seeds 0,1,2")
        if self.correlations!=[0.,.5,.8,.9] or self.rho not in self.correlations:
            raise ValueError("Mixtures requires correlations [0,.5,.8,.9]")
        reference=yaml.safe_load((ROOT/"configs/baseline_check.yaml").read_text())
        for key,value in reference.items():
            if key not in ("K","output","rho") and getattr(self,key)!=value:
                raise ValueError(f"Mixtures must preserve the settled baseline check parameter {key}")
        if (self.d,self.R,self.sigma)!=(50,3.,.5):
            raise ValueError("Mixtures geometry must match the approved baseline")


def load_armA_config(path: str | Path) -> ArmAConfig:
    """Read and validate the settled recipe before any model is run."""
    return ArmAConfig(**yaml.safe_load(Path(path).read_text()))


def _digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()


def _train_config(cfg: ArmAConfig, seed: int) -> TrainConfig:
    names=asdict(TrainConfig()).keys()
    values={key:getattr(cfg,key) for key in names if hasattr(cfg,key)}
    return TrainConfig(**(values|{"seed":seed}))


def verify_gate2_run(cfg: ArmAConfig, *, seed: int, K: int) -> dict:
    """Verify archived evaluation identity, optimizer recipe, exact data and MLP source hashes."""
    run=ROOT/"results/diffusion/baseline_check"/f"seed{seed}_K{K}"
    checkpoint=json.loads((run/"config.json").read_text())
    metrics=json.loads((run/"metrics.json").read_text())
    old_identity={k:v for k,v in checkpoint.items() if k not in ("config_hash","git_commit","torch")}
    if _digest(old_identity)!=checkpoint["config_hash"] or checkpoint["config"]!=asdict(_train_config(cfg,seed)):
        raise ValueError("Baseline check training configuration hash/recipe mismatch")
    if checkpoint["source_sha256"]!=_source_hashes():
        raise ValueError("Baseline check numerical MLP sources changed")
    accepted=[]
    for name in ("gate2_report.json","gate2_report_K512.json"):
        report=json.loads((run.parent/name).read_text())
        old=report["config"]
        if _digest(old)!=report["config_hash"]:
            raise ValueError("Baseline check report identity mismatch")
        if all(getattr(cfg,key)==value for key,value in old.items() if key not in ("K","output","rho")) and old["rho"]==0.:
            accepted.append(report["config_hash"])
    if metrics["config_hash"] not in accepted or metrics["seed"]!=seed or metrics["K"]!=K:
        raise ValueError("Baseline check evaluation recipe mismatch")
    _,_,pool,_,_=baseline_data(replace(cfg,rho=0.),seed=seed)
    data_hash=hashlib.sha256(np.asarray(pool[:K],dtype=np.float32).tobytes()).hexdigest()
    if checkpoint["data_sha256"]!=data_hash or not (run/"model.pt").exists():
        raise ValueError("Baseline check training data/checkpoint mismatch")
    return {"seed":seed,"K":K,"rho":0.,"path":str(run.relative_to(ROOT)).replace("\\","/"),
        "reused":True,"data_sha256":data_hash,"training_config_hash":checkpoint["config_hash"],
        "evaluation_config_hash":metrics["config_hash"],"data_hash_verified":True,"config_hash_verified":True}


def run_armA(cfg: ArmAConfig) -> dict:
    """Reuse 24 verified baseline runs and resume/train the other 72 without altering Gate 2."""
    out=(ROOT/cfg.output).resolve()
    if not out.is_relative_to((ROOT/"results/diffusion/gaussian_mixture").resolve()):
        raise ValueError("Mixtures outputs must stay inside results/diffusion/gaussian_mixture")
    out.mkdir(parents=True,exist_ok=True)
    recipe=asdict(cfg)
    cfg_hash=_digest(recipe)
    source={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [Path(__file__),ROOT/"experiments/diffusion_baseline_check.py",
                      ROOT/"diffusion_memory/sde.py",ROOT/"diffusion_memory/cloning.py",
                      ROOT/"diffusion_memory/metrics.py",ROOT/"diffusion_memory/data.py"]}
    manifest_path=out/"run_manifest.json"
    if manifest_path.exists():
        prior=json.loads(manifest_path.read_text())
        if prior["config_hash"]!=cfg_hash or prior["source_sha256"]!=source:
            raise ValueError("Mixtures sweep configuration/evaluation source changed")
    entries=[verify_gate2_run(cfg,seed=seed,K=K) for seed in cfg.seeds for K in cfg.K]
    old_seconds=[json.loads((ROOT/resolve_result_path(e["path"])/"metrics.json").read_text())["training_seconds"] for e in entries]
    manifest={"seed":cfg.seed,"config":recipe,"config_hash":cfg_hash,"source_sha256":source,
              "projected_new_training_seconds":float(np.mean(old_seconds)*72),"runs":entries}
    _write_json(manifest_path,manifest)
    print(f"Verified 24 baseline check models; projected training alone: {manifest['projected_new_training_seconds']/3600:.2f} GPU-hours",flush=True)
    for rho in cfg.correlations[1:]:
        local=replace(cfg,rho=rho)
        for seed in cfg.seeds:
            means,direction,pool,reference,density=baseline_data(local,seed=seed)
            from diffusion_memory.scores import MixtureScore
            teacher=MixtureScore(torch.tensor(means,dtype=torch.float64),cfg.sigma)
            q01=float(np.quantile(teacher.mixture_logpdf_t(torch.tensor(density),0.).numpy(),.01))
            _write_json(out/f"reference_rho{rho:g}_seed{seed}.json",{"seed":seed,"rho":rho,
                "density_q01":q01,"eps":reference_eps(reference),
                "training_pool_sha256":hashlib.sha256(np.asarray(pool,dtype=np.float32).tobytes()).hexdigest(),
                "reference_sha256":hashlib.sha256(reference.tobytes()).hexdigest(),
                "density_reference_sha256":hashlib.sha256(density.tobytes()).hexdigest()})
            for K in cfg.K:
                run=out/f"rho{rho:g}"/f"seed{seed}_K{K}"
                run.mkdir(parents=True,exist_ok=True)
                points=torch.tensor(pool[:K],dtype=torch.float32)
                data_hash=hashlib.sha256(points.numpy().tobytes()).hexdigest()
                identity={"sweep_config_hash":cfg_hash,"rho":rho,"seed":seed,"K":K,
                          "data_sha256":data_hash,"source_sha256":source}
                evaluation_hash=_digest(identity)
                if (run/"metrics.json").exists():
                    result=json.loads((run/"metrics.json").read_text())
                    if result["config_hash"]!=evaluation_hash:
                        raise ValueError(f"incompatible Mixtures evaluation: {run}")
                    print(f"ARM A RESUME rho={rho} seed={seed} K={K}",flush=True)
                else:
                    print(f"ARM A START rho={rho} seed={seed} K={K}",flush=True)
                    trained=train_score_model(points,_train_config(cfg,seed),run,resume=True)
                    before=time.perf_counter()
                    result=evaluate_score_model(trained["ema"].model,points,means,direction,local,
                        seed=seed,reference=reference,density_q01=q01,output_dir=run,config_hash=evaluation_hash)
                    result.update(rho=rho,training_seconds=trained["elapsed_seconds"],
                                  optimizer_steps=trained["optimizer_steps"],evaluation_seconds=time.perf_counter()-before)
                    _write_json(run/"metrics.json",result)
                    del trained
                    torch.cuda.empty_cache()
                checkpoint=json.loads((run/"config.json").read_text())
                if checkpoint["data_sha256"]!=data_hash:
                    raise ValueError("resumed training data changed")
                entry={"seed":seed,"K":K,"rho":rho,"path":str(run.relative_to(ROOT)).replace("\\","/"),
                    "reused":False,"data_sha256":data_hash,"training_config_hash":checkpoint["config_hash"],
                    "evaluation_config_hash":result["config_hash"],"data_hash_verified":True,"config_hash_verified":True}
                entries.append(entry)
                manifest["runs"]=entries
                _write_json(manifest_path,manifest)
                print(f"ARM A DONE {len(entries)}/96 rho={rho} seed={seed} K={K} "
                      f"M={result['pham_full_memorized_fraction']:.4f} G={result['pham_full_generalized_fraction']:.4f}",flush=True)
    from experiments.diffusion_aggregate import aggregate_armA
    return aggregate_armA(seed=cfg.seed,output=out)


class ChunkedScore:
    """Bound inference memory without altering the sampler's noise stream or batch size."""

    def __init__(self, model: torch.nn.Module, batch_size: int=128) -> None:
        self.model,self.batch_size=model,batch_size

    @torch.no_grad()
    def __call__(self, x: torch.Tensor, t: float | torch.Tensor) -> torch.Tensor:
        time_value=torch.as_tensor(t,device=x.device)
        return torch.cat([self.model(x[start:start+self.batch_size],
            time_value[start:start+self.batch_size] if time_value.numel()>1 else t)
            for start in range(0,len(x),self.batch_size)])


def _histogram_threshold(jitter: np.ndarray, held_out: np.ndarray) -> tuple[float,dict]:
    """Choose the first minimum-count bin between near-copy and held-out histogram modes."""
    edges=np.linspace(0,float(max(jitter.max(),held_out.max()))*1.001,129)
    near,_=np.histogram(jitter,edges)
    fresh,_=np.histogram(held_out,edges)
    a,b=int(np.argmax(near)),int(np.argmax(fresh))
    if b<=a+1:
        raise ValueError("histogram has no ordered, separated near-copy and held-out modes")
    middle=a+1+int(np.argmin((near+fresh)[a+1:b]))
    value=float((edges[middle]+edges[middle+1])/2)
    return value,{"edges":edges,"near_copy_counts":near,"held_out_counts":fresh,
                  "near_copy_mode_bin":a,"held_out_mode_bin":b,"selected_bin":middle}


def prepare_classifiers(*, seed: int) -> pd.DataFrame:
    """Fit three full-pair classifiers, evaluate test once, and freeze reference thresholds."""
    out=ROOT/"results/diffusion/emnist_pairs/classifiers"
    out.mkdir(parents=True,exist_ok=True)
    pairs=yaml.safe_load((ROOT/"configs/emnist_pairs_letters.yaml").read_text())["pairs"]
    rows=[]
    for pair in pairs:
        name="_".join(pair["classes"])
        record=out/f"{name}.json"
        if record.exists():
            row=json.loads(record.read_text())
            if row["seed"]!=seed or not (out/f"{name}.pt").exists():
                raise ValueError("classifier checkpoint identity mismatch")
            rows.append(row)
            if row["test_accuracy"]<.97:
                raise RuntimeError(f"classifier {name} failed the unchanged 97% threshold")
            continue
        images,labels,_=load_emnist_letters(pair["classes"],split="train",download=False)
        if np.bincount(labels).tolist()!=[2400,2400]:
            raise ValueError("expected 2400 training images per class")
        image_tensor=torch.tensor(images[:,None])
        label_tensor=torch.tensor(labels)
        trained=train_pair_classifier(image_tensor,label_tensor,seed=seed,device="cuda",
                                       epochs=50,patience=5,output_dir=out/name)
        # This load and evaluation occur only AFTER checkpoint selection is over.
        test_images,test_labels,_=load_emnist_letters(pair["classes"],split="test",download=False)
        accuracy=evaluate_classifier(trained["model"],torch.tensor(test_images[:,None]),torch.tensor(test_labels))
        row={"seed":seed,"pair":name,"train_n":len(trained["train_indices"]),
             "validation_n":len(trained["validation_indices"]),"test_n":len(test_labels),
             "test_evaluations":1,"test_accuracy":accuracy,"epochs":len(trained["history"]),
             "training_data_sha256":hashlib.sha256(images.tobytes()+labels.tobytes()).hexdigest(),
             "pass":accuracy>=.97}
        state={"seed":seed,"pair":name,"model":trained["model"].state_dict(),
            "classes":pair["classes"],"train_indices":trained["train_indices"],
            "validation_indices":trained["validation_indices"]}
        torch.save(state,out/f"{name}.pt")
        _write_json(record,row)
        rows.append(row)
        pd.DataFrame(rows).to_csv(out/"summary.csv",index=False)
        print(f"CLASSIFIER {name} held-out accuracy={accuracy:.5f} ({'PASS' if accuracy>=.97 else 'FAIL'})",flush=True)
        if accuracy<.97:
            raise RuntimeError(f"classifier {name} failed the unchanged 97% threshold")
        flat=images.reshape(len(images),-1)
        train=flat[trained["train_indices"]]
        val=flat[trained["validation_indices"]]
        fresh,_=nearest_neighbours(val,train,k=1)
        rng=np.random.default_rng(seed)
        jitter=train+rng.normal(0,.01,train.shape)
        near,_=nearest_neighbours(jitter,train,k=1)
        threshold,histogram=_histogram_threshold(near[:,0],fresh[:,0])
        calibration=pd.DataFrame({"seed":seed,"pair":name,"population":"near_copy",
                                  "nearest_training_L2":near[:,0]})
        calibration=pd.concat([calibration,pd.DataFrame({"seed":seed,"pair":name,
            "population":"held_out_validation","nearest_training_L2":fresh[:,0]})],ignore_index=True)
        calibration.to_csv(out/f"{name}_distance_calibration.csv",index=False)
        ref={"seed":seed,"pair":name,"eps_ref":reference_eps(flat),"tau_M":threshold,"tau_dup":threshold,
            "threshold_units":"L2; clone eps_ref is RMS","held_out_reference":"480 validation images from training split",
            "held_out_to_train_q99":float(np.quantile(fresh[:,0],.99)),"near_copy_jitter_rms":.01,
            "rule":"128 bins; first minimum-count bin strictly between near-copy and held-out modes",**histogram}
        _write_json(out/f"{name}_reference.json",ref)
        del trained
        torch.cuda.empty_cache()
    result=pd.DataFrame(rows)
    result.to_csv(out/"summary.csv",index=False)
    return result


def run_pilot(*, seed: int) -> dict:
    """Run exactly the approved E/R K=256 pilot, then stop before the Letters grid."""
    prepare_classifiers(seed=seed)
    out=ROOT/"results/diffusion/emnist_pairs/pilot_E_R_K256_seed0"
    if seed!=0:
        raise ValueError("the approved pilot is seed 0")
    out.mkdir(parents=True,exist_ok=True)
    if (out/"pilot_report.json").exists():
        return json.loads((out/"pilot_report.json").read_text())
    images,labels,_=load_emnist_letters(["E","R"],split="train",download=False)
    subset,subset_labels=subsample_balanced(images,labels,256,seed)
    trained=train_image_score(subset,seed=seed,steps=60_000,batch_size=128,lr=2e-4,output_dir=out)
    classifier=PairClassifier().cuda().eval()
    saved=torch.load(ROOT/"results/diffusion/emnist_pairs/classifiers/E_R.pt",map_location="cuda",weights_only=False)
    classifier.load_state_dict(saved["model"])
    ref=json.loads((ROOT/"results/diffusion/emnist_pairs/classifiers/E_R_reference.json").read_text())
    model=trained["ema"].model.eval()
    score=ChunkedScore(model,512)
    grid=time_grid(.001,10.,500)
    gen=torch.Generator(device="cuda").manual_seed(seed+1_000_003)
    initial_state=gen.get_state()
    torch.cuda.synchronize()
    start=time.perf_counter()
    with torch.no_grad():
        # Replay these first 200 base trajectories for regime-conditioned cloning.
        samples=torch.cat([reverse_sde(score,torch.randn((n,784),device="cuda",generator=gen),grid,gen)[0].cpu()
                           for n in (200,1800)])
        probabilities=torch.cat([classifier(batch.cuda().reshape(-1,1,28,28)).softmax(-1).cpu()
                                 for batch in samples.split(128)])
    points=torch.tensor(subset.reshape(256,784))
    primary=labels_pham_pools(samples,points,ref["tau_M"],ref["tau_dup"])
    secondary=labels_provisional(samples,points,classifier_confidence=probabilities.max(-1).values.numpy())
    torch.save({"seed":seed,"samples":samples,"predicted_labels":probabilities.argmax(-1),
                "confidence":probabilities.max(-1).values,"labels_pham_full":primary["pham_full_labels"].tolist(),
                "labels_provisional":secondary.tolist()},out/"samples.pt")
    _sample_grid(samples,probabilities,out/"samples_grid.png",seed=seed)
    torch.cuda.synchronize()
    generation_seconds=time.perf_counter()-start
    clone_start=time.perf_counter()
    clone_gen=torch.Generator(device="cuda")
    clone_gen.set_state(initial_state)
    def label_fn(x):
        return torch.cat([classifier(batch.reshape(-1,1,28,28)).argmax(-1) for batch in x.split(128)])
    with torch.no_grad():
        cloned=collapse_time_cloning(eps=ref["eps_ref"],K=256,score_fn=score,d=784,n_base=200,
            clone_times=np.geomspace(.01,3.,25),label_fn=label_fn,train_points=points.cuda(),grid_N=500,
            gen=clone_gen,batch_size=200,t_min=.001,T=10.,device="cuda",dtype=torch.float32)
    clones=cloned["clones"]
    clones["seed"],clones["K"]=seed,256
    clones["regime"]=primary["pham_full_labels"][clones.base_id.to_numpy(dtype=int)]
    clones.to_parquet(out/"clones.parquet",index=False)
    curve=agreement_curve(clones)
    curve["seed"],curve["K"]=seed,256
    curve.to_csv(out/"agreement_curve.csv",index=False)
    bootstrap=bootstrap_crossing(clones,.775,seed=seed,n_boot=1000)
    torch.cuda.synchronize()
    cloning_seconds=time.perf_counter()-clone_start
    pair=yaml.safe_load((ROOT/"configs/emnist_pairs_letters.yaml").read_text())["pairs"][-1]
    benchmark=trained["benchmark"]
    report={"seed":seed,"pair":"E_R","K":256,"batch_size":128,"lr":2e-4,"grid_N":500,
        "n_gen":2000,"n_base":200,"n_clone_times":25,"inference_chunk_size":512,**benchmark,
        "generation_and_labelling_seconds":generation_seconds,"cloning_seconds":cloning_seconds,
        "evaluation_seconds":generation_seconds+cloning_seconds,
        "projected_63_model_training_gpu_hours":63*benchmark["training_seconds"]/3600,
        "projected_63_model_total_gpu_hours":63*(benchmark["training_seconds"]+generation_seconds+cloning_seconds)/3600,
        "over_40_minute_training_risk":benchmark["training_seconds"]>2400,
        "t_S_classifier":t_half(curve,.775),"t_half_classifier":t_half(curve,.75),
        "t_S_bootstrap":bootstrap,"t_S_predicted_spectrum":pair["t_S_pred_1"],
        "t_S_predicted_signal":pair["t_S_pred_sep"],"eps_ref":ref["eps_ref"],
        "tau_M":ref["tau_M"],"tau_dup":ref["tau_dup"],
        "t_C_distance":cloned["distance"],"t_C_same_nn":cloned["same_nn"],
        **{k:v for k,v in primary.items() if not k.endswith("_labels")}}
    for label in ("memorized","spurious","generalized"):
        report[f"provisional_{label}_fraction"]=float(np.mean(secondary==label))
    report["collapse_sensitivity"]={str(scale):collapse_time_cloning(
        clones,eps=scale*ref["eps_ref"],K=256)["distance"] for scale in (.25,.5,1.)}
    report["per_regime"]={}
    for regime in ("memorized","spurious","generalized"):
        selected=clones[clones.regime==regime]
        count=selected.base_id.nunique()
        if count>=30:
            regime_curve=agreement_curve(selected)
            regime_curve["seed"],regime_curve["K"]=seed,256
            regime_curve.to_csv(out/f"agreement_curve_{regime}.csv",index=False)
            report["per_regime"][regime]={"seed":seed,"n_base":count,
                "t_S_classifier":t_half(regime_curve,.775),
                "t_C_distance":collapse_time_cloning(selected,eps=ref["eps_ref"],K=256)["distance"]}
    _write_json(out/"pilot_report.json",report)
    print(json.dumps(report,default=str),flush=True)
    return report


PILOT_DIR=ROOT/"results/diffusion/emnist_pairs/pilot_E_R_K256_seed0"
ARMB_ROOT=ROOT/"results/diffusion/emnist_pairs"


def _pair_table() -> list[dict]:
    return yaml.safe_load((ROOT/"configs/emnist_pairs_letters.yaml").read_text())["pairs"]


@dataclass
class ArmBConfig:
    """Letters grid: the approved E/R pilot recipe; only the step count and the grid lists may change."""
    arm: str="B"
    seed: int=0
    seeds: list[int]=field(default_factory=lambda:[0,1,2])
    pairs: list[str]=field(default_factory=lambda:["O/V","T/X","E/R"])
    K: list[int]=field(default_factory=lambda:[64,256,512,1024,4096])
    steps: int=10_000
    batch_size: int=128
    lr: float=2e-4
    grid_N: int=500
    n_gen: int=2000
    n_base: int=200
    n_clone_times: int=25
    inference_chunk_size: int=512
    emnist_root: str="data/emnist"
    output: str="results/diffusion/emnist_pairs/grid"

    def __post_init__(self) -> None:
        if self.arm!="B":
            raise ValueError("ArmBConfig requires arm: B")
        known=[pair["name"] for pair in _pair_table()]
        if not self.pairs or len(set(self.pairs))!=len(self.pairs) or any(p not in known for p in self.pairs):
            raise ValueError(f"pairs must be distinct names from configs/emnist_pairs_letters.yaml: {known}")
        if (not self.seeds or len(set(self.seeds))!=len(self.seeds)
                or any(not isinstance(s,int) or s<0 for s in self.seeds) or self.seed<0):
            raise ValueError("seeds must be distinct nonnegative integers")
        if not self.K or len(set(self.K))!=len(self.K) or any(not isinstance(k,int) or k<2 or k%2 for k in self.K):
            raise ValueError("K must be distinct even integers (K/2 images per class)")
        if not isinstance(self.steps,int) or self.steps<1:
            raise ValueError("steps must be a positive integer")
        pilot=json.loads((PILOT_DIR/"pilot_report.json").read_text())
        trained=json.loads((PILOT_DIR/"config.json").read_text())
        approved={"batch_size":trained["batch_size"],"lr":trained["lr"],"grid_N":pilot["grid_N"],
                  "n_gen":pilot["n_gen"],"n_base":pilot["n_base"],"n_clone_times":pilot["n_clone_times"],
                  "inference_chunk_size":pilot["inference_chunk_size"]}
        for key,value in approved.items():
            if getattr(self,key)!=value:
                raise ValueError(f"Letters must keep the approved pilot {key}={value}")
        out=(ROOT/self.output).resolve()
        if not out.is_relative_to(ARMB_ROOT.resolve()) or out==ARMB_ROOT.resolve():
            raise ValueError("Letters outputs must be a subfolder of results/diffusion/emnist_pairs")
        for reserved in (PILOT_DIR,ARMB_ROOT/"classifiers"):
            if out.is_relative_to(reserved.resolve()):
                raise ValueError(f"Letters outputs must not go inside {reserved.relative_to(ROOT)}")


def load_armB_config(path: str | Path) -> ArmBConfig:
    """Read and validate an Letters grid or probe configuration."""
    return ArmBConfig(**yaml.safe_load(Path(path).read_text()))


def armB_runs(cfg: ArmBConfig) -> list[dict]:
    """All runs, seed-major, so an interrupted grid still holds complete seeds."""
    return [{"pair":pair,"pair_dir":pair.replace("/","_"),"seed":seed,"K":K}
            for seed in cfg.seeds for pair in cfg.pairs for K in cfg.K]


def shard_runs(runs: list[dict], index: int, count: int) -> list[dict]:
    """Round-robin share of the run list for one GPU; shards are disjoint and cover every run."""
    if count<1 or not 0<=index<count:
        raise ValueError("need 0 <= shard index < shard count")
    return runs[index::count]


def armB_run_identity(cfg: ArmBConfig, *, pair: str, seed: int, K: int, data_sha256: str,
                      classifier_sha256: str, source_sha256: dict) -> dict:
    """Identity of one run: its recipe and inputs, not the grid lists or folders around it."""
    recipe={k:v for k,v in asdict(cfg).items() if k not in ("seed","seeds","pairs","K","output","emnist_root")}
    identity={"recipe":recipe,"pair":pair,"seed":seed,"K":K,"data_sha256":data_sha256,
              "classifier_sha256":classifier_sha256,"source_sha256":source_sha256}
    return identity|{"config_hash":_digest(identity)}


def existing_run_status(run: Path, config_hash: str) -> str:
    """'done' for an identical finished run, 'todo' without metrics; a different recipe is an error."""
    metrics=Path(run)/"metrics.json"
    if not metrics.exists():
        return "todo"
    if json.loads(metrics.read_text())["config_hash"]!=config_hash:
        raise ValueError(f"{run} holds a finished run with a different recipe; move it away instead of mixing")
    return "done"


def pooled_within_class_variance_labeled(x: np.ndarray, labels: np.ndarray) -> float:
    """Unbiased pooled within-class variance per coordinate; only classes present count."""
    x=np.asarray(x,dtype=np.float64).reshape(len(x),-1)
    labels=np.asarray(labels)
    classes=np.unique(labels)
    dof=len(x)-len(classes)
    if dof<1:
        raise ValueError("no within-class degrees of freedom")
    total=sum(float(np.sum((x[labels==c]-x[labels==c].mean(0))**2)) for c in classes)
    return total/(x.shape[1]*dof)


def projected_seconds(n_runs: int, *, steps: int, seconds_per_1000_steps: float, evaluation_seconds: float) -> float:
    """Training plus evaluation time for n_runs identical-cost runs."""
    return n_runs*(steps*seconds_per_1000_steps/1000+evaluation_seconds)


def load_pair_reference(name: str) -> dict:
    """Frozen classifier and Pham thresholds for one pair (prepared once with seed 0)."""
    stem=name.replace("/","_")
    folder=ARMB_ROOT/"classifiers"
    record=json.loads((folder/f"{stem}.json").read_text())
    ref=json.loads((folder/f"{stem}_reference.json").read_text())
    checkpoint=folder/f"{stem}.pt"
    if not record["pass"] or record["test_accuracy"]<.97:
        raise RuntimeError(f"classifier {stem} did not pass the 97% threshold")
    meta=next(p for p in _pair_table() if p["name"]==name)
    return {"pair":name,"stem":stem,"classes":meta["classes"],"metadata":meta,"eps_ref":ref["eps_ref"],
            "tau_M":ref["tau_M"],"tau_dup":ref["tau_dup"],"classifier_path":checkpoint,
            "classifier_seed":record["seed"],"classifier_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest()}


def evaluate_armB_model(model: torch.nn.Module, subset: np.ndarray, subset_labels: np.ndarray, *, pair: str,
                        K: int, seed: int, cfg: ArmBConfig, reference: dict, output_dir: str | Path,
                        population: np.ndarray, population_labels: np.ndarray) -> dict:
    """The approved pilot evaluation (same calls, order and generator streams) for any pair and K.

    Added after it, without drawing random numbers: labels at a fixed 0.1 RMS threshold
    (for comparison with Mixtures) and the within-class pixel variance of generated,
    training-subset and full-population images.
    """
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    classifier=PairClassifier().cuda().eval()
    saved=torch.load(reference["classifier_path"],map_location="cuda",weights_only=False)
    classifier.load_state_dict(saved["model"])
    score=ChunkedScore(model,cfg.inference_chunk_size)
    grid=time_grid(.001,10.,cfg.grid_N)
    gen=torch.Generator(device="cuda").manual_seed(seed+1_000_003)
    initial_state=gen.get_state()
    torch.cuda.synchronize()
    start=time.perf_counter()
    with torch.no_grad():
        # The first n_base samples are the base trajectories replayed by the cloning protocol.
        samples=torch.cat([reverse_sde(score,torch.randn((n,784),device="cuda",generator=gen),grid,gen)[0].cpu()
                           for n in (cfg.n_base,cfg.n_gen-cfg.n_base)])
        probabilities=torch.cat([classifier(batch.cuda().reshape(-1,1,28,28)).softmax(-1).cpu()
                                 for batch in samples.split(128)])
    points=torch.tensor(np.asarray(subset,dtype=np.float32).reshape(K,784))
    primary=labels_pham_pools(samples,points,reference["tau_M"],reference["tau_dup"])
    secondary=labels_provisional(samples,points,classifier_confidence=probabilities.max(-1).values.numpy())
    torch.save({"seed":seed,"samples":samples,"predicted_labels":probabilities.argmax(-1),
                "confidence":probabilities.max(-1).values,"labels_pham_full":primary["pham_full_labels"].tolist(),
                "labels_provisional":secondary.tolist()},out/"samples.pt")
    _sample_grid(samples,probabilities,out/"samples_grid.png",seed=seed,classes=reference["classes"],
                 title=f"{pair}, K={K}, seed={seed}, {cfg.steps} steps; classifier label and confidence")
    torch.cuda.synchronize()
    generation_seconds=time.perf_counter()-start
    clone_start=time.perf_counter()
    clone_gen=torch.Generator(device="cuda")
    clone_gen.set_state(initial_state)
    def label_fn(x):
        return torch.cat([classifier(batch.reshape(-1,1,28,28)).argmax(-1) for batch in x.split(128)])
    with torch.no_grad():
        cloned=collapse_time_cloning(eps=reference["eps_ref"],K=K,score_fn=score,d=784,n_base=cfg.n_base,
            clone_times=np.geomspace(.01,3.,cfg.n_clone_times),label_fn=label_fn,train_points=points.cuda(),
            grid_N=cfg.grid_N,gen=clone_gen,batch_size=cfg.n_base,t_min=.001,T=10.,device="cuda",dtype=torch.float32)
    clones=cloned["clones"]
    clones["seed"],clones["K"]=seed,K
    clones["regime"]=primary["pham_full_labels"][clones.base_id.to_numpy(dtype=int)]
    clones.to_parquet(out/"clones.parquet",index=False)
    curve=agreement_curve(clones)
    curve["seed"],curve["K"]=seed,K
    curve.to_csv(out/"agreement_curve.csv",index=False)
    bootstrap=bootstrap_crossing(clones,.775,seed=seed,n_boot=1000)
    torch.cuda.synchronize()
    cloning_seconds=time.perf_counter()-clone_start
    meta=reference["metadata"]
    report={"seed":seed,"pair":reference["stem"],"K":K,"steps":cfg.steps,"batch_size":cfg.batch_size,"lr":cfg.lr,
        "grid_N":cfg.grid_N,"n_gen":cfg.n_gen,"n_base":cfg.n_base,"n_clone_times":cfg.n_clone_times,
        "inference_chunk_size":cfg.inference_chunk_size,"overlap":meta["overlap"],
        "centred_cosine":meta["centred_cosine"],"classifier_seed":reference["classifier_seed"],
        "generation_and_labelling_seconds":generation_seconds,"cloning_seconds":cloning_seconds,
        "evaluation_seconds":generation_seconds+cloning_seconds,
        "t_S_classifier":t_half(curve,.775),"t_half_classifier":t_half(curve,.75),
        "t_S_bootstrap":bootstrap,"t_S_predicted_spectrum":meta["t_S_pred_1"],
        "t_S_predicted_signal":meta["t_S_pred_sep"],"eps_ref":reference["eps_ref"],
        "tau_M":reference["tau_M"],"tau_dup":reference["tau_dup"],
        "t_C_distance":cloned["distance"],"t_C_same_nn":cloned["same_nn"],
        **{k:v for k,v in primary.items() if not k.endswith("_labels")}}
    for label in ("memorized","spurious","generalized"):
        report[f"provisional_{label}_fraction"]=float(np.mean(secondary==label))
    report["collapse_sensitivity"]={str(scale):collapse_time_cloning(
        clones,eps=scale*reference["eps_ref"],K=K)["distance"] for scale in (.25,.5,1.)}
    report["per_regime"]={}
    for regime in ("memorized","spurious","generalized"):
        selected=clones[clones.regime==regime]
        count=selected.base_id.nunique()
        if count>=30:
            regime_curve=agreement_curve(selected)
            regime_curve["seed"],regime_curve["K"]=seed,K
            regime_curve.to_csv(out/f"agreement_curve_{regime}.csv",index=False)
            report["per_regime"][regime]={"seed":seed,"n_base":count,
                "t_S_classifier":t_half(regime_curve,.775),
                "t_C_distance":collapse_time_cloning(selected,eps=reference["eps_ref"],K=K)["distance"]}
    rms_threshold=.1*np.sqrt(784)
    fixed=labels_pham_pools(samples,points,rms_threshold,rms_threshold)
    report["rms01_threshold_L2"]=float(rms_threshold)
    report.update({"rms01"+k[len("pham"):]:v for k,v in fixed.items() if not k.endswith("_labels")})
    generated=samples.numpy()
    predicted=probabilities.argmax(-1).numpy()
    novel=primary["pham_full_labels"]=="generalized"
    try:
        novel_variance=pooled_within_class_variance_labeled(generated[novel],predicted[novel]) if novel.sum()>=10 else float("nan")
    except ValueError:
        novel_variance=float("nan")
    report["variance"]={"within_var_generated":pooled_within_class_variance_labeled(generated,predicted),
        "within_var_generated_generalized":novel_variance,"n_generalized":int(novel.sum()),
        "within_var_training":pooled_within_class_variance_labeled(points.numpy(),subset_labels),
        "within_var_population":pooled_within_class_variance_labeled(population.reshape(len(population),-1),population_labels),
        "total_var_generated":float(generated.var(0,ddof=1).mean()),
        "total_var_population":float(population.reshape(len(population),-1).astype(np.float64).var(0,ddof=1).mean()),
        "generated_classes_by":"classifier argmax","training_classes_by":"true labels"}
    return report


def _armB_sources() -> dict:
    paths=[Path(__file__)]+[ROOT/"diffusion_memory"/name for name in
           ("sde.py","cloning.py","metrics.py","data.py","models.py","train.py")]
    return {str(p.relative_to(ROOT)).replace("\\","/"):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def _emnist_root(cfg: ArmBConfig) -> Path:
    root=Path(cfg.emnist_root)
    return root if root.is_absolute() else ROOT/root


def run_armB(cfg: ArmBConfig, shard_index: int=0, shard_count: int=1) -> dict:
    """Train and evaluate this shard's runs, skipping identical finished runs (resumable per model)."""
    out=(ROOT/cfg.output).resolve()
    out.mkdir(parents=True,exist_ok=True)
    runs=shard_runs(armB_runs(cfg),shard_index,shard_count)
    source=_armB_sources()
    manifest_path=out/f"run_manifest_shard{shard_index}of{shard_count}.json"
    manifest={"seed":cfg.seed,"config":asdict(cfg),"config_hash":_digest(asdict(cfg)),"shard_index":shard_index,
              "shard_count":shard_count,"source_sha256":source,"torch":torch.__version__,
              "gpu":torch.cuda.get_device_name() if torch.cuda.is_available() else None,
              "planned":[{k:r[k] for k in ("pair","seed","K")} for r in runs],"runs":[]}
    _write_json(manifest_path,manifest)
    loaded={}
    for number,run in enumerate(runs,1):
        pair,seed,K=run["pair"],run["seed"],run["K"]
        if pair not in loaded:
            reference=load_pair_reference(pair)
            images,labels,_=load_emnist_letters(reference["classes"],split="train",root=str(_emnist_root(cfg)),download=False)
            loaded[pair]=(reference,images,labels)
        reference,images,labels=loaded[pair]
        subset,subset_labels=subsample_balanced(images,labels,K,seed)
        data_hash=hashlib.sha256(np.ascontiguousarray(subset.reshape(K,784),dtype=np.float32).tobytes()).hexdigest()
        identity=armB_run_identity(cfg,pair=pair,seed=seed,K=K,data_sha256=data_hash,
                                   classifier_sha256=reference["classifier_sha256"],source_sha256=source)
        folder=out/run["pair_dir"]/f"seed{seed}_K{K}"
        if existing_run_status(folder,identity["config_hash"])=="done":
            print(f"ARM B RESUME {number}/{len(runs)} pair={pair} seed={seed} K={K}",flush=True)
            result=json.loads((folder/"metrics.json").read_text())
        else:
            print(f"ARM B START {number}/{len(runs)} pair={pair} seed={seed} K={K} steps={cfg.steps}",flush=True)
            trained=train_image_score(subset,seed=seed,steps=cfg.steps,batch_size=cfg.batch_size,lr=cfg.lr,output_dir=folder)
            if json.loads((folder/"config.json").read_text())["data_sha256"]!=data_hash:
                raise ValueError("training data hash differs from the planned subset")
            report=evaluate_armB_model(trained["ema"].model.eval(),subset,subset_labels,pair=pair,K=K,seed=seed,
                cfg=cfg,reference=reference,output_dir=folder,population=images,population_labels=labels)
            result=report|{"master_seed":cfg.seed,"config_hash":identity["config_hash"],"identity":identity,
                           "training_config_hash":trained["config_hash"],"training":trained["benchmark"]}
            temporary=folder/"metrics.json.tmp"
            _write_json(temporary,result)
            temporary.replace(folder/"metrics.json")
            del trained
            torch.cuda.empty_cache()
        manifest["runs"].append({"pair":pair,"seed":seed,"K":K,"path":str(folder.relative_to(ROOT)).replace("\\","/"),
                                 "config_hash":identity["config_hash"],"data_sha256":data_hash})
        _write_json(manifest_path,manifest)
        print(f"ARM B DONE {number}/{len(runs)} pair={pair} seed={seed} K={K} "
              f"M={result['pham_full_memorized_fraction']:.4f} S={result['pham_full_spurious_fraction']:.4f} "
              f"G={result['pham_full_generalized_fraction']:.4f} within_var={result['variance']['within_var_generated']:.4f}",flush=True)
    return manifest


def estimate_armB(cfg: ArmBConfig, shard_count: int=1) -> dict:
    """Projected laptop time and disk use from the archived pilot; T4 speed needs its own benchmark."""
    runs=armB_runs(cfg)
    benchmark=json.loads((PILOT_DIR/"benchmark.json").read_text())
    pilot=json.loads((PILOT_DIR/"pilot_report.json").read_text())
    per_run_files=("model.pt","samples.pt","clones.parquet","samples_grid.png","train_log.csv",
                   "agreement_curve.csv","agreement_curve_memorized.csv","config.json","benchmark.json")
    per_run_bytes=sum((PILOT_DIR/name).stat().st_size for name in per_run_files if (PILOT_DIR/name).exists())
    shards=[len(shard_runs(runs,i,shard_count)) for i in range(shard_count)]
    seconds=lambda n: projected_seconds(n,steps=cfg.steps,seconds_per_1000_steps=benchmark["seconds_per_1000_steps"],
                                         evaluation_seconds=pilot["evaluation_seconds"])
    return {"seed":cfg.seed,"runs":len(runs),"runs_per_shard":shards,"steps":cfg.steps,
            "pilot_gpu":benchmark["gpu"],"pilot_seconds_per_1000_steps":benchmark["seconds_per_1000_steps"],
            "pilot_evaluation_seconds":pilot["evaluation_seconds"],
            "projected_hours_one_gpu":seconds(len(runs))/3600,
            "projected_hours_longest_shard":seconds(max(shards))/3600,
            "disk_bytes_per_run_from_pilot":per_run_bytes,"projected_disk_gb":per_run_bytes*len(runs)/1e9,
            "note":"Laptop RTX 3060 timing from the pilot files; time one run on the target GPU before trusting this."}


def _sample_grid(samples: torch.Tensor, probabilities: torch.Tensor, path: Path, *, seed: int,
                 classes: list[str] | tuple[str,str]=("E","R"), title: str | None=None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(8,8,figsize=(12,13))
    for i,ax in enumerate(axes.flat):
        ax.imshow(samples[i].reshape(28,28),cmap="gray",vmin=-1,vmax=1)
        prediction=int(probabilities[i].argmax())
        ax.set_title(f"{classes[prediction]} {float(probabilities[i,prediction]):.2f}",fontsize=8)
        ax.axis("off")
    fig.suptitle(title or f"E/R pilot, K=256, seed={seed}; classifier label and confidence")
    fig.tight_layout()
    fig.savefig(path,dpi=150)
    plt.close(fig)


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",default="configs/gaussian_mixture.yaml")
    parser.add_argument("--seed",type=int,default=0)
    parser.add_argument("--pilot",action="store_true")
    parser.add_argument("--classifiers",action="store_true")
    parser.add_argument("--shard",type=int,default=0,help="Letters: this process's shard (one per GPU)")
    parser.add_argument("--num-shards",type=int,default=1,help="Letters: total number of shards")
    parser.add_argument("--estimate",action="store_true",help="Letters: print projected time and disk, run nothing")
    parser.add_argument("--emnist-root",default=None,help="Letters: override the EMNIST folder (e.g. on Kaggle)")
    args=parser.parse_args()
    seed_everything(args.seed)
    torch.set_num_threads(1)
    values=yaml.safe_load(Path(args.config).read_text()) or {}
    if args.classifiers:
        prepare_classifiers(seed=args.seed)
    elif args.pilot:
        run_pilot(seed=args.seed)
    elif values.get("arm")=="B":
        cfg=ArmBConfig(**(values|({"emnist_root":args.emnist_root} if args.emnist_root else {})))
        if cfg.seed!=args.seed:
            raise ValueError("master seed must match the config")
        if args.estimate:
            print(json.dumps(estimate_armB(cfg,args.num_shards),indent=2))
        else:
            run_armB(cfg,args.shard,args.num_shards)
    else:
        cfg=load_armA_config(args.config)
        if cfg.seed!=args.seed:
            raise ValueError("master seed must match the approved config")
        run_armA(cfg)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
