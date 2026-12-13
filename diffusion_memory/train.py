"""Seeded continuous-OU denoising score matching and validation-only early stopping."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from torch import nn

from diffusion_memory.config import seed_everything
from diffusion_memory.models import EMA, PairClassifier, ScoreMLP


@dataclass
class TrainConfig:
    """Preregistered direct-score recipe; explicit short steps are for smoke tests only."""
    seed: int = 0
    device: str = "cuda"
    batch_size: int = 256
    width: int = 512
    blocks: int = 3
    time_dim: int = 64
    lr: float = 3e-4
    min_lr: float = 1e-5
    weight_decay: float = 1e-4
    gradient_clip: float = 1.
    ema_decay: float = .999
    t_min: float = 1e-3
    T: float = 10.
    steps: int | None = None
    log_every: int = 250

    def __post_init__(self) -> None:
        if self.seed < 0 or min(self.batch_size,self.width,self.blocks,self.time_dim,self.log_every)<1:
            raise ValueError("invalid seed or model/training dimensions")
        if not 0 < self.t_min < self.T or not 0 < self.min_lr <= self.lr:
            raise ValueError("invalid OU interval or learning rates")
        if self.weight_decay < 0 or self.gradient_clip <= 0 or not 0 <= self.ema_decay < 1:
            raise ValueError("invalid regularization, clipping or EMA setting")
        if self.steps is not None and self.steps < 1:
            raise ValueError("explicit optimizer steps must be positive")

    def steps_for(self, K: int) -> int:
        """Return max(20000,ceil(200*K/batch_size)), unless an explicit test budget is set."""
        return self.steps if self.steps is not None else max(20_000,math.ceil(200*K/self.batch_size))


def dsm_loss(score: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Per-coordinate weighted OU DSM: mean ||sqrt(Delta_t)*score+z||²."""
    times = torch.as_tensor(t,dtype=score.dtype,device=score.device).reshape(-1,1)
    return (torch.sqrt(-torch.expm1(-2*times))*score+noise).square().mean()


def _source_hashes() -> dict[str,str]:
    return _compatible_mlp_source_hashes()


def train_score_model(train_points: torch.Tensor | np.ndarray, cfg: TrainConfig,
                      output_dir: str | Path | None = None, *, resume: bool = False) -> dict:
    """Train a direct score with fixed optimizer steps and independent log-uniform OU times.

    Completed checkpoints can be resumed only with identical parameters, data,
    and numerical source hashes. Sampling always uses the returned EMA model.
    No exact score enters this training function.
    """
    seed_everything(cfg.seed)
    torch.set_num_threads(1)
    points = torch.as_tensor(train_points,dtype=torch.float32,device=cfg.device)
    if points.ndim != 2 or len(points)<1 or not torch.isfinite(points).all():
        raise ValueError("training points must be a finite nonempty (K,d) matrix")
    K,d = points.shape
    steps = cfg.steps_for(K)
    sources = _source_hashes()
    data_hash = hashlib.sha256(points.detach().cpu().contiguous().numpy().tobytes()).hexdigest()
    identity = {"seed":cfg.seed,"config":asdict(cfg),"K":K,"d":d,"optimizer_steps":steps,
                "data_sha256":data_hash,"source_sha256":sources,
                "loss":"mean((sqrt(Delta)*score+z)^2), per coordinate; t log-uniform"}
    config_hash = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    destination = Path(output_dir) if output_dir is not None else None
    if destination is not None:
        destination.mkdir(parents=True,exist_ok=True)
    model = ScoreMLP(d,cfg.width,cfg.blocks,cfg.time_dim).to(cfg.device)
    ema = EMA(model,cfg.ema_decay)
    checkpoint_path = destination/"model.pt" if destination is not None else None
    if checkpoint_path is not None and checkpoint_path.exists():
        if not resume:
            raise FileExistsError(checkpoint_path)
        saved = torch.load(checkpoint_path,map_location=cfg.device,weights_only=False)
        if saved["config_hash"] != config_hash:
            raise ValueError("checkpoint configuration/data/source differs; refusing incompatible resume")
        model.load_state_dict(saved["model"])
        ema.model.load_state_dict(saved["ema"])
        print(f"RESUME seed={cfg.seed} K={K} completed optimizer_steps={steps}",flush=True)
        return {"model":model,"ema":ema,"losses":saved["losses"],"optimizer_steps":steps,
                "elapsed_seconds":saved["elapsed_seconds"],"config_hash":config_hash}
    try:
        git_commit = subprocess.check_output(["git","rev-parse","HEAD"],text=True,
                                             cwd=Path(__file__).resolve().parents[1]).strip()
    except subprocess.CalledProcessError:
        git_commit = "unavailable"
    if destination is not None:
        (destination/"config.json").write_text(json.dumps(identity|{"config_hash":config_hash,
            "git_commit":git_commit,"torch":torch.__version__},indent=2)+"\n",encoding="utf-8")
    optimizer = torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=steps,eta_min=cfg.min_lr)
    gen = torch.Generator(device=cfg.device).manual_seed(cfg.seed)
    losses = []
    started = time.perf_counter()
    log_handle = (destination/"train_log.csv").open("w",newline="",encoding="utf-8") if destination else None
    writer = csv.DictWriter(log_handle,fieldnames=["seed","step","loss","lr","gradient_norm","elapsed_seconds"]) if log_handle else None
    if writer:
        writer.writeheader()
    try:
        model.train()
        for step in range(steps):
            clean = points[torch.randint(K,(cfg.batch_size,),device=cfg.device,generator=gen)]
            time_batch = torch.exp(torch.rand(cfg.batch_size,device=cfg.device,generator=gen)*
                                   math.log(cfg.T/cfg.t_min)+math.log(cfg.t_min))
            noise = torch.randn(clean.shape,device=cfg.device,generator=gen)
            diffusion = -torch.expm1(-2*time_batch)[:,None]
            noisy = torch.exp(-time_batch)[:,None]*clean+torch.sqrt(diffusion)*noise
            optimizer.zero_grad(set_to_none=True)
            # This is algebraically identical to dsm_loss, without divide/multiply cancellation.
            loss = (model.scaled_score(noisy,time_batch)+noise).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite DSM loss at step {step+1}")
            loss.backward()
            norm = nn.utils.clip_grad_norm_(model.parameters(),cfg.gradient_clip,error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            ema.update(model)
            value = float(loss.detach())
            losses.append(value)
            if (step+1)%cfg.log_every==0 or step==0 or step+1==steps:
                row = {"seed":cfg.seed,"step":step+1,"loss":value,"lr":scheduler.get_last_lr()[0],
                       "gradient_norm":float(norm),"elapsed_seconds":time.perf_counter()-started}
                if writer:
                    writer.writerow(row)
                    log_handle.flush()
                if (step+1)%5000==0 or step==0 or step+1==steps:
                    print(f"TRAIN seed={cfg.seed} K={K} step={step+1}/{steps} "
                          f"DSM={value:.6f} elapsed={row['elapsed_seconds']:.1f}s",flush=True)
    finally:
        if log_handle:
            log_handle.close()
    elapsed = time.perf_counter()-started
    ema.model.eval()
    if checkpoint_path is not None:
        state = {"seed":cfg.seed,"model":model.state_dict(),"ema":ema.model.state_dict(),
                 "losses":losses,"optimizer_steps":steps,"elapsed_seconds":elapsed,"config_hash":config_hash}
        temporary = checkpoint_path.with_suffix(".pt.tmp")
        torch.save(state,temporary)
        temporary.replace(checkpoint_path)
    return {"model":model,"ema":ema,"losses":losses,"optimizer_steps":steps,
            "elapsed_seconds":elapsed,"config_hash":config_hash}


def train_pair_classifier(images: torch.Tensor, labels: torch.Tensor, *, seed: int,
                          device: str = "cuda", epochs: int = 50, patience: int = 5,
                          output_dir: str | Path | None = None) -> dict:
    """Early-stop a 2-conv classifier on a seeded 10% split of TRAINING data only.

    This API accepts no test split. Call evaluate_classifier once separately
    after training to assess held-out test accuracy without choosing a checkpoint.
    """
    from diffusion_memory.metrics import stratified_train_val_split
    seed_everything(seed)
    train_indices,val_indices = stratified_train_val_split(labels.cpu().numpy(),seed)
    X,y = images.to(device=device,dtype=torch.float32),labels.to(device=device,dtype=torch.long)
    model = PairClassifier().to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=1e-3)
    gen = torch.Generator(device=device).manual_seed(seed)
    train_ids = torch.tensor(train_indices,device=device)
    best_loss, best_state, stalled = float("inf"),None,0
    history = []
    for epoch in range(epochs):
        model.train()
        order = train_ids[torch.randperm(len(train_ids),device=device,generator=gen)]
        for batch in order.split(128):
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(X[batch]),y[batch])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            logits = model(X[val_indices])
            val_loss = float(nn.functional.cross_entropy(logits,y[val_indices]))
            accuracy = float((logits.argmax(1)==y[val_indices]).float().mean())
        history.append({"seed":seed,"epoch":epoch+1,"validation_loss":val_loss,"validation_accuracy":accuracy})
        if val_loss < best_loss:
            best_loss,best_state,stalled = val_loss,copy.deepcopy(model.state_dict()),0
        else:
            stalled += 1
            if stalled >= patience:
                break
    model.load_state_dict(best_state)
    if output_dir is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True,exist_ok=True)
        import pandas as pd
        pd.DataFrame(history).to_csv(destination/"classifier_validation.csv",index=False)
        torch.save({"seed":seed,"model":best_state,"train_indices":train_indices,
                    "validation_indices":val_indices},destination/"model.pt")
    return {"model":model,"history":history,"train_indices":train_indices,"validation_indices":val_indices}


@torch.no_grad()
def evaluate_classifier(model: nn.Module, test_images: torch.Tensor, test_labels: torch.Tensor) -> float:
    """Compute final held-out accuracy without updating weights or selecting a checkpoint."""
    model.eval()
    device = next(model.parameters()).device
    correct = 0
    for start in range(0,len(test_images),256):
        prediction = model(test_images[start:start+256].to(device=device,dtype=torch.float32)).argmax(1)
        correct += int((prediction==test_labels[start:start+256].to(device)).sum())
    return correct/len(test_images)


# Letters additions: the original MLP numerical code above remains unchanged.
def _compatible_mlp_source_hashes() -> dict[str,str]:
    """Preserve legacy identity only after reconstructing and hashing its exact sources.

    This allows additive image-model/trainer code, never a numerical MLP change.
    Any change to the original code invalidates the legacy hashes automatically.
    """
    train_path=Path(__file__)
    model_path=train_path.with_name("models.py")
    original_train=train_path.read_text(encoding="utf-8").split(
        "\n\n\n# Letters additions:",1)[0]+"\n"
    original_train=original_train.replace("    return _compatible_mlp_source_hashes()\n",
        '    return {path.name: hashlib.sha256(path.read_bytes()).hexdigest()\n'
        '            for path in (Path(__file__),Path(__file__).with_name("models.py"))}\n',1)
    original_model=model_path.read_text(encoding="utf-8").split("\n\n\nclass _ImageResidualBlock",1)[0]+"\n"
    legacy={"train.py":"940fac5661729b8bbdd7ae7e6898af03d1c60f10e97245812c0ffce07bf63469",
            "models.py":"941e850f48073705258c4f3f0451c33d915f3d9ae5c496e107aa488ffd000925"}
    reconstructed={"train.py":hashlib.sha256(original_train.encode()).hexdigest(),
                   "models.py":hashlib.sha256(original_model.encode()).hexdigest()}
    if reconstructed==legacy:
        return reconstructed
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (train_path,model_path)}


def train_image_score(train_points: torch.Tensor | np.ndarray | None, *, seed: int,
                      steps: int, batch_size: int, lr: float, output_dir: str | Path,
                      population_sigma: float | None=None) -> dict:
    """Train the image OU score and EMA, saving synchronized GPU benchmarks.

    Population Gaussian draws are available only to the exact convergence test.
    Production uses the fixed K-image pool without augmentation. AdamW uses the
    image recipe's zero weight decay, cosine decay to 1e-5, and clip norm 1.
    """
    from diffusion_memory.models import UNetDenoiser
    seed_everything(seed)
    torch.set_num_threads(1)
    if not torch.cuda.is_available():
        raise RuntimeError("image training requires CUDA")
    if (train_points is None)!=(population_sigma is not None):
        raise ValueError("choose either a finite image pool or a Gaussian test population")
    points=None if train_points is None else torch.as_tensor(train_points,dtype=torch.float32,device="cuda").reshape(-1,784)
    out=Path(output_dir)
    out.mkdir(parents=True,exist_ok=True)
    data_hash=None if points is None else hashlib.sha256(points.cpu().numpy().tobytes()).hexdigest()
    identity={"seed":seed,"steps":steps,"batch_size":batch_size,"lr":lr,"min_lr":1e-5,
        "weight_decay":0.,"gradient_clip":1.,"ema_decay":.999,"t_min":.001,"T":10.,
        "population_sigma":population_sigma,"data_sha256":data_hash,"dtype":"float32",
        "source_sha256":{p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in (Path(__file__),Path(__file__).with_name("models.py"))}}
    digest=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    model=UNetDenoiser().cuda()
    ema=EMA(model,.999)
    path=out/"model.pt"
    if path.exists():
        saved=torch.load(path,map_location="cuda",weights_only=False)
        if saved["config_hash"]!=digest:
            raise ValueError("image checkpoint configuration/data/source mismatch")
        model.load_state_dict(saved["model"])
        ema.model.load_state_dict(saved["ema"])
        return {"model":model,"ema":ema,"benchmark":saved["benchmark"],"config_hash":digest}
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=0.)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=steps,eta_min=1e-5)
    gen=torch.Generator(device="cuda").manual_seed(seed)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start=time.perf_counter()
    block_start=start
    loss_sum=0.
    log=[]
    (out/"config.json").write_text(json.dumps(identity|{"config_hash":digest},indent=2)+"\n")
    model.train()
    with (out/"train_log.csv").open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=["seed","step","loss","mean_loss_last_1000",
                                                "lr","elapsed_seconds","seconds_per_1000_steps"])
        writer.writeheader()
        for step in range(1,steps+1):
            clean=(population_sigma*torch.randn((batch_size,784),device="cuda",generator=gen)
                   if points is None else points[torch.randint(len(points),(batch_size,),device="cuda",generator=gen)])
            times=torch.exp(torch.rand(batch_size,device="cuda",generator=gen)*math.log(10/.001)+math.log(.001))
            noise=torch.randn(clean.shape,device="cuda",generator=gen)
            noisy=torch.exp(-times)[:,None]*clean+torch.sqrt(-torch.expm1(-2*times))[:,None]*noise
            optimizer.zero_grad(set_to_none=True)
            loss=(model.scaled_score(noisy,times)+noise).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite image DSM at step {step}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            ema.update(model)
            value=float(loss.detach())
            loss_sum+=value
            if step%1000==0 or step==steps:
                torch.cuda.synchronize()
                now=time.perf_counter()
                count=1000 if step%1000==0 else step%1000
                row={"seed":seed,"step":step,"loss":value,"mean_loss_last_1000":loss_sum/count,
                     "lr":scheduler.get_last_lr()[0],"elapsed_seconds":now-start,
                     "seconds_per_1000_steps":(now-block_start)*1000/count}
                writer.writerow(row)
                handle.flush()
                log.append(row)
                print(f"IMAGE TRAIN {out.name} step={step}/{steps} DSM={value:.6f} "
                      f"seconds/1000={row['seconds_per_1000_steps']:.2f}",flush=True)
                block_start=now
                loss_sum=0.
    torch.cuda.synchronize()
    elapsed=time.perf_counter()-start
    benchmark={"seed":seed,"parameter_count":sum(p.numel() for p in model.parameters()),
        "optimizer_steps":steps,"training_seconds":elapsed,"seconds_per_1000_steps":elapsed*1000/steps,
        "peak_allocated_bytes":torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes":torch.cuda.max_memory_reserved(),"final_dsm_loss":value,
        "final_1000_mean_dsm_loss":log[-1]["mean_loss_last_1000"],"gpu":torch.cuda.get_device_name()}
    temporary=path.with_suffix(".pt.tmp")
    torch.save({"seed":seed,"model":model.state_dict(),"ema":ema.model.state_dict(),
                "config_hash":digest,"benchmark":benchmark},temporary)
    temporary.replace(path)
    (out/"benchmark.json").write_text(json.dumps(benchmark,indent=2)+"\n")
    return {"model":model,"ema":ema,"benchmark":benchmark,"config_hash":digest}
