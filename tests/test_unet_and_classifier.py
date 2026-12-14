"""Mixtures provenance and Letters OU image-score/classifier acceptance tests."""
from __future__ import annotations

from dataclasses import asdict
import hashlib
from pathlib import Path
import json

import numpy as np
import pandas as pd
import pytest
import torch

from diffusion_memory.config import seed_everything
from diffusion_memory.sde import reverse_sde, time_grid

ROOT=Path(__file__).resolve().parents[1]


def test_armA_settled_recipe_and_gate2_reuse_hashes():
    """Rebuild all baseline training hashes even in a checkout without weights."""
    from experiments.diffusion_baseline_check import baseline_data
    from experiments.diffusion_sweep import load_armA_config, verify_gate2_run
    from diffusion_memory.paths import resolve_result_path
    cfg=load_armA_config(ROOT/"configs/gaussian_mixture.yaml")
    assert cfg.correlations==[0.,.5,.8,.9]
    assert cfg.K==[16,32,64,128,256,512,1024,2048] and cfg.seeds==[0,1,2]
    assert (cfg.d,cfg.R,cfg.sigma,cfg.width,cfg.blocks,cfg.time_dim)==(50,3.,.5,512,3,64)
    assert (cfg.batch_size,cfg.lr,cfg.min_lr,cfg.weight_decay,cfg.ema_decay)==(256,3e-4,1e-5,1e-4,.999)
    assert (cfg.grid_N,cfg.n_gen,cfg.n_base,cfg.n_clone_times)==(1000,2000,200,30)
    manifest = json.loads((ROOT / cfg.output / "run_manifest.json").read_text())
    reused = {(r["seed"], r["K"]): r for r in manifest["runs"] if r["reused"]}
    assert set(reused) == {(seed, K) for seed in cfg.seeds for K in cfg.K}
    for seed in cfg.seeds:
        _, _, pool, _, _ = baseline_data(cfg, seed=seed)
        for K in cfg.K:
            entry = reused[seed, K]
            run = ROOT / resolve_result_path(entry["path"])
            config = json.loads((run / "config.json").read_text())
            metrics = json.loads((run / "metrics.json").read_text())
            digest = hashlib.sha256(pool[:K].astype(np.float32).tobytes()).hexdigest()
            assert digest == config["data_sha256"] == entry["data_sha256"]
            assert config["config_hash"] == entry["training_config_hash"]
            assert metrics["config_hash"] == entry["evaluation_config_hash"]
            assert (metrics["seed"], metrics["K"]) == (seed, K)
    cfg.lr=1e-3
    with pytest.raises(ValueError, match="training configuration hash/recipe mismatch"):
        verify_gate2_run(cfg,seed=0,K=16)


def test_armA_gate2_checkpoint_reuse():
    """Verify every available model and report any missing local checkpoints."""
    from experiments.diffusion_sweep import load_armA_config, verify_gate2_run
    cfg = load_armA_config(ROOT / "configs/gaussian_mixture.yaml")
    missing = 0
    for seed in cfg.seeds:
        for K in cfg.K:
            run = ROOT / "results/diffusion/baseline_check" / f"seed{seed}_K{K}"
            if not (run / "model.pt").is_file():
                missing += 1
                continue
            provenance = verify_gate2_run(cfg, seed=seed, K=K)
            assert provenance["data_hash_verified"] and provenance["config_hash_verified"]
    if missing:
        pytest.skip(f"{missing} local baseline model.pt files absent (excluded from Git)")


def test_armA_aggregation_exact_transition_peak_and_seed_bootstrap():
    from experiments.diffusion_aggregate import aggregate_frame
    rows=[]
    for rho in (0.,.5):
        for seed,star in enumerate((64.,128.,256.)):
            for K in (16,32,64,128,256,512,1024,2048):
                m=float(np.clip(.5+.25*np.log2(star/K),0,1))
                s=.2 if K==512 else 0.
                rows.append({"seed":seed,"rho":rho,"K":K,
                    "pham_full_memorized_fraction":m,"pham_full_spurious_fraction":s,
                    "pham_full_generalized_fraction":1-m-s,"t_S_sign":.8+.1*seed,
                    "t_S_latent":.7+.1*seed})
    summary,transitions=aggregate_frame(pd.DataFrame(rows),seed=0,n_boot=1000)
    assert len(summary)==16 and len(transitions)==2
    assert transitions.K_star.tolist()==pytest.approx([128.,128.])
    for _,row in transitions.iterrows():
        assert row.K_star_ci_low==pytest.approx(64.)
        assert row.K_star_ci_high==pytest.approx(256.)
        assert row.K_spur==512 and row.K_spur_ci_low==512 and row.K_spur_ci_high==512
    assert summary.iloc[0].t_S_sign_mean==pytest.approx(.9)
    assert summary.iloc[0].t_S_sign_sem==pytest.approx(.1/np.sqrt(3))
    assert summary.iloc[0].t_S_sign_ci_low==pytest.approx(.8)
    assert summary.iloc[0].t_S_sign_ci_high==pytest.approx(1.)


def test_unet_shape_time_embedding_parameter_count_and_exact_OU_scaling():
    from diffusion_memory.models import UNetDenoiser
    seed_everything(0)
    torch.set_num_threads(1)
    model=UNetDenoiser()
    assert 2_000_000<=sum(p.numel() for p in model.parameters())<=4_000_000
    x=torch.randn(3,1,28,28)
    t=torch.tensor([.05,.5,3.])
    assert model(x,t).shape==x.shape
    torch.testing.assert_close(model(x.flatten(1),t).reshape_as(x),model(x,t))
    torch.testing.assert_close(model(x,.5),model(x,torch.full((3,),.5)))
    with torch.no_grad():
        model.output.weight.zero_()
        model.output.bias.fill_(2.)
    expected=2/torch.sqrt(-torch.expm1(-2*t))[:,None,None,None]
    torch.testing.assert_close(model(x,t),expected.expand_as(x))
    with pytest.raises(ValueError):
        model(x,0.)
    assert all(module.num_groups==8 for module in model.modules() if isinstance(module,torch.nn.GroupNorm))


def test_classifier_validation_and_final_test_are_separate(tmp_path,monkeypatch):
    import diffusion_memory.train as training
    from diffusion_memory.metrics import stratified_train_val_split
    seed_everything(7)
    torch.set_num_threads(1)
    images=torch.randn(80,1,28,28)
    labels=torch.tensor([0]*40+[1]*40)
    # Any call during training is a failure; the training API receives train data only.
    def forbidden(*args,**kwargs):
        pytest.fail("test evaluation was used for training or checkpoint selection")
    monkeypatch.setattr(training,"evaluate_classifier",forbidden)
    trained=training.train_pair_classifier(images,labels,seed=7,device="cpu",epochs=2,
                                            output_dir=tmp_path)
    expected_train,expected_val=stratified_train_val_split(labels.numpy(),seed=7)
    np.testing.assert_array_equal(trained["train_indices"],expected_train)
    np.testing.assert_array_equal(trained["validation_indices"],expected_val)
    assert len(expected_train)==72 and len(expected_val)==8
    assert set(expected_train).isdisjoint(expected_val)
    assert len(trained["history"])==2


@pytest.mark.slow
def test_unet_learns_single_gaussian_and_round_trip():
    """Fresh population N(0,I) probes: <=10% score error and <=3% variance error."""
    from diffusion_memory.models import UNetDenoiser
    from experiments.diffusion_sweep import train_image_score, ChunkedScore
    assert torch.cuda.is_available(),"the approved image convergence test requires CUDA"
    out=ROOT/"results/diffusion/emnist_pairs/exact_tests/gaussian_seed0"
    trained=train_image_score(None,seed=0,steps=6000,batch_size=64,lr=2e-4,
                              output_dir=out,population_sigma=1.)
    model=trained["ema"].model.eval()
    gen=torch.Generator(device="cuda").manual_seed(101)
    x=torch.randn((128,784),device="cuda",generator=gen)
    rows=[]
    with torch.no_grad():
        for t in (.05,.1,.5,1.,3.):
            error=float(torch.linalg.vector_norm(model(x,t)+x)/torch.linalg.vector_norm(x))
            rows.append({"seed":0,"probe_seed":101,"t":t,"relative_l2":error,"limit":.1})
            assert error<=.1,rows
        samples,_=reverse_sde(ChunkedScore(model,64),torch.randn((1024,784),device="cuda",generator=gen),
                              time_grid(.001,10.,500),gen)
    mean=float(samples.mean())
    variance=float(samples.var(unbiased=True))
    rows.append({"seed":0,"probe_seed":101,"mean":mean,"variance":variance})
    pd.DataFrame(rows).to_csv(out/"convergence.csv",index=False)
    assert abs(mean)<=4/np.sqrt(samples.numel())
    assert abs(variance-1.)<=.03


@pytest.mark.slow
def test_all_pair_classifiers_held_out_accuracy():
    from experiments.diffusion_sweep import prepare_classifiers
    summary=prepare_classifiers(seed=0)
    assert set(summary.pair)=={"O_V","T_X","E_R"}
    assert np.all(summary.train_n==4320) and np.all(summary.validation_n==480)
    assert np.all(summary.test_evaluations==1)
    assert np.all(summary.test_accuracy>=.97),summary.to_dict("records")
