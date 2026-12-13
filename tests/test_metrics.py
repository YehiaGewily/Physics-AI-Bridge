"""Primary duplication labels and secondary density labels have separate exact tests."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from diffusion_memory.metrics import (
    labels_pham, labels_pham_pools, labels_provisional, nearest_neighbours,
    estimate_K_star, collapse_time_cloning, stratified_train_val_split,
)
from diffusion_memory.scores import MixtureScore
from diffusion_memory.data import gaussian_mixture


def test_primary_memorized_spurious_and_generalized_ground_truths():
    rng = np.random.default_rng(0)
    training = rng.normal(size=(32, 10))
    near_training = training+rng.normal(scale=1e-4, size=training.shape)
    assert np.all(labels_pham(near_training, training, .01, .01) == "memorized")
    distinct = rng.normal(size=(100, 10))+20
    duplicate_pairs = np.repeat(distinct[:5], 2, axis=0)+rng.normal(scale=1e-6, size=(10,10))
    assert np.all(labels_pham(duplicate_pairs, training, .01, .01) == "spurious")
    means = torch.tensor([[5.]+[0.]*9, [-5.]+[0.]*9], dtype=torch.float64)
    fresh = means.numpy()[rng.integers(2,size=1000)]+rng.normal(scale=.5,size=(1000,10))
    assert np.all(labels_pham(fresh, training, .01, .01) == "generalized")
    # Inclusive thresholds and memorization priority are part of Pham's definitions.
    boundary = np.array([[1., 0.], [1., 0.]])
    assert np.all(labels_pham(boundary, np.array([[0.,0.]]), 1., .001) == "memorized")


def test_secondary_memorized_midpoint_density_tail_and_classifier_boundary():
    rng = np.random.default_rng(1)
    means = np.array([[5.]+[0.]*9, [-5.]+[0.]*9])
    draw = lambda n: means[rng.integers(2,size=n)]+rng.normal(scale=.5,size=(n,10))
    training, reference, fresh = draw(256), draw(10_000), draw(2000)
    exact = MixtureScore(torch.tensor(means), .5)
    logpdf = lambda x: exact.mixture_logpdf_t(torch.tensor(x), 0.).numpy()
    q01 = float(np.quantile(logpdf(reference), .01))
    noisy = training+rng.normal(scale=1e-4,size=training.shape)
    assert np.all(labels_provisional(noisy, training, log_density=logpdf(noisy), q01=q01) == "memorized")
    assert labels_provisional(np.zeros((1,10)),training,log_density=logpdf(np.zeros((1,10))),q01=q01)[0] == "spurious"
    actual = labels_provisional(fresh, training, log_density=logpdf(fresh), q01=q01)
    # Fresh true draws include the specified low-density 1% tail; test that exact definition.
    expected = np.where(logpdf(fresh)<q01,"spurious","generalized")
    np.testing.assert_array_equal(actual,expected)
    assert np.mean(actual=="generalized") > .97
    far = np.array([[100., 100.], [101., 101.]])
    labels = labels_provisional(far,np.array([[0.,0.],[1.,1.]]),classifier_confidence=np.array([.699,.7]))
    assert labels.tolist() == ["spurious","generalized"]


def test_primary_full_pool_and_prop4k_recompute_their_own_neighbours():
    training = np.array([[-100.,-100.],[-200.,-200.]])
    pool = np.column_stack([np.arange(2000.), np.full(2000, 10.)])
    pool[8:16] = pool[:8]
    result = labels_pham_pools(pool, training, .001, .001)
    assert result["pham_full_n"] == 2000 and result["pham_prop4k_n"] == 8
    assert result["pham_full_labels"][:8].tolist() == ["spurious"]*8
    assert result["pham_prop4k_labels"].tolist() == ["generalized"]*8
    assert result["pham_full_spurious_count"] == 16


def test_nearest_neighbours_match_brute_force_and_exclude_only_self_index():
    rng = np.random.default_rng(3)
    queries, points = rng.normal(size=(17,4)), rng.normal(size=(25,4))
    distances, indices = nearest_neighbours(queries, points, k=2)
    brute = np.linalg.norm(queries[:,None]-points[None],axis=2)
    expected_indices = np.argsort(brute,axis=1)[:,:2]
    np.testing.assert_array_equal(indices, expected_indices)
    np.testing.assert_allclose(distances,np.take_along_axis(brute,expected_indices,1),atol=1e-12,rtol=0)
    duplicated = np.array([[0.,0.],[0.,0.],[10.,10.]])
    distances, _ = nearest_neighbours(duplicated,duplicated,k=1,exclude_self=True)
    assert distances[:2,0].tolist() == [0.,0.]


def test_K_star_log_interpolation_seed_bootstrap_and_censoring():
    rows = []
    for seed, star in enumerate((8.,16.,32.)):
        for K in (2,4,8,16,32,64):
            fraction = np.clip(.5+.25*(np.log2(star)-np.log2(K)),0,1)
            rows.append({"seed":seed,"K":K,"memorized_fraction":fraction})
    result = estimate_K_star(pd.DataFrame(rows),seed=5,n_boot=1000)
    assert result["estimate"] == pytest.approx(16.)
    assert result["ci95"] == pytest.approx([8.,32.])
    assert result["ci_width_decades"] == pytest.approx(np.log10(4.))
    assert result["bootstrap_valid"] == 1000
    censored = pd.DataFrame(rows)
    censored.memorized_fraction = .9
    assert np.isnan(estimate_K_star(censored,seed=5,n_boot=20)["estimate"])
    with pytest.raises(ValueError):
        estimate_K_star(pd.DataFrame(rows+rows[:1]),seed=0,n_boot=10)


def test_classifier_split_uses_only_supplied_training_indices():
    y = np.repeat([0,1], [2400,2400])
    train, val = stratified_train_val_split(y,seed=7)
    assert len(train)==4320 and len(val)==480
    assert not set(train)&set(val)
    assert set(train)|set(val) == set(range(len(y)))
    assert np.bincount(y[val]).tolist() == [240,240]
    a,b = stratified_train_val_split(y,seed=7)
    np.testing.assert_array_equal(a,train)
    np.testing.assert_array_equal(b,val)


def test_collapse_wrapper_preserves_operational_definition():
    df = pd.DataFrame({"base_id":[0,1,0,1],"t_clone":[.1,.1,1.,1.],
        "same_class":[True,True,False,True],"phi_sign":[1.,1.,0.,1.],
        "same_nn":[1.,1.,0.,0.],"clone_dist":[.01,.02,1.,2.]})
    result = collapse_time_cloning(df,eps=.1,K=2)
    assert result["distance"] == .1
    assert .1 < result["same_nn"] < 1.


def test_gate2_four_preregistered_criteria_use_primary_full_pool_only():
    from experiments.diffusion_baseline_check import evaluate_gate2_summary
    rows=[]
    for seed in (0,1,2):
        for K in (2,4,8,16,32,64,128,256,512,1024,2048):
            fraction=float(np.clip(.5+.25*(4-np.log2(K)),0,1))
            rows.append({"seed":seed,"K":K,"pham_full_memorized_fraction":fraction,
                         "pham_full_generalized_fraction":1-fraction,
                         "provisional_memorized_fraction":1-fraction,
                         "t_S_sign":.83,"t_S_exact_sign":.8296582082})
    frame=pd.DataFrame(rows)
    report=evaluate_gate2_summary(frame,seed=0,n_boot=100)
    assert report["gate2_pass"] and len(report["checks"])==4
    assert report["K_star"]["estimate"]==pytest.approx(16.)
    assert report["primary_policy"]=="pham_full"
    frame.loc[frame.K==512,"pham_full_generalized_fraction"] = .5
    frame.loc[frame.K==512,"t_S_sign"] = 2.
    report=evaluate_gate2_summary(frame,seed=0,n_boot=100)
    assert report["gate2_pass"] and report["K_max"]==2048
    assert report["K512_comparison"]["generalized_fraction"]==.5
    assert report["K512_comparison"]["t_S_sign"]==2.
    frame.loc[frame.K==2048,"pham_full_generalized_fraction"] = .5
    assert not evaluate_gate2_summary(frame,seed=0,n_boot=100)["gate2_pass"]


def test_gate2_transition_uses_second_and_penultimate_grid_points():
    from experiments.diffusion_baseline_check import evaluate_gate2_summary
    grid=[2,4,8,16,32,64,128,256,512,1024,2048]
    for star, expected in ((512., True),(1024., True),(1500., False)):
        frame=pd.DataFrame([{"seed":seed,"K":K,
            "pham_full_memorized_fraction":float(np.clip(.5+.25*np.log2(star/K),0,1)),
            "pham_full_generalized_fraction":1.,"t_S_sign":.83,"t_S_exact_sign":.83}
            for seed in (0,1,2) for K in grid])
        check=evaluate_gate2_summary(frame,seed=0,n_boot=100)["checks"][2]
        assert check["minimum_K"]==4 and check["maximum_K"]==1024
        assert check["pass"] is expected


def test_gate2_legacy_resume_accepts_only_the_approved_grid_extension():
    import hashlib
    import json
    from dataclasses import asdict
    from experiments.diffusion_baseline_check import Gate2Config, legacy_grid_hash
    cfg=Gate2Config(seed=0,seeds=[0,1,2],K=[2,4,8,16,32,64,128,256,512,1024,2048])
    old=asdict(cfg)
    old["K"]=old["K"][:-2]
    digest=hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest()
    report={"config":old,"config_hash":digest}
    assert legacy_grid_hash(cfg,report)==digest
    for field, value in (("lr",.001),("seed",1),("K",[2,4,8])):
        changed=dict(old,**{field:value})
        bad={"config":changed,"config_hash":hashlib.sha256(
            json.dumps(changed,sort_keys=True).encode()).hexdigest()}
        with pytest.raises(ValueError):
            legacy_grid_hash(cfg,bad)
    with pytest.raises(ValueError):
        legacy_grid_hash(cfg,dict(report,config_hash="wrong"))


@pytest.mark.parametrize("seed",[0,1,2])
def test_gate2_fixed_pool_preserves_all_old_prefixes_and_references(seed):
    from experiments.diffusion_baseline_check import Gate2Config, baseline_data
    cfg=Gate2Config(seed=0,seeds=[0,1,2],K=[2,4,8,16,32,64,128,256,512,1024,2048])
    means,_,direction,sample=gaussian_mixture(50,0.,3.,.5,seed)
    pool,labels=sample(4096)
    ids=np.column_stack([np.flatnonzero(labels==c)[:256] for c in (0,1)]).ravel()
    old=pool[ids]
    reference,_=sample(2048)
    density,_=sample(10000)
    new_means,new_direction,training,new_reference,new_density=baseline_data(cfg,seed=seed)
    np.testing.assert_array_equal(new_means,means)
    np.testing.assert_array_equal(new_direction,direction)
    for K in cfg.K[:-2]:
        np.testing.assert_array_equal(training[:K],old[:K])
    assert training.shape==(2048,50)
    np.testing.assert_array_equal(new_reference,reference)
    np.testing.assert_array_equal(new_density,density)
