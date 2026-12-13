"""Separate duplication/density labels, seed bootstrap, and clone observables."""
from __future__ import annotations

import numpy as np
import pandas as pd
import torch


def agreement_curve(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate independent base pairs at each actual clone time.

    Soft-posterior uncertainty uses its empirical variance, not a Bernoulli SE.
    Both columns retain one observation per independent base trajectory.
    """
    rows = []
    for t, group in df.groupby("t_clone", sort=True):
        row = {"t_clone": float(t), "n": len(group)}
        for column in ("phi_sign", "phi_latent", "same_nn"):
            if column in group and group[column].notna().any():
                values = group[column].to_numpy(dtype=float)
                row[column] = float(np.mean(values))
                row[column+"_se"] = float(np.std(values, ddof=1)/np.sqrt(len(values))) if len(values)>1 else np.nan
        row["phi"] = row.get("phi_sign", float(group.same_class.mean()))
        row["se"] = row.get("phi_sign_se", np.nan)
        row["clone_dist_median"] = float(group.clone_dist.median())
        rows.append(row)
    return pd.DataFrame(rows)


def t_half(curve: pd.DataFrame, level: float = .75, *, column: str = "phi_sign") -> float:
    """Interpolate the last downward crossing in ln(time); absent crossings are NaN.

    No extrapolation or forced monotonicity is applied to noisy observations.
    Exact equality is handled before interpolation.
    """
    data = curve[["t_clone", column]].dropna().sort_values("t_clone")
    t, phi = data.t_clone.to_numpy(), data[column].to_numpy()
    if not len(t):
        return float("nan")
    exact = np.flatnonzero(phi == level)
    if len(exact):
        return float(t[exact[-1]])
    indices = np.flatnonzero((phi[:-1] > level) & (phi[1:] < level))
    if not len(indices):
        return float("nan")
    i = indices[-1]
    fraction = (level-phi[i])/(phi[i+1]-phi[i])
    if t[i] <= 0:
        return float(t[i]+fraction*(t[i+1]-t[i]))
    return float(np.exp(np.log(t[i])+fraction*np.log(t[i+1]/t[i])))


def bootstrap_crossing(df: pd.DataFrame, level: float = .75, *, column: str = "phi_sign",
                       seed: int, n_boot: int = 1000) -> dict:
    """Resample whole base trajectories, preserving their dependence across clone times."""
    table = df.pivot(index="base_id", columns="t_clone", values=column).sort_index(axis=1)
    if table.isna().any().any():
        raise ValueError("bootstrap requires a complete base-by-time table")
    rng = np.random.default_rng(seed)
    values, times = table.to_numpy(), table.columns.to_numpy(dtype=float)
    samples = []
    for _ in range(n_boot):
        selection = rng.integers(0, len(values), len(values))
        curve = pd.DataFrame({"t_clone": times, column: values[selection].mean(axis=0)})
        samples.append(t_half(curve, level, column=column))
    finite = np.asarray(samples)[np.isfinite(samples)]
    ci = np.quantile(finite, [.025, .975]).tolist() if len(finite) else [np.nan, np.nan]
    return {"seed": seed, "estimate": t_half(agreement_curve(df), level, column=column),
            "ci95": ci, "valid_resamples": len(finite), "n_boot": n_boot}


def t_collapse(df: pd.DataFrame, eps: float | None = None, *, method: str = "distance",
               K: int | None = None) -> float:
    """Distance: largest observed time below eps; same_nn: interpolated midpoint crossing."""
    curve = agreement_curve(df)
    if method == "same_nn":
        if K is None or K < 2:
            raise ValueError("same_nn collapse requires K >= 2")
        return t_half(curve, (1+1/K)/2, column="same_nn")
    if method != "distance" or eps is None or eps <= 0:
        raise ValueError("distance collapse requires positive eps")
    selected = curve.loc[curve.clone_dist_median < eps, "t_clone"]
    return float(selected.max()) if len(selected) else float("nan")


def reference_eps(ref_points: torch.Tensor | np.ndarray) -> float:
    """Half the median nearest-neighbour RMS spacing, excluding each point itself."""
    points = torch.as_tensor(ref_points, dtype=torch.float64)
    if points.ndim != 2 or len(points)<2:
        raise ValueError("reference set needs at least two vectors")
    minima = []
    for start in range(0, len(points), 512):
        distance = torch.cdist(points[start:start+512], points)
        rows = torch.arange(len(distance), device=points.device)
        distance[rows, start+rows] = float("inf")
        minima.append(distance.min(1).values)
    return .5*float(torch.quantile(torch.cat(minima), .5))/np.sqrt(points.shape[1])


def collapse_predictions(K: int, d: int, sigma: float) -> dict[str, float]:
    """Return both requested collapse references; the second is Biroli (2024), Eq. 10."""
    power_log = 2*np.log(K)/d
    return {"predicted_power": .5*float(np.log1p(sigma*sigma*np.exp(-power_log))),
            "predicted_biroli_eq10": .5*float(np.log1p(sigma*sigma/np.expm1(power_log)))}


def _vectors(values: np.ndarray | torch.Tensor) -> np.ndarray:
    if torch.is_tensor(values):
        values = values.detach().cpu().numpy()
    array = np.asarray(values,dtype=np.float64)
    if array.ndim < 2 or len(array)<1 or not np.isfinite(array).all():
        raise ValueError("expected nonempty finite batched observations")
    return array.reshape(len(array),-1)


def nearest_neighbours(queries: np.ndarray | torch.Tensor, points: np.ndarray | torch.Tensor,
                        k: int = 2, *, exclude_self: bool = False,
                        batch_size: int = 512) -> tuple[np.ndarray,np.ndarray]:
    """Exact Euclidean neighbours; self-exclusion removes only each identical row index."""
    query, reference = _vectors(queries),_vectors(points)
    if query.shape[1] != reference.shape[1] or not 1 <= k <= len(reference)-int(exclude_self):
        raise ValueError("incompatible dimensions or neighbour count")
    if exclude_self and not np.array_equal(query,reference):
        raise ValueError("self-exclusion requires the query and reference arrays to coincide")
    ref = torch.from_numpy(reference)
    distances,indices = [],[]
    for start in range(0,len(query),batch_size):
        matrix = torch.cdist(torch.from_numpy(query[start:start+batch_size]),ref)
        if exclude_self:
            rows = torch.arange(len(matrix))
            matrix[rows,start+rows] = float("inf")
        values,ids = matrix.topk(k,dim=1,largest=False,sorted=True)
        distances.append(values.numpy())
        indices.append(ids.numpy())
    return np.concatenate(distances),np.concatenate(indices)


def labels_pham(samples: np.ndarray | torch.Tensor, training: np.ndarray | torch.Tensor,
                 tau_M: float, tau_dup: float) -> np.ndarray:
    """Pham Eqs.9–11: train duplicates, then non-training generated duplicates.

    Thresholds are Euclidean L2 distances (not squared or per-coordinate RMS).
    The nearest generated neighbour excludes self, but retains other exact copies.
    """
    if tau_M < 0 or tau_dup < 0 or not np.isfinite([tau_M,tau_dup]).all():
        raise ValueError("thresholds must be finite nonnegative L2 distances")
    generated = _vectors(samples)
    distance,_ = nearest_neighbours(generated,training,k=1)
    memorized = distance[:,0] <= tau_M
    duplicate = np.zeros(len(generated),dtype=bool)
    if len(generated)>1:
        generated_distance,_ = nearest_neighbours(generated,generated,k=1,exclude_self=True)
        duplicate = generated_distance[:,0] <= tau_dup
    labels = np.full(len(generated),"generalized",dtype="<U11")
    labels[duplicate & ~memorized] = "spurious"
    labels[memorized] = "memorized"
    return labels


def labels_pham_pools(samples: np.ndarray | torch.Tensor, training: np.ndarray | torch.Tensor,
                       tau_M: float, tau_dup: float) -> dict:
    """Evaluate independent neighbour searches on the fixed full pool and 4K prefix."""
    generated,points = _vectors(samples),_vectors(training)
    if len(generated)!=2000:
        raise ValueError("the preregistered generated pool must contain exactly 2000 samples")
    result = {}
    for prefix, pool in (("pham_full",generated),("pham_prop4k",generated[:min(2000,4*len(points))])):
        labels = labels_pham(pool,points,tau_M,tau_dup)
        result[prefix+"_n"] = len(pool)
        result[prefix+"_labels"] = labels
        for label in ("memorized","spurious","generalized"):
            count = int(np.count_nonzero(labels==label))
            result[f"{prefix}_{label}_count"] = count
            result[f"{prefix}_{label}_fraction"] = count/len(pool)
    return result


def labels_provisional(samples: np.ndarray | torch.Tensor, training: np.ndarray | torch.Tensor,
                        *, log_density: np.ndarray | None = None, q01: float | None = None,
                        classifier_confidence: np.ndarray | None = None) -> np.ndarray:
    """Secondary labels ONLY: d1/d2<1/3, then density<q01 OR classifier pmax<.7.

    Choose exactly one of the density and classifier rules. Exact coincident
    training atoms count as memorized under the limiting nearest-distance ratio.
    """
    generated = _vectors(samples)
    density_rule = log_density is not None and q01 is not None
    confidence_rule = classifier_confidence is not None
    if density_rule == confidence_rule:
        raise ValueError("supply exactly one secondary rule: log_density/q01 or classifier confidence")
    distances,_ = nearest_neighbours(generated,training,k=2)
    memorized = distances[:,0]/np.maximum(distances[:,1],np.finfo(float).tiny) < 1/3
    if density_rule:
        values = np.asarray(log_density,dtype=float)
        threshold = q01
    else:
        values = np.asarray(classifier_confidence,dtype=float)
        threshold = .7
        if np.any((values<0)|(values>1)):
            raise ValueError("classifier confidence must lie in [0,1]")
    if values.shape != (len(generated),) or not np.isfinite(values).all() or not np.isfinite(threshold):
        raise ValueError("secondary statistics must be finite and match the generated pool")
    labels = np.full(len(generated),"generalized",dtype="<U11")
    labels[(values<threshold)&~memorized] = "spurious"
    labels[memorized] = "memorized"
    return labels


def _first_K_crossing(K: np.ndarray, fraction: np.ndarray) -> float:
    below = np.flatnonzero(fraction < .5)
    if not len(below) or below[0]==0:
        return float("nan")
    right = int(below[0])
    left = right-1
    weight = (.5-fraction[left])/(fraction[right]-fraction[left])
    return float(np.exp(np.log(K[left])+weight*np.log(K[right]/K[left])))


def estimate_K_star(frame: pd.DataFrame, *, seed: int, n_boot: int = 1000,
                     fraction_column: str = "memorized_fraction") -> dict:
    """First strict-below-.5 transition with log-K interpolation and whole-seed bootstrap.

    Censored bootstrap crossings are retained as uncertainty, never discarded to
    manufacture a narrow confidence interval. Any censoring makes CI width infinite.
    """
    if frame.duplicated(["seed","K"]).any():
        raise ValueError("duplicate seed/K observations")
    table = frame.pivot(index="seed",columns="K",values=fraction_column).sort_index(axis=1)
    if table.isna().any().any() or n_boot<1 or (table.columns.to_numpy()<=0).any():
        raise ValueError("need a complete positive K grid for every seed and n_boot>=1")
    values,K = table.to_numpy(dtype=float),table.columns.to_numpy(dtype=float)
    if not np.isfinite(values).all() or np.any((values<0)|(values>1)):
        raise ValueError("memorized fractions must lie in [0,1]")
    estimate = _first_K_crossing(K,values.mean(axis=0))
    rng = np.random.default_rng(seed)
    bootstrap = np.array([_first_K_crossing(K,values[rng.integers(0,len(values),len(values))].mean(0))
                          for _ in range(n_boot)])
    valid = np.isfinite(bootstrap)
    if valid.all():
        ci = np.quantile(bootstrap,[.025,.975]).tolist()
        width = float(np.log10(ci[1]/ci[0]))
    else:
        ci,width = [float("nan"),float("nan")],float("inf")
    return {"seed":seed,"estimate":estimate,"ci95":ci,"ci_width_decades":width,
            "bootstrap_valid":int(valid.sum()),"n_boot":n_boot,
            "censored":not np.isfinite(estimate),
            "per_seed":{int(s):_first_K_crossing(K,v) for s,v in zip(table.index,values)}}


def stratified_train_val_split(labels: np.ndarray, seed: int,
                                validation_fraction: float = .1) -> tuple[np.ndarray,np.ndarray]:
    """Deterministic per-class split of supplied TRAINING indices; no test data accepted."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or not 0 < validation_fraction < 1:
        raise ValueError("need 1D labels and a validation fraction between zero and one")
    rng = np.random.default_rng(seed)
    train,val = [],[]
    for label in np.unique(labels):
        members = rng.permutation(np.flatnonzero(labels==label))
        n_val = max(1,int(round(validation_fraction*len(members))))
        if n_val >= len(members):
            raise ValueError("each class needs at least one training and validation observation")
        val.extend(members[:n_val])
        train.extend(members[n_val:])
    return np.asarray(train,dtype=int),np.asarray(val,dtype=int)


def collapse_time_cloning(df: pd.DataFrame | None = None, *, eps: float, K: int | None = None,
                           **clone_kwargs: object) -> dict:
    """Run clones when needed and return both unchanged operational collapse definitions."""
    if df is None:
        from diffusion_memory.cloning import speciation_curve_cloning
        df = speciation_curve_cloning(**clone_kwargs)
    nearest = t_collapse(df,method="same_nn",K=K) if K is not None else float("nan")
    return {"distance":t_collapse(df,eps),"same_nn":nearest,"clones":df}

