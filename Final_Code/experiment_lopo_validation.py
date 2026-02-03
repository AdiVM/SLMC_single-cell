#!/usr/bin/env python3
"""
SLMC + Forward–Backward Greedy (FBG) for sparse gene perturbation selection.

Core idea (Option A confounder control):
1) Define disease-vs-healthy direction in PCA space: v = mean(Z_disease) - mean(Z_healthy)
2) Estimate donor/batch subspace U in PCA space using donor centroids
3) Orthogonalize: v_perp = (I - U U^T) v
4) Define scalar target per cell: y = Z @ v_perp  (donor-orthogonal disease score)
5) Select genes S that best predict y from X[:, S] via ridge regression, using FBG.

Outputs:
- results.csv (trajectory, f(S), MSE, R2, marginal gains)
- selected_genes.txt
- config.json
- plots: objective_vs_k.png, gains_vs_k.png, y_distributions.png, donor_projection_check.png
"""

import os
import json
import time
import math
import argparse
from dataclasses import dataclass, asdict, replace
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import scanpy as sc

import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge, Lasso
import warnings
warnings.filterwarnings("ignore")


# ----------------------------
# Config
# ----------------------------

@dataclass
class SLMCConfig:
    # IO
    h5ad_path: str
    outdir: str

    # Metadata columns
    condition_col: str
    disease_values: List[str]
    healthy_values: List[str]
    donor_col: str  # donor/batch/pool column name

    # PCA / target
    n_pcs: int = 50
    # Data-driven PC selection thresholds
    donor_r2_threshold: float = 0.1   # PCs with R2(donor) > this are candidates for removal
    disease_r2_threshold: float = 0.05 # BUT only if R2(disease) < this (don't remove disease signal)

    # Gene filtering / preprocessing
    max_genes: int = 5000          # optional cap for speed (top variable genes)
    min_cells_expressing: int = 10 # filter genes expressed in < this many cells
    log1p_if_needed: bool = False  # set True if your X is raw counts (not already log/normalized)

    # FBG / objective
    k_max: int = 50
    ridge_alpha: float = 1.0
    backward_pass: bool = True
    backward_tol: float = 1e-10     # remove gene if objective does not drop more than this
    forward_min_gain: float = 0.0   # stop if best marginal gain <= this

    # Reproducibility
    seed: int = 0

    # Plotting
    dpi: int = 200


# ----------------------------
# Utilities
# ----------------------------

def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)

def now_tag() -> str:
    return time.strftime("%Y%m%d_%H%M%S")

def safe_to_dense(X) -> np.ndarray:
    return X.toarray() if hasattr(X, "toarray") else np.asarray(X)

def standardize_columns(X: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return standardized X, along with means and stds."""
    mu = X.mean(axis=0)
    Xc = X - mu
    sd = Xc.std(axis=0)
    sd = np.where(sd < eps, 1.0, sd)
    Xz = Xc / sd
    return Xz, mu, sd

def orthonormalize(A: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    Orthonormal basis for columns of A using SVD.
    Returns U with orthonormal columns (d x r).
    """
    if A.ndim == 1:
        A = A[:, None]
    # Handle degenerate input
    if A.size == 0 or np.all(np.abs(A) < eps):
        return np.zeros((A.shape[0], 0))
    U, S, _ = np.linalg.svd(A, full_matrices=False)
    r = int(np.sum(S > eps))
    return U[:, :r]

def project_orthogonal(v: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Project vector v onto orthogonal complement of span(U)."""
    if U is None or U.shape[1] == 0:
        return v
    return v - U @ (U.T @ v)

def r2_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = y_true.ravel()
    y_pred = y_pred.ravel()
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot <= 0:
        return 0.0
    return 1.0 - ss_res / ss_tot


# ----------------------------
# Core SLMC pieces
# ----------------------------

def load_and_prepare(cfg: SLMCConfig):
    """
    Load h5ad, subset to disease+healthy, filter genes, (optional) log1p,
    and return unstandardized gene matrix X (n x p), labels, donor ids, gene names.
    Standardization should be done on train set only to avoid leakage.
    """
    print(f"[load] {cfg.h5ad_path}")
    adata = sc.read_h5ad(cfg.h5ad_path)

    if cfg.condition_col not in adata.obs.columns:
        raise ValueError(f"condition_col='{cfg.condition_col}' not in adata.obs. Available: {list(adata.obs.columns)[:50]}")

    if cfg.donor_col not in adata.obs.columns:
        raise ValueError(f"donor_col='{cfg.donor_col}' not in adata.obs. Available: {list(adata.obs.columns)[:50]}")

    cond = adata.obs[cfg.condition_col].astype(str)
    donor = adata.obs[cfg.donor_col].astype(str)

    keep = cond.isin(cfg.disease_values) | cond.isin(cfg.healthy_values)
    if keep.sum() == 0:
        raise ValueError("No cells matched disease_values/healthy_values. Check your labels.")

    adata = adata[keep].copy()
    cond = adata.obs[cfg.condition_col].astype(str)
    donor = adata.obs[cfg.donor_col].astype(str)

    # Basic gene filter: expressed in at least min_cells_expressing cells
    X = safe_to_dense(adata.X).astype(np.float64)

    if cfg.log1p_if_needed:
        # If raw counts, log1p can stabilize numeric issues
        X = np.log1p(X)

    expressed = (X > 0).sum(axis=0)
    gene_keep = expressed >= cfg.min_cells_expressing
    X = X[:, gene_keep]
    gene_names = np.array(adata.var_names)[gene_keep]

    # Optional HVG cap for speed (very useful for paper+runtime)
    if cfg.max_genes is not None and X.shape[1] > cfg.max_genes:
        # Use variance on current X (already subsetted)
        variances = X.var(axis=0)
        top_idx = np.argsort(-variances)[: cfg.max_genes]
        X = X[:, top_idx]
        gene_names = gene_names[top_idx]

    print(f"[data] cells={X.shape[0]} genes={X.shape[1]}")
    print(f"[data] disease cells={int(cond.isin(cfg.disease_values).sum())} healthy cells={int(cond.isin(cfg.healthy_values).sum())}")
    print(f"[data] donors={donor.nunique()}")

    return X, cond.to_numpy(), donor.to_numpy(), gene_names


def compute_r2_categorical(x: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute R2 (fraction of variance explained) of continuous vector x by categorical labels.
    R2 = SS_between / SS_total
    """
    # Remove NaNs if any (though shouldn't be here)
    mask = ~pd.isna(labels)
    x = x[mask]
    labels = labels[mask]
    
    if len(x) == 0:
        return 0.0
        
    # Global mean
    grand_mean = x.mean()
    ss_total = np.sum((x - grand_mean) ** 2)
    
    if ss_total <= 1e-12:
        return 0.0
        
    # Group means
    df = pd.DataFrame({"x": x, "lbl": labels})
    group_means = df.groupby("lbl")["x"].mean()
    
    # SS_between = sum_g n_g * (mean_g - grand_mean)^2
    group_counts = df["lbl"].value_counts()
    ss_between = 0.0
    for lbl, count in group_counts.items():
        m_g = group_means[lbl]
        ss_between += count * (m_g - grand_mean) ** 2
        
    return ss_between / ss_total


def build_donor_orthogonal_target(
    Xz: np.ndarray,
    cond: np.ndarray,
    donor: np.ndarray,
    cfg: SLMCConfig
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, PCA]:
    """
    Returns:
      Z: PCA embedding (n x d)
      v: raw disease direction in PCA space (d,)
      v_perp: donor-orthogonal disease direction (d,)
      y: scalar target per cell y = Z @ v_perp (n,)
    """
    rng = np.random.default_rng(cfg.seed)
    n, p = Xz.shape

    d = min(cfg.n_pcs, p, n - 1)
    #pca = PCA(n_components=d, random_state=cfg.seed)
    pca = PCA(n_components=d, svd_solver="randomized", random_state=cfg.seed)
    Z = pca.fit_transform(Xz)  # (n x d)

    # Save PCA artifacts
    np.save(os.path.join(cfg.outdir, "pca_components.npy"), pca.components_)
    np.save(os.path.join(cfg.outdir, "pca_explained_variance.npy"), pca.explained_variance_ratio_)

    disease_mask = np.isin(cond, cfg.disease_values)
    healthy_mask = np.isin(cond, cfg.healthy_values)

    if disease_mask.sum() == 0 or healthy_mask.sum() == 0:
        raise ValueError("Need at least one disease and one healthy cell after filtering.")

    mu_d = Z[disease_mask].mean(axis=0)
    mu_h = Z[healthy_mask].mean(axis=0)
    v = (mu_d - mu_h)  # disease direction in PCA space

    # ---------------------------------------------------------
    # Data-driven PC selection for donor subspace
    # ---------------------------------------------------------
    # Identify PCs that are:
    # 1) Strongly associated with donor (R2 > threshold)
    # 2) Weakly associated with disease (R2 < threshold)
    
    pcs_to_remove = []
    print("[Target Construction] Scanning PCs for donor confounding...")
    
    for k in range(d):
        pc_vec = Z[:, k]
        r2_donor = compute_r2_categorical(pc_vec, donor)
        r2_disease = compute_r2_categorical(pc_vec, cond)
        
        if r2_donor > cfg.donor_r2_threshold and r2_disease < cfg.disease_r2_threshold:
            print(f"  -> Removing PC{k}: R2(donor)={r2_donor:.3f}, R2(disease)={r2_disease:.3f}")
            pcs_to_remove.append(k)
        # else:
            # print(f"     Keeping PC{k}: R2(donor)={r2_donor:.3f}, R2(disease)={r2_disease:.3f}")

    if len(pcs_to_remove) > 0:
        # Construct U from the selected PCs
        # In PCA space, the k-th PC is just the k-th standard basis vector e_k.
        # So U is just a subset of columns of the identity matrix (d x d).
        # Or more simply, we just project v onto the subspace of KEPT PCs.
        # But to keep the signature consistent (v_perp = v - U U^T v), let's build U.
        
        # U has shape (d x r), columns are e_k for k in pcs_to_remove
        U = np.zeros((d, len(pcs_to_remove)))
        for i, k in enumerate(pcs_to_remove):
            U[k, i] = 1.0
            
        # Orthogonalize v against U
        # effectively zeros out the components of v corresponding to removed PCs
        v_perp = project_orthogonal(v, U)
    else:
        print("  -> No PCs met removal criteria. Using raw v.")
        U = np.zeros((d, 0))
        v_perp = v

    # Define scalar target per cell as projection onto v_perp
    # Center to make intercept irrelevant
    y = Z @ v_perp
    y = y - y.mean()

    return Z, v, v_perp, y, pca


# ----------------------------
# Objective + Forward–Backward Greedy
# ----------------------------

def check_submodularity_triplets(
    Xz: np.ndarray,
    y: np.ndarray,
    alpha: float,
    n_trials: int = 500,
    seed: int = 0
) -> Dict[str, float]:
    """
    Check diminishing returns property on random triplets:
    f(A + {e}) - f(A) <= f(B + {e}) - f(B) where B subset A.
    
    We test: Gain(B, e) >= Gain(A, e)
    Violation if: Gain(B, e) < Gain(A, e) - epsilon
    """
    rng = np.random.default_rng(seed)
    n, p = Xz.shape
    
    violations = 0
    total_delta = 0.0
    max_delta = 0.0
    
    # Pre-compute null score
    f_empty, _, _, _, _, _ = fit_ridge_and_score(Xz, y, [], alpha)
    
    for _ in range(n_trials):
        # 1. Pick random set A (size 2 to 10)
        size_a = rng.integers(2, 11)
        # 2. Pick subset B (size 0 to size_a - 1)
        size_b = rng.integers(0, size_a)
        
        # Select indices
        indices = rng.choice(p, size=size_a + 1, replace=False)
        set_A = list(indices[:size_a])
        set_B = list(indices[:size_b]) # B is subset of A
        e = indices[size_a] # New element
        
        # Compute gains
        # f(A)
        f_A, _, _, _, _, _ = fit_ridge_and_score(Xz, y, set_A, alpha)
        # f(A + e)
        f_Ae, _, _, _, _, _ = fit_ridge_and_score(Xz, y, set_A + [e], alpha)
        gain_A = f_Ae - f_A
        
        # f(B)
        if size_b == 0:
            f_B = f_empty
        else:
            f_B, _, _, _, _, _ = fit_ridge_and_score(Xz, y, set_B, alpha)
            
        # f(B + e)
        f_Be, _, _, _, _, _ = fit_ridge_and_score(Xz, y, set_B + [e], alpha)
        gain_B = f_Be - f_B
        
        # Check diminishing returns: Gain(B) >= Gain(A)
        # Violation: Gain(B) < Gain(A)
        delta = gain_A - gain_B
        if delta > 1e-9: # tolerance for float noise
            violations += 1
            total_delta += delta
            max_delta = max(max_delta, delta)
            
    return {
        "n_trials": n_trials,
        "violations": violations,
        "violation_rate": violations / n_trials,
        "mean_violation_delta": total_delta / violations if violations > 0 else 0.0,
        "max_violation_delta": max_delta
    }


def fit_ridge_and_score(
    Xz: np.ndarray, 
    y: np.ndarray, 
    idx: List[int], 
    alpha: float,
    X_test: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None
) -> Tuple[float, float, float, np.ndarray, float, float]:
    """
    Fit ridge on selected indices and return:
      f(S) = -MSE_train
      mse_train
      r2_train
      yhat_train
      mse_test (or nan)
      r2_test (or nan)
    """
    if len(idx) == 0:
        yhat = np.zeros_like(y)
        mse = float(np.mean((y - yhat) ** 2))
        r2 = r2_score(y, yhat)
        
        mse_test, r2_test = np.nan, np.nan
        if X_test is not None and y_test is not None:
            yhat_test = np.zeros_like(y_test)
            mse_test = float(np.mean((y_test - yhat_test) ** 2))
            r2_test = r2_score(y_test, yhat_test)
            
        return -mse, mse, r2, yhat, mse_test, r2_test

    Xi = Xz[:, idx]
    model = Ridge(alpha=alpha, fit_intercept=True)
    model.fit(Xi, y)
    yhat = model.predict(Xi)
    mse = float(np.mean((y - yhat) ** 2))
    r2 = r2_score(y, yhat)
    
    mse_test, r2_test = np.nan, np.nan
    if X_test is not None and y_test is not None:
        Xi_test = X_test[:, idx]
        yhat_test = model.predict(Xi_test)
        mse_test = float(np.mean((y_test - yhat_test) ** 2))
        r2_test = r2_score(y_test, yhat_test)

    return -mse, mse, r2, yhat, mse_test, r2_test


def forward_backward_greedy(
    Xz: np.ndarray,
    y: np.ndarray,
    gene_names: np.ndarray,
    cfg: SLMCConfig,
    X_test: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None
) -> Dict[str, object]:
    """
    Forward–Backward Greedy selection to maximize f(S) = -MSE.
    Fully instrumented: records objective trajectory + marginal gains.
    """
    n, p = Xz.shape
    remaining = set(range(p))
    selected: List[int] = []

    traj_rows = []

    # baseline
    f_curr, mse_curr, r2_curr, _, mse_test_curr, r2_test_curr = fit_ridge_and_score(
        Xz, y, selected, cfg.ridge_alpha, X_test, y_test
    )

    print(f"[FBG] start: f={f_curr:.6f} mse={mse_curr:.6f} r2={r2_curr:.6f}")

    for step in range(1, cfg.k_max + 1):
        best_g = None
        best_f = -np.inf
        best_mse = None
        best_r2 = None

        # Forward: try adding each remaining gene (O(p*k))
        # For paper runs with p~5000 and k<=50 this is OK but not instant.
        for g in remaining:
            f_g, mse_g, r2_g, _, mse_test_g, r2_test_g = fit_ridge_and_score(
                Xz, y, selected + [g], cfg.ridge_alpha, X_test, y_test
            )
            if f_g > best_f:
                best_f = f_g
                best_mse = mse_g
                best_r2 = r2_g
                best_mse_test = mse_test_g
                best_r2_test = r2_test_g
                best_g = g

        gain = best_f - f_curr
        # print(f"[FBG] forward step {step}: best_gain={gain:.6e}")

        if best_g is None or gain <= cfg.forward_min_gain:
            print("[FBG] stopping: no positive gain found.")
            break

        # commit forward add
        selected.append(best_g)
        remaining.remove(best_g)
        f_curr, mse_curr, r2_curr = best_f, best_mse, best_r2
        mse_test_curr, r2_test_curr = best_mse_test, best_r2_test

        # Backward: remove redundant genes if enabled
        removed_any = False
        removed_genes = []

        if cfg.backward_pass and len(selected) >= 2:
            improved = True
            while improved:
                improved = False
                # Try removing each gene; remove if objective doesn't drop (or improves)
                best_remove = None
                best_remove_f = f_curr
                best_remove_mse = mse_curr
                best_remove_r2 = r2_curr

                for j in range(len(selected)):
                    cand = selected[:j] + selected[j+1:]
                    f_c, mse_c, r2_c, _, mse_test_c, r2_test_c = fit_ridge_and_score(
                        Xz, y, cand, cfg.ridge_alpha, X_test, y_test
                    )
                    # Remove if f doesn't decrease beyond tolerance (i.e., redundant)
                    if f_c >= best_remove_f - cfg.backward_tol and f_c >= best_remove_f:
                        best_remove = selected[j]
                        best_remove_f = f_c
                        best_remove_mse = mse_c
                        best_remove_r2 = r2_c
                        best_remove_mse_test = mse_test_c
                        best_remove_r2_test = r2_test_c

                if best_remove is not None and best_remove_f >= f_curr - cfg.backward_tol:
                    # perform removal
                    selected.remove(best_remove)
                    remaining.add(best_remove)
                    f_curr, mse_curr, r2_curr = best_remove_f, best_remove_mse, best_remove_r2
                    mse_test_curr, r2_test_curr = best_remove_mse_test, best_remove_r2_test
                    removed_any = True
                    removed_genes.append(best_remove)
                    improved = True

        selected_gene_names = [gene_names[i] for i in selected]

        traj_rows.append({
            "step": step,
            "k": len(selected),
            "f_neg_mse": f_curr,
            "mse": mse_test_curr,
            "r2": r2_test_curr,
            "forward_added_gene": gene_names[best_g] if best_g is not None else "",
            "forward_gain": gain,
            "backward_removed_any": removed_any,
            "backward_removed_genes": ";".join([gene_names[i] for i in removed_genes]) if removed_any else "",
            "selected_genes": ";".join(selected_gene_names),
        })

    return {
        "selected_indices": selected,
        "selected_genes": [gene_names[i] for i in selected],
        "trajectory": pd.DataFrame(traj_rows),
    }


def one_swap_local_search(
    Xz: np.ndarray,
    y: np.ndarray,
    init_idx: List[int],
    alpha: float,
    max_passes: int = 5,
    tol: float = 1e-12,
) -> Tuple[List[int], pd.DataFrame]:
    """
    Improve a size-k set via 1-swap hillclimbing:
      try replacing one selected gene with one unselected gene if it improves f(S)=-MSE.

    Returns improved indices and a small trajectory log.
    """
    selected = list(init_idx)
    n, p = Xz.shape
    k = len(selected)
    selected_set = set(selected)
    remaining = [j for j in range(p) if j not in selected_set]

    traj = []
    f_curr, mse_curr, r2_curr, _, _, _ = fit_ridge_and_score(Xz, y, selected, alpha)

    for pass_id in range(max_passes):
        improved = False
        best_move = None
        best_f = f_curr
        best_mse = mse_curr
        best_r2 = r2_curr

        # try all swaps (O(k*(p-k))) – with p=5000 and k<=50, this is okay for paper runs
        for out_pos in range(k):
            out_gene = selected[out_pos]
            base = selected[:out_pos] + selected[out_pos+1:]

            for in_gene in remaining:
                cand = base + [in_gene]
                f_c, mse_c, r2_c, _, _, _ = fit_ridge_and_score(Xz, y, cand, alpha)
                if f_c > best_f + tol:
                    best_f, best_mse, best_r2 = f_c, mse_c, r2_c
                    best_move = (out_gene, in_gene)

        if best_move is None:
            break

        out_gene, in_gene = best_move
        # apply best swap
        selected.remove(out_gene)
        selected.append(in_gene)
        selected_set.remove(out_gene)
        selected_set.add(in_gene)
        remaining.remove(in_gene)
        remaining.append(out_gene)

        f_curr, mse_curr, r2_curr = best_f, best_mse, best_r2
        improved = True

        traj.append({
            "pass": pass_id,
            "k": k,
            "f_neg_mse": f_curr,
            "mse": mse_curr,
            "r2": r2_curr,
            "swap_out": out_gene,
            "swap_in": in_gene,
        })

        if not improved:
            break

    return selected, pd.DataFrame(traj)


def beam_search(
    Xz: np.ndarray,
    y: np.ndarray,
    gene_names: np.ndarray,
    cfg: SLMCConfig,
    beam_width: int = 10,
    pool_size: int = 200,
    X_test: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None
) -> Dict[str, object]:
    """
    Beam search selection (Baseline).
    Maintains top B sets. Expands using top M correlated genes.
    """
    n, p = Xz.shape
    
    # 1. Define candidate pool (top M correlated with y)
    # correlation propto dot product since Xz standardized, y centered
    print(f"[Beam] Computing correlations for candidate pool (M={pool_size})...")
    corrs = np.abs(Xz.T @ y)
    pool_idx = np.argsort(-corrs)[:pool_size]
    
    # Beam: list of (f_score, [indices], mse_train, r2_train, mse_test, r2_test)
    # Start with empty
    f_empty, mse_empty, r2_empty, _, mse_test_empty, r2_test_empty = fit_ridge_and_score(
        Xz, y, [], cfg.ridge_alpha, X_test, y_test
    )
    beam = [(f_empty, [], mse_empty, r2_empty, mse_test_empty, r2_test_empty)] 
    
    traj_rows = []
    
    print(f"[Beam] Start B={beam_width} Pool={pool_size}")
    
    for step in range(1, cfg.k_max + 1):
        candidates = []
        
        # Expand each hypothesis in beam
        for f_curr, idx_curr, _, _, _, _ in beam:
            idx_set = set(idx_curr)
            # Try adding each gene from pool
            for g in pool_idx:
                if g not in idx_set:
                    new_idx = idx_curr + [g]
                    # Score
                    f_new, mse_new, r2_new, _, mse_test_new, r2_test_new = fit_ridge_and_score(
                        Xz, y, new_idx, cfg.ridge_alpha, X_test, y_test
                    )
                    candidates.append((f_new, new_idx, mse_new, r2_new, mse_test_new, r2_test_new))
        
        if not candidates:
            break
            
        # Sort and keep top B
        # sort by f_new descending
        candidates.sort(key=lambda x: x[0], reverse=True)
        beam = candidates[:beam_width]
        
        # Best of this step is the top of the beam
        best_f, best_idx, best_mse, best_r2, best_mse_test, best_r2_test = beam[0]
        
        selected_gene_names = [gene_names[i] for i in best_idx]
        
        traj_rows.append({
            "step": step,
            "k": len(best_idx),
            "f_neg_mse": best_f,
            "mse_train": best_mse,
            "r2_train": best_r2,
            "mse_test": best_mse_test,
            "r2_test": best_r2_test,
            "mse": best_mse_test, # Plotting uses 'mse'
            "r2": best_r2_test,   # Plotting uses 'r2'
            "selected_genes": ";".join(selected_gene_names),
        })
        
        # print(f"[Beam] step {step} best f={best_f:.6f}")

    # Final best set
    best_f, best_idx, _, _, _, _ = beam[0]
    
    return {
        "selected_indices": best_idx,
        "selected_genes": [gene_names[i] for i in best_idx],
        "trajectory": pd.DataFrame(traj_rows),
    }


def run_lasso_sweep(
    Xz: np.ndarray,
    y: np.ndarray,
    gene_names: np.ndarray,
    cfg: SLMCConfig,
    X_test: Optional[np.ndarray] = None,
    y_test: Optional[np.ndarray] = None
) -> Dict[str, object]:
    """
    Run LASSO over a range of alphas to generate models with varying sparsity.
    """
    print("Running LASSO sweep...")
    # Heuristic for alpha range: max correlation to 1e-4 * max correlation
    # or just a standard logspace.
    # Let's try a broad range.
    n_alphas = 50
    # Max alpha that zeros everything is approx max(|X.T @ y|) / n
    alpha_max = np.max(np.abs(Xz.T @ y)) / Xz.shape[0]
    alphas = np.logspace(np.log10(alpha_max), np.log10(alpha_max * 1e-4), n_alphas)

    results = []
    
    for alpha in alphas:
        model = Lasso(alpha=alpha, fit_intercept=True, max_iter=2000)
        model.fit(Xz, y)
        
        coef = model.coef_
        selected_mask = np.abs(coef) > 1e-10
        k = int(selected_mask.sum())
        
        yhat = model.predict(Xz)
        mse = float(np.mean((y - yhat) ** 2))
        r2 = r2_score(y, yhat)
        
        mse_test, r2_test = np.nan, np.nan
        if X_test is not None and y_test is not None:
            yhat_test = model.predict(X_test)
            mse_test = float(np.mean((y_test - yhat_test) ** 2))
            r2_test = r2_score(y_test, yhat_test)
        
        selected_genes = gene_names[selected_mask]
        
        results.append({
            "alpha": alpha,
            "k": k,
            "mse_train": mse,
            "r2_train": r2,
            "mse_test": mse_test,
            "r2_test": r2_test,
            "mse": mse_test, # Plotting uses 'mse'
            "r2": r2_test,   # Plotting uses 'r2'
            "selected_genes": ";".join(selected_genes)
        })
        
    # Post-hoc evaluation at specific k values (10, 25, 50, 100)
    # This is just logging/checking, not changing the sweep itself
    target_ks = [10, 25, 50, 100]
    df_res = pd.DataFrame(results)
    print("\n[Lasso Post-Hoc Check]")
    
    def lasso_at_k(df, k):
        eligible = df[df["k"] <= k]
        if len(eligible) == 0:
            return None
        return eligible.sort_values("mse").iloc[0]

    for k_target in target_ks:
        row = lasso_at_k(df_res, k_target)
        if row is not None:
            print(f"  Target k={k_target}: Best k={row['k']}, MSE={row['mse']:.6f}")
        else:
            print(f"  Target k={k_target}: No model with k <= {k_target}")
        
    return {
        "trajectory": pd.DataFrame(results)
    }


def run_benchmark(Xz, y, gene_names, cfg, X_test=None, y_test=None):
    results = {}
    
    # 1. OUR METHOD: FBG
    print("Running SLMC-FBG...")
    res_fbg = forward_backward_greedy(Xz, y, gene_names, cfg, X_test, y_test)
    res_fbg["trajectory"]["method"] = "FBG"
    results["FBG"] = res_fbg
    
    # 2. BASELINE: Standard Greedy (Forward Only)
    # print("Running Standard Greedy (OMP)...")
    # cfg_greedy = replace(cfg, backward_pass=False)
    # res_greedy = forward_backward_greedy(Xz, y, gene_names, cfg_greedy, X_test, y_test)
    # res_greedy["trajectory"]["method"] = "Greedy"
    # results["Greedy"] = res_greedy

    # 3. BASELINE: Beam Search
    print("Running Beam Search...")
    res_beam = beam_search(Xz, y, gene_names, cfg, beam_width=10, pool_size=200, X_test=X_test, y_test=y_test)
    res_beam["trajectory"]["method"] = "Beam"
    results["Beam"] = res_beam

    # 4. BASELINE: LASSO
    res_lasso = run_lasso_sweep(Xz, y, gene_names, cfg, X_test, y_test)
    res_lasso["trajectory"]["method"] = "Lasso"
    results["Lasso"] = res_lasso
    
    return results


# ----------------------------
# Plotting / Saving
# ----------------------------

def save_plots(outdir: str, cfg: SLMCConfig, cond: np.ndarray, donor: np.ndarray,
               y: np.ndarray, Z: np.ndarray, v: np.ndarray, v_perp: np.ndarray,
               all_traj: pd.DataFrame):
    ensure_dir(outdir)

    # 1) Objective vs k (Comparison)
    if len(all_traj) > 0:
        plt.figure(figsize=(8, 6))
        
        for method, grp in all_traj.groupby("method"):
            # For Lasso, we might have multiple points with same k, take best (min MSE)
            if method == "Lasso":
                grp = grp.sort_values("mse").groupby("k", as_index=False).first()
            
            grp = grp.sort_values("k")
            plt.plot(grp["k"], grp["mse"], marker="o", label=method, alpha=0.7)

        plt.xlabel("k (selected genes)")
        plt.ylabel("MSE (lower is better)")
        plt.title("Benchmark: MSE vs k")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "benchmark_mse_vs_k.png"), dpi=cfg.dpi)
        plt.close()

    # 2) Target score distributions by condition
    plt.figure(figsize=(6, 4))
    disease_mask = np.isin(cond, cfg.disease_values)
    healthy_mask = np.isin(cond, cfg.healthy_values)
    plt.hist(y[healthy_mask], bins=50, alpha=0.6, label="healthy", density=True)
    plt.hist(y[disease_mask], bins=50, alpha=0.6, label="disease", density=True)
    plt.legend()
    plt.title("Donor-orthogonal disease score y = Z v_perp")
    plt.xlabel("y")
    plt.ylabel("density")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "y_distributions.png"), dpi=cfg.dpi)
    plt.close()

    # 3) Donor projection check: correlation of y with donor-PC score before/after
    # (simple sanity check that y is less aligned with donor subspace than raw v projection)
    y_raw = (Z @ v) - (Z @ v).mean()
    y_perp = y

    # Build donor PCs from donor centroids (same as in target function) for visualization
    donors = pd.Series(donor).astype(str)
    donor_levels = donors.unique()
    C = []
    for lvl in donor_levels:
        idx = (donors.values == lvl)
        if idx.sum() < 2:
            continue
        C.append(Z[idx].mean(axis=0))
    C = np.asarray(C)
    if C.shape[0] >= 2:
        Cc = C - C.mean(axis=0, keepdims=True)
        # Just use a small rank for visualization check
        r = min(5, Z.shape[1], Cc.shape[0] - 1)
        donor_pca = PCA(n_components=r, random_state=cfg.seed)
        donor_pca.fit(Cc)
        # Use first donor PC direction in PCA space
        u1 = donor_pca.components_[0]
        donor_score = (Z @ u1) - (Z @ u1).mean()

        corr_raw = np.corrcoef(y_raw, donor_score)[0, 1]
        corr_perp = np.corrcoef(y_perp, donor_score)[0, 1]

        plt.figure(figsize=(6, 4))
        plt.bar(["raw disease dir", "orthogonalized"], [abs(corr_raw), abs(corr_perp)])
        plt.ylabel("|corr(y, donor-PC1 score)|")
        plt.title("Donor-axis alignment check (lower is better)")
        plt.tight_layout()
        plt.savefig(os.path.join(outdir, "donor_projection_check.png"), dpi=cfg.dpi)
        plt.close()


def run_one_dataset(cfg: SLMCConfig) -> pd.DataFrame:
    ensure_dir(cfg.outdir)

    # Save config snapshot for reproducibility
    cfg_path = os.path.join(cfg.outdir, "config.json")
    with open(cfg_path, "w") as f:
        json.dump(asdict(cfg), f, indent=2)

    X_raw, cond, donor, gene_names = load_and_prepare(cfg)
    
    # ---------------------------------------------------------
    # Donor Split (70% Train, 30% Test)
    # ---------------------------------------------------------
    unique_donors = np.unique(donor)
    rng = np.random.default_rng(cfg.seed)
    rng.shuffle(unique_donors)
    
    n_donors = len(unique_donors)
    n_train = int(0.7 * n_donors)
    train_donors = set(unique_donors[:n_train])
    test_donors = set(unique_donors[n_train:])
    
    print(f"[Split] Donors: {n_donors} -> Train: {len(train_donors)}, Test: {len(test_donors)}")
    print(f"[Split] Test Donors: {test_donors}")
    
    train_mask = np.isin(donor, list(train_donors))
    test_mask = np.isin(donor, list(test_donors))
    
    X_train_raw = X_raw[train_mask]
    X_test_raw = X_raw[test_mask]
    
    # TRAIN-ONLY standardization (no leakage)
    X_train, mu, sd = standardize_columns(X_train_raw)
    X_test = (X_test_raw - mu) / sd
    
    cond_train = cond[train_mask]
    donor_train = donor[train_mask]
    
    cond_test = cond[test_mask]
    donor_test = donor[test_mask]
    
    print(f"[Split] Cells: Train={X_train.shape[0]}, Test={X_test.shape[0]}")

    # Build target on TRAIN only
    Z_train, v, v_perp, y_train, pca = build_donor_orthogonal_target(X_train, cond_train, donor_train, cfg)
    
    # Transform TEST using TRAIN parameters
    if X_test.shape[0] > 0:
        Z_test = pca.transform(X_test)
        y_test = (Z_test @ v_perp)
        y_test = y_test - y_train.mean()
        
        # Usually we center y per dataset or use train mean. 
        # Since y is a constructed score, centering it within the test set 
        # ensures we are predicting relative variation, consistent with R2 definition.
        # However, for strict OOD, we might want to use train mean.
        # But y is "Z @ v_perp", which is centered by construction if Z is centered.
        # PCA centers X. pca.transform centers X_test using train mean.
        # So Z_test is centered relative to train mean.
        # y_test = Z_test @ v_perp.
    else:
        X_test = None
        y_test = None
        
    # ---------------------------------------------------------
    # Submodularity Diagnostic (Train only)
    # ---------------------------------------------------------
    print("[Diagnostic] Running submodularity check (Train)...")
    submod_stats = check_submodularity_triplets(X_train, y_train, cfg.ridge_alpha, n_trials=500, seed=cfg.seed)
    print(f"  -> Violation rate: {submod_stats['violation_rate']:.4f} (Max delta: {submod_stats['max_violation_delta']:.6e})")
    
    submod_path = os.path.join(cfg.outdir, "submodularity_check.json")
    with open(submod_path, "w") as f:
        json.dump(submod_stats, f, indent=2)

    # Run Benchmark (FBG + Greedy + Lasso)
    bench_results = run_benchmark(X_train, y_train, gene_names, cfg, X_test, y_test)
    
    # Combine trajectories
    all_traj = pd.concat([res["trajectory"] for res in bench_results.values()], ignore_index=True)

    # Save outputs
    traj_path = os.path.join(cfg.outdir, "benchmark_results.csv")
    all_traj.to_csv(traj_path, index=False)

    # Save selected genes for FBG (primary method)
    genes_path = os.path.join(cfg.outdir, "selected_genes_fbg.txt")
    with open(genes_path, "w") as f:
        for g in bench_results["FBG"]["selected_genes"]:
            f.write(str(g) + "\n")

    # Save per-cell scores for downstream analysis
    cell_scores = pd.DataFrame({
        "cell_index": np.arange(len(y_train)),
        "condition": cond_train,
        "donor": donor_train,
        "y_score": y_train,
        "y_raw": (Z_train @ v) - (Z_train @ v).mean(),
    })
    cell_scores.to_csv(os.path.join(cfg.outdir, "cell_scores.csv"), index=False)

    # Plots (Train only for distributions, but trajectory has test metrics)
    save_plots(cfg.outdir, cfg, cond_train, donor_train, y_train, Z_train, v, v_perp, all_traj)

    print(f"[done] saved to: {cfg.outdir}")
    return all_traj


# ----------------------------
# Dataset-agnostic wrapper
# ----------------------------

def run_from_registry(dataset_key: str, registry: Dict[str, Dict[str, object]], base_outdir: str, seed: int):
    if dataset_key not in registry:
        raise ValueError(f"dataset_key='{dataset_key}' not in registry keys: {list(registry.keys())}")

    spec = registry[dataset_key]
    # outdir = os.path.join(base_outdir, dataset_key, f"seed_{seed}", now_tag())
    outdir = os.path.join(base_outdir, dataset_key, f"seed_{seed}")

    cfg = SLMCConfig(
        h5ad_path=spec["h5ad_path"],
        outdir=outdir,
        condition_col=spec["condition_col"],
        disease_values=spec["disease_values"],
        healthy_values=spec["healthy_values"],
        donor_col=spec["donor_col"],

        # You can override defaults per dataset if needed:
        n_pcs=spec.get("n_pcs", 50),
        donor_r2_threshold=spec.get("donor_r2_threshold", 0.1),
        disease_r2_threshold=spec.get("disease_r2_threshold", 0.05),
        max_genes=spec.get("max_genes", 5000),
        min_cells_expressing=spec.get("min_cells_expressing", 10),
        log1p_if_needed=spec.get("log1p_if_needed", False),

        k_max=spec.get("k_max", 50),
        ridge_alpha=spec.get("ridge_alpha", 1.0),
        backward_pass=spec.get("backward_pass", True),
        backward_tol=spec.get("backward_tol", 1e-10),
        forward_min_gain=spec.get("forward_min_gain", 0.0),

        seed=seed,
        dpi=spec.get("dpi", 200),
    )

    run_one_dataset(cfg)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="GSE138852", help="Key in DATASET_REGISTRY")
    # parser.add_argument("--seed", type=int, default=0) # Removed single seed arg
    parser.add_argument("--base_outdir", type=str, default="/Users/adithyamadduri/Desktop/Projects/ICML/Results/SLMC_FBG/LOPO")
    args = parser.parse_args()

    # EDIT THIS REGISTRY AS YOU ADD DATASETS
    DATASET_REGISTRY = {
        "GSE314072": {
            "h5ad_path": "/Users/adithyamadduri/Desktop/Projects/ICML/Data/new_data/"
                         "GSE314072_RCC_Total_adata_multiplex_harmony_noDBL_nomacs_contams_deidentified.h5ad",

            # IMPORTANT: set these correctly for this dataset
            # If you’re not sure, open adata.obs columns and inspect unique values.
            "condition_col": "disease",       # <-- CHANGE ME
            "disease_values": ["RCC"],      # <-- CHANGE ME
            "healthy_values": ["Healthy"],      # <-- CHANGE ME
            "donor_col": "patient",               # <-- CHANGE ME (donor/batch/pool)

            # Suggested defaults for paper runs:
            "max_genes": 5000,
            "n_pcs": 50,
            # "n_pcs": 50, # Removed duplicate
            "donor_r2_threshold": 0.1,
            "disease_r2_threshold": 0.05,
            # "k_max": 50, # Removed fixed k_max
            "ridge_alpha": 1.0,
            "backward_pass": True,
        },
        "GSE138852": {
            "h5ad_path": "/Users/adithyamadduri/Desktop/Projects/ICML/Data/GSE138852_preprocessed_with_treatment_poolid.h5ad",

            # condition labels
            "condition_col": "oupSample.batchCond",
            "disease_values": ["AD"],
            "healthy_values": ["ct"],

            # donor / batch
            "donor_col": "pool_id",

            # keep everything else identical to main experiment
            "max_genes": 5000,
            "n_pcs": 50,
            "donor_r2_threshold": 0.1,
            "disease_r2_threshold": 0.05,
            "ridge_alpha": 1.0,
            "backward_pass": True,
        },

        # Add more datasets here later, same schema.
        # "GSE138852": {...}
    }

    # SWEEP PARAMETERS
    K_VALUES = [10, 25, 50, 100]
    SEEDS = [0]
    # 1, 2, 3, 4
    # removed seed 0 becuase it was already run

    if args.dataset not in DATASET_REGISTRY:
        raise ValueError(f"dataset_key='{args.dataset}' not in registry keys: {list(DATASET_REGISTRY.keys())}")

    spec = DATASET_REGISTRY[args.dataset]
    
    # Run Sweeps
    for seed in SEEDS:
        for k in K_VALUES:
            print(f"\n=== Running Seed={seed}, k={k} ===")
            
            # Construct output directory: base/dataset/seed_X/k_Y
            outdir = os.path.join(args.base_outdir, args.dataset, f"seed_{seed}", f"k_{k}")
            
            # Create config for this run
            cfg = SLMCConfig(
                h5ad_path=spec["h5ad_path"],
                outdir=outdir,
                condition_col=spec["condition_col"],
                disease_values=spec["disease_values"],
                healthy_values=spec["healthy_values"],
                donor_col=spec["donor_col"],

                # Overrides
                n_pcs=spec.get("n_pcs", 50),
                donor_r2_threshold=spec.get("donor_r2_threshold", 0.1),
                disease_r2_threshold=spec.get("disease_r2_threshold", 0.05),
                max_genes=spec.get("max_genes", 5000),
                min_cells_expressing=spec.get("min_cells_expressing", 10),
                log1p_if_needed=spec.get("log1p_if_needed", False),

                k_max=k, # Set k_max from sweep
                ridge_alpha=spec.get("ridge_alpha", 1.0),
                backward_pass=spec.get("backward_pass", True),
                backward_tol=spec.get("backward_tol", 1e-10),
                forward_min_gain=spec.get("forward_min_gain", 0.0),

                seed=seed,
                dpi=spec.get("dpi", 200),
            )

            run_one_dataset(cfg)


if __name__ == "__main__":
    main()