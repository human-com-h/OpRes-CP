"""Revision v5 Task 2 & Task 3:
Upgraded 3-Mode Rigid-Body-Motion Vector SA-AMG-V2, Operator/Cantilever/Mesh-Convergence Ablations,
and 5-Seed Zero-Retraining 2D Plane-Strain Elasticity Evaluation (Fixing Fine-Mesh von Mises Stress).

Red line strictly enforced:
  - ZERO neural-network retraining: reads frozen VectorDeepONet checkpoints & cached datasets
    from results/phase3_revision_v4/cache/elasticity/seed_{s}/ (asserts existence).
  - Never modifies results/phase2_kaggle_private/ or configs/phase3.json.
  - Formal seeds locked to [42, 137, 314, 271, 811].

Outputs written to:
  - results/phase3_revision_v5/task2_elasticity_v5.json
  - results/phase3_revision_v5/elasticity_example_s42_v5.npz
"""

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter, perf_counter_ns

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib.tri as mtri
from numba import njit
import numpy as np
from scipy.linalg import eigh as dense_eigh
from scipy.spatial import cKDTree, Delaunay
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
import torch

from darcy_day15 import value_at_coverage
from darcy_phase0_eval import quantile
from phase3_common import finite_json
from phase3_summarize import SEEDS, stat
from rev2_task1_fidelity import compute_scale_metrics, compute_signed_recovery
import rev4_task1_elasticity_fem as r4


OUT = Path("results/phase3_revision_v5")
V4_CACHE = Path("results/phase3_revision_v4/cache/elasticity")
ELAST_CFG = dict(r4.ELAST_CFG)


def _seed_stats(values):
    _, avg, sd, lo, hi = stat(values)
    return {
        "mean": float(avg),
        "sd": float(sd),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "per_seed": {str(s): float(v) for s, v in zip(SEEDS, values)},
    }


def paired_bootstrap_ci(vals_a, vals_b, mode="ratio", n_boot=2000, seed=5501):
    """Paired bootstrap keeping the 5 seeds fixed, resampling test instances within each seed.
    vals_a, vals_b: lists of 1D arrays (length 5, one per seed).
    mode='ratio': mean_seeds(mean(a)/mean(b)); mode='diff': mean_seeds(mean(a)-mean(b)).
    """
    rng = np.random.default_rng(seed)
    n_seeds = len(vals_a)
    n_cases = len(vals_a[0])
    # Vectorized bootstrap across all n_boot at once per seed
    boots = np.zeros(n_boot, dtype=np.float64)
    for s_idx in range(n_seeds):
        a = np.asarray(vals_a[s_idx], dtype=np.float64)
        b = np.asarray(vals_b[s_idx], dtype=np.float64)
        idx = rng.integers(0, len(a), size=(n_boot, len(a)))
        ma = a[idx].mean(axis=1)
        mb = b[idx].mean(axis=1)
        if mode == "ratio":
            boots += ma / np.maximum(mb, 1e-30)
        elif mode == "diff":
            boots += (ma - mb)
        else:
            raise ValueError(mode)
    boots /= float(n_seeds)
    point = float(np.mean([
        (np.mean(vals_a[s]) / max(np.mean(vals_b[s]), 1e-30)) if mode == "ratio" else (np.mean(vals_a[s]) - np.mean(vals_b[s]))
        for s in range(n_seeds)
    ]))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return {"mean": point, "boot_ci95_low": float(lo), "boot_ci95_high": float(hi)}


# ---------------------------------------------------------------------------
# 1. Upgraded 3-Mode RBM Vector SA-AMG-V2 (b in {2, 3} Nodal/Aggregate Blocks)
# ---------------------------------------------------------------------------

def build_rbm_nullspace(pts_free):
    """Exact 3-mode 2D rigid-body near-nullspace B_0 in R^{2*n_free x 3}:
      col 0: (1, 0), col 1: (0, 1), col 2: (-(y-ybar)/L, (x-xbar)/L).
    """
    n_fn = len(pts_free)
    x = pts_free[:, 0]
    y = pts_free[:, 1]
    xb = float(x.mean())
    yb = float(y.mean())
    L = max(float(np.std(x)), float(np.std(y)), 1e-12)
    B0 = np.zeros((2 * n_fn, 3), dtype=np.float64)
    B0[0::2, 0] = 1.0
    B0[1::2, 1] = 1.0
    B0[0::2, 2] = -(y - yb) / L
    B0[1::2, 2] = (x - xb) / L
    return B0


@njit(cache=True)
def _block_greedy_agg_v2(n_blk, indptr, indices, strength, theta, min_size):
    """Two-pass greedy aggregation guaranteeing |A_a| >= min_size on connected graphs."""
    agg = np.full(n_blk, -1, dtype=np.int32)
    cur_agg = 0
    # Pass 1: seed aggregates that have at least one unaggregated strong neighbor
    for i in range(n_blk):
        if agg[i] != -1:
            continue
        has_nb = False
        for k in range(indptr[i], indptr[i + 1]):
            j = indices[k]
            if j != i and agg[j] == -1 and strength[k] >= theta:
                has_nb = True
                break
        if has_nb:
            agg[i] = cur_agg
            for k in range(indptr[i], indptr[i + 1]):
                j = indices[k]
                if j != i and agg[j] == -1 and strength[k] >= theta:
                    agg[j] = cur_agg
            cur_agg += 1

    # Pass 2: merge any remaining isolated blocks into strongest already-aggregated neighbor
    for i in range(n_blk):
        if agg[i] != -1:
            continue
        best_a = -1
        best_s = -1.0
        for k in range(indptr[i], indptr[i + 1]):
            j = indices[k]
            if j != i and agg[j] != -1:
                if strength[k] > best_s:
                    best_s = strength[k]
                    best_a = agg[j]
        if best_a != -1:
            agg[i] = best_a
        else:
            agg[i] = cur_agg
            cur_agg += 1

    # Safety check: if min_size == 2 and any singleton still exists, sweep neighbors to merge
    if min_size >= 2 and cur_agg > 1:
        counts = np.zeros(cur_agg, dtype=np.int32)
        for i in range(n_blk):
            counts[agg[i]] += 1
        for i in range(n_blk):
            if counts[agg[i]] == 1:
                best_a = -1
                best_s = -1.0
                for k in range(indptr[i], indptr[i + 1]):
                    j = indices[k]
                    if j != i and agg[j] != agg[i]:
                        if strength[k] > best_s:
                            best_s = strength[k]
                            best_a = agg[j]
                if best_a != -1:
                    old_a = agg[i]
                    counts[old_a] -= 1
                    agg[i] = best_a
                    counts[best_a] += 1

    # Re-number aggregates densely to 0..n_final-1
    remap = np.full(cur_agg, -1, dtype=np.int32)
    next_id = 0
    for i in range(n_blk):
        a = agg[i]
        if remap[a] == -1:
            remap[a] = next_id
            next_id += 1
        agg[i] = remap[a]
    return agg, next_id


@njit(cache=True)
def _extract_bxb_diag_inv(n_blk, b, indptr, indices, data):
    """Extract exact b x b (b in {2, 3}) diagonal blocks and their analytical inverses."""
    d_inv = np.zeros((n_blk, b, b), dtype=np.float64)
    for i in range(n_blk):
        r_start = b * i
        if b == 2:
            a00 = 0.0; a01 = 0.0; a10 = 0.0; a11 = 0.0
            for k in range(indptr[r_start], indptr[r_start + 1]):
                c = indices[k]
                if c == r_start:
                    a00 = data[k]
                elif c == r_start + 1:
                    a01 = data[k]
            for k in range(indptr[r_start + 1], indptr[r_start + 2]):
                c = indices[k]
                if c == r_start:
                    a10 = data[k]
                elif c == r_start + 1:
                    a11 = data[k]
            det = a00 * a11 - a01 * a10
            if abs(det) <= 1e-30:
                det = 1e-30 if det >= 0.0 else -1e-30
            inv_d = 1.0 / det
            d_inv[i, 0, 0] = a11 * inv_d
            d_inv[i, 0, 1] = -a01 * inv_d
            d_inv[i, 1, 0] = -a10 * inv_d
            d_inv[i, 1, 1] = a00 * inv_d
        else:
            # 3x3 analytical cofactor inverse
            m = np.zeros((3, 3), dtype=np.float64)
            for p in range(3):
                r = r_start + p
                for k in range(indptr[r], indptr[r + 1]):
                    c = indices[k] - r_start
                    if 0 <= c < 3:
                        m[p, c] = data[k]
            c00 = m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1]
            c01 = -(m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0])
            c02 = m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]
            det = m[0, 0] * c00 + m[0, 1] * c01 + m[0, 2] * c02
            if abs(det) <= 1e-35:
                # Tiny Tikhonov fallback if rank-deficient boundary block
                m[0, 0] += 1e-12; m[1, 1] += 1e-12; m[2, 2] += 1e-12
                c00 = m[1, 1] * m[2, 2] - m[1, 2] * m[2, 1]
                c01 = -(m[1, 0] * m[2, 2] - m[1, 2] * m[2, 0])
                c02 = m[1, 0] * m[2, 1] - m[1, 1] * m[2, 0]
                det = m[0, 0] * c00 + m[0, 1] * c01 + m[0, 2] * c02
            inv_d = 1.0 / det
            d_inv[i, 0, 0] = c00 * inv_d
            d_inv[i, 1, 0] = c01 * inv_d
            d_inv[i, 2, 0] = c02 * inv_d
            d_inv[i, 0, 1] = -(m[0, 1] * m[2, 2] - m[0, 2] * m[2, 1]) * inv_d
            d_inv[i, 1, 1] = (m[0, 0] * m[2, 2] - m[0, 2] * m[2, 0]) * inv_d
            d_inv[i, 2, 1] = -(m[0, 0] * m[2, 1] - m[0, 1] * m[2, 0]) * inv_d
            d_inv[i, 0, 2] = (m[0, 1] * m[1, 2] - m[0, 2] * m[1, 1]) * inv_d
            d_inv[i, 1, 2] = -(m[0, 0] * m[1, 2] - m[0, 2] * m[1, 0]) * inv_d
            d_inv[i, 2, 2] = (m[0, 0] * m[1, 1] - m[0, 1] * m[1, 0]) * inv_d
    return d_inv


@njit(cache=True)
def _block_gs_sweep_b(n_blk, b, indptr, indices, data, d_inv, x, rhs, forward):
    """Symmetric forward/backward b x b (b in {2, 3}) nodal/aggregate block Gauss-Seidel sweep."""
    for idx in range(n_blk):
        i = idx if forward else (n_blk - 1 - idx)
        r0 = b * i
        r1 = r0 + b
        if b == 2:
            v0 = rhs[r0]
            v1 = rhs[r0 + 1]
            for k in range(indptr[r0], indptr[r0 + 1]):
                c = indices[k]
                if c < r0 or c >= r1:
                    v0 -= data[k] * x[c]
            for k in range(indptr[r0 + 1], indptr[r0 + 2]):
                c = indices[k]
                if c < r0 or c >= r1:
                    v1 -= data[k] * x[c]
            x[r0] = d_inv[i, 0, 0] * v0 + d_inv[i, 0, 1] * v1
            x[r0 + 1] = d_inv[i, 1, 0] * v0 + d_inv[i, 1, 1] * v1
        else:
            v0 = rhs[r0]
            v1 = rhs[r0 + 1]
            v2 = rhs[r0 + 2]
            for k in range(indptr[r0], indptr[r0 + 1]):
                c = indices[k]
                if c < r0 or c >= r1:
                    v0 -= data[k] * x[c]
            for k in range(indptr[r0 + 1], indptr[r0 + 2]):
                c = indices[k]
                if c < r0 or c >= r1:
                    v1 -= data[k] * x[c]
            for k in range(indptr[r0 + 2], indptr[r0 + 3]):
                c = indices[k]
                if c < r0 or c >= r1:
                    v2 -= data[k] * x[c]
            x[r0] = d_inv[i, 0, 0] * v0 + d_inv[i, 0, 1] * v1 + d_inv[i, 0, 2] * v2
            x[r0 + 1] = d_inv[i, 1, 0] * v0 + d_inv[i, 1, 1] * v1 + d_inv[i, 1, 2] * v2
            x[r0 + 2] = d_inv[i, 2, 0] * v0 + d_inv[i, 2, 1] * v1 + d_inv[i, 2, 2] * v2


def _block_strength_graph(K_csr, b):
    """Normalized block Frobenius connection strength s_ij = ||K_ij||_F / sqrt(||K_ii||_F ||K_jj||_F)."""
    n_blk = K_csr.shape[0] // b
    K_coo = K_csr.tocoo()
    bi = K_coo.row // b
    bj = K_coo.col // b
    pair = bi.astype(np.int64) * n_blk + bj.astype(np.int64)
    u_pair, inv = np.unique(pair, return_inverse=True)
    frob = np.sqrt(np.bincount(inv, weights=K_coo.data * K_coo.data, minlength=len(u_pair)))
    u_bi = (u_pair // n_blk).astype(np.int32)
    u_bj = (u_pair % n_blk).astype(np.int32)
    diag_f = np.zeros(n_blk, dtype=np.float64)
    dmask = u_bi == u_bj
    diag_f[u_bi[dmask]] = np.maximum(frob[dmask], 1e-30)
    s_val = frob / np.sqrt(diag_f[u_bi] * diag_f[u_bj])
    G = csr_matrix((s_val, (u_bi, u_bj)), shape=(n_blk, n_blk))
    G.sort_indices()
    return G


def _build_tentative_qr_p(agg, n_blk, b, n_agg, B_cur):
    """Vanek-Mandel-Brezina (1996) local reduced QR tentative prolongator P0 and next nullspace B_{l+1}."""
    k_null = B_cur.shape[1]  # 3
    order = np.argsort(agg, kind="mergesort")
    counts = np.bincount(agg, minlength=n_agg)
    starts = np.empty(n_agg + 1, dtype=np.int32)
    starts[0] = 0
    np.cumsum(counts, out=starts[1:])

    n_rows = n_blk * b
    n_cols = n_agg * k_null
    B_next = np.zeros((n_cols, k_null), dtype=np.float64)

    # Preallocate exact COO entries for P0 (at most n_rows * k_null entries)
    p_rows = np.empty(n_rows * k_null, dtype=np.int32)
    p_cols = np.empty(n_rows * k_null, dtype=np.int32)
    p_vals = np.empty(n_rows * k_null, dtype=np.float64)
    ptr = 0

    for a in range(n_agg):
        blks = order[starts[a]:starts[a + 1]]
        nb = len(blks)
        if b == 2:
            dofs = np.empty(2 * nb, dtype=np.int32)
            dofs[0::2] = 2 * blks
            dofs[1::2] = 2 * blks + 1
        else:
            dofs = np.empty(3 * nb, dtype=np.int32)
            dofs[0::3] = 3 * blks
            dofs[1::3] = 3 * blks + 1
            dofs[2::3] = 3 * blks + 2

        M_a = B_cur[dofs, :]  # (b*nb, 3)
        if M_a.shape[0] >= k_null:
            Q_a, R_a = np.linalg.qr(M_a, mode="reduced")
        else:
            # Pad columns only if disconnected tiny component
            Q_a, R_a = np.linalg.qr(M_a, mode="complete")
            Q_full = np.zeros((M_a.shape[0], k_null), dtype=np.float64)
            Q_full[:, :M_a.shape[0]] = Q_a
            R_full = np.zeros((k_null, k_null), dtype=np.float64)
            R_full[:M_a.shape[0], :] = R_a
            Q_a, R_a = Q_full, R_full

        c0 = a * k_null
        B_next[c0:c0 + k_null, :] = R_a
        nr = len(dofs)
        cnt = nr * k_null
        p_rows[ptr:ptr + cnt] = np.repeat(dofs, k_null)
        p_cols[ptr:ptr + cnt] = np.tile(np.arange(c0, c0 + k_null, dtype=np.int32), nr)
        p_vals[ptr:ptr + cnt] = Q_a.ravel()
        ptr += cnt

    P0 = csr_matrix((p_vals[:ptr], (p_rows[:ptr], p_cols[:ptr])), shape=(n_rows, n_cols))
    P0.sort_indices()
    return P0, B_next


def _estimate_block_jacobi_rho_b(K_csr, d_inv, b, iters=12):
    """Estimate spectral radius of D_blk^{-1} K via power iteration for block size b."""
    n = K_csr.shape[0]
    rng = np.random.default_rng(12345)
    v = rng.normal(size=n)
    v /= max(float(np.linalg.norm(v)), 1e-30)
    lam = 1.8
    for _ in range(iters):
        kv = K_csr @ v
        w = np.einsum("nij,nj->ni", d_inv, kv.reshape(-1, b)).reshape(-1)
        nw = float(np.linalg.norm(w))
        if nw <= 1e-30:
            break
        lam = nw
        v = w / nw
    return max(lam, 1.0)


def build_vector_sa_amg_3rbm(K_csc, B0, min_blks=60, theta=0.08):
    """Build 3-mode RBM Smoothed-Aggregation Galerkin AMG hierarchy (b_0=2 -> b_l=3)."""
    levels = []
    K_cur = K_csc.tocsr()
    K_cur.sort_indices()
    B_cur = np.asarray(B0, dtype=np.float64)
    b = 2  # level 0 has 2 DOFs per node; coarse levels have 3 DOFs per aggregate

    while (K_cur.shape[0] // b) > min_blks and len(levels) < 8:
        n_blk = K_cur.shape[0] // b
        d_inv = _extract_bxb_diag_inv(n_blk, b, K_cur.indptr, K_cur.indices, K_cur.data)
        G = _block_strength_graph(K_cur, b)
        min_sz = 2 if b == 2 else 1
        agg, n_agg = _block_greedy_agg_v2(n_blk, G.indptr, G.indices, G.data, theta, min_sz)
        if n_agg >= int(0.85 * n_blk) or n_agg < 4:
            break

        P0, B_next = _build_tentative_qr_p(agg, n_blk, b, n_agg, B_cur)
        rho = _estimate_block_jacobi_rho_b(K_cur, d_inv, b, iters=12) * 1.05
        omega = (4.0 / 3.0) / rho

        # Build sparse b x b block-diagonal D_blk^{-1}
        idx_n = np.arange(n_blk, dtype=np.int32)
        rr = np.repeat(np.arange(n_blk * b, dtype=np.int32), b)
        cc = np.tile(np.arange(b, dtype=np.int32), n_blk * b) + np.repeat(b * idx_n, b * b)
        Dinv_sp = csr_matrix((d_inv.ravel(), (rr, cc)), shape=K_cur.shape)

        KP0 = K_cur @ P0
        P = (P0 - omega * (Dinv_sp @ KP0)).tocsr()
        P.sort_indices()
        PT = P.T.tocsr()
        PT.sort_indices()

        levels.append({
            "b": b,
            "K": K_cur,
            "indptr": K_cur.indptr,
            "indices": K_cur.indices,
            "data": K_cur.data,
            "n_blk": n_blk,
            "d_inv": d_inv,
            "P": P,
            "PT": PT,
        })
        K_next = (PT @ (K_cur @ P)).tocsr()
        K_cur = (0.5 * (K_next + K_next.T)).tocsr()
        K_cur.sort_indices()
        B_cur = B_next
        b = 3

    levels.append({
        "b": b,
        "K_csc": K_cur.tocsc(),
        "K": K_cur,
        "n_blk": K_cur.shape[0] // b,
    })
    return levels


def vector_amg_vcycle_b(levels, b_rhs, idx=0, nu=2):
    """Strictly symmetric b-DOF block SA-AMG V-cycle."""
    lvl = levels[idx]
    if idx == len(levels) - 1:
        return spsolve(lvl["K_csc"], b_rhs)
    x = np.zeros_like(b_rhs)
    n_blk = lvl["n_blk"]
    b_sz = lvl["b"]
    indptr, indices, data, d_inv = lvl["indptr"], lvl["indices"], lvl["data"], lvl["d_inv"]
    for _ in range(nu):
        _block_gs_sweep_b(n_blk, b_sz, indptr, indices, data, d_inv, x, b_rhs, True)
    r = b_rhs - lvl["K"] @ x
    r_c = lvl["PT"] @ r
    e_c = vector_amg_vcycle_b(levels, r_c, idx=idx + 1, nu=nu)
    x = x + lvl["P"] @ e_c
    for _ in range(nu):
        _block_gs_sweep_b(n_blk, b_sz, indptr, indices, data, d_inv, x, b_rhs, False)
    return x


def lift_vector_amg_v2_3rbm(levels, r_free, cycles=2, nu=2):
    """2 V-cycles of symmetric 3-RBM Vector SA-AMG (linear, SPD)."""
    x = np.zeros_like(r_free)
    K0 = levels[0]["K"]
    for _ in range(cycles):
        res = r_free - K0 @ x
        x = x + vector_amg_vcycle_b(levels, res, idx=0, nu=nu)
    return x


def amg_complexity_3rbm(levels):
    dof0 = levels[0]["K"].shape[0]
    nnz0 = levels[0]["K"].nnz
    tot_dofs = sum(l["K"].shape[0] for l in levels)
    tot_nnz = sum(l["K"].nnz for l in levels)
    return float(tot_dofs / dof0), float(tot_nnz / nnz0)


def lanczos_mk_spectrum(K_csc, apply_m, seed=1234, steps=55):
    """Compute extremal eigenvalues and condition number kappa(M K) via K-inner-product Lanczos
    with full reorthogonalization (exact since M K is K-self-adjoint for SPD M and K).
    """
    n = K_csc.shape[0]
    m = min(steps, n - 1)
    rng = np.random.default_rng(seed)
    v = rng.normal(size=n)
    kv = K_csc @ v
    v /= math.sqrt(max(float(np.dot(v, kv)), 1e-30))

    Q = np.zeros((m + 1, n), dtype=np.float64)
    KQ = np.zeros((m + 1, n), dtype=np.float64)
    Q[0] = v
    KQ[0] = K_csc @ v
    alphas = np.zeros(m, dtype=np.float64)
    betas = np.zeros(max(m - 1, 0), dtype=np.float64)

    eff = m
    for j in range(m):
        w = apply_m(KQ[j])
        if j > 0:
            w = w - betas[j - 1] * Q[j - 1]
        aj = float(np.dot(w, KQ[j]))
        alphas[j] = aj
        w = w - aj * Q[j]
        # Full K-reorthogonalization against previous Krylov basis
        if j >= 0:
            coeffs = KQ[:j + 1] @ w
            w = w - coeffs @ Q[:j + 1]
        kw = K_csc @ w
        bn = math.sqrt(max(float(np.dot(w, kw)), 0.0))
        if bn <= 1e-13:
            eff = j + 1
            break
        if j < m - 1:
            betas[j] = bn
            Q[j + 1] = w / bn
            KQ[j + 1] = kw / bn

    T = np.diag(alphas[:eff])
    if eff > 1:
        off = betas[:eff - 1]
        T = T + np.diag(off, 1) + np.diag(off, -1)
    eigs = np.linalg.eigvalsh(T)
    lmin = float(max(eigs[0], 1e-12))
    lmax = float(eigs[-1])
    return lmin, lmax, float(lmax / lmin)


# ---------------------------------------------------------------------------
# 2. Unstructured Local-h Adaptive Envelope, NL-Diff Stress & Nodal ZZ Recovery
# ---------------------------------------------------------------------------

def build_local_h_envelope_matrix(coords, weights, h_vec, c_h, cutoff_mult=3.5):
    """Sparse row-normalized mass-weighted adaptive Gaussian envelope W_loc where ell_i = c_h * h_i."""
    n = len(coords)
    ell = np.maximum(c_h * np.asarray(h_vec, dtype=np.float64), 1e-8)
    tree = cKDTree(coords)
    radii = cutoff_mult * ell
    nbrs = tree.query_ball_point(coords, radii)

    counts = np.fromiter((len(nb) for nb in nbrs), dtype=np.int32, count=n)
    total = int(counts.sum())
    rows = np.repeat(np.arange(n, dtype=np.int32), counts)
    cols = np.concatenate([np.asarray(nb, dtype=np.int32) for nb in nbrs])

    d2 = np.sum((coords[rows] - coords[cols]) ** 2, axis=1)
    # Use symmetric or target-centered? Row-normalized Gaussian centered at i: sigma_i = ell[i]
    sig_r = ell[rows]
    raw = weights[cols] * np.exp(-0.5 * d2 / (sig_r * sig_r))
    W = csr_matrix((raw, (rows, cols)), shape=(n, n))
    row_sums = np.maximum(np.asarray(W.sum(axis=1)).ravel(), 1e-30)
    W = csr_matrix((W.data / row_sums[rows], W.indices, W.indptr), shape=(n, n))
    W.sort_indices()
    return W


def compute_nl_diff_vm_tri(mesh, sig_hat_tri, Z_disp, mu_tri, lam_tri, nu_p):
    """Singularity-free nonlinear lifted von Mises increment:
      Z_{h, vM}^{NL}(T) = sigma_vM(sigma_hat_T) - sigma_vM(sigma_hat_T - sigma(Z_h)_T).
    Exact when Z_h = e_h!
    """
    sxx, syy, txy = sig_hat_tri[:, 0], sig_hat_tri[:, 1], sig_hat_tri[:, 2]
    szz = nu_p * (sxx + syy)
    vm_hat = np.sqrt(np.maximum(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * txy * txy, 0.0))

    sig_z, _ = r4.compute_element_stress_and_vm(mesh, Z_disp, mu_tri, lam_tri, nu_p)
    d_sig = sig_hat_tri - sig_z
    dxx, dyy, dxy = d_sig[:, 0], d_sig[:, 1], d_sig[:, 2]
    dzz = nu_p * (dxx + dyy)
    vm_corr = np.sqrt(np.maximum(0.5 * ((dxx - dyy) ** 2 + (dyy - dzz) ** 2 + (dzz - dxx) ** 2) + 3.0 * dxy * dxy, 0.0))
    return vm_hat - vm_corr


def recover_nodal_stress_and_vm(v2t_norm, sig_tri, nu_p):
    """ZZ-style area-weighted continuous nodal stress tensor sigma^* and von Mises scalar."""
    sig_n = v2t_norm @ sig_tri  # (n_pts, 3)
    sxx, syy, txy = sig_n[:, 0], sig_n[:, 1], sig_n[:, 2]
    szz = nu_p * (sxx + syy)
    vm = np.sqrt(np.maximum(0.5 * ((sxx - syy) ** 2 + (syy - szz) ** 2 + (szz - sxx) ** 2) + 3.0 * txy * txy, 0.0))
    return sig_n, vm


def compute_nodal_vm_proxies(v2t_norm, mesh, sig_hat_tri, Z_disp, mu_tri, lam_tri, nu_p):
    """Compute continuous nodal stress Gateaux linear & NL-Diff proxies from Z_disp."""
    sig_hat_n, vm_hat_n = recover_nodal_stress_and_vm(v2t_norm, sig_hat_tri, nu_p)
    sig_z_tri, _ = r4.compute_element_stress_and_vm(mesh, Z_disp, mu_tri, lam_tri, nu_p)
    sig_z_n = v2t_norm @ sig_z_tri

    # Linearized Gateaux at nodal recovered stress
    sxx, syy, txy = sig_hat_n[:, 0], sig_hat_n[:, 1], sig_hat_n[:, 2]
    szz = nu_p * (sxx + syy)
    ds_xx = 0.5 * ((2.0 * sxx - syy - szz) + nu_p * (2.0 * szz - sxx - syy))
    ds_yy = 0.5 * ((2.0 * syy - sxx - szz) + nu_p * (2.0 * szz - sxx - syy))
    ds_xy = 3.0 * txy
    num = ds_xx * sig_z_n[:, 0] + ds_yy * sig_z_n[:, 1] + ds_xy * sig_z_n[:, 2]
    z_lin_n = np.where(vm_hat_n > 1e-12, num / np.maximum(vm_hat_n, 1e-12), 0.0)

    # Nonlinear lifted nodal increment
    d_sig = sig_hat_n - sig_z_n
    dxx, dyy, dxy = d_sig[:, 0], d_sig[:, 1], d_sig[:, 2]
    dzz = nu_p * (dxx + dyy)
    vm_corr_n = np.sqrt(np.maximum(0.5 * ((dxx - dyy) ** 2 + (dyy - dzz) ** 2 + (dzz - dxx) ** 2) + 3.0 * dxy * dxy, 0.0))
    z_nl_n = vm_hat_n - vm_corr_n
    return vm_hat_n, z_lin_n, z_nl_n


# ---------------------------------------------------------------------------
# 3. Slender 4:1 Cantilever Beam Mesh & Partial Clamp Generator
# ---------------------------------------------------------------------------

def build_cantilever_mesh(lx=4.0, ly=1.0, hx=0.055, hy=0.050, smooth_iters=18):
    """Build unstructured triangular P1 mesh on slender [0,4]x[0,1] cantilever beam
    with partial center Dirichlet clamp at x=0, y in [0.25, 0.75] (bending + rotation dominated).
    """
    nx_b = int(round(lx / hx))
    ny_b = int(round(ly / hy))
    xb = np.linspace(0.0, lx, nx_b + 1)[:-1]
    yb = np.linspace(0.0, ly, ny_b + 1)[:-1]
    b_bot = np.column_stack((xb, np.zeros_like(xb)))
    b_right = np.column_stack((np.full_like(yb, lx), yb))
    b_top = np.column_stack((lx - xb, np.full_like(xb, ly)))
    b_left = np.column_stack((np.zeros_like(yb), ly - yb))
    outer_pts = np.vstack((b_bot, b_right, b_top, b_left))
    n_bnd = len(outer_pts)

    dy = hy * math.sqrt(3.0) * 0.5
    ys = np.arange(0.6 * dy, ly - 0.5 * dy, dy)
    cand = []
    for r_i, y in enumerate(ys):
        x0 = 0.6 * hx + (0.5 * hx if (r_i & 1) else 0.0)
        xs = np.arange(x0, lx - 0.5 * hx, hx)
        if len(xs):
            cand.append(np.column_stack((xs, np.full_like(xs, y))))
    pts = np.vstack((outer_pts, np.vstack(cand))).astype(np.float64)
    tris = Delaunay(pts).simplices.copy()
    area, _ = r4._tri_angles_and_areas(pts, tris)
    flip = area < 0.0
    if np.any(flip):
        tris[flip, 1], tris[flip, 2] = tris[flip, 2], tris[flip, 1]

    n_pts = len(pts)
    for it in range(smooth_iters):
        areas, _ = r4._tri_angles_and_areas(pts, tris)
        cent = pts[tris].mean(axis=1)
        w = np.maximum(areas, 1e-14)
        wx = np.zeros(n_pts); wy = np.zeros(n_pts); wt = np.zeros(n_pts)
        for k in range(3):
            np.add.at(wx, tris[:, k], w * cent[:, 0])
            np.add.at(wy, tris[:, k], w * cent[:, 1])
            np.add.at(wt, tris[:, k], w)
        interior = np.arange(n_bnd, n_pts)
        idx = interior[wt[interior] > 1e-15]
        pts[idx, 0] = 0.35 * pts[idx, 0] + 0.65 * (wx[idx] / wt[idx])
        pts[idx, 1] = 0.35 * pts[idx, 1] + 0.65 * (wy[idx] / wt[idx])
        if (it + 1) % 4 == 0 or it == smooth_iters - 1:
            tris = Delaunay(pts).simplices.copy()
            area, _ = r4._tri_angles_and_areas(pts, tris)
            flip = area < 0.0
            if np.any(flip):
                tris[flip, 1], tris[flip, 2] = tris[flip, 2], tris[flip, 1]

    # Build mesh manually since Dirichlet condition is partial edge (x=0, y in [0.25, 0.75])
    areas, angles_deg = r4._tri_angles_and_areas(pts, tris)
    assert np.all(areas > 0.0), "Negative area in cantilever mesh"
    assert float(angles_deg.min()) > 25.0, f"Cantilever min angle {angles_deg.min():.2f} <= 25 deg"
    e01 = np.sort(tris[:, [0, 1]], axis=1)
    e12 = np.sort(tris[:, [1, 2]], axis=1)
    e20 = np.sort(tris[:, [2, 0]], axis=1)
    all_edges = np.vstack((e01, e12, e20))
    edge_keys = all_edges[:, 0].astype(np.int64) * n_pts + all_edges[:, 1].astype(np.int64)
    uniq_keys, counts = np.unique(edge_keys, return_counts=True)
    assert np.all((counts == 1) | (counts == 2)), "Non-manifold edge in cantilever"
    chi = n_pts - len(uniq_keys) + len(tris)
    assert chi == 1, f"Euler characteristic mismatch for rectangle: {chi}"

    # Precompute standard P1 structure then override partial Dirichlet clamp
    mesh = r4.precompute_p1_mesh(pts, tris, verify=False)
    is_dir = (np.abs(pts[:, 0]) < 1e-7) & (pts[:, 1] >= 0.25 - 1e-7) & (pts[:, 1] <= 0.75 + 1e-7)
    free_nodes = np.flatnonzero(~is_dir).astype(np.int32)
    free_dofs = np.empty(2 * len(free_nodes), dtype=np.int32)
    free_dofs[0::2] = 2 * free_nodes
    free_dofs[1::2] = 2 * free_nodes + 1
    n_fd = len(free_dofs)

    ii = np.repeat(mesh["tri_dofs"], 6, axis=1).ravel()
    jj = np.tile(mesh["tri_dofs"], (1, 6)).ravel()
    dof_to_free = np.full(2 * n_pts, -1, dtype=np.int32)
    dof_to_free[free_dofs] = np.arange(n_fd, dtype=np.int32)
    fi, fj = dof_to_free[ii], dof_to_free[jj]
    f_mask = (fi >= 0) & (fj >= 0)
    pair_keys = fi[f_mask].astype(np.int64) * n_fd + fj[f_mask].astype(np.int64)
    uniq_pairs, inv_pair = np.unique(pair_keys, return_inverse=True)
    u_rows = (uniq_pairs // n_fd).astype(np.int32)
    u_cols = (uniq_pairs % n_fd).astype(np.int32)
    csc_ord = np.lexsort((u_rows, u_cols))
    csc_rows = u_rows[csc_ord]
    csc_cols = u_cols[csc_ord]
    csc_indptr = np.searchsorted(csc_cols, np.arange(n_fd + 1), side="left").astype(np.int32)
    rev_ord = np.empty_like(csc_ord)
    rev_ord[csc_ord] = np.arange(len(csc_ord))
    gather_pos = rev_ord[inv_pair].astype(np.int32)

    mesh.update({
        "is_dirichlet_node": is_dir,
        "free_nodes": free_nodes,
        "free_dofs": free_dofs,
        "n_free_nodes": len(free_nodes),
        "n_free_dofs": n_fd,
        "f_mask": f_mask,
        "gather_pos": gather_pos,
        "csc_rows": csc_rows,
        "csc_indptr": csc_indptr,
    })
    return mesh


# ---------------------------------------------------------------------------
# 4. Mandatory Unit Tests (3-RBM Symmetry, Galerkin, Lanczos, Contraction, NL-Diff)
# ---------------------------------------------------------------------------

def unit_test_rev5(mesh_c):
    print("[Rev5 Unit Check] Running 3-RBM SA-AMG-V2, Galerkin, Lanczos, nu_P=0.43 contraction, and NL-Diff parity...", flush=True)
    rng = np.random.default_rng(2026)

    # 1) Small perforated plate mesh: symmetry, Galerkin identity, Lanczos vs dense eigh
    mesh_sm = r4.build_perforated_plate_mesh(0.039, 0.080, n_edge=13, n_hole=32, smooth_iters=15, verify=True)
    w, _, nu_p, _, _ = r4.draw_elasticity_case(rng, [0.55, 0.85], [0.40, 0.43], ELAST_CFG)
    _, mu_s, lam_s = r4.case_lame_on_mesh(mesh_sm, w, nu_p, ELAST_CFG)
    K_sm = r4.assemble_stiffness_csc(mesh_sm, mu_s, lam_s)
    B0_sm = build_rbm_nullspace(mesh_sm["pts"][mesh_sm["free_nodes"]])
    lv_sm = build_vector_sa_amg_3rbm(K_sm, B0_sm)

    # Check Galerkin identity on all coarse levels
    max_gal_err = 0.0
    for idx_l in range(len(lv_sm) - 1):
        lv = lv_sm[idx_l]
        Kn = lv["PT"] @ lv["K"] @ lv["P"]
        Kn_next = lv_sm[idx_l + 1]["K"]
        den = max(float(np.linalg.norm(Kn_next.data)), 1e-30)
        ge = float(np.linalg.norm((Kn - Kn_next).data) / den)
        max_gal_err = max(max_gal_err, ge)
    assert max_gal_err < 1e-12, f"Galerkin identity error: {max_gal_err:.3e}"

    # Check 3-RBM SA-AMG-V2 symmetry
    x = rng.normal(size=K_sm.shape[0])
    y = rng.normal(size=K_sm.shape[0])
    bx = lift_vector_amg_v2_3rbm(lv_sm, x, cycles=2, nu=2)
    by = lift_vector_amg_v2_3rbm(lv_sm, y, cycles=2, nu=2)
    sym_err = abs(float(np.dot(x, by)) - float(np.dot(y, bx))) / max(abs(float(np.dot(x, by))), 1e-12)
    assert sym_err < 1e-11, f"3-RBM SA-AMG-V2 symmetry error too high: {sym_err:.3e}"

    # Verify Lanczos spectrum against dense generalized eigenvalue decomposition
    n_sm = K_sm.shape[0]
    M_mat = np.zeros((n_sm, n_sm), dtype=np.float64)
    K_dense = K_sm.toarray()
    for j in range(n_sm):
        ej = np.zeros(n_sm, dtype=np.float64)
        ej[j] = 1.0
        M_mat[:, j] = vector_amg_vcycle_b(lv_sm, ej, idx=0, nu=2)
    M_mat = 0.5 * (M_mat + M_mat.T)
    # Exact eigenvalues of M K: M v = lam K^{-1} v -> eigh(K M K, K)
    evals = dense_eigh(K_dense @ M_mat @ K_dense, K_dense, eigvals_only=True)
    ex_lmin, ex_lmax = float(evals[0]), float(evals[-1])
    ex_kap = ex_lmax / ex_lmin
    lan_lmin, lan_lmax, lan_kap = lanczos_mk_spectrum(K_sm, lambda r: vector_amg_vcycle_b(lv_sm, r, idx=0, nu=2), steps=80)
    kap_err = abs(lan_kap - ex_kap) / max(ex_kap, 1e-12)
    assert kap_err < 1e-5, f"Lanczos kappa mismatch: {lan_kap:.6f} vs exact {ex_kap:.6f} (err={kap_err:.2e})"

    # 2) Severe OOD nu_P = 0.43 global energy contraction on T_c: assert < 0.25
    _, mu_c, lam_c = r4.case_lame_on_mesh(mesh_c, w, 0.43, ELAST_CFG)
    K_c = r4.assemble_stiffness_csc(mesh_c, mu_c, lam_c)
    B0_c = build_rbm_nullspace(mesh_c["pts"][mesh_c["free_nodes"]])
    lv_c = build_vector_sa_amg_3rbm(K_c, B0_c)
    en_3rbm = r4.power_iter_energy_vector(K_c, lambda r: lift_vector_amg_v2_3rbm(lv_c, r, cycles=2, nu=2), rng.normal(size=K_c.shape[0]))
    assert en_3rbm < 0.25, f"3-RBM SA-AMG-V2 contraction at nu=0.43 failed <0.25 target: {en_3rbm:.4f}"
    _, _, kap_c = lanczos_mk_spectrum(K_c, lambda r: vector_amg_vcycle_b(lv_c, r, idx=0, nu=2), steps=60)

    # Compare 2-mode SA-AMG on identical severe matrix
    lv_2m = r4.build_vector_sa_amg(K_c)
    en_2m = r4.power_iter_energy_vector(K_c, lambda r: r4.lift_vector_amg_v2(lv_2m, r, cycles=2, nu=2), rng.normal(size=K_c.shape[0]))
    cg3, co3 = amg_complexity_3rbm(lv_c)

    # 3) Exact NL-Diff stress parity test + FD stress interval
    U_true = rng.normal(scale=0.1, size=(mesh_c["n_pts"], 2))
    U_hat = U_true + rng.normal(scale=0.03, size=(mesh_c["n_pts"], 2))
    e_u = U_hat - U_true
    sig_hat, vm_hat = r4.compute_element_stress_and_vm(mesh_c, U_hat, mu_c, lam_c, 0.43)
    _, vm_true = r4.compute_element_stress_and_vm(mesh_c, U_true, mu_c, lam_c, 0.43)
    z_nl = compute_nl_diff_vm_tri(mesh_c, sig_hat, e_u, mu_c, lam_c, 0.43)
    nl_exact_err = float(np.max(np.abs(z_nl - (vm_hat - vm_true))))
    assert nl_exact_err < 1e-12, f"NL-Diff exactness failed: {nl_exact_err:.3e}"
    vm_min, vm_max = float(vm_hat.min()), float(vm_hat.max())

    print(f"  [PASS] sym_err={sym_err:.2e}, gal_err={max_gal_err:.2e}, lanczos_kap_err={kap_err:.2e} (kap={ex_kap:.3f}), "
          f"T_c nu=0.43 ||I-BK||_K: 3-RBM={en_3rbm:.4f} (<0.25!) vs 2-mode={en_2m:.4f}, kappa_3RBM={kap_c:.2f}, "
          f"CG={cg3:.3f}, CO={co3:.3f} | NL-Diff exact err={nl_exact_err:.2e}, vM range=[{vm_min:.3f}, {vm_max:.3f}]", flush=True)
    return {
        "sym_err": sym_err,
        "galerkin_err": max_gal_err,
        "lanczos_kappa_rel_err": kap_err,
        "tc_nu043_energy_norm_3rbm": en_3rbm,
        "tc_nu043_energy_norm_2mode": en_2m,
        "tc_nu043_kappa_3rbm": kap_c,
        "cg_3rbm": cg3,
        "co_3rbm": co3,
        "nl_diff_exact_err": nl_exact_err,
        "vm_test_range": [vm_min, vm_max],
    }


# ---------------------------------------------------------------------------
# 5. Task 2A/2B/2C Operator Ablations: 2-Mode vs 3-Mode, Cantilever, Convergence
# ---------------------------------------------------------------------------

def run_2mode_vs_3mode_and_cantilever(mesh_c):
    print("[Rev5 Task 2] Running 2-mode vs 3-mode RBM ablations (M1-M5, nu_P sweep, & 4:1 Cantilever)...", flush=True)
    specs = (
        ("M1", 0.025, 0.055, 18, 50),
        ("M2", 0.0165, 0.037, 28, 76),
        ("M3", 0.0095, 0.022, 46, 132),
        ("M4", 0.0055, 0.013, 78, 228),
        ("M5", 0.0036, 0.0086, 116, 350),
    )
    meshes_m = {}
    m_rows = []
    for name, hh, ho, ne, nh in specs:
        mesh = r4.build_perforated_plate_mesh(hh, ho, ne, nh, smooth_iters=20, verify=True)
        meshes_m[name] = mesh
        B0 = build_rbm_nullspace(mesh["pts"][mesh["free_nodes"]])

        # Warmup numba
        rng_w = np.random.default_rng(7071)
        w0, _, nu0, txc0, tyc0 = r4.draw_elasticity_case(rng_w, ELAST_CFG["sigma_log_e_id"], ELAST_CFG["nu_id"], ELAST_CFG)
        _, mu0, lam0 = r4.case_lame_on_mesh(mesh, w0, nu0, ELAST_CFG)
        K0 = r4.assemble_stiffness_csc(mesh, mu0, lam0)
        F0 = r4.assemble_rhs_right_traction(mesh, txc0, tyc0)[mesh["free_dofs"]]
        _ = r4.lift_vector_amg_v2(r4.build_vector_sa_amg(K0), F0, cycles=2, nu=2)
        _ = lift_vector_amg_v2_3rbm(build_vector_sa_amg_3rbm(K0, B0), F0, cycles=2, nu=2)
        _ = spsolve(K0, F0)

        t2_s, t2_v, t2_t, cg2, co2, en2, kap2 = [], [], [], [], [], [], []
        t3_s, t3_v, t3_t, cg3, co3, en3, kap3 = [], [], [], [], [], [], []
        tsp = []

        for idx, seed in enumerate(SEEDS):
            rng = np.random.default_rng(np.random.SeedSequence([seed, 9650, idx]))
            w, _, nu_p, tx_c, ty_c = r4.draw_elasticity_case(rng, [0.40, 0.55], [0.25, 0.34], ELAST_CFG)
            _, mu_t, lam_t = r4.case_lame_on_mesh(mesh, w, nu_p, ELAST_CFG)
            K = r4.assemble_stiffness_csc(mesh, mu_t, lam_t)
            F_f = r4.assemble_rhs_right_traction(mesh, tx_c, ty_c)[mesh["free_dofs"]]
            init = rng.normal(size=K.shape[0])

            # 2-mode
            t0 = perf_counter_ns()
            lv2 = r4.build_vector_sa_amg(K)
            ts2 = (perf_counter_ns() - t0) / 1e6
            t0 = perf_counter_ns()
            _ = r4.lift_vector_amg_v2(lv2, F_f, cycles=2, nu=2)
            tv2 = (perf_counter_ns() - t0) / 1e6
            c_g2, c_o2 = r4.amg_complexity_vector(lv2)
            t2_s.append(ts2); t2_v.append(tv2); t2_t.append(ts2 + tv2); cg2.append(c_g2); co2.append(c_o2)

            # 3-mode RBM
            t0 = perf_counter_ns()
            lv3 = build_vector_sa_amg_3rbm(K, B0)
            ts3 = (perf_counter_ns() - t0) / 1e6
            t0 = perf_counter_ns()
            _ = lift_vector_amg_v2_3rbm(lv3, F_f, cycles=2, nu=2)
            tv3 = (perf_counter_ns() - t0) / 1e6
            c_g3, c_o3 = amg_complexity_3rbm(lv3)
            t3_s.append(ts3); t3_v.append(tv3); t3_t.append(ts3 + tv3); cg3.append(c_g3); co3.append(c_o3)

            t0 = perf_counter_ns()
            _ = spsolve(K, F_f)
            tsp.append((perf_counter_ns() - t0) / 1e6)

            # Energy norm & kappa (first 2 seeds or all 5 on M1-M4, seed42+137 on M5)
            en2.append(r4.power_iter_energy_vector(K, lambda r: r4.lift_vector_amg_v2(lv2, r, cycles=2, nu=2), init))
            en3.append(r4.power_iter_energy_vector(K, lambda r: lift_vector_amg_v2_3rbm(lv3, r, cycles=2, nu=2), init))
            _, _, k2 = lanczos_mk_spectrum(K, lambda r: r4.vector_amg_vcycle(lv2, r, idx=0, nu=2), steps=50)
            _, _, k3 = lanczos_mk_spectrum(K, lambda r: vector_amg_vcycle_b(lv3, r, idx=0, nu=2), steps=50)
            kap2.append(k2); kap3.append(k3)

        row = {
            "label": name,
            "n_pts": mesh["n_pts"],
            "n_tri": mesh["n_tri"],
            "free_dofs": mesh["n_free_dofs"],
            "min_angle_deg": mesh["min_angle_deg"],
            "spsolve_p50_ms": float(np.median(tsp)),
            "mode2": {
                "CG": float(np.mean(cg2)), "CO": float(np.mean(co2)),
                "setup_p50_ms": float(np.median(t2_s)), "solve_p50_ms": float(np.median(t2_v)), "total_p50_ms": float(np.median(t2_t)),
                "energy_norm": _seed_stats(en2), "kappa": _seed_stats(kap2),
            },
            "mode3_rbm": {
                "CG": float(np.mean(cg3)), "CO": float(np.mean(co3)),
                "setup_p50_ms": float(np.median(t3_s)), "solve_p50_ms": float(np.median(t3_v)), "total_p50_ms": float(np.median(t3_t)),
                "energy_norm": _seed_stats(en3), "kappa": _seed_stats(kap3),
            },
        }
        m_rows.append(row)
        print(f"  {name} (DOFs={row['free_dofs']:5d}): 3-RBM en={row['mode3_rbm']['energy_norm']['mean']:.3f}, kap={row['mode3_rbm']['kappa']['mean']:.2f}, "
              f"solve={row['mode3_rbm']['solve_p50_ms']:.2f}ms, tot={row['mode3_rbm']['total_p50_ms']:.2f}ms | "
              f"2-mode en={row['mode2']['energy_norm']['mean']:.3f}, kap={row['mode2']['kappa']['mean']:.2f} | spsolve={row['spsolve_p50_ms']:.2f}ms", flush=True)

    dofs = np.log([r["free_dofs"] for r in m_rows])
    slopes = {
        "spsolve": float(np.polyfit(dofs, np.log([r["spsolve_p50_ms"] for r in m_rows]), 1)[0]),
        "mode2_solve": float(np.polyfit(dofs, np.log([r["mode2"]["solve_p50_ms"] for r in m_rows]), 1)[0]),
        "mode2_total": float(np.polyfit(dofs, np.log([r["mode2"]["total_p50_ms"] for r in m_rows]), 1)[0]),
        "mode3_solve": float(np.polyfit(dofs, np.log([r["mode3_rbm"]["solve_p50_ms"] for r in m_rows]), 1)[0]),
        "mode3_total": float(np.polyfit(dofs, np.log([r["mode3_rbm"]["total_p50_ms"] for r in m_rows]), 1)[0]),
    }

    # Poisson ratio sweep nu_P in {0.25, 0.34, 0.43, 0.46} on M3 (6254 DOFs) across 5 seeds
    mesh_nu = meshes_m["M3"]
    B0_nu = build_rbm_nullspace(mesh_nu["pts"][mesh_nu["free_nodes"]])
    nu_sweep = {}
    for nu_val in (0.25, 0.34, 0.43, 0.46):
        e2_l, e3_l, k2_l, k3_l = [], [], [], []
        for idx, seed in enumerate(SEEDS):
            rng = np.random.default_rng(np.random.SeedSequence([seed, 9750, int(round(nu_val * 100))]))
            w, _, _, _, _ = r4.draw_elasticity_case(rng, [0.55, 0.85], [nu_val, nu_val], ELAST_CFG)
            _, mu_t, lam_t = r4.case_lame_on_mesh(mesh_nu, w, nu_val, ELAST_CFG)
            K = r4.assemble_stiffness_csc(mesh_nu, mu_t, lam_t)
            init = rng.normal(size=K.shape[0])
            lv2 = r4.build_vector_sa_amg(K)
            lv3 = build_vector_sa_amg_3rbm(K, B0_nu)
            e2_l.append(r4.power_iter_energy_vector(K, lambda r: r4.lift_vector_amg_v2(lv2, r, cycles=2, nu=2), init))
            e3_l.append(r4.power_iter_energy_vector(K, lambda r: lift_vector_amg_v2_3rbm(lv3, r, cycles=2, nu=2), init))
            _, _, kp2 = lanczos_mk_spectrum(K, lambda r: r4.vector_amg_vcycle(lv2, r, idx=0, nu=2), steps=55)
            _, _, kp3 = lanczos_mk_spectrum(K, lambda r: vector_amg_vcycle_b(lv3, r, idx=0, nu=2), steps=55)
            k2_l.append(kp2); k3_l.append(kp3)
        nu_sweep[f"{nu_val:.2f}"] = {
            "mode2": {"energy_norm": _seed_stats(e2_l), "kappa": _seed_stats(k2_l)},
            "mode3_rbm": {"energy_norm": _seed_stats(e3_l), "kappa": _seed_stats(k3_l)},
        }
        print(f"  [Plate M3 Poisson={nu_val:.2f}] ||I-BK||_K: 2-mode={np.mean(e2_l):.4f} (kap={np.mean(k2_l):.1f}) -> "
              f"3-RBM={np.mean(e3_l):.4f} (kap={np.mean(k3_l):.1f})", flush=True)

    # Geometry/BC Stress Test: Slender 4:1 Cantilever Beam with Partial Clamp
    cant_mesh = build_cantilever_mesh()
    B0_cant = build_rbm_nullspace(cant_mesh["pts"][cant_mesh["free_nodes"]])
    cant_res = {
        "n_pts": cant_mesh["n_pts"],
        "n_tri": cant_mesh["n_tri"],
        "free_dofs": cant_mesh["n_free_dofs"],
        "min_angle_deg": cant_mesh["min_angle_deg"],
        "nu_cases": {},
    }
    for nu_val in (0.30, 0.43):
        e2_l, e3_l, k2_l, k3_l, cg2_l, co2_l, cg3_l, co3_l = [], [], [], [], [], [], [], []
        for seed in SEEDS:
            rng = np.random.default_rng(np.random.SeedSequence([seed, 9850, int(round(nu_val * 100))]))
            w, _, _, _, _ = r4.draw_elasticity_case(rng, [0.50, 0.50], [nu_val, nu_val], ELAST_CFG)
            # Rescale centroid coordinates into [0,1]^2 for log-modulus evaluation on 4x1 beam
            pts_norm = np.column_stack((cant_mesh["tri_cent"][:, 0] / 4.0, cant_mesh["tri_cent"][:, 1]))
            E_tri = np.exp(r4.evaluate_log_modulus(pts_norm, w, ELAST_CFG["moduli_modes"], ELAST_CFG["moduli_length"]))
            mu_t = E_tri / (2.0 * (1.0 + nu_val))
            lam_t = (E_tri * nu_val) / ((1.0 + nu_val) * (1.0 - 2.0 * nu_val))
            K = r4.assemble_stiffness_csc(cant_mesh, mu_t, lam_t)
            init = rng.normal(size=K.shape[0])
            lv2 = r4.build_vector_sa_amg(K)
            lv3 = build_vector_sa_amg_3rbm(K, B0_cant)
            cg2, co2 = r4.amg_complexity_vector(lv2)
            cg3, co3 = amg_complexity_3rbm(lv3)
            cg2_l.append(cg2); co2_l.append(co2); cg3_l.append(cg3); co3_l.append(co3)
            e2_l.append(r4.power_iter_energy_vector(K, lambda r: r4.lift_vector_amg_v2(lv2, r, cycles=2, nu=2), init))
            e3_l.append(r4.power_iter_energy_vector(K, lambda r: lift_vector_amg_v2_3rbm(lv3, r, cycles=2, nu=2), init))
            _, _, kp2 = lanczos_mk_spectrum(K, lambda r: r4.vector_amg_vcycle(lv2, r, idx=0, nu=2), steps=60)
            _, _, kp3 = lanczos_mk_spectrum(K, lambda r: vector_amg_vcycle_b(lv3, r, idx=0, nu=2), steps=60)
            k2_l.append(kp2); k3_l.append(kp3)
        cant_res["nu_cases"][f"{nu_val:.2f}"] = {
            "mode2": {"CG": float(np.mean(cg2_l)), "CO": float(np.mean(co2_l)), "energy_norm": _seed_stats(e2_l), "kappa": _seed_stats(k2_l)},
            "mode3_rbm": {"CG": float(np.mean(cg3_l)), "CO": float(np.mean(co3_l)), "energy_norm": _seed_stats(e3_l), "kappa": _seed_stats(k3_l)},
        }
        print(f"  [Cantilever 4:1 nu={nu_val:.2f}] 2-mode en={np.mean(e2_l):.4f} (kap={np.mean(k2_l):.1f}) -> "
              f"3-RBM en={np.mean(e3_l):.4f} (kap={np.mean(k3_l):.1f}), CO={np.mean(co3_l):.2f}", flush=True)

    # FEM Reference Mesh Convergence across M1-M5 (1 ID case per seed, 5 seeds)
    print("  [FEM Convergence] Computing P1 displacement L2, energy norm, & hole-rim stress across M1-M5...", flush=True)
    m5 = meshes_m["M5"]
    tri_m5 = m5["tris"]
    # Identify plate interior/free nodes well inside M1-M4 domain
    r_m5 = np.hypot(m5["pts"][:, 0] - r4.HOLE_CX, m5["pts"][:, 1] - r4.HOLE_CY)
    interior_m5 = (r_m5 > r4.HOLE_R + 0.015) & (m5["pts"][:, 0] > 0.01) & (m5["pts"][:, 0] < 0.99) & (m5["pts"][:, 1] > 0.01) & (m5["pts"][:, 1] < 0.99)
    w_m5_int = m5["nodal_area"][interior_m5]

    conv_per_mesh = {name: {"l2_rel": [], "energy_rel": [], "hole_max_vm_elem": [], "hole_max_vm_nodal": [], "h_hole": hh}
                     for name, hh, _, _, _ in specs}
    for seed in SEEDS:
        rng = np.random.default_rng(np.random.SeedSequence([seed, ELAST_CFG["streams"]["id"]]))
        w, _, nu_p, txc, tyc = r4.draw_elasticity_case(rng, ELAST_CFG["sigma_log_e_id"], ELAST_CFG["nu_id"], ELAST_CFG)
        U5, _, _, mu5, lam5, K5, _ = r4.solve_elasticity_case(m5, w, nu_p, txc, tyc, ELAST_CFG)
        uf5 = U5.reshape(-1)[m5["free_dofs"]]
        E5 = 0.5 * float(np.dot(uf5, K5 @ uf5))
        u5_norm = math.sqrt(float(np.sum(w_m5_int[:, None] * (U5[interior_m5] ** 2))))

        for name, hh, _, _, _ in specs:
            mk = meshes_m[name]
            Uk, _, _, muk, lamk, Kk, _ = r4.solve_elasticity_case(mk, w, nu_p, txc, tyc, ELAST_CFG)
            ufk = Uk.reshape(-1)[mk["free_dofs"]]
            Ek = 0.5 * float(np.dot(ufk, Kk @ ufk))
            energy_rel = math.sqrt(abs(E5 - Ek) / max(E5, 1e-30))

            if name == "M5":
                l2_rel = 0.0
            else:
                tri_k = mtri.Triangulation(mk["pts"][:, 0], mk["pts"][:, 1], mk["tris"])
                interp_x = mtri.LinearTriInterpolator(tri_k, Uk[:, 0])
                interp_y = mtri.LinearTriInterpolator(tri_k, Uk[:, 1])
                px_v = np.asarray(interp_x(m5["pts"][interior_m5, 0], m5["pts"][interior_m5, 1]))
                py_v = np.asarray(interp_y(m5["pts"][interior_m5, 0], m5["pts"][interior_m5, 1]))
                valid = np.isfinite(px_v) & np.isfinite(py_v)
                u_interp = np.column_stack((px_v[valid], py_v[valid]))
                diff2 = np.sum(w_m5_int[valid, None] * ((u_interp - U5[interior_m5][valid]) ** 2))
                den2 = np.sum(w_m5_int[valid, None] * (U5[interior_m5][valid] ** 2))
                l2_rel = math.sqrt(float(diff2 / max(den2, 1e-30)))

            sig_k, vm_k = r4.compute_element_stress_and_vm(mk, Uk, muk, lamk, nu_p)
            v2t = mk["v2t_mat"]
            v2t_norm = v2t.multiply(1.0 / np.maximum(np.asarray(v2t.sum(axis=1)).ravel(), 1e-30)[:, None]).tocsr()
            _, vm_n = recover_nodal_stress_and_vm(v2t_norm, sig_k, nu_p)
            r_t = np.hypot(mk["tri_cent"][:, 0] - r4.HOLE_CX, mk["tri_cent"][:, 1] - r4.HOLE_CY)
            r_n = np.hypot(mk["pts"][:, 0] - r4.HOLE_CX, mk["pts"][:, 1] - r4.HOLE_CY)
            conv_per_mesh[name]["l2_rel"].append(l2_rel)
            conv_per_mesh[name]["energy_rel"].append(energy_rel)
            conv_per_mesh[name]["hole_max_vm_elem"].append(float(vm_k[r_t <= r4.HOLE_R + 0.08].max()))
            conv_per_mesh[name]["hole_max_vm_nodal"].append(float(vm_n[r_n <= r4.HOLE_R + 0.08].max()))

    conv_sum = {}
    for name in ("M1", "M2", "M3", "M4", "M5"):
        c = conv_per_mesh[name]
        conv_sum[name] = {
            "h_hole": c["h_hole"],
            "free_dofs": meshes_m[name]["n_free_dofs"],
            "l2_rel": _seed_stats(c["l2_rel"]),
            "energy_rel": _seed_stats(c["energy_rel"]),
            "hole_max_vm_elem": _seed_stats(c["hole_max_vm_elem"]),
            "hole_max_vm_nodal": _seed_stats(c["hole_max_vm_nodal"]),
        }
    hs_14 = np.log([conv_sum[m]["h_hole"] for m in ("M1", "M2", "M3", "M4")])
    l2_slope = float(np.polyfit(hs_14, np.log([conv_sum[m]["l2_rel"]["mean"] for m in ("M1", "M2", "M3", "M4")]), 1)[0])
    en_slope = float(np.polyfit(hs_14, np.log([conv_sum[m]["energy_rel"]["mean"] for m in ("M1", "M2", "M3", "M4")]), 1)[0])
    print(f"  [FEM Convergence Slopes M1-M4] Disp L2 slope={l2_slope:.2f} (O(h^2)), Energy slope={en_slope:.2f} (O(h))", flush=True)

    return {
        "multiscale_plate": {"levels": m_rows, "log_log_slopes": slopes},
        "poisson_sweep_m3": nu_sweep,
        "cantilever_partial_clamp": cant_res,
        "fem_convergence": {"levels": conv_sum, "l2_slope": l2_slope, "energy_slope": en_slope},
    }


# ---------------------------------------------------------------------------
# 6. Parallel Field Worker Using Frozen Predictions & 3-RBM SA-AMG-V2
# ---------------------------------------------------------------------------

_WORK_MESH_C = None
_WORK_MESH_F = None
_WORK_V2T_C = None
_WORK_V2T_F = None
_WORK_B0_C = None
_WORK_B0_F = None
_WORK_CFG = None


def _init_worker_v5(mesh_c, mesh_f, v2t_c, v2t_f, b0_c, b0_f, cfg):
    global _WORK_MESH_C, _WORK_MESH_F, _WORK_V2T_C, _WORK_V2T_F, _WORK_B0_C, _WORK_B0_F, _WORK_CFG
    _WORK_MESH_C = mesh_c
    _WORK_MESH_F = mesh_f
    _WORK_V2T_C = v2t_c
    _WORK_V2T_F = v2t_f
    _WORK_B0_C = b0_c
    _WORK_B0_F = b0_f
    _WORK_CFG = cfg


def _process_one_field_v5(job):
    w, nu_p, tx_c, ty_c, u_hat, use_fine, need_oracle, need_2mode = job
    mesh = _WORK_MESH_F if use_fine else _WORK_MESH_C
    v2t_norm = _WORK_V2T_F if use_fine else _WORK_V2T_C
    B0 = _WORK_B0_F if use_fine else _WORK_B0_C

    _, mu_tri, lam_tri = r4.case_lame_on_mesh(mesh, w, nu_p, _WORK_CFG)
    K_ff = r4.assemble_stiffness_csc(mesh, mu_tri, lam_tri)
    F_glob = r4.assemble_rhs_right_traction(mesh, tx_c, ty_c)
    R_full = r4.assemble_full_k_matvec(mesh, mu_tri, lam_tri, u_hat) - F_glob
    r_f = R_full[mesh["free_dofs"]]

    lv3 = build_vector_sa_amg_3rbm(K_ff, B0)
    z3_f = lift_vector_amg_v2_3rbm(lv3, r_f, cycles=2, nu=2)
    z3_uns_f = lift_vector_amg_v2_3rbm(lv3, np.abs(r_f), cycles=2, nu=2)

    Z_3 = np.zeros((mesh["n_pts"], 2), dtype=np.float64)
    Z_3.reshape(-1)[mesh["free_dofs"]] = z3_f
    Z_uns = np.zeros((mesh["n_pts"], 2), dtype=np.float64)
    Z_uns.reshape(-1)[mesh["free_dofs"]] = z3_uns_f
    R_node = np.zeros((mesh["n_pts"], 2), dtype=np.float64)
    R_node.reshape(-1)[mesh["free_dofs"]] = r_f

    if need_2mode:
        lv2 = r4.build_vector_sa_amg(K_ff)
        z2_f = r4.lift_vector_amg_v2(lv2, r_f, cycles=2, nu=2)
        Z_2 = np.zeros((mesh["n_pts"], 2), dtype=np.float64)
        Z_2.reshape(-1)[mesh["free_dofs"]] = z2_f
    else:
        Z_2 = None

    if need_oracle:
        z_ex_f = spsolve(K_ff, r_f)
        Z_ex = np.zeros((mesh["n_pts"], 2), dtype=np.float64)
        Z_ex.reshape(-1)[mesh["free_dofs"]] = z_ex_f
    else:
        Z_ex = None

    # Elementwise & Continuous Nodal stresses and proxies
    sig_hat_tri, vm_hat_tri = r4.compute_element_stress_and_vm(mesh, u_hat, mu_tri, lam_tri, nu_p)
    zvm_lin_3 = r4.linearize_vm_proxy(mesh, sig_hat_tri, Z_3, mu_tri, lam_tri, nu_p)
    zvm_nl_3 = compute_nl_diff_vm_tri(mesh, sig_hat_tri, Z_3, mu_tri, lam_tri, nu_p)
    zvm_uns = compute_nl_diff_vm_tri(mesh, sig_hat_tri, Z_uns, mu_tri, lam_tri, nu_p)
    zvm_nl_2 = compute_nl_diff_vm_tri(mesh, sig_hat_tri, Z_2, mu_tri, lam_tri, nu_p) if Z_2 is not None else None
    zvm_nl_ex = compute_nl_diff_vm_tri(mesh, sig_hat_tri, Z_ex, mu_tri, lam_tri, nu_p) if Z_ex is not None else None

    vm_hat_n, zn_lin_3, zn_nl_3 = compute_nodal_vm_proxies(v2t_norm, mesh, sig_hat_tri, Z_3, mu_tri, lam_tri, nu_p)
    _, _, zn_uns = compute_nodal_vm_proxies(v2t_norm, mesh, sig_hat_tri, Z_uns, mu_tri, lam_tri, nu_p)
    if Z_ex is not None:
        _, _, zn_nl_ex = compute_nodal_vm_proxies(v2t_norm, mesh, sig_hat_tri, Z_ex, mu_tri, lam_tri, nu_p)
    else:
        zn_nl_ex = None

    br_node, br_tri, zz_node, zz_tri = r4.compute_fem_residual_br_and_zz(mesh, u_hat, mu_tri, lam_tri, nu_p, tx_c, ty_c)

    return (
        Z_3.astype(np.float32),
        Z_uns.astype(np.float32),
        R_node.astype(np.float32),
        Z_2.astype(np.float32) if Z_2 is not None else None,
        Z_ex.astype(np.float32) if Z_ex is not None else None,
        vm_hat_tri.astype(np.float32),
        zvm_lin_3.astype(np.float32),
        zvm_nl_3.astype(np.float32),
        zvm_uns.astype(np.float32),
        zvm_nl_2.astype(np.float32) if zvm_nl_2 is not None else None,
        zvm_nl_ex.astype(np.float32) if zvm_nl_ex is not None else None,
        vm_hat_n.astype(np.float32),
        zn_lin_3.astype(np.float32),
        zn_nl_3.astype(np.float32),
        zn_uns.astype(np.float32),
        zn_nl_ex.astype(np.float32) if zn_nl_ex is not None else None,
        br_node.astype(np.float32),
        br_tri.astype(np.float32),
        zz_node.astype(np.float32),
        zz_tri.astype(np.float32),
        mu_tri.astype(np.float32),
        lam_tri.astype(np.float32),
    )


def _process_split_v5(pool, data, pred_single, use_fine, need_oracle=True, need_2mode=True):
    n = len(pred_single)
    jobs = [
        (data["w"][i].astype(np.float64), float(data["nu"][i]),
         data["tx_c"][i].astype(np.float64), data["ty_c"][i].astype(np.float64),
         pred_single[i].astype(np.float64), use_fine, need_oracle, need_2mode)
        for i in range(n)
    ]
    res = list(pool.map(_process_one_field_v5, jobs, chunksize=8))
    cols = list(zip(*res))
    names = [
        "Z_3", "Z_uns", "R_node", "Z_2", "Z_ex",
        "vm_hat_tri", "zvm_lin_3", "zvm_nl_3", "zvm_uns", "zvm_nl_2", "zvm_nl_ex",
        "vm_hat_n", "zn_lin_3", "zn_nl_3", "zn_uns", "zn_nl_ex",
        "br_node", "br_tri", "zz_node", "zz_tri", "mu_tri", "lam_tri",
    ]
    out = {}
    for idx_n, nm in enumerate(names):
        if cols[idx_n][0] is None:
            out[nm] = None
        else:
            out[nm] = np.stack(cols[idx_n]).astype(np.float64)
    return out


# ---------------------------------------------------------------------------
# 7. Per-Instance Scoring Helper (Enables Exact 2000-Resample Bootstrap CIs)
# ---------------------------------------------------------------------------

def _eval_band_detailed(err_abs, scale, mean_weights, q90, eval_mask=None, hole_mask=None):
    n = len(err_abs)
    sc = np.maximum(scale, 1e-12)
    ratio = err_abs / sc
    if eval_mask is not None:
        r_eval = ratio.reshape(n, -1)[:, eval_mask]
        s_eval = sc.reshape(n, -1)[:, eval_mask]
    else:
        r_eval = ratio.reshape(n, -1)
        s_eval = sc.reshape(n, -1)

    scores = r_eval.max(axis=1)
    w_norm = mean_weights / np.maximum(mean_weights.sum(), 1e-30)
    mean_s = (s_eval * w_norm[None, :]).sum(axis=1)
    cov_vec = (scores <= q90).astype(np.float64)
    act_vec = 2.0 * q90 * mean_s
    q_emp = value_at_coverage(scores, 0.90)
    m90_vec = 2.0 * q_emp * mean_s

    metrics = {
        "coverage": float(cov_vec.mean()),
        "actual_width": float(act_vec.mean()),
        "matched90_width": float(m90_vec.mean()),
    }
    if hole_mask is not None:
        r_h = ratio.reshape(n, -1)[:, hole_mask]
        metrics["hole_zone_cov"] = float((r_h.max(axis=1) <= q90).mean())
    return metrics, cov_vec, act_vec, m90_vec


# ---------------------------------------------------------------------------
# 8. Main 5-Seed Zero-Retraining Pipeline
# ---------------------------------------------------------------------------

def _load_frozen_deeponet(ckpt_path, d_branch, device):
    assert ckpt_path.is_file(), f"Missing frozen VectorDeepONet checkpoint: {ckpt_path}"
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    mcfg = ELAST_CFG["model"]
    mdl = r4.VectorDeepONet(d_branch, 7, mcfg["width_branch"], mcfg["width_trunk"], mcfg["latent_dim"]).to(device)
    mdl.load_state_dict(ck["model"])
    return mdl.eval(), float(ck["train_seconds"]), float(ck["val_rel_l2"])


def run_elasticity_v5(device=None, workers=6):
    OUT.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    t_all = perf_counter()

    cpu_str = platform.processor() or "Unknown CPU"
    gpu_str = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"
    print(f"[Rev5 Elasticity v5] Hardware: CPU={cpu_str} | GPU={gpu_str}", flush=True)

    mesh_c = r4.build_perforated_plate_mesh(0.0165, 0.037, n_edge=30, n_hole=76, smooth_iters=26, verify=True)
    mesh_f = r4.build_perforated_plate_mesh(0.0085, 0.019, n_edge=60, n_hole=150, smooth_iters=26, verify=True)

    v2t_c = mesh_c["v2t_mat"].multiply(1.0 / np.maximum(np.asarray(mesh_c["v2t_mat"].sum(axis=1)).ravel(), 1e-30)[:, None]).tocsr()
    v2t_f = mesh_f["v2t_mat"].multiply(1.0 / np.maximum(np.asarray(mesh_f["v2t_mat"].sum(axis=1)).ravel(), 1e-30)[:, None]).tocsr()
    B0_c = build_rbm_nullspace(mesh_c["pts"][mesh_c["free_nodes"]])
    B0_f = build_rbm_nullspace(mesh_f["pts"][mesh_f["free_nodes"]])

    unit_res = unit_test_rev5(mesh_c)
    op_ablations = run_2mode_vs_3mode_and_cantilever(mesh_c)

    def _mesh_masks(mesh):
        free_n = mesh["free_nodes"]
        r_n = np.hypot(mesh["pts"][:, 0] - r4.HOLE_CX, mesh["pts"][:, 1] - r4.HOLE_CY)
        hole_n = (~mesh["is_dirichlet_node"]) & (r_n <= r4.HOLE_R + 0.15)
        hn_idx = np.flatnonzero(hole_n)
        hole_dof_eval = np.empty(2 * len(hn_idx), dtype=np.int32)
        hole_dof_eval[0::2] = 2 * hn_idx
        hole_dof_eval[1::2] = 2 * hn_idx + 1
        r_t = np.hypot(mesh["tri_cent"][:, 0] - r4.HOLE_CX, mesh["tri_cent"][:, 1] - r4.HOLE_CY)
        return {
            "free_n": free_n,
            "hole_n": hn_idx,
            "free_dof_eval": mesh["free_dofs"],
            "hole_dof_eval": hole_dof_eval,
            "w_free_dof": np.repeat(mesh["nodal_area"][free_n], 2),
            "nodal_area": mesh["nodal_area"],
            "hole_t": np.flatnonzero(r_t <= r4.HOLE_R + 0.15).astype(np.int32),
            "tri_areas": mesh["areas"],
            "h_node": np.sqrt(mesh["nodal_area"]),
            "h_tri": np.sqrt(2.0 * mesh["areas"]),
        }

    masks_c = _mesh_masks(mesh_c)
    masks_f = _mesh_masks(mesh_f)

    # Assert all frozen cached datasets & checkpoints exist (100% zero retraining!)
    data_paths_by_seed = {}
    for seed in SEEDS:
        sroot = V4_CACHE / f"seed_{seed}"
        paths = {sp: sroot / "data" / f"{sp}.npz" for sp in ("train", "val", "cal", "id", "paired", "ood")}
        for sp, p in paths.items():
            assert p.is_file(), f"Missing frozen v4 dataset {p}"
        for m_idx in range(5):
            assert (sroot / f"member_{m_idx}.pt").is_file(), f"Missing frozen checkpoint seed={seed} member={m_idx}"
        data_paths_by_seed[seed] = paths

    # Strict Val-only hyperparameter lock on seed 42 Val (l_phys from v4 and local-h c_h in {1.5, 2.0, 2.5})
    with np.load(data_paths_by_seed[42]["val"]) as va42:
        va_d = {k: va42[k] for k in va42.files}
    d_branch = va_d["branch"].shape[1]
    m42, _, _ = _load_frozen_deeponet(V4_CACHE / "seed_42" / "member_0.pt", d_branch, device)
    va_pred = r4.predict_deeponet(m42, va_d["branch"], mesh_c, device).astype(np.float64)
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_worker_v5,
        initargs=(mesh_c, mesh_f, v2t_c, v2t_f, B0_c, B0_f, ELAST_CFG),
    ) as pool:
        va_q = _process_split_v5(pool, va_d, va_pred, use_fine=False, need_oracle=False, need_2mode=False)

    # True Val element & nodal von Mises
    va_u_true = va_d["U_c"].astype(np.float64)
    va_err_d = np.abs(va_pred - va_u_true)
    n_va = len(va_u_true)
    va_vm_t_true = np.empty((n_va, mesh_c["n_tri"]), dtype=np.float64)
    va_vm_n_true = np.empty((n_va, mesh_c["n_pts"]), dtype=np.float64)
    for i in range(n_va):
        st, va_vm_t_true[i] = r4.compute_element_stress_and_vm(mesh_c, va_u_true[i], va_q["mu_tri"][i], va_q["lam_tri"][i], float(va_d["nu"][i]))
        _, va_vm_n_true[i] = recover_nodal_stress_and_vm(v2t_c, st, float(va_d["nu"][i]))
    va_err_vm_t = np.abs(va_q["vm_hat_tri"] - va_vm_t_true)
    va_err_vm_n = np.abs(va_q["vm_hat_n"] - va_vm_n_true)

    # Lock Raw-|R| PI-CP lambda on seed 42 Val
    va_r_norm = np.abs(va_q["R_node"])
    r_med = max(float(np.median(va_r_norm[:, masks_c["free_n"]])), 1e-12)
    best_pi_lam, best_pi_sc = 1.0 / r_med, float("inf")
    for pl in (0.5 / r_med, 1.0 / r_med, 2.0 / r_med, 5.0 / r_med):
        sc = 1.0 + pl * va_r_norm
        ratio = va_err_d.reshape(n_va, -1)[:, masks_c["free_dof_eval"]] / sc.reshape(n_va, -1)[:, masks_c["free_dof_eval"]]
        w_v = 2.0 * value_at_coverage(ratio.max(axis=1), 0.90) * sc.reshape(n_va, -1)[:, masks_c["free_dof_eval"]].mean()
        if w_v < best_pi_sc:
            best_pi_sc, best_pi_lam = w_v, pl

    # Lock Fixed l_phys on seed 42 Val (check both disp and elem vM)
    best_lphys_d, best_ld_w = 0.07, float("inf")
    val_lphys_curve = {}
    for lp in (0.03, 0.05, 0.07):
        Wn = r4.build_mass_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], lp)
        scd = r4.apply_unstructured_scale(Wn, mesh_c["nodal_area"], va_q["Z_3"], ELAST_CFG, free_idx=masks_c["free_n"])
        wd = 2.0 * value_at_coverage((va_err_d.reshape(n_va, -1)[:, masks_c["free_dof_eval"]] / scd.reshape(n_va, -1)[:, masks_c["free_dof_eval"]]).max(axis=1), 0.90) * scd.reshape(n_va, -1)[:, masks_c["free_dof_eval"]].mean()
        val_lphys_curve[f"{lp:.2f}"] = float(wd)
        if wd < best_ld_w:
            best_ld_w, best_lphys_d = wd, lp

    # Lock c_h in {1.5, 2.0, 2.5} on seed 42 Val (element von Mises + check displacement too)
    val_ch_curve = {}
    best_ch_vm, best_cvm_w = 2.0, float("inf")
    best_ch_d, best_cd_w = 2.0, float("inf")
    for ch in (1.5, 2.0, 2.5):
        Wt_loc = build_local_h_envelope_matrix(mesh_c["tri_cent"], mesh_c["areas"], masks_c["h_tri"], ch)
        Wn_loc = build_local_h_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], masks_c["h_node"], ch)
        sc_vm = r4.apply_unstructured_scale(Wt_loc, mesh_c["areas"], va_q["zvm_nl_3"], ELAST_CFG)
        w_vm = 2.0 * value_at_coverage((va_err_vm_t / np.maximum(sc_vm, 1e-12)).max(axis=1), 0.90) * sc_vm.mean()
        sc_d = r4.apply_unstructured_scale(Wn_loc, mesh_c["nodal_area"], va_q["Z_3"], ELAST_CFG, free_idx=masks_c["free_n"])
        w_d = 2.0 * value_at_coverage((va_err_d.reshape(n_va, -1)[:, masks_c["free_dof_eval"]] / sc_d.reshape(n_va, -1)[:, masks_c["free_dof_eval"]]).max(axis=1), 0.90) * sc_d.reshape(n_va, -1)[:, masks_c["free_dof_eval"]].mean()
        val_ch_curve[f"{ch:.1f}"] = {"vm_nl_m90_val": float(w_vm), "disp_m90_val": float(w_d)}
        if w_vm < best_cvm_w:
            best_cvm_w, best_ch_vm = w_vm, ch
        if w_d < best_cd_w:
            best_cd_w, best_ch_d = w_d, ch

    # Compare Fixed-l vs Local-h for displacement on Val to lock displacement main choice
    disp_val_winner = "local_h" if best_cd_w < best_ld_w else "fixed_l"
    ELAST_CFG["locked_l_phys"] = float(best_lphys_d)
    ELAST_CFG["locked_c_h_vm"] = float(best_ch_vm)
    ELAST_CFG["locked_c_h_disp"] = float(best_ch_d)
    ELAST_CFG["locked_disp_policy"] = disp_val_winner
    ELAST_CFG["locked_pi_lam"] = float(best_pi_lam)
    print(f"[Elast v5 Val Lock (seed 42)] l_phys={best_lphys_d:.3f} (val w={best_ld_w:.5f}), "
          f"Local-h c_h_vm={best_ch_vm:.1f} (val w={best_cvm_w:.4f}), c_h_disp={best_ch_d:.1f} (val w={best_cd_w:.5f}, disp_policy={disp_val_winner}), "
          f"val_ch_curve={val_ch_curve}", flush=True)

    # Prebuild sparse envelope matrices on coarse & fine meshes
    W_node_fix_c = r4.build_mass_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], best_lphys_d)
    W_node_fix_f = r4.build_mass_envelope_matrix(mesh_f["pts"], mesh_f["nodal_area"], best_lphys_d)
    W_tri_fix_c = r4.build_mass_envelope_matrix(mesh_c["tri_cent"], mesh_c["areas"], best_lphys_d)
    W_tri_fix_f = r4.build_mass_envelope_matrix(mesh_f["tri_cent"], mesh_f["areas"], best_lphys_d)

    W_tri_loc_c = build_local_h_envelope_matrix(mesh_c["tri_cent"], mesh_c["areas"], masks_c["h_tri"], best_ch_vm)
    W_tri_loc_f = build_local_h_envelope_matrix(mesh_f["tri_cent"], mesh_f["areas"], masks_f["h_tri"], best_ch_vm)
    W_node_loc_vm_c = build_local_h_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], masks_c["h_node"], best_ch_vm)
    W_node_loc_vm_f = build_local_h_envelope_matrix(mesh_f["pts"], mesh_f["nodal_area"], masks_f["h_node"], best_ch_vm)
    W_node_loc_d_c = build_local_h_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], masks_c["h_node"], best_ch_d)
    W_node_loc_d_f = build_local_h_envelope_matrix(mesh_f["pts"], mesh_f["nodal_area"], masks_f["h_node"], best_ch_d)

    disp_methods = (
        "Uniform-CP",
        "Raw |R| (PI-CP)",
        "BR/Verfurth FEM + CP",
        "Zienkiewicz-Zhu + CP",
        "Jha Corrector + Unif-CP",
        "Jha Corrector + OpRes-CP",
        "5-Ens. (same center)",
        "5-Ens. (mean center)",
        "Unsigned Vector SA-AMG-V2",
        "OpRes-CP (2-mode Fixed-l)",
        "OpRes-CP (3-RBM Fixed-l)",
        "OpRes-CP (3-RBM Local-h)",
        "OpRes-CP (Exact K^-1, Local-h)",
    )
    vm_elem_methods = (
        "Uniform-CP",
        "BR/Verfurth FEM + CP",
        "Zienkiewicz-Zhu + CP",
        "Jha Corrector + Unif-CP",
        "Jha Corrector + OpRes-CP",
        "5-Ens. (same center)",
        "5-Ens. (mean center)",
        "Unsigned Vector SA-AMG-V2",
        "OpRes-CP (2-mode Fixed-l + NL-Diff)",
        "OpRes-CP (3-RBM Fixed-l + Gateaux)",
        "OpRes-CP (3-RBM Local-h + Gateaux)",
        "OpRes-CP (3-RBM Local-h + NL-Diff)",
        "OpRes-CP (Exact K^-1, Local-h + NL-Diff)",
    )
    vm_nodal_methods = (
        "Uniform-CP",
        "BR/Verfurth FEM + CP",
        "Zienkiewicz-Zhu + CP",
        "Jha Corrector + Unif-CP",
        "Jha Corrector + OpRes-CP",
        "5-Ens. (same center)",
        "5-Ens. (mean center)",
        "Unsigned Vector SA-AMG-V2",
        "OpRes-CP (3-RBM Fixed-l + Gateaux)",
        "OpRes-CP (3-RBM Local-h + NL-Diff)",
        "OpRes-CP (Exact K^-1, Local-h + NL-Diff)",
    )

    per_seed = {}
    boot_buf = {
        sp: {"displacement": {m: {"cov": [], "act": [], "m90": []} for m in disp_methods},
             "von_mises_elem": {m: {"cov": [], "act": [], "m90": []} for m in vm_elem_methods},
             "von_mises_nodal": {m: {"cov": [], "act": [], "m90": []} for m in vm_nodal_methods}}
        for sp in ("id", "fine_paired", "ood_lame")
    }

    for seed in SEEDS:
        paths = data_paths_by_seed[seed]
        sroot = V4_CACHE / f"seed_{seed}"
        models, train_times, val_errs = [], [], []
        for m_idx in range(5):
            mdl, t_tr, v_l2 = _load_frozen_deeponet(sroot / f"member_{m_idx}.pt", d_branch, device)
            models.append(mdl)
            train_times.append(t_tr)
            val_errs.append(v_l2)

        with np.load(paths["val"]) as va:
            va_br = va["branch"]
        va_stack = np.stack([r4.predict_deeponet(m, va_br, mesh_c, device) for m in models], axis=0)
        va_std = va_stack.std(axis=0, ddof=1)
        ens_floor = max(float(0.05 * np.median(va_std[:, masks_c["free_n"]])), 1e-8)

        def _build_split(pool, sp_name, use_fine):
            with np.load(paths[sp_name]) as raw:
                d = {k: raw[k] for k in raw.files}
            mesh = mesh_f if use_fine else mesh_c
            v2t_n = v2t_f if use_fine else v2t_c
            masks = masks_f if use_fine else masks_c
            Wn_fix = W_node_fix_f if use_fine else W_node_fix_c
            Wt_fix = W_tri_fix_f if use_fine else W_tri_fix_c
            Wn_loc_d = W_node_loc_d_f if use_fine else W_node_loc_d_c
            Wn_loc_vm = W_node_loc_vm_f if use_fine else W_node_loc_vm_c
            Wt_loc = W_tri_loc_f if use_fine else W_tri_loc_c

            u_true = d["U_f" if use_fine else "U_c"].astype(np.float64)
            stack = np.stack([r4.predict_deeponet(m, d["branch"], mesh, device).astype(np.float64) for m in models], axis=0)
            p_single = stack[0]
            p_ens_mean = stack.mean(axis=0)
            p_ens_std = np.hypot(stack.std(axis=0, ddof=1), ens_floor)

            qnt = _process_split_v5(pool, d, p_single, use_fine=use_fine, need_oracle=True, need_2mode=True)
            n = len(u_true)

            # Compute elementwise & nodal reference and ensemble von Mises stresses
            vm_t_true = np.empty((n, mesh["n_tri"]), dtype=np.float64)
            vm_n_true = np.empty((n, mesh["n_pts"]), dtype=np.float64)
            vm_t_ens_all = np.empty((len(models), n, mesh["n_tri"]), dtype=np.float64)
            vm_n_ens_all = np.empty((len(models), n, mesh["n_pts"]), dtype=np.float64)
            vm_t_ens_mean = np.empty((n, mesh["n_tri"]), dtype=np.float64)
            vm_n_ens_mean = np.empty((n, mesh["n_pts"]), dtype=np.float64)
            vm_t_jha = np.empty((n, mesh["n_tri"]), dtype=np.float64)
            vm_n_jha = np.empty((n, mesh["n_pts"]), dtype=np.float64)

            u_jha = p_single - qnt["Z_3"]
            for i in range(n):
                mu_t, lam_t, nu_i = qnt["mu_tri"][i], qnt["lam_tri"][i], float(d["nu"][i])
                st_tr, vm_t_true[i] = r4.compute_element_stress_and_vm(mesh, u_true[i], mu_t, lam_t, nu_i)
                _, vm_n_true[i] = recover_nodal_stress_and_vm(v2t_n, st_tr, nu_i)
                st_jh, vm_t_jha[i] = r4.compute_element_stress_and_vm(mesh, u_jha[i], mu_t, lam_t, nu_i)
                _, vm_n_jha[i] = recover_nodal_stress_and_vm(v2t_n, st_jh, nu_i)
                st_em, vm_t_ens_mean[i] = r4.compute_element_stress_and_vm(mesh, p_ens_mean[i], mu_t, lam_t, nu_i)
                _, vm_n_ens_mean[i] = recover_nodal_stress_and_vm(v2t_n, st_em, nu_i)
                for m_idx in range(len(models)):
                    st_m, vm_t_ens_all[m_idx, i] = r4.compute_element_stress_and_vm(mesh, stack[m_idx, i], mu_t, lam_t, nu_i)
                    _, vm_n_ens_all[m_idx, i] = recover_nodal_stress_and_vm(v2t_n, st_m, nu_i)

            vm_t_ens_std = np.hypot(vm_t_ens_all.std(axis=0, ddof=1), 1e-6)
            vm_n_ens_std = np.hypot(vm_n_ens_all.std(axis=0, ddof=1), 1e-6)

            # 2nd-step residual lift after Jha 3-RBM correction
            qnt_jha = _process_split_v5(pool, d, u_jha, use_fine=use_fine, need_oracle=False, need_2mode=False)

            # Displacement scales
            ones_n = np.ones_like(p_single)
            sd_2m_fix = r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["Z_2"], ELAST_CFG, free_idx=masks["free_n"])
            sd_3m_fix = r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["Z_3"], ELAST_CFG, free_idx=masks["free_n"])
            sd_3m_loc = r4.apply_unstructured_scale(Wn_loc_d, mesh["nodal_area"], qnt["Z_3"], ELAST_CFG, free_idx=masks["free_n"])
            sd_ex_loc = r4.apply_unstructured_scale(Wn_loc_d, mesh["nodal_area"], qnt["Z_ex"], ELAST_CFG, free_idx=masks["free_n"])
            sd_uns_loc = r4.apply_unstructured_scale(Wn_loc_d, mesh["nodal_area"], qnt["Z_uns"], ELAST_CFG, free_idx=masks["free_n"])
            sd_jha_op = r4.apply_unstructured_scale(Wn_loc_d, mesh["nodal_area"], qnt_jha["Z_3"], ELAST_CFG, free_idx=masks["free_n"])
            sd_br = np.repeat(r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["br_node"], ELAST_CFG, free_idx=masks["free_n"])[:, :, None], 2, axis=2)
            sd_zz = np.repeat(r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["zz_node"], ELAST_CFG, free_idx=masks["free_n"])[:, :, None], 2, axis=2)

            d_arms = {
                "Uniform-CP": (p_single, ones_n),
                "Raw |R| (PI-CP)": (p_single, 1.0 + best_pi_lam * np.abs(qnt["R_node"])),
                "BR/Verfurth FEM + CP": (p_single, sd_br),
                "Zienkiewicz-Zhu + CP": (p_single, sd_zz),
                "Jha Corrector + Unif-CP": (u_jha, ones_n),
                "Jha Corrector + OpRes-CP": (u_jha, sd_jha_op),
                "5-Ens. (same center)": (p_single, p_ens_std),
                "5-Ens. (mean center)": (p_ens_mean, p_ens_std),
                "Unsigned Vector SA-AMG-V2": (p_single, sd_uns_loc),
                "OpRes-CP (2-mode Fixed-l)": (p_single, sd_2m_fix),
                "OpRes-CP (3-RBM Fixed-l)": (p_single, sd_3m_fix),
                "OpRes-CP (3-RBM Local-h)": (p_single, sd_3m_loc),
                "OpRes-CP (Exact K^-1, Local-h)": (p_single, sd_ex_loc),
            }

            # Elementwise P1 von Mises arms
            ones_t = np.ones_like(vm_t_true)
            sv_br = r4.apply_unstructured_scale(Wt_fix, mesh["areas"], qnt["br_tri"], ELAST_CFG)
            sv_zz = r4.apply_unstructured_scale(Wt_fix, mesh["areas"], qnt["zz_tri"], ELAST_CFG)
            sv_uns = r4.apply_unstructured_scale(Wt_loc, mesh["areas"], qnt["zvm_uns"], ELAST_CFG)
            sv_2m_fix = r4.apply_unstructured_scale(Wt_fix, mesh["areas"], qnt["zvm_nl_2"], ELAST_CFG)
            sv_3m_fix_lin = r4.apply_unstructured_scale(Wt_fix, mesh["areas"], qnt["zvm_lin_3"], ELAST_CFG)
            sv_3m_loc_lin = r4.apply_unstructured_scale(Wt_loc, mesh["areas"], qnt["zvm_lin_3"], ELAST_CFG)
            sv_3m_loc_nl = r4.apply_unstructured_scale(Wt_loc, mesh["areas"], qnt["zvm_nl_3"], ELAST_CFG)
            sv_ex_loc_nl = r4.apply_unstructured_scale(Wt_loc, mesh["areas"], qnt["zvm_nl_ex"], ELAST_CFG)
            sv_jha_op = r4.apply_unstructured_scale(Wt_loc, mesh["areas"], qnt_jha["zvm_nl_3"], ELAST_CFG)

            vt_arms = {
                "Uniform-CP": (qnt["vm_hat_tri"], ones_t),
                "BR/Verfurth FEM + CP": (qnt["vm_hat_tri"], sv_br),
                "Zienkiewicz-Zhu + CP": (qnt["vm_hat_tri"], sv_zz),
                "Jha Corrector + Unif-CP": (vm_t_jha, ones_t),
                "Jha Corrector + OpRes-CP": (vm_t_jha, sv_jha_op),
                "5-Ens. (same center)": (qnt["vm_hat_tri"], vm_t_ens_std),
                "5-Ens. (mean center)": (vm_t_ens_mean, vm_t_ens_std),
                "Unsigned Vector SA-AMG-V2": (qnt["vm_hat_tri"], sv_uns),
                "OpRes-CP (2-mode Fixed-l + NL-Diff)": (qnt["vm_hat_tri"], sv_2m_fix),
                "OpRes-CP (3-RBM Fixed-l + Gateaux)": (qnt["vm_hat_tri"], sv_3m_fix_lin),
                "OpRes-CP (3-RBM Local-h + Gateaux)": (qnt["vm_hat_tri"], sv_3m_loc_lin),
                "OpRes-CP (3-RBM Local-h + NL-Diff)": (qnt["vm_hat_tri"], sv_3m_loc_nl),
                "OpRes-CP (Exact K^-1, Local-h + NL-Diff)": (qnt["vm_hat_tri"], sv_ex_loc_nl),
            }

            # Continuous nodal recovered von Mises arms
            ones_vn = np.ones_like(vm_n_true)
            sn_br = r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["br_node"], ELAST_CFG)
            sn_zz = r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["zz_node"], ELAST_CFG)
            sn_uns = r4.apply_unstructured_scale(Wn_loc_vm, mesh["nodal_area"], qnt["zn_uns"], ELAST_CFG)
            sn_3m_fix_lin = r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["zn_lin_3"], ELAST_CFG)
            sn_3m_loc_nl = r4.apply_unstructured_scale(Wn_loc_vm, mesh["nodal_area"], qnt["zn_nl_3"], ELAST_CFG)
            sn_ex_loc_nl = r4.apply_unstructured_scale(Wn_loc_vm, mesh["nodal_area"], qnt["zn_nl_ex"], ELAST_CFG)
            sn_jha_op = r4.apply_unstructured_scale(Wn_loc_vm, mesh["nodal_area"], qnt_jha["zn_nl_3"], ELAST_CFG)

            vn_arms = {
                "Uniform-CP": (qnt["vm_hat_n"], ones_vn),
                "BR/Verfurth FEM + CP": (qnt["vm_hat_n"], sn_br),
                "Zienkiewicz-Zhu + CP": (qnt["vm_hat_n"], sn_zz),
                "Jha Corrector + Unif-CP": (vm_n_jha, ones_vn),
                "Jha Corrector + OpRes-CP": (vm_n_jha, sn_jha_op),
                "5-Ens. (same center)": (qnt["vm_hat_n"], vm_n_ens_std),
                "5-Ens. (mean center)": (vm_n_ens_mean, vm_n_ens_std),
                "Unsigned Vector SA-AMG-V2": (qnt["vm_hat_n"], sn_uns),
                "OpRes-CP (3-RBM Fixed-l + Gateaux)": (qnt["vm_hat_n"], sn_3m_fix_lin),
                "OpRes-CP (3-RBM Local-h + NL-Diff)": (qnt["vm_hat_n"], sn_3m_loc_nl),
                "OpRes-CP (Exact K^-1, Local-h + NL-Diff)": (qnt["vm_hat_n"], sn_ex_loc_nl),
            }

            def _rl2(c, y, free_dof=None):
                if free_dof is not None:
                    df = (c - y).reshape(n, -1)[:, free_dof]
                    dn = y.reshape(n, -1)[:, free_dof]
                else:
                    df = (c - y).reshape(n, -1)
                    dn = y.reshape(n, -1)
                return float((np.linalg.norm(df, axis=1) / np.maximum(np.linalg.norm(dn, axis=1), 1e-12)).mean())

            pt_err = {
                "single_disp_rel_l2": _rl2(p_single, u_true, masks["free_dof_eval"]),
                "ens_mean_disp_rel_l2": _rl2(p_ens_mean, u_true, masks["free_dof_eval"]),
                "jha_disp_rel_l2": _rl2(u_jha, u_true, masks["free_dof_eval"]),
                "single_vm_tri_rel_l2": _rl2(qnt["vm_hat_tri"], vm_t_true),
                "jha_vm_tri_rel_l2": _rl2(vm_t_jha, vm_t_true),
                "single_vm_nodal_rel_l2": _rl2(qnt["vm_hat_n"], vm_n_true),
                "jha_vm_nodal_rel_l2": _rl2(vm_n_jha, vm_n_true),
            }

            e_disp = (p_single - u_true).reshape(n, -1)[:, masks["free_dof_eval"]]
            z_disp = qnt["Z_3"].reshape(n, -1)[:, masks["free_dof_eval"]]
            s_disp = sd_3m_loc.reshape(n, -1)[:, masks["free_dof_eval"]]
            e_vm_t = qnt["vm_hat_tri"] - vm_t_true
            e_vm_n = qnt["vm_hat_n"] - vm_n_true

            fidelity = {
                "disp_3rbm_signed": compute_signed_recovery(z_disp, e_disp),
                "disp_opres_loc_scale": compute_scale_metrics(np.abs(e_disp), s_disp),
                "disp_opres_fix_scale": compute_scale_metrics(np.abs(e_disp), sd_3m_fix.reshape(n, -1)[:, masks["free_dof_eval"]]),
                "disp_ens_scale": compute_scale_metrics(np.abs(e_disp), p_ens_std.reshape(n, -1)[:, masks["free_dof_eval"]]),
                "vm_tri_nl_signed": compute_signed_recovery(qnt["zvm_nl_3"], e_vm_t),
                "vm_tri_lin_signed": compute_signed_recovery(qnt["zvm_lin_3"], e_vm_t),
                "vm_tri_opres_loc_nl": compute_scale_metrics(np.abs(e_vm_t), sv_3m_loc_nl),
                "vm_tri_opres_fix_lin": compute_scale_metrics(np.abs(e_vm_t), sv_3m_fix_lin),
                "vm_tri_ens_scale": compute_scale_metrics(np.abs(e_vm_t), vm_t_ens_std),
                "vm_nodal_nl_signed": compute_signed_recovery(qnt["zn_nl_3"], e_vm_n),
                "vm_nodal_opres_loc_nl": compute_scale_metrics(np.abs(e_vm_n), sn_3m_loc_nl),
                "vm_nodal_ens_scale": compute_scale_metrics(np.abs(e_vm_n), vm_n_ens_std),
            }

            return d, mesh, masks, u_true, vm_t_true, vm_n_true, d_arms, vt_arms, vn_arms, pt_err, fidelity

        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_worker_v5,
            initargs=(mesh_c, mesh_f, v2t_c, v2t_f, B0_c, B0_f, ELAST_CFG),
        ) as pool:
            cal_sp = _build_split(pool, "cal", use_fine=False)
            id_sp = _build_split(pool, "id", use_fine=False)
            fine_sp = _build_split(pool, "paired", use_fine=True)
            ood_sp = _build_split(pool, "ood", use_fine=False)

        # Calibrate on Cal=400
        _, _, cal_masks, cal_u, cal_vmt, cal_vmn, cal_d_arms, cal_vt_arms, cal_vn_arms, _, _ = cal_sp
        q_d = {
            m: quantile((np.abs(cal_d_arms[m][0] - cal_u).reshape(len(cal_u), -1)[:, cal_masks["free_dof_eval"]] /
                         np.maximum(cal_d_arms[m][1].reshape(len(cal_u), -1)[:, cal_masks["free_dof_eval"]], 1e-12)).max(axis=1), 0.10)
            for m in disp_methods
        }
        q_vt = {
            m: quantile((np.abs(cal_vt_arms[m][0] - cal_vmt) / np.maximum(cal_vt_arms[m][1], 1e-12)).max(axis=1), 0.10)
            for m in vm_elem_methods
        }
        q_vn = {
            m: quantile((np.abs(cal_vn_arms[m][0] - cal_vmn) / np.maximum(cal_vn_arms[m][1], 1e-12)).max(axis=1), 0.10)
            for m in vm_nodal_methods
        }

        # Save seed-42 visualization cache for fig10 (both ID coarse and Paired fine)
        if seed == 42:
            d_raw_id, _, _, _, vmt_id, _, _, vt_id, _, _, _ = id_sp
            d_raw_fn, _, _, _, vmt_fn, _, _, vt_fn, _, _, _ = fine_sp
            ch_id, sc_id = vt_id["OpRes-CP (3-RBM Local-h + NL-Diff)"]
            ch_fn, sc_fn = vt_fn["OpRes-CP (3-RBM Local-h + NL-Diff)"]
            q42_vmt = q_vt["OpRes-CP (3-RBM Local-h + NL-Diff)"]
            np.savez(
                OUT / "elasticity_example_s42_v5.npz",
                pts_c=mesh_c["pts"], tris_c=mesh_c["tris"],
                vm_true_c=vmt_id[0], vm_hat_c=ch_id[0],
                vm_err_c=np.abs(ch_id[0] - vmt_id[0]), vm_opres_width_c=(2.0 * q42_vmt * sc_id[0]),
                pts_f=mesh_f["pts"], tris_f=mesh_f["tris"],
                vm_true_f=vmt_fn[0], vm_hat_f=ch_fn[0],
                vm_err_f=np.abs(ch_fn[0] - vmt_fn[0]), vm_opres_width_f=(2.0 * q42_vmt * sc_fn[0]),
            )

        seed_splits = {}
        for sp_key, sp_pkg in (("id", id_sp), ("fine_paired", fine_sp), ("ood_lame", ood_sp)):
            _, _, sp_masks, y_u, y_vmt, y_vmn, sp_d_arms, sp_vt_arms, sp_vn_arms, pt_err, fidelity = sp_pkg
            d_res = {}
            for m in disp_methods:
                c, s = sp_d_arms[m]
                met, cv, av, mv = _eval_band_detailed(np.abs(c - y_u), s, sp_masks["w_free_dof"], q_d[m],
                                                      eval_mask=sp_masks["free_dof_eval"], hole_mask=sp_masks["hole_dof_eval"])
                d_res[m] = met
                boot_buf[sp_key]["displacement"][m]["cov"].append(cv)
                boot_buf[sp_key]["displacement"][m]["act"].append(av)
                boot_buf[sp_key]["displacement"][m]["m90"].append(mv)
            vt_res = {}
            for m in vm_elem_methods:
                c, s = sp_vt_arms[m]
                met, cv, av, mv = _eval_band_detailed(np.abs(c - y_vmt), s, sp_masks["tri_areas"], q_vt[m],
                                                      eval_mask=None, hole_mask=sp_masks["hole_t"])
                vt_res[m] = met
                boot_buf[sp_key]["von_mises_elem"][m]["cov"].append(cv)
                boot_buf[sp_key]["von_mises_elem"][m]["act"].append(av)
                boot_buf[sp_key]["von_mises_elem"][m]["m90"].append(mv)
            vn_res = {}
            for m in vm_nodal_methods:
                c, s = sp_vn_arms[m]
                met, cv, av, mv = _eval_band_detailed(np.abs(c - y_vmn), s, sp_masks["nodal_area"], q_vn[m],
                                                      eval_mask=None, hole_mask=sp_masks["hole_n"])
                vn_res[m] = met
                boot_buf[sp_key]["von_mises_nodal"][m]["cov"].append(cv)
                boot_buf[sp_key]["von_mises_nodal"][m]["act"].append(av)
                boot_buf[sp_key]["von_mises_nodal"][m]["m90"].append(mv)
            seed_splits[sp_key] = {
                "point_error": pt_err,
                "fidelity": fidelity,
                "displacement": d_res,
                "von_mises_elem": vt_res,
                "von_mises_nodal": vn_res,
            }

        # Energy contraction & kappa audit on 20 fields/split (2-mode vs 3-mode RBM)
        contr = {}
        for sp_key, sp_pkg, use_f in (("id", id_sp, False), ("fine_paired", fine_sp, True), ("ood_lame", ood_sp, False)):
            d_raw = sp_pkg[0]
            mesh_u = mesh_f if use_f else mesh_c
            B0_u = B0_f if use_f else B0_c
            e2_vals, e3_vals, k3_vals = [], [], []
            rng_pi = np.random.default_rng(np.random.SeedSequence([seed, 9699, int(use_f)]))
            for i in range(20):
                _, mu_t, lam_t = r4.case_lame_on_mesh(mesh_u, d_raw["w"][i].astype(np.float64), float(d_raw["nu"][i]), ELAST_CFG)
                K_ff = r4.assemble_stiffness_csc(mesh_u, mu_t, lam_t)
                init = rng_pi.normal(size=K_ff.shape[0])
                lv3 = build_vector_sa_amg_3rbm(K_ff, B0_u)
                e3_vals.append(r4.power_iter_energy_vector(K_ff, lambda r: lift_vector_amg_v2_3rbm(lv3, r, cycles=2, nu=2), init))
                _, _, k3 = lanczos_mk_spectrum(K_ff, lambda r: vector_amg_vcycle_b(lv3, r, idx=0, nu=2), steps=55)
                k3_vals.append(k3)
                lv2 = r4.build_vector_sa_amg(K_ff)
                e2_vals.append(r4.power_iter_energy_vector(K_ff, lambda r: r4.lift_vector_amg_v2(lv2, r, cycles=2, nu=2), init))
            contr[sp_key] = {
                "mode3_energy_mean": float(np.mean(e3_vals)),
                "mode3_energy_max": float(np.max(e3_vals)),
                "mode3_frac_lt_1": float(np.mean([v < 1.0 for v in e3_vals])),
                "mode3_kappa_mean": float(np.mean(k3_vals)),
                "mode2_energy_mean": float(np.mean(e2_vals)),
                "mode2_energy_max": float(np.max(e2_vals)),
            }

        # Detailed Stage-by-Stage & Fixed-Material Amortized Timing Breakdown (20 cases on T_c & T_f)
        timings = {}
        for t_lbl, d_raw, mesh_u, B0_u, Wn_u, Wt_u in (
            ("coarse", id_sp[0], mesh_c, B0_c, W_node_loc_d_c, W_tri_loc_c),
            ("fine", fine_sp[0], mesh_f, B0_f, W_node_loc_d_f, W_tri_loc_f),
        ):
            t_nn1, t_nn5, t_fem_full, t_spmv_res, t_setup3, t_solve3, t_env_nl, t_orac = [], [], [], [], [], [], [], []
            t_tot_var, t_tot_fix = [], []
            t_feat_u = torch.from_numpy(r4.trunk_features(mesh_u["pts"])).to(device)
            x_coord_u = torch.from_numpy(mesh_u["pts"][:, 0].astype(np.float32)).to(device)
            _ = r4.predict_deeponet(models[0], d_raw["branch"][:1], mesh_u, device, batch=1)
            # Warmup fixed K_ff & lv3 for fixed-material amortized check
            _, mu_w, lam_w = r4.case_lame_on_mesh(mesh_u, d_raw["w"][0].astype(np.float64), float(d_raw["nu"][0]), ELAST_CFG)
            K_w = r4.assemble_stiffness_csc(mesh_u, mu_w, lam_w)
            lv_w = build_vector_sa_amg_3rbm(K_w, B0_u)
            _ = lift_vector_amg_v2_3rbm(lv_w, np.ones(mesh_u["n_free_dofs"]), cycles=2, nu=2)
            if torch.cuda.is_available():
                torch.cuda.synchronize(device)

            for i in range(20):
                bi = torch.from_numpy(d_raw["branch"][i:i + 1]).to(device)
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                t0 = perf_counter_ns()
                with torch.inference_mode():
                    u_p = models[0](bi, t_feat_u, x_coord_u)[0].cpu().numpy().astype(np.float64)
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                tn1 = (perf_counter_ns() - t0) / 1e6
                t_nn1.append(tn1)

                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                t0 = perf_counter_ns()
                with torch.inference_mode():
                    for m in models:
                        _ = m(bi, t_feat_u, x_coord_u).cpu().numpy()
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                t_nn5.append((perf_counter_ns() - t0) / 1e6)

                w_i, nu_i = d_raw["w"][i].astype(np.float64), float(d_raw["nu"][i])
                tx_i, ty_i = d_raw["tx_c"][i].astype(np.float64), d_raw["ty_c"][i].astype(np.float64)
                t0 = perf_counter_ns()
                _, mu_t, lam_t = r4.case_lame_on_mesh(mesh_u, w_i, nu_i, ELAST_CFG)
                K_ff = r4.assemble_stiffness_csc(mesh_u, mu_t, lam_t)
                F_g = r4.assemble_rhs_right_traction(mesh_u, tx_i, ty_i)
                r_f = (r4.assemble_full_k_matvec(mesh_u, mu_t, lam_t, u_p) - F_g)[mesh_u["free_dofs"]]
                tfem = (perf_counter_ns() - t0) / 1e6
                t_fem_full.append(tfem)

                # Fixed-material residual only: prebuilt K_ff @ u_f - F_f (plus right-edge load)
                u_free = u_p.reshape(-1)[mesh_u["free_dofs"]]
                t0 = perf_counter_ns()
                F_g2 = r4.assemble_rhs_right_traction(mesh_u, tx_i, ty_i)[mesh_u["free_dofs"]]
                _ = K_ff @ u_free - F_g2
                tspm = (perf_counter_ns() - t0) / 1e6
                t_spmv_res.append(tspm)

                t0 = perf_counter_ns()
                lv3 = build_vector_sa_amg_3rbm(K_ff, B0_u)
                tset = (perf_counter_ns() - t0) / 1e6
                t_setup3.append(tset)

                t0 = perf_counter_ns()
                z_f = lift_vector_amg_v2_3rbm(lv3, r_f, cycles=2, nu=2)
                tsol = (perf_counter_ns() - t0) / 1e6
                t_solve3.append(tsol)

                t0 = perf_counter_ns()
                _ = spsolve(K_ff, r_f)
                t_orac.append((perf_counter_ns() - t0) / 1e6)

                Z_tmp = np.zeros((mesh_u["n_pts"], 2), dtype=np.float64)
                Z_tmp.reshape(-1)[mesh_u["free_dofs"]] = z_f
                t0 = perf_counter_ns()
                sh, _ = r4.compute_element_stress_and_vm(mesh_u, u_p, mu_t, lam_t, nu_i)
                zvm = compute_nl_diff_vm_tri(mesh_u, sh, Z_tmp, mu_t, lam_t, nu_i)
                _ = r4.apply_unstructured_scale(Wn_u, mesh_u["nodal_area"], Z_tmp[None], ELAST_CFG, free_idx=mesh_u["free_nodes"])
                _ = r4.apply_unstructured_scale(Wt_u, mesh_u["areas"], zvm[None], ELAST_CFG)
                tenv = (perf_counter_ns() - t0) / 1e6
                t_env_nl.append(tenv)

                t_tot_var.append(tn1 + tfem + tset + tsol + tenv)
                t_tot_fix.append(tn1 + tspm + tsol + tenv)

            timings[t_lbl] = {
                "single_deeponet_gpu_ms": float(np.median(t_nn1)),
                "ensemble_5_gpu_ms": float(np.median(t_nn5)),
                "fem_assembly_res_cpu_ms": float(np.median(t_fem_full)),
                "fixed_mat_spmv_res_cpu_ms": float(np.median(t_spmv_res)),
                "amg_setup_3rbm_cpu_ms": float(np.median(t_setup3)),
                "amg_solve_3rbm_cpu_ms": float(np.median(t_solve3)),
                "env_nldiff_cpu_ms": float(np.median(t_env_nl)),
                "exact_spsolve_cpu_ms": float(np.median(t_orac)),
                "per_case_varying_mat_total_ms": float(np.median(t_tot_var)),
                "fixed_mat_amortized_total_ms": float(np.median(t_tot_fix)),
            }

        per_seed[str(seed)] = {
            "train_time_single_s": float(train_times[0]),
            "train_time_ens5_s": float(sum(train_times)),
            "val_rel_l2_single": float(val_errs[0]),
            "splits": seed_splits,
            "energy_contraction": contr,
            "timings": timings,
        }

        d_id_op = seed_splits["id"]["displacement"]["OpRes-CP (3-RBM Local-h)"]
        d_fn_op = seed_splits["fine_paired"]["displacement"]["OpRes-CP (3-RBM Local-h)"]
        v_id_op = seed_splits["id"]["von_mises_elem"]["OpRes-CP (3-RBM Local-h + NL-Diff)"]
        v_fn_op = seed_splits["fine_paired"]["von_mises_elem"]["OpRes-CP (3-RBM Local-h + NL-Diff)"]
        vn_fn_op = seed_splits["fine_paired"]["von_mises_nodal"]["OpRes-CP (3-RBM Local-h + NL-Diff)"]
        print(f"  seed={seed} | ID Disp={100*d_id_op['coverage']:.1f}%/{d_id_op['matched90_width']:.4f}, Fine Disp={100*d_fn_op['coverage']:.1f}% | "
              f"ID vM(tri)={100*v_id_op['coverage']:.1f}%/{v_id_op['matched90_width']:.3f}, Fine vM(tri)={100*v_fn_op['coverage']:.1f}%, "
              f"Fine vM(nodal)={100*vn_fn_op['coverage']:.1f}% | ||I-BK||_K(ID/OOD)={contr['id']['mode3_energy_mean']:.3f}/{contr['ood_lame']['mode3_energy_mean']:.3f}", flush=True)

    # Aggregate 5 seeds + Paired Bootstrap CIs vs 5-Ens (mean center) & 5-Ens (same center)
    summary = {
        "train_time_single_s": _seed_stats([per_seed[str(s)]["train_time_single_s"] for s in SEEDS]),
        "train_time_ens5_s": _seed_stats([per_seed[str(s)]["train_time_ens5_s"] for s in SEEDS]),
        "splits": {},
        "energy_contraction": {},
        "timings": {},
        "bootstrap_vs_ens": {},
    }
    for sp_k in ("id", "fine_paired", "ood_lame"):
        summary["energy_contraction"][sp_k] = {
            mk: _seed_stats([per_seed[str(s)]["energy_contraction"][sp_k][mk] for s in SEEDS])
            for mk in per_seed[str(SEEDS[0])]["energy_contraction"][sp_k]
        }
        sp_sum = {"point_error": {}, "fidelity": {}, "displacement": {}, "von_mises_elem": {}, "von_mises_nodal": {}}
        for pk in per_seed[str(SEEDS[0])]["splits"][sp_k]["point_error"]:
            sp_sum["point_error"][pk] = _seed_stats([per_seed[str(s)]["splits"][sp_k]["point_error"][pk] for s in SEEDS])
        for fk, fdict in per_seed[str(SEEDS[0])]["splits"][sp_k]["fidelity"].items():
            sp_sum["fidelity"][fk] = {mk: _seed_stats([per_seed[str(s)]["splits"][sp_k]["fidelity"][fk][mk] for s in SEEDS]) for mk in fdict}
        for kind, mlist in (("displacement", disp_methods), ("von_mises_elem", vm_elem_methods), ("von_mises_nodal", vm_nodal_methods)):
            for mname in mlist:
                mkeys = list(per_seed[str(SEEDS[0])]["splits"][sp_k][kind][mname].keys())
                sp_sum[kind][mname] = {mk: _seed_stats([per_seed[str(s)]["splits"][sp_k][kind][mname][mk] for s in SEEDS]) for mk in mkeys}
        summary["splits"][sp_k] = sp_sum

        # Compute 2000-resample paired bootstrap CIs for key OpRes-CP arms vs 5-Ens (mean) and 5-Ens (same)
        boot_sp = {}
        op_map = {
            "displacement": "OpRes-CP (3-RBM Local-h)",
            "von_mises_elem": "OpRes-CP (3-RBM Local-h + NL-Diff)",
            "von_mises_nodal": "OpRes-CP (3-RBM Local-h + NL-Diff)",
        }
        for kind, op_name in op_map.items():
            boot_sp[kind] = {}
            for ens_ref in ("5-Ens. (mean center)", "5-Ens. (same center)"):
                boot_sp[kind][ens_ref] = {
                    "m90_ratio_ens_over_opres": paired_bootstrap_ci(boot_buf[sp_k][kind][ens_ref]["m90"], boot_buf[sp_k][kind][op_name]["m90"], mode="ratio"),
                    "act_ratio_ens_over_opres": paired_bootstrap_ci(boot_buf[sp_k][kind][ens_ref]["act"], boot_buf[sp_k][kind][op_name]["act"], mode="ratio"),
                    "cov_diff_opres_minus_ens": paired_bootstrap_ci(boot_buf[sp_k][kind][op_name]["cov"], boot_buf[sp_k][kind][ens_ref]["cov"], mode="diff"),
                }
        summary["bootstrap_vs_ens"][sp_k] = boot_sp

    for t_lbl in ("coarse", "fine"):
        summary["timings"][t_lbl] = {
            mk: _seed_stats([per_seed[str(s)]["timings"][t_lbl][mk] for s in SEEDS])
            for mk in per_seed[str(SEEDS[0])]["timings"][t_lbl]
        }

    out = {
        "seeds": list(SEEDS),
        "elapsed_s": perf_counter() - t_all,
        "hardware": {"cpu": cpu_str, "gpu": gpu_str},
        "config": ELAST_CFG,
        "val_tuning_seed42": {"l_phys_curve": val_lphys_curve, "local_h_ch_curve": val_ch_curve},
        "unit_checks": unit_res,
        "operator_ablations": op_ablations,
        "meshes": {
            "coarse": {k: mesh_c[k] for k in ("n_pts", "n_tri", "n_free_nodes", "n_free_dofs", "min_angle_deg", "mean_min_angle_deg")},
            "fine": {k: mesh_f[k] for k in ("n_pts", "n_tri", "n_free_nodes", "n_free_dofs", "min_angle_deg", "mean_min_angle_deg")},
        },
        "summary": summary,
        "per_seed": per_seed,
    }
    path = OUT / "task2_elasticity_v5.json"
    path.write_text(json.dumps(finite_json(out), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Rev5 Elasticity v5] Done in {out['elapsed_s']:.1f}s -> {path}", flush=True)
    return out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit-only", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.unit_only:
        mc = r4.build_perforated_plate_mesh(0.0165, 0.037, n_edge=30, n_hole=76, smooth_iters=26, verify=True)
        unit_res = unit_test_rev5(mc)
        abl = run_2mode_vs_3mode_and_cantilever(mc)
        print("[Unit + Operator Ablation Complete]")
    else:
        run_elasticity_v5(workers=args.workers)
