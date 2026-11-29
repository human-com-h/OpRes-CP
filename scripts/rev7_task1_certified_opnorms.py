"""Revision v7 Task 2 (P0 Exact Numerical Linear Algebra Certification):
Eliminate stochastic `onenormest` lower-bound estimates and the c>=0.01 clipping bug.
Explicitly assemble exact full matrices T = B_h A_h in R^{m x m} and compute:
  1) Exact l_inf -> l_inf induced norm via exact analytical row-sum identity:
       ||c T - I||_{inf->inf} = max_i (|c T_ii - 1| + c sum_{j!=i} |T_ij|);
     exact analytical degeneracy test: delta_proj^{inf} = 1.0 iff min_i (T_ii - s_i) <= 0.
  2) A-posteriori Cholesky-Weyl certified upper bound for L^2_w -> L^2_w:
       ||G(c)||_{2->2} <= mu * sqrt(1 + ||(I - mu^-2 H_sym) - L L^T||_F).
  3) A-posteriori Cholesky-Weyl certified upper bound for A_h energy norm:
       ||I - c B_h A_h||_{A_h} <= mu * sqrt(1 + ||F_sym - L_F L_F^T||_F / alpha_cert).
  4) Non-degenerate joint (2, inf) projective defect delta_proj^{(2, inf)} <= 1.000.

Evaluates 5 formal seeds [42, 137, 314, 271, 811], 5 operators per seed (25 instances/group) across:
  - Darcy 64^2 ID (Liouville DST-II & AMG-V2)
  - Darcy 64^2 OOD-B (Liouville DST-II & AMG-V2)
  - L-shape 64^2 ID (AMG-V2)
  - 2D Elasticity T_c ID (2-Mode SA-AMG V2, 3-RBM SA-AMG V2, 3-RBM SA-AMG V3)
  - 2D Elasticity T_c OOD-Lame (2-Mode SA-AMG V2, 3-RBM SA-AMG V2, 3-RBM SA-AMG V3)

Uses multi-threaded NumPy/SciPy BLAS (without OPENBLAS_NUM_THREADS=1 throttling) plus sparse-dense
products and matrix-free search before final Cholesky-Weyl certification.
Strictly zero retraining; carries forward prop3_summary from Revision v5.
Outputs written to results/phase3_revision_v7/task1_certified_opnorms.json.
"""

import json
import math
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))

from numba import njit
import numpy as np
from scipy.fft import dstn, idstn
from scipy.linalg import cholesky, svdvals
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import splu

from darcy_data import apply_operator as darcy_apply_op, coefficient as darcy_coeff
from darcy_day15 import arrays
from darcy_day15_ops import lift as darcy_lift
from darcy_phase0_eval import cell_spectrum
from phase3_common import finite_json
import phase3_p2_lshape_amg as lsh
from phase3_summarize import SEEDS, stat
from rev2_task1_fidelity import build_rect_amg_hierarchy, build_rect_fvm_level0
import rev4_task1_elasticity_fem as r4
import rev5_task2_elasticity_v5 as r5e


OUT = Path("results/phase3_revision_v7")
REV_CACHE = Path("results/phase3_revision/cache")
LSHAPE_ROOT = Path("results/phase3_p2/lshape_darcy")
V4_ELAST = Path("results/phase3_revision_v4/cache/elasticity")
R5_T1 = Path("results/phase3_revision_v5/task1_theory_bridge.json")


def _seed_stats(values):
    _, avg, sd, lo, hi = stat(values)
    return {
        "mean": float(avg),
        "sd": float(sd),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "max": float(np.max(values)),
        "min": float(np.min(values)),
        "per_seed": {str(s): float(v) for s, v in zip(SEEDS, values)},
    }


# ---------------------------------------------------------------------------
# 1. Exact Batch / Full-Matrix Operator Assembly Helpers
# ---------------------------------------------------------------------------

@njit(cache=True)
def _rb_gs_inplace_batch(n, tx, ty, inv_diag, u, b, parity):
    """Zero-copy Numba in-place Red-Black GS step for u, b of shape (B, n, n)."""
    B = u.shape[0]
    for bi in range(B):
        for i in range(n):
            j_start = (i + parity) & 1
            for j in range(j_start, n, 2):
                rhs = b[bi, i, j]
                if j > 0:
                    rhs += tx[i, j - 1] * u[bi, i, j - 1]
                if j + 1 < n:
                    rhs += tx[i, j] * u[bi, i, j + 1]
                if i > 0:
                    rhs += ty[i - 1, j] * u[bi, i - 1, j]
                if i + 1 < n:
                    rhs += ty[i, j] * u[bi, i + 1, j]
                u[bi, i, j] = rhs * inv_diag[i, j]


@njit(cache=True)
def _residual_flux_batch(n, diag, tx, ty, u, b):
    """Compute res = b - A_flux * u for batch (B, n, n)."""
    B = u.shape[0]
    res = np.empty_like(b)
    for bi in range(B):
        for i in range(n):
            for j in range(n):
                val = diag[i, j] * u[bi, i, j]
                if j > 0:
                    val -= tx[i, j - 1] * u[bi, i, j - 1]
                if j + 1 < n:
                    val -= tx[i, j] * u[bi, i, j + 1]
                if i > 0:
                    val -= ty[i - 1, j] * u[bi, i - 1, j]
                if i + 1 < n:
                    val -= ty[i, j] * u[bi, i + 1, j]
                res[bi, i, j] = b[bi, i, j] - val
    return res


def _amg_vcycle_batch(levels, b, idx=0, nu=2, omega_coarse=1.6):
    """Exact Numba-accelerated batched version of phase3_p2_lshape_amg.amg_vcycle."""
    lvl = levels[idx]
    if idx == len(levels) - 1:
        u = np.zeros_like(b)
        act = lvl["coarse_active"]
        if "coarse_inv" not in lvl:
            lvl["coarse_inv"] = np.linalg.inv(lvl["coarse_mat"].toarray())
        u.reshape(b.shape[0], -1)[:, act] = b.reshape(b.shape[0], -1)[:, act] @ lvl["coarse_inv"].T
        return u

    n = lvl["n"]
    tx, ty, inv_diag, diag = lvl["tx"], lvl["ty"], lvl["inv_diag"], lvl["diag"]
    u = np.zeros_like(b)
    for _ in range(nu):
        _rb_gs_inplace_batch(n, tx, ty, inv_diag, u, b, 0)  # red: (i+j)&1 == 0
        _rb_gs_inplace_batch(n, tx, ty, inv_diag, u, b, 1)  # black: (i+j)&1 == 1

    res = _residual_flux_batch(n, diag, tx, ty, u, b)

    nc = n // 2
    r_c = res.reshape(b.shape[0], nc, 2, nc, 2).sum(axis=(2, 4))
    e_c = _amg_vcycle_batch(levels, r_c, idx=idx + 1, nu=nu, omega_coarse=omega_coarse)
    e_f = np.repeat(np.repeat(e_c, 2, axis=1), 2, axis=2)
    u += omega_coarse * np.where(lvl["mask"][None, :, :], e_f, 0.0)

    for _ in range(nu):
        _rb_gs_inplace_batch(n, tx, ty, inv_diag, u, b, 1)
        _rb_gs_inplace_batch(n, tx, ty, inv_diag, u, b, 0)
    return u


def assemble_scalar_T_matrices(lvl0, levels, a, act_idx=None, include_liouville=False):
    """Assemble exact A_pde_sp (sparse) and T = B A_pde for Darcy/L-shape using sparse-dense multiply."""
    n = a.shape[-1]
    n2 = float(n * n)
    A_flux, act = lsh.assemble_sparse_flux(lvl0)
    if act_idx is not None:
        assert len(act) == len(act_idx)
    m = A_flux.shape[0]
    A_pde_sp = A_flux * n2

    # 1) AMG single V-cycle matrix M_1 on identity columns
    M1 = np.empty((m, m), dtype=np.float64)
    blk = 512
    for i0 in range(0, m, blk):
        i1 = min(i0 + blk, m)
        b_size = i1 - i0
        B = np.zeros((b_size, n, n), dtype=np.float64)
        B.reshape(b_size, -1)[np.arange(b_size), act[i0:i1]] = 1.0
        U = _amg_vcycle_batch(levels, B, idx=0, nu=2, omega_coarse=1.6)
        M1[:, i0:i1] = U.reshape(b_size, -1)[:, act].T

    # Sparse-dense product since A_flux is symmetric: M1 @ A_flux = (A_flux @ M1.T).T
    M1_A = (A_flux @ M1.T).T
    E1 = -M1_A
    E1[np.arange(m), np.arange(m)] += 1.0
    E2 = E1 @ E1
    T_amg_v2 = -E2
    T_amg_v2[np.arange(m), np.arange(m)] += 1.0
    del M1, M1_A, E1, E2

    out = {"A_pde_sp": A_pde_sp, "T_amg_v2": T_amg_v2}

    if include_liouville:
        assert m == n * n
        eig, _ = cell_spectrum(n)
        inv_sqrt = (1.0 / np.sqrt(a)).astype(np.float64)
        A_dense = A_pde_sp.toarray()
        X = (A_dense * inv_sqrt.ravel()[None, :]).reshape(m, n, n)
        Y = idstn(dstn(X, type=2, norm="ortho", axes=(1, 2)) / eig[None, :, :],
                  type=2, norm="ortho", axes=(1, 2)) * inv_sqrt[None, :, :]
        out["T_liouv"] = np.ascontiguousarray(Y.reshape(m, m).T)
    return out


@njit(cache=True)
def _block_gs_sweep_b_batch(n_blk, b, indptr, indices, data, d_inv, X, RHS, forward):
    """Batched forward/backward b x b block Gauss-Seidel on X, RHS of shape (m, batch)."""
    nb = X.shape[1]
    for idx in range(n_blk):
        i = idx if forward else (n_blk - 1 - idx)
        r0 = b * i
        r1 = r0 + b
        if b == 2:
            for col in range(nb):
                v0 = RHS[r0, col]
                v1 = RHS[r0 + 1, col]
                for k in range(indptr[r0], indptr[r0 + 1]):
                    c = indices[k]
                    if c < r0 or c >= r1:
                        v0 -= data[k] * X[c, col]
                for k in range(indptr[r0 + 1], indptr[r0 + 2]):
                    c = indices[k]
                    if c < r0 or c >= r1:
                        v1 -= data[k] * X[c, col]
                X[r0, col] = d_inv[i, 0, 0] * v0 + d_inv[i, 0, 1] * v1
                X[r0 + 1, col] = d_inv[i, 1, 0] * v0 + d_inv[i, 1, 1] * v1
        else:
            for col in range(nb):
                v0 = RHS[r0, col]
                v1 = RHS[r0 + 1, col]
                v2 = RHS[r0 + 2, col]
                for k in range(indptr[r0], indptr[r0 + 1]):
                    c = indices[k]
                    if c < r0 or c >= r1:
                        v0 -= data[k] * X[c, col]
                for k in range(indptr[r0 + 1], indptr[r0 + 2]):
                    c = indices[k]
                    if c < r0 or c >= r1:
                        v1 -= data[k] * X[c, col]
                for k in range(indptr[r0 + 2], indptr[r0 + 3]):
                    c = indices[k]
                    if c < r0 or c >= r1:
                        v2 -= data[k] * X[c, col]
                X[r0, col] = d_inv[i, 0, 0] * v0 + d_inv[i, 0, 1] * v1 + d_inv[i, 0, 2] * v2
                X[r0 + 1, col] = d_inv[i, 1, 0] * v0 + d_inv[i, 1, 1] * v1 + d_inv[i, 1, 2] * v2
                X[r0 + 2, col] = d_inv[i, 2, 0] * v0 + d_inv[i, 2, 1] * v1 + d_inv[i, 2, 2] * v2


def _vector_amg_vcycle_batch(levels, RHS, idx=0, nu=2, default_b=2):
    """Exact batched version of vector_amg_vcycle / vector_amg_vcycle_b."""
    lvl = levels[idx]
    if idx == len(levels) - 1:
        if "K_inv" not in lvl:
            lvl["K_inv"] = np.linalg.inv(lvl["K_csc"].toarray())
        return lvl["K_inv"] @ RHS

    b_sz = lvl.get("b", default_b)
    n_blk = lvl.get("n_blk", lvl.get("n_nodes"))
    X = np.zeros_like(RHS)
    indptr, indices, data, d_inv = lvl["indptr"], lvl["indices"], lvl["data"], lvl["d_inv"]
    for _ in range(nu):
        _block_gs_sweep_b_batch(n_blk, b_sz, indptr, indices, data, d_inv, X, RHS, True)
    R = RHS - lvl["K"] @ X
    R_c = lvl["PT"] @ R
    E_c = _vector_amg_vcycle_batch(levels, R_c, idx=idx + 1, nu=nu, default_b=default_b)
    X = X + lvl["P"] @ E_c
    for _ in range(nu):
        _block_gs_sweep_b_batch(n_blk, b_sz, indptr, indices, data, d_inv, X, RHS, False)
    return X


def assemble_elasticity_T_matrices(K_ff, B0):
    """Assemble exact T = B_h K_h for 2-mode V2, 3-RBM V2, and 3-RBM V3."""
    m = K_ff.shape[0]
    I_m = np.eye(m, dtype=np.float64)

    lv2 = r4.build_vector_sa_amg(K_ff)
    M1_2 = _vector_amg_vcycle_batch(lv2, I_m, idx=0, nu=2, default_b=2)
    E1_2 = -(K_ff @ M1_2.T).T
    E1_2[np.arange(m), np.arange(m)] += 1.0
    T_mode2_v2 = -(E1_2 @ E1_2)
    T_mode2_v2[np.arange(m), np.arange(m)] += 1.0

    lv3 = r5e.build_vector_sa_amg_3rbm(K_ff, B0)
    M1_3 = _vector_amg_vcycle_batch(lv3, I_m, idx=0, nu=2, default_b=3)
    E1_3 = -(K_ff @ M1_3.T).T
    E1_3[np.arange(m), np.arange(m)] += 1.0
    E2_3 = E1_3 @ E1_3
    E3_3 = E2_3 @ E1_3
    T_3rbm_v2 = -E2_3
    T_3rbm_v2[np.arange(m), np.arange(m)] += 1.0
    T_3rbm_v3 = -E3_3
    T_3rbm_v3[np.arange(m), np.arange(m)] += 1.0
    return {
        "mode2_v2": T_mode2_v2,
        "mode3_v2": T_3rbm_v2,
        "mode3_v3": T_3rbm_v3,
    }


# ---------------------------------------------------------------------------
# 2. Full-Reorthogonalized Lanczos Search + Cholesky-Weyl Certified Upper Bounds
# ---------------------------------------------------------------------------

def _lanczos_sym_maxeig(matvec, m, init_vec, steps=32):
    """Full-reorthogonalized symmetric Lanczos for lambda_max of PSD operator."""
    k = min(steps, m)
    Q = np.zeros((k, m), dtype=np.float64)
    q = init_vec.copy()
    q /= max(float(np.linalg.norm(q)), 1e-30)
    Q[0] = q
    alphas = np.zeros(k, dtype=np.float64)
    betas = np.zeros(max(k - 1, 1), dtype=np.float64)
    eff = k
    for j in range(k):
        w = matvec(Q[j])
        aj = float(np.dot(Q[j], w))
        alphas[j] = aj
        w = w - Q[:j + 1].T @ (Q[:j + 1] @ w)
        w = w - Q[:j + 1].T @ (Q[:j + 1] @ w)
        bn = float(np.linalg.norm(w))
        if bn <= 1e-13 * max(abs(aj), 1.0):
            eff = j + 1
            break
        if j < k - 1:
            betas[j] = bn
            Q[j + 1] = w / bn
    T = np.diag(alphas[:eff])
    if eff > 1:
        off = betas[:eff - 1]
        T = T + np.diag(off, 1) + np.diag(off, -1)
    return max(float(np.linalg.eigvalsh(T)[-1]), 0.0)


def _lanczos_g_c(T_tilde, T_tilde_T, c, init_vec, steps=28):
    def _mv(v):
        gv = c * (T_tilde @ v) - v
        return c * (T_tilde_T @ gv) - gv
    return math.sqrt(_lanczos_sym_maxeig(_mv, T_tilde.shape[0], init_vec, steps=steps))


def _lanczos_gen_energy_maxeig(A_hat_sp, lu_A_hat, P_matvec, m, init_vec, steps=32):
    """Full A_hat-reorthogonalized generalized Lanczos for lambda_max(A_hat^-1 P)."""
    k = min(steps, m)
    Q = np.zeros((k, m), dtype=np.float64)
    AQ = np.zeros((k, m), dtype=np.float64)
    v = init_vec.copy()
    av = A_hat_sp @ v
    nrm = math.sqrt(max(float(np.dot(v, av)), 1e-30))
    Q[0] = v / nrm
    AQ[0] = av / nrm
    alphas = np.zeros(k, dtype=np.float64)
    betas = np.zeros(max(k - 1, 1), dtype=np.float64)
    eff = k
    for j in range(k):
        pv = P_matvec(Q[j])
        w = lu_A_hat.solve(pv)
        aj = float(np.dot(Q[j], pv))
        alphas[j] = aj
        # Double CGS A_hat-reorthogonalization
        coeffs = AQ[:j + 1] @ w
        w = w - coeffs @ Q[:j + 1]
        coeffs2 = AQ[:j + 1] @ w
        w = w - coeffs2 @ Q[:j + 1]
        aw = A_hat_sp @ w
        bn = math.sqrt(max(float(np.dot(w, aw)), 0.0))
        if bn <= 1e-13 * max(abs(aj), 1.0):
            eff = j + 1
            break
        if j < k - 1:
            betas[j] = bn
            Q[j + 1] = w / bn
            AQ[j + 1] = aw / bn
    T = np.diag(alphas[:eff])
    if eff > 1:
        off = betas[:eff - 1]
        T = T + np.diag(off, 1) + np.diag(off, -1)
    return max(float(np.linalg.eigvalsh(T)[-1]), 0.0)


def _lanczos_energy_c(A_hat_sp, lu_A_hat, T_hat, T_hat_T, c, init_vec, steps=28):
    def _pmv(v):
        ev = v - c * (T_hat @ v)
        a_ev = A_hat_sp @ ev
        return a_ev - c * (T_hat_T @ a_ev)
    return math.sqrt(_lanczos_gen_energy_maxeig(A_hat_sp, lu_A_hat, _pmv, T_hat.shape[0], init_vec, steps=steps))


def certify_spd_norm_cholesky_weyl(H_sym, sigma_est):
    """Given symmetric PSD H = G^T G and sigma_est ~ ||G||_2,
    verify M = I - mu^-2 * H_sym = L L^T cleanly and return Weyl certified upper bound.
    """
    m = H_sym.shape[0]
    sigma_est = max(float(sigma_est), 1e-15)
    I_m = np.eye(m, dtype=np.float64)

    def _try_chol(mu_val):
        M = I_m - (1.0 / (mu_val * mu_val)) * H_sym
        try:
            L = cholesky(M, lower=True, check_finite=False)
            return M, L
        except np.linalg.LinAlgError:
            return None, None

    mu_fail = 0.0
    mu_ok = None
    M_ok = L_ok = None
    for eps in (3e-4, 2e-3, 1e-2, 5e-2, 2.5e-1):
        cand = sigma_est * (1.0 + eps)
        M, L = _try_chol(cand)
        if L is not None:
            mu_ok, M_ok, L_ok = cand, M, L
            break
        mu_fail = cand
    if L_ok is None:
        frob = math.sqrt(max(float(np.trace(H_sym)), 1e-30))
        M_ok, L_ok = _try_chol(frob)
        assert L_ok is not None, "Cholesky failed even at Frobenius upper bound"
        mu_ok = frob

    if mu_fail > 0.0:
        lo, hi = mu_fail, mu_ok
        for _ in range(4):
            if (hi - lo) / hi <= 5e-4:
                break
            mid = 0.5 * (lo + hi)
            M, L = _try_chol(mid)
            if L is not None:
                hi, M_ok, L_ok = mid, M, L
            else:
                lo = mid
        mu_ok = hi

    diff = L_ok @ L_ok.T
    diff -= M_ok
    res_frob = float(np.linalg.norm(diff, ord="fro"))
    cert_ub = mu_ok * math.sqrt(1.0 + res_frob)
    return float(cert_ub), float(res_frob), float(mu_ok)


def certify_min_eig_sym(A_hat, lu_A_hat, init_vec):
    """Certify positive lower bound alpha_cert <= lambda_min(A_hat) via Cholesky-Weyl."""
    m = A_hat.shape[0]
    I_m = np.eye(m, dtype=np.float64)
    v = init_vec.copy()
    v /= max(float(np.linalg.norm(v)), 1e-30)
    lam_inv = 1.0
    for _ in range(28):
        w = lu_A_hat.solve(v)
        lam_inv = float(np.dot(v, w))
        nw = float(np.linalg.norm(w))
        if nw <= 1e-30:
            break
        v = w / nw
    lmin_est = 1.0 / max(lam_inv, 1e-30)

    for frac in (0.90, 0.75, 0.50, 0.25, 0.10):
        alpha = frac * lmin_est
        if alpha <= 0.0:
            continue
        F = A_hat - alpha * I_m
        try:
            L = cholesky(0.5 * (F + F.T), lower=True, check_finite=False)
            res = float(np.linalg.norm(F - (L @ L.T), ord="fro"))
            alpha_cert = alpha - res
            if alpha_cert > 0.0:
                return float(alpha_cert), float(res)
        except np.linalg.LinAlgError:
            continue
    raise RuntimeError(f"Failed to certify positive lambda_min(A_hat); est={lmin_est:.3e}")


def _power_iter_energy_c(A_hat_sp, lu_A_hat, T_hat, T_hat_T, c, init_vec, iters=22):
    """Matrix-free power iteration on ||E_hat(c)||_{A_hat} = sqrt(lambda_max(A_hat^-1 E_hat^T A_hat E_hat))."""
    v = init_vec.copy()
    va = float(np.dot(v, A_hat_sp @ v))
    v /= math.sqrt(max(va, 1e-30))
    lam = 0.0
    prev = -1.0
    for it in range(iters):
        ev = v - c * (T_hat @ v)
        a_ev = A_hat_sp @ ev
        lam = max(float(np.dot(ev, a_ev)), 0.0)
        # A_hat^-1 E^T A_hat E v = lu_A_hat.solve(a_ev - c * (T_hat_T @ a_ev))
        rhs = a_ev - c * (T_hat_T @ a_ev)
        w = lu_A_hat.solve(rhs)
        wa = float(np.dot(w, A_hat_sp @ w))
        if wa <= 1e-30:
            return 0.0
        v = w / math.sqrt(wa)
        if it >= 5 and abs(lam - prev) <= 1e-4 * max(lam, 1e-12):
            break
        prev = lam
    ev = v - c * (T_hat @ v)
    return math.sqrt(max(float(np.dot(ev, A_hat_sp @ ev)) / max(float(np.dot(v, A_hat_sp @ v)), 1e-30), 0.0))


def certify_energy_norm_cholesky_weyl(A_hat, alpha_cert, P_sym, mu_est):
    """Given P_sym = E^T A_hat E and alpha_cert <= lambda_min(A_hat),
    verify F = A_hat - mu^-2 P_sym = L L^T cleanly and return Weyl certified upper bound.
    """
    mu_est = max(float(mu_est), 1e-15)

    def _try_chol(mu_val):
        F = A_hat - (1.0 / (mu_val * mu_val)) * P_sym
        F = 0.5 * (F + F.T)
        try:
            L = cholesky(F, lower=True, check_finite=False)
            return F, L
        except np.linalg.LinAlgError:
            return None, None

    mu_fail = 0.0
    mu_ok = None
    F_ok = L_ok = None
    for eps in (3e-4, 2e-3, 1e-2, 5e-2, 2.5e-1):
        cand = mu_est * (1.0 + eps)
        F, L = _try_chol(cand)
        if L is not None:
            mu_ok, F_ok, L_ok = cand, F, L
            break
        mu_fail = cand
    if L_ok is None:
        cand = math.sqrt(max(float(np.linalg.norm(P_sym, ord="fro")) / max(alpha_cert, 1e-30), 1.0)) * 1.1
        F_ok, L_ok = _try_chol(cand)
        assert L_ok is not None, "Energy Cholesky failed even at Frobenius fallback"
        mu_ok = cand

    if mu_fail > 0.0:
        lo, hi = mu_fail, mu_ok
        for _ in range(4):
            if (hi - lo) / hi <= 5e-4:
                break
            mid = 0.5 * (lo + hi)
            F, L = _try_chol(mid)
            if L is not None:
                hi, F_ok, L_ok = mid, F, L
            else:
                lo = mid
        mu_ok = hi

    diff = L_ok @ L_ok.T
    diff -= F_ok
    res_frob = float(np.linalg.norm(diff, ord="fro"))
    cert_ub = mu_ok * math.sqrt(1.0 + res_frob / alpha_cert)
    return float(cert_ub), float(res_frob), float(mu_ok)


def prepare_energy_context(A_pde_sp, init_vec):
    """Precompute scaled A_hat, sparse A_hat_sp, splu(A_hat_sp), and certified alpha_min."""
    diag_A = A_pde_sp.diagonal().astype(np.float64)
    d_a = np.sqrt(np.maximum(diag_A, 1e-30))
    inv_d_a = 1.0 / d_a
    A_hat_sp = A_pde_sp.multiply(inv_d_a[:, None]).multiply(inv_d_a[None, :]).tocsc()
    A_hat = A_hat_sp.toarray()
    A_hat = 0.5 * (A_hat + A_hat.T)
    lu_A_hat = splu(A_hat_sp)
    alpha_cert, res_alpha = certify_min_eig_sym(A_hat, lu_A_hat, init_vec)
    return A_hat, A_hat_sp, lu_A_hat, alpha_cert, res_alpha, d_a, inv_d_a


def evaluate_exact_and_certified_defects(T, A_pde_sp, sqrt_w, inv_sqrt_w, init_vec, en_ctx=None):
    """Compute exact l_inf row-sum norm and Cholesky-Weyl certified L^2_w and Energy upper bounds."""
    m = T.shape[0]

    # --- 1) Exact l_inf -> l_inf analytical row-sum identity ---
    t_diag = np.diag(T).copy()
    s_off = np.abs(T).sum(axis=1) - np.abs(t_diag)

    def f_inf(c):
        return float(np.max(np.abs(c * t_diag - 1.0) + c * s_off))

    d_inv_inf = f_inf(1.0)
    row_margin = float(np.min(t_diag - s_off))
    if row_margin <= 1e-12:
        deg_inf = True
        d_proj_inf = 1.0
        c_opt_inf = 0.0
    else:
        deg_inf = False
        c_hi = float(np.min(2.0 / np.maximum(t_diag + s_off, 1e-30)))
        opt_inf = minimize_scalar(f_inf, bounds=(0.0, c_hi), method="bounded", options={"xatol": 1e-7, "maxiter": 45})
        d_proj_inf = min(float(opt_inf.fun), 1.0)
        c_opt_inf = float(opt_inf.x)

    # --- 2) L^2_w -> L^2_w: fast matrix-free search, then compute exact H only at certified c ---
    T_tilde = (sqrt_w[:, None] * T) * inv_sqrt_w[None, :]
    T_tilde_T = np.ascontiguousarray(T_tilde.T)
    H2 = T_tilde_T @ T_tilde
    H1 = T_tilde + T_tilde_T

    def _build_H(c):
        H = (c * c) * H2 - c * H1
        H[np.arange(m), np.arange(m)] += 1.0
        return 0.5 * (H + H.T)

    H_c1 = _build_H(1.0)
    sig_est_1 = math.sqrt(_lanczos_sym_maxeig(lambda v: H_c1 @ v, m, init_vec, steps=32))
    d_inv_l2, res_l2_1, _ = certify_spd_norm_cholesky_weyl(H_c1, sig_est_1)
    del H_c1

    c_ls_probe = float(np.trace(H1)) / max(2.0 * float(np.trace(H2)), 1e-30)
    c_l2_hi = max(3.5 * max(c_ls_probe, 0.5), 2.5)
    opt_l2 = minimize_scalar(
        lambda c: _lanczos_g_c(T_tilde, T_tilde_T, float(c), init_vec, steps=14),
        bounds=(1e-4, c_l2_hi), method="bounded", options={"xatol": 2e-3, "maxiter": 9},
    )
    if float(opt_l2.fun) >= 1.0 - 1e-6:
        deg_l2 = True
        d_proj_l2 = 1.0
        c_opt_l2 = 0.0
        res_l2_p = 0.0
    else:
        c_opt_l2 = float(opt_l2.x)
        H_l2 = _build_H(c_opt_l2)
        sig_est_l2 = math.sqrt(_lanczos_sym_maxeig(lambda v: H_l2 @ v, m, init_vec, steps=34))
        d_proj_l2, res_l2_p, _ = certify_spd_norm_cholesky_weyl(H_l2, sig_est_l2)
        del H_l2
        if d_proj_l2 >= 1.0 - 1e-9:
            deg_l2 = True
            d_proj_l2 = 1.0
            c_opt_l2 = 0.0
        else:
            deg_l2 = False

    # --- 3) A_h Energy Norm Cholesky-Weyl Certified Upper Bounds ---
    if en_ctx is None:
        en_ctx = prepare_energy_context(A_pde_sp, init_vec)
    A_hat, A_hat_sp, lu_A_hat, alpha_cert, res_alpha, d_a, inv_d_a = en_ctx

    T_hat = (d_a[:, None] * T) * inv_d_a[None, :]
    T_hat_T = np.ascontiguousarray(T_hat.T)
    AT = A_hat_sp @ T_hat  # sparse-dense product: ~5ms
    Q1 = AT + AT.T
    Q2 = T_hat_T @ AT

    def _build_P(c):
        P = A_hat - c * Q1 + (c * c) * Q2
        return 0.5 * (P + P.T)

    P_c1 = _build_P(1.0)
    mu_est_1 = _lanczos_energy_c(A_hat_sp, lu_A_hat, T_hat, T_hat_T, 1.0, init_vec, steps=34)
    d_inv_en, res_en_1, _ = certify_energy_norm_cholesky_weyl(A_hat, alpha_cert, P_c1, mu_est_1)
    del P_c1

    opt_en = minimize_scalar(
        lambda c: _lanczos_energy_c(A_hat_sp, lu_A_hat, T_hat, T_hat_T, float(c), init_vec, steps=14),
        bounds=(1e-4, c_l2_hi), method="bounded", options={"xatol": 2e-3, "maxiter": 9},
    )
    if float(opt_en.fun) >= 1.0 - 1e-6:
        deg_en = True
        d_proj_en = 1.0
        res_en_p = 0.0
    else:
        c_opt_en = float(opt_en.x)
        P_en = _build_P(c_opt_en)
        mu_est_p = _lanczos_energy_c(A_hat_sp, lu_A_hat, T_hat, T_hat_T, c_opt_en, init_vec, steps=34)
        d_proj_en, res_en_p, _ = certify_energy_norm_cholesky_weyl(A_hat, alpha_cert, P_en, mu_est_p)
        del P_en
        if d_proj_en >= 1.0 - 1e-9:
            deg_en = True
            d_proj_en = 1.0
        else:
            deg_en = False
    del Q1, Q2, AT, T_hat, T_hat_T

    # --- 4) Joint (2, inf) projective defect ---
    if deg_inf or deg_l2:
        deg_joint = True
        d_proj_joint = 1.0
        c_opt_joint = 0.0
        res_joint = 0.0
    else:
        c_hi = float(np.min(2.0 / np.maximum(t_diag + s_off, 1e-30)))
        opt_j = minimize_scalar(
            lambda c: max(
                _lanczos_g_c(T_tilde, T_tilde_T, float(c), init_vec, steps=14),
                f_inf(c),
            ),
            bounds=(1e-6, c_hi), method="bounded", options={"xatol": 2e-3, "maxiter": 10},
        )
        c_cand = float(opt_j.x)
        H_j = _build_H(c_cand)
        sig_j = math.sqrt(_lanczos_sym_maxeig(lambda v: H_j @ v, m, init_vec, steps=34))
        ub_l2_j, res_joint, _ = certify_spd_norm_cholesky_weyl(H_j, sig_j)
        del H_j
        val_j = max(ub_l2_j, f_inf(c_cand))
        if val_j >= 1.0 - 1e-9:
            deg_joint = True
            d_proj_joint = 1.0
            c_opt_joint = 0.0
        else:
            deg_joint = False
            d_proj_joint = float(val_j)
            c_opt_joint = c_cand

    del H1, H2, T_tilde, T_tilde_T
    max_res = max(res_l2_1, res_l2_p, res_en_1, res_en_p, res_joint, res_alpha)
    max_energy_rel_gap = max(res_en_1, res_en_p) / max(alpha_cert, 1e-30)
    return {
        "delta_inv_l2w": float(d_inv_l2),
        "delta_proj_l2w": float(d_proj_l2),
        "deg_l2w": bool(deg_l2),
        "delta_inv_en": float(d_inv_en),
        "delta_proj_en": float(d_proj_en),
        "deg_en": bool(deg_en),
        "delta_inv_inf": float(d_inv_inf),
        "delta_proj_inf": float(d_proj_inf),
        "deg_inf": bool(deg_inf),
        "row_diag_dominance_min": float(row_margin),
        "c_opt_inf": float(c_opt_inf),
        "delta_proj_joint_2_inf": float(d_proj_joint),
        "deg_joint": bool(deg_joint),
        "c_opt_joint": float(c_opt_joint),
        "max_chol_residual": float(max_res),
        "energy_alpha_cert": float(alpha_cert),
        "max_energy_weyl_rel_gap": float(max_energy_rel_gap),
    }


# ---------------------------------------------------------------------------
# 3. Mandatory Exactness & Cholesky-Weyl Unit Tests
# ---------------------------------------------------------------------------

def unit_check_exact_certification():
    rng = np.random.default_rng(2027)
    n = 16
    a_r = darcy_coeff(n, 1.3, 99, 16, 0.08, False)
    lvl0_r = build_rect_fvm_level0(a_r)
    lv_r = build_rect_amg_hierarchy(a_r, min_n=4)
    mats_r = assemble_scalar_T_matrices(lvl0_r, lv_r, a_r, include_liouville=True)

    mask_l = lsh.lshape_mask(n)
    act_l = np.flatnonzero(mask_l)
    a_l = darcy_coeff(n, 1.3, 101, 16, 0.08, False)
    lvl0_l = lsh.build_fvm_level0(a_l)
    lv_l = lsh.build_amg_hierarchy(a_l, min_n=4)
    mats_l = assemble_scalar_T_matrices(lvl0_l, lv_l, a_l, act_idx=act_l, include_liouville=False)

    mesh_sm = r4.build_perforated_plate_mesh(0.039, 0.080, n_edge=13, n_hole=32, smooth_iters=15, verify=True)
    w, _, nu_p, _, _ = r4.draw_elasticity_case(rng, [0.40, 0.55], [0.25, 0.34], r4.ELAST_CFG)
    _, mu_s, lam_s = r4.case_lame_on_mesh(mesh_sm, w, nu_p, r4.ELAST_CFG)
    K_sm = r4.assemble_stiffness_csc(mesh_sm, mu_s, lam_s)
    B0_sm = r5e.build_rbm_nullspace(mesh_sm["pts"][mesh_sm["free_nodes"]])
    mats_e = assemble_elasticity_T_matrices(K_sm, B0_sm)

    def _col_T(m, app_a, app_b):
        return np.column_stack([app_b(app_a(np.eye(m)[j])) for j in range(m)])

    T_ref_liouv = _col_T(256, lambda u: darcy_apply_op(a_r, u.reshape(n, n)).ravel(),
                         lambda r: darcy_lift("liouville", a_r, r.reshape(n, n)).ravel())
    T_ref_ramg = _col_T(256, lambda u: darcy_apply_op(a_r, u.reshape(n, n)).ravel(),
                        lambda r: lsh.lift_amg_v2(lv_r, r.reshape(n, n), cycles=2, nu=2, omega_coarse=1.6).ravel())

    def _lsh_a(u):
        u2 = np.zeros((n, n), dtype=np.float64)
        u2.ravel()[act_l] = u
        return (lsh.apply_flux(lv_l[0], u2) * (n * n)).ravel()[act_l]

    def _lsh_b(r):
        r2 = np.zeros((n, n), dtype=np.float64)
        r2.ravel()[act_l] = r
        return lsh.lift_amg_v2(lv_l, r2, cycles=2, nu=2, omega_coarse=1.6).ravel()[act_l]

    T_ref_lamg = _col_T(len(act_l), _lsh_a, _lsh_b)
    lv_e2 = r4.build_vector_sa_amg(K_sm)
    lv_e3 = r5e.build_vector_sa_amg_3rbm(K_sm, B0_sm)
    T_ref_e2 = _col_T(K_sm.shape[0], lambda u: K_sm @ u, lambda r: r4.lift_vector_amg_v2(lv_e2, r, cycles=2, nu=2))
    T_ref_e3_v2 = _col_T(K_sm.shape[0], lambda u: K_sm @ u, lambda r: r5e.lift_vector_amg_v2_3rbm(lv_e3, r, cycles=2, nu=2))
    T_ref_e3_v3 = _col_T(K_sm.shape[0], lambda u: K_sm @ u, lambda r: r5e.lift_vector_amg_v2_3rbm(lv_e3, r, cycles=3, nu=2))

    wf_e = np.repeat(mesh_sm["nodal_area"][mesh_sm["free_nodes"]], 2)
    wf_e /= wf_e.sum()

    tests = [
        ("rect_liouv", mats_r["T_liouv"], T_ref_liouv, mats_r["A_pde_sp"], np.full(256, 1.0 / 256)),
        ("rect_amg_v2", mats_r["T_amg_v2"], T_ref_ramg, mats_r["A_pde_sp"], np.full(256, 1.0 / 256)),
        ("lshape_amg_v2", mats_l["T_amg_v2"], T_ref_lamg, mats_l["A_pde_sp"], np.full(len(act_l), 1.0 / len(act_l))),
        ("elast_2mode_v2", mats_e["mode2_v2"], T_ref_e2, K_sm, wf_e),
        ("elast_3rbm_v2", mats_e["mode3_v2"], T_ref_e3_v2, K_sm, wf_e),
        ("elast_3rbm_v3", mats_e["mode3_v3"], T_ref_e3_v3, K_sm, wf_e),
    ]

    summary = {}
    for nm, T_fast, T_ref, A_sp, w_vec in tests:
        asm_err = float(np.linalg.norm(T_fast - T_ref) / max(np.linalg.norm(T_ref), 1e-12))
        assert asm_err < 1e-12, f"Matrix assembly mismatch on {nm}: {asm_err:.3e}"
        sw = np.sqrt(w_vec)
        isw = 1.0 / sw
        init = rng.normal(size=len(w_vec))
        res = evaluate_exact_and_certified_defects(T_fast, A_sp, sw, isw, init)
        assert res["max_chol_residual"] < 1e-11, f"Residual too large on {nm}: {res['max_chol_residual']:.3e}"
        assert res["delta_proj_joint_2_inf"] <= 1.0 + 1e-9, f"Proj > 1 on {nm}"

        G1 = (sw[:, None] * (T_fast - np.eye(len(w_vec)))) * isw[None, :]
        exact_l2 = float(svdvals(G1)[0])
        exact_inf = float(np.linalg.norm(T_fast - np.eye(len(w_vec)), np.inf))
        assert abs(res["delta_inv_inf"] - exact_inf) < 1e-12, f"Exact inf mismatch on {nm}"
        assert exact_l2 <= res["delta_inv_l2w"] <= exact_l2 * 1.005, (
            f"L2_w cert mismatch on {nm}: exact={exact_l2:.6f}, ub={res['delta_inv_l2w']:.6f}"
        )

        A_den = 0.5 * (A_sp.toarray() + A_sp.toarray().T)
        R_A = np.linalg.cholesky(A_den).T
        E1_den = np.eye(len(w_vec)) - T_fast
        exact_en = float(svdvals(R_A @ E1_den @ np.linalg.inv(R_A))[0])
        assert exact_en <= res["delta_inv_en"] <= exact_en * 1.005 + 1e-12, (
            f"Energy cert mismatch on {nm}: exact={exact_en:.6f}, ub={res['delta_inv_en']:.6f}"
        )
        summary[nm] = {
            "asm_rel_err": asm_err,
            "exact_l2_c1": exact_l2,
            "cert_ub_l2_c1": res["delta_inv_l2w"],
            "exact_en_c1": exact_en,
            "cert_ub_en_c1": res["delta_inv_en"],
            "max_chol_res": res["max_chol_residual"],
        }
    print("[Rev7 Task 1 Unit Check PASS] All 6 operators matched dense/SVD/eigh (<1e-12 asm, cert tightness <= 0.5%)", flush=True)
    return summary


# ---------------------------------------------------------------------------
# 4. Main 5-Seed Evaluation (5 ops/seed = 25 instances/group, multi-threaded BLAS)
# ---------------------------------------------------------------------------

def _agg_rows(rows):
    out = {}
    for op in rows[0]:
        out[op] = {}
        for mk in rows[0][op]:
            vals = [rw[op][mk] for rw in rows]
            if isinstance(vals[0], bool):
                out[op][mk] = float(np.mean(vals))
            else:
                out[op][mk] = float(np.max(vals) if ("max_" in mk) else np.mean(vals))
    return out


def run_certified_opnorms(n_per_seed=5, workers=1):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    unit_res = unit_check_exact_certification()

    assert R5_T1.is_file(), f"Missing Rev5 Task 1 JSON: {R5_T1}"
    r5_t1 = json.loads(R5_T1.read_text(encoding="utf-8"))

    mesh_c = r4.build_perforated_plate_mesh(0.0165, 0.037, n_edge=30, n_hole=76, smooth_iters=26, verify=True)
    B0_c = r5e.build_rbm_nullspace(mesh_c["pts"][mesh_c["free_nodes"]])
    wf = np.repeat(mesh_c["nodal_area"][mesh_c["free_nodes"]], 2)
    wf /= wf.sum()
    sw_c = np.sqrt(wf)
    isw_c = 1.0 / sw_c

    per_seed = {str(s): {} for s in SEEDS}
    print(f"[Rev7 Task 1] Exact Full-Matrix + Cholesky-Weyl Certification across 5 seeds x {n_per_seed} ops/seed...", flush=True)

    for seed in SEEDS:
        ts = perf_counter()
        root_d = REV_CACHE / "darcy" / f"seed_{seed}"
        for sp_k in ("id_test", "ood_b"):
            d = arrays(root_d / f"data/{sp_k}.npz")
            a_arr = d["a"][:n_per_seed].astype(np.float64)
            rows = []
            for i in range(n_per_seed):
                a = a_arr[i]
                rng = np.random.default_rng(int(seed * 10000 + i * 17))
                lv = build_rect_amg_hierarchy(a, min_n=4)
                mats = assemble_scalar_T_matrices(lv[0], lv, a, include_liouville=True)
                m = a.shape[-1] ** 2
                sw = np.full(m, 1.0 / math.sqrt(m), dtype=np.float64)
                isw = 1.0 / sw
                init = rng.normal(size=m)
                en_ctx = prepare_energy_context(mats["A_pde_sp"], init)
                rows.append({
                    "liouville": evaluate_exact_and_certified_defects(mats["T_liouv"], mats["A_pde_sp"], sw, isw, init, en_ctx=en_ctx),
                    "amg_v2": evaluate_exact_and_certified_defects(mats["T_amg_v2"], mats["A_pde_sp"], sw, isw, init, en_ctx=en_ctx),
                })
            per_seed[str(seed)][f"darcy_rect_{sp_k}"] = _agg_rows(rows)
            print(f"    [seed={seed}] finished darcy_rect_{sp_k} ({perf_counter()-ts:.1f}s)", flush=True)

        d_l = arrays(LSHAPE_ROOT / f"seed_{seed}" / "data/id_test.npz")
        a_l = d_l["a"][:n_per_seed].astype(np.float64)
        mask = lsh.lshape_mask(a_l.shape[-1])
        act = np.flatnonzero(mask)
        m_l = len(act)
        sw_l = np.full(m_l, 1.0 / math.sqrt(m_l), dtype=np.float64)
        isw_l = 1.0 / sw_l
        rows_l = []
        for i in range(n_per_seed):
            a = a_l[i]
            rng = np.random.default_rng(int(seed * 20000 + i * 19))
            lv = lsh.build_amg_hierarchy(a, min_n=4)
            mats = assemble_scalar_T_matrices(lv[0], lv, a, act_idx=act, include_liouville=False)
            init = rng.normal(size=m_l)
            rows_l.append({"amg_v2": evaluate_exact_and_certified_defects(mats["T_amg_v2"], mats["A_pde_sp"], sw_l, isw_l, init)})
        per_seed[str(seed)]["lshape_id"] = _agg_rows(rows_l)

        for sp_k in ("id", "ood"):
            with np.load(V4_ELAST / f"seed_{seed}/data/{sp_k}.npz") as raw:
                w_sp, nu_sp = raw["w"][:n_per_seed].astype(np.float64), raw["nu"][:n_per_seed].astype(np.float64)
            rows_e = []
            for i in range(n_per_seed):
                rng = np.random.default_rng(int(seed * 30000 + i * 23 + int(sp_k == "ood")))
                _, mu_t, lam_t = r4.case_lame_on_mesh(mesh_c, w_sp[i], float(nu_sp[i]), r4.ELAST_CFG)
                K_ff = r4.assemble_stiffness_csc(mesh_c, mu_t, lam_t)
                init = rng.normal(size=K_ff.shape[0])
                mats = assemble_elasticity_T_matrices(K_ff, B0_c)
                en_ctx = prepare_energy_context(K_ff, init)
                rows_e.append({
                    opk: evaluate_exact_and_certified_defects(T_mat, K_ff, sw_c, isw_c, init, en_ctx=en_ctx)
                    for opk, T_mat in mats.items()
                })
            per_seed[str(seed)][f"elasticity_{sp_k}"] = _agg_rows(rows_e)

        d_ob = per_seed[str(seed)]["darcy_rect_ood_b"]
        el_id = per_seed[str(seed)]["elasticity_id"]
        el_oo = per_seed[str(seed)]["elasticity_ood"]
        print(
            f"  seed={seed} ({perf_counter()-ts:.1f}s) | Darcy OOD-B Liouv j={d_ob['liouville']['delta_proj_joint_2_inf']:.3f} (deg={d_ob['liouville']['deg_joint']:.2f}) | "
            f"AMG j={d_ob['amg_v2']['delta_proj_joint_2_inf']:.3f} | "
            f"Elast ID 3-RBM V2 j={el_id['mode3_v2']['delta_proj_joint_2_inf']:.3f}, V3 j={el_id['mode3_v3']['delta_proj_joint_2_inf']:.3f} | "
            f"OOD V3 j={el_oo['mode3_v3']['delta_proj_joint_2_inf']:.3f} (max_res={max(el_id['mode3_v3']['max_chol_residual'], el_oo['mode3_v3']['max_chol_residual']):.2e})",
            flush=True,
        )

    summary = {}
    global_max_res = 0.0
    global_max_en_gap = 0.0
    for sp in per_seed[str(SEEDS[0])]:
        summary[sp] = {}
        for op in per_seed[str(SEEDS[0])][sp]:
            summary[sp][op] = {}
            for mk in per_seed[str(SEEDS[0])][sp][op]:
                vals = [per_seed[str(s)][sp][op][mk] for s in SEEDS]
                summary[sp][op][mk] = _seed_stats(vals)
            global_max_res = max(global_max_res, summary[sp][op]["max_chol_residual"]["max"])
            global_max_en_gap = max(global_max_en_gap, summary[sp][op]["max_energy_weyl_rel_gap"]["max"])
            for pkey in ("delta_proj_l2w", "delta_proj_en", "delta_proj_inf", "delta_proj_joint_2_inf"):
                assert summary[sp][op][pkey]["max"] <= 1.0 + 1e-9, f"Violation {sp}.{op}.{pkey}={summary[sp][op][pkey]['max']}"

    assert global_max_res < 1e-11, f"Max Cholesky-Weyl backward residual {global_max_res:.3e} >= 1e-11"
    out = {
        "seeds": list(SEEDS),
        "n_per_seed": int(n_per_seed),
        "total_instances_per_group": int(len(SEEDS) * n_per_seed),
        "elapsed_s": perf_counter() - t0,
        "global_max_chol_residual": float(global_max_res),
        "global_max_energy_weyl_rel_gap": float(global_max_en_gap),
        "unit_checks": unit_res,
        "prop3_summary": r5_t1["prop3_summary"],
        "certified_joint_summary": summary,
        "certified_joint_per_seed": per_seed,
    }
    path = OUT / "task1_certified_opnorms.json"
    path.write_text(json.dumps(finite_json(out), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Rev7 Task 1] Done in {out['elapsed_s']:.1f}s | max_chol_res={global_max_res:.2e} | max_en_gap={global_max_en_gap:.2e} -> {path}", flush=True)
    return out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit-only", action="store_true")
    parser.add_argument("--n-per-seed", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.unit_only:
        unit_check_exact_certification()
    else:
        run_certified_opnorms(n_per_seed=args.n_per_seed, workers=args.workers)
