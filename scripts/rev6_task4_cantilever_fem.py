"""Revision v6 Task 4 (P1 Second Unstructured FEM Geometry):
4:1 Partially Clamped Cantilever Beam (Omega = (0, 4) x (0, 1), clamp x=0, y in [0.25, 0.75])
Complete 5-seed [42, 137, 314, 271, 811] Conformal Coverage, 2x2 Ablation, Mabtoul CW (GBR),
Jha Stacking, 2-Mode vs 3-RBM SA-AMG-V2, and Paired Bootstrap Audit.

Caches generated data & trained VectorDeepONet checkpoints under:
  results/phase3_revision_v6/cache/cantilever/seed_{s}/
Outputs written to:
  results/phase3_revision_v6/task4_cantilever_fem.json
  results/phase3_revision_v6/cantilever_example_s42.npz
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

import numpy as np
from scipy.spatial import Delaunay
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from sklearn.ensemble import HistGradientBoostingRegressor
import torch
from torch import nn

from darcy_day15 import value_at_coverage
from darcy_fno import atomic_checkpoint
from darcy_phase0_eval import quantile
from phase3_common import finite_json
from phase3_summarize import SEEDS, stat
from rev2_task1_fidelity import compute_scale_metrics, compute_signed_recovery
import rev4_task1_elasticity_fem as r4
import rev5_task2_elasticity_v5 as r5e


OUT = Path("results/phase3_revision_v6")
CACHE = OUT / "cache" / "cantilever"

CANT_CFG = {
    "seeds": list(SEEDS),
    "lx": 4.0,
    "ly": 1.0,
    "counts": {"train": 1000, "val": 200, "cal": 400, "id": 500, "paired": 500, "ood": 500},
    "streams": {"train": 9701, "val": 9702, "cal": 9703, "id": 9704, "paired": 9705, "ood": 9706},
    "sigma_log_e_id": [0.25, 0.55],
    "sigma_log_e_ood": [0.55, 0.85],
    "nu_id": [0.20, 0.34],
    "nu_ood": [0.34, 0.43],
    "moduli_modes": 12,
    "moduli_length": 0.25,
    "alpha": 0.10,
    "relative_floor": 0.10,
    "abs_floor": 1e-10,
    "lambda": 0.85,
    "ensemble_offsets": [0, 10000, 20000, 30000, 40000],
    "model": {
        "epochs": 240,
        "batch_size": 64,
        "lr": 1.5e-3,
        "weight_decay": 1e-4,
        "width_branch": 256,
        "width_trunk": 192,
        "latent_dim": 96,
    },
}


def _seed_stats(values):
    _, avg, sd, lo, hi = stat(values)
    return {
        "mean": float(avg),
        "sd": float(sd),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "per_seed": {str(s): float(v) for s, v in zip(SEEDS, values)},
    }


# ---------------------------------------------------------------------------
# 1. Corner-Refined Unstructured 4:1 Cantilever Mesh Generator & Patch Test
# ---------------------------------------------------------------------------

def _graded_1d(a, b, h_fn):
    """Build 1D graded node sequence from a to b using target spacing function h_fn(s)."""
    pts = [float(a)]
    cur = float(a)
    sgn = 1.0 if b > a else -1.0
    total = abs(b - a)
    while True:
        rem = abs(b - cur)
        h_loc = float(h_fn(cur + 0.5 * sgn * min(rem, float(h_fn(cur)))))
        if rem <= 1.35 * h_loc:
            break
        cur += sgn * h_loc
        pts.append(cur)
    pts.append(float(b))
    arr = np.array(pts, dtype=np.float64)
    # Rescale interior nodes smoothly so final step matches local spacing smoothly
    if len(arr) >= 3:
        last_step = abs(arr[-1] - arr[-2])
        prev_step = abs(arr[-2] - arr[-3])
        if last_step < 0.65 * prev_step:
            arr[-2] = 0.5 * (arr[-3] + arr[-1])
    return arr[:-1]  # exclude endpoint for closed loop concatenation


def build_cantilever_refined_mesh(h_corner, h_outer, lx=4.0, ly=1.0, smooth_iters=24, verify=True):
    """Build corner-refined unstructured triangular P1 mesh on [0,4]x[0,1]
    with exact corner vertices at (0, 0.25) and (0, 0.75) for partial Dirichlet clamp.
    """
    def _h_xy(x, y):
        dc = np.minimum(np.hypot(x, y - 0.25), np.hypot(x, y - 0.75))
        t = np.clip(dc / 0.55, 0.0, 1.0)
        return h_corner + (h_outer - h_corner) * t

    # Outer CCW boundary pieces excluding duplicate endpoints:
    # Bottom (0->4, y=0), Right (0->1, x=4), Top (4->0, y=1), Left top-to-bottom split at y=0.75, 0.25
    s_bot = _graded_1d(0.0, lx, lambda x: _h_xy(x, 0.0))
    b_bot = np.column_stack((s_bot, np.zeros_like(s_bot)))

    s_right = _graded_1d(0.0, ly, lambda y: _h_xy(lx, y))
    b_right = np.column_stack((np.full_like(s_right, lx), s_right))

    s_top = _graded_1d(lx, 0.0, lambda x: _h_xy(x, ly))
    b_top = np.column_stack((s_top, np.full_like(s_top, ly)))

    s_l1 = _graded_1d(ly, 0.75, lambda y: _h_xy(0.0, y))
    s_l2 = _graded_1d(0.75, 0.25, lambda y: _h_xy(0.0, y))
    s_l3 = _graded_1d(0.25, 0.0, lambda y: _h_xy(0.0, y))
    s_left = np.concatenate((s_l1, s_l2, s_l3))
    b_left = np.column_stack((np.zeros_like(s_left), s_left))

    outer_pts = np.vstack((b_bot, b_right, b_top, b_left))
    n_bnd = len(outer_pts)

    # Interior points: DistMesh rejection sampling on fine hex lattice + 60 truss relaxation steps + CVT smoothing
    dy = h_corner * math.sqrt(3.0) * 0.5
    yy = np.arange(0.5 * dy, ly - 0.45 * dy, dy)
    raw = np.vstack([
        np.column_stack((
            np.arange(0.5 * h_corner + (0.5 * h_corner if (ri & 1) else 0.0), lx - 0.45 * h_corner, h_corner),
            np.full(len(np.arange(0.5 * h_corner + (0.5 * h_corner if (ri & 1) else 0.0), lx - 0.45 * h_corner, h_corner)), yv),
        ))
        for ri, yv in enumerate(yy)
    ])
    db = np.minimum.reduce((raw[:, 0], lx - raw[:, 0], raw[:, 1], ly - raw[:, 1]))
    ht = _h_xy(raw[:, 0], raw[:, 1])
    raw = raw[db > 0.52 * ht]
    rng_m = np.random.default_rng(123)
    pts = np.vstack((outer_pts, raw[rng_m.random(len(raw)) < (h_corner / _h_xy(raw[:, 0], raw[:, 1])) ** 2])).astype(np.float64)
    tris = Delaunay(pts).simplices.copy()

    # DistMesh spring repulsion with boundary nodes locked
    for it in range(60):
        if it % 4 == 0:
            tris = Delaunay(pts).simplices.copy()
        edges = np.unique(np.sort(np.vstack((tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]])), axis=1), axis=0)
        barvec = pts[edges[:, 0]] - pts[edges[:, 1]]
        L = np.hypot(barvec[:, 0], barvec[:, 1])
        mid = 0.5 * (pts[edges[:, 0]] + pts[edges[:, 1]])
        hm = _h_xy(mid[:, 0], mid[:, 1])
        L0 = hm * 1.2 * math.sqrt(np.sum(L * L) / max(np.sum(hm * hm), 1e-30))
        Fvec = (np.maximum(L0 - L, 0.0) / np.maximum(L, 1e-12))[:, None] * barvec
        Ftot = np.zeros_like(pts)
        np.add.at(Ftot, edges[:, 0], Fvec)
        np.add.at(Ftot, edges[:, 1], -Fvec)
        Ftot[:n_bnd] = 0.0
        pts += 0.2 * Ftot
        hi = _h_xy(pts[n_bnd:, 0], pts[n_bnd:, 1])
        pts[n_bnd:, 0] = np.clip(pts[n_bnd:, 0], 0.35 * hi, lx - 0.35 * hi)
        pts[n_bnd:, 1] = np.clip(pts[n_bnd:, 1], 0.35 * hi, ly - 0.35 * hi)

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
        pts[idx, 0] = 0.30 * pts[idx, 0] + 0.70 * (wx[idx] / wt[idx])
        pts[idx, 1] = 0.30 * pts[idx, 1] + 0.70 * (wy[idx] / wt[idx])
        if (it + 1) % 3 == 0 or it == smooth_iters - 1:
            tris = Delaunay(pts).simplices.copy()
            area, _ = r4._tri_angles_and_areas(pts, tris)
            flip = area < 0.0
            if np.any(flip):
                tris[flip, 1], tris[flip, 2] = tris[flip, 2], tris[flip, 1]

    areas, angles_deg = r4._tri_angles_and_areas(pts, tris)
    if verify:
        assert np.all(areas > 0.0), f"Non-positive area in cantilever: {areas.min()}"
        assert float(angles_deg.min()) >= 30.0, f"Cantilever min angle {angles_deg.min():.2f} < 30 deg"
        assert abs(float(areas.sum()) - lx * ly) / (lx * ly) < 1e-9, "Area mismatch on cantilever"
        e01 = np.sort(tris[:, [0, 1]], axis=1)
        e12 = np.sort(tris[:, [1, 2]], axis=1)
        e20 = np.sort(tris[:, [2, 0]], axis=1)
        all_edges = np.vstack((e01, e12, e20))
        edge_keys = all_edges[:, 0].astype(np.int64) * n_pts + all_edges[:, 1].astype(np.int64)
        uniq_keys, counts = np.unique(edge_keys, return_counts=True)
        assert np.all((counts == 1) | (counts == 2)), "Non-manifold edge in cantilever"
        chi = n_pts - len(uniq_keys) + len(tris)
        assert chi == 1, f"Euler characteristic mismatch: {chi}"

    mesh = r4.precompute_p1_mesh(pts, tris, verify=False)
    tol = 1e-7
    is_dir = (np.abs(pts[:, 0]) < tol) & (pts[:, 1] >= 0.25 - tol) & (pts[:, 1] <= 0.75 + tol)
    bnd_dir = mesh["bnd_dir"]
    p0 = pts[bnd_dir[:, 0]]
    p1 = pts[bnd_dir[:, 1]]
    is_left_dir_e = is_dir[bnd_dir[:, 0]] & is_dir[bnd_dir[:, 1]]
    is_right_e = (np.abs(p0[:, 0] - lx) < tol) & (np.abs(p1[:, 0] - lx) < tol)
    is_free_e = ~(is_left_dir_e | is_right_e)

    free_nodes = np.flatnonzero(~is_dir).astype(np.int32)
    node_to_free = np.full(n_pts, -1, dtype=np.int32)
    node_to_free[free_nodes] = np.arange(len(free_nodes), dtype=np.int32)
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
        "is_left_e": is_left_dir_e,
        "is_right_e": is_right_e,
        "is_free_e": is_free_e,
        "free_nodes": free_nodes,
        "node_to_free": node_to_free,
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
# 2. Physics, Right-Edge Bending/Shear Traction, & Solver
# ---------------------------------------------------------------------------

def eval_cantilever_traction(y, tx_c, ty_c):
    """Bending + transverse shear right-edge Neumann traction at x = 4."""
    tx = tx_c[0] * (y - 0.5) + tx_c[1] * np.cos(math.pi * y)
    ty = ty_c[0] + ty_c[1] * np.sin(math.pi * y)
    return tx, ty


def assemble_cantilever_rhs(mesh, tx_c, ty_c):
    right_edges = mesh["bnd_dir"][mesh["is_right_e"]]
    p0 = mesh["pts"][right_edges[:, 0]]
    p1 = mesh["pts"][right_edges[:, 1]]
    le = mesh["bnd_len"][mesh["is_right_e"]]
    xi1 = 0.5 - 0.5 / math.sqrt(3.0)
    xi2 = 0.5 + 0.5 / math.sqrt(3.0)
    y1 = (1.0 - xi1) * p0[:, 1] + xi1 * p1[:, 1]
    y2 = (1.0 - xi2) * p0[:, 1] + xi2 * p1[:, 1]
    tx1, ty1 = eval_cantilever_traction(y1, tx_c, ty_c)
    tx2, ty2 = eval_cantilever_traction(y2, tx_c, ty_c)
    fx0 = 0.5 * le * ((1.0 - xi1) * tx1 + (1.0 - xi2) * tx2)
    fy0 = 0.5 * le * ((1.0 - xi1) * ty1 + (1.0 - xi2) * ty2)
    fx1 = 0.5 * le * (xi1 * tx1 + xi2 * tx2)
    fy1 = 0.5 * le * (xi1 * ty1 + xi2 * ty2)
    F_glob = np.zeros(2 * mesh["n_pts"], dtype=np.float64)
    np.add.at(F_glob, 2 * right_edges[:, 0], fx0)
    np.add.at(F_glob, 2 * right_edges[:, 0] + 1, fy0)
    np.add.at(F_glob, 2 * right_edges[:, 1], fx1)
    np.add.at(F_glob, 2 * right_edges[:, 1] + 1, fy1)
    return F_glob


def draw_cantilever_case(rng, sigma_range, nu_range, cfg):
    modes = cfg["moduli_modes"]
    length = cfg["moduli_length"]
    k = np.arange(modes, dtype=np.float64)
    spec = (1.0 + (math.pi * length) ** 2 * (k[:, None] ** 2 + k[None, :] ** 2)) ** (-1.25)
    w = rng.standard_normal((modes, modes)) * spec
    w[0, 0] = 0.0
    sigma_e = float(rng.uniform(*sigma_range))
    w *= sigma_e / max(float(np.linalg.norm(w)), 1e-12)
    nu_p = float(rng.uniform(*nu_range))
    tx_c = np.array([rng.uniform(-1.2, 1.2), rng.uniform(-0.3, 0.3)], dtype=np.float64)
    ty_c = np.array([rng.uniform(0.4, 1.0), rng.uniform(-0.25, 0.25)], dtype=np.float64)
    return w, sigma_e, nu_p, tx_c, ty_c


def cantilever_lame_on_coords(coords, w, nu_p, cfg):
    c_norm = np.column_stack((coords[:, 0] / cfg["lx"], coords[:, 1] / cfg["ly"]))
    g = r4.evaluate_log_modulus(c_norm, w, cfg["moduli_modes"], cfg["moduli_length"])
    E = np.exp(g)
    mu = E / (2.0 * (1.0 + nu_p))
    lam = (E * nu_p) / ((1.0 + nu_p) * (1.0 - 2.0 * nu_p))
    return g, mu, lam


def solve_cantilever_case(mesh, w, nu_p, tx_c, ty_c, cfg):
    _, mu_tri, lam_tri = cantilever_lame_on_coords(mesh["tri_cent"], w, nu_p, cfg)
    K_ff = r4.assemble_stiffness_csc(mesh, mu_tri, lam_tri)
    F_glob = assemble_cantilever_rhs(mesh, tx_c, ty_c)
    F_f = F_glob[mesh["free_dofs"]]
    u_f = spsolve(K_ff, F_f)
    res_rel = float(np.linalg.norm(K_ff @ u_f - F_f, np.inf) / max(float(np.linalg.norm(F_f, np.inf)), 1e-12))
    U = np.zeros((mesh["n_pts"], 2), dtype=np.float64)
    U.reshape(-1)[mesh["free_dofs"]] = u_f
    return U, res_rel, mu_tri, lam_tri


def compute_cantilever_br_and_zz(mesh, U_hat, mu_tri, lam_tri, nu_p, tx_c, ty_c):
    """BR/Verfurth residual indicator & ZZ indicator using cantilever right-edge traction."""
    sig_hat, _ = r4.compute_element_stress_and_vm(mesh, U_hat, mu_tri, lam_tri, nu_p)
    eta2_tri = np.zeros(mesh["n_tri"], dtype=np.float64)
    t0, t1 = mesh["int_t0"], mesh["int_t1"]
    n_int = mesh["int_normals"]
    he = mesh["int_len"]
    ds_xx = sig_hat[t0, 0] - sig_hat[t1, 0]
    ds_yy = sig_hat[t0, 1] - sig_hat[t1, 1]
    ds_xy = sig_hat[t0, 2] - sig_hat[t1, 2]
    jx = ds_xx * n_int[:, 0] + ds_xy * n_int[:, 1]
    jy = ds_xy * n_int[:, 0] + ds_yy * n_int[:, 1]
    jump2 = (he * he) * (jx * jx + jy * jy)
    np.add.at(eta2_tri, t0, 0.5 * jump2)
    np.add.at(eta2_tri, t1, 0.5 * jump2)

    re_mask = mesh["is_right_e"]
    re_tri = mesh["bnd_tri"][re_mask]
    re_dir = mesh["bnd_dir"][re_mask]
    re_len = mesh["bnd_len"][re_mask]
    re_n = mesh["bnd_normals"][re_mask]
    p0 = mesh["pts"][re_dir[:, 0]]
    p1 = mesh["pts"][re_dir[:, 1]]
    xi1 = 0.5 - 0.5 / math.sqrt(3.0)
    xi2 = 0.5 + 0.5 / math.sqrt(3.0)
    y1 = (1.0 - xi1) * p0[:, 1] + xi1 * p1[:, 1]
    y2 = (1.0 - xi2) * p0[:, 1] + xi2 * p1[:, 1]
    tx1, ty1 = eval_cantilever_traction(y1, tx_c, ty_c)
    tx2, ty2 = eval_cantilever_traction(y2, tx_c, ty_c)
    sn_x = sig_hat[re_tri, 0] * re_n[:, 0] + sig_hat[re_tri, 2] * re_n[:, 1]
    sn_y = sig_hat[re_tri, 2] * re_n[:, 0] + sig_hat[re_tri, 1] * re_n[:, 1]
    r_right = 0.5 * (re_len * re_len) * (((tx1 - sn_x) ** 2 + (ty1 - sn_y) ** 2) + ((tx2 - sn_x) ** 2 + (ty2 - sn_y) ** 2))
    np.add.at(eta2_tri, re_tri, r_right)

    fe_mask = mesh["is_free_e"]
    fe_tri = mesh["bnd_tri"][fe_mask]
    fe_len = mesh["bnd_len"][fe_mask]
    fe_n = mesh["bnd_normals"][fe_mask]
    fn_x = sig_hat[fe_tri, 0] * fe_n[:, 0] + sig_hat[fe_tri, 2] * fe_n[:, 1]
    fn_y = sig_hat[fe_tri, 2] * fe_n[:, 0] + sig_hat[fe_tri, 1] * fe_n[:, 1]
    np.add.at(eta2_tri, fe_tri, (fe_len * fe_len) * (fn_x * fn_x + fn_y * fn_y))
    eta_br_tri = np.sqrt(np.maximum(eta2_tri, 0.0))

    v2t = mesh["v2t_mat"]
    denom_a = np.maximum(np.asarray(v2t.sum(axis=1)).ravel(), 1e-30)
    sig_star = (v2t @ sig_hat) / denom_a[:, None]
    tris = mesh["tris"]
    areas = mesh["areas"]
    diff_sq = np.zeros(mesh["n_tri"], dtype=np.float64)
    for k in range(3):
        dv = sig_star[tris[:, k]] - sig_hat
        diff_sq += dv[:, 0] ** 2 + dv[:, 1] ** 2 + 2.0 * (dv[:, 2] ** 2)
    eta_zz_tri = np.sqrt(np.maximum((areas / 3.0) * diff_sq, 0.0))
    return (v2t @ eta_br_tri) / denom_a, eta_br_tri, (v2t @ eta_zz_tri) / denom_a, eta_zz_tri


def unit_test_cantilever(mesh_c, mesh_f):
    print(f"[Rev6 Task 4 Unit Check] T_c: {mesh_c['n_pts']} pts, {mesh_c['n_tri']} tris, min_ang={mesh_c['min_angle_deg']:.2f} deg | "
          f"T_f: {mesh_f['n_pts']} pts, {mesh_f['n_tri']} tris, min_ang={mesh_f['min_angle_deg']:.2f} deg", flush=True)
    # P1 Patch Test with exact partial Dirichlet lift -K_fd u_D and traction sigma*n on ~is_left_e
    E0, nu0 = 2.7, 0.28
    mu0 = E0 / (2.0 * (1.0 + nu0))
    lam0 = E0 * nu0 / ((1.0 + nu0) * (1.0 - 2.0 * nu0))
    mu_tri = np.full(mesh_c["n_tri"], mu0)
    lam_tri = np.full(mesh_c["n_tri"], lam0)
    K_ff = r4.assemble_stiffness_csc(mesh_c, mu_tri, lam_tri)
    pts = mesh_c["pts"]

    for label, grad_fn, s_const in (
        ("biaxial", lambda x, y: np.column_stack((0.12 * x, -0.05 * y)),
         np.array([2 * mu0 * 0.12 + lam0 * 0.07, 2 * mu0 * (-0.05) + lam0 * 0.07, 0.0])),
        ("pure_shear", lambda x, y: np.column_stack((0.06 * y, 0.08 * x)),
         np.array([0.0, 0.0, mu0 * 0.14])),
    ):
        u_ex = grad_fn(pts[:, 0], pts[:, 1])
        nd_edges = mesh_c["bnd_dir"][~mesh_c["is_left_e"]]
        normals = mesh_c["bnd_normals"][~mesh_c["is_left_e"]]
        le = mesh_c["bnd_len"][~mesh_c["is_left_e"]]
        F_bx = np.zeros(2 * mesh_c["n_pts"], dtype=np.float64)
        tx = s_const[0] * normals[:, 0] + s_const[2] * normals[:, 1]
        ty = s_const[2] * normals[:, 0] + s_const[1] * normals[:, 1]
        np.add.at(F_bx, 2 * nd_edges[:, 0], 0.5 * le * tx)
        np.add.at(F_bx, 2 * nd_edges[:, 0] + 1, 0.5 * le * ty)
        np.add.at(F_bx, 2 * nd_edges[:, 1], 0.5 * le * tx)
        np.add.at(F_bx, 2 * nd_edges[:, 1] + 1, 0.5 * le * ty)
        u_dir = np.where(mesh_c["is_dirichlet_node"][:, None], u_ex, 0.0)
        k_ud = r4.assemble_full_k_matvec(mesh_c, mu_tri, lam_tri, u_dir)
        u_sol = u_dir.copy()
        u_sol.reshape(-1)[mesh_c["free_dofs"]] = spsolve(K_ff, (F_bx - k_ud)[mesh_c["free_dofs"]])
        err = float(np.max(np.abs(u_sol - u_ex)))
        assert err < 1e-12, f"Cantilever Patch Test ({label}) failed: max_err={err:.3e}"

    # Verify 3-RBM SA-AMG-V2 vs 2-mode at nu_P = 0.43 on cantilever
    rng = np.random.default_rng(4041)
    w, _, _, _, _ = draw_cantilever_case(rng, [0.55, 0.85], [0.43, 0.43], CANT_CFG)
    _, mu_t, lam_t = cantilever_lame_on_coords(mesh_c["tri_cent"], w, 0.43, CANT_CFG)
    K_c = r4.assemble_stiffness_csc(mesh_c, mu_t, lam_t)
    B0_c = r5e.build_rbm_nullspace(mesh_c["pts"][mesh_c["free_nodes"]])
    lv3 = r5e.build_vector_sa_amg_3rbm(K_c, B0_c)
    lv2 = r4.build_vector_sa_amg(K_c)
    init = rng.normal(size=K_c.shape[0])
    en3 = r4.power_iter_energy_vector(K_c, lambda r: r5e.lift_vector_amg_v2_3rbm(lv3, r, cycles=2, nu=2), init)
    en2 = r4.power_iter_energy_vector(K_c, lambda r: r4.lift_vector_amg_v2(lv2, r, cycles=2, nu=2), init)
    assert en3 < 0.25, f"Cantilever 3-RBM contraction failed <0.25: {en3:.4f}"
    print(f"  [PASS] Patch Tests < 1e-12 | nu=0.43 ||I-BK||_K: 3-RBM={en3:.4f} vs 2-mode={en2:.4f}", flush=True)


# ---------------------------------------------------------------------------
# 3. Mesh-Independent VectorDeepONet for Cantilever
# ---------------------------------------------------------------------------

def make_cantilever_sensors(nx=16, ny=5, n_right=16):
    xs = np.linspace(0.15, 3.85, nx)
    ys = np.linspace(0.10, 0.90, ny)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    e_sens = np.column_stack((gx.ravel(), gy.ravel())).astype(np.float64)  # 80 sensors
    y_right = np.linspace(0.02, 0.98, n_right).astype(np.float64)
    return e_sens, y_right


def cantilever_trunk_features(pts):
    x = pts[:, 0]
    y = pts[:, 1]
    dy_clamp = np.maximum(0.0, np.maximum(0.25 - y, y - 0.75))
    d_clamp = np.hypot(x, dy_clamp)
    d_c1 = np.hypot(x, y - 0.25)
    d_c2 = np.hypot(x, y - 0.75)
    feats = np.column_stack((
        x / 4.0, y, d_clamp, d_c1, d_c2,
        np.exp(-3.0 * d_c1), np.exp(-3.0 * d_c2),
    )).astype(np.float32)
    mask_factor = (d_clamp / (d_clamp + 0.5)).astype(np.float32)
    return feats, mask_factor


def cantilever_branch_batch(w_batch, nu_batch, txc_batch, tyc_batch, e_sens, y_right, cfg):
    modes, length = cfg["moduli_modes"], cfg["moduli_length"]
    k = np.arange(modes, dtype=np.float64)[None, :]
    px = np.cos(math.pi * (e_sens[:, 0:1] / cfg["lx"]) * k)
    py = np.cos(math.pi * (e_sens[:, 1:2] / cfg["ly"]) * k)
    px[:, 1:] *= math.sqrt(2.0)
    py[:, 1:] *= math.sqrt(2.0)
    g_all = np.einsum("si,nij,sj->ns", px, w_batch, py)
    tx = txc_batch[:, 0:1] * (y_right[None, :] - 0.5) + txc_batch[:, 1:2] * np.cos(math.pi * y_right[None, :])
    ty = tyc_batch[:, 0:1] + tyc_batch[:, 1:2] * np.sin(math.pi * y_right[None, :])
    return np.concatenate((g_all, nu_batch[:, None], tx, ty), axis=1).astype(np.float32)


class CantileverDeepONet(nn.Module):
    """Isomorphic VectorDeepONet with exact partial-clamp Dirichlet hard-mask."""

    def __init__(self, d_branch, d_trunk=7, wb=256, wt=192, latent=96):
        super().__init__()
        self.latent = latent
        self.branch = nn.Sequential(
            nn.Linear(d_branch, wb), nn.GELU(),
            nn.Linear(wb, wb), nn.GELU(),
            nn.Linear(wb, wb), nn.GELU(),
            nn.Linear(wb, 2 * latent),
        )
        self.trunk = nn.Sequential(
            nn.Linear(d_trunk, wt), nn.GELU(),
            nn.Linear(wt, wt), nn.GELU(),
            nn.Linear(wt, wt), nn.GELU(),
            nn.Linear(wt, 2 * latent),
        )
        self.bias = nn.Parameter(torch.zeros(2))
        self.register_buffer("b_mean", torch.zeros(d_branch))
        self.register_buffer("b_std", torch.ones(d_branch))
        self.register_buffer("u_scale", torch.ones(2))

    def forward(self, b_inp, t_feat, hard_mask):
        bn = (b_inp - self.b_mean) / self.b_std
        bo = self.branch(bn).view(-1, 2, self.latent)
        to = self.trunk(t_feat).view(-1, 2, self.latent)
        raw = torch.einsum("bcl,ncl->bnc", bo, to) + self.bias[None, None, :]
        return raw * hard_mask[None, :, None] * self.u_scale[None, None, :]


# ---------------------------------------------------------------------------
# 4. Data Generation, Training, & Parallel Post-Processing Workers
# ---------------------------------------------------------------------------

_W_MESH_C = None
_W_MESH_F = None
_W_V2T_C = None
_W_V2T_F = None
_W_B0_C = None
_W_B0_F = None
_W_CFG = None


def _init_data_worker(mc, mf, cfg):
    global _W_MESH_C, _W_MESH_F, _W_CFG
    _W_MESH_C = mc
    _W_MESH_F = mf
    _W_CFG = cfg


def _gen_one_cant(job):
    w, nu_p, txc, tyc, need_fine = job
    Uc, rc, _, _ = solve_cantilever_case(_W_MESH_C, w, nu_p, txc, tyc, _W_CFG)
    if need_fine and _W_MESH_F is not None:
        Uf, rf, _, _ = solve_cantilever_case(_W_MESH_F, w, nu_p, txc, tyc, _W_CFG)
        return Uc.astype(np.float32), Uf.astype(np.float32), max(rc, rf)
    return Uc.astype(np.float32), None, rc


def ensure_cantilever_data(seed, mesh_c, mesh_f, cfg, workers=6):
    sroot = CACHE / f"seed_{seed}" / "data"
    sroot.mkdir(parents=True, exist_ok=True)
    e_sens, y_right = make_cantilever_sensors()
    out_paths = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_data_worker, initargs=(mesh_c, mesh_f, cfg)) as pool:
        for split, count in cfg["counts"].items():
            path = sroot / f"{split}.npz"
            out_paths[split] = path
            if path.exists():
                continue
            stream = cfg["streams"][split]
            rng = np.random.default_rng(np.random.SeedSequence([seed, stream]))
            sig_r = cfg["sigma_log_e_ood"] if split == "ood" else cfg["sigma_log_e_id"]
            nu_r = cfg["nu_ood"] if split == "ood" else cfg["nu_id"]
            specs = [draw_cantilever_case(rng, sig_r, nu_r, cfg) for _ in range(count)]
            ws = np.stack([sp[0] for sp in specs])
            sigmas = np.array([sp[1] for sp in specs], dtype=np.float64)
            nus = np.array([sp[2] for sp in specs], dtype=np.float64)
            txcs = np.stack([sp[3] for sp in specs])
            tycs = np.stack([sp[4] for sp in specs])
            bf = cantilever_branch_batch(ws, nus, txcs, tycs, e_sens, y_right, cfg)

            need_fine = (split == "paired")
            jobs = [(ws[i], float(nus[i]), txcs[i], tycs[i], need_fine) for i in range(count)]
            entries = list(pool.map(_gen_one_cant, jobs, chunksize=8))
            U_c = np.stack([e[0] for e in entries])
            max_res = max(float(e[2]) for e in entries)
            assert max_res < 1e-9, f"Cantilever FEM residual too high ({split}): {max_res:.2e}"
            payload = dict(
                id=(stream * 10000 + np.arange(count, dtype=np.int64)),
                w=ws.astype(np.float32), sigma_log_e=sigmas.astype(np.float32),
                nu=nus.astype(np.float32), tx_c=txcs.astype(np.float32), ty_c=tycs.astype(np.float32),
                branch=bf, U_c=U_c, max_ref_res=np.array(max_res),
            )
            if need_fine:
                payload["U_f"] = np.stack([e[1] for e in entries])
            tmp = path.with_suffix(".tmp.npz")
            np.savez(tmp, **payload)
            tmp.replace(path)
            print(f"[Cantilever Data] seed={seed} {split:6s}: n={count}, max_ref_res={max_res:.2e}", flush=True)
    return out_paths


def train_cantilever_deeponet(init_seed, data_paths, mesh_c, cfg, device, ckpt_path):
    with np.load(data_paths["train"]) as tr:
        d_branch = tr["branch"].shape[1]
    mcfg = cfg["model"]
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=True)
        mdl = CantileverDeepONet(d_branch, 7, mcfg["width_branch"], mcfg["width_trunk"], mcfg["latent_dim"]).to(device)
        mdl.load_state_dict(ck["model"])
        return mdl.eval(), float(ck["train_seconds"]), float(ck["val_rel_l2"])

    with np.load(data_paths["train"]) as tr, np.load(data_paths["val"]) as va:
        tr_b = torch.from_numpy(tr["branch"]).to(device)
        tr_u = torch.from_numpy(tr["U_c"]).to(device)
        va_b = torch.from_numpy(va["branch"]).to(device)
        va_u = torch.from_numpy(va["U_c"]).to(device)

    tf_np, hm_np = cantilever_trunk_features(mesh_c["pts"])
    t_feat = torch.from_numpy(tf_np).to(device)
    h_mask = torch.from_numpy(hm_np).to(device)

    torch.manual_seed(init_seed)
    mdl = CantileverDeepONet(d_branch, 7, mcfg["width_branch"], mcfg["width_trunk"], mcfg["latent_dim"]).to(device)
    mdl.b_mean.copy_(tr_b.mean(dim=0))
    mdl.b_std.copy_(tr_b.std(dim=0).clamp_min(1e-6))
    mdl.u_scale.copy_(tr_u.square().mean(dim=(0, 1)).sqrt().clamp_min(1e-6))

    opt = torch.optim.AdamW(mdl.parameters(), lr=mcfg["lr"], weight_decay=mcfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, mcfg["epochs"], eta_min=3e-5)
    rng = torch.Generator(device="cpu").manual_seed(init_seed)
    best_val, best_state = float("inf"), None
    t0 = perf_counter()

    def _rel_l2(p, y):
        return ((p - y).flatten(1).norm(dim=1) / y.flatten(1).norm(dim=1).clamp_min(1e-12)).mean()

    for ep in range(mcfg["epochs"]):
        mdl.train()
        for ids in torch.randperm(len(tr_b), generator=rng).split(mcfg["batch_size"]):
            opt.zero_grad(set_to_none=True)
            loss = _rel_l2(mdl(tr_b[ids], t_feat, h_mask), tr_u[ids])
            loss.backward()
            opt.step()
        sched.step()
        if (ep + 1) % 5 == 0 or ep == mcfg["epochs"] - 1:
            mdl.eval()
            with torch.inference_mode():
                vp = torch.cat([mdl(b, t_feat, h_mask) for b in va_b.split(128)], dim=0)
                vloss = float(_rel_l2(vp, va_u))
            if vloss < best_val:
                best_val = vloss
                best_state = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}

    elapsed = perf_counter() - t0
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_checkpoint(ckpt_path, {"model": best_state, "val_rel_l2": best_val, "train_seconds": elapsed})
    mdl.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    return mdl.eval(), elapsed, best_val


@torch.inference_mode()
def predict_cantilever(mdl, branch_np, mesh, device, batch=128):
    tf_np, hm_np = cantilever_trunk_features(mesh["pts"])
    t_feat = torch.from_numpy(tf_np).to(device)
    h_mask = torch.from_numpy(hm_np).to(device)
    parts = []
    for i in range(0, len(branch_np), batch):
        parts.append(mdl(torch.from_numpy(branch_np[i:i + batch]).to(device), t_feat, h_mask).cpu().numpy())
    return np.concatenate(parts, axis=0)


def _init_proc_worker(mc, mf, vc, vf, bc, bf, cfg):
    global _W_MESH_C, _W_MESH_F, _W_V2T_C, _W_V2T_F, _W_B0_C, _W_B0_F, _W_CFG
    _W_MESH_C, _W_MESH_F = mc, mf
    _W_V2T_C, _W_V2T_F = vc, vf
    _W_B0_C, _W_B0_F = bc, bf
    _W_CFG = cfg


def _proc_one_cant(job):
    w, nu_p, tx_c, ty_c, u_hat, use_fine, need_oracle, need_2mode = job
    mesh = _W_MESH_F if use_fine else _W_MESH_C
    v2t_norm = _W_V2T_F if use_fine else _W_V2T_C
    B0 = _W_B0_F if use_fine else _W_B0_C

    _, mu_tri, lam_tri = cantilever_lame_on_coords(mesh["tri_cent"], w, nu_p, _W_CFG)
    K_ff = r4.assemble_stiffness_csc(mesh, mu_tri, lam_tri)
    F_glob = assemble_cantilever_rhs(mesh, tx_c, ty_c)
    r_f = (r4.assemble_full_k_matvec(mesh, mu_tri, lam_tri, u_hat) - F_glob)[mesh["free_dofs"]]

    lv3 = r5e.build_vector_sa_amg_3rbm(K_ff, B0)
    z3_f = r5e.lift_vector_amg_v2_3rbm(lv3, r_f, cycles=2, nu=2)
    Z_3 = np.zeros((mesh["n_pts"], 2), dtype=np.float64)
    Z_3.reshape(-1)[mesh["free_dofs"]] = z3_f

    if need_2mode:
        lv2 = r4.build_vector_sa_amg(K_ff)
        Z_2 = np.zeros((mesh["n_pts"], 2), dtype=np.float64)
        Z_2.reshape(-1)[mesh["free_dofs"]] = r4.lift_vector_amg_v2(lv2, r_f, cycles=2, nu=2)
    else:
        Z_2 = None

    if need_oracle:
        Z_ex = np.zeros((mesh["n_pts"], 2), dtype=np.float64)
        Z_ex.reshape(-1)[mesh["free_dofs"]] = spsolve(K_ff, r_f)
    else:
        Z_ex = None

    sig_hat_tri, vm_hat_tri = r4.compute_element_stress_and_vm(mesh, u_hat, mu_tri, lam_tri, nu_p)
    zvm_lin_3 = r4.linearize_vm_proxy(mesh, sig_hat_tri, Z_3, mu_tri, lam_tri, nu_p)
    zvm_nl_3 = r5e.compute_nl_diff_vm_tri(mesh, sig_hat_tri, Z_3, mu_tri, lam_tri, nu_p)
    zvm_lin_2 = r4.linearize_vm_proxy(mesh, sig_hat_tri, Z_2, mu_tri, lam_tri, nu_p) if Z_2 is not None else None
    zvm_nl_2 = r5e.compute_nl_diff_vm_tri(mesh, sig_hat_tri, Z_2, mu_tri, lam_tri, nu_p) if Z_2 is not None else None
    zvm_nl_ex = r5e.compute_nl_diff_vm_tri(mesh, sig_hat_tri, Z_ex, mu_tri, lam_tri, nu_p) if Z_ex is not None else None

    vm_hat_n, zn_lin_3, zn_nl_3 = r5e.compute_nodal_vm_proxies(v2t_norm, mesh, sig_hat_tri, Z_3, mu_tri, lam_tri, nu_p)
    if Z_2 is not None:
        _, zn_lin_2, zn_nl_2 = r5e.compute_nodal_vm_proxies(v2t_norm, mesh, sig_hat_tri, Z_2, mu_tri, lam_tri, nu_p)
    else:
        zn_lin_2 = zn_nl_2 = None
    if Z_ex is not None:
        _, _, zn_nl_ex = r5e.compute_nodal_vm_proxies(v2t_norm, mesh, sig_hat_tri, Z_ex, mu_tri, lam_tri, nu_p)
    else:
        zn_nl_ex = None

    br_node, br_tri, zz_node, zz_tri = compute_cantilever_br_and_zz(mesh, u_hat, mu_tri, lam_tri, nu_p, tx_c, ty_c)
    return (
        Z_3.astype(np.float32),
        Z_2.astype(np.float32) if Z_2 is not None else None,
        Z_ex.astype(np.float32) if Z_ex is not None else None,
        vm_hat_tri.astype(np.float32),
        zvm_lin_3.astype(np.float32),
        zvm_nl_3.astype(np.float32),
        zvm_lin_2.astype(np.float32) if zvm_lin_2 is not None else None,
        zvm_nl_2.astype(np.float32) if zvm_nl_2 is not None else None,
        zvm_nl_ex.astype(np.float32) if zvm_nl_ex is not None else None,
        vm_hat_n.astype(np.float32),
        zn_lin_3.astype(np.float32),
        zn_nl_3.astype(np.float32),
        zn_lin_2.astype(np.float32) if zn_lin_2 is not None else None,
        zn_nl_2.astype(np.float32) if zn_nl_2 is not None else None,
        zn_nl_ex.astype(np.float32) if zn_nl_ex is not None else None,
        br_node.astype(np.float32), br_tri.astype(np.float32),
        zz_node.astype(np.float32), zz_tri.astype(np.float32),
        mu_tri.astype(np.float32), lam_tri.astype(np.float32),
    )


def _proc_split_cant(pool, d, pred_single, use_fine, need_oracle=True, need_2mode=True):
    n = len(pred_single)
    jobs = [
        (d["w"][i].astype(np.float64), float(d["nu"][i]), d["tx_c"][i].astype(np.float64),
         d["ty_c"][i].astype(np.float64), pred_single[i].astype(np.float64), use_fine, need_oracle, need_2mode)
        for i in range(n)
    ]
    res = list(pool.map(_proc_one_cant, jobs, chunksize=8))
    cols = list(zip(*res))
    names = [
        "Z_3", "Z_2", "Z_ex",
        "vm_hat_tri", "zvm_lin_3", "zvm_nl_3", "zvm_lin_2", "zvm_nl_2", "zvm_nl_ex",
        "vm_hat_n", "zn_lin_3", "zn_nl_3", "zn_lin_2", "zn_nl_2", "zn_nl_ex",
        "br_node", "br_tri", "zz_node", "zz_tri", "mu_tri", "lam_tri",
    ]
    return {nm: (None if cols[i][0] is None else np.stack(cols[i]).astype(np.float64)) for i, nm in enumerate(names)}


# Mabtoul CW feature helpers for cantilever
def _cant_mabtoul_node_feat(mesh, logE_n, nu_vec, pred_u, vm_hat_n):
    n_cases = len(nu_vec)
    pts = mesh["pts"]
    idx = mesh["free_nodes"]
    m = len(idx)
    d_c = np.minimum(np.hypot(pts[idx, 0], pts[idx, 1] - 0.25), np.hypot(pts[idx, 0], pts[idx, 1] - 0.75))
    h_n = np.sqrt(mesh["nodal_area"])[idx]
    return np.stack([
        np.broadcast_to((pts[idx, 0] / 4.0)[None, :], (n_cases, m)),
        np.broadcast_to(pts[idx, 1][None, :], (n_cases, m)),
        np.broadcast_to(d_c[None, :], (n_cases, m)),
        np.broadcast_to(h_n[None, :], (n_cases, m)),
        logE_n[:, idx],
        np.broadcast_to(nu_vec[:, None], (n_cases, m)),
        pred_u[:, idx, 0], pred_u[:, idx, 1], vm_hat_n[:, idx],
    ], axis=-1).reshape(-1, 9)


def _cant_mabtoul_tri_feat(mesh, logE_t, nu_vec, vm_hat_t):
    n_cases = len(nu_vec)
    cent = mesh["tri_cent"]
    m = mesh["n_tri"]
    d_c = np.minimum(np.hypot(cent[:, 0], cent[:, 1] - 0.25), np.hypot(cent[:, 0], cent[:, 1] - 0.75))
    h_t = np.sqrt(2.0 * mesh["areas"])
    return np.stack([
        np.broadcast_to((cent[:, 0] / 4.0)[None, :], (n_cases, m)),
        np.broadcast_to(cent[:, 1][None, :], (n_cases, m)),
        np.broadcast_to(d_c[None, :], (n_cases, m)),
        np.broadcast_to(h_t[None, :], (n_cases, m)),
        logE_t,
        np.broadcast_to(nu_vec[:, None], (n_cases, m)),
        vm_hat_t,
    ], axis=-1).reshape(-1, 7)


def _cant_mabtoul_nodal_stress_feat(mesh, logE_n, nu_vec, vm_hat_n):
    n_cases = len(nu_vec)
    pts = mesh["pts"]
    m = mesh["n_pts"]
    d_c = np.minimum(np.hypot(pts[:, 0], pts[:, 1] - 0.25), np.hypot(pts[:, 0], pts[:, 1] - 0.75))
    h_n = np.sqrt(mesh["nodal_area"])
    return np.stack([
        np.broadcast_to((pts[:, 0] / 4.0)[None, :], (n_cases, m)),
        np.broadcast_to(pts[:, 1][None, :], (n_cases, m)),
        np.broadcast_to(d_c[None, :], (n_cases, m)),
        np.broadcast_to(h_n[None, :], (n_cases, m)),
        logE_n,
        np.broadcast_to(nu_vec[:, None], (n_cases, m)),
        vm_hat_n,
    ], axis=-1).reshape(-1, 7)


def _apply_rel_floor(raw_s, weights, free_idx=None, rho_rel=0.10, eps_abs=1e-10):
    sq = np.maximum(raw_s, eps_abs) ** 2
    if free_idx is not None:
        wf = weights[free_idx]
        wf = wf / np.maximum(wf.sum(), 1e-30)
        if raw_s.ndim == 2:
            rms2 = (sq[:, free_idx] * wf[None, :]).sum(axis=1, keepdims=True)
            return np.sqrt(sq + (rho_rel ** 2) * rms2 + eps_abs ** 2)
        rms2 = (sq[:, free_idx, :] * wf[None, :, None]).sum(axis=1, keepdims=True)
        return np.sqrt(sq + (rho_rel ** 2) * rms2 + eps_abs ** 2)
    w = weights / np.maximum(weights.sum(), 1e-30)
    rms2 = (sq * w[None, :]).sum(axis=1, keepdims=True)
    return np.sqrt(sq + (rho_rel ** 2) * rms2 + eps_abs ** 2)


# ---------------------------------------------------------------------------
# 5. Full 5-Seed Pipeline
# ---------------------------------------------------------------------------

def run_cantilever_v6(device=None, workers=6):
    OUT.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    t_all = perf_counter()

    cpu_str = platform.processor() or "Unknown CPU"
    gpu_str = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"
    print(f"[Rev6 Task 4 Cantilever] Hardware: CPU={cpu_str} | GPU={gpu_str}", flush=True)

    mesh_c = build_cantilever_refined_mesh(h_corner=0.0265, h_outer=0.068, smooth_iters=18, verify=True)
    mesh_f = build_cantilever_refined_mesh(h_corner=0.0145, h_outer=0.0385, smooth_iters=18, verify=True)
    unit_test_cantilever(mesh_c, mesh_f)

    v2t_c = mesh_c["v2t_mat"].multiply(1.0 / np.maximum(np.asarray(mesh_c["v2t_mat"].sum(axis=1)).ravel(), 1e-30)[:, None]).tocsr()
    v2t_f = mesh_f["v2t_mat"].multiply(1.0 / np.maximum(np.asarray(mesh_f["v2t_mat"].sum(axis=1)).ravel(), 1e-30)[:, None]).tocsr()
    B0_c = r5e.build_rbm_nullspace(mesh_c["pts"][mesh_c["free_nodes"]])
    B0_f = r5e.build_rbm_nullspace(mesh_f["pts"][mesh_f["free_nodes"]])

    def _masks(mesh):
        free_n = mesh["free_nodes"]
        d_cn = np.minimum(np.hypot(mesh["pts"][:, 0], mesh["pts"][:, 1] - 0.25),
                          np.hypot(mesh["pts"][:, 0], mesh["pts"][:, 1] - 0.75))
        corner_n = (~mesh["is_dirichlet_node"]) & (d_cn <= 0.25)
        cn_idx = np.flatnonzero(corner_n)
        c_dof_eval = np.empty(2 * len(cn_idx), dtype=np.int32)
        c_dof_eval[0::2] = 2 * cn_idx
        c_dof_eval[1::2] = 2 * cn_idx + 1
        d_ct = np.minimum(np.hypot(mesh["tri_cent"][:, 0], mesh["tri_cent"][:, 1] - 0.25),
                          np.hypot(mesh["tri_cent"][:, 0], mesh["tri_cent"][:, 1] - 0.75))
        return {
            "free_n": free_n,
            "corner_n": cn_idx,
            "free_dof_eval": mesh["free_dofs"],
            "corner_dof_eval": c_dof_eval,
            "w_free_dof": np.repeat(mesh["nodal_area"][free_n], 2),
            "nodal_area": mesh["nodal_area"],
            "corner_t": np.flatnonzero(d_ct <= 0.25).astype(np.int32),
            "tri_areas": mesh["areas"],
            "h_node": np.sqrt(mesh["nodal_area"]),
            "h_tri": np.sqrt(2.0 * mesh["areas"]),
        }

    masks_c = _masks(mesh_c)
    masks_f = _masks(mesh_f)

    # Ensure data & train 5-member ensemble per seed
    data_paths_by_seed = {}
    for seed in SEEDS:
        data_paths_by_seed[seed] = ensure_cantilever_data(seed, mesh_c, mesh_f, CANT_CFG, workers=workers)
        for m_idx, off in enumerate(CANT_CFG["ensemble_offsets"]):
            ckpt = CACHE / f"seed_{seed}" / f"member_{m_idx}.pt"
            _, tr_s, vl2 = train_cantilever_deeponet(seed + off, data_paths_by_seed[seed], mesh_c, CANT_CFG, device, ckpt)
            if m_idx == 0:
                print(f"  [Cantilever Train] seed={seed} member_0: val_rel_l2={vl2:.4f}, time={tr_s:.1f}s", flush=True)

    # Val-only hyperparam lock on seed 42 Val
    with np.load(data_paths_by_seed[42]["val"]) as va42:
        va_d = {k: va42[k] for k in va42.files}
    m42, _, _ = train_cantilever_deeponet(42, data_paths_by_seed[42], mesh_c, CANT_CFG, device, CACHE / "seed_42/member_0.pt")
    va_pred = predict_cantilever(m42, va_d["branch"], mesh_c, device).astype(np.float64)
    with ProcessPoolExecutor(
        max_workers=workers, initializer=_init_proc_worker,
        initargs=(mesh_c, mesh_f, v2t_c, v2t_f, B0_c, B0_f, CANT_CFG),
    ) as pool:
        va_q = _proc_split_cant(pool, va_d, va_pred, use_fine=False, need_oracle=False, need_2mode=False)

    va_u_true = va_d["U_c"].astype(np.float64)
    va_err_d = np.abs(va_pred - va_u_true)
    n_va = len(va_u_true)
    va_vm_t_true = np.empty((n_va, mesh_c["n_tri"]), dtype=np.float64)
    for i in range(n_va):
        _, va_vm_t_true[i] = r4.compute_element_stress_and_vm(mesh_c, va_u_true[i], va_q["mu_tri"][i], va_q["lam_tri"][i], float(va_d["nu"][i]))
    va_err_vm_t = np.abs(va_q["vm_hat_tri"] - va_vm_t_true)

    val_lphys_curve = {}
    best_lphys, best_ld_w = 0.10, float("inf")
    for lp in (0.06, 0.10, 0.14):
        Wn = r4.build_mass_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], lp)
        scd = r4.apply_unstructured_scale(Wn, mesh_c["nodal_area"], va_q["Z_3"], CANT_CFG, free_idx=masks_c["free_n"])
        wd = 2.0 * value_at_coverage((va_err_d.reshape(n_va, -1)[:, masks_c["free_dof_eval"]] / scd.reshape(n_va, -1)[:, masks_c["free_dof_eval"]]).max(axis=1), 0.90) * scd.reshape(n_va, -1)[:, masks_c["free_dof_eval"]].mean()
        val_lphys_curve[f"{lp:.2f}"] = float(wd)
        if wd < best_ld_w:
            best_ld_w, best_lphys = wd, lp

    val_ch_curve = {}
    best_ch_vm, best_cvm_w = 1.5, float("inf")
    best_ch_d, best_cd_w = 1.5, float("inf")
    for ch in (1.5, 2.0, 2.5):
        Wt_loc = r5e.build_local_h_envelope_matrix(mesh_c["tri_cent"], mesh_c["areas"], masks_c["h_tri"], ch)
        Wn_loc = r5e.build_local_h_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], masks_c["h_node"], ch)
        sc_vm = r4.apply_unstructured_scale(Wt_loc, mesh_c["areas"], va_q["zvm_nl_3"], CANT_CFG)
        w_vm = 2.0 * value_at_coverage((va_err_vm_t / np.maximum(sc_vm, 1e-12)).max(axis=1), 0.90) * sc_vm.mean()
        sc_d = r4.apply_unstructured_scale(Wn_loc, mesh_c["nodal_area"], va_q["Z_3"], CANT_CFG, free_idx=masks_c["free_n"])
        w_d = 2.0 * value_at_coverage((va_err_d.reshape(n_va, -1)[:, masks_c["free_dof_eval"]] / sc_d.reshape(n_va, -1)[:, masks_c["free_dof_eval"]]).max(axis=1), 0.90) * sc_d.reshape(n_va, -1)[:, masks_c["free_dof_eval"]].mean()
        val_ch_curve[f"{ch:.1f}"] = {"vm_nl_m90_val": float(w_vm), "disp_m90_val": float(w_d)}
        if w_vm < best_cvm_w:
            best_cvm_w, best_ch_vm = w_vm, ch
        if w_d < best_cd_w:
            best_cd_w, best_ch_d = w_d, ch

    CANT_CFG["locked_l_phys"] = float(best_lphys)
    CANT_CFG["locked_c_h_vm"] = float(best_ch_vm)
    CANT_CFG["locked_c_h_disp"] = float(best_ch_d)
    print(f"[Cantilever Val Lock] l_phys={best_lphys:.2f} (w={best_ld_w:.4f}), c_h_vm={best_ch_vm:.1f}, c_h_disp={best_ch_d:.1f}, curve={val_ch_curve}", flush=True)

    # Prebuild sparse envelope matrices
    Wn_fix_c = r4.build_mass_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], best_lphys)
    Wn_fix_f = r4.build_mass_envelope_matrix(mesh_f["pts"], mesh_f["nodal_area"], best_lphys)
    Wt_fix_c = r4.build_mass_envelope_matrix(mesh_c["tri_cent"], mesh_c["areas"], best_lphys)
    Wt_fix_f = r4.build_mass_envelope_matrix(mesh_f["tri_cent"], mesh_f["areas"], best_lphys)

    Wt_loc_c = r5e.build_local_h_envelope_matrix(mesh_c["tri_cent"], mesh_c["areas"], masks_c["h_tri"], best_ch_vm)
    Wt_loc_f = r5e.build_local_h_envelope_matrix(mesh_f["tri_cent"], mesh_f["areas"], masks_f["h_tri"], best_ch_vm)
    Wn_loc_vm_c = r5e.build_local_h_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], masks_c["h_node"], best_ch_vm)
    Wn_loc_vm_f = r5e.build_local_h_envelope_matrix(mesh_f["pts"], mesh_f["nodal_area"], masks_f["h_node"], best_ch_vm)
    Wn_loc_d_c = r5e.build_local_h_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], masks_c["h_node"], best_ch_d)
    Wn_loc_d_f = r5e.build_local_h_envelope_matrix(mesh_f["pts"], mesh_f["nodal_area"], masks_f["h_node"], best_ch_d)

    disp_methods = (
        "Uniform-CP",
        "BR/Verfurth FEM + CP",
        "Zienkiewicz-Zhu + CP",
        "Mabtoul-adapted CW (GBR)",
        "Jha Corrector + Unif-CP",
        "Jha Corrector + OpRes-CP",
        "5-Ens. (same center)",
        "5-Ens. (mean center)",
        "OpRes-CP (2-mode Fixed-l)",
        "OpRes-CP (3-RBM Fixed-l)",
        "OpRes-CP (3-RBM Local-h)",
        "OpRes-CP (Exact K^-1, Local-h)",
    )
    vm_methods = (
        "Uniform-CP",
        "BR/Verfurth FEM + CP",
        "Zienkiewicz-Zhu + CP",
        "Mabtoul-adapted CW (GBR)",
        "Jha Corrector + Unif-CP",
        "Jha Corrector + OpRes-CP",
        "5-Ens. (same center)",
        "5-Ens. (mean center)",
        "OpRes-CP (2-mode Fixed-l + Gateaux)",
        "OpRes-CP (2-mode Fixed-l + NL-Diff)",
        "OpRes-CP (3-RBM Fixed-l + Gateaux)",
        "OpRes-CP (3-RBM Fixed-l + NL-Diff)",
        "OpRes-CP (3-RBM Local-h + Gateaux)",
        "OpRes-CP (3-RBM Local-h + NL-Diff)",
        "OpRes-CP (Exact K^-1, Local-h + NL-Diff)",
    )

    per_seed = {}
    boot_buf = {
        sp: {
            "displacement": {m: {"cov": [], "act": [], "m90": []} for m in disp_methods},
            "von_mises_elem": {m: {"cov": [], "act": [], "m90": []} for m in vm_methods},
            "von_mises_nodal": {m: {"cov": [], "act": [], "m90": []} for m in vm_methods},
        }
        for sp in ("id", "fine_paired", "ood_lame")
    }

    for seed in SEEDS:
        paths = data_paths_by_seed[seed]
        sroot = CACHE / f"seed_{seed}"
        models, train_times, val_errs = [], [], []
        for m_idx in range(5):
            mdl, t_tr, v_l2 = train_cantilever_deeponet(seed, paths, mesh_c, CANT_CFG, device, sroot / f"member_{m_idx}.pt")
            models.append(mdl); train_times.append(t_tr); val_errs.append(v_l2)

        with np.load(paths["val"]) as va:
            va_sp_d = {k: va[k] for k in va.files}
        va_stack = np.stack([predict_cantilever(m, va_sp_d["branch"], mesh_c, device) for m in models], axis=0)
        ens_floor = max(float(0.05 * np.median(va_stack.std(axis=0, ddof=1)[:, masks_c["free_n"]])), 1e-8)

        # Fit Mabtoul GBR strictly on Val (200 cases)
        va_p0 = va_stack[0].astype(np.float64)
        va_u0 = va_sp_d["U_c"].astype(np.float64)
        va_vmt_tr = np.empty((len(va_u0), mesh_c["n_tri"]), dtype=np.float64)
        va_vmt_ht = np.empty((len(va_u0), mesh_c["n_tri"]), dtype=np.float64)
        va_vmn_tr = np.empty((len(va_u0), mesh_c["n_pts"]), dtype=np.float64)
        va_vmn_ht = np.empty((len(va_u0), mesh_c["n_pts"]), dtype=np.float64)
        va_logE_n = np.empty((len(va_u0), mesh_c["n_pts"]), dtype=np.float64)
        va_logE_t = np.empty((len(va_u0), mesh_c["n_tri"]), dtype=np.float64)
        for i in range(len(va_u0)):
            nu_i = float(va_sp_d["nu"][i])
            va_logE_n[i], _, _ = cantilever_lame_on_coords(mesh_c["pts"], va_sp_d["w"][i].astype(np.float64), nu_i, CANT_CFG)
            va_logE_t[i], mu_t, lam_t = cantilever_lame_on_coords(mesh_c["tri_cent"], va_sp_d["w"][i].astype(np.float64), nu_i, CANT_CFG)
            st_tr, va_vmt_tr[i] = r4.compute_element_stress_and_vm(mesh_c, va_u0[i], mu_t, lam_t, nu_i)
            st_ht, va_vmt_ht[i] = r4.compute_element_stress_and_vm(mesh_c, va_p0[i], mu_t, lam_t, nu_i)
            _, va_vmn_tr[i] = r5e.recover_nodal_stress_and_vm(v2t_c, st_tr, nu_i)
            _, va_vmn_ht[i] = r5e.recover_nodal_stress_and_vm(v2t_c, st_ht, nu_i)

        va_nu = va_sp_d["nu"].astype(np.float64)
        X_va_d = _cant_mabtoul_node_feat(mesh_c, va_logE_n, va_nu, va_p0, va_vmn_ht)
        gbr_ux = HistGradientBoostingRegressor(max_depth=5, max_iter=100, random_state=seed).fit(
            X_va_d, np.log(np.abs(va_p0 - va_u0)[:, masks_c["free_n"], 0].ravel() + 1e-6))
        gbr_uy = HistGradientBoostingRegressor(max_depth=5, max_iter=100, random_state=seed).fit(
            X_va_d, np.log(np.abs(va_p0 - va_u0)[:, masks_c["free_n"], 1].ravel() + 1e-6))
        gbr_vmt = HistGradientBoostingRegressor(max_depth=5, max_iter=100, random_state=seed).fit(
            _cant_mabtoul_tri_feat(mesh_c, va_logE_t, va_nu, va_vmt_ht),
            np.log(np.abs(va_vmt_ht - va_vmt_tr).ravel() + 1e-6))
        gbr_vmn = HistGradientBoostingRegressor(max_depth=5, max_iter=100, random_state=seed).fit(
            _cant_mabtoul_nodal_stress_feat(mesh_c, va_logE_n, va_nu, va_vmn_ht),
            np.log(np.abs(va_vmn_ht - va_vmn_tr).ravel() + 1e-6))

        def _build_split(pool, sp_name, use_fine):
            with np.load(paths[sp_name]) as raw:
                d = {k: raw[k] for k in raw.files}
            mesh = mesh_f if use_fine else mesh_c
            v2t_n = v2t_f if use_fine else v2t_c
            masks = masks_f if use_fine else masks_c
            Wn_fix = Wn_fix_f if use_fine else Wn_fix_c
            Wt_fix = Wt_fix_f if use_fine else Wt_fix_c
            Wn_loc_d = Wn_loc_d_f if use_fine else Wn_loc_d_c
            Wn_loc_vm = Wn_loc_vm_f if use_fine else Wn_loc_vm_c
            Wt_loc = Wt_loc_f if use_fine else Wt_loc_c

            u_true = d["U_f" if use_fine else "U_c"].astype(np.float64)
            stack = np.stack([predict_cantilever(m, d["branch"], mesh, device).astype(np.float64) for m in models], axis=0)
            p_single, p_ens_mean = stack[0], stack.mean(axis=0)
            p_ens_std = np.hypot(stack.std(axis=0, ddof=1), ens_floor)

            qnt = _proc_split_cant(pool, d, p_single, use_fine=use_fine, need_oracle=True, need_2mode=True)
            n = len(u_true)

            vm_t_true = np.empty((n, mesh["n_tri"]), dtype=np.float64)
            vm_n_true = np.empty((n, mesh["n_pts"]), dtype=np.float64)
            vm_t_ens_all = np.empty((5, n, mesh["n_tri"]), dtype=np.float64)
            vm_n_ens_all = np.empty((5, n, mesh["n_pts"]), dtype=np.float64)
            vm_t_ens_mean = np.empty((n, mesh["n_tri"]), dtype=np.float64)
            vm_n_ens_mean = np.empty((n, mesh["n_pts"]), dtype=np.float64)
            vm_t_jha = np.empty((n, mesh["n_tri"]), dtype=np.float64)
            vm_n_jha = np.empty((n, mesh["n_pts"]), dtype=np.float64)
            logE_n = np.empty((n, mesh["n_pts"]), dtype=np.float64)
            logE_t = np.empty((n, mesh["n_tri"]), dtype=np.float64)

            u_jha = p_single - qnt["Z_3"]
            for i in range(n):
                mu_t, lam_t, nu_i = qnt["mu_tri"][i], qnt["lam_tri"][i], float(d["nu"][i])
                logE_n[i], _, _ = cantilever_lame_on_coords(mesh["pts"], d["w"][i].astype(np.float64), nu_i, CANT_CFG)
                logE_t[i], _, _ = cantilever_lame_on_coords(mesh["tri_cent"], d["w"][i].astype(np.float64), nu_i, CANT_CFG)
                st_tr, vm_t_true[i] = r4.compute_element_stress_and_vm(mesh, u_true[i], mu_t, lam_t, nu_i)
                _, vm_n_true[i] = r5e.recover_nodal_stress_and_vm(v2t_n, st_tr, nu_i)
                st_jh, vm_t_jha[i] = r4.compute_element_stress_and_vm(mesh, u_jha[i], mu_t, lam_t, nu_i)
                _, vm_n_jha[i] = r5e.recover_nodal_stress_and_vm(v2t_n, st_jh, nu_i)
                st_em, vm_t_ens_mean[i] = r4.compute_element_stress_and_vm(mesh, p_ens_mean[i], mu_t, lam_t, nu_i)
                _, vm_n_ens_mean[i] = r5e.recover_nodal_stress_and_vm(v2t_n, st_em, nu_i)
                for m_idx in range(5):
                    st_m, vm_t_ens_all[m_idx, i] = r4.compute_element_stress_and_vm(mesh, stack[m_idx, i], mu_t, lam_t, nu_i)
                    _, vm_n_ens_all[m_idx, i] = r5e.recover_nodal_stress_and_vm(v2t_n, st_m, nu_i)

            vm_t_ens_std = np.hypot(vm_t_ens_all.std(axis=0, ddof=1), 1e-6)
            vm_n_ens_std = np.hypot(vm_n_ens_all.std(axis=0, ddof=1), 1e-6)
            qnt_jha = _proc_split_cant(pool, d, u_jha, use_fine=use_fine, need_oracle=False, need_2mode=False)

            nu_v = d["nu"].astype(np.float64)
            Xd = _cant_mabtoul_node_feat(mesh, logE_n, nu_v, p_single, qnt["vm_hat_n"])
            sm_d = np.ones_like(p_single)
            sm_d[:, masks["free_n"], 0] = np.exp(np.clip(gbr_ux.predict(Xd), -20.0, 10.0)).reshape(n, len(masks["free_n"]))
            sm_d[:, masks["free_n"], 1] = np.exp(np.clip(gbr_uy.predict(Xd), -20.0, 10.0)).reshape(n, len(masks["free_n"]))
            sm_d = _apply_rel_floor(sm_d, mesh["nodal_area"], free_idx=masks["free_n"])
            sm_vmt = _apply_rel_floor(np.exp(np.clip(gbr_vmt.predict(_cant_mabtoul_tri_feat(mesh, logE_t, nu_v, qnt["vm_hat_tri"])), -20.0, 10.0)).reshape(n, mesh["n_tri"]), mesh["areas"])
            sm_vmn = _apply_rel_floor(np.exp(np.clip(gbr_vmn.predict(_cant_mabtoul_nodal_stress_feat(mesh, logE_n, nu_v, qnt["vm_hat_n"])), -20.0, 10.0)).reshape(n, mesh["n_pts"]), mesh["nodal_area"])

            ones_n = np.ones_like(p_single)
            ones_t = np.ones_like(vm_t_true)
            ones_vn = np.ones_like(vm_n_true)

            sd_br = np.repeat(r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["br_node"], CANT_CFG, free_idx=masks["free_n"])[:, :, None], 2, axis=2)
            sd_zz = np.repeat(r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["zz_node"], CANT_CFG, free_idx=masks["free_n"])[:, :, None], 2, axis=2)

            d_arms = {
                "Uniform-CP": (p_single, ones_n),
                "BR/Verfurth FEM + CP": (p_single, sd_br),
                "Zienkiewicz-Zhu + CP": (p_single, sd_zz),
                "Mabtoul-adapted CW (GBR)": (p_single, sm_d),
                "Jha Corrector + Unif-CP": (u_jha, ones_n),
                "Jha Corrector + OpRes-CP": (u_jha, r4.apply_unstructured_scale(Wn_loc_d, mesh["nodal_area"], qnt_jha["Z_3"], CANT_CFG, free_idx=masks["free_n"])),
                "5-Ens. (same center)": (p_single, p_ens_std),
                "5-Ens. (mean center)": (p_ens_mean, p_ens_std),
                "OpRes-CP (2-mode Fixed-l)": (p_single, r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["Z_2"], CANT_CFG, free_idx=masks["free_n"])),
                "OpRes-CP (3-RBM Fixed-l)": (p_single, r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["Z_3"], CANT_CFG, free_idx=masks["free_n"])),
                "OpRes-CP (3-RBM Local-h)": (p_single, r4.apply_unstructured_scale(Wn_loc_d, mesh["nodal_area"], qnt["Z_3"], CANT_CFG, free_idx=masks["free_n"])),
                "OpRes-CP (Exact K^-1, Local-h)": (p_single, r4.apply_unstructured_scale(Wn_loc_d, mesh["nodal_area"], qnt["Z_ex"], CANT_CFG, free_idx=masks["free_n"])),
            }
            vt_arms = {
                "Uniform-CP": (qnt["vm_hat_tri"], ones_t),
                "BR/Verfurth FEM + CP": (qnt["vm_hat_tri"], r4.apply_unstructured_scale(Wt_fix, mesh["areas"], qnt["br_tri"], CANT_CFG)),
                "Zienkiewicz-Zhu + CP": (qnt["vm_hat_tri"], r4.apply_unstructured_scale(Wt_fix, mesh["areas"], qnt["zz_tri"], CANT_CFG)),
                "Mabtoul-adapted CW (GBR)": (qnt["vm_hat_tri"], sm_vmt),
                "Jha Corrector + Unif-CP": (vm_t_jha, ones_t),
                "Jha Corrector + OpRes-CP": (vm_t_jha, r4.apply_unstructured_scale(Wt_loc, mesh["areas"], qnt_jha["zvm_nl_3"], CANT_CFG)),
                "5-Ens. (same center)": (qnt["vm_hat_tri"], vm_t_ens_std),
                "5-Ens. (mean center)": (vm_t_ens_mean, vm_t_ens_std),
                "OpRes-CP (2-mode Fixed-l + Gateaux)": (qnt["vm_hat_tri"], r4.apply_unstructured_scale(Wt_fix, mesh["areas"], qnt["zvm_lin_2"], CANT_CFG)),
                "OpRes-CP (2-mode Fixed-l + NL-Diff)": (qnt["vm_hat_tri"], r4.apply_unstructured_scale(Wt_fix, mesh["areas"], qnt["zvm_nl_2"], CANT_CFG)),
                "OpRes-CP (3-RBM Fixed-l + Gateaux)": (qnt["vm_hat_tri"], r4.apply_unstructured_scale(Wt_fix, mesh["areas"], qnt["zvm_lin_3"], CANT_CFG)),
                "OpRes-CP (3-RBM Fixed-l + NL-Diff)": (qnt["vm_hat_tri"], r4.apply_unstructured_scale(Wt_fix, mesh["areas"], qnt["zvm_nl_3"], CANT_CFG)),
                "OpRes-CP (3-RBM Local-h + Gateaux)": (qnt["vm_hat_tri"], r4.apply_unstructured_scale(Wt_loc, mesh["areas"], qnt["zvm_lin_3"], CANT_CFG)),
                "OpRes-CP (3-RBM Local-h + NL-Diff)": (qnt["vm_hat_tri"], r4.apply_unstructured_scale(Wt_loc, mesh["areas"], qnt["zvm_nl_3"], CANT_CFG)),
                "OpRes-CP (Exact K^-1, Local-h + NL-Diff)": (qnt["vm_hat_tri"], r4.apply_unstructured_scale(Wt_loc, mesh["areas"], qnt["zvm_nl_ex"], CANT_CFG)),
            }
            vn_arms = {
                "Uniform-CP": (qnt["vm_hat_n"], ones_vn),
                "BR/Verfurth FEM + CP": (qnt["vm_hat_n"], r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["br_node"], CANT_CFG)),
                "Zienkiewicz-Zhu + CP": (qnt["vm_hat_n"], r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["zz_node"], CANT_CFG)),
                "Mabtoul-adapted CW (GBR)": (qnt["vm_hat_n"], sm_vmn),
                "Jha Corrector + Unif-CP": (vm_n_jha, ones_vn),
                "Jha Corrector + OpRes-CP": (vm_n_jha, r4.apply_unstructured_scale(Wn_loc_vm, mesh["nodal_area"], qnt_jha["zn_nl_3"], CANT_CFG)),
                "5-Ens. (same center)": (qnt["vm_hat_n"], vm_n_ens_std),
                "5-Ens. (mean center)": (vm_n_ens_mean, vm_n_ens_std),
                "OpRes-CP (2-mode Fixed-l + Gateaux)": (qnt["vm_hat_n"], r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["zn_lin_2"], CANT_CFG)),
                "OpRes-CP (2-mode Fixed-l + NL-Diff)": (qnt["vm_hat_n"], r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["zn_nl_2"], CANT_CFG)),
                "OpRes-CP (3-RBM Fixed-l + Gateaux)": (qnt["vm_hat_n"], r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["zn_lin_3"], CANT_CFG)),
                "OpRes-CP (3-RBM Fixed-l + NL-Diff)": (qnt["vm_hat_n"], r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["zn_nl_3"], CANT_CFG)),
                "OpRes-CP (3-RBM Local-h + Gateaux)": (qnt["vm_hat_n"], r4.apply_unstructured_scale(Wn_loc_vm, mesh["nodal_area"], qnt["zn_lin_3"], CANT_CFG)),
                "OpRes-CP (3-RBM Local-h + NL-Diff)": (qnt["vm_hat_n"], r4.apply_unstructured_scale(Wn_loc_vm, mesh["nodal_area"], qnt["zn_nl_3"], CANT_CFG)),
                "OpRes-CP (Exact K^-1, Local-h + NL-Diff)": (qnt["vm_hat_n"], r4.apply_unstructured_scale(Wn_loc_vm, mesh["nodal_area"], qnt["zn_nl_ex"], CANT_CFG)),
            }

            def _rl2(a, b):
                return np.linalg.norm((a - b).reshape(n, -1), axis=1) / np.maximum(np.linalg.norm(b.reshape(n, -1), axis=1), 1e-12)

            pt_err = {
                "single_disp_rel_l2": float(_rl2(p_single, u_true).mean()),
                "ens5_mean_disp_rel_l2": float(_rl2(p_ens_mean, u_true).mean()),
                "jha_3rbm_disp_rel_l2": float(_rl2(u_jha, u_true).mean()),
                "single_vm_rel_l2": float(_rl2(qnt["vm_hat_tri"], vm_t_true).mean()),
                "jha_3rbm_vm_rel_l2": float(_rl2(vm_t_jha, vm_t_true).mean()),
            }
            return d, masks, u_true, vm_t_true, vm_n_true, d_arms, vt_arms, vn_arms, pt_err

        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_proc_worker,
            initargs=(mesh_c, mesh_f, v2t_c, v2t_f, B0_c, B0_f, CANT_CFG),
        ) as pool:
            cal_sp = _build_split(pool, "cal", use_fine=False)
            id_sp = _build_split(pool, "id", use_fine=False)
            fine_sp = _build_split(pool, "paired", use_fine=True)
            ood_sp = _build_split(pool, "ood", use_fine=False)

        _, cal_masks, cal_u, cal_vmt, cal_vmn, cal_d, cal_vt, cal_vn, _ = cal_sp
        q_d = {m: quantile((np.abs(cal_d[m][0] - cal_u).reshape(len(cal_u), -1)[:, cal_masks["free_dof_eval"]] /
                            np.maximum(cal_d[m][1].reshape(len(cal_u), -1)[:, cal_masks["free_dof_eval"]], 1e-12)).max(axis=1), 0.10) for m in disp_methods}
        q_vt = {m: quantile((np.abs(cal_vt[m][0] - cal_vmt) / np.maximum(cal_vt[m][1], 1e-12)).max(axis=1), 0.10) for m in vm_methods}
        q_vn = {m: quantile((np.abs(cal_vn[m][0] - cal_vmn) / np.maximum(cal_vn[m][1], 1e-12)).max(axis=1), 0.10) for m in vm_methods}

        if seed == 42:
            ch_id, sc_id = id_sp[6]["OpRes-CP (3-RBM Local-h + NL-Diff)"]
            np.savez(
                OUT / "cantilever_example_s42.npz",
                pts_c=mesh_c["pts"], tris_c=mesh_c["tris"],
                vm_true_c=id_sp[3][0], vm_hat_c=ch_id[0],
                vm_err_c=np.abs(ch_id[0] - id_sp[3][0]),
                vm_opres_width_c=(2.0 * q_vt["OpRes-CP (3-RBM Local-h + NL-Diff)"] * sc_id[0]),
            )

        seed_splits = {}
        for sp_key, sp_pkg in (("id", id_sp), ("fine_paired", fine_sp), ("ood_lame", ood_sp)):
            _, sp_masks, y_u, y_vmt, y_vmn, sp_d, sp_vt, sp_vn, pt_err = sp_pkg
            d_res, vt_res, vn_res = {}, {}, {}
            for m in disp_methods:
                c, sc = sp_d[m]
                met, cv, av, mv = r5e._eval_band_detailed(np.abs(c - y_u), sc, sp_masks["w_free_dof"], q_d[m],
                                                          eval_mask=sp_masks["free_dof_eval"], hole_mask=sp_masks["corner_dof_eval"])
                d_res[m] = met
                boot_buf[sp_key]["displacement"][m]["cov"].append(cv)
                boot_buf[sp_key]["displacement"][m]["act"].append(av)
                boot_buf[sp_key]["displacement"][m]["m90"].append(mv)
            for m in vm_methods:
                c, sc = sp_vt[m]
                met, cv, av, mv = r5e._eval_band_detailed(np.abs(c - y_vmt), sc, sp_masks["tri_areas"], q_vt[m],
                                                          eval_mask=None, hole_mask=sp_masks["corner_t"])
                vt_res[m] = met
                boot_buf[sp_key]["von_mises_elem"][m]["cov"].append(cv)
                boot_buf[sp_key]["von_mises_elem"][m]["act"].append(av)
                boot_buf[sp_key]["von_mises_elem"][m]["m90"].append(mv)

                cn, scn = sp_vn[m]
                met_n, cv_n, av_n, mv_n = r5e._eval_band_detailed(np.abs(cn - y_vmn), scn, sp_masks["nodal_area"], q_vn[m],
                                                                  eval_mask=None, hole_mask=sp_masks["corner_n"])
                vn_res[m] = met_n
                boot_buf[sp_key]["von_mises_nodal"][m]["cov"].append(cv_n)
                boot_buf[sp_key]["von_mises_nodal"][m]["act"].append(av_n)
                boot_buf[sp_key]["von_mises_nodal"][m]["m90"].append(mv_n)
            seed_splits[sp_key] = {"point_error": pt_err, "displacement": d_res, "von_mises_elem": vt_res, "von_mises_nodal": vn_res}

        # Energy contraction & kappa audit on 20 fields/split (2-mode vs 3-RBM)
        contr = {}
        for sp_key, sp_pkg, use_f in (("id", id_sp, False), ("fine_paired", fine_sp, True), ("ood_lame", ood_sp, False)):
            d_raw = sp_pkg[0]
            mesh_u = mesh_f if use_f else mesh_c
            B0_u = B0_f if use_f else B0_c
            e2_vals, e3_vals, k2_vals, k3_vals = [], [], [], []
            rng_pi = np.random.default_rng(np.random.SeedSequence([seed, 9799, int(use_f)]))
            for i in range(20):
                _, mu_t, lam_t = cantilever_lame_on_coords(mesh_u["tri_cent"], d_raw["w"][i].astype(np.float64), float(d_raw["nu"][i]), CANT_CFG)
                K_ff = r4.assemble_stiffness_csc(mesh_u, mu_t, lam_t)
                init = rng_pi.normal(size=K_ff.shape[0])
                lv3 = r5e.build_vector_sa_amg_3rbm(K_ff, B0_u)
                lv2 = r4.build_vector_sa_amg(K_ff)
                e3_vals.append(r4.power_iter_energy_vector(K_ff, lambda r: r5e.lift_vector_amg_v2_3rbm(lv3, r, cycles=2, nu=2), init))
                e2_vals.append(r4.power_iter_energy_vector(K_ff, lambda r: r4.lift_vector_amg_v2(lv2, r, cycles=2, nu=2), init))
                _, _, k3 = r5e.lanczos_mk_spectrum(K_ff, lambda r: r5e.vector_amg_vcycle_b(lv3, r, idx=0, nu=2), steps=55)
                _, _, k2 = r5e.lanczos_mk_spectrum(K_ff, lambda r: r4.vector_amg_vcycle(lv2, r, idx=0, nu=2), steps=55)
                k3_vals.append(k3); k2_vals.append(k2)
            contr[sp_key] = {
                "mode3_energy_mean": float(np.mean(e3_vals)),
                "mode3_energy_max": float(np.max(e3_vals)),
                "mode3_frac_lt_1": float(np.mean([v < 1.0 for v in e3_vals])),
                "mode3_kappa_mean": float(np.mean(k3_vals)),
                "mode2_energy_mean": float(np.mean(e2_vals)),
                "mode2_energy_max": float(np.max(e2_vals)),
                "mode2_kappa_mean": float(np.mean(k2_vals)),
            }

        # P50 latency breakdown on T_c & T_f (20 cases)
        timings = {}
        for t_lbl, d_raw, mesh_u, B0_u, Wn_u, Wt_u in (
            ("coarse", id_sp[0], mesh_c, B0_c, Wn_loc_d_c, Wt_loc_c),
            ("fine", fine_sp[0], mesh_f, B0_f, Wn_loc_d_f, Wt_loc_f),
        ):
            tf_np_u, hm_np_u = cantilever_trunk_features(mesh_u["pts"])
            tf_u = torch.from_numpy(tf_np_u).to(device)
            hm_u = torch.from_numpy(hm_np_u).to(device)
            _ = predict_cantilever(models[0], d_raw["branch"][:1], mesh_u, device, batch=1)
            _, mu_w, lam_w = cantilever_lame_on_coords(mesh_u["tri_cent"], d_raw["w"][0].astype(np.float64), float(d_raw["nu"][0]), CANT_CFG)
            K_w = r4.assemble_stiffness_csc(mesh_u, mu_w, lam_w)
            lv_w = r5e.build_vector_sa_amg_3rbm(K_w, B0_u)
            _ = r5e.lift_vector_amg_v2_3rbm(lv_w, np.ones(mesh_u["n_free_dofs"]), cycles=2, nu=2)
            t_nn1, t_nn5, t_fem, t_spmv, t_set3, t_sol3, t_env, t_orac, t_var, t_fix = [], [], [], [], [], [], [], [], [], []
            for i in range(20):
                bi = torch.from_numpy(d_raw["branch"][i:i + 1]).to(device)
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                t0 = perf_counter_ns()
                with torch.inference_mode():
                    u_p = models[0](bi, tf_u, hm_u)[0].cpu().numpy().astype(np.float64)
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                tn1 = (perf_counter_ns() - t0) / 1e6; t_nn1.append(tn1)

                t0 = perf_counter_ns()
                with torch.inference_mode():
                    for m in models:
                        _ = m(bi, tf_u, hm_u).cpu().numpy()
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                t_nn5.append((perf_counter_ns() - t0) / 1e6)

                w_i, nu_i = d_raw["w"][i].astype(np.float64), float(d_raw["nu"][i])
                tx_i, ty_i = d_raw["tx_c"][i].astype(np.float64), d_raw["ty_c"][i].astype(np.float64)
                t0 = perf_counter_ns()
                _, mu_t, lam_t = cantilever_lame_on_coords(mesh_u["tri_cent"], w_i, nu_i, CANT_CFG)
                K_ff = r4.assemble_stiffness_csc(mesh_u, mu_t, lam_t)
                F_g = assemble_cantilever_rhs(mesh_u, tx_i, ty_i)
                r_f = (r4.assemble_full_k_matvec(mesh_u, mu_t, lam_t, u_p) - F_g)[mesh_u["free_dofs"]]
                tfem = (perf_counter_ns() - t0) / 1e6; t_fem.append(tfem)

                u_free = u_p.reshape(-1)[mesh_u["free_dofs"]]
                t0 = perf_counter_ns()
                _ = K_ff @ u_free - assemble_cantilever_rhs(mesh_u, tx_i, ty_i)[mesh_u["free_dofs"]]
                tspm = (perf_counter_ns() - t0) / 1e6; t_spmv.append(tspm)

                t0 = perf_counter_ns()
                lv3 = r5e.build_vector_sa_amg_3rbm(K_ff, B0_u)
                tset = (perf_counter_ns() - t0) / 1e6; t_set3.append(tset)

                t0 = perf_counter_ns()
                z_f = r5e.lift_vector_amg_v2_3rbm(lv3, r_f, cycles=2, nu=2)
                tsol = (perf_counter_ns() - t0) / 1e6; t_sol3.append(tsol)

                t0 = perf_counter_ns()
                _ = spsolve(K_ff, r_f)
                t_orac.append((perf_counter_ns() - t0) / 1e6)

                Z_tmp = np.zeros((mesh_u["n_pts"], 2), dtype=np.float64)
                Z_tmp.reshape(-1)[mesh_u["free_dofs"]] = z_f
                t0 = perf_counter_ns()
                sh, _ = r4.compute_element_stress_and_vm(mesh_u, u_p, mu_t, lam_t, nu_i)
                zvm = r5e.compute_nl_diff_vm_tri(mesh_u, sh, Z_tmp, mu_t, lam_t, nu_i)
                _ = r4.apply_unstructured_scale(Wn_u, mesh_u["nodal_area"], Z_tmp[None], CANT_CFG, free_idx=mesh_u["free_nodes"])
                _ = r4.apply_unstructured_scale(Wt_u, mesh_u["areas"], zvm[None], CANT_CFG)
                tenv = (perf_counter_ns() - t0) / 1e6; t_env.append(tenv)

                t_var.append(tn1 + tfem + tset + tsol + tenv)
                t_fix.append(tn1 + tspm + tsol + tenv)
            timings[t_lbl] = {
                "single_deeponet_gpu_ms": float(np.median(t_nn1)),
                "ensemble_5_gpu_ms": float(np.median(t_nn5)),
                "fem_assembly_res_cpu_ms": float(np.median(t_fem)),
                "fixed_mat_spmv_res_cpu_ms": float(np.median(t_spmv)),
                "amg_setup_3rbm_cpu_ms": float(np.median(t_set3)),
                "amg_solve_3rbm_cpu_ms": float(np.median(t_sol3)),
                "env_nldiff_cpu_ms": float(np.median(t_env)),
                "exact_spsolve_cpu_ms": float(np.median(t_orac)),
                "per_case_varying_mat_total_ms": float(np.median(t_var)),
                "fixed_mat_amortized_total_ms": float(np.median(t_fix)),
            }

        per_seed[str(seed)] = {
            "train_time_single_s": float(train_times[0]),
            "train_time_ens5_s": float(sum(train_times)),
            "val_rel_l2_single": float(val_errs[0]),
            "splits": seed_splits,
            "energy_contraction": contr,
            "timings": timings,
        }
        d_op = seed_splits["id"]["displacement"]["OpRes-CP (3-RBM Local-h)"]
        v_op = seed_splits["id"]["von_mises_elem"]["OpRes-CP (3-RBM Local-h + NL-Diff)"]
        vf_op = seed_splits["fine_paired"]["von_mises_elem"]["OpRes-CP (3-RBM Local-h + NL-Diff)"]
        print(f"  seed={seed} | ID Disp={100*d_op['coverage']:.1f}%/{d_op['matched90_width']:.4f} | "
              f"ID vM={100*v_op['coverage']:.1f}%/{v_op['matched90_width']:.3f} | Fine vM={100*vf_op['coverage']:.1f}% | "
              f"||I-BK||_K(3-RBM/2-mode)={contr['id']['mode3_energy_mean']:.3f}/{contr['id']['mode2_energy_mean']:.3f}", flush=True)

    summary = {
        "train_time_single_s": _seed_stats([per_seed[str(s)]["train_time_single_s"] for s in SEEDS]),
        "train_time_ens5_s": _seed_stats([per_seed[str(s)]["train_time_ens5_s"] for s in SEEDS]),
        "val_rel_l2_single": _seed_stats([per_seed[str(s)]["val_rel_l2_single"] for s in SEEDS]),
        "splits": {}, "energy_contraction": {}, "timings": {}, "bootstrap": {},
    }
    for sp_k in ("id", "fine_paired", "ood_lame"):
        summary["energy_contraction"][sp_k] = {
            mk: _seed_stats([per_seed[str(s)]["energy_contraction"][sp_k][mk] for s in SEEDS])
            for mk in per_seed[str(SEEDS[0])]["energy_contraction"][sp_k]
        }
        sp_sum = {"point_error": {}, "displacement": {}, "von_mises_elem": {}, "von_mises_nodal": {}}
        for pk in per_seed[str(SEEDS[0])]["splits"][sp_k]["point_error"]:
            sp_sum["point_error"][pk] = _seed_stats([per_seed[str(s)]["splits"][sp_k]["point_error"][pk] for s in SEEDS])
        for kind, mlist in (("displacement", disp_methods), ("von_mises_elem", vm_methods), ("von_mises_nodal", vm_methods)):
            for mname in mlist:
                mkeys = list(per_seed[str(SEEDS[0])]["splits"][sp_k][kind][mname].keys())
                sp_sum[kind][mname] = {mk: _seed_stats([per_seed[str(s)]["splits"][sp_k][kind][mname][mk] for s in SEEDS]) for mk in mkeys}
        summary["splits"][sp_k] = sp_sum

        boot_sp = {}
        op_map = {
            "displacement": "OpRes-CP (3-RBM Local-h)",
            "von_mises_elem": "OpRes-CP (3-RBM Local-h + NL-Diff)",
            "von_mises_nodal": "OpRes-CP (3-RBM Local-h + NL-Diff)",
        }
        for kind, op_name in op_map.items():
            boot_sp[kind] = {}
            for ref in ("5-Ens. (mean center)", "5-Ens. (same center)", "Mabtoul-adapted CW (GBR)"):
                boot_sp[kind][ref] = {
                    "m90_ratio_ref_over_opres": r5e.paired_bootstrap_ci(boot_buf[sp_k][kind][ref]["m90"], boot_buf[sp_k][kind][op_name]["m90"], mode="ratio"),
                    "act_ratio_ref_over_opres": r5e.paired_bootstrap_ci(boot_buf[sp_k][kind][ref]["act"], boot_buf[sp_k][kind][op_name]["act"], mode="ratio"),
                    "cov_diff_opres_minus_ref": r5e.paired_bootstrap_ci(boot_buf[sp_k][kind][op_name]["cov"], boot_buf[sp_k][kind][ref]["cov"], mode="diff"),
                }
        summary["bootstrap"][sp_k] = boot_sp

    for t_lbl in ("coarse", "fine"):
        summary["timings"][t_lbl] = {
            mk: _seed_stats([per_seed[str(s)]["timings"][t_lbl][mk] for s in SEEDS])
            for mk in per_seed[str(SEEDS[0])]["timings"][t_lbl]
        }

    out = {
        "seeds": list(SEEDS),
        "elapsed_s": perf_counter() - t_all,
        "hardware": {"cpu": cpu_str, "gpu": gpu_str},
        "config": CANT_CFG,
        "val_tuning_seed42": {"l_phys_curve": val_lphys_curve, "local_h_ch_curve": val_ch_curve},
        "meshes": {
            "coarse": {k: mesh_c[k] for k in ("n_pts", "n_tri", "n_free_nodes", "n_free_dofs", "min_angle_deg", "mean_min_angle_deg")},
            "fine": {k: mesh_f[k] for k in ("n_pts", "n_tri", "n_free_nodes", "n_free_dofs", "min_angle_deg", "mean_min_angle_deg")},
        },
        "summary": summary,
        "per_seed": per_seed,
    }
    path = OUT / "task4_cantilever_fem.json"
    path.write_text(json.dumps(finite_json(out), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Rev6 Task 4 Cantilever] Done in {out['elapsed_s']:.1f}s -> {path}", flush=True)
    return out


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--unit-only", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.unit_only:
        mc = build_cantilever_refined_mesh(h_corner=0.0265, h_outer=0.068, smooth_iters=18, verify=True)
        mf = build_cantilever_refined_mesh(h_corner=0.0145, h_outer=0.0385, smooth_iters=18, verify=True)
        unit_test_cantilever(mc, mf)
        print("[Cantilever Unit Check Complete]")
    else:
        run_cantilever_v6(workers=args.workers)
