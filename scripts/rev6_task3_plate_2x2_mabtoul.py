"""Revision v6 Task 3 (P0 Perforated Plate 2x2 Ablation + Mabtoul CW-Adaptive Baseline):
Zero retraining: reads strictly frozen VectorDeepONet checkpoints and cached data splits
from results/phase3_revision_v4/cache/elasticity/seed_{s}/.

Evaluates across all 5 formal seeds [42, 137, 314, 271, 811] on ID (T_c), Paired Fine (T_f),
and OOD-Lame for:
  1) Complete 2x2 factorial ablation on 3-RBM SA-AMG-V2 for BOTH Elem P1 and Nodal ZZ:
     - 3-RBM Fixed-l + Gateaux
     - 3-RBM Fixed-l + NL-Diff
     - 3-RBM Local-h + Gateaux
     - 3-RBM Local-h + NL-Diff
  2) Clean 2-mode comparison: 2-mode Fixed-l + Gateaux (v4 baseline) vs 2-mode Fixed-l + NL-Diff.
  3) Mabtoul-adapted CW-Adaptive (GBR) fitted strictly on disjoint Val (200 cases/seed) via
     HistGradientBoostingRegressor(max_depth=5, max_iter=100, random_state=seed) predicting
     log(|e| + 1e-6) + 0.1*RMS floor, calibrated on Cal (400 cases).
  4) 2000-resample paired bootstrap 95% CIs vs 5-Ens (mean), 5-Ens (same), and Mabtoul CW (GBR).

Outputs written to results/phase3_revision_v6/task3_plate_2x2_mabtoul.json.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
import torch

from darcy_phase0_eval import quantile
from phase3_common import finite_json
from phase3_summarize import SEEDS, stat
import rev4_task1_elasticity_fem as r4
import rev5_task2_elasticity_v5 as r5e


OUT = Path("results/phase3_revision_v6")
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


def _evaluate_log_modulus_nodes(mesh, w_batch, cfg):
    """Evaluate log E(x, y) at all mesh vertices for Mabtoul CW-Adaptive input features."""
    pts = mesh["pts"]
    out = np.empty((len(w_batch), len(pts)), dtype=np.float64)
    for i in range(len(w_batch)):
        out[i] = r4.evaluate_log_modulus(pts, w_batch[i].astype(np.float64), cfg["moduli_modes"], cfg["moduli_length"])
    return out


def _evaluate_log_modulus_tris(mesh, w_batch, cfg):
    cent = mesh["tri_cent"]
    out = np.empty((len(w_batch), len(cent)), dtype=np.float64)
    for i in range(len(w_batch)):
        out[i] = r4.evaluate_log_modulus(cent, w_batch[i].astype(np.float64), cfg["moduli_modes"], cfg["moduli_length"])
    return out


def _apply_rel_floor_node(raw_s, weights, free_idx=None, rho_rel=0.10, eps_abs=1e-10):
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


def _node_features(mesh, logE_n, nu_vec, pred_u, vm_hat_n, free_only=True):
    n_cases = len(nu_vec)
    pts = mesh["pts"]
    r_hole = np.hypot(pts[:, 0] - r4.HOLE_CX, pts[:, 1] - r4.HOLE_CY)
    h_n = np.sqrt(mesh["nodal_area"])
    idx = mesh["free_nodes"] if free_only else np.arange(mesh["n_pts"])
    m = len(idx)
    x_rep = np.broadcast_to(pts[idx, 0][None, :], (n_cases, m))
    y_rep = np.broadcast_to(pts[idx, 1][None, :], (n_cases, m))
    r_rep = np.broadcast_to(r_hole[idx][None, :], (n_cases, m))
    h_rep = np.broadcast_to(h_n[idx][None, :], (n_cases, m))
    nu_rep = np.broadcast_to(nu_vec[:, None], (n_cases, m))
    X = np.stack([
        x_rep, y_rep, r_rep, h_rep,
        logE_n[:, idx], nu_rep,
        pred_u[:, idx, 0], pred_u[:, idx, 1], vm_hat_n[:, idx],
    ], axis=-1).reshape(-1, 9)
    return X


def _tri_stress_features(mesh, logE_t, nu_vec, vm_hat_t):
    n_cases = len(nu_vec)
    cent = mesh["tri_cent"]
    r_hole = np.hypot(cent[:, 0] - r4.HOLE_CX, cent[:, 1] - r4.HOLE_CY)
    h_t = np.sqrt(2.0 * mesh["areas"])
    m = mesh["n_tri"]
    X = np.stack([
        np.broadcast_to(cent[:, 0][None, :], (n_cases, m)),
        np.broadcast_to(cent[:, 1][None, :], (n_cases, m)),
        np.broadcast_to(r_hole[None, :], (n_cases, m)),
        np.broadcast_to(h_t[None, :], (n_cases, m)),
        logE_t,
        np.broadcast_to(nu_vec[:, None], (n_cases, m)),
        vm_hat_t,
    ], axis=-1).reshape(-1, 7)
    return X


def _nodal_stress_features(mesh, logE_n, nu_vec, vm_hat_n):
    n_cases = len(nu_vec)
    pts = mesh["pts"]
    r_hole = np.hypot(pts[:, 0] - r4.HOLE_CX, pts[:, 1] - r4.HOLE_CY)
    h_n = np.sqrt(mesh["nodal_area"])
    m = mesh["n_pts"]
    X = np.stack([
        np.broadcast_to(pts[:, 0][None, :], (n_cases, m)),
        np.broadcast_to(pts[:, 1][None, :], (n_cases, m)),
        np.broadcast_to(r_hole[None, :], (n_cases, m)),
        np.broadcast_to(h_n[None, :], (n_cases, m)),
        logE_n,
        np.broadcast_to(nu_vec[:, None], (n_cases, m)),
        vm_hat_n,
    ], axis=-1).reshape(-1, 7)
    return X


def run_task3_plate_2x2_mabtoul(device=None, workers=6):
    OUT.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    t_all = perf_counter()

    mesh_c = r4.build_perforated_plate_mesh(0.0165, 0.037, n_edge=30, n_hole=76, smooth_iters=26, verify=True)
    mesh_f = r4.build_perforated_plate_mesh(0.0085, 0.019, n_edge=60, n_hole=150, smooth_iters=26, verify=True)
    v2t_c = mesh_c["v2t_mat"].multiply(1.0 / np.maximum(np.asarray(mesh_c["v2t_mat"].sum(axis=1)).ravel(), 1e-30)[:, None]).tocsr()
    v2t_f = mesh_f["v2t_mat"].multiply(1.0 / np.maximum(np.asarray(mesh_f["v2t_mat"].sum(axis=1)).ravel(), 1e-30)[:, None]).tocsr()
    B0_c = r5e.build_rbm_nullspace(mesh_c["pts"][mesh_c["free_nodes"]])
    B0_f = r5e.build_rbm_nullspace(mesh_f["pts"][mesh_f["free_nodes"]])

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

    # Locked Rev5 hyperparameters (zero retraining, validated on seed 42 Val)
    l_phys = 0.03
    c_h = 1.5
    W_node_fix_c = r4.build_mass_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], l_phys)
    W_node_fix_f = r4.build_mass_envelope_matrix(mesh_f["pts"], mesh_f["nodal_area"], l_phys)
    W_tri_fix_c = r4.build_mass_envelope_matrix(mesh_c["tri_cent"], mesh_c["areas"], l_phys)
    W_tri_fix_f = r4.build_mass_envelope_matrix(mesh_f["tri_cent"], mesh_f["areas"], l_phys)

    W_tri_loc_c = r5e.build_local_h_envelope_matrix(mesh_c["tri_cent"], mesh_c["areas"], masks_c["h_tri"], c_h)
    W_tri_loc_f = r5e.build_local_h_envelope_matrix(mesh_f["tri_cent"], mesh_f["areas"], masks_f["h_tri"], c_h)
    W_node_loc_c = r5e.build_local_h_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], masks_c["h_node"], c_h)
    W_node_loc_f = r5e.build_local_h_envelope_matrix(mesh_f["pts"], mesh_f["nodal_area"], masks_f["h_node"], c_h)

    disp_methods = (
        "Mabtoul-adapted CW (GBR)",
        "5-Ens. (same center)",
        "5-Ens. (mean center)",
        "OpRes-CP (2-mode Fixed-l)",
        "OpRes-CP (3-RBM Fixed-l)",
        "OpRes-CP (3-RBM Local-h)",
    )
    vm_methods = (
        "Mabtoul-adapted CW (GBR)",
        "5-Ens. (same center)",
        "5-Ens. (mean center)",
        "OpRes-CP (2-mode Fixed-l + Gateaux)",
        "OpRes-CP (2-mode Fixed-l + NL-Diff)",
        "OpRes-CP (3-RBM Fixed-l + Gateaux)",
        "OpRes-CP (3-RBM Fixed-l + NL-Diff)",
        "OpRes-CP (3-RBM Local-h + Gateaux)",
        "OpRes-CP (3-RBM Local-h + NL-Diff)",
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

    print("[Rev6 Task 3] Running 5-seed zero-retraining Plate 2x2 Ablation + Mabtoul CW-Adaptive...", flush=True)
    for seed in SEEDS:
        sroot = V4_CACHE / f"seed_{seed}"
        paths = {sp: sroot / "data" / f"{sp}.npz" for sp in ("val", "cal", "id", "paired", "ood")}
        for sp, p in paths.items():
            assert p.is_file(), f"Missing frozen v4 dataset {p}"
        for m_idx in range(5):
            assert (sroot / f"member_{m_idx}.pt").is_file(), f"Missing frozen checkpoint seed={seed} member={m_idx}"

        with np.load(paths["val"]) as va:
            va_d = {k: va[k] for k in va.files}
        d_branch = va_d["branch"].shape[1]
        models = [r5e._load_frozen_deeponet(sroot / f"member_{m_idx}.pt", d_branch, device)[0] for m_idx in range(5)]

        va_stack = np.stack([r4.predict_deeponet(m, va_d["branch"], mesh_c, device) for m in models], axis=0)
        va_std = va_stack.std(axis=0, ddof=1)
        ens_floor = max(float(0.05 * np.median(va_std[:, masks_c["free_n"]])), 1e-8)

        # --- Fit Mabtoul-adapted CW-Adaptive (GBR) strictly on disjoint Val (200 cases) ---
        va_pred = va_stack[0].astype(np.float64)
        va_u_true = va_d["U_c"].astype(np.float64)
        n_va = len(va_u_true)
        va_vmt_true = np.empty((n_va, mesh_c["n_tri"]), dtype=np.float64)
        va_vmt_hat = np.empty((n_va, mesh_c["n_tri"]), dtype=np.float64)
        va_vmn_true = np.empty((n_va, mesh_c["n_pts"]), dtype=np.float64)
        va_vmn_hat = np.empty((n_va, mesh_c["n_pts"]), dtype=np.float64)
        for i in range(n_va):
            _, mu_t, lam_t = r4.case_lame_on_mesh(mesh_c, va_d["w"][i].astype(np.float64), float(va_d["nu"][i]), ELAST_CFG)
            nu_i = float(va_d["nu"][i])
            st_tr, va_vmt_true[i] = r4.compute_element_stress_and_vm(mesh_c, va_u_true[i], mu_t, lam_t, nu_i)
            st_ht, va_vmt_hat[i] = r4.compute_element_stress_and_vm(mesh_c, va_pred[i], mu_t, lam_t, nu_i)
            _, va_vmn_true[i] = r5e.recover_nodal_stress_and_vm(v2t_c, st_tr, nu_i)
            _, va_vmn_hat[i] = r5e.recover_nodal_stress_and_vm(v2t_c, st_ht, nu_i)

        va_logE_n = _evaluate_log_modulus_nodes(mesh_c, va_d["w"], ELAST_CFG)
        va_logE_t = _evaluate_log_modulus_tris(mesh_c, va_d["w"], ELAST_CFG)
        X_va_disp = _node_features(mesh_c, va_logE_n, va_d["nu"].astype(np.float64), va_pred, va_vmn_hat, free_only=True)
        X_va_vmt = _tri_stress_features(mesh_c, va_logE_t, va_d["nu"].astype(np.float64), va_vmt_hat)
        X_va_vmn = _nodal_stress_features(mesh_c, va_logE_n, va_d["nu"].astype(np.float64), va_vmn_hat)

        y_va_ux = np.log(np.abs(va_pred - va_u_true)[:, masks_c["free_n"], 0].ravel() + 1e-6)
        y_va_uy = np.log(np.abs(va_pred - va_u_true)[:, masks_c["free_n"], 1].ravel() + 1e-6)
        y_va_vmt = np.log(np.abs(va_vmt_hat - va_vmt_true).ravel() + 1e-6)
        y_va_vmn = np.log(np.abs(va_vmn_hat - va_vmn_true).ravel() + 1e-6)

        gbr_ux = HistGradientBoostingRegressor(max_depth=5, max_iter=100, random_state=seed).fit(X_va_disp, y_va_ux)
        gbr_uy = HistGradientBoostingRegressor(max_depth=5, max_iter=100, random_state=seed).fit(X_va_disp, y_va_uy)
        gbr_vmt = HistGradientBoostingRegressor(max_depth=5, max_iter=100, random_state=seed).fit(X_va_vmt, y_va_vmt)
        gbr_vmn = HistGradientBoostingRegressor(max_depth=5, max_iter=100, random_state=seed).fit(X_va_vmn, y_va_vmn)

        def _build_split(pool, sp_name, use_fine):
            with np.load(paths[sp_name]) as raw:
                d = {k: raw[k] for k in raw.files}
            mesh = mesh_f if use_fine else mesh_c
            v2t_n = v2t_f if use_fine else v2t_c
            masks = masks_f if use_fine else masks_c
            Wn_fix = W_node_fix_f if use_fine else W_node_fix_c
            Wt_fix = W_tri_fix_f if use_fine else W_tri_fix_c
            Wn_loc = W_node_loc_f if use_fine else W_node_loc_c
            Wt_loc = W_tri_loc_f if use_fine else W_tri_loc_c

            u_true = d["U_f" if use_fine else "U_c"].astype(np.float64)
            stack = np.stack([r4.predict_deeponet(m, d["branch"], mesh, device).astype(np.float64) for m in models], axis=0)
            p_single = stack[0]
            p_ens_mean = stack.mean(axis=0)
            p_ens_std = np.hypot(stack.std(axis=0, ddof=1), ens_floor)

            qnt = r5e._process_split_v5(pool, d, p_single, use_fine=use_fine, need_oracle=False, need_2mode=True)
            n = len(u_true)

            # Compute 2-mode Gateaux & NL-Diff for both Elem P1 and Nodal ZZ!
            zvm_lin_2 = np.empty((n, mesh["n_tri"]), dtype=np.float64)
            zn_lin_2 = np.empty((n, mesh["n_pts"]), dtype=np.float64)
            zn_nl_2 = np.empty((n, mesh["n_pts"]), dtype=np.float64)
            vm_t_true = np.empty((n, mesh["n_tri"]), dtype=np.float64)
            vm_n_true = np.empty((n, mesh["n_pts"]), dtype=np.float64)
            vm_t_ens_all = np.empty((len(models), n, mesh["n_tri"]), dtype=np.float64)
            vm_n_ens_all = np.empty((len(models), n, mesh["n_pts"]), dtype=np.float64)
            vm_t_ens_mean = np.empty((n, mesh["n_tri"]), dtype=np.float64)
            vm_n_ens_mean = np.empty((n, mesh["n_pts"]), dtype=np.float64)

            for i in range(n):
                mu_t, lam_t, nu_i = qnt["mu_tri"][i], qnt["lam_tri"][i], float(d["nu"][i])
                st_tr, vm_t_true[i] = r4.compute_element_stress_and_vm(mesh, u_true[i], mu_t, lam_t, nu_i)
                _, vm_n_true[i] = r5e.recover_nodal_stress_and_vm(v2t_n, st_tr, nu_i)
                st_ht, _ = r4.compute_element_stress_and_vm(mesh, p_single[i], mu_t, lam_t, nu_i)
                zvm_lin_2[i] = r4.linearize_vm_proxy(mesh, st_ht, qnt["Z_2"][i], mu_t, lam_t, nu_i)
                _, zn_lin_2[i], zn_nl_2[i] = r5e.compute_nodal_vm_proxies(v2t_n, mesh, st_ht, qnt["Z_2"][i], mu_t, lam_t, nu_i)
                st_em, vm_t_ens_mean[i] = r4.compute_element_stress_and_vm(mesh, p_ens_mean[i], mu_t, lam_t, nu_i)
                _, vm_n_ens_mean[i] = r5e.recover_nodal_stress_and_vm(v2t_n, st_em, nu_i)
                for m_idx in range(len(models)):
                    st_m, vm_t_ens_all[m_idx, i] = r4.compute_element_stress_and_vm(mesh, stack[m_idx, i], mu_t, lam_t, nu_i)
                    _, vm_n_ens_all[m_idx, i] = r5e.recover_nodal_stress_and_vm(v2t_n, st_m, nu_i)

            vm_t_ens_std = np.hypot(vm_t_ens_all.std(axis=0, ddof=1), 1e-6)
            vm_n_ens_std = np.hypot(vm_n_ens_all.std(axis=0, ddof=1), 1e-6)

            # Mabtoul CW-Adaptive predictions
            logE_n = _evaluate_log_modulus_nodes(mesh, d["w"], ELAST_CFG)
            logE_t = _evaluate_log_modulus_tris(mesh, d["w"], ELAST_CFG)
            nu_v = d["nu"].astype(np.float64)
            X_disp = _node_features(mesh, logE_n, nu_v, p_single, qnt["vm_hat_n"], free_only=True)
            s_mab_d = np.ones_like(p_single)
            s_mab_d[:, masks["free_n"], 0] = np.exp(np.clip(gbr_ux.predict(X_disp), -20.0, 10.0)).reshape(n, len(masks["free_n"]))
            s_mab_d[:, masks["free_n"], 1] = np.exp(np.clip(gbr_uy.predict(X_disp), -20.0, 10.0)).reshape(n, len(masks["free_n"]))
            s_mab_d = _apply_rel_floor_node(s_mab_d, mesh["nodal_area"], free_idx=masks["free_n"])

            X_vmt = _tri_stress_features(mesh, logE_t, nu_v, qnt["vm_hat_tri"])
            s_mab_vmt = _apply_rel_floor_node(np.exp(np.clip(gbr_vmt.predict(X_vmt), -20.0, 10.0)).reshape(n, mesh["n_tri"]), mesh["areas"])

            X_vmn = _nodal_stress_features(mesh, logE_n, nu_v, qnt["vm_hat_n"])
            s_mab_vmn = _apply_rel_floor_node(np.exp(np.clip(gbr_vmn.predict(X_vmn), -20.0, 10.0)).reshape(n, mesh["n_pts"]), mesh["nodal_area"])

            d_arms = {
                "Mabtoul-adapted CW (GBR)": (p_single, s_mab_d),
                "5-Ens. (same center)": (p_single, p_ens_std),
                "5-Ens. (mean center)": (p_ens_mean, p_ens_std),
                "OpRes-CP (2-mode Fixed-l)": (p_single, r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["Z_2"], ELAST_CFG, free_idx=masks["free_n"])),
                "OpRes-CP (3-RBM Fixed-l)": (p_single, r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["Z_3"], ELAST_CFG, free_idx=masks["free_n"])),
                "OpRes-CP (3-RBM Local-h)": (p_single, r4.apply_unstructured_scale(Wn_loc, mesh["nodal_area"], qnt["Z_3"], ELAST_CFG, free_idx=masks["free_n"])),
            }
            vt_arms = {
                "Mabtoul-adapted CW (GBR)": (qnt["vm_hat_tri"], s_mab_vmt),
                "5-Ens. (same center)": (qnt["vm_hat_tri"], vm_t_ens_std),
                "5-Ens. (mean center)": (vm_t_ens_mean, vm_t_ens_std),
                "OpRes-CP (2-mode Fixed-l + Gateaux)": (qnt["vm_hat_tri"], r4.apply_unstructured_scale(Wt_fix, mesh["areas"], zvm_lin_2, ELAST_CFG)),
                "OpRes-CP (2-mode Fixed-l + NL-Diff)": (qnt["vm_hat_tri"], r4.apply_unstructured_scale(Wt_fix, mesh["areas"], qnt["zvm_nl_2"], ELAST_CFG)),
                "OpRes-CP (3-RBM Fixed-l + Gateaux)": (qnt["vm_hat_tri"], r4.apply_unstructured_scale(Wt_fix, mesh["areas"], qnt["zvm_lin_3"], ELAST_CFG)),
                "OpRes-CP (3-RBM Fixed-l + NL-Diff)": (qnt["vm_hat_tri"], r4.apply_unstructured_scale(Wt_fix, mesh["areas"], qnt["zvm_nl_3"], ELAST_CFG)),
                "OpRes-CP (3-RBM Local-h + Gateaux)": (qnt["vm_hat_tri"], r4.apply_unstructured_scale(Wt_loc, mesh["areas"], qnt["zvm_lin_3"], ELAST_CFG)),
                "OpRes-CP (3-RBM Local-h + NL-Diff)": (qnt["vm_hat_tri"], r4.apply_unstructured_scale(Wt_loc, mesh["areas"], qnt["zvm_nl_3"], ELAST_CFG)),
            }
            vn_arms = {
                "Mabtoul-adapted CW (GBR)": (qnt["vm_hat_n"], s_mab_vmn),
                "5-Ens. (same center)": (qnt["vm_hat_n"], vm_n_ens_std),
                "5-Ens. (mean center)": (vm_n_ens_mean, vm_n_ens_std),
                "OpRes-CP (2-mode Fixed-l + Gateaux)": (qnt["vm_hat_n"], r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], zn_lin_2, ELAST_CFG)),
                "OpRes-CP (2-mode Fixed-l + NL-Diff)": (qnt["vm_hat_n"], r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], zn_nl_2, ELAST_CFG)),
                "OpRes-CP (3-RBM Fixed-l + Gateaux)": (qnt["vm_hat_n"], r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["zn_lin_3"], ELAST_CFG)),
                "OpRes-CP (3-RBM Fixed-l + NL-Diff)": (qnt["vm_hat_n"], r4.apply_unstructured_scale(Wn_fix, mesh["nodal_area"], qnt["zn_nl_3"], ELAST_CFG)),
                "OpRes-CP (3-RBM Local-h + Gateaux)": (qnt["vm_hat_n"], r4.apply_unstructured_scale(Wn_loc, mesh["nodal_area"], qnt["zn_lin_3"], ELAST_CFG)),
                "OpRes-CP (3-RBM Local-h + NL-Diff)": (qnt["vm_hat_n"], r4.apply_unstructured_scale(Wn_loc, mesh["nodal_area"], qnt["zn_nl_3"], ELAST_CFG)),
            }
            return masks, u_true, vm_t_true, vm_n_true, d_arms, vt_arms, vn_arms

        with ProcessPoolExecutor(
            max_workers=workers, initializer=r5e._init_worker_v5,
            initargs=(mesh_c, mesh_f, v2t_c, v2t_f, B0_c, B0_f, ELAST_CFG),
        ) as pool:
            cal_sp = _build_split(pool, "cal", use_fine=False)
            id_sp = _build_split(pool, "id", use_fine=False)
            fine_sp = _build_split(pool, "paired", use_fine=True)
            ood_sp = _build_split(pool, "ood", use_fine=False)

        cal_masks, cal_u, cal_vmt, cal_vmn, cal_d, cal_vt, cal_vn = cal_sp
        q_d = {
            m: quantile((np.abs(cal_d[m][0] - cal_u).reshape(len(cal_u), -1)[:, cal_masks["free_dof_eval"]] /
                         np.maximum(cal_d[m][1].reshape(len(cal_u), -1)[:, cal_masks["free_dof_eval"]], 1e-12)).max(axis=1), 0.10)
            for m in disp_methods
        }
        q_vt = {
            m: quantile((np.abs(cal_vt[m][0] - cal_vmt) / np.maximum(cal_vt[m][1], 1e-12)).max(axis=1), 0.10)
            for m in vm_methods
        }
        q_vn = {
            m: quantile((np.abs(cal_vn[m][0] - cal_vmn) / np.maximum(cal_vn[m][1], 1e-12)).max(axis=1), 0.10)
            for m in vm_methods
        }

        seed_splits = {}
        for sp_key, sp_pkg in (("id", id_sp), ("fine_paired", fine_sp), ("ood_lame", ood_sp)):
            sp_masks, y_u, y_vmt, y_vmn, sp_d, sp_vt, sp_vn = sp_pkg
            d_res, vt_res, vn_res = {}, {}, {}
            for m in disp_methods:
                c, sc = sp_d[m]
                met, cv, av, mv = r5e._eval_band_detailed(np.abs(c - y_u), sc, sp_masks["w_free_dof"], q_d[m],
                                                          eval_mask=sp_masks["free_dof_eval"], hole_mask=sp_masks["hole_dof_eval"])
                d_res[m] = met
                boot_buf[sp_key]["displacement"][m]["cov"].append(cv)
                boot_buf[sp_key]["displacement"][m]["act"].append(av)
                boot_buf[sp_key]["displacement"][m]["m90"].append(mv)
            for m in vm_methods:
                c, sc = sp_vt[m]
                met, cv, av, mv = r5e._eval_band_detailed(np.abs(c - y_vmt), sc, sp_masks["tri_areas"], q_vt[m],
                                                          eval_mask=None, hole_mask=sp_masks["hole_t"])
                vt_res[m] = met
                boot_buf[sp_key]["von_mises_elem"][m]["cov"].append(cv)
                boot_buf[sp_key]["von_mises_elem"][m]["act"].append(av)
                boot_buf[sp_key]["von_mises_elem"][m]["m90"].append(mv)

                cn, scn = sp_vn[m]
                met_n, cv_n, av_n, mv_n = r5e._eval_band_detailed(np.abs(cn - y_vmn), scn, sp_masks["nodal_area"], q_vn[m],
                                                                  eval_mask=None, hole_mask=sp_masks["hole_n"])
                vn_res[m] = met_n
                boot_buf[sp_key]["von_mises_nodal"][m]["cov"].append(cv_n)
                boot_buf[sp_key]["von_mises_nodal"][m]["act"].append(av_n)
                boot_buf[sp_key]["von_mises_nodal"][m]["m90"].append(mv_n)
            seed_splits[sp_key] = {"displacement": d_res, "von_mises_elem": vt_res, "von_mises_nodal": vn_res}

        per_seed[str(seed)] = seed_splits
        f_vt = seed_splits["fine_paired"]["von_mises_elem"]
        print(f"  seed={seed} | Fine vM(tri) 2x2: Fix+Gat={100*f_vt['OpRes-CP (3-RBM Fixed-l + Gateaux)']['coverage']:.1f}%, "
              f"Fix+NL={100*f_vt['OpRes-CP (3-RBM Fixed-l + NL-Diff)']['coverage']:.1f}%, "
              f"Loc+Gat={100*f_vt['OpRes-CP (3-RBM Local-h + Gateaux)']['coverage']:.1f}%, "
              f"Loc+NL={100*f_vt['OpRes-CP (3-RBM Local-h + NL-Diff)']['coverage']:.1f}% | "
              f"Mabtoul(ID/Fine/OOD)={100*seed_splits['id']['von_mises_elem']['Mabtoul-adapted CW (GBR)']['coverage']:.1f}%/"
              f"{100*f_vt['Mabtoul-adapted CW (GBR)']['coverage']:.1f}%/"
              f"{100*seed_splits['ood_lame']['von_mises_elem']['Mabtoul-adapted CW (GBR)']['coverage']:.1f}%", flush=True)

    summary = {"splits": {}, "bootstrap": {}}
    for sp_k in ("id", "fine_paired", "ood_lame"):
        sp_sum = {"displacement": {}, "von_mises_elem": {}, "von_mises_nodal": {}}
        for kind, mlist in (("displacement", disp_methods), ("von_mises_elem", vm_methods), ("von_mises_nodal", vm_methods)):
            for mname in mlist:
                mkeys = list(per_seed[str(SEEDS[0])][sp_k][kind][mname].keys())
                sp_sum[kind][mname] = {mk: _seed_stats([per_seed[str(s)][sp_k][kind][mname][mk] for s in SEEDS]) for mk in mkeys}
        summary["splits"][sp_k] = sp_sum

        boot_sp = {}
        op_map = {
            "displacement": "OpRes-CP (3-RBM Local-h)",
            "von_mises_elem": "OpRes-CP (3-RBM Local-h + NL-Diff)",
            "von_mises_nodal": "OpRes-CP (3-RBM Local-h + NL-Diff)",
        }
        for kind, op_name in op_map.items():
            boot_sp[kind] = {}
            for ref in ("Mabtoul-adapted CW (GBR)", "5-Ens. (mean center)", "5-Ens. (same center)"):
                boot_sp[kind][ref] = {
                    "m90_ratio_ref_over_opres": r5e.paired_bootstrap_ci(boot_buf[sp_k][kind][ref]["m90"], boot_buf[sp_k][kind][op_name]["m90"], mode="ratio"),
                    "act_ratio_ref_over_opres": r5e.paired_bootstrap_ci(boot_buf[sp_k][kind][ref]["act"], boot_buf[sp_k][kind][op_name]["act"], mode="ratio"),
                    "cov_diff_opres_minus_ref": r5e.paired_bootstrap_ci(boot_buf[sp_k][kind][op_name]["cov"], boot_buf[sp_k][kind][ref]["cov"], mode="diff"),
                }
        summary["bootstrap"][sp_k] = boot_sp

    out = {
        "seeds": list(SEEDS),
        "elapsed_s": perf_counter() - t_all,
        "summary": summary,
        "per_seed": per_seed,
    }
    path = OUT / "task3_plate_2x2_mabtoul.json"
    path.write_text(json.dumps(finite_json(out), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Rev6 Task 3] Done in {out['elapsed_s']:.1f}s -> {path}", flush=True)
    return out


if __name__ == "__main__":
    run_task3_plate_2x2_mabtoul()
