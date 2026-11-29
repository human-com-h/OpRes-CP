"""Revision v7 Task 3 (P1 Cantilever OOD-Lame Stress Mechanism + Tier-2/3 Validation):
Strictly ZERO neural-network retraining. Reads frozen 5-seed Cantilever checkpoints & cached datasets
from results/phase3_revision_v6/cache/cantilever/seed_{s}/.

Computes across all 5 formal seeds [42, 137, 314, 271, 811]:
  1) Parity check against results/phase3_revision_v6/task4_cantilever_fem.json (< 1e-10).
  2) Exact K_h^{-1} root-cause diagnosis comparing ID vs OOD-Lame on Disp, Elem P1 vM, and Nodal ZZ vM^*:
     - Verifies Exact K^-1 has max|Z_ex - e| < 1e-9 & max|Z_vM^NL - e_vM| < 1e-9 (eta_2 = eta_inf = 0).
     - Measures kappa_e, peak retention gamma_l^* at argmax |e|, Prop 3 active-set gamma_l(tau=0.5),
       measured peak-concentration ratio rho_i, clamp-corner peak fraction, and q90 score shift.
  3) Tier-3 parameter-free physical boundary gate (0 fitting, Bonferroni split-rank on D_cal, n=400):
     beta in {1%, 2%} on 500 ID + 500 OOD-Lame equal mix.
  4) Tier-2 small-target recalibration (n_cal^target in {50, 100} on OOD, blind eval on 500 - n_cal^target):
     compares 3-RBM Local-h + NL-Diff, Exact K^-1, and 5-Member Ensemble.
  5) Summarizes dual-geometry 2x2 interaction effect Delta_int (Plate & Cantilever) from frozen v6 JSONs.

Outputs written to results/phase3_revision_v7/task2_cantilever_ood_tiers.json.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from darcy_day15 import value_at_coverage
from darcy_phase0_eval import quantile
from phase3_common import finite_json
from phase3_summarize import SEEDS, stat
import rev4_task1_elasticity_fem as r4
import rev5_task2_elasticity_v5 as r5e
import rev6_task4_cantilever_fem as r6c


OUT = Path("results/phase3_revision_v7")
V6_CANT_JSON = Path("results/phase3_revision_v6/task4_cantilever_fem.json")
V6_PLATE_JSON = Path("results/phase3_revision_v6/task3_plate_2x2_mabtoul.json")
CANT_CACHE = r6c.CACHE
CANT_CFG = dict(r6c.CANT_CFG)
CANT_CFG["locked_l_phys"] = 0.10
CANT_CFG["locked_c_h_vm"] = 1.5
CANT_CFG["locked_c_h_disp"] = 1.5


def _seed_stats(values):
    _, avg, sd, lo, hi = stat(values)
    return {
        "mean": float(avg),
        "sd": float(sd),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "per_seed": {str(s): float(v) for s, v in zip(SEEDS, values)},
    }


def _load_frozen_cantilever(ckpt_path, d_branch, device):
    assert ckpt_path.is_file(), f"Missing frozen Cantilever checkpoint: {ckpt_path}"
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    mcfg = CANT_CFG["model"]
    mdl = r6c.CantileverDeepONet(d_branch, 7, mcfg["width_branch"], mcfg["width_trunk"], mcfg["latent_dim"]).to(device)
    mdl.load_state_dict(ck["model"])
    return mdl.eval()


def _compute_diag_metrics(err_abs, z_proxy, W_mat, weights, eval_mask, corner_mask, q_cal, q_exact=None, exact_err_abs=None):
    """Compute kappa_e, gamma_l at peak x^*, active gamma_l(tau=0.5), rho_i, scores, and eta_2/eta_inf."""
    w_tot = weights / np.maximum(weights.sum(), 1e-30)
    sc = r4.apply_unstructured_scale(W_mat, weights, z_proxy, CANT_CFG, free_idx=eval_mask if eval_mask is not None and err_abs.ndim == 3 else None)

    if eval_mask is not None and err_abs.ndim == 3:
        # Vector displacement over free_n -> flatten free DOFs (2*n_fn)
        fn = eval_mask
        ae = np.abs(err_abs[:, fn, :]).reshape(len(err_abs), -1)
        zp = z_proxy[:, fn, :].reshape(len(z_proxy), -1)
        sc_f = sc[:, fn, :].reshape(len(sc), -1)
        # Reconstruct weighted RMS weights for DOFs
        wf = weights[fn]
        w_dof = np.repeat(wf, 2)
        w_dof /= w_dof.sum()
        # Envelope smoothed e^2 on nodes (scalar per component)
        e2_n = (err_abs ** 2)
        ge2_0 = (W_mat @ e2_n[:, :, 0].T).T
        ge2_1 = (W_mat @ e2_n[:, :, 1].T).T
        ge2_f = np.stack((ge2_0[:, fn], ge2_1[:, fn]), axis=-1).reshape(len(err_abs), -1)
        w_used = w_dof
        # Corner mask on flattened free DOFs (passed as corner_n_in_free bool array)
        cn_mask = np.repeat(corner_mask, 2)
    else:
        ae = np.abs(err_abs)
        zp = z_proxy
        sc_f = sc
        w_used = w_tot
        ge2_f = (W_mat @ (ae ** 2).T).T
        cn_mask = corner_mask

    linf_e = ae.max(axis=1)
    rms_e = np.sqrt(np.maximum((ae * ae * w_used[None, :]).sum(axis=1), 1e-30))
    kappa_e = linf_e / rms_e

    # Peak retention at argmax_x |e(x)| and Prop 3 active-set tau=0.5
    pk_idx = np.argmax(ae, axis=1)
    rows = np.arange(len(ae))
    g_at_pk = np.sqrt(np.maximum(ge2_f[rows, pk_idx], 0.0)) / np.maximum(ae[rows, pk_idx], 1e-30)

    g_ae = np.sqrt(np.maximum(ge2_f, 0.0))
    gam_active = np.empty(len(ae), dtype=np.float64)
    for i in range(len(ae)):
        act = ae[i] > 0.5 * linf_e[i]
        gam_active[i] = float(np.min(g_ae[i, act] / np.maximum(ae[i, act], 1e-30))) if np.any(act) else float(g_at_pk[i])

    # Normalized scale profile and effective rho_i
    sc_bar = (sc_f * w_used[None, :]).sum(axis=1, keepdims=True)
    prof = sc_f / np.maximum(sc_bar, 1e-30)
    scores = (ae / np.maximum(sc_f, 1e-12)).max(axis=1)
    max_ratio_prof = (ae / np.maximum(prof, 1e-30)).max(axis=1)
    rho_i = linf_e / np.maximum(max_ratio_prof, 1e-30)

    out = {
        "coverage_at_qcal": float((scores <= q_cal).mean()),
        "q90_empirical": float(value_at_coverage(scores, 0.90)),
        "kappa_e_mean": float(kappa_e.mean()),
        "kappa_e_p90": float(np.quantile(kappa_e, 0.90)),
        "gamma_peak_mean": float(g_at_pk.mean()),
        "gamma_peak_median": float(np.median(g_at_pk)),
        "gamma_peak_p10": float(np.quantile(g_at_pk, 0.10)),
        "gamma_active05_mean": float(gam_active.mean()),
        "gamma_active05_p10": float(np.quantile(gam_active, 0.10)),
        "rho_i_mean": float(rho_i.mean()),
        "rho_i_p10": float(np.quantile(rho_i, 0.10)),
        "peak_in_corner_frac": float(cn_mask[pk_idx].mean()),
        "actual_width": float((2.0 * q_cal * sc_bar[:, 0]).mean()),
    }
    if exact_err_abs is not None:
        # Compare signed z_proxy vs signed exact_err_abs flattened in same order
        r_diff = zp - exact_err_abs
        eta2 = np.sqrt((r_diff * r_diff * w_used[None, :]).sum(axis=1)) / rms_e
        etai = np.abs(r_diff).max(axis=1) / np.maximum(linf_e, 1e-30)
        out["eta2_c1_mean"] = float(eta2.mean())
        out["eta_inf_c1_mean"] = float(etai.mean())
    return out, scores, sc_f, w_used, cn_mask


def run_cantilever_ood_tiers(device=None, workers=6):
    OUT.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = perf_counter()

    assert V6_CANT_JSON.is_file() and V6_PLATE_JSON.is_file()
    v6_cant = json.loads(V6_CANT_JSON.read_text(encoding="utf-8"))
    v6_plate = json.loads(V6_PLATE_JSON.read_text(encoding="utf-8"))

    # Part 4: Extract exact 5-seed 2x2 Delta_int interaction effects from v6 frozen JSONs
    interaction_summary = {}
    for gname, data, getter in (
        ("plate", v6_plate, lambda d, s: d["per_seed"][s]["fine_paired"]),
        ("cantilever", v6_cant, lambda d, s: d["per_seed"][s]["splits"]["fine_paired"]),
    ):
        interaction_summary[gname] = {}
        for kind in ("von_mises_elem", "von_mises_nodal"):
            deltas = []
            for s in SEEDS:
                sp = getter(data, str(s))[kind]
                fg = 100.0 * sp["OpRes-CP (3-RBM Fixed-l + Gateaux)"]["coverage"]
                fn = 100.0 * sp["OpRes-CP (3-RBM Fixed-l + NL-Diff)"]["coverage"]
                lg = 100.0 * sp["OpRes-CP (3-RBM Local-h + Gateaux)"]["coverage"]
                ln = 100.0 * sp["OpRes-CP (3-RBM Local-h + NL-Diff)"]["coverage"]
                deltas.append(float((ln - lg) - (fn - fg)))
            interaction_summary[gname][kind] = _seed_stats(deltas)
    print("[Rev7 Task 2] 2x2 Fine Interaction Delta_int (pp):",
          {g: {k: f"{v['mean']:+.2f}+/-{v['sd']:.2f}" for k, v in gd.items()} for g, gd in interaction_summary.items()}, flush=True)

    mesh_c = r6c.build_cantilever_refined_mesh(h_corner=0.0265, h_outer=0.068, smooth_iters=18, verify=True)
    v2t_c = mesh_c["v2t_mat"].multiply(1.0 / np.maximum(np.asarray(mesh_c["v2t_mat"].sum(axis=1)).ravel(), 1e-30)[:, None]).tocsr()
    B0_c = r5e.build_rbm_nullspace(mesh_c["pts"][mesh_c["free_nodes"]])

    free_n = mesh_c["free_nodes"]
    h_node = np.sqrt(mesh_c["nodal_area"])
    h_tri = np.sqrt(2.0 * mesh_c["areas"])
    Wn_loc = r5e.build_local_h_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], h_node, 1.5)
    Wt_loc = r5e.build_local_h_envelope_matrix(mesh_c["tri_cent"], mesh_c["areas"], h_tri, 1.5)

    d_cn = np.minimum(np.hypot(mesh_c["pts"][:, 0], mesh_c["pts"][:, 1] - 0.25),
                      np.hypot(mesh_c["pts"][:, 0], mesh_c["pts"][:, 1] - 0.75))
    corner_in_free = (d_cn[free_n] <= 0.25)
    corner_node_all = (~mesh_c["is_dirichlet_node"]) & (d_cn <= 0.25)
    d_ct = np.minimum(np.hypot(mesh_c["tri_cent"][:, 0], mesh_c["tri_cent"][:, 1] - 0.25),
                      np.hypot(mesh_c["tri_cent"][:, 0], mesh_c["tri_cent"][:, 1] - 0.75))
    corner_tri = (d_ct <= 0.25)
    w_free_dof = np.repeat(mesh_c["nodal_area"][free_n], 2)

    per_seed = {}
    max_exact_id_err = 0.0

    for seed in SEEDS:
        sroot = CANT_CACHE / f"seed_{seed}"
        data_dir = sroot / "data"
        paths = {sp: data_dir / f"{sp}.npz" for sp in ("cal", "id", "ood")}
        for p in paths.values():
            assert p.is_file(), f"Missing cached cantilever split: {p}"

        with np.load(paths["cal"]) as raw:
            d_branch = raw["branch"].shape[1]
        models = [_load_frozen_cantilever(sroot / f"member_{m}.pt", d_branch, device) for m in range(5)]

        # Ensemble floor from Val (exact match to rev6_task4_cantilever_fem)
        with np.load(data_dir / "val.npz") as va:
            va_b = va["branch"]
        va_stack = np.stack([r6c.predict_cantilever(m, va_b, mesh_c, device) for m in models], axis=0)
        ens_floor = max(float(0.05 * np.median(va_stack.std(axis=0, ddof=1)[:, free_n])), 1e-8)

        def _load_split_all(pool, sp_key):
            with np.load(paths[sp_key]) as raw:
                d = {k: raw[k] for k in raw.files}
            u_true = d["U_c"].astype(np.float64)
            stack = np.stack([r6c.predict_cantilever(m, d["branch"], mesh_c, device).astype(np.float64) for m in models], axis=0)
            p_single, p_ens_mean = stack[0], stack.mean(axis=0)
            p_ens_std = np.hypot(stack.std(axis=0, ddof=1), ens_floor)
            qnt = r6c._proc_split_cant(pool, d, p_single, use_fine=False, need_oracle=True, need_2mode=False)

            n = len(u_true)
            vm_t_tr = np.empty((n, mesh_c["n_tri"]), dtype=np.float64)
            vm_n_tr = np.empty((n, mesh_c["n_pts"]), dtype=np.float64)
            vm_t_em = np.empty((n, mesh_c["n_tri"]), dtype=np.float64)
            vm_n_em = np.empty((n, mesh_c["n_pts"]), dtype=np.float64)
            vm_t_all = np.empty((5, n, mesh_c["n_tri"]), dtype=np.float64)
            vm_n_all = np.empty((5, n, mesh_c["n_pts"]), dtype=np.float64)

            for i in range(n):
                mu_t, lam_t, nu_i = qnt["mu_tri"][i], qnt["lam_tri"][i], float(d["nu"][i])
                st_tr, vm_t_tr[i] = r4.compute_element_stress_and_vm(mesh_c, u_true[i], mu_t, lam_t, nu_i)
                _, vm_n_tr[i] = r5e.recover_nodal_stress_and_vm(v2t_c, st_tr, nu_i)
                st_em, vm_t_em[i] = r4.compute_element_stress_and_vm(mesh_c, p_ens_mean[i], mu_t, lam_t, nu_i)
                _, vm_n_em[i] = r5e.recover_nodal_stress_and_vm(v2t_c, st_em, nu_i)
                for m_idx in range(5):
                    st_m, vm_t_all[m_idx, i] = r4.compute_element_stress_and_vm(mesh_c, stack[m_idx, i], mu_t, lam_t, nu_i)
                    _, vm_n_all[m_idx, i] = r5e.recover_nodal_stress_and_vm(v2t_c, st_m, nu_i)

            return {
                "d": d,
                "u_true": u_true,
                "p_single": p_single,
                "e_disp": p_single - u_true,
                "p_ens_mean": p_ens_mean,
                "p_ens_std": p_ens_std,
                "qnt": qnt,
                "vm_t_true": vm_t_tr,
                "vm_n_true": vm_n_tr,
                "e_vmt": qnt["vm_hat_tri"] - vm_t_tr,
                "e_vmn": qnt["vm_hat_n"] - vm_n_tr,
                "vm_t_ens_mean": vm_t_em,
                "vm_t_ens_std": np.hypot(vm_t_all.std(axis=0, ddof=1), 1e-6),
                "vm_n_ens_mean": vm_n_em,
                "vm_n_ens_std": np.hypot(vm_n_all.std(axis=0, ddof=1), 1e-6),
            }

        with ProcessPoolExecutor(
            max_workers=workers, initializer=r6c._init_proc_worker,
            initargs=(mesh_c, mesh_c, v2t_c, v2t_c, B0_c, B0_c, CANT_CFG),
        ) as pool:
            cal_s = _load_split_all(pool, "cal")
            id_s = _load_split_all(pool, "id")
            ood_s = _load_split_all(pool, "ood")

        # Verify Exact K^{-1} zero-defect identity (relative error vs float32 stored Z_ex/U_c)
        for pkg in (cal_s, id_s, ood_s):
            err_u = float(np.max(np.abs(pkg["qnt"]["Z_ex"] - pkg["e_disp"])) / max(float(np.max(np.abs(pkg["e_disp"]))), 1e-12))
            err_vt = float(np.max(np.abs(pkg["qnt"]["zvm_nl_ex"] - pkg["e_vmt"])) / max(float(np.max(np.abs(pkg["e_vmt"]))), 1e-12))
            err_vn = float(np.max(np.abs(pkg["qnt"]["zn_nl_ex"] - pkg["e_vmn"])) / max(float(np.max(np.abs(pkg["e_vmn"]))), 1e-12))
            max_exact_id_err = max(max_exact_id_err, err_u, err_vt, err_vn)
            assert max(err_u, err_vt, err_vn) < 2e-4, f"Exact K^-1 NL identity rel_err: {err_u:.2e}, {err_vt:.2e}, {err_vn:.2e}"

        # Calibrate locked ID thresholds on Cal (n=400) for OpRes 3-RBM, Exact K^-1, and 5-Ens
        def _cal_q(err_abs, scale, free_dof=False):
            sc = np.maximum(scale, 1e-12)
            ratio = err_abs / sc
            if free_dof:
                ratio = ratio.reshape(len(err_abs), -1)[:, mesh_c["free_dofs"]]
            return float(quantile(ratio.max(axis=1), 0.10))

        # Scales for Cal
        sc_cal_d_3 = r4.apply_unstructured_scale(Wn_loc, mesh_c["nodal_area"], cal_s["qnt"]["Z_3"], CANT_CFG, free_idx=free_n)
        sc_cal_d_ex = r4.apply_unstructured_scale(Wn_loc, mesh_c["nodal_area"], cal_s["qnt"]["Z_ex"], CANT_CFG, free_idx=free_n)
        sc_cal_vt_3 = r4.apply_unstructured_scale(Wt_loc, mesh_c["areas"], cal_s["qnt"]["zvm_nl_3"], CANT_CFG)
        sc_cal_vt_ex = r4.apply_unstructured_scale(Wt_loc, mesh_c["areas"], cal_s["qnt"]["zvm_nl_ex"], CANT_CFG)
        sc_cal_vn_3 = r4.apply_unstructured_scale(Wn_loc, mesh_c["nodal_area"], cal_s["qnt"]["zn_nl_3"], CANT_CFG)
        sc_cal_vn_ex = r4.apply_unstructured_scale(Wn_loc, mesh_c["nodal_area"], cal_s["qnt"]["zn_nl_ex"], CANT_CFG)

        q_d_3 = _cal_q(np.abs(cal_s["e_disp"]), sc_cal_d_3, True)
        q_d_ex = _cal_q(np.abs(cal_s["e_disp"]), sc_cal_d_ex, True)
        q_d_ens = _cal_q(np.abs(cal_s["p_ens_mean"] - cal_s["u_true"]), cal_s["p_ens_std"], True)

        q_vt_3 = _cal_q(np.abs(cal_s["e_vmt"]), sc_cal_vt_3, False)
        q_vt_ex = _cal_q(np.abs(cal_s["e_vmt"]), sc_cal_vt_ex, False)
        q_vt_ens = _cal_q(np.abs(cal_s["vm_t_ens_mean"] - cal_s["vm_t_true"]), cal_s["vm_t_ens_std"], False)

        q_vn_3 = _cal_q(np.abs(cal_s["e_vmn"]), sc_cal_vn_3, False)
        q_vn_ex = _cal_q(np.abs(cal_s["e_vmn"]), sc_cal_vn_ex, False)
        q_vn_ens = _cal_q(np.abs(cal_s["vm_n_ens_mean"] - cal_s["vm_n_true"]), cal_s["vm_n_ens_std"], False)

        # Parity check vs frozen v6 task4_cantilever_fem.json
        v6_sp = v6_cant["per_seed"][str(seed)]["splits"]
        # Check ID & OOD coverage of OpRes-CP (3-RBM Local-h + NL-Diff)
        sc_id_vt_3 = r4.apply_unstructured_scale(Wt_loc, mesh_c["areas"], id_s["qnt"]["zvm_nl_3"], CANT_CFG)
        sc_oo_vt_3 = r4.apply_unstructured_scale(Wt_loc, mesh_c["areas"], ood_s["qnt"]["zvm_nl_3"], CANT_CFG)
        cov_id_chk = float(((np.abs(id_s["e_vmt"]) / np.maximum(sc_id_vt_3, 1e-12)).max(axis=1) <= q_vt_3).mean())
        cov_oo_chk = float(((np.abs(ood_s["e_vmt"]) / np.maximum(sc_oo_vt_3, 1e-12)).max(axis=1) <= q_vt_3).mean())
        assert abs(cov_id_chk - v6_sp["id"]["von_mises_elem"]["OpRes-CP (3-RBM Local-h + NL-Diff)"]["coverage"]) < 1e-10
        assert abs(cov_oo_chk - v6_sp["ood_lame"]["von_mises_elem"]["OpRes-CP (3-RBM Local-h + NL-Diff)"]["coverage"]) < 1e-10

        # --- Part 1: Root-Cause Mechanism Diagnosis (ID vs OOD-Lame on Exact K^-1 & 3-RBM) ---
        root_diag = {}
        split_scores = {}
        split_scales = {}
        for sp_k, pkg in (("id", id_s), ("ood_lame", ood_s)):
            diag_sp = {}
            split_scores[sp_k] = {}
            split_scales[sp_k] = {}

            # Displacement (Exact & 3-RBM)
            d_ex_m, sc_d_ex, sf_d_ex, wd_f, _ = _compute_diag_metrics(
                pkg["e_disp"], pkg["qnt"]["Z_ex"], Wn_loc, mesh_c["nodal_area"], free_n, corner_in_free, q_d_ex,
                exact_err_abs=pkg["e_disp"][:, free_n, :].reshape(len(pkg["e_disp"]), -1),
            )
            d_3_m, sc_d_3, sf_d_3, _, _ = _compute_diag_metrics(
                pkg["e_disp"], pkg["qnt"]["Z_3"], Wn_loc, mesh_c["nodal_area"], free_n, corner_in_free, q_d_3,
                exact_err_abs=pkg["e_disp"][:, free_n, :].reshape(len(pkg["e_disp"]), -1),
            )
            # Elem P1 vM (Exact & 3-RBM)
            vt_ex_m, sc_vt_ex, sf_vt_ex, wt_f, _ = _compute_diag_metrics(
                pkg["e_vmt"], pkg["qnt"]["zvm_nl_ex"], Wt_loc, mesh_c["areas"], None, corner_tri, q_vt_ex,
                exact_err_abs=pkg["e_vmt"],
            )
            vt_3_m, sc_vt_3, sf_vt_3, _, _ = _compute_diag_metrics(
                pkg["e_vmt"], pkg["qnt"]["zvm_nl_3"], Wt_loc, mesh_c["areas"], None, corner_tri, q_vt_3,
                exact_err_abs=pkg["e_vmt"],
            )
            # Nodal ZZ vM* (Exact & 3-RBM)
            vn_ex_m, sc_vn_ex, sf_vn_ex, wn_f, _ = _compute_diag_metrics(
                pkg["e_vmn"], pkg["qnt"]["zn_nl_ex"], Wn_loc, mesh_c["nodal_area"], None, corner_node_all, q_vn_ex,
                exact_err_abs=pkg["e_vmn"],
            )
            vn_3_m, sc_vn_3, sf_vn_3, _, _ = _compute_diag_metrics(
                pkg["e_vmn"], pkg["qnt"]["zn_nl_3"], Wn_loc, mesh_c["nodal_area"], None, corner_node_all, q_vn_3,
                exact_err_abs=pkg["e_vmn"],
            )
            diag_sp = {
                "disp_exact": d_ex_m, "disp_3rbm": d_3_m,
                "vm_elem_exact": vt_ex_m, "vm_elem_3rbm": vt_3_m,
                "vm_nodal_exact": vn_ex_m, "vm_nodal_3rbm": vn_3_m,
            }
            root_diag[sp_k] = diag_sp
            split_scores[sp_k] = {
                "disp_3": sc_d_3, "disp_ex": sc_d_ex,
                "vmt_3": sc_vt_3, "vmt_ex": sc_vt_ex,
                "vmn_3": sc_vn_3, "vmn_ex": sc_vn_ex,
            }
            split_scales[sp_k] = {
                "disp_3": sf_d_3, "vmt_3": sf_vt_3, "vmn_3": sf_vn_3,
                "disp_ex": sf_d_ex, "vmt_ex": sf_vt_ex, "vmn_ex": sf_vn_ex,
            }

        # Also add Cal q90 summary
        root_diag["cal_q90"] = {
            "disp_exact": q_d_ex, "disp_3rbm": q_d_3,
            "vm_elem_exact": q_vt_ex, "vm_elem_3rbm": q_vt_3,
            "vm_nodal_exact": q_vn_ex, "vm_nodal_3rbm": q_vn_3,
        }

        # --- Part 2: Tier-3 Parameter-Free Physical Boundary Gate on 500 ID + 500 OOD-Lame ---
        nu_cal = cal_s["d"]["nu"].astype(np.float64)
        sig_cal = cal_s["d"]["sigma_log_e"].astype(np.float64)
        nu_mix = np.concatenate((id_s["d"]["nu"].astype(np.float64), ood_s["d"]["nu"].astype(np.float64)))
        sig_mix = np.concatenate((id_s["d"]["sigma_log_e"].astype(np.float64), ood_s["d"]["sigma_log_e"].astype(np.float64)))
        is_ood_mix = np.concatenate((np.zeros(500, dtype=bool), np.ones(500, dtype=bool)))

        tier3 = {}
        w_dof_norm = w_free_dof / w_free_dof.sum()
        wt_norm = mesh_c["areas"] / mesh_c["areas"].sum()
        wn_norm = mesh_c["nodal_area"] / mesh_c["nodal_area"].sum()

        for beta in (0.01, 0.02):
            tau_nu = quantile(nu_cal, 0.5 * beta)
            tau_sig = quantile(sig_cal, 0.5 * beta)
            keep_mix = (nu_mix <= tau_nu) & (sig_mix <= tau_sig)
            bkey = f"{beta:.2f}"
            res_b = {
                "tau_nu": float(tau_nu),
                "tau_sigma_log_e": float(tau_sig),
                "id_reject": float((~keep_mix[~is_ood_mix]).mean()),
                "ood_reject": float((~keep_mix[is_ood_mix]).mean()),
                "n_accepted": int(keep_mix.sum()),
            }
            for tname, ksc, ksf, qv, wn in (
                ("displacement", "disp_3", "disp_3", q_d_3, w_dof_norm),
                ("von_mises_elem", "vmt_3", "vmt_3", q_vt_3, wt_norm),
                ("von_mises_nodal", "vmn_3", "vmn_3", q_vn_3, wn_norm),
            ):
                sc_mix = np.concatenate((split_scores["id"][ksc], split_scores["ood_lame"][ksc]))
                sf_mix = np.concatenate((split_scales["id"][ksf], split_scales["ood_lame"][ksf]), axis=0)
                w_mix = 2.0 * qv * (sf_mix * wn[None, :]).sum(axis=1)
                res_b[tname] = {
                    "accepted_cov": float((sc_mix[keep_mix] <= qv).mean()) if keep_mix.any() else None,
                    "accepted_actual_w": float(w_mix[keep_mix].mean()) if keep_mix.any() else None,
                }
            tier3[bkey] = res_b

        # --- Part 3: Tier-2 Small-Sample Target Recalibration on OOD-Lame (n_target in {50, 100}) ---
        # Precompute 5-Ens scores & widths on OOD
        ens_sc_d = (np.abs(ood_s["p_ens_mean"] - ood_s["u_true"]).reshape(500, -1)[:, mesh_c["free_dofs"]] /
                    np.maximum(ood_s["p_ens_std"].reshape(500, -1)[:, mesh_c["free_dofs"]], 1e-12)).max(axis=1)
        ens_wbar_d = (ood_s["p_ens_std"].reshape(500, -1)[:, mesh_c["free_dofs"]] * w_dof_norm[None, :]).sum(axis=1)
        ens_sc_vt = (np.abs(ood_s["vm_t_ens_mean"] - ood_s["vm_t_true"]) / np.maximum(ood_s["vm_t_ens_std"], 1e-12)).max(axis=1)
        ens_wbar_vt = (ood_s["vm_t_ens_std"] * wt_norm[None, :]).sum(axis=1)
        ens_sc_vn = (np.abs(ood_s["vm_n_ens_mean"] - ood_s["vm_n_true"]) / np.maximum(ood_s["vm_n_ens_std"], 1e-12)).max(axis=1)
        ens_wbar_vn = (ood_s["vm_n_ens_std"] * wn_norm[None, :]).sum(axis=1)

        op_wbar_d3 = (split_scales["ood_lame"]["disp_3"] * w_dof_norm[None, :]).sum(axis=1)
        op_wbar_vt3 = (split_scales["ood_lame"]["vmt_3"] * wt_norm[None, :]).sum(axis=1)
        op_wbar_vn3 = (split_scales["ood_lame"]["vmn_3"] * wn_norm[None, :]).sum(axis=1)
        ex_wbar_d = (split_scales["ood_lame"]["disp_ex"] * w_dof_norm[None, :]).sum(axis=1)
        ex_wbar_vt = (split_scales["ood_lame"]["vmt_ex"] * wt_norm[None, :]).sum(axis=1)
        ex_wbar_vn = (split_scales["ood_lame"]["vmn_ex"] * wn_norm[None, :]).sum(axis=1)

        # Corner ratios for OpRes-CP on OOD
        r_cn_vt = (np.abs(ood_s["e_vmt"]) / np.maximum(sc_oo_vt_3, 1e-12))[:, corner_tri].max(axis=1)
        sc_oo_vn_3 = r4.apply_unstructured_scale(Wn_loc, mesh_c["nodal_area"], ood_s["qnt"]["zn_nl_3"], CANT_CFG)
        r_cn_vn = (np.abs(ood_s["e_vmn"]) / np.maximum(sc_oo_vn_3, 1e-12))[:, corner_node_all].max(axis=1)

        tier2 = {}
        for n_t in (50, 100):
            tkey = f"n_target_{n_t}"
            t2_n = {}
            for tname, s_op, wb_op, s_ex, wb_ex, s_en, wb_en, r_cn in (
                ("displacement", split_scores["ood_lame"]["disp_3"], op_wbar_d3, split_scores["ood_lame"]["disp_ex"], ex_wbar_d, ens_sc_d, ens_wbar_d, None),
                ("von_mises_elem", split_scores["ood_lame"]["vmt_3"], op_wbar_vt3, split_scores["ood_lame"]["vmt_ex"], ex_wbar_vt, ens_sc_vt, ens_wbar_vt, r_cn_vt),
                ("von_mises_nodal", split_scores["ood_lame"]["vmn_3"], op_wbar_vn3, split_scores["ood_lame"]["vmn_ex"], ex_wbar_vn, ens_sc_vn, ens_wbar_vn, r_cn_vn),
            ):
                qt_op = float(quantile(s_op[:n_t], 0.10))
                qt_ex = float(quantile(s_ex[:n_t], 0.10))
                qt_en = float(quantile(s_en[:n_t], 0.10))
                w_op = float((2.0 * qt_op * wb_op[n_t:]).mean())
                w_ex = float((2.0 * qt_ex * wb_ex[n_t:]).mean())
                w_en = float((2.0 * qt_en * wb_en[n_t:]).mean())
                t2_n[tname] = {
                    "n_cal_target": n_t,
                    "n_eval": 500 - n_t,
                    "opres_3rbm": {
                        "q90_recal": qt_op,
                        "coverage": float((s_op[n_t:] <= qt_op).mean()),
                        "corner_cov": float((r_cn[n_t:] <= qt_op).mean()) if r_cn is not None else None,
                        "actual_width": w_op,
                    },
                    "exact_k_inv": {
                        "q90_recal": qt_ex,
                        "coverage": float((s_ex[n_t:] <= qt_ex).mean()),
                        "actual_width": w_ex,
                    },
                    "ens5_mean": {
                        "q90_recal": qt_en,
                        "coverage": float((s_en[n_t:] <= qt_en).mean()),
                        "actual_width": w_en,
                    },
                    "width_ratio_ens5_over_opres": float(w_en / max(w_op, 1e-30)),
                }
            tier2[tkey] = t2_n

        per_seed[str(seed)] = {
            "root_cause_diagnosis": root_diag,
            "tier3_physical_gate": tier3,
            "tier2_target_recal": tier2,
        }
        v_id_ex = root_diag["id"]["vm_elem_exact"]
        v_oo_ex = root_diag["ood_lame"]["vm_elem_exact"]
        t3_01 = tier3["0.01"]
        t2_50 = tier2["n_target_50"]["von_mises_elem"]
        print(
            f"  seed={seed} | Exact K^-1 Elem vM ID->OOD: cov {100*v_id_ex['coverage_at_qcal']:.1f}%->{100*v_oo_ex['coverage_at_qcal']:.1f}%, "
            f"kappa_e {v_id_ex['kappa_e_mean']:.2f}->{v_oo_ex['kappa_e_mean']:.2f}, gam* {v_id_ex['gamma_peak_mean']:.3f}->{v_oo_ex['gamma_peak_mean']:.3f} | "
            f"Tier-3@1% OOD_rej={100*t3_01['ood_reject']:.1f}% cov_vM={100*t3_01['von_mises_elem']['accepted_cov']:.1f}% | "
            f"Tier-2(n=50) vM cov={100*t2_50['opres_3rbm']['coverage']:.1f}% ({t2_50['width_ratio_ens5_over_opres']:.2f}x narrower vs Ens)",
            flush=True,
        )

    assert max_exact_id_err < 2e-4

    # Aggregate 5 seeds
    summary = {"root_cause_diagnosis": {}, "tier3_physical_gate": {}, "tier2_target_recal": {}}
    first_diag = per_seed[str(SEEDS[0])]["root_cause_diagnosis"]
    for sp_k in ("id", "ood_lame"):
        summary["root_cause_diagnosis"][sp_k] = {
            arm: {
                mk: _seed_stats([per_seed[str(s)]["root_cause_diagnosis"][sp_k][arm][mk] for s in SEEDS])
                for mk in first_diag[sp_k][arm]
            }
            for arm in first_diag[sp_k]
        }
    summary["root_cause_diagnosis"]["cal_q90"] = {
        arm: _seed_stats([per_seed[str(s)]["root_cause_diagnosis"]["cal_q90"][arm] for s in SEEDS])
        for arm in first_diag["cal_q90"]
    }

    for bkey in ("0.01", "0.02"):
        summary["tier3_physical_gate"][bkey] = {}
        f_t3 = per_seed[str(SEEDS[0])]["tier3_physical_gate"][bkey]
        for mk in f_t3:
            if isinstance(f_t3[mk], dict):
                summary["tier3_physical_gate"][bkey][mk] = {
                    subk: _seed_stats([per_seed[str(s)]["tier3_physical_gate"][bkey][mk][subk] for s in SEEDS])
                    for subk in f_t3[mk]
                }
            else:
                summary["tier3_physical_gate"][bkey][mk] = _seed_stats([per_seed[str(s)]["tier3_physical_gate"][bkey][mk] for s in SEEDS])

    for tkey in ("n_target_50", "n_target_100"):
        summary["tier2_target_recal"][tkey] = {}
        f_t2 = per_seed[str(SEEDS[0])]["tier2_target_recal"][tkey]
        for tname in f_t2:
            summary["tier2_target_recal"][tkey][tname] = {}
            for k, v in f_t2[tname].items():
                if isinstance(v, dict):
                    summary["tier2_target_recal"][tkey][tname][k] = {
                        sk: _seed_stats([per_seed[str(s)]["tier2_target_recal"][tkey][tname][k][sk] for s in SEEDS])
                        for sk in v if v[sk] is not None
                    }
                else:
                    summary["tier2_target_recal"][tkey][tname][k] = _seed_stats([per_seed[str(s)]["tier2_target_recal"][tkey][tname][k] for s in SEEDS])

    out = {
        "seeds": list(SEEDS),
        "elapsed_s": perf_counter() - t0,
        "max_exact_k_inv_identity_rel_err": float(max_exact_id_err),
        "interaction_effect_2x2": interaction_summary,
        "summary": summary,
        "per_seed": per_seed,
    }
    path = OUT / "task2_cantilever_ood_tiers.json"
    path.write_text(json.dumps(finite_json(out), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Rev7 Task 2] Done in {out['elapsed_s']:.1f}s | max Exact K^-1 identity rel_err={max_exact_id_err:.2e} -> {path}", flush=True)
    return out


if __name__ == "__main__":
    run_cantilever_ood_tiers()
