"""Revision v8 Task 1 (Zero-Retraining Operator-Deployment Bridge + V4 Certification):
1. Part A (5-seed V2 / V3 / V4 vs Exact K^{-1} Deployment Bridge):
   Read-only reuse of frozen 5-seed [42, 137, 314, 271, 811] VectorDeepONet checkpoints & caches:
     - Perforated Plate (results/phase3_revision_v4/cache/elasticity/)
     - 4:1 Partially Clamped Cantilever (results/phase3_revision_v6/cache/cantilever/)
   Reuses the identical 3-RBM SA-AMG hierarchy (zero setup increment) with k in {2, 3, 4} V-cycles
   plus Exact K^{-1} oracle, reporting:
     - Energy contraction ||I - B_h K_h||_{K_h}: 5-seed mean, seed-max mean, global abs max, frac < 1;
     - Deployed coverage, actual width, and matched-90 width for disp, elem vM, and nodal vM*;
     - Solve incremental latency (V2 -> V3 -> V4) and fixed/varying-material P50 totals (ms).
   Cross-checks V2 and Exact K^{-1} against sealed v5/v6 JSONs (< 1e-5 parity).

2. Part B (Exact Full-Matrix l_inf Row-Sum & Cholesky-Weyl Certification for 3-RBM SA-AMG V4):
   Evaluates the exact same 25 instances/group (5 seeds x 5 ops) on Elasticity T_c ID & OOD-Lame
   as rev7_task1_certified_opnorms.py, verifies <1e-12 assembly unit test & <1e-11 Cholesky
   residuals, and computes explicit strict joint contraction fractions (1 - deg_joint) across all
   13 operator groups (325 total instances).

Outputs written to results/phase3_revision_v8/task1_v2_v3_v4_bridge.json.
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
from scipy.linalg import svdvals
from scipy.sparse.linalg import spsolve
import torch

from darcy_day15 import value_at_coverage
from darcy_phase0_eval import quantile
from phase3_common import finite_json
from phase3_summarize import SEEDS, stat
import rev4_task1_elasticity_fem as r4
import rev5_task2_elasticity_v5 as r5e
import rev6_task4_cantilever_fem as r6c
import rev7_task1_certified_opnorms as r7op


OUT = Path("results/phase3_revision_v8")
V4_ELAST = Path("results/phase3_revision_v4/cache/elasticity")
V6_CANT = Path("results/phase3_revision_v6/cache/cantilever")
R5_JSON = Path("results/phase3_revision_v5/task2_elasticity_v5.json")
R6_JSON = Path("results/phase3_revision_v6/task4_cantilever_fem.json")
R7_JSON = Path("results/phase3_revision_v7/task1_certified_opnorms.json")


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


def _load_frozen_plate_m0(ckpt_path, d_branch, device):
    assert ckpt_path.is_file(), f"Missing frozen Plate checkpoint: {ckpt_path}"
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    mc = r4.ELAST_CFG["model"]
    mdl = r4.VectorDeepONet(d_branch, 7, mc["width_branch"], mc["width_trunk"], mc["latent_dim"]).to(device)
    mdl.load_state_dict(ck["model"])
    return mdl.eval()


def _load_frozen_cant_m0(ckpt_path, d_branch, device):
    assert ckpt_path.is_file(), f"Missing frozen Cantilever checkpoint: {ckpt_path}"
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    mc = r6c.CANT_CFG["model"]
    mdl = r6c.CantileverDeepONet(d_branch, 7, mc["width_branch"], mc["width_trunk"], mc["latent_dim"]).to(device)
    mdl.load_state_dict(ck["model"])
    return mdl.eval()


# ---------------------------------------------------------------------------
# Parallel Worker for Part A (V2, V3, V4, Exact K^-1 on identical lv3)
# ---------------------------------------------------------------------------

_W_KIND = None
_W_MESH_C = None
_W_MESH_F = None
_W_V2T_C = None
_W_V2T_F = None
_W_B0_C = None
_W_B0_F = None
_W_CFG = None


def _init_bridge_worker(kind, mc, mf, vc, vf, bc, bf, cfg):
    global _W_KIND, _W_MESH_C, _W_MESH_F, _W_V2T_C, _W_V2T_F, _W_B0_C, _W_B0_F, _W_CFG
    _W_KIND = kind
    _W_MESH_C, _W_MESH_F = mc, mf
    _W_V2T_C, _W_V2T_F = vc, vf
    _W_B0_C, _W_B0_F = bc, bf
    _W_CFG = cfg


def _proc_one_bridge_case(job):
    w, nu_p, tx_c, ty_c, u_hat, use_fine = job
    mesh = _W_MESH_F if use_fine else _W_MESH_C
    v2t_norm = _W_V2T_F if use_fine else _W_V2T_C
    B0 = _W_B0_F if use_fine else _W_B0_C

    if _W_KIND == "plate":
        _, mu_tri, lam_tri = r4.case_lame_on_mesh(mesh, w, nu_p, _W_CFG)
        F_glob = r4.assemble_rhs_right_traction(mesh, tx_c, ty_c)
    else:
        _, mu_tri, lam_tri = r6c.cantilever_lame_on_coords(mesh["tri_cent"], w, nu_p, _W_CFG)
        F_glob = r6c.assemble_cantilever_rhs(mesh, tx_c, ty_c)

    K_ff = r4.assemble_stiffness_csc(mesh, mu_tri, lam_tri)
    r_f = (r4.assemble_full_k_matvec(mesh, mu_tri, lam_tri, u_hat) - F_glob)[mesh["free_dofs"]]

    # Single SA-AMG hierarchy setup, incremental V-cycles 1..4
    lv3 = r5e.build_vector_sa_amg_3rbm(K_ff, B0)
    K0 = lv3[0]["K"]
    x = np.zeros_like(r_f)
    snaps = {}
    for cyc in range(1, 5):
        res = r_f - K0 @ x
        x = x + r5e.vector_amg_vcycle_b(lv3, res, idx=0, nu=2)
        if cyc >= 2:
            snaps[f"v{cyc}"] = x.copy()
    snaps["exact"] = spsolve(K_ff, r_f)

    sig_hat_tri, vm_hat_tri = r4.compute_element_stress_and_vm(mesh, u_hat, mu_tri, lam_tri, nu_p)
    _, vm_hat_n = r5e.recover_nodal_stress_and_vm(v2t_norm, sig_hat_tri, nu_p)

    out_z, out_vt, out_vn = [], [], []
    for key in ("v2", "v3", "v4", "exact"):
        Z = np.zeros((mesh["n_pts"], 2), dtype=np.float64)
        Z.reshape(-1)[mesh["free_dofs"]] = snaps[key]
        z_vt = r5e.compute_nl_diff_vm_tri(mesh, sig_hat_tri, Z, mu_tri, lam_tri, nu_p)
        _, _, z_vn = r5e.compute_nodal_vm_proxies(v2t_norm, mesh, sig_hat_tri, Z, mu_tri, lam_tri, nu_p)
        out_z.append(Z.astype(np.float32))
        out_vt.append(z_vt.astype(np.float32))
        out_vn.append(z_vn.astype(np.float32))

    return (
        *out_z,
        *out_vt,
        *out_vn,
        vm_hat_tri.astype(np.float32),
        vm_hat_n.astype(np.float32),
        mu_tri.astype(np.float32),
        lam_tri.astype(np.float32),
    )


def _proc_split_bridge(pool, d, pred_single, use_fine):
    n = len(pred_single)
    jobs = [
        (d["w"][i].astype(np.float64), float(d["nu"][i]),
         d["tx_c"][i].astype(np.float64), d["ty_c"][i].astype(np.float64),
         pred_single[i].astype(np.float64), use_fine)
        for i in range(n)
    ]
    res = list(pool.map(_proc_one_bridge_case, jobs, chunksize=8))
    cols = list(zip(*res))
    names = [
        "Z_v2", "Z_v3", "Z_v4", "Z_exact",
        "zvt_v2", "zvt_v3", "zvt_v4", "zvt_exact",
        "zvn_v2", "zvn_v3", "zvn_v4", "zvn_exact",
        "vm_hat_tri", "vm_hat_n", "mu_tri", "lam_tri",
    ]
    return {nm: np.stack(cols[i]).astype(np.float64) for i, nm in enumerate(names)}


def _eval_geometry_bridge(kind, device, workers=6):
    if kind == "plate":
        cfg = r4.ELAST_CFG
        cache_root = V4_ELAST
        mesh_c = r4.build_perforated_plate_mesh(0.0165, 0.037, n_edge=30, n_hole=76, smooth_iters=26, verify=True)
        mesh_f = r4.build_perforated_plate_mesh(0.0085, 0.019, n_edge=60, n_hole=150, smooth_iters=26, verify=True)
        contr_seed_tag = 9699
        ref_summary = json.loads(R5_JSON.read_text(encoding="utf-8"))["summary"]
    else:
        cfg = r6c.CANT_CFG
        cache_root = V6_CANT
        mesh_c = r6c.build_cantilever_refined_mesh(h_corner=0.0265, h_outer=0.068, smooth_iters=18, verify=True)
        mesh_f = r6c.build_cantilever_refined_mesh(h_corner=0.0145, h_outer=0.0385, smooth_iters=18, verify=True)
        contr_seed_tag = 9799
        ref_summary = json.loads(R6_JSON.read_text(encoding="utf-8"))["summary"]

    v2t_c = mesh_c["v2t_mat"].multiply(1.0 / np.maximum(np.asarray(mesh_c["v2t_mat"].sum(axis=1)).ravel(), 1e-30)[:, None]).tocsr()
    v2t_f = mesh_f["v2t_mat"].multiply(1.0 / np.maximum(np.asarray(mesh_f["v2t_mat"].sum(axis=1)).ravel(), 1e-30)[:, None]).tocsr()
    B0_c = r5e.build_rbm_nullspace(mesh_c["pts"][mesh_c["free_nodes"]])
    B0_f = r5e.build_rbm_nullspace(mesh_f["pts"][mesh_f["free_nodes"]])

    def _masks(mesh):
        free_n = mesh["free_nodes"]
        if kind == "plate":
            rn = np.hypot(mesh["pts"][:, 0] - r4.HOLE_CX, mesh["pts"][:, 1] - r4.HOLE_CY)
            rt = np.hypot(mesh["tri_cent"][:, 0] - r4.HOLE_CX, mesh["tri_cent"][:, 1] - r4.HOLE_CY)
            zn_idx = np.flatnonzero((~mesh["is_dirichlet_node"]) & (rn <= r4.HOLE_R + 0.15))
            zt_idx = np.flatnonzero(rt <= r4.HOLE_R + 0.15).astype(np.int32)
        else:
            dcn = np.minimum(np.hypot(mesh["pts"][:, 0], mesh["pts"][:, 1] - 0.25),
                             np.hypot(mesh["pts"][:, 0], mesh["pts"][:, 1] - 0.75))
            dct = np.minimum(np.hypot(mesh["tri_cent"][:, 0], mesh["tri_cent"][:, 1] - 0.25),
                             np.hypot(mesh["tri_cent"][:, 0], mesh["tri_cent"][:, 1] - 0.75))
            zn_idx = np.flatnonzero((~mesh["is_dirichlet_node"]) & (dcn <= 0.25))
            zt_idx = np.flatnonzero(dct <= 0.25).astype(np.int32)
        zdof = np.empty(2 * len(zn_idx), dtype=np.int32)
        zdof[0::2] = 2 * zn_idx
        zdof[1::2] = 2 * zn_idx + 1
        return {
            "free_n": free_n,
            "zone_n": zn_idx,
            "free_dof_eval": mesh["free_dofs"],
            "zone_dof_eval": zdof,
            "w_free_dof": np.repeat(mesh["nodal_area"][free_n], 2),
            "nodal_area": mesh["nodal_area"],
            "zone_t": zt_idx,
            "tri_areas": mesh["areas"],
            "h_node": np.sqrt(mesh["nodal_area"]),
            "h_tri": np.sqrt(2.0 * mesh["areas"]),
        }

    masks_c = _masks(mesh_c)
    masks_f = _masks(mesh_f)
    c_h = 1.5
    Wn_loc_c = r5e.build_local_h_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], masks_c["h_node"], c_h)
    Wn_loc_f = r5e.build_local_h_envelope_matrix(mesh_f["pts"], mesh_f["nodal_area"], masks_f["h_node"], c_h)
    Wt_loc_c = r5e.build_local_h_envelope_matrix(mesh_c["tri_cent"], mesh_c["areas"], masks_c["h_tri"], c_h)
    Wt_loc_f = r5e.build_local_h_envelope_matrix(mesh_f["tri_cent"], mesh_f["areas"], masks_f["h_tri"], c_h)

    ops = ("v2", "v3", "v4", "exact")
    per_seed = {}

    for seed in SEEDS:
        t_s = perf_counter()
        sroot = cache_root / f"seed_{seed}"
        paths = {sp: sroot / "data" / f"{sp}.npz" for sp in ("cal", "id", "paired", "ood")}
        with np.load(paths["cal"]) as dcal:
            d_branch = dcal["branch"].shape[1]
        if kind == "plate":
            mdl = _load_frozen_plate_m0(sroot / "member_0.pt", d_branch, device)
            pred_fn = lambda br, ms: r4.predict_deeponet(mdl, br, ms, device).astype(np.float64)
        else:
            mdl = _load_frozen_cant_m0(sroot / "member_0.pt", d_branch, device)
            pred_fn = lambda br, ms: r6c.predict_cantilever(mdl, br, ms, device).astype(np.float64)

        def _build(pool, sp_name, use_fine):
            with np.load(paths[sp_name]) as raw:
                d = {k: raw[k] for k in raw.files}
            mesh = mesh_f if use_fine else mesh_c
            v2t_n = v2t_f if use_fine else v2t_c
            masks = masks_f if use_fine else masks_c
            Wn = Wn_loc_f if use_fine else Wn_loc_c
            Wt = Wt_loc_f if use_fine else Wt_loc_c
            u_true = d["U_f" if use_fine else "U_c"].astype(np.float64)
            p_single = pred_fn(d["branch"], mesh)
            qnt = _proc_split_bridge(pool, d, p_single, use_fine=use_fine)
            n = len(u_true)

            vm_t_true = np.empty((n, mesh["n_tri"]), dtype=np.float64)
            vm_n_true = np.empty((n, mesh["n_pts"]), dtype=np.float64)
            for i in range(n):
                st, vm_t_true[i] = r4.compute_element_stress_and_vm(mesh, u_true[i], qnt["mu_tri"][i], qnt["lam_tri"][i], float(d["nu"][i]))
                _, vm_n_true[i] = r5e.recover_nodal_stress_and_vm(v2t_n, st, float(d["nu"][i]))

            d_arms, vt_arms, vn_arms = {}, {}, {}
            for op in ops:
                sd = r4.apply_unstructured_scale(Wn, mesh["nodal_area"], qnt[f"Z_{op}"], cfg, free_idx=masks["free_n"])
                svt = r4.apply_unstructured_scale(Wt, mesh["areas"], qnt[f"zvt_{op}"], cfg)
                svn = r4.apply_unstructured_scale(Wn, mesh["nodal_area"], qnt[f"zvn_{op}"], cfg)
                d_arms[op] = (p_single, sd)
                vt_arms[op] = (qnt["vm_hat_tri"], svt)
                vn_arms[op] = (qnt["vm_hat_n"], svn)
            return d, masks, u_true, vm_t_true, vm_n_true, d_arms, vt_arms, vn_arms

        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_bridge_worker,
            initargs=(kind, mesh_c, mesh_f, v2t_c, v2t_f, B0_c, B0_f, cfg),
        ) as pool:
            cal_sp = _build(pool, "cal", False)
            id_sp = _build(pool, "id", False)
            fine_sp = _build(pool, "paired", True)
            ood_sp = _build(pool, "ood", False)

        _, cm, cu, cvt, cvn, c_da, c_vta, c_vna = cal_sp
        q_d = {
            op: quantile((np.abs(c_da[op][0] - cu).reshape(len(cu), -1)[:, cm["free_dof_eval"]] /
                          np.maximum(c_da[op][1].reshape(len(cu), -1)[:, cm["free_dof_eval"]], 1e-12)).max(axis=1), 0.10)
            for op in ops
        }
        q_vt = {
            op: quantile((np.abs(c_vta[op][0] - cvt) / np.maximum(c_vta[op][1], 1e-12)).max(axis=1), 0.10)
            for op in ops
        }
        q_vn = {
            op: quantile((np.abs(c_vna[op][0] - cvn) / np.maximum(c_vna[op][1], 1e-12)).max(axis=1), 0.10)
            for op in ops
        }

        seed_splits = {}
        for sp_k, sp_pkg in (("id", id_sp), ("fine_paired", fine_sp), ("ood_lame", ood_sp)):
            _, sm, yu, yvt, yvn, s_da, s_vta, s_vna = sp_pkg
            dr, vtr, vnr = {}, {}, {}
            for op in ops:
                dr[op] = r5e._eval_band_detailed(np.abs(s_da[op][0] - yu), s_da[op][1], sm["w_free_dof"], q_d[op],
                                                 eval_mask=sm["free_dof_eval"], hole_mask=sm["zone_dof_eval"])[0]
                vtr[op] = r5e._eval_band_detailed(np.abs(s_vta[op][0] - yvt), s_vta[op][1], sm["tri_areas"], q_vt[op],
                                                  eval_mask=None, hole_mask=sm["zone_t"])[0]
                vnr[op] = r5e._eval_band_detailed(np.abs(s_vna[op][0] - yvn), s_vna[op][1], sm["nodal_area"], q_vn[op],
                                                  eval_mask=None, hole_mask=sm["zone_n"])[0]
            seed_splits[sp_k] = {"displacement": dr, "von_mises_elem": vtr, "von_mises_nodal": vnr}

        # Energy contraction for V2, V3, V4 on identical 20 fields/split/seed
        contr = {}
        for sp_k, sp_pkg, use_f in (("id", id_sp, False), ("fine_paired", fine_sp, True), ("ood_lame", ood_sp, False)):
            d_raw = sp_pkg[0]
            mesh_u = mesh_f if use_f else mesh_c
            B0_u = B0_f if use_f else B0_c
            ev = {cyc: [] for cyc in (2, 3, 4)}
            rng_pi = np.random.default_rng(np.random.SeedSequence([seed, contr_seed_tag, int(use_f)]))
            for i in range(20):
                if kind == "plate":
                    _, mu_t, lam_t = r4.case_lame_on_mesh(mesh_u, d_raw["w"][i].astype(np.float64), float(d_raw["nu"][i]), cfg)
                else:
                    _, mu_t, lam_t = r6c.cantilever_lame_on_coords(mesh_u["tri_cent"], d_raw["w"][i].astype(np.float64), float(d_raw["nu"][i]), cfg)
                K_ff = r4.assemble_stiffness_csc(mesh_u, mu_t, lam_t)
                init = rng_pi.normal(size=K_ff.shape[0])
                lv3 = r5e.build_vector_sa_amg_3rbm(K_ff, B0_u)
                for cyc in (2, 3, 4):
                    ev[cyc].append(r4.power_iter_energy_vector(
                        K_ff, lambda r, c=cyc, lv=lv3: r5e.lift_vector_amg_v2_3rbm(lv, r, cycles=c, nu=2), init
                    ))
            contr[sp_k] = {
                f"v{cyc}": {
                    "energy_mean": float(np.mean(ev[cyc])),
                    "energy_max": float(np.max(ev[cyc])),
                    "frac_lt_1": float(np.mean([v < 1.0 for v in ev[cyc]])),
                    "values": [float(v) for v in ev[cyc]],
                }
                for cyc in (2, 3, 4)
            }

        # Stage-by-stage P50 latency for V2, V3, V4 on coarse T_c & fine T_f (20 cases)
        timings = {}
        for t_lbl, d_raw, mesh_u, B0_u, Wn_u, Wt_u in (
            ("coarse", id_sp[0], mesh_c, B0_c, Wn_loc_c, Wt_loc_c),
            ("fine", fine_sp[0], mesh_f, B0_f, Wn_loc_f, Wt_loc_f),
        ):
            if kind == "plate":
                t_feat_u = torch.from_numpy(r4.trunk_features(mesh_u["pts"])).to(device)
                x_coord_u = torch.from_numpy(mesh_u["pts"][:, 0].astype(np.float32)).to(device)
                fwd_one = lambda bi: mdl(bi, t_feat_u, x_coord_u)[0].cpu().numpy().astype(np.float64)
                lame_fn = lambda w_i, nu_i: r4.case_lame_on_mesh(mesh_u, w_i, nu_i, cfg)
                rhs_fn = lambda tx_i, ty_i: r4.assemble_rhs_right_traction(mesh_u, tx_i, ty_i)
            else:
                tf_np_u, hm_np_u = r6c.cantilever_trunk_features(mesh_u["pts"])
                tf_u = torch.from_numpy(tf_np_u).to(device)
                hm_u = torch.from_numpy(hm_np_u).to(device)
                fwd_one = lambda bi: mdl(bi, tf_u, hm_u)[0].cpu().numpy().astype(np.float64)
                lame_fn = lambda w_i, nu_i: r6c.cantilever_lame_on_coords(mesh_u["tri_cent"], w_i, nu_i, cfg)
                rhs_fn = lambda tx_i, ty_i: r6c.assemble_cantilever_rhs(mesh_u, tx_i, ty_i)

            # Warmup
            _ = pred_fn(d_raw["branch"][:1], mesh_u)
            _, mu_w, lam_w = lame_fn(d_raw["w"][0].astype(np.float64), float(d_raw["nu"][0]))
            K_w = r4.assemble_stiffness_csc(mesh_u, mu_w, lam_w)
            lv_w = r5e.build_vector_sa_amg_3rbm(K_w, B0_u)
            _ = r5e.lift_vector_amg_v2_3rbm(lv_w, np.ones(mesh_u["n_free_dofs"]), cycles=4, nu=2)
            if torch.cuda.is_available():
                torch.cuda.synchronize(device)

            t_nn1, t_fem, t_spmv, t_setup, t_env, t_orac = [], [], [], [], [], []
            t_sol = {2: [], 3: [], 4: []}
            t_fix = {2: [], 3: [], 4: []}
            t_var = {2: [], 3: [], 4: []}

            for i in range(20):
                bi = torch.from_numpy(d_raw["branch"][i:i + 1]).to(device)
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                t0 = perf_counter_ns()
                with torch.inference_mode():
                    u_p = fwd_one(bi)
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                tn1 = (perf_counter_ns() - t0) / 1e6
                t_nn1.append(tn1)

                w_i, nu_i = d_raw["w"][i].astype(np.float64), float(d_raw["nu"][i])
                tx_i, ty_i = d_raw["tx_c"][i].astype(np.float64), d_raw["ty_c"][i].astype(np.float64)
                t0 = perf_counter_ns()
                _, mu_t, lam_t = lame_fn(w_i, nu_i)
                K_ff = r4.assemble_stiffness_csc(mesh_u, mu_t, lam_t)
                F_g = rhs_fn(tx_i, ty_i)
                r_f = (r4.assemble_full_k_matvec(mesh_u, mu_t, lam_t, u_p) - F_g)[mesh_u["free_dofs"]]
                tfem = (perf_counter_ns() - t0) / 1e6
                t_fem.append(tfem)

                u_free = u_p.reshape(-1)[mesh_u["free_dofs"]]
                t0 = perf_counter_ns()
                _ = K_ff @ u_free - rhs_fn(tx_i, ty_i)[mesh_u["free_dofs"]]
                tspm = (perf_counter_ns() - t0) / 1e6
                t_spmv.append(tspm)

                t0 = perf_counter_ns()
                lv3 = r5e.build_vector_sa_amg_3rbm(K_ff, B0_u)
                tset = (perf_counter_ns() - t0) / 1e6
                t_setup.append(tset)

                sol_cyc = {}
                z_f = None
                for cyc in (2, 3, 4):
                    t0 = perf_counter_ns()
                    z_f = r5e.lift_vector_amg_v2_3rbm(lv3, r_f, cycles=cyc, nu=2)
                    tsol = (perf_counter_ns() - t0) / 1e6
                    t_sol[cyc].append(tsol)
                    sol_cyc[cyc] = tsol

                t0 = perf_counter_ns()
                _ = spsolve(K_ff, r_f)
                t_orac.append((perf_counter_ns() - t0) / 1e6)

                Z_tmp = np.zeros((mesh_u["n_pts"], 2), dtype=np.float64)
                Z_tmp.reshape(-1)[mesh_u["free_dofs"]] = z_f
                t0 = perf_counter_ns()
                sh, _ = r4.compute_element_stress_and_vm(mesh_u, u_p, mu_t, lam_t, nu_i)
                zvm = r5e.compute_nl_diff_vm_tri(mesh_u, sh, Z_tmp, mu_t, lam_t, nu_i)
                _ = r4.apply_unstructured_scale(Wn_u, mesh_u["nodal_area"], Z_tmp[None], cfg, free_idx=mesh_u["free_nodes"])
                _ = r4.apply_unstructured_scale(Wt_u, mesh_u["areas"], zvm[None], cfg)
                tenv = (perf_counter_ns() - t0) / 1e6
                t_env.append(tenv)

                for cyc in (2, 3, 4):
                    t_var[cyc].append(tn1 + tfem + tset + sol_cyc[cyc] + tenv)
                    t_fix[cyc].append(tn1 + tspm + sol_cyc[cyc] + tenv)

            timings[t_lbl] = {
                "single_deeponet_gpu_ms": float(np.median(t_nn1)),
                "fem_assembly_res_cpu_ms": float(np.median(t_fem)),
                "fixed_mat_spmv_res_cpu_ms": float(np.median(t_spmv)),
                "amg_setup_3rbm_cpu_ms": float(np.median(t_setup)),
                "env_nldiff_cpu_ms": float(np.median(t_env)),
                "exact_spsolve_cpu_ms": float(np.median(t_orac)),
                "solve_v2_ms": float(np.median(t_sol[2])),
                "solve_v3_ms": float(np.median(t_sol[3])),
                "solve_v4_ms": float(np.median(t_sol[4])),
                "delta_v3_vs_v2_ms": float(np.median(np.array(t_sol[3]) - np.array(t_sol[2]))),
                "delta_v4_vs_v2_ms": float(np.median(np.array(t_sol[4]) - np.array(t_sol[2]))),
                "fixed_mat_amortized_v2_ms": float(np.median(t_fix[2])),
                "fixed_mat_amortized_v3_ms": float(np.median(t_fix[3])),
                "fixed_mat_amortized_v4_ms": float(np.median(t_fix[4])),
                "varying_mat_total_v2_ms": float(np.median(t_var[2])),
                "varying_mat_total_v3_ms": float(np.median(t_var[3])),
                "varying_mat_total_v4_ms": float(np.median(t_var[4])),
            }

        per_seed[str(seed)] = {"splits": seed_splits, "energy_contraction": contr, "timings": timings}
        print(
            f"  [Bridge {kind:10s} s={seed}] ({perf_counter()-t_s:.1f}s) | "
            f"OOD en(V2/V3/V4)={contr['ood_lame']['v2']['energy_mean']:.4f}/{contr['ood_lame']['v3']['energy_mean']:.4f}/{contr['ood_lame']['v4']['energy_mean']:.4f} "
            f"(max={contr['ood_lame']['v2']['energy_max']:.4f}) | "
            f"T_c solve(V2/V3/V4)={timings['coarse']['solve_v2_ms']:.2f}/{timings['coarse']['solve_v3_ms']:.2f}/{timings['coarse']['solve_v4_ms']:.2f}ms",
            flush=True,
        )

    # Aggregate 5 seeds
    summary = {"splits": {}, "energy_contraction": {}, "timings": {}}
    for sp_k in ("id", "fine_paired", "ood_lame"):
        summary["splits"][sp_k] = {}
        for kind_k in ("displacement", "von_mises_elem", "von_mises_nodal"):
            summary["splits"][sp_k][kind_k] = {}
            for op in ops:
                mkeys = ("coverage", "actual_width", "matched90_width", "hole_zone_cov")
                summary["splits"][sp_k][kind_k][op] = {
                    mk: _seed_stats([per_seed[str(s)]["splits"][sp_k][kind_k][op][mk] for s in SEEDS])
                    for mk in mkeys
                }

        summary["energy_contraction"][sp_k] = {}
        for cyc in (2, 3, 4):
            ck = f"v{cyc}"
            all_vals = [v for s in SEEDS for v in per_seed[str(s)]["energy_contraction"][sp_k][ck]["values"]]
            seed_means = [per_seed[str(s)]["energy_contraction"][sp_k][ck]["energy_mean"] for s in SEEDS]
            seed_maxs = [per_seed[str(s)]["energy_contraction"][sp_k][ck]["energy_max"] for s in SEEDS]
            fracs = [per_seed[str(s)]["energy_contraction"][sp_k][ck]["frac_lt_1"] for s in SEEDS]
            summary["energy_contraction"][sp_k][ck] = {
                "energy_mean": _seed_stats(seed_means),
                "seed_max_mean": _seed_stats(seed_maxs),
                "global_abs_max": float(max(all_vals)),
                "n_instances_total": int(len(all_vals)),
                "frac_lt_1": float(np.mean(fracs)),
            }

    for t_lbl in ("coarse", "fine"):
        summary["timings"][t_lbl] = {
            mk: _seed_stats([per_seed[str(s)]["timings"][t_lbl][mk] for s in SEEDS])
            for mk in per_seed[str(SEEDS[0])]["timings"][t_lbl]
        }

    # Strict parity cross-check of V2 and Exact K^{-1} against sealed v5 / v6 JSONs
    for sp_k in ("id", "fine_paired", "ood_lame"):
        for kind_k, op_ref, ex_ref in (
            ("displacement", "OpRes-CP (3-RBM Local-h)", "OpRes-CP (Exact K^-1, Local-h)"),
            ("von_mises_elem", "OpRes-CP (3-RBM Local-h + NL-Diff)", "OpRes-CP (Exact K^-1, Local-h + NL-Diff)"),
            ("von_mises_nodal", "OpRes-CP (3-RBM Local-h + NL-Diff)", "OpRes-CP (Exact K^-1, Local-h + NL-Diff)"),
        ):
            for op_new, ref_name in (("v2", op_ref), ("exact", ex_ref)):
                for mk in ("coverage", "actual_width", "matched90_width"):
                    v_new = summary["splits"][sp_k][kind_k][op_new][mk]["mean"]
                    v_old = ref_summary["splits"][sp_k][kind_k][ref_name][mk]["mean"]
                    assert abs(v_new - v_old) < 1e-5, (
                        f"Parity mismatch {kind} {sp_k}.{kind_k}.{op_new}.{mk}: new={v_new:.6f} vs old={v_old:.6f}"
                    )
        v2_en_new = summary["energy_contraction"][sp_k]["v2"]["energy_mean"]["mean"]
        v2_en_old = ref_summary["energy_contraction"][sp_k]["mode3_energy_mean"]["mean"]
        assert abs(v2_en_new - v2_en_old) < 1e-5, (
            f"Energy parity mismatch {kind} {sp_k}: {v2_en_new:.6f} vs {v2_en_old:.6f}"
        )

    print(f"[Bridge {kind}] V2 & Exact K^-1 parity check PASS (<1e-5 vs sealed JSON)", flush=True)
    return {"summary": summary, "per_seed": {
        str(s): {
            "splits": per_seed[str(s)]["splits"],
            "timings": per_seed[str(s)]["timings"],
            "energy_contraction": {
                sp: {ck: {k: v for k, v in d.items() if k != "values"} for ck, d in per_seed[str(s)]["energy_contraction"][sp].items()}
                for sp in ("id", "fine_paired", "ood_lame")
            },
        }
        for s in SEEDS
    }}


# ---------------------------------------------------------------------------
# Part B: Exact Full-Matrix & Cholesky-Weyl Certification for 3-RBM SA-AMG V4
# ---------------------------------------------------------------------------

def unit_check_v4_exact():
    rng = np.random.default_rng(2028)
    mesh_sm = r4.build_perforated_plate_mesh(0.039, 0.080, n_edge=13, n_hole=32, smooth_iters=15, verify=True)
    w, _, nu_p, _, _ = r4.draw_elasticity_case(rng, [0.40, 0.55], [0.25, 0.34], r4.ELAST_CFG)
    _, mu_s, lam_s = r4.case_lame_on_mesh(mesh_sm, w, nu_p, r4.ELAST_CFG)
    K_sm = r4.assemble_stiffness_csc(mesh_sm, mu_s, lam_s)
    B0_sm = r5e.build_rbm_nullspace(mesh_sm["pts"][mesh_sm["free_nodes"]])
    m = K_sm.shape[0]
    I_m = np.eye(m, dtype=np.float64)

    lv3 = r5e.build_vector_sa_amg_3rbm(K_sm, B0_sm)
    M1 = r7op._vector_amg_vcycle_batch(lv3, I_m, idx=0, nu=2, default_b=3)
    E1 = -(K_sm @ M1.T).T
    E1[np.arange(m), np.arange(m)] += 1.0
    E2 = E1 @ E1
    E4 = E2 @ E2
    T_v4 = -E4
    T_v4[np.arange(m), np.arange(m)] += 1.0

    T_ref = np.column_stack([r5e.lift_vector_amg_v2_3rbm(lv3, K_sm @ I_m[:, j], cycles=4, nu=2) for j in range(m)])
    asm_err = float(np.linalg.norm(T_v4 - T_ref) / max(np.linalg.norm(T_ref), 1e-12))
    assert asm_err < 1e-12, f"V4 matrix assembly mismatch: {asm_err:.3e}"

    wf = np.repeat(mesh_sm["nodal_area"][mesh_sm["free_nodes"]], 2)
    wf /= wf.sum()
    sw, isw = np.sqrt(wf), 1.0 / np.sqrt(wf)
    res = r7op.evaluate_exact_and_certified_defects(T_v4, K_sm, sw, isw, rng.normal(size=m))
    assert res["max_chol_residual"] < 1e-11, f"V4 unit Cholesky residual {res['max_chol_residual']:.3e}"
    G1 = (sw[:, None] * (T_v4 - I_m)) * isw[None, :]
    exact_l2 = float(svdvals(G1)[0])
    exact_inf = float(np.linalg.norm(T_v4 - I_m, np.inf))
    assert abs(res["delta_inv_inf"] - exact_inf) < 1e-12
    assert exact_l2 <= res["delta_inv_l2w"] <= exact_l2 * 1.005 + 1e-12
    print(f"[Rev8 Unit Check PASS] 3-RBM V4 asm_err={asm_err:.2e}, max_chol_res={res['max_chol_residual']:.2e}", flush=True)
    return {"asm_rel_err": asm_err, "max_chol_residual": res["max_chol_residual"], "exact_l2": exact_l2, "exact_inf": exact_inf}


def _certify_v4_one_seed(args):
    seed, n_per_seed = args
    mesh_c = r4.build_perforated_plate_mesh(0.0165, 0.037, n_edge=30, n_hole=76, smooth_iters=26, verify=True)
    B0_c = r5e.build_rbm_nullspace(mesh_c["pts"][mesh_c["free_nodes"]])
    wf = np.repeat(mesh_c["nodal_area"][mesh_c["free_nodes"]], 2)
    wf /= wf.sum()
    sw_c = np.sqrt(wf)
    isw_c = 1.0 / sw_c
    m = mesh_c["n_free_dofs"]
    I_m = np.eye(m, dtype=np.float64)

    out_s = {}
    for sp_k in ("id", "ood"):
        with np.load(V4_ELAST / f"seed_{seed}/data/{sp_k}.npz") as raw:
            w_sp, nu_sp = raw["w"][:n_per_seed].astype(np.float64), raw["nu"][:n_per_seed].astype(np.float64)
        rows = []
        for i in range(n_per_seed):
            rng = np.random.default_rng(int(seed * 30000 + i * 23 + int(sp_k == "ood")))
            _, mu_t, lam_t = r4.case_lame_on_mesh(mesh_c, w_sp[i], float(nu_sp[i]), r4.ELAST_CFG)
            K_ff = r4.assemble_stiffness_csc(mesh_c, mu_t, lam_t)
            init = rng.normal(size=m)
            lv3 = r5e.build_vector_sa_amg_3rbm(K_ff, B0_c)
            M1 = r7op._vector_amg_vcycle_batch(lv3, I_m, idx=0, nu=2, default_b=3)
            E1 = -(K_ff @ M1.T).T
            E1[np.arange(m), np.arange(m)] += 1.0
            E2 = E1 @ E1
            E4 = E2 @ E2
            T_v4 = -E4
            T_v4[np.arange(m), np.arange(m)] += 1.0
            rows.append(r7op.evaluate_exact_and_certified_defects(T_v4, K_ff, sw_c, isw_c, init))
        agg = {}
        for mk in rows[0]:
            vals = [rw[mk] for rw in rows]
            if isinstance(vals[0], bool):
                agg[mk] = float(np.mean(vals))
            else:
                agg[mk] = float(np.max(vals) if ("max_" in mk) else np.mean(vals))
        agg["strict_joint_frac"] = 1.0 - agg["deg_joint"]
        out_s[f"elasticity_{sp_k}"] = agg
    return seed, out_s


def run_v4_certification(n_per_seed=5, workers=5):
    unit_res = unit_check_v4_exact()
    r7 = json.loads(R7_JSON.read_text(encoding="utf-8"))
    t0 = perf_counter()
    print(f"[Rev8 Part B] Certifying 3-RBM SA-AMG (V4) across 5 seeds x {n_per_seed} ops/seed...", flush=True)

    per_seed_v4 = {str(s): {} for s in SEEDS}
    with ProcessPoolExecutor(max_workers=min(workers, len(SEEDS))) as pool:
        for seed, res_s in pool.map(_certify_v4_one_seed, [(s, n_per_seed) for s in SEEDS]):
            per_seed_v4[str(seed)] = res_s
            print(
                f"  [V4 Cert s={seed}] ID strict={100*res_s['elasticity_id']['strict_joint_frac']:.0f}% j={res_s['elasticity_id']['delta_proj_joint_2_inf']:.3f} | "
                f"OOD strict={100*res_s['elasticity_ood']['strict_joint_frac']:.0f}% j={res_s['elasticity_ood']['delta_proj_joint_2_inf']:.3f} "
                f"(res={max(res_s['elasticity_id']['max_chol_residual'], res_s['elasticity_ood']['max_chol_residual']):.2e})",
                flush=True,
            )

    # Merge V7 summary + V4 summary and explicitly add strict_joint_frac for all 13 groups
    merged = json.loads(json.dumps(r7["certified_joint_summary"]))
    for sp_k in ("elasticity_id", "elasticity_ood"):
        merged[sp_k]["mode3_v4"] = {}
        for mk in per_seed_v4[str(SEEDS[0])][sp_k]:
            vals = [per_seed_v4[str(s)][sp_k][mk] for s in SEEDS]
            merged[sp_k]["mode3_v4"][mk] = _seed_stats(vals)

    global_max_res = r7["global_max_chol_residual"]
    global_max_gap = r7["global_max_energy_weyl_rel_gap"]
    n_tot_per_grp = int(len(SEEDS) * n_per_seed)

    for sp_k, ops in merged.items():
        for op_k, m in ops.items():
            strict_frac = 1.0 - m["deg_joint"]["mean"]
            m["strict_joint_frac"] = {"mean": float(strict_frac), "count": int(round(strict_frac * n_tot_per_grp)), "total": n_tot_per_grp}
            global_max_res = max(global_max_res, m["max_chol_residual"]["max"])
            global_max_gap = max(global_max_gap, m["max_energy_weyl_rel_gap"]["max"])
            for pkey in ("delta_proj_l2w", "delta_proj_en", "delta_proj_inf", "delta_proj_joint_2_inf"):
                assert m[pkey]["max"] <= 1.0 + 1e-9, f"Violation {sp_k}.{op_k}.{pkey}={m[pkey]['max']}"

    assert global_max_res < 1e-11, f"Max Cholesky-Weyl residual {global_max_res:.3e} >= 1e-11"
    return {
        "elapsed_s": perf_counter() - t0,
        "n_per_seed": int(n_per_seed),
        "total_instances_per_group": n_tot_per_grp,
        "total_instances_all_13_groups": 13 * n_tot_per_grp,
        "global_max_chol_residual": float(global_max_res),
        "global_max_energy_weyl_rel_gap": float(global_max_gap),
        "unit_check_v4": unit_res,
        "certified_joint_summary": merged,
        "v4_per_seed": per_seed_v4,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    t_all = perf_counter()

    cpu_str = platform.processor() or "Unknown CPU"
    gpu_str = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"
    print(f"[Rev8 Task 1] Hardware: CPU={cpu_str} | GPU={gpu_str}", flush=True)

    plate_bridge = _eval_geometry_bridge("plate", device, workers=args.workers)
    cant_bridge = _eval_geometry_bridge("cantilever", device, workers=args.workers)
    cert_v4 = run_v4_certification(n_per_seed=5, workers=min(args.workers, 5))

    out = {
        "seeds": list(SEEDS),
        "elapsed_s": perf_counter() - t_all,
        "hardware": {"cpu": cpu_str, "gpu": gpu_str},
        "plate": plate_bridge,
        "cantilever": cant_bridge,
        "certified_opnorms_with_v4": cert_v4,
    }
    path = OUT / "task1_v2_v3_v4_bridge.json"
    path.write_text(json.dumps(finite_json(out), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Rev8 Task 1] Complete in {out['elapsed_s']:.1f}s -> {path}", flush=True)


if __name__ == "__main__":
    main()
