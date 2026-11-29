"""Revision v10 Final CMAME Checks & Zero-Retraining Computations (Part A + Unified FEM Latency).

Strictly ZERO neural-network retraining; reads frozen checkpoints and sealed caches across all 5 formal
seeds [42, 137, 314, 271, 811]:
  1. Cross-grid score-perturbation |S_h - S_{h'}| (median, P90), flip-margin band fraction
     Pr(|S_h - q_h| <= |S_h - S_{h'}|), actual flip rate, and 250/250 split-recalibrated fine-grid
     controls on Darcy 32^2 -> 64^2 / 128^2 (Fixed-phys vs. Fixed-cell) and FEM Plate / Cantilever
     (T_c -> T_f across Disp., Elem. P1 vM, Nodal ZZ vM*).
  2. Fine-grid (T_f) 250/250 split-recalibrated BR/Verfurth, Zienkiewicz-Zhu, and OpRes-CP comparison
     on Perforated Plate and 4:1 Cantilever (plus cross-check against fine-mesh matched-90% widths).
  3. Worst-case positive-homogeneity absolute-floor bound & direct empirical supremum scan over all
     formal problem families (Darcy 64^2/32^2, Burgers 64, Allen-Cahn 64^2 T=1, L-shape 64^2,
     Plate T_c/T_f/OOD, Cantilever T_c/T_f/OOD) for eps_abs = 1e-10, rho_rel = 0.1, c in [0.1, 10].
  4. Missing Table D.7 (Cantilever overlap gate at 5% ID rejection): accepted-set coverages
     (Disp./Elem./Nodal) for Cal phys. RMS_w(Z_h) under 0.5x softening and 2.0x stiffening + FNR.
  5. Unified single-pass 5-seed P50 FEM latency decomposition (Plate & Cantilever, T_c & T_f, GPU+CPU)
     jointly timing V2, V3, V4, Exact spsolve, 5-Ens GPU, and break-even K_break without cross-run jitter.

Outputs written to results/phase3_revision_v10/cmame_final_checks.json.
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
from scipy.sparse.linalg import spsolve
import torch

from allen_cahn_phase2_probe import reconstruct as ac_reconstruct, scale as ac_scale
import burgers_phase1_ops as burg_ops
from darcy_data import apply_operator as darcy_apply_op
from darcy_day15 import arrays, value_at_coverage
from darcy_day15_ops import lift as darcy_lift, mixture as darcy_mix, physical_scale as darcy_phys_scale
from darcy_phase0_eval import quantile
from phase2d import batches, take
from phase2d_data import Protocol
from phase3_common import finite_json, mix as p3_mix
import phase3_p2_lshape_amg as lsh
from phase3_summarize import SEEDS, STAGE, stat
import rev3_task3_kernel_horizon as r3k
import rev4_task1_elasticity_fem as r4
import rev5_task2_elasticity_v5 as r5e
import rev6_task4_cantilever_fem as r6c
import rev9_task3_cantilever_overlap_gate as r9t3


OUT = Path("results/phase3_revision_v10")
REV_CACHE = Path("results/phase3_revision/cache")
LSHAPE_ROOT = Path("results/phase3_p2/lshape_darcy")
V4_ELAST = Path("results/phase3_revision_v4/cache/elasticity")
V6_CANT = Path("results/phase3_revision_v6/cache/cantilever")
FROZEN_ROOT = STAGE / "phase2d_frozen"


def _seed_stats(values):
    _, avg, sd, lo, hi = stat(values)
    return {
        "mean": float(avg),
        "sd": float(sd),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "per_seed": {str(s): float(v) for s, v in zip(SEEDS, values)},
    }


def _agg_list_of_dicts(rows):
    keys = list(rows[0].keys())
    return {k: _seed_stats([r[k] for r in rows]) for k in keys}


def _recal_250_2fold(scores_fine, scales_fine, mask_eval=None, mean_weights=None):
    """Leakage-free 2-fold 250/250 fine-grid split recalibration on 500 fine test cases."""
    n = len(scores_fine)
    half = n // 2
    s_eval = scales_fine.reshape(n, -1) if mask_eval is None else scales_fine.reshape(n, -1)[:, mask_eval]
    if mean_weights is None:
        mean_sc = s_eval.mean(axis=1)
    else:
        w_norm = mean_weights / np.maximum(mean_weights.sum(), 1e-30)
        mean_sc = (s_eval * w_norm[None, :]).sum(axis=1)

    covs, act_ws = [], []
    for cal_sl, te_sl in ((slice(0, half), slice(half, n)), (slice(half, n), slice(0, half))):
        qf = float(quantile(scores_fine[cal_sl], 0.10))
        covs.append(float((scores_fine[te_sl] <= qf).mean()))
        act_ws.append(float((2.0 * qf * mean_sc[te_sl]).mean()))
    q_m90 = float(value_at_coverage(scores_fine, 0.90))
    m90_w = float((2.0 * q_m90 * mean_sc).mean())
    return {
        "recal_cov": float(np.mean(covs)),
        "recal_act_w": float(np.mean(act_ws)),
        "fine_m90_w": m90_w,
    }


def _margin_metrics(s_coarse, s_fine, q_coarse, scales_fine, mask_eval=None, mean_weights=None):
    diff = np.abs(s_coarse - s_fine)
    margin = np.abs(s_coarse - q_coarse)
    in_band = margin <= diff
    flips = (s_coarse <= q_coarse) != (s_fine <= q_coarse)
    cov_c = float((s_coarse <= q_coarse).mean())
    cov_f = float((s_fine <= q_coarse).mean())
    rec = _recal_250_2fold(s_fine, scales_fine, mask_eval=mask_eval, mean_weights=mean_weights)
    return {
        "diff_median": float(np.median(diff)),
        "diff_p90": float(np.quantile(diff, 0.90)),
        "flip_band_frac": float(in_band.mean()),
        "actual_flip_frac": float(flips.mean()),
        "cov_coarse_paired": cov_c,
        "cov_fine_zeroshot": cov_f,
        "abs_drift_pp": float(100.0 * abs(cov_f - cov_c)),
        "signed_drift_pp": float(100.0 * (cov_f - cov_c)),
        **rec,
    }


def _track_rms_min(rms_arr, fam, split_name, seed, field_arr, env_fn):
    """Record minimum RMS_w(Z_h) and worst field candidate for homogeneity verification."""
    idx = int(np.argmin(rms_arr))
    return {
        "min_rms": float(rms_arr[idx]),
        "median_rms": float(np.median(rms_arr)),
        "family": fam,
        "split": split_name,
        "seed": int(seed),
        "idx": idx,
        "worst_z": field_arr[idx].copy(),
        "env_fn": env_fn,
    }


# ---------------------------------------------------------------------------
# Section 1 & 3A: Darcy 32^2 -> 64^2 / 128^2 Cross-Grid Margin + Homogeneity
# ---------------------------------------------------------------------------

def run_darcy_margin_and_homog(device, workers=4):
    print("[Rev10 1/5] Darcy 32^2 -> 64^2/128^2 margin diagnostics & structured RMS scan...", flush=True)
    tracks = {
        "darcy_32_to_64_fixed_phys": [],
        "darcy_32_to_64_fixed_cell": [],
        "darcy_32_to_128_fixed_phys": [],
        "darcy_32_to_128_fixed_cell": [],
    }
    homog_records = []

    for seed in SEEDS:
        p32 = r3k._ensure_darcy32_splits(seed, device, workers=workers)
        m32 = p32.open_frozen()
        cfg32, inv32, lam32 = p32.config, p32.plan["inverse"], p32.plan["lambda"]
        lpix = cfg32["physical_radius"] * 32.0  # 0.04 * 32 = 1.28

        def _prep32(split, grid, policy="fixed_physical"):
            d = arrays(p32.data_path(split, grid))
            inp, truth = p32.split(d, grid, None)
            pred = p32.predict(m32, inp, grid, None).astype(np.float64)
            a = inp[0].astype(np.float64)
            r = darcy_apply_op(a, pred) - 1.0
            z = darcy_lift(inv32, a, r)
            e = np.abs(pred - truth.astype(np.float64))
            r_use = cfg32["physical_radius"] if policy == "fixed_physical" else (lpix / float(grid))
            sc = np.maximum(darcy_mix(darcy_phys_scale(z, cfg32 | {"physical_radius": r_use}), lam32), 1e-12)
            scores = (e.reshape(len(e), -1) / sc.reshape(len(e), -1)).max(axis=1)
            return z, sc, scores

        z_cal, sc_cal, s_cal = _prep32("cal", 32, "fixed_physical")
        q32 = float(quantile(s_cal, 0.10))

        z32, sc32, s32 = _prep32("paired_test", 32, "fixed_physical")
        z64, sc64_p, s64_p = _prep32("paired_test", 64, "fixed_physical")
        _, sc64_c, s64_c = _prep32("paired_test", 64, "fixed_cell")
        z128, sc128_p, s128_p = _prep32("paired_test", 128, "fixed_physical")
        _, sc128_c, s128_c = _prep32("paired_test", 128, "fixed_cell")

        tracks["darcy_32_to_64_fixed_phys"].append(_margin_metrics(s32, s64_p, q32, sc64_p))
        tracks["darcy_32_to_64_fixed_cell"].append(_margin_metrics(s32, s64_c, q32, sc64_c))
        tracks["darcy_32_to_128_fixed_phys"].append(_margin_metrics(s32, s128_p, q32, sc128_p))
        tracks["darcy_32_to_128_fixed_cell"].append(_margin_metrics(s32, s128_c, q32, sc128_c))

        for sp_lbl, z_arr, gd, pol in (
            ("cal_32", z_cal, 32, "fixed_physical"),
            ("test_32", z32, 32, "fixed_physical"),
            ("test_64", z64, 64, "fixed_physical"),
            ("test_128", z128, 128, "fixed_physical"),
        ):
            rms = np.sqrt((z_arr.reshape(len(z_arr), -1) ** 2).mean(axis=1))
            r_use = cfg32["physical_radius"] if pol == "fixed_physical" else (lpix / float(gd))
            homog_records.append(_track_rms_min(
                rms, "Darcy_32", sp_lbl, seed, z_arr,
                lambda arr, c=cfg32 | {"physical_radius": r_use}, ll=lam32: np.hypot(darcy_mix(darcy_phys_scale(arr[None], c), ll)[0], 1e-10),
            ))

        # Structured Darcy 64^2, Burgers 64, AC 64^2 T=1, L-shape 64^2
        # Darcy 64^2
        r64 = REV_CACHE / "darcy" / f"seed_{seed}"
        p64 = Protocol("darcy", seed, 64, r64, FROZEN_ROOT / f"seed_{seed}", device)
        m64 = p64.open_frozen()
        for sp_k in ("cal", "id_test", "ood_a", "ood_b"):
            d = arrays(r64 / f"data/{sp_k}.npz")
            inp, _ = p64.split(d, 64, None)
            pred = p64.predict(m64, inp, 64, None).astype(np.float64)
            a = inp[0].astype(np.float64)
            z = darcy_lift(p64.plan["inverse"], a, darcy_apply_op(a, pred) - 1.0)
            rms = np.sqrt((z.reshape(len(z), -1) ** 2).mean(axis=1))
            homog_records.append(_track_rms_min(
                rms, "Darcy_64", sp_k, seed, z,
                lambda arr, c=p64.config, ll=p64.plan["lambda"]: np.hypot(darcy_mix(darcy_phys_scale(arr[None], c), ll)[0], 1e-10),
            ))

        # Burgers 64
        rb = REV_CACHE / "burgers" / f"seed_{seed}"
        pb = Protocol("burgers", seed, 64, rb, FROZEN_ROOT / f"seed_{seed}", device)
        mb = pb.open_frozen()
        for sp_k in ("cal", "id", "ood", "ood_high"):
            d = arrays(rb / f"data/{sp_k}.npz")
            inp, _ = pb.split(d, 64, pb.frames)
            pred = pb.predict(mb, inp, 64, pb.frames).astype(np.float64)
            full = np.concatenate((inp[0][:, None].astype(np.float64), pred), axis=1)
            nu = inp[1].astype(np.float64)
            r_b = burg_ops.trajectory_residual(full, nu, pb.config)
            z_b = burg_ops.lift("adv_diff", full, r_b, nu, pb.config)
            rms = np.sqrt((z_b.reshape(len(z_b), -1) ** 2).mean(axis=1))
            homog_records.append(_track_rms_min(
                rms, "Burgers_64", sp_k, seed, z_b,
                lambda arr, c=pb.config: np.hypot(burg_ops.mixed(burg_ops.envelope(arr[None], c), c.get("lambda", 0.85))[0], 1e-10),
            ))

        # Allen-Cahn 64^2 T=1
        rac = REV_CACHE / "allen_cahn" / f"seed_{seed}"
        pac = Protocol("allen_cahn", seed, 64, rac, FROZEN_ROOT / f"seed_{seed}", device)
        mac = pac.open_frozen()
        for sp_k in ("cal", "id", "ood"):
            d = arrays(rac / f"data/{sp_k}.npz")
            inp, truth = pac.split(d, 64, pac.cal_frames)
            pred = np.concatenate([pac.predict(mac, take(inp, sl), 64, pac.cal_frames).astype(np.float64) for sl in batches(len(truth), 16)], axis=0)
            initial, nu, rho = inp
            full = np.concatenate((initial[:, None].astype(np.float64), pred), axis=1)
            z_ac, _ = ac_reconstruct(full, nu, rho, pac.config, "reaction_strang")
            rms = np.sqrt((z_ac.reshape(len(z_ac), -1) ** 2).mean(axis=1))
            homog_records.append(_track_rms_min(
                rms, "AllenCahn_64_T1", sp_k, seed, z_ac,
                lambda arr, c=pac.config: np.hypot(ac_scale(arr[None], c)[0], 1e-10),
            ))

        # L-shape 64^2
        lroot = LSHAPE_ROOT / f"seed_{seed}"
        ck = torch.load(lroot / "fno_member_0.pt", map_location=device, weights_only=True)
        mlsh = lsh.LShapeFNO(lsh.CFG["model"]).to(device)
        mlsh.load_state_dict(ck["model"])
        mlsh.eval()
        m_lsh = lsh.lshape_mask(64)
        for sp_k in ("cal", "id_test", "ood_a"):
            d = arrays(lroot / f"data/{sp_k}.npz")
            a = d["a"].astype(np.float64)
            pred = lsh.predict_lshape(mlsh, d["a"], device, batch=32).astype(np.float64)
            with ProcessPoolExecutor(max_workers=workers) as pool:
                lifted = list(pool.map(lsh._lift_one_field, [(a[i], pred[i]) for i in range(len(a))], chunksize=8))
            z_lsh = np.stack([x[2] for x in lifted])
            rms = np.sqrt((z_lsh[:, m_lsh] ** 2).mean(axis=1))
            homog_records.append(_track_rms_min(
                rms, "LShape_64", sp_k, seed, z_lsh,
                lambda arr, c=lsh.CFG, ml=m_lsh: np.hypot(lsh.masked_physical_scale(arr[None], c)[0][ml], 1e-10),
            ))

    summary_tracks = {k: _agg_list_of_dicts(v) for k, v in tracks.items()}
    return summary_tracks, homog_records


# ---------------------------------------------------------------------------
# Section 1B, 2, 3B, 5: FEM Plate & Cantilever Margin, BR/ZZ Recal, RMS, Timing
# ---------------------------------------------------------------------------

def run_fem_all(kind, device, workers=6):
    """Zero-retraining FEM checks for kind in {'plate', 'cantilever'}."""
    print(f"[Rev10 FEM {kind}] Building meshes and running zero-retraining cross-grid/BR-ZZ/RMS/timing checks...", flush=True)
    if kind == "plate":
        mesh_c = r4.build_perforated_plate_mesh(0.0165, 0.037, n_edge=30, n_hole=76, smooth_iters=26, verify=True)
        mesh_f = r4.build_perforated_plate_mesh(0.0085, 0.019, n_edge=60, n_hole=150, smooth_iters=26, verify=True)
        cache_dir = V4_ELAST
        cfg = dict(r5e.ELAST_CFG)
        l_phys = 0.03
        pred_fn = lambda mdl, br, ms: r4.predict_deeponet(mdl, br, ms, device).astype(np.float64)
        load_m = lambda p, d_b: r5e._load_frozen_deeponet(p, d_b, device)[0]
        split_fn = r5e._process_split_v5
        init_fn = r5e._init_worker_v5
        lame_fn_mesh = lambda ms, w_i, nu_i: r4.case_lame_on_mesh(ms, w_i, nu_i, cfg)
        rhs_fn_mesh = lambda ms, tx_i, ty_i: r4.assemble_rhs_right_traction(ms, tx_i, ty_i)
    else:
        mesh_c = r6c.build_cantilever_refined_mesh(h_corner=0.0265, h_outer=0.068, smooth_iters=18, verify=True)
        mesh_f = r6c.build_cantilever_refined_mesh(h_corner=0.0145, h_outer=0.0385, smooth_iters=18, verify=True)
        cache_dir = V6_CANT
        cfg = dict(r6c.CANT_CFG)
        cfg["locked_l_phys"] = 0.06
        cfg["locked_c_h_vm"] = 1.5
        cfg["locked_c_h_disp"] = 1.5
        l_phys = 0.06
        pred_fn = lambda mdl, br, ms: r6c.predict_cantilever(mdl, br, ms, device).astype(np.float64)
        load_m = lambda p, d_b: r9t3._load_frozen_cant(p, d_b, device)
        split_fn = r6c._proc_split_cant
        init_fn = r6c._init_proc_worker
        lame_fn_mesh = lambda ms, w_i, nu_i: r6c.cantilever_lame_on_coords(ms["tri_cent"], w_i, nu_i, cfg)
        rhs_fn_mesh = lambda ms, tx_i, ty_i: r6c.assemble_cantilever_rhs(ms, tx_i, ty_i)

    c_h = float(cfg.get("locked_c_h_vm", 1.5))
    v2t_c = mesh_c["v2t_mat"].multiply(1.0 / np.maximum(np.asarray(mesh_c["v2t_mat"].sum(axis=1)).ravel(), 1e-30)[:, None]).tocsr()
    v2t_f = mesh_f["v2t_mat"].multiply(1.0 / np.maximum(np.asarray(mesh_f["v2t_mat"].sum(axis=1)).ravel(), 1e-30)[:, None]).tocsr()
    B0_c = r5e.build_rbm_nullspace(mesh_c["pts"][mesh_c["free_nodes"]])
    B0_f = r5e.build_rbm_nullspace(mesh_f["pts"][mesh_f["free_nodes"]])

    Wn_fix_c = r4.build_mass_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], l_phys)
    Wn_fix_f = r4.build_mass_envelope_matrix(mesh_f["pts"], mesh_f["nodal_area"], l_phys)
    Wt_fix_c = r4.build_mass_envelope_matrix(mesh_c["tri_cent"], mesh_c["areas"], l_phys)
    Wt_fix_f = r4.build_mass_envelope_matrix(mesh_f["tri_cent"], mesh_f["areas"], l_phys)

    Wn_loc_c = r5e.build_local_h_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], np.sqrt(mesh_c["nodal_area"]), c_h)
    Wn_loc_f = r5e.build_local_h_envelope_matrix(mesh_f["pts"], mesh_f["nodal_area"], np.sqrt(mesh_f["nodal_area"]), c_h)
    Wt_loc_c = r5e.build_local_h_envelope_matrix(mesh_c["tri_cent"], mesh_c["areas"], np.sqrt(2.0 * mesh_c["areas"]), c_h)
    Wt_loc_f = r5e.build_local_h_envelope_matrix(mesh_f["tri_cent"], mesh_f["areas"], np.sqrt(2.0 * mesh_f["areas"]), c_h)

    margin_rows = {t: [] for t in ("disp", "elem_vm", "nodal_vm")}
    brzz_rows = {t: {m: [] for m in ("BR_CP", "ZZ_CP", "OpRes_3RBM")} for t in ("disp", "elem_vm", "nodal_vm")}
    homog_records = []
    timing_rows = {"coarse": [], "fine": []}

    for seed in SEEDS:
        sroot = cache_dir / f"seed_{seed}"
        with np.load(sroot / "data/cal.npz") as rc, np.load(sroot / "data/paired.npz") as rp, \
             np.load(sroot / "data/id.npz") as ri, np.load(sroot / "data/ood.npz") as ro:
            d_cal = {k: rc[k] for k in rc.files}
            d_pair = {k: rp[k] for k in rp.files}
            d_id = {k: ri[k] for k in ri.files}
            d_ood = {k: ro[k] for k in ro.files}

        d_b = d_cal["branch"].shape[1]
        models = [load_m(sroot / f"member_{m_idx}.pt", d_b) for m_idx in range(5)]
        mdl0 = models[0]

        def _eval_mesh_fields(pool, d, mesh, v2t, Wn_f, Wt_f, Wn_l, Wt_l, use_fine):
            p = pred_fn(mdl0, d["branch"], mesh)
            u_tr = d["U_f" if use_fine else "U_c"].astype(np.float64)
            qnt = split_fn(pool, d, p, use_fine=use_fine, need_oracle=False, need_2mode=False)
            n = len(u_tr)
            vm_t_tr = np.empty((n, mesh["n_tri"]), dtype=np.float64)
            vm_n_tr = np.empty((n, mesh["n_pts"]), dtype=np.float64)
            for i in range(n):
                st_tr, vm_t_tr[i] = r4.compute_element_stress_and_vm(mesh, u_tr[i], qnt["mu_tri"][i], qnt["lam_tri"][i], float(d["nu"][i]))
                _, vm_n_tr[i] = r5e.recover_nodal_stress_and_vm(v2t, st_tr, float(d["nu"][i]))

            free_n = mesh["free_nodes"]
            fdofs = mesh["free_dofs"]
            sc_op_d = r4.apply_unstructured_scale(Wn_l, mesh["nodal_area"], qnt["Z_3"], cfg, free_idx=free_n)
            sc_op_vt = r4.apply_unstructured_scale(Wt_l, mesh["areas"], qnt["zvm_nl_3"], cfg)
            sc_op_vn = r4.apply_unstructured_scale(Wn_l, mesh["nodal_area"], qnt["zn_nl_3"], cfg)

            sc_br_d = np.repeat(r4.apply_unstructured_scale(Wn_f, mesh["nodal_area"], qnt["br_node"], cfg, free_idx=free_n)[:, :, None], 2, axis=2)
            sc_zz_d = np.repeat(r4.apply_unstructured_scale(Wn_f, mesh["nodal_area"], qnt["zz_node"], cfg, free_idx=free_n)[:, :, None], 2, axis=2)
            sc_br_vt = r4.apply_unstructured_scale(Wt_f, mesh["areas"], qnt["br_tri"], cfg)
            sc_zz_vt = r4.apply_unstructured_scale(Wt_f, mesh["areas"], qnt["zz_tri"], cfg)
            sc_br_vn = r4.apply_unstructured_scale(Wn_f, mesh["nodal_area"], qnt["br_node"], cfg)
            sc_zz_vn = r4.apply_unstructured_scale(Wn_f, mesh["nodal_area"], qnt["zz_node"], cfg)

            score_d = (np.abs(p - u_tr).reshape(n, -1)[:, fdofs] / np.maximum(sc_op_d.reshape(n, -1)[:, fdofs], 1e-12)).max(axis=1)
            score_vt = (np.abs(qnt["vm_hat_tri"] - vm_t_tr) / np.maximum(sc_op_vt, 1e-12)).max(axis=1)
            score_vn = (np.abs(qnt["vm_hat_n"] - vm_n_tr) / np.maximum(sc_op_vn, 1e-12)).max(axis=1)

            return {
                "fdofs": fdofs,
                "free_n": free_n,
                "Z_3": qnt["Z_3"],
                "zvm_nl_3": qnt["zvm_nl_3"],
                "zn_nl_3": qnt["zn_nl_3"],
                "scores": {
                    "disp": {"OpRes_3RBM": score_d,
                             "BR_CP": (np.abs(p - u_tr).reshape(n, -1)[:, fdofs] / np.maximum(sc_br_d.reshape(n, -1)[:, fdofs], 1e-12)).max(axis=1),
                             "ZZ_CP": (np.abs(p - u_tr).reshape(n, -1)[:, fdofs] / np.maximum(sc_zz_d.reshape(n, -1)[:, fdofs], 1e-12)).max(axis=1)},
                    "elem_vm": {"OpRes_3RBM": score_vt,
                                "BR_CP": (np.abs(qnt["vm_hat_tri"] - vm_t_tr) / np.maximum(sc_br_vt, 1e-12)).max(axis=1),
                                "ZZ_CP": (np.abs(qnt["vm_hat_tri"] - vm_t_tr) / np.maximum(sc_zz_vt, 1e-12)).max(axis=1)},
                    "nodal_vm": {"OpRes_3RBM": score_vn,
                                 "BR_CP": (np.abs(qnt["vm_hat_n"] - vm_n_tr) / np.maximum(sc_br_vn, 1e-12)).max(axis=1),
                                 "ZZ_CP": (np.abs(qnt["vm_hat_n"] - vm_n_tr) / np.maximum(sc_zz_vn, 1e-12)).max(axis=1)},
                },
                "scales": {
                    "disp": {"OpRes_3RBM": sc_op_d, "BR_CP": sc_br_d, "ZZ_CP": sc_zz_d},
                    "elem_vm": {"OpRes_3RBM": sc_op_vt, "BR_CP": sc_br_vt, "ZZ_CP": sc_zz_vt},
                    "nodal_vm": {"OpRes_3RBM": sc_op_vn, "BR_CP": sc_br_vn, "ZZ_CP": sc_zz_vn},
                },
            }

        with ProcessPoolExecutor(
            max_workers=workers, initializer=init_fn,
            initargs=(mesh_c, mesh_f, v2t_c, v2t_f, B0_c, B0_f, cfg),
        ) as pool:
            cal_c = _eval_mesh_fields(pool, d_cal, mesh_c, v2t_c, Wn_fix_c, Wt_fix_c, Wn_loc_c, Wt_loc_c, use_fine=False)
            pair_c = _eval_mesh_fields(pool, d_pair, mesh_c, v2t_c, Wn_fix_c, Wt_fix_c, Wn_loc_c, Wt_loc_c, use_fine=False)
            pair_f = _eval_mesh_fields(pool, d_pair, mesh_f, v2t_f, Wn_fix_f, Wt_fix_f, Wn_loc_f, Wt_loc_f, use_fine=True)
            id_c = _eval_mesh_fields(pool, d_id, mesh_c, v2t_c, Wn_fix_c, Wt_fix_c, Wn_loc_c, Wt_loc_c, use_fine=False)
            ood_c = _eval_mesh_fields(pool, d_ood, mesh_c, v2t_c, Wn_fix_c, Wt_fix_c, Wn_loc_c, Wt_loc_c, use_fine=False)

        # 1. Cross-grid margin diagnostics (paired T_c vs paired T_f, threshold from cal_c)
        w_f_map = {
            "disp": np.repeat(mesh_f["nodal_area"][mesh_f["free_nodes"]], 2),
            "elem_vm": mesh_f["areas"],
            "nodal_vm": mesh_f["nodal_area"],
        }
        for tgt in ("disp", "elem_vm", "nodal_vm"):
            qc = float(quantile(cal_c["scores"][tgt]["OpRes_3RBM"], 0.10))
            me_f = pair_f["fdofs"] if tgt == "disp" else None
            mw_f = w_f_map[tgt]
            margin_rows[tgt].append(_margin_metrics(
                pair_c["scores"][tgt]["OpRes_3RBM"],
                pair_f["scores"][tgt]["OpRes_3RBM"],
                qc,
                pair_f["scales"][tgt]["OpRes_3RBM"],
                mask_eval=me_f,
                mean_weights=mw_f,
            ))

            # 2. Fine-grid 250/250 split recalibration vs zero-shot for BR, ZZ, OpRes
            for m_nm in ("BR_CP", "ZZ_CP", "OpRes_3RBM"):
                qc_m = float(quantile(cal_c["scores"][tgt][m_nm], 0.10))
                sf = pair_f["scores"][tgt][m_nm]
                scf = pair_f["scales"][tgt][m_nm]
                n_f = len(sf)
                s_ev = scf.reshape(n_f, -1)[:, me_f] if me_f is not None else scf.reshape(n_f, -1)
                w_n = mw_f / np.maximum(mw_f.sum(), 1e-30)
                mean_scf = (s_ev * w_n[None, :]).sum(axis=1)
                rec = _recal_250_2fold(sf, scf, mask_eval=me_f, mean_weights=mw_f)
                brzz_rows[tgt][m_nm].append({
                    "zeroshot_cov": float((sf <= qc_m).mean()),
                    "zeroshot_act_w": float((2.0 * qc_m * mean_scf).mean()),
                    **rec,
                })

        # 3. RMS_w(Z_h) scan for homogeneity audit
        for sp_lbl, pkg, ms in (("id_c", id_c, mesh_c), ("fine_f", pair_f, mesh_f), ("ood_c", ood_c, mesh_c)):
            w_n = np.repeat(ms["nodal_area"][ms["free_nodes"]], 2)
            w_n = w_n / w_n.sum()
            w_t = ms["areas"] / ms["areas"].sum()
            w_pt = ms["nodal_area"] / ms["nodal_area"].sum()
            zf = pkg["Z_3"].reshape(len(pkg["Z_3"]), -1)[:, ms["free_dofs"]]
            rms_d = np.sqrt((zf * zf * w_n[None, :]).sum(axis=1))
            rms_vt = np.sqrt((pkg["zvm_nl_3"] ** 2 * w_t[None, :]).sum(axis=1))
            rms_vn = np.sqrt((pkg["zn_nl_3"] ** 2 * w_pt[None, :]).sum(axis=1))

            Wn_loc_u = Wn_loc_f if sp_lbl == "fine_f" else Wn_loc_c
            Wt_loc_u = Wt_loc_f if sp_lbl == "fine_f" else Wt_loc_c
            homog_records.append(_track_rms_min(
                rms_d, f"FEM_{kind}_disp", sp_lbl, seed, pkg["Z_3"],
                lambda arr, W=Wn_loc_u, m=ms: r4.apply_unstructured_scale(W, m["nodal_area"], arr[None], cfg, free_idx=m["free_nodes"])[0],
            ))
            homog_records.append(_track_rms_min(
                rms_vt, f"FEM_{kind}_elem", sp_lbl, seed, pkg["zvm_nl_3"],
                lambda arr, W=Wt_loc_u, m=ms: r4.apply_unstructured_scale(W, m["areas"], arr[None], cfg)[0],
            ))
            homog_records.append(_track_rms_min(
                rms_vn, f"FEM_{kind}_nodal", sp_lbl, seed, pkg["zn_nl_3"],
                lambda arr, W=Wn_loc_u, m=ms: r4.apply_unstructured_scale(W, m["nodal_area"], arr[None], cfg)[0],
            ))

        # 5. Unified single-pass P50 latency decomposition (20 cases/seed, coarse & fine)
        for t_lbl, d_raw, ms, B0_u, Wn_u, Wt_u in (
            ("coarse", d_id, mesh_c, B0_c, Wn_loc_c, Wt_loc_c),
            ("fine", d_pair, mesh_f, B0_f, Wn_loc_f, Wt_loc_f),
        ):
            if kind == "plate":
                tf_u = torch.from_numpy(r4.trunk_features(ms["pts"])).to(device)
                xc_u = torch.from_numpy(ms["pts"][:, 0].astype(np.float32)).to(device)
                fwd1 = lambda bi: mdl0(bi, tf_u, xc_u)[0].cpu().numpy().astype(np.float64)
                fwd5 = lambda bi: [m(bi, tf_u, xc_u).cpu().numpy() for m in models]
            else:
                tf_np, hm_np = r6c.cantilever_trunk_features(ms["pts"])
                tf_u = torch.from_numpy(tf_np).to(device)
                hm_u = torch.from_numpy(hm_np).to(device)
                fwd1 = lambda bi: mdl0(bi, tf_u, hm_u)[0].cpu().numpy().astype(np.float64)
                fwd5 = lambda bi: [m(bi, tf_u, hm_u).cpu().numpy() for m in models]

            _ = pred_fn(mdl0, d_raw["branch"][:1], ms)
            _, mu_w, lam_w = lame_fn_mesh(ms, d_raw["w"][0].astype(np.float64), float(d_raw["nu"][0]))
            K_w = r4.assemble_stiffness_csc(ms, mu_w, lam_w)
            lv_w = r5e.build_vector_sa_amg_3rbm(K_w, B0_u)
            _ = r5e.lift_vector_amg_v2_3rbm(lv_w, np.ones(ms["n_free_dofs"]), cycles=4, nu=2)
            if torch.cuda.is_available():
                torch.cuda.synchronize(device)

            t_nn1, t_nn5, t_fem, t_spmv, t_set, t_env, t_orac = [], [], [], [], [], [], []
            t_sol = {2: [], 3: [], 4: []}
            t_fix = {2: [], 3: [], 4: []}
            t_var = {2: [], 3: [], 4: []}

            for i in range(20):
                bi = torch.from_numpy(d_raw["branch"][i:i + 1]).to(device)
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                t0 = perf_counter_ns()
                with torch.inference_mode():
                    u_p = fwd1(bi)
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                tn1 = (perf_counter_ns() - t0) / 1e6
                t_nn1.append(tn1)

                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                t0 = perf_counter_ns()
                with torch.inference_mode():
                    _ = fwd5(bi)
                if torch.cuda.is_available():
                    torch.cuda.synchronize(device)
                tn5 = (perf_counter_ns() - t0) / 1e6
                t_nn5.append(tn5)

                w_i, nu_i = d_raw["w"][i].astype(np.float64), float(d_raw["nu"][i])
                tx_i, ty_i = d_raw["tx_c"][i].astype(np.float64), d_raw["ty_c"][i].astype(np.float64)
                t0 = perf_counter_ns()
                _, mu_t, lam_t = lame_fn_mesh(ms, w_i, nu_i)
                K_ff = r4.assemble_stiffness_csc(ms, mu_t, lam_t)
                F_g = rhs_fn_mesh(ms, tx_i, ty_i)
                r_f = (r4.assemble_full_k_matvec(ms, mu_t, lam_t, u_p) - F_g)[ms["free_dofs"]]
                tfem = (perf_counter_ns() - t0) / 1e6
                t_fem.append(tfem)

                u_free = u_p.reshape(-1)[ms["free_dofs"]]
                t0 = perf_counter_ns()
                F_g2 = rhs_fn_mesh(ms, tx_i, ty_i)[ms["free_dofs"]]
                _ = K_ff @ u_free - F_g2
                tspm = (perf_counter_ns() - t0) / 1e6
                t_spmv.append(tspm)

                t0 = perf_counter_ns()
                lv3 = r5e.build_vector_sa_amg_3rbm(K_ff, B0_u)
                tset = (perf_counter_ns() - t0) / 1e6
                t_set.append(tset)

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

                Z_tmp = np.zeros((ms["n_pts"], 2), dtype=np.float64)
                Z_tmp.reshape(-1)[ms["free_dofs"]] = z_f
                t0 = perf_counter_ns()
                sh, _ = r4.compute_element_stress_and_vm(ms, u_p, mu_t, lam_t, nu_i)
                zvm = r5e.compute_nl_diff_vm_tri(ms, sh, Z_tmp, mu_t, lam_t, nu_i)
                _ = r4.apply_unstructured_scale(Wn_u, ms["nodal_area"], Z_tmp[None], cfg, free_idx=ms["free_nodes"])
                _ = r4.apply_unstructured_scale(Wt_u, ms["areas"], zvm[None], cfg)
                tenv = (perf_counter_ns() - t0) / 1e6
                t_env.append(tenv)

                for cyc in (2, 3, 4):
                    t_var[cyc].append(tn1 + tfem + tset + sol_cyc[cyc] + tenv)
                    t_fix[cyc].append(tn1 + tspm + sol_cyc[cyc] + tenv)

            timing_rows[t_lbl].append({
                "single_deeponet_gpu_ms": float(np.median(t_nn1)),
                "ensemble_5_gpu_ms": float(np.median(t_nn5)),
                "fem_assembly_res_cpu_ms": float(np.median(t_fem)),
                "fixed_mat_spmv_res_cpu_ms": float(np.median(t_spmv)),
                "amg_setup_3rbm_cpu_ms": float(np.median(t_set)),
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
            })
        print(f"  [Rev10 FEM {kind}] seed={seed} ({len(margin_rows['disp'])}/5) done", flush=True)

    margin_sum = {t: _agg_list_of_dicts(margin_rows[t]) for t in margin_rows}
    brzz_sum = {t: {m: _agg_list_of_dicts(brzz_rows[t][m]) for m in brzz_rows[t]} for t in brzz_rows}
    timing_sum = {}
    for res in ("coarse", "fine"):
        ts = _agg_list_of_dicts(timing_rows[res])
        k_breaks = {}
        ens_m = ts["ensemble_5_gpu_ms"]["mean"]
        for cyc in (2, 3, 4):
            tvar = ts[f"varying_mat_total_v{cyc}_ms"]["mean"]
            tfix = ts[f"fixed_mat_amortized_v{cyc}_ms"]["mean"]
            k_breaks[f"k_break_v{cyc}"] = int(math.ceil((tvar - tfix) / max(ens_m - tfix, 1e-6))) if ens_m > tfix else -1
        ts["break_even_loads"] = k_breaks
        timing_sum[res] = ts

    return margin_sum, brzz_sum, homog_records, timing_sum


# ---------------------------------------------------------------------------
# Section 4: Missing Accepted-Set Coverage for Phys RMS_w(Z_h) in Table D.7
# ---------------------------------------------------------------------------

def run_cantilever_overlap_acc_cov(device, workers=6):
    print("[Rev10 4/5] Computing Table D.7 missing accepted-set coverages for phys_rms_z + FNR verification...", flush=True)
    mesh_c = r6c.build_cantilever_refined_mesh(h_corner=0.0265, h_outer=0.068, smooth_iters=18, verify=True)
    v2t_c = mesh_c["v2t_mat"].multiply(1.0 / np.maximum(np.asarray(mesh_c["v2t_mat"].sum(axis=1)).ravel(), 1e-30)[:, None]).tocsr()
    B0_c = r5e.build_rbm_nullspace(mesh_c["pts"][mesh_c["free_nodes"]])
    free_n = mesh_c["free_nodes"]
    free_dofs = mesh_c["free_dofs"]
    Wn_loc = r5e.build_local_h_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], np.sqrt(mesh_c["nodal_area"]), 1.5)
    Wt_loc = r5e.build_local_h_envelope_matrix(mesh_c["tri_cent"], mesh_c["areas"], np.sqrt(2.0 * mesh_c["areas"]), 1.5)
    w_dof = np.repeat(mesh_c["nodal_area"][free_n], 2)
    w_dof /= w_dof.sum()
    e_sens, y_right = r6c.make_cantilever_sensors()
    dc_sens = np.minimum(np.hypot(e_sens[:, 0], e_sens[:, 1] - 0.25), np.hypot(e_sens[:, 0], e_sens[:, 1] - 0.75))
    sens_cmask = dc_sens <= 0.25
    variants = (("soften_0.5x", 0.5), ("stiffen_2.0x", 2.0))
    rows = {vn: [] for vn, _ in variants}

    for seed in SEEDS:
        sroot = V6_CANT / f"seed_{seed}"
        with np.load(sroot / "data/cal.npz") as rc, np.load(sroot / "data/id.npz") as ri:
            d_cal = {k: rc[k] for k in rc.files}
            d_id = {k: ri[k] for k in ri.files}
        mdl = r9t3._load_frozen_cant(sroot / "member_0.pt", d_cal["branch"].shape[1], device)

        def _eval_sp(pool, d_dict, cfac):
            preds = r6c.predict_cantilever(mdl, d_dict["branch"], mesh_c, device).astype(np.float64)
            jobs = [(d_dict["w"][i].astype(np.float64), float(d_dict["nu"][i]),
                     d_dict["tx_c"][i].astype(np.float64), d_dict["ty_c"][i].astype(np.float64),
                     preds[i], cfac) for i in range(len(preds))]
            res = list(pool.map(r9t3._proc_one_case, jobs, chunksize=8))
            cols = list(zip(*res))
            u_tr = np.stack(cols[0]).astype(np.float64)
            Z_3 = np.stack(cols[1]).astype(np.float64)
            vm_ht = np.stack(cols[2]).astype(np.float64)
            zvt = np.stack(cols[3]).astype(np.float64)
            vm_trt = np.stack(cols[4]).astype(np.float64)
            vm_hn = np.stack(cols[5]).astype(np.float64)
            zvn = np.stack(cols[6]).astype(np.float64)
            vm_trn = np.stack(cols[7]).astype(np.float64)
            sc_d = r4.apply_unstructured_scale(Wn_loc, mesh_c["nodal_area"], Z_3, r9t3.CANT_CFG, free_idx=free_n)
            sc_vt = r4.apply_unstructured_scale(Wt_loc, mesh_c["areas"], zvt, r9t3.CANT_CFG)
            sc_vn = r4.apply_unstructured_scale(Wn_loc, mesh_c["nodal_area"], zvn, r9t3.CANT_CFG)
            score_d = (np.abs(preds - u_tr).reshape(len(preds), -1)[:, free_dofs] /
                       np.maximum(sc_d.reshape(len(preds), -1)[:, free_dofs], 1e-12)).max(axis=1)
            score_vt = (np.abs(vm_ht - vm_trt) / np.maximum(sc_vt, 1e-12)).max(axis=1)
            score_vn = (np.abs(vm_hn - vm_trn) / np.maximum(sc_vn, 1e-12)).max(axis=1)
            z3_f = Z_3.reshape(len(preds), -1)[:, free_dofs]
            rms_z = np.sqrt((z3_f * z3_f * w_dof[None, :]).sum(axis=1))
            return {"score_d": score_d, "score_vt": score_vt, "score_vn": score_vn, "rms_z": rms_z}

        rng = np.random.default_rng(np.random.SeedSequence([seed, 9909]))
        specs = [r6c.draw_cantilever_case(rng, r9t3.CANT_CFG["sigma_log_e_id"], r9t3.CANT_CFG["nu_id"], r9t3.CANT_CFG) for _ in range(500)]
        ws = np.stack([sp[0] for sp in specs])
        sigmas = np.array([sp[1] for sp in specs], dtype=np.float64)
        nus = np.array([sp[2] for sp in specs], dtype=np.float64)
        txcs = np.stack([sp[3] for sp in specs])
        tycs = np.stack([sp[4] for sp in specs])
        bf_base = r6c.cantilever_branch_batch(ws, nus, txcs, tycs, e_sens, y_right, r9t3.CANT_CFG)

        with ProcessPoolExecutor(max_workers=workers, initializer=r9t3._init_ov_worker, initargs=(mesh_c, v2t_c, B0_c, r9t3.CANT_CFG)) as pool:
            cal_m = _eval_sp(pool, d_cal, 1.0)
            id_m = _eval_sp(pool, d_id, 1.0)
            qd = float(quantile(cal_m["score_d"], 0.10))
            qvt = float(quantile(cal_m["score_vt"], 0.10))
            qvn = float(quantile(cal_m["score_vn"], 0.10))
            tau5 = float(quantile(cal_m["rms_z"], 0.05))
            keep_id = id_m["rms_z"] <= tau5

            for vname, cfac in variants:
                bf_pert = bf_base.copy()
                bf_pert[:, :len(e_sens)][:, sens_cmask] += math.log(cfac)
                d_pert = {"w": ws, "nu": nus, "sigma_log_e": sigmas, "tx_c": txcs, "ty_c": tycs, "branch": bf_pert}
                oo_m = _eval_sp(pool, d_pert, cfac)
                keep_oo = oo_m["rms_z"] <= tau5
                mix_d = np.concatenate((id_m["score_d"][keep_id], oo_m["score_d"][keep_oo]))
                mix_vt = np.concatenate((id_m["score_vt"][keep_id], oo_m["score_vt"][keep_oo]))
                mix_vn = np.concatenate((id_m["score_vn"][keep_id], oo_m["score_vn"][keep_oo]))
                rows[vname].append({
                    "id_reject_5pct": float((~keep_id).mean()),
                    "ood_reject_5pct": float((~keep_oo).mean()),
                    "ood_fnr_5pct": float(keep_oo.mean()),
                    "acc_cov_disp": float((mix_d <= qd).mean()),
                    "acc_cov_elem_vm": float((mix_vt <= qvt).mean()),
                    "acc_cov_nodal_vm": float((mix_vn <= qvn).mean()),
                })

    # Also compute exact 5% / 1% FNRs directly from sealed task3_cantilever_overlap_gate.json
    r9_t3 = json.loads((Path("results/phase3_revision_v9/task3_cantilever_overlap_gate.json")).read_text(encoding="utf-8"))
    fnr_summary = {}
    for vname, _ in variants:
        fnr_summary[vname] = {"phys_rms_z_acc": _agg_list_of_dicts(rows[vname]), "gate_fnr_pct": {}}
        for gname, gobj in r9_t3["summary"][vname]["gates"].items():
            fnr_summary[vname]["gate_fnr_pct"][gname] = {
                "fnr_1pct_mean": float(100.0 * (1.0 - gobj["0.01"]["ood_reject"]["mean"])),
                "fnr_5pct_mean": float(100.0 * (1.0 - gobj["0.05"]["ood_reject"]["mean"])),
                "tpr_1pct_mean": float(100.0 * gobj["0.01"]["ood_reject"]["mean"]),
                "tpr_5pct_mean": float(100.0 * gobj["0.05"]["ood_reject"]["mean"]),
            }
    return fnr_summary


def _check_homog_records(homog_records):
    eps_abs = 1e-10
    rho_rel = 0.10
    c_grid = [0.1, 0.25, 0.5, 2.0, 5.0, 10.0]

    by_family = {}
    for rec in homog_records:
        fam = rec["family"]
        if fam not in by_family or rec["min_rms"] < by_family[fam]["min_rms"]:
            by_family[fam] = rec

    out = {}
    for fam, rec in by_family.items():
        rms = rec["min_rms"]
        z0 = rec["worst_z"]
        s1 = np.asarray(rec["env_fn"](z0), dtype=np.float64)
        max_rel_linf = 0.0
        max_rel_pt = 0.0
        worst_c = None
        for c in c_grid:
            sc = np.asarray(rec["env_fn"](c * z0), dtype=np.float64)
            rel_linf = float(np.max(np.abs(sc - c * s1)) / max(np.max(np.abs(sc)), 1e-30))
            rel_pt = float(np.max(np.abs(sc - c * s1) / np.maximum(c * s1, 1e-30)))
            if rel_pt > max_rel_pt:
                max_rel_pt = rel_pt
                worst_c = c
            max_rel_linf = max(max_rel_linf, rel_linf)
        bound_c01 = float((eps_abs ** 2) / (2.0 * (rho_rel ** 2) * (0.1 ** 2) * (rms ** 2)))
        out[fam] = {
            "family": rec["family"],
            "split": rec["split"],
            "seed": rec["seed"],
            "idx": rec["idx"],
            "min_rms_w_zh": float(rms),
            "median_rms_w_zh": float(rec["median_rms"]),
            "analytical_bound_c01": bound_c01,
            "measured_max_rel_linf": max_rel_linf,
            "measured_max_rel_pointwise": max_rel_pt,
            "worst_c": worst_c,
        }
    return out


def analyze_homogeneity_dicts(per_fam_dicts):
    print("[Rev10 5/5] Auditing positive-homogeneity absolute floor worst case across all formal instances...", flush=True)
    merged = {}
    for d in per_fam_dicts:
        merged.update(d)
    overall_worst = min(merged.values(), key=lambda r: r["min_rms_w_zh"])
    return {
        "eps_abs": 1e-10,
        "rho_rel": 0.10,
        "c_range": [0.1, 10.0],
        "global_worst": overall_worst,
        "per_family_min": merged,
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cache_dir = OUT / "_stage_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = perf_counter()

    def _run_cached(name, fn):
        p = cache_dir / f"{name}.json"
        if p.is_file():
            print(f"[Rev10 cache hit] {p}", flush=True)
            return json.loads(p.read_text(encoding="utf-8"))
        res = fn()
        p.write_text(json.dumps(finite_json(res), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return res

    s1 = _run_cached("s1_structured", lambda: (
        lambda dm, hd: {"darcy_margins": dm, "homog": _check_homog_records(hd)}
    )(*run_darcy_margin_and_homog(device, workers=4)))
    s2 = _run_cached("s2_plate", lambda: (
        lambda pm, pb, hp, pt: {"margins": pm, "brzz": pb, "homog": _check_homog_records(hp), "timings": pt}
    )(*run_fem_all("plate", device, workers=6)))
    s3 = _run_cached("s3_cantilever", lambda: (
        lambda cm, cb, hc, ct: {"margins": cm, "brzz": cb, "homog": _check_homog_records(hc), "timings": ct}
    )(*run_fem_all("cantilever", device, workers=6)))
    overlap_acc = _run_cached("s4_overlap", lambda: run_cantilever_overlap_acc_cov(device, workers=6))
    homog_summary = analyze_homogeneity_dicts([s1["homog"], s2["homog"], s3["homog"]])

    out = {
        "seeds": list(SEEDS),
        "elapsed_s": perf_counter() - t0,
        "hardware": {"cpu": platform.processor(), "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU-only"},
        "part1_cross_grid_margins": {
            "darcy": s1["darcy_margins"],
            "plate": s2["margins"],
            "cantilever": s3["margins"],
        },
        "part2_fem_fine_recalibration": {
            "plate": s2["brzz"],
            "cantilever": s3["brzz"],
        },
        "part3_positive_homogeneity_audit": homog_summary,
        "part4_cantilever_overlap_gate_completion": overlap_acc,
        "part5_unified_fem_latency_p50": {
            "plate": s2["timings"],
            "cantilever": s3["timings"],
        },
    }
    out_path = OUT / "cmame_final_checks.json"
    out_path.write_text(json.dumps(finite_json(out), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\n[Rev10 Complete] {out['elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
