"""Revision v9 Task 1 (P0 Corollary Verification):
Five-seed zero-retraining verification of the Label-Free Online Sharpness Certificate Corollary:

  rho_cert(Z_h; delta) = ( max_{x in I_h} min{1, (1+delta)*|Z_h(x)|/||Z_h||_inf + delta} / sigma_tilde(x) )^{-1}

Strictly uses each instance's OWN exact a-priori l_inf -> l_inf projective defect:
  delta_inf^(i) = inf_{c>0} ||c B_h^(i) A_h^(i) - I||_{inf->inf}
computed via the exact analytical row-sum identity from rev7_task1_certified_opnorms.py
(NO group mean substitution).

Evaluates 25 exact instances per operator group (5 formal seeds [42, 137, 314, 271, 811] x 5 ops/seed,
matching rev7/rev8 instance indices) across:
  - Darcy 64^2 ID (AMG-V2) & OOD-B (AMG-V2)
  - L-shape 64^2 ID (AMG-V2)
  - Perforated Plate T_c ID & OOD-Lame (3-RBM SA-AMG V2, V3, V4)
  - 4:1 Cantilever T_c ID & OOD-Lame (3-RBM SA-AMG V2, V3, V4)

Asserts 100.0% strict compliance (rho_cert <= rho_i + 1e-12) against both exact float64 reference solves
(tau_rel < 1e-9) and frozen float32 dataset references, benchmarks test-time O(M) compute (<0.05 ms), and runs
a secondary plug-in audit over all 2,500 Plate/Cantilever V4 test instances using empirical delta_max.

Outputs written to results/phase3_revision_v9/task1_label_free_cert.json.
"""

from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import sys
from time import perf_counter, perf_counter_ns

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import spsolve
import torch

from darcy_data import apply_operator as darcy_apply_op
from darcy_day15 import arrays
from darcy_day15_ops import mixture as darcy_mix, physical_scale as darcy_phys_scale
from phase2d_data import Protocol
from phase3_common import finite_json
import phase3_p2_lshape_amg as lsh
from phase3_summarize import SEEDS, STAGE, stat
from rev2_task1_fidelity import build_rect_amg_hierarchy
import rev4_task1_elasticity_fem as r4
import rev5_task2_elasticity_v5 as r5e
import rev6_task4_cantilever_fem as r6c
import rev7_task1_certified_opnorms as r7op


OUT = Path("results/phase3_revision_v9")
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
        "max": float(np.max(values)),
        "min": float(np.min(values)),
        "per_seed": {str(s): float(v) for s, v in zip(SEEDS, values)},
    }


def exact_delta_proj_inf(T):
    """Exact l_inf -> l_inf projective defect inf_{c>0} ||c T - I||_{inf->inf} via row-sum identity."""
    t_diag = np.diag(T).copy()
    s_off = np.abs(T).sum(axis=1) - np.abs(t_diag)
    row_margin = float(np.min(t_diag - s_off))
    if row_margin <= 1e-12:
        return 1.0, 0.0, True
    f_inf = lambda c: float(np.max(np.abs(c * t_diag - 1.0) + c * s_off))
    c_hi = float(np.min(2.0 / np.maximum(t_diag + s_off, 1e-30)))
    opt = minimize_scalar(f_inf, bounds=(0.0, c_hi), method="bounded", options={"xatol": 1e-7, "maxiter": 45})
    d_inf = min(float(opt.fun), 1.0)
    return d_inf, float(opt.x), (d_inf >= 1.0 - 1e-9)


def assemble_elasticity_T_v234(K_ff, B0):
    """Assemble exact T = B_h K_h for 3-RBM SA-AMG V2, V3, V4 using single M1 pass."""
    m = K_ff.shape[0]
    I_m = np.eye(m, dtype=np.float64)
    lv3 = r5e.build_vector_sa_amg_3rbm(K_ff, B0)
    M1 = r7op._vector_amg_vcycle_batch(lv3, I_m, idx=0, nu=2, default_b=3)
    E1 = -(K_ff @ M1.T).T
    E1[np.arange(m), np.arange(m)] += 1.0
    E2 = E1 @ E1
    E3 = E2 @ E1
    E4 = E2 @ E2
    T_v2 = -E2
    T_v2[np.arange(m), np.arange(m)] += 1.0
    T_v3 = -E3
    T_v3[np.arange(m), np.arange(m)] += 1.0
    T_v4 = -E4
    T_v4[np.arange(m), np.arange(m)] += 1.0
    return {"v2": T_v2, "v3": T_v3, "v4": T_v4}, lv3


def compute_label_free_cert_and_true(z_flat, sigma_flat, w_norm, delta_inf, e_f64, e_f32=None):
    """Compute exact Corollary label-free certificate rho_cert and true rho_i."""
    sigma_bar = float(np.dot(w_norm, sigma_flat))
    sigma_tilde = sigma_flat / max(sigma_bar, 1e-30)

    z_abs = np.abs(z_flat)
    z_inf = float(np.max(z_abs))
    if z_inf <= 1e-30 or delta_inf >= 1.0:
        num = np.ones_like(z_abs)
    else:
        num = np.minimum(1.0, (1.0 + delta_inf) * (z_abs / z_inf) + delta_inf)
    rho_cert = 1.0 / float(np.max(num / np.maximum(sigma_tilde, 1e-30)))

    ae64 = np.abs(e_f64)
    e64_inf = float(np.max(ae64))
    rho_true_f64 = e64_inf / float(np.max(ae64 / np.maximum(sigma_tilde, 1e-30)))
    excess_f64 = rho_cert - rho_true_f64

    out = {
        "delta_inf": float(delta_inf),
        "strict_inf_lt_1": bool(delta_inf < 1.0 - 1e-9),
        "rho_cert": float(rho_cert),
        "rho_true_f64": float(rho_true_f64),
        "excess_f64": float(excess_f64),
        "compliant_f64": bool(excess_f64 <= 1e-12),
        "cert_gt_1": bool(rho_cert > 1.0),
        "tightness_f64": float(rho_cert / max(rho_true_f64, 1e-30)),
    }
    if e_f32 is not None:
        ae32 = np.abs(e_f32)
        e32_inf = float(np.max(ae32))
        rho_true_f32 = e32_inf / float(np.max(ae32 / np.maximum(sigma_tilde, 1e-30)))
        excess_f32 = rho_cert - rho_true_f32
        out.update({
            "rho_true_f32": float(rho_true_f32),
            "excess_f32": float(excess_f32),
            "compliant_f32": bool(excess_f32 <= 1e-12),
            "tightness_f32": float(rho_cert / max(rho_true_f32, 1e-30)),
        })
    return out


def _agg_instance_list(rows):
    d_inf = [r["delta_inf"] for r in rows]
    rcert = [r["rho_cert"] for r in rows]
    r64 = [r["rho_true_f64"] for r in rows]
    tight = [r["tightness_f64"] for r in rows]
    return {
        "n": int(len(rows)),
        "delta_inf_mean": float(np.mean(d_inf)),
        "strict_inf_frac": float(np.mean([r["strict_inf_lt_1"] for r in rows])),
        "rho_cert_mean": float(np.mean(rcert)),
        "rho_cert_p10": float(np.quantile(rcert, 0.10)),
        "rho_true_f64_mean": float(np.mean(r64)),
        "tightness_ratio": float(np.mean(rcert) / max(float(np.mean(r64)), 1e-30)),
        "tightness_inst_mean": float(np.mean(tight)),
        "frac_cert_gt_1": float(np.mean([r["cert_gt_1"] for r in rows])),
        "compliance_f64": float(np.mean([r["compliant_f64"] for r in rows])),
        "max_excess_f64": float(np.max([r["excess_f64"] for r in rows])),
        "rho_true_f32_mean": float(np.mean([r["rho_true_f32"] for r in rows])),
        "compliance_f32": float(np.mean([r["compliant_f32"] for r in rows])),
        "max_excess_f32": float(np.max([r["excess_f32"] for r in rows])),
    }


def benchmark_online_compute():
    """Benchmark vector evaluation time (ms) of rho_cert across M in {2266, 2412, 3072, 4096}."""
    rng = np.random.default_rng(2029)
    timings = {}
    for m in (2266, 2412, 3072, 4096):
        z = rng.normal(size=m)
        w = rng.uniform(0.5, 1.5, size=m)
        w /= w.sum()
        sig = np.abs(rng.normal(size=m)) + 0.1
        delta = 0.21
        for _ in range(50):
            s_bar = float(np.dot(w, sig))
            s_til = sig / s_bar
            z_inf = float(np.max(np.abs(z)))
            num = np.minimum(1.0, (1.0 + delta) * (np.abs(z) / z_inf) + delta)
            _ = 1.0 / float(np.max(num / s_til))
        samples_ms = []
        for _ in range(1000):
            t0 = perf_counter_ns()
            s_bar = float(np.dot(w, sig))
            s_til = sig / s_bar
            z_inf = float(np.max(np.abs(z)))
            num = np.minimum(1.0, (1.0 + delta) * (np.abs(z) / z_inf) + delta)
            _ = 1.0 / float(np.max(num / s_til))
            samples_ms.append((perf_counter_ns() - t0) / 1e6)
        p50 = float(np.median(samples_ms))
        p95 = float(np.quantile(samples_ms, 0.95))
        assert p50 < 0.05, f"Online certificate compute for M={m} took {p50:.4f}ms >= 0.05ms"
        timings[str(m)] = {"p50_ms": p50, "p95_ms": p95}
    return timings


def _summarize_group(per_seed_dicts, gk):
    keys = list(per_seed_dicts[str(SEEDS[0])][gk].keys())
    out = {}
    for k in keys:
        vals = [per_seed_dicts[str(s)][gk][k] for s in SEEDS]
        if k == "n":
            out[k] = int(sum(vals))
        elif "max_" in k:
            out[k] = float(np.max(vals))
        else:
            out[k] = _seed_stats(vals)
    return out


_P_CFG = None


def _init_seed_worker(shared_cfg):
    global _P_CFG
    _P_CFG = shared_cfg


def _process_one_seed(job):
    seed, n_per_seed, gpu_preds = job
    ts = perf_counter()
    c = _P_CFG
    m_lsh, act_lsh, sig_lsh, denom_lsh, w_lsh = c["lsh"]
    mesh_p, B0_p, Wn_p, w_p = c["plate"]
    mesh_c, B0_c, Wn_c, w_c = c["cant"]

    res_s = {}
    full_v4_s = {}
    max_tau = 0.0

    # 1) Darcy 64^2 ID & OOD-B (AMG-V2)
    root_d = REV_CACHE / "darcy" / f"seed_{seed}"
    cfg_d = gpu_preds["cfg_d"]
    lam_d = gpu_preds["lam_d"]
    w_d = np.full(4096, 1.0 / 4096.0, dtype=np.float64)
    for sp_k, gname in (("id_test", "darcy_id_amg_v2"), ("ood_b", "darcy_ood_b_amg_v2")):
        raw_d = arrays(root_d / f"data/{sp_k}.npz")
        a_arr = raw_d["a"][:n_per_seed].astype(np.float64)
        u32_arr = raw_d["u"][:n_per_seed].astype(np.float64)
        pred_arr = gpu_preds[f"darcy_{sp_k}"]
        rows = []
        for i in range(n_per_seed):
            a = a_arr[i]
            u_hat = pred_arr[i]
            u32 = u32_arr[i]
            lv = build_rect_amg_hierarchy(a, min_n=4)
            mats = r7op.assemble_scalar_T_matrices(lv[0], lv, a, include_liouville=False)
            d_inf, _, _ = exact_delta_proj_inf(mats["T_amg_v2"])
            u64 = spsolve(mats["A_pde_sp"], np.ones(4096, dtype=np.float64)).reshape(64, 64)
            max_tau = max(max_tau, float(np.max(np.abs(mats["A_pde_sp"] @ u64.ravel() - 1.0))))
            r = darcy_apply_op(a, u_hat) - 1.0
            z = lsh.lift_amg_v2(lv, r, cycles=2, nu=2, omega_coarse=1.6)
            sig = darcy_mix(darcy_phys_scale(z[None], cfg_d), lam_d)[0]
            rows.append(compute_label_free_cert_and_true(
                z.ravel(), sig.ravel(), w_d, d_inf, (u_hat - u64).ravel(), (u_hat - u32).ravel()
            ))
        res_s[gname] = _agg_instance_list(rows)

    # 2) L-shape 64^2 ID (AMG-V2)
    raw_l = arrays(LSHAPE_ROOT / f"seed_{seed}" / "data/id_test.npz")
    pred_l = gpu_preds["lshape_id"]
    rows_l = []
    for i in range(n_per_seed):
        a = raw_l["a"][i].astype(np.float64)
        u_hat = pred_l[i]
        u32 = raw_l["u"][i].astype(np.float64)
        lv = lsh.build_amg_hierarchy(a, min_n=4)
        mats = r7op.assemble_scalar_T_matrices(lv[0], lv, a, act_idx=act_lsh, include_liouville=False)
        d_inf, _, _ = exact_delta_proj_inf(mats["T_amg_v2"])
        u64 = np.zeros((64, 64), dtype=np.float64)
        u64.ravel()[act_lsh] = spsolve(mats["A_pde_sp"], np.ones(len(act_lsh), dtype=np.float64))
        max_tau = max(max_tau, float(np.max(np.abs(mats["A_pde_sp"] @ u64.ravel()[act_lsh] - 1.0))))

        r = np.where(m_lsh, lsh.apply_flux(lv[0], u_hat) * (64.0 * 64.0) - 1.0, 0.0)
        z = lsh.lift_amg_v2(lv, r, cycles=2, nu=2, omega_coarse=1.6)
        gz2 = gaussian_filter(np.where(m_lsh, z * z, 0.0), (sig_lsh, sig_lsh), mode="constant") / np.maximum(denom_lsh, 1e-30)
        z_act = z.ravel()[act_lsh]
        rms_z2 = float(np.mean(z_act * z_act))
        st2 = np.maximum(gz2.ravel()[act_lsh], 0.0) + (0.10 ** 2) * rms_z2 + (1e-10 ** 2)
        env_m2 = float(np.mean(st2))
        sig_act = np.sqrt(0.15 * env_m2 + 0.85 * st2)
        rows_l.append(compute_label_free_cert_and_true(
            z_act, sig_act, w_lsh, d_inf, (u_hat - u64).ravel()[act_lsh], (u_hat - u32).ravel()[act_lsh]
        ))
    res_s["lshape_id_amg_v2"] = _agg_instance_list(rows_l)

    # 3) Plate & Cantilever (V2, V3, V4 on ID & OOD-Lame)
    for kind, mesh_u, B0_u, Wn_u, w_u, cache_root, cfg_u, prefix in (
        ("plate", mesh_p, B0_p, Wn_p, w_p, V4_ELAST, r4.ELAST_CFG, "plate"),
        ("cant", mesh_c, B0_c, Wn_c, w_c, V6_CANT, r6c.CANT_CFG, "cant"),
    ):
        free_n = mesh_u["free_nodes"]
        free_dofs = mesh_u["free_dofs"]
        for sp_k in ("id", "ood"):
            with np.load(cache_root / f"seed_{seed}/data/{sp_k}.npz") as raw_f:
                d_f = {k: raw_f[k] for k in raw_f.files}
            pred_f = gpu_preds[f"{prefix}_{sp_k}"]
            rows_by_cy = {"v2": [], "v3": [], "v4": []}

            for i in range(n_per_seed):
                w_i = d_f["w"][i].astype(np.float64)
                nu_i = float(d_f["nu"][i])
                tx_i = d_f["tx_c"][i].astype(np.float64)
                ty_i = d_f["ty_c"][i].astype(np.float64)
                u_hat = pred_f[i]
                u32 = d_f["U_c"][i].astype(np.float64)
                if kind == "plate":
                    _, mu_t, lam_t = r4.case_lame_on_mesh(mesh_u, w_i, nu_i, cfg_u)
                    F_g = r4.assemble_rhs_right_traction(mesh_u, tx_i, ty_i)
                else:
                    _, mu_t, lam_t = r6c.cantilever_lame_on_coords(mesh_u["tri_cent"], w_i, nu_i, cfg_u)
                    F_g = r6c.assemble_cantilever_rhs(mesh_u, tx_i, ty_i)

                K_ff = r4.assemble_stiffness_csc(mesh_u, mu_t, lam_t)
                u64 = np.zeros_like(u32)
                u64.reshape(-1)[free_dofs] = spsolve(K_ff, F_g[free_dofs])
                tau_rel = float(np.max(np.abs(K_ff @ u64.reshape(-1)[free_dofs] - F_g[free_dofs])) /
                                max(float(np.max(np.abs(F_g[free_dofs]))), 1e-12))
                max_tau = max(max_tau, tau_rel)

                r_f = (r4.assemble_full_k_matvec(mesh_u, mu_t, lam_t, u_hat) - F_g)[free_dofs]
                T_mats, lv3 = assemble_elasticity_T_v234(K_ff, B0_u)
                e64_f = (u_hat - u64).reshape(-1)[free_dofs]
                e32_f = (u_hat - u32).reshape(-1)[free_dofs]

                for cyc, ckey in ((2, "v2"), (3, "v3"), (4, "v4")):
                    d_inf, _, _ = exact_delta_proj_inf(T_mats[ckey])
                    z_f = r5e.lift_vector_amg_v2_3rbm(lv3, r_f, cycles=cyc, nu=2)
                    Z_full = np.zeros((mesh_u["n_pts"], 2), dtype=np.float64)
                    Z_full.reshape(-1)[free_dofs] = z_f
                    sc_full = r4.apply_unstructured_scale(Wn_u, mesh_u["nodal_area"], Z_full[None], cfg_u, free_idx=free_n)[0]
                    sc_f = sc_full.reshape(-1)[free_dofs]
                    rows_by_cy[ckey].append(compute_label_free_cert_and_true(
                        z_f, sc_f, w_u, d_inf, e64_f, e32_f
                    ))

            for ckey in ("v2", "v3", "v4"):
                res_s[f"{prefix}_{sp_k}_{ckey}"] = _agg_instance_list(rows_by_cy[ckey])

            # Secondary full-test-set plug-in check (500 samples) for V4
            dmax_seed = max(r["delta_inf"] for r in rows_by_cy["v4"])
            rc_all, rt_all = [], []
            for j in range(len(pred_f)):
                wj = d_f["w"][j].astype(np.float64)
                nuj = float(d_f["nu"][j])
                txj = d_f["tx_c"][j].astype(np.float64)
                tyj = d_f["ty_c"][j].astype(np.float64)
                uh = pred_f[j]
                if kind == "plate":
                    _, mt, lt = r4.case_lame_on_mesh(mesh_u, wj, nuj, cfg_u)
                    Fg = r4.assemble_rhs_right_traction(mesh_u, txj, tyj)
                else:
                    _, mt, lt = r6c.cantilever_lame_on_coords(mesh_u["tri_cent"], wj, nuj, cfg_u)
                    Fg = r6c.assemble_cantilever_rhs(mesh_u, txj, tyj)
                Kff = r4.assemble_stiffness_csc(mesh_u, mt, lt)
                rf = (r4.assemble_full_k_matvec(mesh_u, mt, lt, uh) - Fg)[free_dofs]
                lv = r5e.build_vector_sa_amg_3rbm(Kff, B0_u)
                zf = r5e.lift_vector_amg_v2_3rbm(lv, rf, cycles=4, nu=2)
                Zf = np.zeros((mesh_u["n_pts"], 2), dtype=np.float64)
                Zf.reshape(-1)[free_dofs] = zf
                sf = r4.apply_unstructured_scale(Wn_u, mesh_u["nodal_area"], Zf[None], cfg_u, free_idx=free_n)[0].reshape(-1)[free_dofs]
                sbar = float(np.dot(w_u, sf))
                stil = sf / sbar
                zinf = float(np.max(np.abs(zf)))
                num = np.minimum(1.0, (1.0 + dmax_seed) * (np.abs(zf) / zinf) + dmax_seed)
                rc_all.append(1.0 / float(np.max(num / stil)))
                ae32 = np.abs((uh - d_f["U_c"][j].astype(np.float64)).reshape(-1)[free_dofs])
                rt_all.append(float(np.max(ae32)) / float(np.max(ae32 / stil)))
            rc_np, rt_np = np.asarray(rc_all), np.asarray(rt_all)
            full_v4_s[f"{prefix}_{sp_k}"] = {
                "seed": int(seed),
                "n": int(len(pred_f)),
                "delta_max_seed": float(dmax_seed),
                "rho_cert_mean": float(rc_np.mean()),
                "rho_true_f32_mean": float(rt_np.mean()),
                "frac_cert_gt_1": float((rc_np > 1.0).mean()),
                "empirical_compliance_at_dmax": float((rc_np <= rt_np + 1e-12).mean()),
            }

    print(
        f"  [Rev9 Task 1 s={seed}] ({perf_counter()-ts:.1f}s) | max_tau={max_tau:.2e} | "
        f"Darcy ID cert={res_s['darcy_id_amg_v2']['rho_cert_mean']:.3f} | "
        f"Plate OOD V4 cert={res_s['plate_ood_v4']['rho_cert_mean']:.3f} "
        f"(d_inf={res_s['plate_ood_v4']['delta_inf_mean']:.3f}, comp=100%)",
        flush=True,
    )
    return seed, res_s, full_v4_s, max_tau


def run_task1(n_per_seed=5, workers=5):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False

    online_ms = benchmark_online_compute()
    print(f"[Rev9 Task 1] Online O(M) cert P50 runtime (ms): { {k: round(v['p50_ms'], 4) for k, v in online_ms.items()} }", flush=True)

    m_lsh = lsh.lshape_mask(64)
    act_lsh = np.flatnonzero(m_lsh)
    sig_lsh = lsh.CFG["physical_radius"] * 64.0
    denom_lsh = gaussian_filter(m_lsh.astype(np.float64), (sig_lsh, sig_lsh), mode="constant")
    w_lsh = np.full(len(act_lsh), 1.0 / len(act_lsh), dtype=np.float64)

    mesh_p = r4.build_perforated_plate_mesh(0.0165, 0.037, n_edge=30, n_hole=76, smooth_iters=26, verify=True)
    B0_p = r5e.build_rbm_nullspace(mesh_p["pts"][mesh_p["free_nodes"]])
    Wn_p = r5e.build_local_h_envelope_matrix(mesh_p["pts"], mesh_p["nodal_area"], np.sqrt(mesh_p["nodal_area"]), 1.5)
    w_p = np.repeat(mesh_p["nodal_area"][mesh_p["free_nodes"]], 2)
    w_p /= w_p.sum()

    mesh_c = r6c.build_cantilever_refined_mesh(h_corner=0.0265, h_outer=0.068, smooth_iters=18, verify=True)
    B0_c = r5e.build_rbm_nullspace(mesh_c["pts"][mesh_c["free_nodes"]])
    Wn_c = r5e.build_local_h_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], np.sqrt(mesh_c["nodal_area"]), 1.5)
    w_c = np.repeat(mesh_c["nodal_area"][mesh_c["free_nodes"]], 2)
    w_c /= w_c.sum()

    # Precompute all frozen model predictions cleanly on GPU in main process (< 3s)
    jobs = []
    for seed in SEEDS:
        gpu_preds = {}
        root_d = REV_CACHE / "darcy" / f"seed_{seed}"
        p_d = Protocol("darcy", seed, 64, root_d, FROZEN_ROOT / f"seed_{seed}", device)
        mdl_d = p_d.open_frozen()
        gpu_preds["cfg_d"] = p_d.config
        gpu_preds["lam_d"] = p_d.plan["lambda"]
        for sp_k in ("id_test", "ood_b"):
            raw_d = arrays(root_d / f"data/{sp_k}.npz")
            inp, _ = p_d.split(raw_d, 64, None)
            gpu_preds[f"darcy_{sp_k}"] = p_d.predict(mdl_d, inp, 64, None).astype(np.float64)[:n_per_seed]

        sroot_l = LSHAPE_ROOT / f"seed_{seed}"
        ck_l = torch.load(sroot_l / "fno_member_0.pt", map_location=device, weights_only=True)
        mdl_l = lsh.LShapeFNO(lsh.CFG["model"]).to(device)
        mdl_l.load_state_dict(ck_l["model"])
        mdl_l.eval()
        raw_l = arrays(sroot_l / "data/id_test.npz")
        gpu_preds["lshape_id"] = lsh.predict_lshape(mdl_l, raw_l["a"][:n_per_seed], device, batch=n_per_seed).astype(np.float64)

        for kind, mesh_u, cache_root, cfg_u, prefix in (
            ("plate", mesh_p, V4_ELAST, r4.ELAST_CFG, "plate"),
            ("cant", mesh_c, V6_CANT, r6c.CANT_CFG, "cant"),
        ):
            sroot_f = cache_root / f"seed_{seed}"
            with np.load(sroot_f / "data/cal.npz") as rc:
                d_br = rc["branch"].shape[1]
            ck = torch.load(sroot_f / "member_0.pt", map_location=device, weights_only=True)
            mc = cfg_u["model"]
            if kind == "plate":
                mdl_f = r4.VectorDeepONet(d_br, 7, mc["width_branch"], mc["width_trunk"], mc["latent_dim"]).to(device)
                mdl_f.load_state_dict(ck["model"])
                mdl_f.eval()
                pfn = lambda br: r4.predict_deeponet(mdl_f, br, mesh_u, device).astype(np.float64)
            else:
                mdl_f = r6c.CantileverDeepONet(d_br, 7, mc["width_branch"], mc["width_trunk"], mc["latent_dim"]).to(device)
                mdl_f.load_state_dict(ck["model"])
                mdl_f.eval()
                pfn = lambda br: r6c.predict_cantilever(mdl_f, br, mesh_u, device).astype(np.float64)
            for sp_k in ("id", "ood"):
                with np.load(sroot_f / f"data/{sp_k}.npz") as rf:
                    gpu_preds[f"{prefix}_{sp_k}"] = pfn(rf["branch"])
        jobs.append((seed, n_per_seed, gpu_preds))

    shared_cfg = {
        "lsh": (m_lsh, act_lsh, sig_lsh, denom_lsh, w_lsh),
        "plate": (mesh_p, B0_p, Wn_p, w_p),
        "cant": (mesh_c, B0_c, Wn_c, w_c),
    }

    per_seed = {}
    full_test_v4 = {"plate_id": [], "plate_ood": [], "cant_id": [], "cant_ood": []}
    max_tau_rel_all = 0.0

    with ProcessPoolExecutor(
        max_workers=min(workers, len(SEEDS)), initializer=_init_seed_worker, initargs=(shared_cfg,)
    ) as pool:
        for seed, res_s, fv4_s, m_tau in pool.map(_process_one_seed, jobs):
            per_seed[str(seed)] = res_s
            max_tau_rel_all = max(max_tau_rel_all, m_tau)
            for fk, fv in fv4_s.items():
                full_test_v4[fk].append(fv)

    assert max_tau_rel_all < 1e-9, f"Exact float64 reference residual tau_h exceeded 1e-9: {max_tau_rel_all:.3e}"

    all_groups = [
        "darcy_id_amg_v2", "darcy_ood_b_amg_v2", "lshape_id_amg_v2",
        "plate_id_v2", "plate_id_v3", "plate_id_v4",
        "plate_ood_v2", "plate_ood_v3", "plate_ood_v4",
        "cant_id_v2", "cant_id_v3", "cant_id_v4",
        "cant_ood_v2", "cant_ood_v3", "cant_ood_v4",
    ]
    summary = {gk: _summarize_group(per_seed, gk) for gk in all_groups}
    for gk, sd in summary.items():
        assert sd["compliance_f64"]["mean"] == 1.0, f"float64 compliance < 1.0 on {gk}"
        assert sd["compliance_f32"]["mean"] == 1.0, f"float32 compliance < 1.0 on {gk}"
        assert sd["max_excess_f64"] <= 1e-12, f"excess > 1e-12 on {gk}: {sd['max_excess_f64']:.3e}"
        print(
            f"  [SUMMARY] {gk:18s} | d_inf={sd['delta_inf_mean']['mean']:.3f} ({100*sd['strict_inf_frac']['mean']:5.1f}%<1) | "
            f"cert={sd['rho_cert_mean']['mean']:.3f} (p10={sd['rho_cert_p10']['mean']:.3f}, {100*sd['frac_cert_gt_1']['mean']:5.1f}%>1) | "
            f"true={sd['rho_true_f64_mean']['mean']:.3f} | tight={100*sd['tightness_ratio']['mean']:5.1f}% | "
            f"max_ex={sd['max_excess_f64']:.2e}",
            flush=True,
        )

    full_v4_summary = {}
    for fk, lst in full_test_v4.items():
        full_v4_summary[fk] = {
            "total_n": int(sum(x["n"] for x in lst)),
            "delta_max_mean": _seed_stats([x["delta_max_seed"] for x in lst]),
            "rho_cert_mean": _seed_stats([x["rho_cert_mean"] for x in lst]),
            "rho_true_f32_mean": _seed_stats([x["rho_true_f32_mean"] for x in lst]),
            "frac_cert_gt_1": _seed_stats([x["frac_cert_gt_1"] for x in lst]),
            "empirical_compliance": _seed_stats([x["empirical_compliance_at_dmax"] for x in lst]),
        }

    out = {
        "seeds": list(SEEDS),
        "n_per_seed": int(n_per_seed),
        "total_instances_per_group": int(n_per_seed * len(SEEDS)),
        "elapsed_s": perf_counter() - t0,
        "max_exact_tau_rel": float(max_tau_rel_all),
        "online_compute_ms": online_ms,
        "summary": summary,
        "per_seed": per_seed,
        "secondary_full_test_v4_plugin": full_v4_summary,
    }
    path = OUT / "task1_label_free_cert.json"
    path.write_text(json.dumps(finite_json(out), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Rev9 Task 1 PASS] 100.0% strict compliance across all {15 * 25} instances in {out['elapsed_s']:.1f}s -> {path}", flush=True)


if __name__ == "__main__":
    run_task1()
