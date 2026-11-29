"""Revision v9 Task 3 (P1 Parameter-Overlapping Local-Constitutive Cantilever Shift Diagnostic):
Zero neural-network retraining; reads frozen 5-seed Cantilever checkpoints & ID/Cal caches from
results/phase3_revision_v6/cache/cantilever/seed_{s}/.

Generates 500 fresh test cases/seed on T_c (2,412 free DOFs) with IDENTICAL global ID scalar laws
(nu_P in [0.20, 0.34], sigma_logE in [0.25, 0.55], ID tractions) -> 100% parameter support overlap!
Applies localized clamp-corner constitutive perturbation (d_corner <= 0.25):
  - soften_0.5x: E(x, y) *= 0.50 in d_corner <= 0.25 (Delta log E = -ln 2)
  - stiffen_2.0x: E(x, y) *= 2.00 in d_corner <= 0.25 (Delta log E = +ln 2)
Updates both branch sensors e_sens and exact FEM stiffness K_h, solves exact perturbed reference U_h,
and evaluates on 500 ID + 500 Local-Constitutive Overlap (strict Cal-only gating, zero target fitting):
  1. Pure global input-parameter gate (nu_P, sigma_logE): expected AUROC ~ 0.50, TPR ~ beta;
  2. OpRes-CP endogenous Cal-only physics gates:
       - ||R_h||_2
       - RMS_w(Z_h)
       - Local clamp-corner RMS_corner(Z_{h,vM}^NL)
       - Global RMS_w(Z_{h,vM}^NL)
  3. Ungated OpRes-CP self-scaling coverage at locked ID Cal threshold (disp, elem vM, nodal vM*).

Outputs written to results/phase3_revision_v9/task3_cantilever_overlap_gate.json.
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
from scipy.sparse.linalg import spsolve
from sklearn.metrics import roc_auc_score
import torch

from darcy_phase0_eval import quantile
from phase3_common import finite_json
from phase3_summarize import SEEDS, stat
import rev4_task1_elasticity_fem as r4
import rev5_task2_elasticity_v5 as r5e
import rev6_task4_cantilever_fem as r6c


OUT = Path("results/phase3_revision_v9")
CANT_CACHE = r6c.CACHE
CANT_CFG = dict(r6c.CANT_CFG)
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


def _load_frozen_cant(ckpt_path, d_branch, device):
    assert ckpt_path.is_file(), f"Missing frozen Cantilever checkpoint: {ckpt_path}"
    ck = torch.load(ckpt_path, map_location=device, weights_only=True)
    mcfg = CANT_CFG["model"]
    mdl = r6c.CantileverDeepONet(d_branch, 7, mcfg["width_branch"], mcfg["width_trunk"], mcfg["latent_dim"]).to(device)
    mdl.load_state_dict(ck["model"])
    return mdl.eval()


_W_MESH = None
_W_V2T = None
_W_B0 = None
_W_CFG = None


def _init_ov_worker(mc, vc, bc, cfg):
    global _W_MESH, _W_V2T, _W_B0, _W_CFG
    _W_MESH, _W_V2T, _W_B0, _W_CFG = mc, vc, bc, cfg


def _proc_one_case(job):
    w, nu_p, tx_c, ty_c, u_hat, corner_factor = job
    mesh = _W_MESH
    v2t = _W_V2T
    B0 = _W_B0
    _, mu_tri, lam_tri = r6c.cantilever_lame_on_coords(mesh["tri_cent"], w, nu_p, _W_CFG)
    if abs(corner_factor - 1.0) > 1e-12:
        ct = mesh["tri_cent"]
        dc_tri = np.minimum(np.hypot(ct[:, 0], ct[:, 1] - 0.25), np.hypot(ct[:, 0], ct[:, 1] - 0.75))
        cmask = dc_tri <= 0.25
        mu_tri = np.where(cmask, mu_tri * corner_factor, mu_tri)
        lam_tri = np.where(cmask, lam_tri * corner_factor, lam_tri)

    K_ff = r4.assemble_stiffness_csc(mesh, mu_tri, lam_tri)
    F_glob = r6c.assemble_cantilever_rhs(mesh, tx_c, ty_c)
    r_f = (r4.assemble_full_k_matvec(mesh, mu_tri, lam_tri, u_hat) - F_glob)[mesh["free_dofs"]]

    # Exact perturbed FEM solution if needed (we compute u_true cleanly in float64)
    u_true = np.zeros((mesh["n_pts"], 2), dtype=np.float64)
    u_true.reshape(-1)[mesh["free_dofs"]] = spsolve(K_ff, F_glob[mesh["free_dofs"]])

    lv3 = r5e.build_vector_sa_amg_3rbm(K_ff, B0)
    z3_f = r5e.lift_vector_amg_v2_3rbm(lv3, r_f, cycles=2, nu=2)
    Z_3 = np.zeros((mesh["n_pts"], 2), dtype=np.float64)
    Z_3.reshape(-1)[mesh["free_dofs"]] = z3_f

    sig_hat_tri, vm_hat_tri = r4.compute_element_stress_and_vm(mesh, u_hat, mu_tri, lam_tri, nu_p)
    zvm_nl_3 = r5e.compute_nl_diff_vm_tri(mesh, sig_hat_tri, Z_3, mu_tri, lam_tri, nu_p)
    vm_hat_n, _, zn_nl_3 = r5e.compute_nodal_vm_proxies(v2t, mesh, sig_hat_tri, Z_3, mu_tri, lam_tri, nu_p)

    st_tr, vm_tr_t = r4.compute_element_stress_and_vm(mesh, u_true, mu_tri, lam_tri, nu_p)
    _, vm_tr_n = r5e.recover_nodal_stress_and_vm(v2t, st_tr, nu_p)

    r_l2 = float(np.linalg.norm(r_f))
    return (
        u_true.astype(np.float32),
        Z_3.astype(np.float32),
        vm_hat_tri.astype(np.float32),
        zvm_nl_3.astype(np.float32),
        vm_tr_t.astype(np.float32),
        vm_hat_n.astype(np.float32),
        zn_nl_3.astype(np.float32),
        vm_tr_n.astype(np.float32),
        r_l2,
    )


def _eval_scalar_gate(g_cal, g_id, g_oo, betas=(0.01, 0.05)):
    """Evaluate strictly Cal-only upper-tail gate across 500 ID + 500 OOD."""
    g_mix = np.concatenate((g_id, g_oo))
    is_oo = np.concatenate((np.zeros(len(g_id), dtype=bool), np.ones(len(g_oo), dtype=bool)))
    auroc = float(roc_auc_score(is_oo, g_mix))
    out = {"auroc": auroc}
    for beta in betas:
        tau = float(quantile(g_cal, beta))
        keep_id = g_id <= tau
        keep_oo = g_oo <= tau
        out[f"{beta:.2f}"] = {
            "tau": tau,
            "id_reject": float((~keep_id).mean()),
            "ood_reject": float((~keep_oo).mean()),
        }
    return out


def _eval_bonf_param_gate(nu_cal, sig_cal, nu_id, sig_id, nu_oo, sig_oo, betas=(0.01, 0.05)):
    """Two-sided Bonferroni Cal rank gate on (nu_P, sigma_logE)."""
    def _rank_score(arr, ref):
        # Upper and lower extremity empirical p-value score
        r_hi = np.mean(arr[:, None] <= ref[None, :], axis=1)
        r_lo = np.mean(arr[:, None] >= ref[None, :], axis=1)
        return 1.0 - 2.0 * np.minimum(r_hi, r_lo)

    s_id = np.maximum(_rank_score(nu_id, nu_cal), _rank_score(sig_id, sig_cal))
    s_oo = np.maximum(_rank_score(nu_oo, nu_cal), _rank_score(sig_oo, sig_cal))
    is_oo = np.concatenate((np.zeros(len(nu_id), dtype=bool), np.ones(len(nu_oo), dtype=bool)))
    auroc = float(roc_auc_score(is_oo, np.concatenate((s_id, s_oo))))
    out = {"auroc": auroc}
    for beta in betas:
        q4 = 0.25 * beta
        nu_lo, nu_hi = float(np.quantile(nu_cal, q4)), float(np.quantile(nu_cal, 1.0 - q4))
        sg_lo, sg_hi = float(np.quantile(sig_cal, q4)), float(np.quantile(sig_cal, 1.0 - q4))
        keep_id = (nu_id >= nu_lo) & (nu_id <= nu_hi) & (sig_id >= sg_lo) & (sig_id <= sg_hi)
        keep_oo = (nu_oo >= nu_lo) & (nu_oo <= nu_hi) & (sig_oo >= sg_lo) & (sig_oo <= sg_hi)
        out[f"{beta:.2f}"] = {
            "id_reject": float((~keep_id).mean()),
            "ood_reject": float((~keep_oo).mean()),
        }
    return out


def run_task3(workers=6):
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = perf_counter()

    mesh_c = r6c.build_cantilever_refined_mesh(h_corner=0.0265, h_outer=0.068, smooth_iters=18, verify=True)
    v2t_c = mesh_c["v2t_mat"].multiply(1.0 / np.maximum(np.asarray(mesh_c["v2t_mat"].sum(axis=1)).ravel(), 1e-30)[:, None]).tocsr()
    B0_c = r5e.build_rbm_nullspace(mesh_c["pts"][mesh_c["free_nodes"]])

    free_n = mesh_c["free_nodes"]
    free_dofs = mesh_c["free_dofs"]
    Wn_loc = r5e.build_local_h_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], np.sqrt(mesh_c["nodal_area"]), 1.5)
    Wt_loc = r5e.build_local_h_envelope_matrix(mesh_c["tri_cent"], mesh_c["areas"], np.sqrt(2.0 * mesh_c["areas"]), 1.5)

    w_dof = np.repeat(mesh_c["nodal_area"][free_n], 2)
    w_dof /= w_dof.sum()
    w_tri = mesh_c["areas"] / mesh_c["areas"].sum()
    d_ct = np.minimum(np.hypot(mesh_c["tri_cent"][:, 0], mesh_c["tri_cent"][:, 1] - 0.25),
                      np.hypot(mesh_c["tri_cent"][:, 0], mesh_c["tri_cent"][:, 1] - 0.75))
    c_tri_mask = d_ct <= 0.25
    w_tri_corner = mesh_c["areas"][c_tri_mask] / mesh_c["areas"][c_tri_mask].sum()

    e_sens, y_right = r6c.make_cantilever_sensors()
    dc_sens = np.minimum(np.hypot(e_sens[:, 0], e_sens[:, 1] - 0.25), np.hypot(e_sens[:, 0], e_sens[:, 1] - 0.75))
    sens_cmask = dc_sens <= 0.25
    print(f"[Rev9 Task 3] Corner triangles={int(c_tri_mask.sum())}/{mesh_c['n_tri']} | Corner branch sensors={int(sens_cmask.sum())}/{len(e_sens)}", flush=True)

    per_seed = {str(s): {} for s in SEEDS}
    variants = (("soften_0.5x", 0.5), ("stiffen_2.0x", 2.0))

    for seed in SEEDS:
        ts = perf_counter()
        sroot = CANT_CACHE / f"seed_{seed}"
        with np.load(sroot / "data/cal.npz") as rc, np.load(sroot / "data/id.npz") as ri:
            d_cal = {k: rc[k] for k in rc.files}
            d_id = {k: ri[k] for k in ri.files}
        mdl = _load_frozen_cant(sroot / "member_0.pt", d_cal["branch"].shape[1], device)

        def _eval_split_batch(pool, d_dict, corner_factor):
            preds = r6c.predict_cantilever(mdl, d_dict["branch"], mesh_c, device).astype(np.float64)
            jobs = [
                (d_dict["w"][i].astype(np.float64), float(d_dict["nu"][i]),
                 d_dict["tx_c"][i].astype(np.float64), d_dict["ty_c"][i].astype(np.float64),
                 preds[i], corner_factor)
                for i in range(len(preds))
            ]
            res = list(pool.map(_proc_one_case, jobs, chunksize=8))
            cols = list(zip(*res))
            u_tr = np.stack(cols[0]).astype(np.float64)
            Z_3 = np.stack(cols[1]).astype(np.float64)
            vm_ht = np.stack(cols[2]).astype(np.float64)
            zvt = np.stack(cols[3]).astype(np.float64)
            vm_trt = np.stack(cols[4]).astype(np.float64)
            vm_hn = np.stack(cols[5]).astype(np.float64)
            zvn = np.stack(cols[6]).astype(np.float64)
            vm_trn = np.stack(cols[7]).astype(np.float64)
            r_l2 = np.asarray(cols[8], dtype=np.float64)

            sc_d = r4.apply_unstructured_scale(Wn_loc, mesh_c["nodal_area"], Z_3, CANT_CFG, free_idx=free_n)
            sc_vt = r4.apply_unstructured_scale(Wt_loc, mesh_c["areas"], zvt, CANT_CFG)
            sc_vn = r4.apply_unstructured_scale(Wn_loc, mesh_c["nodal_area"], zvn, CANT_CFG)

            score_d = (np.abs(preds - u_tr).reshape(len(preds), -1)[:, free_dofs] /
                       np.maximum(sc_d.reshape(len(preds), -1)[:, free_dofs], 1e-12)).max(axis=1)
            score_vt = (np.abs(vm_ht - vm_trt) / np.maximum(sc_vt, 1e-12)).max(axis=1)
            score_vn = (np.abs(vm_hn - vm_trn) / np.maximum(sc_vn, 1e-12)).max(axis=1)

            z3_f = Z_3.reshape(len(preds), -1)[:, free_dofs]
            rms_z = np.sqrt((z3_f * z3_f * w_dof[None, :]).sum(axis=1))
            rms_zvt = np.sqrt((zvt * zvt * w_tri[None, :]).sum(axis=1))
            rms_zvt_corner = np.sqrt((zvt[:, c_tri_mask] ** 2 * w_tri_corner[None, :]).sum(axis=1))
            return {
                "score_d": score_d, "score_vt": score_vt, "score_vn": score_vn,
                "res_l2": r_l2, "rms_z": rms_z, "rms_zvt": rms_zvt, "rms_zvt_corner": rms_zvt_corner,
            }

        # Draw 500 fresh ID-parameter samples for local-constitutive perturbation
        rng = np.random.default_rng(np.random.SeedSequence([seed, 9909]))
        n_ov = 500
        specs = [r6c.draw_cantilever_case(rng, CANT_CFG["sigma_log_e_id"], CANT_CFG["nu_id"], CANT_CFG) for _ in range(n_ov)]
        ws = np.stack([sp[0] for sp in specs])
        sigmas = np.array([sp[1] for sp in specs], dtype=np.float64)
        nus = np.array([sp[2] for sp in specs], dtype=np.float64)
        txcs = np.stack([sp[3] for sp in specs])
        tycs = np.stack([sp[4] for sp in specs])
        bf_base = r6c.cantilever_branch_batch(ws, nus, txcs, tycs, e_sens, y_right, CANT_CFG)

        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_ov_worker,
            initargs=(mesh_c, v2t_c, B0_c, CANT_CFG),
        ) as pool:
            cal_m = _eval_split_batch(pool, d_cal, 1.0)
            id_m = _eval_split_batch(pool, d_id, 1.0)

            qd = float(quantile(cal_m["score_d"], 0.10))
            qvt = float(quantile(cal_m["score_vt"], 0.10))
            qvn = float(quantile(cal_m["score_vn"], 0.10))

            for vname, cfac in variants:
                bf_pert = bf_base.copy()
                bf_pert[:, :len(e_sens)][:, sens_cmask] += math.log(cfac)
                d_pert = {"w": ws, "nu": nus, "sigma_log_e": sigmas, "tx_c": txcs, "ty_c": tycs, "branch": bf_pert}
                oo_m = _eval_split_batch(pool, d_pert, cfac)

                # Pure input-parameter gate
                g_param = _eval_bonf_param_gate(
                    d_cal["nu"].astype(np.float64), d_cal["sigma_log_e"].astype(np.float64),
                    d_id["nu"].astype(np.float64), d_id["sigma_log_e"].astype(np.float64),
                    nus, sigmas, betas=(0.01, 0.05),
                )
                # Physics gates
                g_res = _eval_scalar_gate(cal_m["res_l2"], id_m["res_l2"], oo_m["res_l2"])
                g_rmsz = _eval_scalar_gate(cal_m["rms_z"], id_m["rms_z"], oo_m["rms_z"])
                g_zvt_c = _eval_scalar_gate(cal_m["rms_zvt_corner"], id_m["rms_zvt_corner"], oo_m["rms_zvt_corner"])
                g_zvt = _eval_scalar_gate(cal_m["rms_zvt"], id_m["rms_zvt"], oo_m["rms_zvt"])

                # Accepted coverage at beta=5% for strongest physics gate (R_h or Z_corner)
                for g_obj, key in ((g_res, "res_l2"), (g_zvt_c, "rms_zvt_corner")):
                    tau5 = g_obj["0.05"]["tau"]
                    keep_id = id_m[key] <= tau5
                    keep_oo = oo_m[key] <= tau5
                    mix_d = np.concatenate((id_m["score_d"][keep_id], oo_m["score_d"][keep_oo]))
                    mix_vt = np.concatenate((id_m["score_vt"][keep_id], oo_m["score_vt"][keep_oo]))
                    mix_vn = np.concatenate((id_m["score_vn"][keep_id], oo_m["score_vn"][keep_oo]))
                    g_obj["0.05"]["acc_cov_disp"] = float((mix_d <= qd).mean())
                    g_obj["0.05"]["acc_cov_elem_vm"] = float((mix_vt <= qvt).mean())
                    g_obj["0.05"]["acc_cov_nodal_vm"] = float((mix_vn <= qvn).mean())

                per_seed[str(seed)][vname] = {
                    "ungated_cov": {
                        "disp": float((oo_m["score_d"] <= qd).mean()),
                        "elem_vm": float((oo_m["score_vt"] <= qvt).mean()),
                        "nodal_vm": float((oo_m["score_vn"] <= qvn).mean()),
                    },
                    "gates": {
                        "input_param_only": g_param,
                        "phys_res_l2": g_res,
                        "phys_rms_z": g_rmsz,
                        "phys_corner_zvm_nl": g_zvt_c,
                        "phys_global_zvm_nl": g_zvt,
                    },
                }

        s_s = per_seed[str(seed)]["soften_0.5x"]
        st_s = per_seed[str(seed)]["stiffen_2.0x"]
        print(
            f"  [Rev9 Task 3 s={seed}] ({perf_counter()-ts:.1f}s) | "
            f"Soften0.5x: Param AUROC={s_s['gates']['input_param_only']['auroc']:.3f} vs "
            f"R_h AUROC={s_s['gates']['phys_res_l2']['auroc']:.3f} (TPR@5%={100*s_s['gates']['phys_res_l2']['0.05']['ood_reject']:.1f}%) "
            f"Z_corner={s_s['gates']['phys_corner_zvm_nl']['auroc']:.3f}, ungated vM={100*s_s['ungated_cov']['elem_vm']:.1f}% | "
            f"Stiffen2x: R_h AUROC={st_s['gates']['phys_res_l2']['auroc']:.3f}, ungated vM={100*st_s['ungated_cov']['elem_vm']:.1f}%",
            flush=True,
        )

    # Aggregate across 5 seeds
    summary = {}
    for vname, _ in variants:
        uc_keys = ("disp", "elem_vm", "nodal_vm")
        g_names = list(per_seed[str(SEEDS[0])][vname]["gates"].keys())
        g_sum = {}
        for gn in g_names:
            first_g = per_seed[str(SEEDS[0])][vname]["gates"][gn]
            g_sum[gn] = {"auroc": _seed_stats([per_seed[str(s)][vname]["gates"][gn]["auroc"] for s in SEEDS])}
            for bk in ("0.01", "0.05"):
                g_sum[gn][bk] = {
                    mk: _seed_stats([per_seed[str(s)][vname]["gates"][gn][bk][mk] for s in SEEDS])
                    for mk in first_g[bk]
                }
        summary[vname] = {
            "ungated_cov": {k: _seed_stats([per_seed[str(s)][vname]["ungated_cov"][k] for s in SEEDS]) for k in uc_keys},
            "gates": g_sum,
        }
        print(
            f"  [SUMMARY {vname:12s}] ungated disp/elem/nodal="
            f"{100*summary[vname]['ungated_cov']['disp']['mean']:.2f}% / "
            f"{100*summary[vname]['ungated_cov']['elem_vm']['mean']:.2f}% / "
            f"{100*summary[vname]['ungated_cov']['nodal_vm']['mean']:.2f}% | "
            f"Param AUROC={summary[vname]['gates']['input_param_only']['auroc']['mean']:.3f} | "
            f"R_h AUROC={summary[vname]['gates']['phys_res_l2']['auroc']['mean']:.3f} (TPR@5%={100*summary[vname]['gates']['phys_res_l2']['0.05']['ood_reject']['mean']:.1f}%) | "
            f"Z_corner AUROC={summary[vname]['gates']['phys_corner_zvm_nl']['auroc']['mean']:.3f} (TPR@5%={100*summary[vname]['gates']['phys_corner_zvm_nl']['0.05']['ood_reject']['mean']:.1f}%)",
            flush=True,
        )

    out = {
        "seeds": list(SEEDS),
        "elapsed_s": perf_counter() - t0,
        "corner_radius": 0.25,
        "n_corner_tris": int(c_tri_mask.sum()),
        "n_corner_sensors": int(sens_cmask.sum()),
        "summary": summary,
        "per_seed": per_seed,
    }
    path = OUT / "task3_cantilever_overlap_gate.json"
    path.write_text(json.dumps(finite_json(out), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Rev9 Task 3 Complete] -> {path}", flush=True)


if __name__ == "__main__":
    run_task3()
