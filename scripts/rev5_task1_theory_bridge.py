"""Revision v5 Task 1 (P0 Theory Bridge):
Numerical Verification of Proposition 3 (Projective Operator-to-Sharpness Bridge)
across all 5 PDE families / 8 benchmark splits (5 formal seeds [42, 137, 314, 271, 811]),
comparison of projective operator defect delta_proj vs. delta_inv on linear elliptic operators,
and extraction of real seed-42 frozen slice data for Figure 1 & Graphical Abstract.

Strictly zero retraining & read-only against sealed phase2_kaggle_private/ and v4 checkpoints.
Outputs written to:
  - results/phase3_revision_v5/task1_theory_bridge.json
  - results/phase3_revision_v5/mechanism_strip_s42.npz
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
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import spsolve
import torch

from allen_cahn_phase2_probe import reconstruct as ac_reconstruct, scale as ac_scale
import burgers_phase1_ops as burg_ops
from darcy_data import apply_operator as darcy_apply_op
from darcy_day15 import arrays
from darcy_day15_ops import lift as darcy_lift, mixture as darcy_mix, physical_scale as darcy_phys_scale
from darcy_phase0_eval import quantile
from phase2d import batches, take
from phase2d_data import Protocol
from phase3_common import finite_json, mix as p3_mix
import phase3_p2_lshape_amg as lsh
from phase3_summarize import SEEDS, STAGE, stat
from rev2_task1_fidelity import build_rect_amg_hierarchy
from rev3_task1_opnorm_gamma import _power_iter_energy_defect, _power_iter_l2_defect
import rev4_task1_elasticity_fem as r4
import rev5_task2_elasticity_v5 as r5e


OUT = Path("results/phase3_revision_v5")
REV_CACHE = Path("results/phase3_revision/cache")
LSHAPE_ROOT = Path("results/phase3_p2/lshape_darcy")
V4_ELAST = Path("results/phase3_revision_v4/cache/elasticity")
FROZEN_ROOT = STAGE / "phase2d_frozen"


def _seed_stats(values):
    _, avg, sd, lo, hi = stat(values)
    return {
        "mean": float(avg),
        "sd": float(sd),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "per_seed": {str(s): float(v) for s, v in zip(SEEDS, values)},
    }


def _reflect_2d_colsum_bounds(n, sigma):
    """Exact column-sum constants (c_W, C_W) for 2D reflecting gaussian_filter on uniform weights."""
    I_n = np.eye(n, dtype=np.float64)
    K1 = gaussian_filter1d(I_n, sigma=sigma, axis=0, mode="reflect")
    # K_{2D} = K1 kron K1 => column sums are outer product of 1D column sums
    cs1 = K1.sum(axis=0)
    return float(cs1.min() ** 2), float(cs1.max() ** 2)


def _lshape_colsum_bounds(n, sigma, mask):
    """Exact column-sum constants (c_W, C_W) for mask-normalized L-shape Gaussian smoothing."""
    m_f = mask.astype(np.float64)
    denom = gaussian_filter(m_f, (sigma, sigma), mode="constant")
    inv_d = np.where(mask, 1.0 / np.maximum(denom, 1e-30), 0.0)
    # Since K is symmetric: col_sum(y) = sum_x (K(x,y) / d(x)) = (K * inv_d)(y)
    col_sums = gaussian_filter(inv_d, (sigma, sigma), mode="constant")[mask]
    return float(col_sums.min()), float(col_sums.max())


def verify_prop3_batch(z_batch, e_batch, g_e2_batch, g_z2_batch, weights, c_w, C_w, rho_rel=0.10, lam=0.85):
    """Verify Proposition 3 inequality across a batch of fields (with eps_abs=0 and deployed consistency).

    Inputs have shape (N, M):
      z_batch: lifted signed proxy Z_h
      e_batch: true signed error e_h
      g_e2_batch: G_{l,h}(e_h^2)
      g_z2_batch: G_{l,h}(Z_h^2)
      weights: normalized probability weights w_x on I_h (sum = 1)
    """
    n, m = e_batch.shape
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.maximum(w.sum(), 1e-30)

    # Exact weighted scale with eps_abs = 0
    rms_z = np.sqrt(np.maximum((z_batch * z_batch * w[None, :]).sum(axis=1, keepdims=True), 0.0))
    sig_tilde2 = np.maximum(g_z2_batch, 0.0) + (rho_rel ** 2) * (rms_z ** 2)
    env_rms2 = (sig_tilde2 * w[None, :]).sum(axis=1, keepdims=True)
    sigma = np.sqrt(np.maximum((1.0 - lam) * env_rms2 + lam * sig_tilde2, 1e-30))
    sigma_bar = (sigma * w[None, :]).sum(axis=1)
    prof = sigma / np.maximum(sigma_bar[:, None], 1e-30)

    ae = np.abs(e_batch)
    linf_e = ae.max(axis=1)
    rms_e = np.sqrt(np.maximum((e_batch * e_batch * w[None, :]).sum(axis=1), 1e-30))
    kappa_e = linf_e / rms_e
    max_ratio = (ae / np.maximum(prof, 1e-30)).max(axis=1)
    rho_meas = np.where(max_ratio > 1e-30, linf_e / max_ratio, 0.0)

    # Search c^* > 0 and tau^* in grid maximizing Prop 3 lower bound
    taus = np.linspace(0.05, 0.95, 19)
    eta2_list, eta_inf_list, gamma_list, lb_list = [], [], [], []
    den_pre = math.sqrt(C_w + rho_rel ** 2)
    sc_num = math.sqrt((1.0 - lam) * c_w + rho_rel ** 2)
    sqrt_lam = math.sqrt(lam)

    z2_w = np.maximum((z_batch * z_batch * w[None, :]).sum(axis=1), 1e-30)
    ze_w = (z_batch * e_batch * w[None, :]).sum(axis=1)
    g_ae = np.sqrt(np.maximum(g_e2_batch, 0.0))

    for i in range(n):
        zi = z_batch[i]
        ei = e_batch[i]
        aei = ae[i]
        nz = z2_w[i]
        c_ls = max(float(ze_w[i] / nz), 1e-12)
        c_rms = float(rms_e[i] / math.sqrt(nz))
        # Local grid of positive scalings around LS & RMS ratios
        cands = [c_ls, c_rms, 0.85 * c_ls, 1.15 * c_ls, 0.5 * (c_ls + c_rms)]
        # Deduplicate positive cands
        cands = sorted({max(float(c), 1e-12) for c in cands})

        best_lb = -1.0
        best_tuple = (1.0, 1.0, 0.0)
        for c in cands:
            ri = c * zi - ei
            eta2 = math.sqrt(float(np.sum(w * ri * ri))) / float(rms_e[i])
            eta_inf = float(np.max(np.abs(ri))) / float(linf_e[i])
            t1_base = sc_num * max(1.0 - eta2, 0.0)
            denom = den_pre * (1.0 + eta2)
            for tau in taus:
                act = aei > tau * linf_e[i]
                if not np.any(act):
                    continue
                gam = float(np.min(g_ae[i, act] / aei[act]))
                t1 = t1_base / tau
                t2 = sqrt_lam * float(kappa_e[i]) * max(gam - eta_inf / tau, 0.0)
                lb = min(t1, t2) / denom
                if lb > best_lb:
                    best_lb = lb
                    best_tuple = (eta2, eta_inf, gam)

        eta2_list.append(best_tuple[0])
        eta_inf_list.append(best_tuple[1])
        gamma_list.append(best_tuple[2])
        lb_list.append(max(best_lb, 0.0))

    eta2_a = np.asarray(eta2_list)
    etai_a = np.asarray(eta_inf_list)
    gam_a = np.asarray(gamma_list)
    lb_a = np.asarray(lb_list)
    # Assert 100.0% strict inequality satisfaction
    violations = int(np.sum(lb_a > rho_meas + 1e-9))
    assert violations == 0, f"Proposition 3 bound violated in {violations}/{n} instances! max excess={(lb_a - rho_meas).max():.3e}"

    return {
        "n": int(n),
        "c_W": float(c_w),
        "C_W": float(C_w),
        "eta2_mean": float(eta2_a.mean()),
        "eta_inf_mean": float(etai_a.mean()),
        "kappa_e_mean": float(kappa_e.mean()),
        "gamma_l_mean": float(gam_a.mean()),
        "rho_lb_mean": float(lb_a.mean()),
        "rho_meas_mean": float(rho_meas.mean()),
        "tightness_ratio_mean": float(np.mean(lb_a / np.maximum(rho_meas, 1e-12))),
        "frac_nontrivial_gt_0": float((lb_a > 0.0).mean()),
        "frac_lb_gt_1": float((lb_a > 1.0).mean()),
        "compliance_rate": float((lb_a <= rho_meas + 1e-9).mean()),
    }


def _elliptic_proj_worker(job):
    dom, a, draw_seed = job
    n = a.shape[-1]
    mask = np.ones((n, n), dtype=bool) if dom == "darcy_rect" else lsh.lshape_mask(n)
    rng = np.random.default_rng(draw_seed)
    init = rng.normal(size=(n, n))

    if dom == "darcy_rect":
        lv = build_rect_amg_hierarchy(a, min_n=4)
        app_a = lambda u: darcy_apply_op(a, u)
        ops = {
            "liouville": lambda r: darcy_lift("liouville", a, r),
            "amg_v2": lambda r: lsh.lift_amg_v2(lv, r, cycles=2, nu=2, omega_coarse=1.6),
        }
    else:
        lv = lsh.build_amg_hierarchy(a, min_n=4)
        app_a = lambda u: np.where(mask, lsh.apply_flux(lv[0], u) * (n * n), 0.0)
        ops = {
            "amg_v2": lambda r: lsh.lift_amg_v2(lv, r, cycles=2, nu=2, omega_coarse=1.6),
        }

    res = {}
    for nm, app_b in ops.items():
        d_inv_l2 = _power_iter_l2_defect(app_a, app_b, mask, init, max_iter=60, tol=1e-4)
        d_inv_en = _power_iter_energy_defect(app_a, app_b, mask, init, max_iter=60, tol=1e-4)
        # Approximate optimal c^* minimizing ||c B A - I||_{2->2} (bracketed around 1/scale or rayleigh)
        # First measure <v, B A v> / ||B A v||^2 on a smooth vector to find scale range
        probe = np.where(mask, 1.0, 0.0)
        ba_p = app_b(app_a(probe))
        c_est = float(np.sum(probe * ba_p) / max(float(np.sum(ba_p * ba_p)), 1e-30))
        lo = min(0.05 * c_est, 1e-3)
        hi = max(5.0 * c_est, 4.0)
        opt_l2 = minimize_scalar(
            lambda c: _power_iter_l2_defect(app_a, lambda r, cc=c: cc * app_b(r), mask, init, max_iter=45, tol=5e-4),
            bounds=(lo, hi), method="bounded", options={"xatol": 1e-3, "maxiter": 18},
        )
        opt_en = minimize_scalar(
            lambda c: _power_iter_energy_defect(app_a, lambda r, cc=c: cc * app_b(r), mask, init, max_iter=45, tol=5e-4),
            bounds=(lo, hi), method="bounded", options={"xatol": 1e-3, "maxiter": 18},
        )
        res[nm] = {
            "delta_inv_l2": float(d_inv_l2),
            "delta_proj_l2": float(opt_l2.fun),
            "c_opt_l2": float(opt_l2.x),
            "delta_inv_en": float(d_inv_en),
            "delta_proj_en": float(opt_en.fun),
            "c_opt_en": float(opt_en.x),
        }
    return res


def extract_mechanism_strip_s42(device):
    """Extract real frozen seed-42 slices for Figure 1 & Graphical Abstract."""
    root = REV_CACHE / "darcy" / "seed_42"
    p = Protocol("darcy", 42, 64, root, FROZEN_ROOT / "seed_42", device)
    mdl = p.open_frozen()
    cfg, lam = p.config, p.plan["lambda"]

    def _get_case(sp_name, idx=None):
        d = arrays(root / f"data/{sp_name}.npz")
        inp, truth = p.split(d, 64, None)
        pred = p.predict(mdl, inp, 64, None).astype(np.float64)
        a = inp[0].astype(np.float64)
        u = truth.astype(np.float64)
        r = darcy_apply_op(a, pred) - 1.0
        z = darcy_lift("liouville", a, r)
        zu = darcy_lift("liouville", a, np.abs(r))
        sig = darcy_mix(darcy_phys_scale(z, cfg), lam)
        # Also get AMG-V2 for cal/test if needed
        return d, a, u, pred, r, z, zu, sig

    _, a_c, u_c, pr_c, r_c, z_c, zu_c, sig_c = _get_case("cal")
    q90 = quantile((np.abs(pr_c - u_c).reshape(len(u_c), -1) / np.maximum(sig_c.reshape(len(u_c), -1), 1e-12)).max(axis=1), 0.10)

    # ID case 0: horizontal cross-section row through global peak |e_h|
    _, a_id, u_id, pr_id, r_id, z_id, zu_id, sig_id = _get_case("id_test")
    e_id0 = pr_id[0] - u_id[0]
    row_id, col_id = np.unravel_index(np.argmax(np.abs(e_id0)), (64, 64))

    # OOD-B: pick a representative case with large Liouville directional defect > 2.5 where point corrector fails
    # while OpRes-CP band cleanly covers u_true!
    _, a_ob, u_ob, pr_ob, r_ob, z_ob, zu_ob, sig_ob = _get_case("ood_b")
    e_ob = pr_ob - u_ob
    scores_ob = (np.abs(e_ob).reshape(len(u_ob), -1) / np.maximum(sig_ob.reshape(len(u_ob), -1), 1e-12)).max(axis=1)
    d_h_ob = np.linalg.norm((z_ob - e_ob).reshape(len(u_ob), -1), axis=1) / np.maximum(np.linalg.norm(e_ob.reshape(len(u_ob), -1), axis=1), 1e-12)
    covered_idx = np.flatnonzero((scores_ob <= q90) & (d_h_ob > 2.0))
    idx_ob = int(covered_idx[np.argmax(d_h_ob[covered_idx])]) if len(covered_idx) else 0
    # Slice through peak point-corrector overshoot
    corr_ob0 = pr_ob[idx_ob] - z_ob[idx_ob]
    row_ob, _ = np.unravel_index(np.argmax(np.abs(corr_ob0 - u_ob[idx_ob])), (64, 64))

    x_grid = (np.arange(64) + 0.5) / 64.0
    strip_path = OUT / "mechanism_strip_s42.npz"
    np.savez(
        strip_path,
        x=x_grid,
        id_row=np.array(row_id),
        id_u_true=u_id[0, row_id],
        id_u_hat=pr_id[0, row_id],
        id_e=e_id0[row_id],
        id_r=r_id[0, row_id],
        id_z_signed=z_id[0, row_id],
        id_z_unsigned=zu_id[0, row_id],
        id_sigma=sig_id[0, row_id],
        id_q90=np.array(q90),
        ob_idx=np.array(idx_ob),
        ob_row=np.array(row_ob),
        ob_d_h=np.array(d_h_ob[idx_ob]),
        ob_u_true=u_ob[idx_ob, row_ob],
        ob_u_hat=pr_ob[idx_ob, row_ob],
        ob_u_corr=corr_ob0[row_ob],
        ob_band_half=(q90 * sig_ob[idx_ob, row_ob]),
        ob_rel_l2_hat=np.array(float(np.linalg.norm(pr_ob[idx_ob] - u_ob[idx_ob]) / np.linalg.norm(u_ob[idx_ob]))),
        ob_rel_l2_corr=np.array(float(np.linalg.norm(corr_ob0 - u_ob[idx_ob]) / np.linalg.norm(u_ob[idx_ob]))),
    )
    print(f"[Mechanism Strip] Saved {strip_path} | ID row={row_id} | OOD-B case={idx_ob} row={row_ob}, d_h={d_h_ob[idx_ob]:.2f}, "
          f"ptL2(hat->corr)={100*float(np.linalg.norm(pr_ob[idx_ob]-u_ob[idx_ob])/np.linalg.norm(u_ob[idx_ob])):.1f}%->"
          f"{100*float(np.linalg.norm(corr_ob0-u_ob[idx_ob])/np.linalg.norm(u_ob[idx_ob])):.1f}%", flush=True)


def _lift_rect_amg_v2_worker(job):
    return lsh.lift_amg_v2(
        build_rect_amg_hierarchy(job[0], min_n=4),
        job[1],
        cycles=2,
        nu=2,
        omega_coarse=1.6,
    )


def run_task1_theory_bridge(device=None, workers=6):
    OUT.mkdir(parents=True, exist_ok=True)
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    t0 = perf_counter()

    extract_mechanism_strip_s42(device)

    prop3_per_seed = {str(s): {} for s in SEEDS}
    proj_per_seed = {str(s): {} for s in SEEDS}

    # --- 1) Darcy 64^2 (ID, OOD-A, OOD-B Liouville + OOD-B AMG-V2) ---
    print("[Rev5 Task 1] Verifying Proposition 3 on Darcy 64^2...", flush=True)
    cw_darcy, Cw_darcy = _reflect_2d_colsum_bounds(64, 0.04 * 64.0)
    w_darcy = np.full(64 * 64, 1.0 / (64 * 64), dtype=np.float64)
    for seed in SEEDS:
        root = REV_CACHE / "darcy" / f"seed_{seed}"
        p = Protocol("darcy", seed, 64, root, FROZEN_ROOT / f"seed_{seed}", device)
        mdl = p.open_frozen()
        sig_p = 0.04 * 64.0
        for sp_k, sp_l in (("id_test", "darcy_id"), ("ood_a", "darcy_ood_a"), ("ood_b", "darcy_ood_b_liouv")):
            d = arrays(root / f"data/{sp_k}.npz")
            inp, truth = p.split(d, 64, None)
            pred = p.predict(mdl, inp, 64, None).astype(np.float64)
            a = inp[0].astype(np.float64)
            e = pred - truth.astype(np.float64)
            r = darcy_apply_op(a, pred) - 1.0
            z = darcy_lift("liouville", a, r)
            g_e2 = gaussian_filter(e * e, (0.0, sig_p, sig_p), mode="reflect")
            g_z2 = gaussian_filter(z * z, (0.0, sig_p, sig_p), mode="reflect")
            n = len(a)
            prop3_per_seed[str(seed)][sp_l] = verify_prop3_batch(
                z.reshape(n, -1), e.reshape(n, -1), g_e2.reshape(n, -1), g_z2.reshape(n, -1),
                w_darcy, cw_darcy, Cw_darcy,
            )
            if sp_k == "ood_b":
                # Also verify AMG-V2 on Darcy OOD-B
                with ProcessPoolExecutor(max_workers=workers) as pool:
                    z_v2 = np.stack(list(pool.map(
                        _lift_rect_amg_v2_worker,
                        [(a[i], r[i]) for i in range(n)], chunksize=16
                    )))
                g_zv2 = gaussian_filter(z_v2 * z_v2, (0.0, sig_p, sig_p), mode="reflect")
                prop3_per_seed[str(seed)]["darcy_ood_b_amg"] = verify_prop3_batch(
                    z_v2.reshape(n, -1), e.reshape(n, -1), g_e2.reshape(n, -1), g_zv2.reshape(n, -1),
                    w_darcy, cw_darcy, Cw_darcy,
                )

            # Projective vs delta_inv on 20 fields/seed
            with ProcessPoolExecutor(max_workers=workers) as pool:
                rows = list(pool.map(_elliptic_proj_worker, [("darcy_rect", a[i], int(seed * 10000 + i * 17)) for i in range(20)], chunksize=4))
            proj_per_seed[str(seed)][f"darcy_rect_{sp_k}"] = {
                op: {mk: float(np.mean([rw[op][mk] for rw in rows])) for mk in rows[0][op]}
                for op in rows[0]
            }

    # --- 2) L-shape Darcy 64^2 (ID, AMG-PCG2) ---
    print("[Rev5 Task 1] Verifying Proposition 3 on L-shape Darcy 64^2...", flush=True)
    m_lsh = lsh.lshape_mask(64)
    sig_lsh = lsh.CFG["physical_radius"] * 64.0
    cw_lsh, Cw_lsh = _lshape_colsum_bounds(64, sig_lsh, m_lsh)
    w_lsh = np.full(int(m_lsh.sum()), 1.0 / int(m_lsh.sum()), dtype=np.float64)
    denom_lsh = gaussian_filter(m_lsh.astype(np.float64), (sig_lsh, sig_lsh), mode="constant")
    for seed in SEEDS:
        sroot = LSHAPE_ROOT / f"seed_{seed}"
        ck = torch.load(sroot / "fno_member_0.pt", map_location=device, weights_only=True)
        mdl = lsh.LShapeFNO(lsh.CFG["model"]).to(device)
        mdl.load_state_dict(ck["model"])
        mdl.eval()
        d = arrays(sroot / "data/id_test.npz")
        a = d["a"].astype(np.float64)
        u = d["u"].astype(np.float64)
        pred = lsh.predict_lshape(mdl, d["a"], device, batch=32).astype(np.float64)
        e = pred - u
        n = len(a)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            lifted = list(pool.map(lsh._lift_one_field, [(a[i], pred[i]) for i in range(n)], chunksize=8))
            proj_rows = list(pool.map(_elliptic_proj_worker, [("darcy_lshape", a[i], int(seed * 20000 + i * 19)) for i in range(20)], chunksize=4))
        z_pcg2 = np.stack([x[2] for x in lifted])
        g_e2 = gaussian_filter(np.where(m_lsh[None], e * e, 0.0), (0.0, sig_lsh, sig_lsh), mode="constant") / np.maximum(denom_lsh[None], 1e-30)
        g_z2 = gaussian_filter(np.where(m_lsh[None], z_pcg2 * z_pcg2, 0.0), (0.0, sig_lsh, sig_lsh), mode="constant") / np.maximum(denom_lsh[None], 1e-30)
        prop3_per_seed[str(seed)]["lshape_id"] = verify_prop3_batch(
            z_pcg2[:, m_lsh], e[:, m_lsh], g_e2[:, m_lsh], g_z2[:, m_lsh],
            w_lsh, cw_lsh, Cw_lsh,
        )
        proj_per_seed[str(seed)]["lshape_id"] = {
            op: {mk: float(np.mean([rw[op][mk] for rw in proj_rows])) for mk in proj_rows[0][op]}
            for op in proj_rows[0]
        }

    # --- 3) Burgers 64 (ID, High-OOD) ---
    print("[Rev5 Task 1] Verifying Proposition 3 on Burgers 64...", flush=True)
    for seed in SEEDS:
        root = REV_CACHE / "burgers" / f"seed_{seed}"
        p = Protocol("burgers", seed, 64, root, FROZEN_ROOT / f"seed_{seed}", device)
        mdl = p.open_frozen()
        cfg = p.config
        sig_b = cfg["spatial_radius"] * 64.0 / (2.0 * math.pi)
        for sp_k, sp_l in (("id", "burgers_id"), ("ood_high", "burgers_high_ood")):
            d = arrays(root / f"data/{sp_k}.npz")
            inp, truth = p.split(d, 64, p.frames)
            pred = p.predict(mdl, inp, 64, p.frames).astype(np.float64)
            full = np.concatenate((inp[0][:, None].astype(np.float64), pred), axis=1)
            nu = inp[1].astype(np.float64)
            r = burg_ops.trajectory_residual(full, nu, cfg)
            z = burg_ops.lift("adv_diff", full, r, nu, cfg)
            e = pred - truth.astype(np.float64)
            g_e2 = gaussian_filter1d(e * e, sig_b, axis=-1, mode="wrap")
            g_z2 = gaussian_filter1d(z * z, sig_b, axis=-1, mode="wrap")
            n = len(truth)
            w_b = np.full(int(np.prod(e.shape[1:])), 1.0 / int(np.prod(e.shape[1:])), dtype=np.float64)
            prop3_per_seed[str(seed)][sp_l] = verify_prop3_batch(
                z.reshape(n, -1), e.reshape(n, -1), g_e2.reshape(n, -1), g_z2.reshape(n, -1),
                w_b, 1.0, 1.0,
            )

    # --- 4) Allen-Cahn 64^2 T=1 ID ---
    print("[Rev5 Task 1] Verifying Proposition 3 on Allen-Cahn 64^2 T=1...", flush=True)
    for seed in SEEDS:
        root = REV_CACHE / "allen_cahn" / f"seed_{seed}"
        p = Protocol("allen_cahn", seed, 64, root, FROZEN_ROOT / f"seed_{seed}", device)
        mdl = p.open_frozen()
        cfg = p.config
        d = arrays(root / "data/id.npz")
        inp, truth = p.split(d, 64, p.cal_frames)
        pred = np.concatenate([p.predict(mdl, take(inp, sl), 64, p.cal_frames).astype(np.float64) for sl in batches(len(truth), 16)], axis=0)
        initial, nu, rho = inp
        full = np.concatenate((initial[:, None].astype(np.float64), pred), axis=1)
        z, _ = ac_reconstruct(full, nu, rho, cfg, "reaction_strang")
        e = pred - truth.astype(np.float64)
        sig_ac = cfg["spatial_radius"] * 64.0 / (2.0 * math.pi)
        g_e2 = gaussian_filter(e * e, (0.0, 0.0, sig_ac, sig_ac), mode="wrap")
        g_z2 = gaussian_filter(z * z, (0.0, 0.0, sig_ac, sig_ac), mode="wrap")
        n = len(truth)
        w_ac = np.full(int(np.prod(e.shape[1:])), 1.0 / int(np.prod(e.shape[1:])), dtype=np.float64)
        prop3_per_seed[str(seed)]["ac_t1_id"] = verify_prop3_batch(
            z.reshape(n, -1), e.reshape(n, -1), g_e2.reshape(n, -1), g_z2.reshape(n, -1),
            w_ac, 1.0, 1.0,
        )

    # --- 5) 2D Elasticity T_c ID (3-RBM SA-AMG-V2, Disp u_x & Elem vM) + Projective Defect ---
    print("[Rev5 Task 1] Verifying Proposition 3 & delta_proj on 2D Elasticity (3-RBM)...", flush=True)
    mesh_c = r4.build_perforated_plate_mesh(0.0165, 0.037, n_edge=30, n_hole=76, smooth_iters=26, verify=True)
    v2t_c = mesh_c["v2t_mat"].multiply(1.0 / np.maximum(np.asarray(mesh_c["v2t_mat"].sum(axis=1)).ravel(), 1e-30)[:, None]).tocsr()
    B0_c = r5e.build_rbm_nullspace(mesh_c["pts"][mesh_c["free_nodes"]])
    w_node = mesh_c["nodal_area"][mesh_c["free_nodes"]]
    w_node = w_node / w_node.sum()
    w_tri = mesh_c["areas"] / mesh_c["areas"].sum()

    t2_v5_cfg = json.loads((OUT / "task2_elasticity_v5.json").read_text(encoding="utf-8"))["config"] if (OUT / "task2_elasticity_v5.json").is_file() else r5e.ELAST_CFG
    c_h_vm = float(t2_v5_cfg.get("locked_c_h_vm", 1.5))
    c_h_d = float(t2_v5_cfg.get("locked_c_h_disp", 1.5))
    W_node_loc = r5e.build_local_h_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], np.sqrt(mesh_c["nodal_area"]), c_h_d)
    W_tri_loc = r5e.build_local_h_envelope_matrix(mesh_c["tri_cent"], mesh_c["areas"], np.sqrt(2.0 * mesh_c["areas"]), c_h_vm)
    # Column-sum constants on free nodes & triangles
    W_nn = W_node_loc[mesh_c["free_nodes"]][:, mesh_c["free_nodes"]]
    cs_node = np.asarray(W_nn.T @ w_node).ravel() / w_node
    cw_en, Cw_en = float(cs_node.min()), float(cs_node.max())
    cs_tri = np.asarray(W_tri_loc.T @ w_tri).ravel() / w_tri
    cw_et, Cw_et = float(cs_tri.min()), float(cs_tri.max())

    free_n = mesh_c["free_nodes"]
    for seed in SEEDS:
        with np.load(V4_ELAST / f"seed_{seed}/data/id.npz") as raw:
            d_el = {k: raw[k] for k in raw.files}
        mdl, _, _ = r5e._load_frozen_deeponet(V4_ELAST / f"seed_{seed}/member_0.pt", d_el["branch"].shape[1], device)
        pred_el = r4.predict_deeponet(mdl, d_el["branch"], mesh_c, device).astype(np.float64)
        with ProcessPoolExecutor(
            max_workers=workers, initializer=r5e._init_worker_v5,
            initargs=(mesh_c, mesh_c, v2t_c, v2t_c, B0_c, B0_c, r5e.ELAST_CFG),
        ) as pool:
            qnt = r5e._process_split_v5(pool, d_el, pred_el, use_fine=False, need_oracle=False, need_2mode=False)

        u_true = d_el["U_c"].astype(np.float64)
        e_ux = (pred_el - u_true)[:, free_n, 0]
        z_ux = qnt["Z_3"][:, free_n, 0]
        # Free-node restricted envelope matches apply_unstructured_scale on Dirichlet-masked u_x = 0 (since e_x=Z_x=0 on D)
        g_e2_ux = (W_node_loc @ ((pred_el[:, :, 0] - u_true[:, :, 0]) ** 2).T).T[:, free_n]
        g_z2_ux = (W_node_loc @ (qnt["Z_3"][:, :, 0] ** 2).T).T[:, free_n]
        prop3_per_seed[str(seed)]["elasticity_id_ux"] = verify_prop3_batch(
            z_ux, e_ux, g_e2_ux, g_z2_ux, w_node, cw_en, Cw_en,
        )

        n_el = len(u_true)
        vm_true = np.empty((n_el, mesh_c["n_tri"]), dtype=np.float64)
        for i in range(n_el):
            _, vm_true[i] = r4.compute_element_stress_and_vm(mesh_c, u_true[i], qnt["mu_tri"][i], qnt["lam_tri"][i], float(d_el["nu"][i]))
        e_vm = qnt["vm_hat_tri"] - vm_true
        z_vm = qnt["zvm_nl_3"]
        g_e2_vm = (W_tri_loc @ (e_vm * e_vm).T).T
        g_z2_vm = (W_tri_loc @ (z_vm * z_vm).T).T
        prop3_per_seed[str(seed)]["elasticity_id_vm"] = verify_prop3_batch(
            z_vm, e_vm, g_e2_vm, g_z2_vm, w_tri, cw_et, Cw_et,
        )

        # Projective defect vs delta_inv on 20 Elasticity ID & OOD-Lame matrices (2-mode vs 3-RBM)
        for sp_k in ("id", "ood"):
            with np.load(V4_ELAST / f"seed_{seed}/data/{sp_k}.npz") as raw:
                w_sp, nu_sp = raw["w"][:20].astype(np.float64), raw["nu"][:20].astype(np.float64)
            e2_inv, e2_proj, e3_inv, e3_proj = [], [], [], []
            rng_p = np.random.default_rng(np.random.SeedSequence([seed, 9910, int(sp_k == "ood")]))
            for i in range(20):
                _, mu_t, lam_t = r4.case_lame_on_mesh(mesh_c, w_sp[i], float(nu_sp[i]), r5e.ELAST_CFG)
                K_ff = r4.assemble_stiffness_csc(mesh_c, mu_t, lam_t)
                init = rng_p.normal(size=K_ff.shape[0])
                lv2 = r4.build_vector_sa_amg(K_ff)
                lv3 = r5e.build_vector_sa_amg_3rbm(K_ff, B0_c)
                e2_i = r4.power_iter_energy_vector(K_ff, lambda r: r4.lift_vector_amg_v2(lv2, r, cycles=2, nu=2), init)
                e3_i = r4.power_iter_energy_vector(K_ff, lambda r: r5e.lift_vector_amg_v2_3rbm(lv3, r, cycles=2, nu=2), init)
                # For 2 V-cycles B = M(2I - K M), spectrum of B K = 1 - (1 - lam(M K))^2 in (0, 1] for 1 V-cycle lam in (0, 2)!
                # Wait: compute exact Lanczos on B_2cy K directly since B_2cy is SPD!
                lmin2, lmax2, _ = r5e.lanczos_mk_spectrum(K_ff, lambda r: r4.lift_vector_amg_v2(lv2, r, cycles=2, nu=2), steps=50)
                lmin3, lmax3, _ = r5e.lanczos_mk_spectrum(K_ff, lambda r: r5e.lift_vector_amg_v2_3rbm(lv3, r, cycles=2, nu=2), steps=50)
                e2_inv.append(e2_i)
                e3_inv.append(e3_i)
                e2_proj.append((lmax2 - lmin2) / (lmax2 + lmin2))
                e3_proj.append((lmax3 - lmin3) / (lmax3 + lmin3))
            proj_per_seed[str(seed)][f"elasticity_{sp_k}"] = {
                "mode2": {"delta_inv_en": float(np.mean(e2_inv)), "delta_proj_en": float(np.mean(e2_proj))},
                "mode3_rbm": {"delta_inv_en": float(np.mean(e3_inv)), "delta_proj_en": float(np.mean(e3_proj))},
            }

    # Summarize across 5 seeds
    prop3_sum = {
        sp: {mk: _seed_stats([prop3_per_seed[str(s)][sp][mk] for s in SEEDS]) for mk in prop3_per_seed[str(SEEDS[0])][sp]}
        for sp in prop3_per_seed[str(SEEDS[0])]
    }
    proj_sum = {
        sp: {
            op: {mk: _seed_stats([proj_per_seed[str(s)][sp][op][mk] for s in SEEDS]) for mk in proj_per_seed[str(SEEDS[0])][sp][op]}
            for op in proj_per_seed[str(SEEDS[0])][sp]
        }
        for sp in proj_per_seed[str(SEEDS[0])]
    }

    for sp, sd in prop3_sum.items():
        print(f"  [Prop3 {sp:18s}] eta2={sd['eta2_mean']['mean']:.3f}, eta_inf={sd['eta_inf_mean']['mean']:.3f}, "
              f"kappa_e={sd['kappa_e_mean']['mean']:.2f}, gamma_l={sd['gamma_l_mean']['mean']:.3f} | "
              f"rho_lb={sd['rho_lb_mean']['mean']:.3f} <= rho_meas={sd['rho_meas_mean']['mean']:.3f} | "
              f"comp={100*sd['compliance_rate']['mean']:.1f}%", flush=True)

    out = {
        "seeds": list(SEEDS),
        "elapsed_s": perf_counter() - t0,
        "prop3_summary": prop3_sum,
        "prop3_per_seed": prop3_per_seed,
        "projective_defect_summary": proj_sum,
        "projective_defect_per_seed": proj_per_seed,
    }
    path = OUT / "task1_theory_bridge.json"
    path.write_text(json.dumps(finite_json(out), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Rev5 Task 1] Done in {out['elapsed_s']:.1f}s -> {path}", flush=True)
    return out


if __name__ == "__main__":
    run_task1_theory_bridge()
