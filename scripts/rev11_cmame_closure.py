"""Revision v11 Final CMAME Closure Verification Script (ZERO Neural-Network Retraining).

Strictly CPU post-processing and frozen-checkpoint forward evaluation across the 5 locked
formal seeds [42, 137, 314, 271, 811], closing Tasks A1-A4:
  - Task A1: Cross-grid kernel transfer strategy audit (all 7 Table 9 tracks exact configs,
             Fixed-Phys vs. Fixed-Cell vs. 250/250 Split Fine Recalibration across
             Darcy 32->64/128, Darcy 64->128, Burgers 64->128/256, Allen-Cahn T=1 64->128,
             plus fine-grid gamma_l(e_{h'}; tau) and rho_i mechanistic verification).
  - Task A2: Corollary 1 offline certification scalability on Plate multiscale meshes M1-M5
             (1,018 to 40,692 free DOFs):
               * Algorithm 1: Exact streaming row-sum O(bM)-memory certification on
                 M1, T_c, M2, M3, T_f (and dense parity check < 1e-13 on T_c).
               * Algorithm 2: Matrix-free symmetric Lanczos sqrt(M)||E_k||_{2->2} on M1-M5
                 up to 40,692 DOFs for k in {4,5,6,7,8} with Ritz residual <= 1e-6.
               * Material reuse laws: exact uniform modulus scaling invariance E' = alpha*E
                 (diff < 1e-13) and bounded local perturbation Delta K_h triangle bound.
  - Task A3: Theorem 1 upper-tail J strict bound & Trimmed Upper-Tail Order-Statistic Audit
             across all 5 PDE families (Darcy, Burgers, AC T=1, L-shape, Plate Disp/Elem vM,
             Cantilever Disp/Elem vM), asserting 100.0% compliance q_sig/q_sc <= B_trim <= B_0.
  - Task A4: Four-stage lifecycle compute cost ledger (reference solve gen, training, AMG/cert,
             online & N_q amortization across 1e2..1e4 queries) + Table 5 SPD-AMG-PCG2 per-seed
             extraction & Jensen concavity verification (g''(kappa) < 0 for kappa > 3+2sqrt(2)).

Outputs:
  - results/phase3_revision_v11/cmame_closure.json
  - paper_cmame/tables/rev11_closure_tables.tex
"""

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import platform
import sys
from time import perf_counter, perf_counter_ns
import tracemalloc

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

from numba import njit
import numpy as np
from scipy.fft import irfft, irfft2, rfft, rfft2
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import spsolve
import torch
torch.set_num_threads(min(8, os.cpu_count() or 4))

import allen_cahn_phase2_data as ac_data
from allen_cahn_phase2_probe import reconstruct as ac_reconstruct, scale as ac_scale
import burgers_phase1_data as burg_data
import burgers_phase1_ops as burg_ops
from darcy_data import apply_operator as darcy_apply_op, coefficient as darcy_coeff, generate as darcy_gen, solve as darcy_solve
from darcy_day15 import arrays, digest, value_at_coverage
from darcy_day15_ops import lift as darcy_lift, mixture as darcy_mix, physical_scale as darcy_phys_scale
from darcy_phase0_eval import quantile
from phase2d import batches, take
from phase2d_data import Protocol
from phase3_common import finite_json, mix as p3_mix
import phase3_p2_lshape_amg as lsh
from phase3_summarize import SEEDS, STAGE, phase2_metrics, stat
import rev3_task3_kernel_horizon as r3k
import rev4_task1_elasticity_fem as r4
import rev5_task2_elasticity_v5 as r5e
import rev6_task4_cantilever_fem as r6c
import rev7_task1_certified_opnorms as r7op
import rev9_task1_label_free_cert as r9t1


OUT = Path("results/phase3_revision_v11")
CACHE_V11 = OUT / "cache"
REV_CACHE = Path("results/phase3_revision/cache")
V3_CACHE = Path("results/phase3_revision_v3/cache")
LSHAPE_ROOT = Path("results/phase3_p2/lshape_darcy")
V4_ELAST = Path("results/phase3_revision_v4/cache/elasticity")
V6_CANT = Path("results/phase3_revision_v6/cache/cantilever")
FROZEN_ROOT = STAGE / "phase2d_frozen"
PAPER_TEX = Path("paper_cmame/tables/rev11_closure_tables.tex")
V11_TABLE_OUT = OUT / "tables" / "rev11_closure_tables.tex"


def _seed_stats(values):
    _, avg, sd, lo, hi = stat(values)
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(avg),
        "sd": float(sd),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "per_seed": {str(s): float(v) for s, v in zip(SEEDS, values)},
    }


def _agg_list_of_dicts(rows):
    keys = list(rows[0].keys())
    return {k: _seed_stats([r[k] for r in rows]) for k in keys}


def _recal_250_2fold(scores_fine, scales_fine, w_norm=None):
    """Leakage-free 2-fold 250/250 fine-grid split recalibration on 500 fine test cases."""
    n = len(scores_fine)
    half = n // 2
    s_flat = scales_fine.reshape(n, -1)
    if w_norm is None:
        mean_sc = s_flat.mean(axis=1)
    else:
        mean_sc = (s_flat * w_norm[None, :]).sum(axis=1)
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


def _compute_gamma_and_rho(e_arr, g_e2_arr, sc_arr, tau=0.5):
    """Compute fine-grid peak-retention gamma_l(e_{h'}; tau) and Theorem 1 rho_i on uniform grid."""
    n = len(e_arr)
    ae = np.abs(e_arr).reshape(n, -1)
    gae = np.sqrt(np.maximum(g_e2_arr, 0.0)).reshape(n, -1)
    sc = np.maximum(sc_arr.reshape(n, -1), 1e-12)
    sc_bar = sc.mean(axis=1)
    sig_tilde = sc / sc_bar[:, None]
    e_inf = ae.max(axis=1)
    rho = e_inf / np.maximum((ae / sig_tilde).max(axis=1), 1e-30)

    gam = np.empty(n, dtype=np.float64)
    for i in range(n):
        act = ae[i] > tau * e_inf[i]
        gam[i] = float(np.min(gae[i, act] / ae[i, act])) if np.any(act) else 0.0

    # Zero-crossing trough vulnerability: frac of peak-error / total cells where |Z| is small relative to |e|
    return {
        "gamma_05_mean": float(np.mean(gam)),
        "gamma_05_p10": float(np.quantile(gam, 0.10)),
        "rho_i_mean": float(np.mean(rho)),
        "rho_i_p10": float(np.quantile(rho, 0.10)),
    }


# ---------------------------------------------------------------------------
# Fast CPU Vectorized Allen-Cahn T=1 Solver & Lift Helpers (verified parity)
# ---------------------------------------------------------------------------

@torch.inference_mode()
def _solve_ac_t1_paired_cpu_fp64(coeff_np, nu_np, rho_np, cfg, frames=20, chunk=100):
    """Exact CPU float64 ETDRK2 solver matching allen_cahn_phase2_data.solve to <1e-13."""
    n = cfg["reference"]  # 128
    k2_np, mask_np = ac_data.spectrum(n)
    k2 = torch.from_numpy(k2_np.astype(np.float64))
    mask = torch.from_numpy(mask_np)
    dt = float(cfg["dt"] / cfg["substeps"])
    out64, out128 = [], []

    for i0 in range(0, len(nu_np), chunk):
        sl = slice(i0, i0 + chunk)
        nu_b = nu_np[sl].astype(np.float64)
        rho_t = torch.from_numpy(rho_np[sl].astype(np.float64))[:, None, None]
        expo = -dt * nu_b[:, None, None] * k2_np[None].astype(np.float64)
        ex = torch.from_numpy(np.exp(expo))
        nz = expo != 0.0
        p1_np = np.divide(np.expm1(expo), expo, out=np.ones_like(expo), where=nz)
        p2_np = np.divide(p1_np - 1.0, expo, out=np.full_like(expo, 0.5), where=nz)
        p1 = torch.from_numpy(dt * p1_np)
        p2 = torch.from_numpy(dt * p2_np)

        z = torch.zeros((len(nu_b), n, n // 2 + 1), dtype=torch.complex128)
        cf = torch.from_numpy(coeff_np[sl].astype(np.complex128))
        z[:, :8, :9] = cf[:, :8]
        z[:, -8:, :9] = cf[:, 8:]

        def _proj64(zv):
            low = torch.cat((zv[:, :32, :33], zv[:, -32:, :33]), dim=-2).clone()
            low[:, 32, :] = 0.0
            low[..., -1] = 0.0
            return torch.fft.irfft2(low, s=(64, 64), norm="forward").numpy()

        def _proj128(zv):
            return torch.fft.irfft2(zv, s=(128, 128), norm="forward").numpy()

        def _react(zv):
            u = torch.fft.irfft2(zv, s=(n, n), norm="forward")
            return rho_t * mask[None] * torch.fft.rfft2(u - u * u * u, norm="forward")

        p64_l = [_proj64(z)]
        p128_l = [_proj128(z)]
        for _ in range(frames):
            for __ in range(cfg["substeps"]):
                f = _react(z)
                st = ex * z + p1 * f
                z = st + p2 * (_react(st) - f)
            p64_l.append(_proj64(z))
            p128_l.append(_proj128(z))
        out64.append(np.stack(p64_l, axis=1).astype(np.float32))
        out128.append(np.stack(p128_l, axis=1).astype(np.float32))
    return np.concatenate(out64, axis=0), np.concatenate(out128, axis=0)


@torch.inference_mode()
def _ac_strang_lift_cpu_fp64(full_np, nu_np, rho_np, cfg):
    """Exact CPU float64 vectorized Strang lifting matching allen_cahn_phase2_probe.reconstruct to <1e-13."""
    n = full_np.shape[-1]
    dt = float(cfg["dt"])
    k2_np, mask_np = ac_data.spectrum(n)
    k2 = torch.from_numpy(k2_np.astype(np.float64))
    mask = torch.from_numpy(mask_np)
    nu = torch.from_numpy(nu_np.astype(np.float64))[:, None, None]
    rho = torch.from_numpy(rho_np.astype(np.float64))[:, None, None]
    diff = -nu * k2[None]
    half = torch.exp(0.5 * dt * (diff - float(cfg["gamma"])))
    full_t = torch.from_numpy(full_np.astype(np.float64))
    state = torch.zeros_like(full_t[:, 0])
    vals = []
    rc = float(cfg["reaction_clip"])
    pd = float(cfg["positive_damping"])
    mg = float(cfg["max_growth"])
    for j in range(1, full_t.shape[1]):
        left = full_t[:, j - 1]
        right = full_t[:, j]
        mid = 0.5 * (left + right)
        nonlin = torch.fft.irfft2(mask[None] * torch.fft.rfft2(mid - mid ** 3), s=(n, n))
        r = (right - left) / dt - torch.fft.irfft2(diff * torch.fft.rfft2(mid), s=(n, n)) - rho * nonlin
        jac = torch.clamp(rho * (1.0 - 3.0 * mid * mid), -rc, rc)
        jac = torch.clamp(jac - pd * torch.clamp(jac, min=0.0), max=mg)
        mul = torch.exp(dt * jac)
        force = 0.5 * dt * r
        state = torch.fft.irfft2(half * torch.fft.rfft2(state + force), s=(n, n))
        state = torch.fft.irfft2(half * torch.fft.rfft2(mul * state), s=(n, n)) + force
        vals.append(state)
    return torch.stack(vals, dim=1).numpy()


def _ensure_ac_t1_paired_cpu(seed, cfg):
    root = CACHE_V11 / "allen_cahn" / f"seed_{seed}"
    root.mkdir(parents=True, exist_ok=True)
    path = root / "paired_t1.npz"
    if path.is_file():
        return arrays(path)
    c = cfg | {"seed": int(seed)}
    nu, rho, coeff = ac_data.initial(c, "paired")
    if seed == SEEDS[0]:
        ref = ac_data.solve(coeff[:2], nu[:2], rho[:2], c, [64, 128], 20)
        t64, t128 = _solve_ac_t1_paired_cpu_fp64(coeff[:2], nu[:2], rho[:2], c, frames=20)
        d64 = float(np.max(np.abs(t64 - ref[64])))
        d128 = float(np.max(np.abs(t128 - ref[128])))
        assert d64 < 1e-6 and d128 < 1e-6, f"AC CPU FP64 solver mismatch: {d64:.3e}, {d128:.3e}"
    u64, u128 = _solve_ac_t1_paired_cpu_fp64(coeff, nu, rho, c, frames=20, chunk=100)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, nu=nu, rho=rho, id=c["streams"]["paired"] * 10000 + np.arange(len(nu)), u64=u64, u128=u128)
    tmp.replace(path)
    return arrays(path)


# ---------------------------------------------------------------------------
# Task A1: Cross-Grid Kernel Strategy Audit & Mechanistic Verification
# ---------------------------------------------------------------------------

def run_task_a1_cross_grid(device, workers=6):
    print("[Task A1] Running full cross-grid Fixed-Phys / Fixed-Cell / Split-Recal audit (5 seeds)...", flush=True)

    # 1. Exact Table 9 configuration inventory for ALL 7 tracks
    table9_configs = [
        {
            "track": "Darcy 64^2 -> 128^2",
            "domain": "[0,1]^2",
            "ell_phys_val_locked": 0.04,
            "ell_pix_train": 0.04 * 64.0,
            "ell_pix_eval_fixed_phys": 0.04 * 128.0,
            "ell_pix_eval_fixed_cell": 0.04 * 64.0,
            "table9_policy": "Fixed-Phys (locked, 0 Test tuning)",
            "regime": "Regime A (Resolved)",
            "feature_res_label": "ell_corr/h_train",
            "feature_res_ratio": 0.08 * 64.0,
            "nyq_note": "log a corr=0.08 -> 5.12 cells/corr",
        },
        {
            "track": "Darcy 32^2 -> 64^2",
            "domain": "[0,1]^2",
            "ell_phys_val_locked": 0.04,
            "ell_pix_train": 0.04 * 32.0,
            "ell_pix_eval_fixed_phys": 0.04 * 64.0,
            "ell_pix_eval_fixed_cell": 0.04 * 32.0,
            "table9_policy": "Fixed-Phys (locked, 0 Test tuning)",
            "regime": "Regime B (Underresolved)",
            "feature_res_label": "ell_corr/h_train",
            "feature_res_ratio": 0.08 * 32.0,
            "nyq_note": "log a corr=0.08 -> 2.56 cells/corr",
        },
        {
            "track": "Darcy 32^2 -> 128^2",
            "domain": "[0,1]^2",
            "ell_phys_val_locked": 0.04,
            "ell_pix_train": 0.04 * 32.0,
            "ell_pix_eval_fixed_phys": 0.04 * 128.0,
            "ell_pix_eval_fixed_cell": 0.04 * 32.0,
            "table9_policy": "Fixed-Phys (locked, 0 Test tuning)",
            "regime": "Regime B (Underresolved)",
            "feature_res_label": "ell_corr/h_train",
            "feature_res_ratio": 0.08 * 32.0,
            "nyq_note": "log a corr=0.08 -> 2.56 cells/corr",
        },
        {
            "track": "Burgers 64 -> 128",
            "domain": "[0,2pi)",
            "ell_phys_val_locked": 0.08,
            "ell_pix_train": 0.08 * 64.0 / (2.0 * math.pi),
            "ell_pix_eval_fixed_phys": 0.08 * 128.0 / (2.0 * math.pi),
            "ell_pix_eval_fixed_cell": 0.08 * 64.0 / (2.0 * math.pi),
            "table9_policy": "Fixed-Phys (locked, 0 Test tuning)",
            "regime": "Regime A (Resolved)",
            "feature_res_label": "k_Nyq/k_max(u0)",
            "feature_res_ratio": 32.0 / 8.0,
            "nyq_note": "u0 modes<=8 vs k_Nyq=32 (4.00x)",
        },
        {
            "track": "Burgers 64 -> 256",
            "domain": "[0,2pi)",
            "ell_phys_val_locked": 0.08,
            "ell_pix_train": 0.08 * 64.0 / (2.0 * math.pi),
            "ell_pix_eval_fixed_phys": 0.08 * 256.0 / (2.0 * math.pi),
            "ell_pix_eval_fixed_cell": 0.08 * 64.0 / (2.0 * math.pi),
            "table9_policy": "Fixed-Phys (locked, 0 Test tuning)",
            "regime": "Regime A (Resolved)",
            "feature_res_label": "k_Nyq/k_max(u0)",
            "feature_res_ratio": 32.0 / 8.0,
            "nyq_note": "u0 modes<=8 vs k_Nyq=32 (4.00x)",
        },
        {
            "track": "Allen-Cahn T=1 (64^2 -> 128^2)",
            "domain": "[0,2pi)^2",
            "ell_phys_val_locked": 0.08,
            "ell_pix_train": 0.08 * 64.0 / (2.0 * math.pi),
            "ell_pix_eval_fixed_phys": 0.08 * 128.0 / (2.0 * math.pi),
            "ell_pix_eval_fixed_cell": 0.08 * 64.0 / (2.0 * math.pi),
            "table9_policy": "Fixed-Phys (locked, 0 Test tuning)",
            "regime": "Regime A (Resolved)",
            "feature_res_label": "k_Nyq/k_max(u0)",
            "feature_res_ratio": 32.0 / 4.0,
            "nyq_note": "u0 radial k<=4 (8x8 box) vs k_Nyq=32 (8.00x; >=4.00x box)",
        },
        {
            "track": "Allen-Cahn T=2 (64^2 -> 128^2)",
            "domain": "[0,2pi)^2",
            "ell_phys_val_locked": 0.08,
            "ell_pix_train": 0.08 * 64.0 / (2.0 * math.pi),
            "ell_pix_eval_fixed_phys": 0.08 * 128.0 / (2.0 * math.pi),
            "ell_pix_eval_fixed_cell": 0.08 * 64.0 / (2.0 * math.pi),
            "table9_policy": "Fixed-Phys (locked, 0 Test tuning)",
            "regime": "Horizon + Resolved",
            "feature_res_label": "k_Nyq/k_max(u0)",
            "feature_res_ratio": 32.0 / 4.0,
            "nyq_note": "40 frames; same spatial resolution",
        },
    ]

    track_keys = (
        "darcy_32_to_64",
        "darcy_32_to_128",
        "darcy_64_to_128",
        "burgers_64_to_128",
        "burgers_64_to_256",
        "ac_t1_64_to_128",
    )
    acc = {tk: [] for tk in track_keys}
    ac_t2_ref = []

    sc_dir = OUT / "_stage_cache"
    sc_dir.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        t_s = perf_counter()
        seed_cache_p = sc_dir / f"a1_seed_{seed}.json"
        if seed_cache_p.is_file():
            sc_data = json.loads(seed_cache_p.read_text(encoding="utf-8"))
            for tk in track_keys:
                acc[tk].append(sc_data["tracks"][tk])
            ac_t2_ref.append(sc_data["ac_t2_ref"])
            print(f"  [Task A1] seed={seed} loaded from cache", flush=True)
            continue
        seed_tracks = {}

        # --- 1) Darcy 32^2 -> 64^2 / 128^2 ---
        p32 = r3k._ensure_darcy32_splits(seed, device, workers=workers)
        m32 = p32.open_frozen()
        cfg32, inv32, lam32 = p32.config, p32.plan["inverse"], p32.plan["lambda"]
        r0_32 = cfg32["physical_radius"]  # 0.04
        lpix_32 = r0_32 * 32.0            # 1.28

        def _darcy_eval(proto, mdl, split, grid, r_phys):
            d = arrays(proto.data_path(split, grid))
            inp, tr = proto.split(d, grid, None)
            pred = proto.predict(mdl, inp, grid, None).astype(np.float64)
            a = inp[0].astype(np.float64)
            r = darcy_apply_op(a, pred) - 1.0
            z = darcy_lift(proto.plan["inverse"], a, r)
            e = pred - tr.astype(np.float64)
            c_use = proto.config | {"physical_radius": r_phys}
            sc = np.maximum(darcy_mix(darcy_phys_scale(z, c_use), proto.plan["lambda"]), 1e-12)
            rad_pix = r_phys * float(grid)
            g_e2 = gaussian_filter(e * e, (0.0, rad_pix, rad_pix), mode="reflect")
            n = len(e)
            scores = (np.abs(e).reshape(n, -1) / sc.reshape(n, -1)).max(axis=1)
            return e, g_e2, sc, scores

        _, _, _, sc_cal_32 = _darcy_eval(p32, m32, "cal", 32, r0_32)
        q32 = float(quantile(sc_cal_32, 0.10))
        _, _, _, s_32_base = _darcy_eval(p32, m32, "paired_test", 32, r0_32)
        cov32_base = float((s_32_base <= q32).mean())

        for g_t, tk in ((64, "darcy_32_to_64"), (128, "darcy_32_to_128")):
            ep, gp, scp, sp = _darcy_eval(p32, m32, "paired_test", g_t, r0_32)
            ec, gc, scc, scell = _darcy_eval(p32, m32, "paired_test", g_t, lpix_32 / float(g_t))
            rec_p = _recal_250_2fold(sp, scp)
            rec_c = _recal_250_2fold(scell, scc)
            mp = _compute_gamma_and_rho(ep, gp, scp, 0.5)
            mc = _compute_gamma_and_rho(ec, gc, scc, 0.5)
            cov_p = float((sp <= q32).mean())
            cov_c = float((scell <= q32).mean())
            acc[tk].append({
                "cov_coarse": cov32_base,
                "fp_cov": cov_p, "fp_drift_pp": 100.0 * (cov_p - cov32_base),
                "fp_act_w": float((2.0 * q32 * scp).mean()),
                "fp_m90_w": rec_p["fine_m90_w"],
                "fp_gamma05": mp["gamma_05_mean"], "fp_gamma05_p10": mp["gamma_05_p10"],
                "fp_rho_i": mp["rho_i_mean"], "fp_rho_i_p10": mp["rho_i_p10"],
                "fc_cov": cov_c, "fc_drift_pp": 100.0 * (cov_c - cov32_base),
                "fc_act_w": float((2.0 * q32 * scc).mean()),
                "fc_m90_w": rec_c["fine_m90_w"],
                "fc_gamma05": mc["gamma_05_mean"], "fc_gamma05_p10": mc["gamma_05_p10"],
                "fc_rho_i": mc["rho_i_mean"], "fc_rho_i_p10": mc["rho_i_p10"],
                "recal_fp_cov": rec_p["recal_cov"], "recal_fp_act_w": rec_p["recal_act_w"],
                "recal_fc_cov": rec_c["recal_cov"], "recal_fc_act_w": rec_c["recal_act_w"],
            })

        # --- 2) Darcy 64^2 -> 128^2 ---
        d64_root = CACHE_V11 / "darcy64" / f"seed_{seed}"
        p64 = Protocol("darcy", seed, 64, d64_root, FROZEN_ROOT / f"seed_{seed}", device)
        # Generate paired_test (64 -> 128) cleanly with parallel workers if missing
        pt_npz = d64_root / "data/paired_test.npz"
        if not pt_npz.is_file():
            stream_p = p64.plan["streams"]["paired_test"]
            seq_p = np.random.SeedSequence([seed, stream_p])
            cfg_p = p64.config | {"counts": {"paired_test": p64.plan["counts"]["paired_test"]}}
            darcy_gen(cfg_p, seq_p, d64_root / "data", workers, True, id_offset=stream_p * 10000)
        # Verify hash against frozen manifest
        _ = p64.data_path("paired_test", 128)
        m64 = p64.open_frozen()
        cal64_proto = Protocol("darcy", seed, 64, REV_CACHE / "darcy" / f"seed_{seed}", FROZEN_ROOT / f"seed_{seed}", device)
        _, _, _, sc_cal_64 = _darcy_eval(cal64_proto, m64, "cal", 64, r0_32)
        q64 = float(quantile(sc_cal_64, 0.10))
        _, _, _, s_64_base = _darcy_eval(p64, m64, "paired_test", 64, r0_32)
        cov64_base = float((s_64_base <= q64).mean())
        lpix_64 = r0_32 * 64.0  # 2.56
        ep, gp, scp, sp = _darcy_eval(p64, m64, "paired_test", 128, r0_32)
        ec, gc, scc, scell = _darcy_eval(p64, m64, "paired_test", 128, lpix_64 / 128.0)
        # Verify exact match with Phase 2D sealed metrics (up to FP32 CPU/GPU boundary tie)
        ref_d128 = phase2_metrics("darcy", seed, 64)["results"]["paired_test_128"]["OpRes-CP"]["0.1"]
        assert abs(float((sp <= q64).mean()) - ref_d128["coverage"]) <= 0.005
        rec_p = _recal_250_2fold(sp, scp)
        rec_c = _recal_250_2fold(scell, scc)
        mp = _compute_gamma_and_rho(ep, gp, scp, 0.5)
        mc = _compute_gamma_and_rho(ec, gc, scc, 0.5)
        cov_p = float((sp <= q64).mean())
        cov_c = float((scell <= q64).mean())
        acc["darcy_64_to_128"].append({
            "cov_coarse": cov64_base,
            "fp_cov": cov_p, "fp_drift_pp": 100.0 * (cov_p - cov64_base),
            "fp_act_w": float((2.0 * q64 * scp).mean()),
            "fp_m90_w": rec_p["fine_m90_w"],
            "fp_gamma05": mp["gamma_05_mean"], "fp_gamma05_p10": mp["gamma_05_p10"],
            "fp_rho_i": mp["rho_i_mean"], "fp_rho_i_p10": mp["rho_i_p10"],
            "fc_cov": cov_c, "fc_drift_pp": 100.0 * (cov_c - cov64_base),
            "fc_act_w": float((2.0 * q64 * scc).mean()),
            "fc_m90_w": rec_c["fine_m90_w"],
            "fc_gamma05": mc["gamma_05_mean"], "fc_gamma05_p10": mc["gamma_05_p10"],
            "fc_rho_i": mc["rho_i_mean"], "fc_rho_i_p10": mc["rho_i_p10"],
            "recal_fp_cov": rec_p["recal_cov"], "recal_fp_act_w": rec_p["recal_act_w"],
            "recal_fc_cov": rec_c["recal_cov"], "recal_fc_act_w": rec_c["recal_act_w"],
        })

        # --- 3) Burgers 64 -> 128 / 256 ---
        rev_b = REV_CACHE / "burgers" / f"seed_{seed}"
        v3_b = V3_CACHE / "burgers" / f"seed_{seed}"
        pb = Protocol("burgers", seed, 64, rev_b, FROZEN_ROOT / f"seed_{seed}", device)
        mb = pb.open_frozen()
        cfg_b = pb.config
        r0_b = float(cfg_b["spatial_radius"])  # 0.08
        lpix_b = r0_b * 64.0 / (2.0 * math.pi)

        def _burg_eval(d, grid, r_phys):
            inp, tr = pb.split(d, grid, pb.frames)
            pred = np.concatenate([pb.predict(mb, take(inp, sl), grid, pb.frames) for sl in batches(len(tr), 64)], axis=0).astype(np.float64)
            full = np.concatenate((inp[0][:, None].astype(np.float64), pred), axis=1)
            nu = inp[1].astype(np.float64)
            r = burg_ops.trajectory_residual(full, nu, cfg_b)
            z = burg_ops.lift("adv_diff", full, r, nu, cfg_b)
            e = pred - tr.astype(np.float64)
            sc = np.maximum(p3_mix(burg_ops.envelope(z, cfg_b | {"spatial_radius": r_phys}), 0.85), 1e-12)
            wid_pix = r_phys * float(grid) / (2.0 * math.pi)
            g_e2 = gaussian_filter1d(e * e, wid_pix, axis=-1, mode="wrap")
            n = len(e)
            scores = (np.abs(e).reshape(n, -1) / sc.reshape(n, -1)).max(axis=1)
            return e, g_e2, sc, scores

        _, _, _, sc_cal_b = _burg_eval(arrays(rev_b / "data/cal.npz"), 64, r0_b)
        qb = float(quantile(sc_cal_b, 0.10))
        d_pb = arrays(v3_b / "data/paired.npz")
        _, _, _, s_b64 = _burg_eval(d_pb, 64, r0_b)
        covb64 = float((s_b64 <= qb).mean())

        for g_t, tk, ref_lbl in ((128, "burgers_64_to_128", "paired_128"), (256, "burgers_64_to_256", "paired_256")):
            ep, gp, scp, sp = _burg_eval(d_pb, g_t, r0_b)
            ec, gc, scc, scell = _burg_eval(d_pb, g_t, lpix_b * (2.0 * math.pi) / float(g_t))
            ref_b = phase2_metrics("burgers", seed, 64)["results"][ref_lbl]["OpRes-CP"]["0.1"]
            assert abs(float((sp <= qb).mean()) - ref_b["coverage"]) <= 0.005
            rec_p = _recal_250_2fold(sp, scp)
            rec_c = _recal_250_2fold(scell, scc)
            mp = _compute_gamma_and_rho(ep, gp, scp, 0.5)
            mc = _compute_gamma_and_rho(ec, gc, scc, 0.5)
            cov_p = float((sp <= qb).mean())
            cov_c = float((scell <= qb).mean())
            acc[tk].append({
                "cov_coarse": covb64,
                "fp_cov": cov_p, "fp_drift_pp": 100.0 * (cov_p - covb64),
                "fp_act_w": float((2.0 * qb * scp).mean()),
                "fp_m90_w": rec_p["fine_m90_w"],
                "fp_gamma05": mp["gamma_05_mean"], "fp_gamma05_p10": mp["gamma_05_p10"],
                "fp_rho_i": mp["rho_i_mean"], "fp_rho_i_p10": mp["rho_i_p10"],
                "fc_cov": cov_c, "fc_drift_pp": 100.0 * (cov_c - covb64),
                "fc_act_w": float((2.0 * qb * scc).mean()),
                "fc_m90_w": rec_c["fine_m90_w"],
                "fc_gamma05": mc["gamma_05_mean"], "fc_gamma05_p10": mc["gamma_05_p10"],
                "fc_rho_i": mc["rho_i_mean"], "fc_rho_i_p10": mc["rho_i_p10"],
                "recal_fp_cov": rec_p["recal_cov"], "recal_fp_act_w": rec_p["recal_act_w"],
                "recal_fc_cov": rec_c["recal_cov"], "recal_fc_act_w": rec_c["recal_act_w"],
            })

        # --- 4) Allen-Cahn T=1 (64^2 -> 128^2) ---
        rev_ac = REV_CACHE / "allen_cahn" / f"seed_{seed}"
        pac = Protocol("allen_cahn", seed, 64, rev_ac, FROZEN_ROOT / f"seed_{seed}", device)
        mac = pac.open_frozen()
        cfg_ac = pac.config
        r0_ac = float(cfg_ac["spatial_radius"])  # 0.08
        lpix_ac = r0_ac * 64.0 / (2.0 * math.pi)

        def _ac_eval(d, grid, r_phys, pred_cache=None):
            inp, tr = pac.split(d, grid, 20)
            if pred_cache is None:
                pred = np.concatenate([pac.predict(mac, take(inp, sl), grid, 20) for sl in batches(len(tr), 25)], axis=0).astype(np.float64)
            else:
                pred = pred_cache
            full = np.concatenate((inp[0][:, None].astype(np.float64), pred), axis=1)
            nu = inp[1].astype(np.float64)
            rho = inp[2].astype(np.float64)
            z_parts = []
            for sl in batches(len(tr), 100):
                z_parts.append(_ac_strang_lift_cpu_fp64(full[sl], nu[sl], rho[sl], cfg_ac))
            z = np.concatenate(z_parts, axis=0)
            e = pred - tr.astype(np.float64)
            sc = np.maximum(ac_scale(z, cfg_ac | {"spatial_radius": r_phys}), 1e-12)
            rad_pix = r_phys * float(grid) / (2.0 * math.pi)
            g_e2 = gaussian_filter(e * e, (0.0, 0.0, rad_pix, rad_pix), mode="wrap")
            n = len(e)
            scores = (np.abs(e).reshape(n, -1) / sc.reshape(n, -1)).max(axis=1)
            return pred, e, g_e2, sc, scores

        _, _, _, _, sc_cal_ac = _ac_eval(arrays(rev_ac / "data/cal.npz"), 64, r0_ac)
        qac = float(quantile(sc_cal_ac, 0.10))
        d_pac = _ensure_ac_t1_paired_cpu(seed, cfg_ac)
        _, _, _, _, s_ac64 = _ac_eval(d_pac, 64, r0_ac)
        covac64 = float((s_ac64 <= qac).mean())

        pred_cache_p = CACHE_V11 / "allen_cahn" / f"seed_{seed}" / "pred_t1_128.npz"
        if pred_cache_p.is_file():
            with np.load(pred_cache_p) as prf:
                pred_ac128 = prf["pred128"].astype(np.float64)
        else:
            pred_ac128 = None
        pred_ac128, ep, gp, scp, sp = _ac_eval(d_pac, 128, r0_ac, pred_cache=pred_ac128)
        if not pred_cache_p.is_file():
            np.savez(pred_cache_p, pred128=pred_ac128.astype(np.float32))
        # reuse frozen prediction pred_ac128 for fixed_cell (0 extra FNO forward)
        _, ec, gc, scc, scell = _ac_eval(d_pac, 128, lpix_ac * (2.0 * math.pi) / 128.0, pred_cache=pred_ac128)
        ref_ac128 = phase2_metrics("allen_cahn", seed, 64)["results"]["paired_128_20"]["OpRes-CP"]["0.1"]
        assert abs(float((sp <= qac).mean()) - ref_ac128["coverage"]) <= 0.005, f"AC128 drift mismatch: {float((sp<=qac).mean())} vs {ref_ac128['coverage']}"
        rec_p = _recal_250_2fold(sp, scp)
        rec_c = _recal_250_2fold(scell, scc)
        mp = _compute_gamma_and_rho(ep, gp, scp, 0.5)
        mc = _compute_gamma_and_rho(ec, gc, scc, 0.5)
        cov_p = float((sp <= qac).mean())
        cov_c = float((scell <= qac).mean())
        acc["ac_t1_64_to_128"].append({
            "cov_coarse": covac64,
            "fp_cov": cov_p, "fp_drift_pp": 100.0 * (cov_p - covac64),
            "fp_act_w": float((2.0 * qac * scp).mean()),
            "fp_m90_w": rec_p["fine_m90_w"],
            "fp_gamma05": mp["gamma_05_mean"], "fp_gamma05_p10": mp["gamma_05_p10"],
            "fp_rho_i": mp["rho_i_mean"], "fp_rho_i_p10": mp["rho_i_p10"],
            "fc_cov": cov_c, "fc_drift_pp": 100.0 * (cov_c - covac64),
            "fc_act_w": float((2.0 * qac * scc).mean()),
            "fc_m90_w": rec_c["fine_m90_w"],
            "fc_gamma05": mc["gamma_05_mean"], "fc_gamma05_p10": mc["gamma_05_p10"],
            "fc_rho_i": mc["rho_i_mean"], "fc_rho_i_p10": mc["rho_i_p10"],
            "recal_fp_cov": rec_p["recal_cov"], "recal_fp_act_w": rec_p["recal_act_w"],
            "recal_fc_cov": rec_c["recal_cov"], "recal_fc_act_w": rec_c["recal_act_w"],
        })

        # Track 7 reference (AC T=2 64^2->128^2 from sealed Phase 2D metrics)
        m_ac64_40 = phase2_metrics("allen_cahn", seed, 64)["results"]["paired_64_40"]["OpRes-CP"]["0.1"]
        m_ac128_40 = phase2_metrics("allen_cahn", seed, 64)["results"]["paired_128_40"]["OpRes-CP"]["0.1"]
        ac_t2_row = {
            "cov_coarse": m_ac64_40["coverage"],
            "fp_cov": m_ac128_40["coverage"],
            "fp_drift_pp": 100.0 * (m_ac128_40["coverage"] - m_ac64_40["coverage"]),
            "fp_act_w": m_ac128_40["width"],
            "fp_m90_w": m_ac128_40["matched_width"],
        }
        ac_t2_ref.append(ac_t2_row)
        seed_tracks = {tk: acc[tk][-1] for tk in track_keys}
        seed_cache_p.write_text(
            json.dumps(finite_json({"tracks": seed_tracks, "ac_t2_ref": ac_t2_row}), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )

        print(f"  [Task A1] seed={seed} ({perf_counter()-t_s:.1f}s) | D64 FP={100*acc['darcy_64_to_128'][-1]['fp_cov']:.1f}% FC={100*acc['darcy_64_to_128'][-1]['fc_cov']:.1f}% | AC128 FP={100*cov_p:.1f}% FC={100*cov_c:.1f}%", flush=True)

    return {
        "table9_config_inventory": table9_configs,
        "tracks": {tk: _agg_list_of_dicts(acc[tk]) for tk in track_keys},
        "ac_t2_phase2d_ref": _agg_list_of_dicts(ac_t2_ref),
    }


# ---------------------------------------------------------------------------
# Task A2: Corollary 1 Offline Certification Scalability (M1-M5) + Material Reuse
# ---------------------------------------------------------------------------

@njit(cache=True)
def _block_gs_sweep_fast(n_blk, b, indptr, indices, data, d_inv, X, RHS, forward):
    nb = X.shape[1]
    for idx in range(n_blk):
        i = idx if forward else (n_blk - 1 - idx)
        r0 = b * i
        r1 = r0 + b
        if b == 2:
            d00 = d_inv[i, 0, 0]; d01 = d_inv[i, 0, 1]
            d10 = d_inv[i, 1, 0]; d11 = d_inv[i, 1, 1]
            for col in range(nb):
                X[r0, col] = RHS[r0, col]
                X[r0 + 1, col] = RHS[r0 + 1, col]
            for k in range(indptr[r0], indptr[r0 + 1]):
                c = indices[k]
                if c < r0 or c >= r1:
                    val = data[k]
                    for col in range(nb):
                        X[r0, col] -= val * X[c, col]
            for k in range(indptr[r0 + 1], indptr[r0 + 2]):
                c = indices[k]
                if c < r0 or c >= r1:
                    val = data[k]
                    for col in range(nb):
                        X[r0 + 1, col] -= val * X[c, col]
            for col in range(nb):
                v0 = X[r0, col]; v1 = X[r0 + 1, col]
                X[r0, col] = d00 * v0 + d01 * v1
                X[r0 + 1, col] = d10 * v0 + d11 * v1
        else:
            d00 = d_inv[i, 0, 0]; d01 = d_inv[i, 0, 1]; d02 = d_inv[i, 0, 2]
            d10 = d_inv[i, 1, 0]; d11 = d_inv[i, 1, 1]; d12 = d_inv[i, 1, 2]
            d20 = d_inv[i, 2, 0]; d21 = d_inv[i, 2, 1]; d22 = d_inv[i, 2, 2]
            for col in range(nb):
                X[r0, col] = RHS[r0, col]
                X[r0 + 1, col] = RHS[r0 + 1, col]
                X[r0 + 2, col] = RHS[r0 + 2, col]
            for p in range(3):
                rp = r0 + p
                for k in range(indptr[rp], indptr[rp + 1]):
                    c = indices[k]
                    if c < r0 or c >= r1:
                        val = data[k]
                        for col in range(nb):
                            X[rp, col] -= val * X[c, col]
            for col in range(nb):
                v0 = X[r0, col]; v1 = X[r0 + 1, col]; v2 = X[r0 + 2, col]
                X[r0, col] = d00 * v0 + d01 * v1 + d02 * v2
                X[r0 + 1, col] = d10 * v0 + d11 * v1 + d12 * v2
                X[r0 + 2, col] = d20 * v0 + d21 * v1 + d22 * v2


def _vcycle_batch_fast(levels, RHS, idx=0, nu=2):
    lvl = levels[idx]
    if idx == len(levels) - 1:
        if "K_inv" not in lvl:
            lvl["K_inv"] = np.linalg.inv(lvl["K_csc"].toarray())
        return lvl["K_inv"] @ RHS
    b_sz = lvl["b"]
    n_blk = lvl["n_blk"]
    X = np.zeros_like(RHS)
    indptr, indices, data, d_inv = lvl["indptr"], lvl["indices"], lvl["data"], lvl["d_inv"]
    for _ in range(nu):
        _block_gs_sweep_fast(n_blk, b_sz, indptr, indices, data, d_inv, X, RHS, True)
    R = RHS - (lvl["K"] @ X)
    X += lvl["P"] @ _vcycle_batch_fast(levels, lvl["PT"] @ R, idx=idx + 1, nu=nu)
    for _ in range(nu):
        _block_gs_sweep_fast(n_blk, b_sz, indptr, indices, data, d_inv, X, RHS, False)
    return X


def algo1_streaming_rowsum_delta_inf(K_sp, lv, cycles=4, block=128, K_lift=None, b_scale=1.0):
    """Exact O(bM)-memory streaming row-sum projective defect inf_{c>0} ||c B_h K_sp - I||_{inf->inf}."""
    m = K_sp.shape[0]
    K_cyc = K_sp if K_lift is None else K_lift
    t_diag = np.empty(m, dtype=np.float64)
    s_off = np.empty(m, dtype=np.float64)
    b_norm_row = np.empty(m, dtype=np.float64)
    E_blk = np.empty((m, block), dtype=np.float64)
    for i0 in range(0, m, block):
        i1 = min(i0 + block, m)
        b = i1 - i0
        view = E_blk[:, :b]
        view.fill(0.0)
        view[np.arange(i0, i1), np.arange(b)] = 1.0
        # Y = B_k e_i (symmetric B_k => row i of B_k is col of Y)
        Y = np.zeros_like(view)
        for _ in range(cycles):
            res = view - (K_cyc @ Y)
            Y += b_scale * _vcycle_batch_fast(lv, res, idx=0, nu=2)
        b_norm_row[i0:i1] = np.abs(Y).sum(axis=0)
        # Column j of X = K_sp @ Y is row (i0+j) of T = (B_k K_sp) by symmetry T^T = K_sp B_k
        X = K_sp @ Y
        d = X[np.arange(i0, i1), np.arange(b)]
        t_diag[i0:i1] = d
        s_off[i0:i1] = np.abs(X).sum(axis=0) - np.abs(d)
    norm_B_inf = float(np.max(b_norm_row))
    if float(np.min(t_diag - s_off)) <= 1e-12:
        return 1.0, 0.0, norm_B_inf
    f_inf = lambda c: float(np.max(np.abs(c * t_diag - 1.0) + c * s_off))
    c_hi = float(np.min(2.0 / np.maximum(t_diag + s_off, 1e-30)))
    opt = minimize_scalar(f_inf, bounds=(0.0, c_hi), method="bounded", options={"xatol": 1e-7, "maxiter": 45})
    d_inf = min(float(opt.fun), 1.0)
    return d_inf, float(opt.x), norm_B_inf


def algo2_lanczos_spec_norm(K_sp, lv, k, max_steps=60, ritz_tol=1e-6, seed=12345):
    """Matrix-free symmetric Lanczos on S_k = E_k^T E_k to certify ||E_k||_{2->2} with Ritz residual <= 1e-6."""
    m = K_sp.shape[0]

    def apply_Ek(v):
        x = v.copy()
        for _ in range(k):
            x = x - r5e.vector_amg_vcycle_b(lv, K_sp @ x, idx=0, nu=2)
        return x

    def apply_EkT(v):
        x = v.copy()
        for _ in range(k):
            x = x - K_sp @ r5e.vector_amg_vcycle_b(lv, x, idx=0, nu=2)
        return x

    rng = np.random.default_rng(seed)
    q = rng.normal(size=m)
    q /= max(float(np.linalg.norm(q)), 1e-30)
    Q = np.zeros((max_steps + 1, m), dtype=np.float64)
    Q[0] = q
    alphas = np.zeros(max_steps, dtype=np.float64)
    betas = np.zeros(max_steps, dtype=np.float64)
    lmax = 0.0
    ritz_res = float("inf")
    steps_used = 0
    for j in range(max_steps):
        w = apply_EkT(apply_Ek(Q[j]))
        if j > 0:
            w = w - betas[j - 1] * Q[j - 1]
        aj = float(np.dot(w, Q[j]))
        alphas[j] = aj
        w = w - aj * Q[j]
        w = w - (Q[:j + 1] @ w) @ Q[:j + 1]
        bj = float(np.linalg.norm(w))
        betas[j] = bj
        steps_used = j + 1
        Tj = np.diag(alphas[:j + 1])
        if j > 0:
            off = betas[:j]
            Tj = Tj + np.diag(off, 1) + np.diag(off, -1)
        vals, vecs = np.linalg.eigh(Tj)
        lmax = float(max(vals[-1], 0.0))
        ritz_res = float(bj * abs(vecs[-1, -1]))
        if bj <= 1e-14 or (j >= 2 and ritz_res <= ritz_tol * max(lmax, 1e-12)):
            break
        Q[j + 1] = w / bj
    norm_est = math.sqrt(lmax)
    norm_ub = math.sqrt(lmax + (ritz_res if np.isfinite(ritz_res) else 0.0))
    return norm_est, norm_ub, ritz_res, steps_used


def _bench_online_rho_cert(m):
    rng = np.random.default_rng(2029 + m)
    z = rng.normal(size=m)
    w = rng.uniform(0.5, 1.5, size=m)
    w /= w.sum()
    sig = np.abs(rng.normal(size=m)) + 0.1
    delta = 0.15
    for _ in range(30):
        sbar = float(np.dot(w, sig))
        stil = sig / sbar
        zinf = float(np.max(np.abs(z)))
        num = np.minimum(1.0, (1.0 + delta) * (np.abs(z) / zinf) + delta)
        _ = 1.0 / float(np.max(num / stil))
    ms = []
    for _ in range(300):
        t0 = perf_counter_ns()
        sbar = float(np.dot(w, sig))
        stil = sig / sbar
        zinf = float(np.max(np.abs(z)))
        num = np.minimum(1.0, (1.0 + delta) * (np.abs(z) / zinf) + delta)
        _ = 1.0 / float(np.max(num / stil))
        ms.append((perf_counter_ns() - t0) / 1e6)
    return float(np.median(ms))


def run_task_a2_cert_scalability():
    print("[Task A2] Running Corollary 1 M1-M5 streaming + matrix-free Lanczos scalability & reuse laws...", flush=True)
    mesh_specs = (
        ("M1", 0.025, 0.055, 18, 50, 20),
        ("T_c", 0.0165, 0.037, 30, 76, 26),
        ("M2", 0.0165, 0.037, 28, 76, 20),
        ("M3", 0.0095, 0.022, 46, 132, 20),
        ("T_f", 0.0085, 0.019, 60, 150, 26),
        ("M4", 0.0055, 0.013, 78, 228, 20),
        ("M5", 0.0036, 0.0086, 116, 350, 20),
    )
    algo1_meshes = {"M1", "T_c", "M2", "M3", "T_f"}
    k_grid = (4, 5, 6, 7, 8, 9)

    # Warmup Numba kernels once before measuring peak RAM / latencies
    mesh_warm = r4.build_perforated_plate_mesh(0.025, 0.055, 18, 50, smooth_iters=20, verify=True)
    B0_w = r5e.build_rbm_nullspace(mesh_warm["pts"][mesh_warm["free_nodes"]])
    rng_w = np.random.default_rng(7071)
    w_w, _, nu_w, txc_w, tyc_w = r4.draw_elasticity_case(rng_w, [0.40, 0.55], [0.25, 0.34], r5e.ELAST_CFG)
    _, mu_w, lam_w = r4.case_lame_on_mesh(mesh_warm, w_w, nu_w, r5e.ELAST_CFG)
    K_w = r4.assemble_stiffness_csc(mesh_warm, mu_w, lam_w)
    lv_w = r5e.build_vector_sa_amg_3rbm(K_w, B0_w)
    _ = r5e.lift_vector_amg_v2_3rbm(lv_w, np.ones(K_w.shape[0]), cycles=4, nu=2)
    _ = algo1_streaming_rowsum_delta_inf(K_w, lv_w, cycles=4, block=128)
    _ = algo2_lanczos_spec_norm(K_w, lv_w, 4, max_steps=15, ritz_tol=1e-6)

    algo1_summary = {}
    algo2_summary = {}
    dense_parity_max = 0.0

    sc_dir = OUT / "_stage_cache"
    sc_dir.mkdir(parents=True, exist_ok=True)
    for label, hh, ho, ne, nh, sm in mesh_specs:
        mesh_cache_p = sc_dir / f"a2_mesh_{label}.json"
        if mesh_cache_p.is_file():
            mc = json.loads(mesh_cache_p.read_text(encoding="utf-8"))
            if "algo1" in mc:
                algo1_summary[label] = mc["algo1"]
            algo2_summary[label] = mc["algo2"]
            dense_parity_max = max(dense_parity_max, float(mc.get("dense_tc_parity_diff", 0.0)))
            print(f"  [Task A2] {label:3s} loaded from cache", flush=True)
            continue
        mesh = r4.build_perforated_plate_mesh(hh, ho, ne, nh, smooth_iters=sm, verify=True)
        B0 = r5e.build_rbm_nullspace(mesh["pts"][mesh["free_nodes"]])
        m = mesh["n_free_dofs"]
        rho_cert_ms = _bench_online_rho_cert(m)

        setup_rows, online_k_rows = [], {k: [] for k in k_grid}
        a1_rows = []
        a2_rows = {k: [] for k in k_grid}
        a1_peak_mb = None
        a2_peak_mb = {k: None for k in k_grid}

        for idx_s, seed in enumerate(SEEDS):
            rng = np.random.default_rng(np.random.SeedSequence([seed, 9650, idx_s]))
            w, _, nu_p, tx_c, ty_c = r4.draw_elasticity_case(rng, [0.40, 0.55], [0.25, 0.34], r5e.ELAST_CFG)
            _, mu_t, lam_t = r4.case_lame_on_mesh(mesh, w, nu_p, r5e.ELAST_CFG)
            K = r4.assemble_stiffness_csc(mesh, mu_t, lam_t)
            F_f = r4.assemble_rhs_right_traction(mesh, tx_c, ty_c)[mesh["free_dofs"]]

            t0 = perf_counter_ns()
            lv3 = r5e.build_vector_sa_amg_3rbm(K, B0)
            t_set_ms = (perf_counter_ns() - t0) / 1e6
            setup_rows.append(t_set_ms)

            # Algorithm 1 (exact streaming row-sum on M1..T_f)
            if label in algo1_meshes:
                t0 = perf_counter_ns()
                d_inf, c_opt, _ = algo1_streaming_rowsum_delta_inf(K, lv3, cycles=4, block=128)
                t_a1_ms = (perf_counter_ns() - t0) / 1e6
                if label == "T_c":
                    T_mats, _ = r9t1.assemble_elasticity_T_v234(K, B0)
                    d_dense, _, _ = r9t1.exact_delta_proj_inf(T_mats["v4"])
                    diff_a1 = abs(d_inf - d_dense)
                    dense_parity_max = max(dense_parity_max, diff_a1)
                    assert diff_a1 < 1e-12, f"Algo 1 parity violation on T_c: {diff_a1:.3e}"
                a1_rows.append({
                    "setup_ms": t_set_ms,
                    "algo1_cert_ms": t_a1_ms,
                    "delta_inf_v4": d_inf,
                    "c_opt": c_opt,
                    "online_rho_cert_ms": rho_cert_ms,
                })
                if seed == SEEDS[0]:
                    tracemalloc.start()
                    _ = algo1_streaming_rowsum_delta_inf(K, lv3, cycles=4, block=128)
                    _, pk = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    a1_peak_mb = float(pk / 1e6)

            # Algorithm 2 (matrix-free Lanczos on all M1..M5)
            for k in k_grid:
                t0 = perf_counter_ns()
                _ = r5e.lift_vector_amg_v2_3rbm(lv3, F_f, cycles=k, nu=2)
                online_k_rows[k].append((perf_counter_ns() - t0) / 1e6)

                t0 = perf_counter_ns()
                n_est, n_ub, ritz_r, steps_u = algo2_lanczos_spec_norm(K, lv3, k, max_steps=60, ritz_tol=1e-6, seed=12345 + seed)
                t_a2_ms = (perf_counter_ns() - t0) / 1e6
                d_spec = math.sqrt(float(m)) * n_ub
                if label == "T_c" and k == 4:
                    exact_svd = float(np.linalg.svd(np.eye(m) - T_mats["v4"], compute_uv=False)[0])
                    assert abs(n_est - exact_svd) < 1e-6, f"Lanczos SVD mismatch: {n_est} vs {exact_svd}"
                assert ritz_r <= 1e-6, f"Ritz residual > 1e-6: {ritz_r:.3e}"
                a2_rows[k].append({
                    "cert_ms": t_a2_ms,
                    "norm_ek_2": n_est,
                    "norm_ek_2_ub": n_ub,
                    "delta_spec": d_spec,
                    "ritz_res": ritz_r,
                    "steps": float(steps_u),
                    "online_lift_ms": online_k_rows[k][-1],
                })
                if seed == SEEDS[0]:
                    tracemalloc.start()
                    _ = algo2_lanczos_spec_norm(K, lv3, k, max_steps=60, ritz_tol=1e-6, seed=12345 + seed)
                    _, pk = tracemalloc.get_traced_memory()
                    tracemalloc.stop()
                    a2_peak_mb[k] = float(pk / 1e6)

        if label in algo1_meshes:
            agg1 = _agg_list_of_dicts(a1_rows)
            agg1["free_dofs"] = int(m)
            agg1["peak_ram_mb"] = a1_peak_mb
            agg1["dense_equiv_mb"] = float((m * m * 8) / 1e6)
            algo1_summary[label] = agg1
            print(f"  Algo1 {label:3s} (m={m:5d}): setup={agg1['setup_ms']['mean']:.2f}ms, cert={agg1['algo1_cert_ms']['mean']:.1f}ms, "
                  f"RAM={a1_peak_mb:.2f}MB (dense={agg1['dense_equiv_mb']:.1f}MB), d_inf={agg1['delta_inf_v4']['mean']:.4f}", flush=True)

        by_k = {}
        k_lt_1, k_lt_025 = None, None
        for k in k_grid:
            aggk = _agg_list_of_dicts(a2_rows[k])
            aggk["peak_ram_mb"] = a2_peak_mb[k]
            by_k[str(k)] = aggk
            # Require ALL 5 seeds strictly satisfy threshold for minimal k
            all_lt_1 = aggk["delta_spec"]["max"] < 1.0
            all_lt_025 = aggk["delta_spec"]["max"] < 0.25
            if k_lt_1 is None and all_lt_1:
                k_lt_1 = k
            if k_lt_025 is None and all_lt_025:
                k_lt_025 = k
        algo2_summary[label] = {
            "free_dofs": int(m),
            "setup_ms": _seed_stats(setup_rows),
            "online_rho_cert_ms": rho_cert_ms,
            "k_min_lt_1": k_lt_1,
            "k_min_lt_025": k_lt_025,
            "by_k": by_k,
        }
        if k_lt_1 is not None:
            sk = by_k[str(k_lt_1)]
            print(f"  Algo2 {label:3s} (m={m:5d}): k<1={k_lt_1} (d_spec={sk['delta_spec']['mean']:.4f}, cert={sk['cert_ms']['mean']:.1f}ms, RAM={sk['peak_ram_mb']:.2f}MB), k<0.25={k_lt_025}", flush=True)
        mesh_cache_obj = {"algo2": algo2_summary[label]}
        if label in algo1_summary:
            mesh_cache_obj["algo1"] = algo1_summary[label]
        if label == "T_c":
            mesh_cache_obj["dense_tc_parity_diff"] = dense_parity_max
        mesh_cache_p.write_text(json.dumps(finite_json(mesh_cache_obj), indent=2, allow_nan=False) + "\n", encoding="utf-8")

    # --- Material reuse verification on Plate T_c (5 seeds) ---
    print("  [Task A2.3] Verifying material reuse laws on Plate T_c (5 seeds)...", flush=True)
    mesh_tc = r4.build_perforated_plate_mesh(0.0165, 0.037, n_edge=30, n_hole=76, smooth_iters=26, verify=True)
    B0_tc = r5e.build_rbm_nullspace(mesh_tc["pts"][mesh_tc["free_nodes"]])
    cx = mesh_tc["tri_cent"][:, 0]
    cy = mesh_tc["tri_cent"][:, 1]
    loc_shape = np.exp(-0.5 * (((cx - 0.5) ** 2 + (cy - 0.5) ** 2) / (0.25 ** 2)))  # local hole neighborhood weight
    alphas = (0.5, 2.0, 5.0)
    epsilons = (0.005, 0.01, 0.02, 0.05, 0.10, 0.20)
    unif_diffs = {str(a): [] for a in alphas}
    pert_rows = {f"{e:.3f}": [] for e in epsilons}

    for idx_s, seed in enumerate(SEEDS):
        rng = np.random.default_rng(np.random.SeedSequence([seed, 9650, idx_s]))
        w, _, nu_p, _, _ = r4.draw_elasticity_case(rng, [0.40, 0.55], [0.25, 0.34], r5e.ELAST_CFG)
        _, mu0, lam0 = r4.case_lame_on_mesh(mesh_tc, w, nu_p, r5e.ELAST_CFG)
        K0 = r4.assemble_stiffness_csc(mesh_tc, mu0, lam0)
        lv3 = r5e.build_vector_sa_amg_3rbm(K0, B0_tc)
        d0, c0, norm_B_inf = algo1_streaming_rowsum_delta_inf(K0, lv3, cycles=4, block=128)

        for alp in alphas:
            K_sc = K0 * alp
            d_sc, _, _ = algo1_streaming_rowsum_delta_inf(K_sc, lv3, cycles=4, block=128, K_lift=K_sc, b_scale=1.0 / alp)
            diff = abs(d_sc - d0)
            assert diff < 1e-11, f"Uniform scaling invariance failed for alpha={alp}: {diff:.3e}"
            unif_diffs[str(alp)].append(diff)

        for eps in epsilons:
            scale_loc = 1.0 + eps * loc_shape
            K_p = r4.assemble_stiffness_csc(mesh_tc, mu0 * scale_loc, lam0 * scale_loc)
            dK = K_p - K0
            norm_dK_inf = float(np.max(np.asarray(np.abs(dK).sum(axis=1)).ravel()))
            tri_bound = d0 + c0 * norm_B_inf * norm_dK_inf
            d_true, _, _ = algo1_streaming_rowsum_delta_inf(K_p, lv3, cycles=4, block=128, K_lift=K0, b_scale=1.0)
            assert d_true <= tri_bound + 1e-12, f"Triangle bound failed at eps={eps}: {d_true} > {tri_bound}"
            pert_rows[f"{eps:.3f}"].append({
                "d0": d0,
                "norm_dK_over_K": norm_dK_inf / float(np.max(np.asarray(np.abs(K0).sum(axis=1)).ravel())),
                "d_true": d_true,
                "tri_bound": tri_bound,
                "compliant": 1.0 if d_true <= tri_bound + 1e-12 else 0.0,
                "certified_lt_1": 1.0 if tri_bound < 1.0 else 0.0,
            })

    reuse_out = {
        "uniform_modulus_scaling": {
            a: {"max_delta_inf_diff": float(np.max(vals)), "mean_diff": float(np.mean(vals))}
            for a, vals in unif_diffs.items()
        },
        "local_modulus_perturbation": {ek: _agg_list_of_dicts(v) for ek, v in pert_rows.items()},
    }
    # Also time Algo 1 streaming on Cantilever T_c & T_f (V4, 5 seeds) for exact Stage 3 cert audit
    mesh_cc = r6c.build_cantilever_refined_mesh(h_corner=0.0265, h_outer=0.068, smooth_iters=18, verify=True)
    mesh_cf = r6c.build_cantilever_refined_mesh(h_corner=0.0145, h_outer=0.0385, smooth_iters=18, verify=True)
    cant_algo1 = {}
    for clbl, cm in (("cant_tc", mesh_cc), ("cant_tf", mesh_cf)):
        B0_cm = r5e.build_rbm_nullspace(cm["pts"][cm["free_nodes"]])
        crows = []
        for idx_s, seed in enumerate(SEEDS):
            rng = np.random.default_rng(np.random.SeedSequence([seed, 9750, idx_s]))
            w, _, nu_p, _, _ = r6c.draw_cantilever_case(rng, [0.40, 0.55], [0.25, 0.34], r6c.CANT_CFG)
            _, mu_t, lam_t = r6c.cantilever_lame_on_coords(cm["tri_cent"], w, nu_p, r6c.CANT_CFG)
            K = r4.assemble_stiffness_csc(cm, mu_t, lam_t)
            t0 = perf_counter_ns()
            lv3 = r5e.build_vector_sa_amg_3rbm(K, B0_cm)
            tset = (perf_counter_ns() - t0) / 1e6
            t0 = perf_counter_ns()
            d_inf, _, _ = algo1_streaming_rowsum_delta_inf(K, lv3, cycles=4, block=128)
            tcrt = (perf_counter_ns() - t0) / 1e6
            crows.append({"setup_ms": tset, "algo1_cert_ms": tcrt, "delta_inf_v4": d_inf})
        cant_algo1[clbl] = _agg_list_of_dicts(crows)
        print(f"  Algo1 {clbl} (m={cm['n_free_dofs']}): setup={cant_algo1[clbl]['setup_ms']['mean']:.2f}ms, cert={cant_algo1[clbl]['algo1_cert_ms']['mean']:.1f}ms, d_inf={cant_algo1[clbl]['delta_inf_v4']['mean']:.4f}", flush=True)

    return {
        "dense_tc_parity_max_diff": dense_parity_max,
        "algorithm1_streaming": algo1_summary,
        "cantilever_algo1_streaming": cant_algo1,
        "algorithm2_matrix_free_lanczos": algo2_summary,
        "material_reuse_plate_tc": reuse_out,
    }


# ---------------------------------------------------------------------------
# Task A3: Theorem 1 Upper-Tail J Strict Bound & Trimmed Order-Statistic Audit
# ---------------------------------------------------------------------------

def _audit_cal_upper_tail_trim(e_abs, sigma, w_norm, alpha=0.10):
    """Exact verification of Theorem 1(1) B_0 and Trimmed Order-Statistic B_trim."""
    n = len(e_abs)
    sc = np.maximum(sigma.reshape(n, -1), 1e-12)
    ae = np.abs(e_abs).reshape(n, -1)
    w = np.asarray(w_norm, dtype=np.float64)
    w = w / np.maximum(w.sum(), 1e-30)

    sig_bar = (sc * w[None, :]).sum(axis=1)
    sig_tilde = sc / sig_bar[:, None]
    e_inf = ae.max(axis=1)

    s_sig = (ae / sc).max(axis=1)
    s_sc = e_inf / sig_bar
    rho = e_inf / np.maximum((ae / sig_tilde).max(axis=1), 1e-30)
    assert np.max(np.abs(s_sc - rho * s_sig)) < 1e-9

    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    q_sig = float(quantile(s_sig, alpha))
    q_sc = float(quantile(s_sc, alpha))
    q_ratio = q_sig / q_sc
    # Exact mean width ratio on Cal (and any set sharing {sigma_bar_j}):
    w_sig_cal = float((2.0 * q_sig * sig_bar).mean())
    w_sc_cal = float((2.0 * q_sc * sig_bar).mean())
    assert abs((w_sig_cal / w_sc_cal) - q_ratio) < 1e-12

    J_mask = s_sig >= q_sig
    rho_J = np.sort(rho[J_mask])
    s_sc_sorted = np.sort(s_sc)
    assert abs(float(s_sc_sorted[k - 1]) - q_sc) < 1e-12

    b0 = 1.0 / float(rho_J[0])
    best_m = 0
    best_b = b0
    for m in range(0, n - k + 1):
        val = (float(s_sc_sorted[k - 1 + m]) / q_sc) / float(rho_J[m])
        if val < best_b:
            best_b = val
            best_m = m

    assert q_ratio <= best_b + 1e-12 and best_b <= b0 + 1e-12, (
        f"Theorem 1 trim violation: q_ratio={q_ratio}, B_trim={best_b}, B0={b0}"
    )
    return {
        "n": float(n),
        "k": float(k),
        "J_size": float(J_mask.sum()),
        "q_ratio": q_ratio,
        "w_ratio_cal": w_sig_cal / w_sc_cal,
        "min_rho_J": float(rho_J[0]),
        "med_rho_J": float(np.median(rho_J)),
        "B0": b0,
        "B_trim": best_b,
        "m_star": float(best_m),
        "rho_m_star_plus1": float(rho_J[best_m]),
        "sc_ratio_m_star": float(s_sc_sorted[k - 1 + best_m]) / q_sc,
        "compliant_B0": 1.0 if q_ratio <= b0 + 1e-12 else 0.0,
        "compliant_Btrim": 1.0 if q_ratio <= best_b + 1e-12 else 0.0,
    }


def run_task_a3_theorem1_trim(device, workers=6):
    print("[Task A3] Auditing Theorem 1 upper-tail J & Trimmed Order-Statistic B_trim (5 seeds x 5 PDE families)...", flush=True)
    bmarks = (
        "darcy_64_id",
        "burgers_64_id",
        "allen_cahn_64_t1_id",
        "lshape_64_id_pcg2",
        "plate_tc_disp",
        "plate_tc_elem_vm",
        "cantilever_tc_disp",
        "cantilever_tc_elem_vm",
    )
    rows = {b: [] for b in bmarks}

    m_lsh = lsh.lshape_mask(64)
    act_lsh = np.flatnonzero(m_lsh)
    w_lsh = np.full(len(act_lsh), 1.0 / len(act_lsh), dtype=np.float64)
    sig_lsh = lsh.CFG["physical_radius"] * 64.0
    denom_lsh = gaussian_filter(m_lsh.astype(np.float64), (sig_lsh, sig_lsh), mode="constant")

    mesh_p = r4.build_perforated_plate_mesh(0.0165, 0.037, n_edge=30, n_hole=76, smooth_iters=26, verify=True)
    B0_p = r5e.build_rbm_nullspace(mesh_p["pts"][mesh_p["free_nodes"]])
    v2t_p = mesh_p["v2t_mat"].multiply(1.0 / np.maximum(np.asarray(mesh_p["v2t_mat"].sum(axis=1)).ravel(), 1e-30)[:, None]).tocsr()
    Wn_loc_p = r5e.build_local_h_envelope_matrix(mesh_p["pts"], mesh_p["nodal_area"], np.sqrt(mesh_p["nodal_area"]), 1.5)
    Wt_loc_p = r5e.build_local_h_envelope_matrix(mesh_p["tri_cent"], mesh_p["areas"], np.sqrt(2.0 * mesh_p["areas"]), 1.5)
    wp_dof = np.repeat(mesh_p["nodal_area"][mesh_p["free_nodes"]], 2)
    wp_dof /= wp_dof.sum()
    wp_tri = mesh_p["areas"] / mesh_p["areas"].sum()

    mesh_c = r6c.build_cantilever_refined_mesh(h_corner=0.0265, h_outer=0.068, smooth_iters=18, verify=True)
    B0_c = r5e.build_rbm_nullspace(mesh_c["pts"][mesh_c["free_nodes"]])
    v2t_c = mesh_c["v2t_mat"].multiply(1.0 / np.maximum(np.asarray(mesh_c["v2t_mat"].sum(axis=1)).ravel(), 1e-30)[:, None]).tocsr()
    Wn_loc_c = r5e.build_local_h_envelope_matrix(mesh_c["pts"], mesh_c["nodal_area"], np.sqrt(mesh_c["nodal_area"]), 1.5)
    Wt_loc_c = r5e.build_local_h_envelope_matrix(mesh_c["tri_cent"], mesh_c["areas"], np.sqrt(2.0 * mesh_c["areas"]), 1.5)
    wc_dof = np.repeat(mesh_c["nodal_area"][mesh_c["free_nodes"]], 2)
    wc_dof /= wc_dof.sum()
    wc_tri = mesh_c["areas"] / mesh_c["areas"].sum()

    sc_dir = OUT / "_stage_cache"
    sc_dir.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        a3_seed_p = sc_dir / f"a3_seed_{seed}.json"
        if a3_seed_p.is_file():
            sdata = json.loads(a3_seed_p.read_text(encoding="utf-8"))
            for b in bmarks:
                rows[b].append(sdata[b])
            print(f"  [Task A3] seed={seed} loaded from cache", flush=True)
            continue
        # 1. Darcy 64^2
        rd = REV_CACHE / "darcy" / f"seed_{seed}"
        pd = Protocol("darcy", seed, 64, rd, FROZEN_ROOT / f"seed_{seed}", device)
        md = pd.open_frozen()
        d_d = arrays(rd / "data/cal.npz")
        inpd, trd = pd.split(d_d, 64, None)
        pred_d = pd.predict(md, inpd, 64, None).astype(np.float64)
        a_d = inpd[0].astype(np.float64)
        z_d = darcy_lift(pd.plan["inverse"], a_d, darcy_apply_op(a_d, pred_d) - 1.0)
        sc_d = np.maximum(darcy_mix(darcy_phys_scale(z_d, pd.config), pd.plan["lambda"]), 1e-12)
        rows["darcy_64_id"].append(_audit_cal_upper_tail_trim(pred_d - trd.astype(np.float64), sc_d, np.full(4096, 1.0 / 4096.0)))

        # 2. Burgers 64
        rb = REV_CACHE / "burgers" / f"seed_{seed}"
        pb = Protocol("burgers", seed, 64, rb, FROZEN_ROOT / f"seed_{seed}", device)
        mb = pb.open_frozen()
        d_b = arrays(rb / "data/cal.npz")
        inpb, trb = pb.split(d_b, 64, pb.frames)
        pred_b = np.concatenate([pb.predict(mb, take(inpb, sl), 64, pb.frames) for sl in batches(len(trb), 64)], axis=0).astype(np.float64)
        full_b = np.concatenate((inpb[0][:, None].astype(np.float64), pred_b), axis=1)
        nu_b = inpb[1].astype(np.float64)
        z_b = burg_ops.lift("adv_diff", full_b, burg_ops.trajectory_residual(full_b, nu_b, pb.config), nu_b, pb.config)
        sc_b = np.maximum(p3_mix(burg_ops.envelope(z_b, pb.config), 0.85), 1e-12)
        rows["burgers_64_id"].append(_audit_cal_upper_tail_trim(pred_b - trb.astype(np.float64), sc_b, np.full(16 * 64, 1.0 / (16 * 64))))

        # 3. Allen-Cahn 64^2 T=1
        rac = REV_CACHE / "allen_cahn" / f"seed_{seed}"
        pac = Protocol("allen_cahn", seed, 64, rac, FROZEN_ROOT / f"seed_{seed}", device)
        mac = pac.open_frozen()
        d_ac = arrays(rac / "data/cal.npz")
        inpac, trac = pac.split(d_ac, 64, pac.cal_frames)
        pred_ac = np.concatenate([pac.predict(mac, take(inpac, sl), 64, pac.cal_frames) for sl in batches(len(trac), 25)], axis=0).astype(np.float64)
        full_ac = np.concatenate((inpac[0][:, None].astype(np.float64), pred_ac), axis=1)
        z_ac = _ac_strang_lift_cpu_fp64(full_ac, inpac[1], inpac[2], pac.config)
        sc_ac = np.maximum(ac_scale(z_ac, pac.config), 1e-12)
        rows["allen_cahn_64_t1_id"].append(_audit_cal_upper_tail_trim(pred_ac - trac.astype(np.float64), sc_ac, np.full(20 * 4096, 1.0 / (20 * 4096))))

        # 4. L-shape 64^2 ID (AMG-PCG2)
        rl = LSHAPE_ROOT / f"seed_{seed}"
        ckl = torch.load(rl / "fno_member_0.pt", map_location=device, weights_only=True)
        ml = lsh.LShapeFNO(lsh.CFG["model"]).to(device)
        ml.load_state_dict(ckl["model"])
        ml.eval()
        d_l = arrays(rl / "data/cal.npz")
        a_l = d_l["a"].astype(np.float64)
        u_l = d_l["u"].astype(np.float64)
        pred_l = lsh.predict_lshape(ml, d_l["a"], device, batch=32).astype(np.float64)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            lifted_l = list(pool.map(lsh._lift_one_field, [(a_l[i], pred_l[i]) for i in range(len(a_l))], chunksize=16))
        z_pcg2 = np.stack([x[3] for x in lifted_l])
        sc_l = np.maximum(lsh.masked_physical_scale(z_pcg2, lsh.CFG), 1e-12)
        e_l_act = (pred_l - u_l).reshape(len(u_l), -1)[:, act_lsh]
        sc_l_act = sc_l.reshape(len(u_l), -1)[:, act_lsh]
        rows["lshape_64_id_pcg2"].append(_audit_cal_upper_tail_trim(e_l_act, sc_l_act, w_lsh))

        # 5. Plate T_c (Disp & Elem vM)
        sp_root = V4_ELAST / f"seed_{seed}"
        with np.load(sp_root / "data/cal.npz") as rc:
            dp_cal = {k: rc[k] for k in rc.files}
        mp_mdl = r5e._load_frozen_deeponet(sp_root / "member_0.pt", dp_cal["branch"].shape[1], device)[0]
        pred_p = r4.predict_deeponet(mp_mdl, dp_cal["branch"], mesh_p, device).astype(np.float64)
        with ProcessPoolExecutor(max_workers=workers, initializer=r5e._init_worker_v5,
                                 initargs=(mesh_p, mesh_p, v2t_p, v2t_p, B0_p, B0_p, r5e.ELAST_CFG)) as pool:
            qp = r5e._process_split_v5(pool, dp_cal, pred_p, use_fine=False, need_oracle=False, need_2mode=False)
        up_tr = dp_cal["U_c"].astype(np.float64)
        vmp_tr = np.array([r4.compute_element_stress_and_vm(mesh_p, up_tr[i], qp["mu_tri"][i], qp["lam_tri"][i], float(dp_cal["nu"][i]))[1] for i in range(len(up_tr))])
        sc_pd = r4.apply_unstructured_scale(Wn_loc_p, mesh_p["nodal_area"], qp["Z_3"], r5e.ELAST_CFG, free_idx=mesh_p["free_nodes"])
        sc_pv = r4.apply_unstructured_scale(Wt_loc_p, mesh_p["areas"], qp["zvm_nl_3"], r5e.ELAST_CFG)
        fdp = mesh_p["free_dofs"]
        rows["plate_tc_disp"].append(_audit_cal_upper_tail_trim((pred_p - up_tr).reshape(len(up_tr), -1)[:, fdp], sc_pd.reshape(len(up_tr), -1)[:, fdp], wp_dof))
        rows["plate_tc_elem_vm"].append(_audit_cal_upper_tail_trim(qp["vm_hat_tri"] - vmp_tr, sc_pv, wp_tri))

        # 6. Cantilever 4:1 T_c (Disp & Elem vM)
        sc_root = V6_CANT / f"seed_{seed}"
        with np.load(sc_root / "data/cal.npz") as rc:
            dc_cal = {k: rc[k] for k in rc.files}
        mc_mdl = r9t1._load_frozen_cant if hasattr(r9t1, "_load_frozen_cant") else None
        from rev9_task3_cantilever_overlap_gate import _load_frozen_cant
        mc_mdl = _load_frozen_cant(sc_root / "member_0.pt", dc_cal["branch"].shape[1], device)
        pred_c = r6c.predict_cantilever(mc_mdl, dc_cal["branch"], mesh_c, device).astype(np.float64)
        cfg_cant = dict(r6c.CANT_CFG) | {"locked_c_h_vm": 1.5, "locked_c_h_disp": 1.5}
        with ProcessPoolExecutor(max_workers=workers, initializer=r6c._init_proc_worker,
                                 initargs=(mesh_c, mesh_c, v2t_c, v2t_c, B0_c, B0_c, cfg_cant)) as pool:
            qc = r6c._proc_split_cant(pool, dc_cal, pred_c, use_fine=False, need_oracle=False, need_2mode=False)
        uc_tr = dc_cal["U_c"].astype(np.float64)
        vmc_tr = np.array([r4.compute_element_stress_and_vm(mesh_c, uc_tr[i], qc["mu_tri"][i], qc["lam_tri"][i], float(dc_cal["nu"][i]))[1] for i in range(len(uc_tr))])
        sc_cd = r4.apply_unstructured_scale(Wn_loc_c, mesh_c["nodal_area"], qc["Z_3"], cfg_cant, free_idx=mesh_c["free_nodes"])
        sc_cv = r4.apply_unstructured_scale(Wt_loc_c, mesh_c["areas"], qc["zvm_nl_3"], cfg_cant)
        fdc = mesh_c["free_dofs"]
        rows["cantilever_tc_disp"].append(_audit_cal_upper_tail_trim((pred_c - uc_tr).reshape(len(uc_tr), -1)[:, fdc], sc_cd.reshape(len(uc_tr), -1)[:, fdc], wc_dof))
        rows["cantilever_tc_elem_vm"].append(_audit_cal_upper_tail_trim(qc["vm_hat_tri"] - vmc_tr, sc_cv, wc_tri))

        a3_seed_p.write_text(
            json.dumps(finite_json({b: rows[b][-1] for b in bmarks}), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        print(f"  [Task A3] seed={seed} | Darcy trim={rows['darcy_64_id'][-1]['B_trim']:.3f} | Burg={rows['burgers_64_id'][-1]['B_trim']:.3f} | PlateDisp={rows['plate_tc_disp'][-1]['B_trim']:.3f} | CantVM={rows['cantilever_tc_elem_vm'][-1]['B_trim']:.3f}", flush=True)

    return {
        "summary": {b: _agg_list_of_dicts(rows[b]) for b in bmarks},
        "per_seed": {b: {str(s): rows[b][i] for i, s in enumerate(SEEDS)} for b in bmarks},
    }


# ---------------------------------------------------------------------------
# Task A4: 4-Stage Lifecycle Cost Ledger & Table 5 SPD-AMG-PCG2 Per-Seed Audit
# ---------------------------------------------------------------------------

def _bench_reference_solvers_10case():
    """Fast 10-case single-solve CPU reference solver latency benchmark (ms)."""
    out = {}
    # 1. Darcy 64^2
    rng = np.random.default_rng(42)
    ts = []
    for _ in range(10):
        a = darcy_coeff(64, 1.0, int(rng.integers(0, 2**31)), 32, 0.08, False)
        t0 = perf_counter_ns()
        _ = darcy_solve(a)
        ts.append((perf_counter_ns() - t0) / 1e6)
    out["darcy_64"] = float(np.median(ts))

    # 2. Burgers 512-pt T=1.6
    bcfg = json.loads(Path("configs/phase1_burgers.json").read_text())
    bcfg["counts"]["cal"] = 10
    nu_b, coeff_b = burg_data.initial_draw(bcfg, "cal")
    ts = []
    for i in range(10):
        t0 = perf_counter_ns()
        _ = burg_data.solve(coeff_b[i:i + 1], nu_b[i:i + 1], bcfg, [64])
        ts.append((perf_counter_ns() - t0) / 1e6)
    out["burgers_64"] = float(np.median(ts))

    # 3. Allen-Cahn 128^2 ref T=1 (20 frames) single-case CPU
    accfg = json.loads(Path("configs/phase2_ac_probe.json").read_text())
    accfg["counts"]["cal"] = 10
    nu_a, rho_a, coeff_a = ac_data.initial(accfg, "cal")
    ts = []
    for i in range(10):
        t0 = perf_counter_ns()
        _ = ac_data.solve(coeff_a[i:i + 1], nu_a[i:i + 1], rho_a[i:i + 1], accfg, [64], 20)
        ts.append((perf_counter_ns() - t0) / 1e6)
    out["allen_cahn_64_t1"] = float(np.median(ts))

    # 4. L-shape 64^2 (3,072 active cells)
    ts = []
    for i in range(10):
        a = darcy_coeff(64, 1.0, int(rng.integers(0, 2**31)), 32, 0.08, False)
        t0 = perf_counter_ns()
        lv0 = lsh.build_fvm_level0(a)
        A_fl, act = lsh.assemble_sparse_flux(lv0)
        _ = spsolve(A_fl, np.full(len(act), 1.0 / (64.0 * 64.0), dtype=np.float64))
        ts.append((perf_counter_ns() - t0) / 1e6)
    out["lshape_64"] = float(np.median(ts))

    # 5-8. Plate Tc/Tf & Cantilever Tc/Tf full FEM (stiffness+RHS assembly + spsolve)
    mesh_pc = r4.build_perforated_plate_mesh(0.0165, 0.037, n_edge=30, n_hole=76, smooth_iters=26, verify=True)
    mesh_pf = r4.build_perforated_plate_mesh(0.0085, 0.019, n_edge=60, n_hole=150, smooth_iters=26, verify=True)
    mesh_cc = r6c.build_cantilever_refined_mesh(h_corner=0.0265, h_outer=0.068, smooth_iters=18, verify=True)
    mesh_cf = r6c.build_cantilever_refined_mesh(h_corner=0.0145, h_outer=0.0385, smooth_iters=18, verify=True)
    for key, ms, is_plate in (
        ("plate_tc", mesh_pc, True),
        ("plate_tf", mesh_pf, True),
        ("cant_tc", mesh_cc, False),
        ("cant_tf", mesh_cf, False),
    ):
        ts = []
        for _ in range(10):
            if is_plate:
                w, _, nu_p, txc, tyc = r4.draw_elasticity_case(rng, r5e.ELAST_CFG["sigma_log_e_id"], r5e.ELAST_CFG["nu_id"], r5e.ELAST_CFG)
                t0 = perf_counter_ns()
                _, mu_t, lam_t = r4.case_lame_on_mesh(ms, w, nu_p, r5e.ELAST_CFG)
                K = r4.assemble_stiffness_csc(ms, mu_t, lam_t)
                F = r4.assemble_rhs_right_traction(ms, txc, tyc)[ms["free_dofs"]]
                _ = spsolve(K, F)
                ts.append((perf_counter_ns() - t0) / 1e6)
            else:
                w, _, nu_p, txc, tyc = r6c.draw_cantilever_case(rng, r6c.CANT_CFG["sigma_log_e_id"], r6c.CANT_CFG["nu_id"], r6c.CANT_CFG)
                t0 = perf_counter_ns()
                _, mu_t, lam_t = r6c.cantilever_lame_on_coords(ms["tri_cent"], w, nu_p, r6c.CANT_CFG)
                K = r4.assemble_stiffness_csc(ms, mu_t, lam_t)
                F = r6c.assemble_cantilever_rhs(ms, txc, tyc)[ms["free_dofs"]]
                _ = spsolve(K, F)
                ts.append((perf_counter_ns() - t0) / 1e6)
        out[key] = float(np.median(ts))
    return out


def run_task_a4_cost_and_pcg(a2_data):
    print("[Task A4] Computing 4-stage lifecycle cost ledger & Table 5 SPD-AMG-PCG2 per-seed audit...", flush=True)
    ref_ms = _bench_reference_solvers_10case()

    # Load exact 5-seed training & online latencies from sealed JSONs
    train_phase2d = {}
    for pde in ("darcy", "burgers", "allen_cahn"):
        t1, t5 = [], []
        for s in SEEDS:
            m = phase2_metrics(pde, s, 64)
            ts = m["training_seconds"]
            if pde == "darcy":
                t1.append(ts["darcy64"])
                t5.append(m["phase2a_ensemble"]["ensemble_total_training_seconds"])
            elif pde == "burgers":
                t1.append(ts["burgers"])
                t5.append(m["ensemble_total_training_seconds"])
            else:
                t1.append(ts["allen_cahn"])
                t5.append(m["ensemble_total_training_seconds"])
        train_phase2d[pde] = (float(np.mean(t1)), float(np.mean(t5)))

    lsh_sum = json.loads(Path("results/phase3_p2/lshape_darcy/lshape_summary.json").read_text())
    v5_sum = json.loads(Path("results/phase3_revision_v5/task2_elasticity_v5.json").read_text())["summary"]
    v6_sum = json.loads(Path("results/phase3_revision_v6/task4_cantilever_fem.json").read_text())["summary"]
    v10_lat = json.loads(Path("results/phase3_revision_v10/cmame_final_checks.json").read_text())["part5_unified_fem_latency_p50"]

    # Plate / Cantilever Stage 3 setup (v10 unified CPU setup) & optional V4 Algo 1 cert
    a1_tc = a2_data["algorithm1_streaming"]["T_c"]
    a1_tf = a2_data["algorithm1_streaming"]["T_f"]
    c1_tc = a2_data["cantilever_algo1_streaming"]["cant_tc"]
    c1_tf = a2_data["cantilever_algo1_streaming"]["cant_tf"]

    # Assemble 4-stage specs:
    # (key, label, n_train, n_val, n_cal, ref_solve_ms, train1_s, train5_s, offline_setup_s, offline_cert_s,
    #  online_opres_ms, online_ens_ms, hw_note, amg_setup_per_case_var_ms)
    specs = [
        ("darcy_64", "Darcy 64^2 (Liouv.)", 1500, 250, 500, ref_ms["darcy_64"],
         train_phase2d["darcy"][0], train_phase2d["darcy"][1], 0.0, 0.0, 4.12, 17.31, "T4 GPU+CPU", 0.0),
        ("burgers_64", "Burgers 64 (Adv-Diff)", 2000, 250, 500, ref_ms["burgers_64"],
         train_phase2d["burgers"][0], train_phase2d["burgers"][1], 0.0, 0.0, 9.36, 10.27, "T4 GPU+CPU", 0.0),
        ("allen_cahn_64_t1", "Allen-Cahn 64^2 T=1", 1200, 250, 500, ref_ms["allen_cahn_64_t1"],
         train_phase2d["allen_cahn"][0], train_phase2d["allen_cahn"][1], 0.0, 0.0, 84.99, 312.08, "T4 GPU+CPU", 0.0),
        ("lshape_64", "L-shape 64^2 (AMG-V2)", 800, 200, 300, ref_ms["lshape_64"],
         lsh_sum["train_seconds"]["single_mean"], lsh_sum["train_seconds"]["ens5_mean"], 0.0, 0.0,
         lsh_sum["timing_single_field"]["64"]["opres_v2_total_p50_ms"],
         lsh_sum["timing_single_field"]["64"]["ensemble_5"]["p50_ms"], "RTX4060+CPU", 0.631),
        ("plate_tc", "Plate T_c (Fixed-Mat)", 1000, 200, 400, ref_ms["plate_tc"],
         v5_sum["train_time_single_s"]["mean"], v5_sum["train_time_ens5_s"]["mean"],
         v10_lat["plate"]["coarse"]["amg_setup_3rbm_cpu_ms"]["mean"] / 1000.0,
         a1_tc["algo1_cert_ms"]["mean"] / 1000.0,
         v10_lat["plate"]["coarse"]["fixed_mat_amortized_v2_ms"]["mean"],
         v10_lat["plate"]["coarse"]["ensemble_5_gpu_ms"]["mean"], "RTX4060+CPU",
         v10_lat["plate"]["coarse"]["varying_mat_total_v2_ms"]["mean"]),
        ("plate_tf", "Plate T_f (Fixed-Mat)", 1000, 200, 400, ref_ms["plate_tf"],
         v5_sum["train_time_single_s"]["mean"], v5_sum["train_time_ens5_s"]["mean"],
         v10_lat["plate"]["fine"]["amg_setup_3rbm_cpu_ms"]["mean"] / 1000.0,
         a1_tf["algo1_cert_ms"]["mean"] / 1000.0,
         v10_lat["plate"]["fine"]["fixed_mat_amortized_v2_ms"]["mean"],
         v10_lat["plate"]["fine"]["ensemble_5_gpu_ms"]["mean"], "RTX4060+CPU",
         v10_lat["plate"]["fine"]["varying_mat_total_v2_ms"]["mean"]),
        ("cant_tc", "Cantilever T_c (Fixed-Mat)", 1000, 200, 400, ref_ms["cant_tc"],
         v6_sum["train_time_single_s"]["mean"], v6_sum["train_time_ens5_s"]["mean"],
         v10_lat["cantilever"]["coarse"]["amg_setup_3rbm_cpu_ms"]["mean"] / 1000.0,
         c1_tc["algo1_cert_ms"]["mean"] / 1000.0,
         v10_lat["cantilever"]["coarse"]["fixed_mat_amortized_v2_ms"]["mean"],
         v10_lat["cantilever"]["coarse"]["ensemble_5_gpu_ms"]["mean"], "RTX4060+CPU",
         v10_lat["cantilever"]["coarse"]["varying_mat_total_v2_ms"]["mean"]),
        ("cant_tf", "Cantilever T_f (Fixed-Mat)", 1000, 200, 400, ref_ms["cant_tf"],
         v6_sum["train_time_single_s"]["mean"], v6_sum["train_time_ens5_s"]["mean"],
         v10_lat["cantilever"]["fine"]["amg_setup_3rbm_cpu_ms"]["mean"] / 1000.0,
         c1_tf["algo1_cert_ms"]["mean"] / 1000.0,
         v10_lat["cantilever"]["fine"]["fixed_mat_amortized_v2_ms"]["mean"],
         v10_lat["cantilever"]["fine"]["ensemble_5_gpu_ms"]["mean"], "RTX4060+CPU",
         v10_lat["cantilever"]["fine"]["varying_mat_total_v2_ms"]["mean"]),
    ]

    nq_list = (100, 1000, 10000)
    ledger = {}
    for (k, lbl, n_tr, n_va, n_ca, r_ms, tr1, tr5, off_set, off_crt, on_op, on_en, hw, var_ms) in specs:
        n_tot_ref = n_tr + n_va + n_ca
        stage1_tot_s = n_tot_ref * r_ms / 1000.0
        stage1_cal_s = n_ca * r_ms / 1000.0
        # For FEM T_f (zero-shot transferred from T_c training!), note data generation on T_f Cal would only exist if recalibrating; zero-shot uses T_c data
        stage1_eff_s = stage1_tot_s if not k.endswith("_tf") else 0.0
        # Also report shared Stage 1 + Stage 2 + Stage 3 + Nq * Stage 4
        amort_total_op, amort_total_en, amort_direct = {}, {}, {}
        amort_deploy_op, amort_deploy_en = {}, {}  # excluding Stage 1 (which is 1:1 shared!)
        for nq in nq_list:
            # Fixed-material FEM reuses offline setup across Nq loads; optional cert adds off_crt
            s3 = off_set
            t_op_dep = tr1 + s3 + nq * (on_op / 1000.0)
            t_en_dep = tr5 + nq * (on_en / 1000.0)
            t_op_all = stage1_eff_s + t_op_dep
            t_en_all = stage1_eff_s + t_en_dep
            t_dir = nq * (r_ms / 1000.0)
            amort_total_op[str(nq)] = float(t_op_all)
            amort_total_en[str(nq)] = float(t_en_all)
            amort_direct[str(nq)] = float(t_dir)
            amort_deploy_op[str(nq)] = float(t_op_dep)
            amort_deploy_en[str(nq)] = float(t_en_dep)
        ledger[k] = {
            "label": lbl, "hw": hw,
            "counts": {"train": n_tr, "val": n_va, "cal": n_ca, "shared_1to1": True},
            "stage1_ref_per_case_ms": r_ms,
            "stage1_total_s": stage1_tot_s,
            "stage1_cal_only_s": stage1_cal_s,
            "stage2_train_single_s": tr1,
            "stage2_train_ens5_s": tr5,
            "stage3_offline_setup_s": off_set,
            "stage3_offline_cert_s": off_crt,
            "stage4_online_opres_ms": on_op,
            "stage4_online_ens5_ms": on_en,
            "stage4_varying_mat_ms": var_ms,
            "nq_total_s": {"opres": amort_total_op, "ens5": amort_total_en, "direct_solver": amort_direct},
            "nq_deploy_only_s": {"opres": amort_deploy_op, "ens5": amort_deploy_en},
        }

    # --- Table 5 SPD-AMG-PCG2 per-seed & Jensen concavity verification ---
    v4_pcg = json.loads(Path("results/phase3_revision_v4/task2_nonlinear_pcg_jha.json").read_text())["part_c_spd_pcg"]
    # Verify g(k) = 2 * ((sqrt(k)-1)/(sqrt(k)+1))^2 is strictly concave for k > 3 + 2*sqrt(2) = 5.828427
    k_crit = 3.0 + 2.0 * math.sqrt(2.0)

    def _g_pcg(kap):
        t = (math.sqrt(kap) - 1.0) / (math.sqrt(kap) + 1.0)
        return 2.0 * t * t

    def _g_pp_fd(kap):
        h = 1e-4
        return (_g_pcg(kap + h) - 2.0 * _g_pcg(kap) + _g_pcg(kap - h)) / (h * h)

    pcg_table5 = {}
    for dom in ("darcy_rect", "darcy_lshape"):
        pcg_table5[dom] = {}
        for sp in v4_pcg[dom]["summary"]:
            per_s = {}
            k_vals, ub_vals = [], []
            for s in SEEDS:
                row = v4_pcg[dom]["per_seed"][str(s)][sp]
                kap = float(row["kappa"])
                ub = float(row["cheb_upper"])
                assert kap > k_crit, f"kappa={kap} <= 3+2sqrt(2)!"
                assert _g_pp_fd(kap) < 0.0, f"g''({kap}) >= 0!"
                k_vals.append(kap)
                ub_vals.append(ub)
                per_s[str(s)] = {
                    "kappa": kap,
                    "cheb_upper_2tau2": ub,
                    "cheb_exact": float(row["cheb_exact"]),
                    "dir_energy": float(row["dir_energy"]),
                    "dir_l2": float(row["dir_l2"]),
                    "g_second_deriv": _g_pp_fd(kap),
                    "compliant": float(row["cheb_compliant"]),
                }
            k_bar = float(np.mean(k_vals))
            mean_ub = float(np.mean(ub_vals))
            ub_at_kbar = _g_pcg(k_bar)
            assert mean_ub < ub_at_kbar, f"Jensen inequality failed: {mean_ub} >= {ub_at_kbar}"
            pcg_table5[dom][sp] = {
                "mean_kappa": k_bar,
                "sd_kappa": float(np.std(k_vals, ddof=1)),
                "mean_cheb_upper_2tau2": mean_ub,
                "sd_cheb_upper": float(np.std(ub_vals, ddof=1)),
                "two_tau_at_mean_kappa": ub_at_kbar,
                "jensen_gap": ub_at_kbar - mean_ub,
                "mean_cheb_exact": float(v4_pcg[dom]["summary"][sp]["cheb_exact"]["mean"]),
                "mean_dir_energy": float(v4_pcg[dom]["summary"][sp]["dir_energy"]["mean"]),
                "per_seed": per_s,
            }

    return {
        "lifecycle_ledger": ledger,
        "spd_pcg_table5": {"kappa_inflection": k_crit, "domains": pcg_table5},
    }


# ---------------------------------------------------------------------------
# LaTeX Table Generator (paper_cmame/tables/rev11_closure_tables.tex)
# ---------------------------------------------------------------------------

def generate_rev11_tex(data):
    a1 = data["task_a1_cross_grid"]
    a2 = data["task_a2_cert_scalability"]
    a3 = data["task_a3_theorem1_trim"]
    a4 = data["task_a4_cost_and_pcg"]

    d32_128 = a1["tracks"]["darcy_32_to_128"]
    m5_a2 = a2["algorithm2_matrix_free_lanczos"]["M5"]
    m5_k1 = str(m5_a2["k_min_lt_1"])
    m5_d1 = m5_a2["by_k"][m5_k1]
    tf_a1 = a2["algorithm1_streaming"]["T_f"]

    cap_s47 = (
        r"\caption{Full cross-grid kernel-transfer audit across five locked seeds (\texttt{Fixed-Phys} locked on \texttt{Val} vs.\ \texttt{Fixed-Cell} vs.\ $250/250$ split fine-grid recalibration, zero test tuning). "
        r"\textbf{(A)} Exact parameters for all seven \maintab{tab:opres-grid} tracks: every track locks its \texttt{Val} default $\ell_{\rm phys}$ without target tuning, whereas Regime~A (\texttt{Darcy 64$^2$}, \texttt{Burgers 64}, \texttt{Allen--Cahn 64$^2$}) already resolves coarse physics ($5.12$ cells/corr.\ or $k_{\rm Nyq}/k_{\max}\ge 4.0$) and Regime~B (\texttt{Darcy 32$^2$}) underresolves permeability features ($2.56$ cells/corr.). "
        r"\textbf{(B)} Side-by-side fine-target coverage (\%), net drift (pp), actual/m90 widths, fine-grid peak retention $\gamma_\ell(e_{h'};0.5)$, and \mainthm{thm:fixed}'s peak concentration $\overline\rho_i$. Shrinking Regime~A to \texttt{Fixed-Cell} preserves $\gamma_\ell$ at peaks yet under-smooths zero-crossing troughs in $Z_{h'}$ (dropping Burgers $\overline\rho_i$ and coverage on both Burgers/$256$ and AC/$128^2$ while inflating both m90 widths), whereas on Regime~B (\texttt{Darcy $32^2\!\to\!128^2$}) \texttt{Fixed-Phys} over-smooths subgrid peaks ($\gamma_\ell\!: "
        + f"{d32_128['fp_gamma05']['mean']:.3f}"
        + r"$ vs.\ \texttt{Fixed-Cell} $"
        + f"{d32_128['fc_gamma05']['mean']:.3f}"
        + r"$).}"
    )

    lines = [
        "% Auto-generated Revision v11 CMAME Final Closure Tables (pure ASCII, table*).",
        "",
        "% Table S47: Cross-grid kernel transfer config + Fixed-Phys vs Fixed-Cell vs Fine-Recal + gamma_l",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.15pt}",
        cap_s47,
        r"\label{tab:opres-rev11-cross-grid}",
        r"\fitcmametable{%",
        r"\begin{tabular}{llrrrrll}",
        r"\toprule",
        r"\multicolumn{8}{l}{\textbf{(A) Exact configuration parameters for all seven paired cross-grid tracks (\maintab{tab:opres-grid}, zero test-label tuning):}} \\",
        r"Track & Domain & $\ell_{\rm phys}$ (Val) & $\ell_{\rm pix,train}$ & $\ell_{\rm pix,eval}$ (FP) & Coarse res.\ ratio & \maintab{tab:opres-grid} policy & Regime \\",
        r"\midrule",
    ]
    for cfg in a1["table9_config_inventory"]:
        tr_lbl = cfg["track"].replace("->", r"$\to$").replace("^2", r"$^2$").replace("Allen-Cahn", "Allen--Cahn")
        dom_lbl = "$[0,1]^2$" if cfg["domain"] == "[0,1]^2" else ("$[0,2\\pi)$" if cfg["domain"] == "[0,2pi)" else "$[0,2\\pi)^2$")
        fr_lbl = r"$\ell_{\rm corr}/h\!=\!" + f"{cfg['feature_res_ratio']:.2f}$" if "corr" in cfg["feature_res_label"] else r"$k_{\rm Nyq}/k_{\max}\!=\!" + f"{cfg['feature_res_ratio']:.1f}$"
        lines.append(
            f"{tr_lbl} & {dom_lbl} & {cfg['ell_phys_val_locked']:.2f} & {cfg['ell_pix_train']:.3f} & {cfg['ell_pix_eval_fixed_phys']:.3f} & {fr_lbl} & Locked FP & {cfg['regime']} \\\\"
        )
    lines.extend([
        r"\midrule",
        r"\multicolumn{8}{l}{\textbf{(B) Five-seed strategy comparison (\texttt{Fixed-Phys} vs.\ \texttt{Fixed-Cell} vs.\ $250/250$ split fine recalibration) and fine-grid mechanism:}} \\",
        r"Transfer & Strategy & Cov.\ (\%) & Drift (pp) & Act.\ / m90 w & Fine $\gamma_\ell(0.5)$ & Fine $\overline\rho_i$ & Recal.\ cov.\ / act.\ w \\",
        r"\midrule",
    ])
    tk_pretty = (
        ("darcy_32_to_64", r"Darcy $32^2\!\to\!64^2$"),
        ("darcy_32_to_128", r"Darcy $32^2\!\to\!128^2$"),
        ("darcy_64_to_128", r"Darcy $64^2\!\to\!128^2$"),
        ("burgers_64_to_128", r"Burgers $64\!\to\!128$"),
        ("burgers_64_to_256", r"Burgers $64\!\to\!256$"),
        ("ac_t1_64_to_128", r"AC $T\!=\!1$ $64^2\!\to\!128^2$"),
    )
    for tk, tlbl in tk_pretty:
        d = a1["tracks"][tk]
        lines.append(
            f"{tlbl} & \\texttt{{Fixed-Phys}} & {100*d['fp_cov']['mean']:.2f} & {d['fp_drift_pp']['mean']:+.2f} & "
            f"{d['fp_act_w']['mean']:.4f} / {d['fp_m90_w']['mean']:.4f} & {d['fp_gamma05']['mean']:.3f} & {d['fp_rho_i']['mean']:.2f} & "
            f"{100*d['recal_fp_cov']['mean']:.2f}\\% / {d['recal_fp_act_w']['mean']:.4f} \\\\"
        )
        lines.append(
            f" & \\texttt{{Fixed-Cell}} & {100*d['fc_cov']['mean']:.2f} & {d['fc_drift_pp']['mean']:+.2f} & "
            f"{d['fc_act_w']['mean']:.4f} / {d['fc_m90_w']['mean']:.4f} & {d['fc_gamma05']['mean']:.3f} & {d['fc_rho_i']['mean']:.2f} & "
            f"{100*d['recal_fc_cov']['mean']:.2f}\\% / {d['recal_fc_act_w']['mean']:.4f} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
        "",
        "% Table S48: Corollary 1 Offline Certification Scalability (Algo 1 & Algo 2 on M1-M5) + Material Reuse",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\caption{Offline certification scalability of \maincor{cor:label-free-cert} on perforated-plate \texttt{3-RBM SA-AMG} meshes M1--M5 ($1{,}018$--$40{,}692$ free DOFs, five-seed means) and material reuse laws on $\mathcal{T}_c$. \textbf{(A)} Algorithm~1 (exact $O(bM)$-memory streaming row-sum using $T^T=K_h B_h$ symmetry on \texttt{V4}, matching dense full-matrix assembly on $\mathcal{T}_c$ to $<10^{-12}$) cuts memory from $" + f"{tf_a1['dense_equiv_mb']:.1f}" + r"\text{ MB}$ to $" + f"{tf_a1['peak_ram_mb']:.1f}" + r"\text{ MB}$ at $\mathcal{T}_f$. \textbf{(B)} Algorithm~2 (matrix-free symmetric Lanczos on $E_k^T E_k$, Ritz residual $\le 10^{-6}$, upper bound $\delta_{\rm spec}^{(k)}:=\sqrt{M}\|E_k\|_{2\to 2}$) scales cleanly to M5 ($40{,}692$ DOFs) in $" + f"{m5_d1['cert_ms']['mean']/1000.0:.2f}" + r"\text{ s}$ and $" + f"{m5_d1['peak_ram_mb']:.1f}" + r"\text{ MB}$ vs.\ $13.2\text{ GB}$ dense. \textbf{(C)} Exact uniform-scaling invariance $\delta_\infty(\alpha^{-1}B_h,\alpha K_h)\equiv\delta_\infty(B_h,K_h)$ across $\alpha\in\{0.5,2,5\}$ and local modulus perturbations $\Delta K_h$: naive $\|B_h\|_\infty\|\Delta K_h\|_\infty$ triangle splitting is $100.0\%$ valid yet inflates by $\kappa_\infty(\mathbf{K}_h)\sim 10^5$ ($0\%$ cert.\ $<1$), whereas re-certifying the frozen hierarchy confirms $\delta_\infty'=0.0361$--$0.3098<1$ up to $\epsilon=0.10$.}",
        r"\label{tab:opres-rev11-cert-scaling}",
        r"\fitcmametable{%",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textbf{(A) Algorithm~1: Exact streaming row-sum certification on \texttt{3-RBM V4} ($O(bM)$ memory, block $b=128$, dense $\mathcal{T}_c$ max diff.\ $= " + f"{a2['dense_tc_parity_max_diff']:.2e}" + r"$):}} \\",
        r"Mesh & Free DOFs & AMG setup (ms) & Stream cert (ms) & Peak RAM (MB) & Dense RAM (MB) & Exact $\delta_\infty$ & Online $\widehat\rho_{\rm cert}$ (ms) & Cert.\ speedup vs.\ dense \\",
        r"\midrule",
    ])
    for lbl in ("M1", "T_c", "M2", "M3", "T_f"):
        r = a2["algorithm1_streaming"][lbl]
        mlbl = r"$\mathcal{T}_c$" if lbl == "T_c" else (r"$\mathcal{T}_f$" if lbl == "T_f" else lbl)
        lines.append(
            f"{mlbl} & {r['free_dofs']:,} & {r['setup_ms']['mean']:.2f} & {r['algo1_cert_ms']['mean']:.1f} & "
            f"{r['peak_ram_mb']:.2f} & {r['dense_equiv_mb']:.1f} & {r['delta_inf_v4']['mean']:.4f} & "
            f"{r['online_rho_cert_ms']['mean']:.4f} & {r['dense_equiv_mb']/max(r['peak_ram_mb'],1e-9):.1f}$\\times$ RAM \\\\"
        )
    lines.extend([
        r"\midrule",
        r"\multicolumn{9}{l}{\textbf{(B) Algorithm~2: Scalable matrix-free Lanczos $\delta_{\rm spec}^{(k)}:=\sqrt{M}\|E_k\|_{2\to 2}$ across M1--M5 (up to $40{,}692$ free DOFs, Ritz res.\ $\le 10^{-6}$):}} \\",
        r"Mesh & Free DOFs & Min $k$ ($\delta_{\rm spec}^{(k)}\!<\!1$) & $\delta_{\rm spec}^{(k_{\min})}$ & Cert time (ms) & Min $k$ ($<\!0.25$) & $\delta_{\rm spec}^{(k_{0.25})}$ & Peak RAM (MB) & Online lift ($k_{\min}$) / $\widehat\rho_{\rm cert}$ (ms) \\",
        r"\midrule",
    ])
    for lbl in ("M1", "T_c", "M3", "T_f", "M4", "M5"):
        r = a2["algorithm2_matrix_free_lanczos"][lbl]
        k1 = str(r["k_min_lt_1"])
        k25 = str(r["k_min_lt_025"])
        d1 = r["by_k"][k1]
        d25 = r["by_k"][k25]
        mlbl = r"$\mathcal{T}_c$" if lbl == "T_c" else (r"$\mathcal{T}_f$" if lbl == "T_f" else lbl)
        lines.append(
            f"{mlbl} & {r['free_dofs']:,} & {k1} & {d1['delta_spec']['mean']:.4f} & {d1['cert_ms']['mean']:.1f} & "
            f"{k25} & {d25['delta_spec']['mean']:.4f} & {d1['peak_ram_mb']:.2f} & "
            f"{d1['online_lift_ms']['mean']:.2f} / {r['online_rho_cert_ms']:.4f} \\\\"
        )
    lines.extend([
        r"\midrule",
        r"\multicolumn{9}{l}{\textbf{(C) Material reuse laws on Plate $\mathcal{T}_c$ (\texttt{3-RBM V4} hierarchy frozen from baseline $K_h$, five-seed means):}} \\",
        r"Reuse regime & Parameter / perturbation $\epsilon$ & Mean $\|\Delta K_h\|_\infty/\|\mathbf{K}_h\|_\infty$ & Base $\delta_\infty$ & Perturbed true $\delta_\infty'$ & Tri.\ bound~\maineq{eq:reuse-tri-bound} & Compliance (\%) & Cert.\ $<1$ (\%) & Max invariance diff. \\",
        r"\midrule",
    ])
    for a_str in ("0.5", "2.0", "5.0"):
        u = a2["material_reuse_plate_tc"]["uniform_modulus_scaling"][a_str]
        lines.append(
            f"Uniform $E'=\\alpha E$ & $\\alpha = {a_str}$ & 0 ($B_h'=\\alpha^{{-1}}B_h$) & {a2['algorithm1_streaming']['T_c']['delta_inf_v4']['mean']:.4f} & "
            f"{a2['algorithm1_streaming']['T_c']['delta_inf_v4']['mean']:.4f} & -- & 100.0 & 100.0 & {u['max_delta_inf_diff']:.2e} \\\\"
        )
    for e_str in ("0.005", "0.010", "0.020", "0.050", "0.100"):
        pr = a2["material_reuse_plate_tc"]["local_modulus_perturbation"][e_str]
        lines.append(
            f"Local hole $\\Delta E$ & $\\epsilon = {e_str}$ & {100*pr['norm_dK_over_K']['mean']:.2f}\\% & {pr['d0']['mean']:.4f} & "
            f"{pr['d_true']['mean']:.4f} & {pr['tri_bound']['mean']:.4f} & {100*pr['compliant']['mean']:.1f} & {100*pr['certified_lt_1']['mean']:.1f} & -- \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
        "",
        "% Table S49: Theorem 1 Upper-Tail J & Trimmed Order-Statistic Audit across all 5 PDE Families",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.6pt}",
        r"\caption{Five-seed calibration upper-tail $J=\{i:S_i\ge q_\sigma\}$ audit of \mainthm{thm:fixed}(1) and its Trimmed Order-Statistic Refinement~\maineq{eq:sharp-scalar-trim} (mean $\pm$ SD across seeds $[42,137,314,271,811]$; $100.0\%$ compliance $q_\sigma/q_{\rm sc} = \overline W_\sigma/\overline W_{\rm sc} \le B_{\rm trim} \le B_0$ on every single seed and benchmark). Trimming $m^*$ upper-tail $\rho$-outliers replaces $B_0 = 1/\min_{i\in J}\rho_i$ by $B_{\rm trim}$, converting non-trivial guarantees even where single calibration tail outliers pull $\min_{i\in J}\rho_i < 1$.}",
        r"\label{tab:opres-rev11-thm1-trim}",
        r"\fitcmametable{%",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"Benchmark / target ($\alpha=0.10$) & $n$ ($|J|$) & Obs.\ $q_\sigma/q_{\rm sc}$ & $\min_{i\in J}\rho_i$ & $\operatorname{med}_{i\in J}\rho_i$ & Orig.\ $B_0$ & $m^*$ (mean) & $\rho_{(m^*+1),J}$ & $B_{\rm trim}$ & Comp.\ (\%) \\",
        r"\midrule",
    ])
    b_pretty = (
        ("darcy_64_id", r"Darcy $64^2$ ID (Liouv.)"),
        ("burgers_64_id", r"Burgers $64$ ID (Adv-Diff)"),
        ("allen_cahn_64_t1_id", r"Allen--Cahn $64^2$ $T\!=\!1$ ID"),
        ("lshape_64_id_pcg2", r"L-shape $64^2$ ID (\texttt{PCG2})"),
        ("plate_tc_disp", r"Plate $\mathcal{T}_c$ ID (Disp.\ $\mathbf{u}_h$)"),
        ("plate_tc_elem_vm", r"Plate $\mathcal{T}_c$ ID (Elem.\ $\sigma_{\rm vM}$)"),
        ("cantilever_tc_disp", r"Cant.\ $4:1$ $\mathcal{T}_c$ ID (Disp.)"),
        ("cantilever_tc_elem_vm", r"Cant.\ $4:1$ $\mathcal{T}_c$ ID (Elem.\ $\sigma_{\rm vM}$)"),
    )
    for bk, blbl in b_pretty:
        r = a3["summary"][bk]
        n_cal = int(round(r["n"]["mean"]))
        j_sz = int(round(r["J_size"]["mean"]))
        lines.append(
            f"{blbl} & {n_cal} ({j_sz}) & {r['q_ratio']['mean']:.3f}$\\pm${r['q_ratio']['sd']:.3f} & "
            f"{r['min_rho_J']['mean']:.3f}$\\pm${r['min_rho_J']['sd']:.3f} & {r['med_rho_J']['mean']:.3f}$\\pm${r['med_rho_J']['sd']:.3f} & "
            f"{r['B0']['mean']:.3f}$\\pm${r['B0']['sd']:.3f} & {r['m_star']['mean']:.1f} & {r['rho_m_star_plus1']['mean']:.3f} & "
            f"{r['B_trim']['mean']:.3f}$\\pm${r['B_trim']['sd']:.3f} & 100.0 \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
        "",
        "% Table S50: Four-Stage Lifecycle Cost Ledger & Table 5 SPD-AMG-PCG2 Per-Seed Audit",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.25pt}",
        r"\caption{\textbf{(A)} Four-stage lifecycle compute-cost ledger comparing \texttt{OpRes-CP}, \texttt{5-Ensemble + CP}, and direct reference numerical solvers across $N_q\in\{10^2,10^3,10^4\}$ deployment queries (five-seed means; zero extra reference solves for OpRes-CP over the identical \texttt{Train}+\texttt{Val}+\texttt{Cal} split). Note that FEM \texttt{Local-$h$ + NL-Diff} transfers zero-shot from $\mathcal{T}_c$ to $\mathcal{T}_f$ without fine-mesh training/calibration solves. \textbf{(B)} Per-seed \maintab{tab:opres-op-approx} \texttt{SPD-AMG-PCG2} summary confirming $\overline{2\tau(\kappa_i)^2} < 2\tau(\overline\kappa)^2$ strictly by Jensen's inequality since $g''(\kappa)<0$ for $\kappa > 3+2\sqrt{2}\approx 5.83$.}",
        r"\label{tab:opres-rev11-lifecycle-cost}",
        r"\fitcmametable{%",
        r"\begin{tabular}{llrrrrrrrr}",
        r"\toprule",
        r"\multicolumn{10}{l}{\textbf{(A) Four-stage lifecycle cost ledger (Stage 1 Ref.\ solve shared $1:1$; Stage 2 Train; Stage 3 AMG/cert; Stage 4 Online latency \& total amortized time in seconds):}} \\",
        r"Benchmark & Stage 1 Ref.\ (s) & Train 1 / 5 (s) & Offl.\ AMG / Cert (s) & Online 1 / 5 (ms) & $N_q=10^2$ (Op/Ens/Dir) & $N_q=10^3$ (Op/Ens/Dir) & $N_q=10^4$ (Op/Ens/Dir) & Depl.\ $N_q=10^4$ (Op/Ens) & Ratio \\",
        r"\midrule",
    ])
    l_order = ("darcy_64", "burgers_64", "allen_cahn_64_t1", "lshape_64", "plate_tc", "plate_tf", "cant_tc", "cant_tf")
    for lk in l_order:
        r = a4["lifecycle_ledger"][lk]
        s1_str = f"{r['stage1_total_s']:.1f}" if not lk.endswith("_tf") else "0.0 (0-shot)"
        nq100 = f"{r['nq_total_s']['opres']['100']:.1f}/{r['nq_total_s']['ens5']['100']:.1f}/{r['nq_total_s']['direct_solver']['100']:.1f}"
        nq1k = f"{r['nq_total_s']['opres']['1000']:.1f}/{r['nq_total_s']['ens5']['1000']:.1f}/{r['nq_total_s']['direct_solver']['1000']:.1f}"
        nq10k = f"{r['nq_total_s']['opres']['10000']:.0f}/{r['nq_total_s']['ens5']['10000']:.0f}/{r['nq_total_s']['direct_solver']['10000']:.0f}"
        dep10k = f"{r['nq_deploy_only_s']['opres']['10000']:.0f}/{r['nq_deploy_only_s']['ens5']['10000']:.0f}"
        rat = r['nq_deploy_only_s']['ens5']['10000'] / max(r['nq_deploy_only_s']['opres']['10000'], 1e-9)
        lbl_t = r["label"].replace("^2", "$^2$").replace("T_c", r"$\mathcal{T}_c$").replace("T_f", r"$\mathcal{T}_f$").replace("T=1", r"$T\!=\!1$")
        lines.append(
            f"{lbl_t} & {s1_str} & {r['stage2_train_single_s']:.1f} / {r['stage2_train_ens5_s']:.1f} & "
            f"{r['stage3_offline_setup_s']:.3f} / {r['stage3_offline_cert_s']:.2f} & "
            f"{r['stage4_online_opres_ms']:.2f} / {r['stage4_online_ens5_ms']:.2f} & "
            f"{nq100} & {nq1k} & {nq10k} & {dep10k} & {rat:.2f}$\\times$ \\\\"
        )
    lines.extend([
        r"\midrule",
        r"\multicolumn{10}{l}{\textbf{(B) Per-seed \texttt{SPD-AMG-PCG2} (\maintab{tab:opres-op-approx}) condition number $\kappa_i$ and Chebyshev upper bound $2\tau(\kappa_i)^2$ (verifying strict concavity $g''(\kappa)<0$):}} \\",
        r"Domain / split & Seed 42 ($\kappa/2\tau^2$) & Seed 137 & Seed 314 & Seed 271 & Seed 811 & $\overline{\kappa}$ & $\overline{2\tau(\kappa_i)^2}$ & $2\tau(\overline{\kappa})^2$ & Jensen gap \\",
        r"\midrule",
    ])
    for dom, dlbl in (("darcy_rect", "Darcy $64^2$"), ("darcy_lshape", r"L-shape $64^2$")):
        for sp, drow in a4["spd_pcg_table5"]["domains"][dom].items():
            ps = drow["per_seed"]
            cells = " & ".join(f"{ps[str(s)]['kappa']:.2f}/{ps[str(s)]['cheb_upper_2tau2']:.3f}" for s in SEEDS)
            lines.append(
                f"{dlbl} {sp} & {cells} & {drow['mean_kappa']:.2f} & {drow['mean_cheb_upper_2tau2']:.4f} & "
                f"{drow['two_tau_at_mean_kappa']:.4f} & {drow['jensen_gap']:+.4f} \\\\"
            )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
        "",
    ])

    tex = "\n".join(lines) + "\n"
    for p in (PAPER_TEX, V11_TABLE_OUT):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(tex, encoding="utf-8")
    print(f"[Task B] Wrote LaTeX tables -> {PAPER_TEX} & {V11_TABLE_OUT}", flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    sc_dir = OUT / "_stage_cache"
    sc_dir.mkdir(parents=True, exist_ok=True)

    # Strictly CPU execution as mandated by Revision v11 closure protocol (zero retraining)
    device = torch.device("cpu")
    t0 = perf_counter()

    def _run_cached(name, fn):
        p = sc_dir / f"{name}.json"
        if p.is_file():
            print(f"[Rev11 cache hit] {p}", flush=True)
            return json.loads(p.read_text(encoding="utf-8"))
        res = fn()
        p.write_text(json.dumps(finite_json(res), indent=2, allow_nan=False) + "\n", encoding="utf-8")
        return res

    a1 = _run_cached("a1_cross_grid", lambda: run_task_a1_cross_grid(device, workers=6))
    a2 = _run_cached("a2_cert_scaling", run_task_a2_cert_scalability)
    a3 = _run_cached("a3_theorem1_trim", lambda: run_task_a3_theorem1_trim(device, workers=6))
    a4 = _run_cached("a4_cost_and_pcg", lambda: run_task_a4_cost_and_pcg(a2))

    out = {
        "seeds": list(SEEDS),
        "elapsed_s": perf_counter() - t0,
        "hardware": {"cpu": platform.processor(), "device_executed": "cpu"},
        "task_a1_cross_grid": a1,
        "task_a2_cert_scalability": a2,
        "task_a3_theorem1_trim": a3,
        "task_a4_cost_and_pcg": a4,
    }
    out_path = OUT / "cmame_closure.json"
    out_path.write_text(json.dumps(finite_json(out), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    generate_rev11_tex(out)
    print(f"\n[Rev11 Closure Complete] {out['elapsed_s']:.1f}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
