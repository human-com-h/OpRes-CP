"""Revision v6 Task 1 (P0 Theory Bridge):
Joint (L^2_w, l_inf) Projective Operator Defect Verification across all 5 formal seeds
[42, 137, 314, 271, 811] using scipy.sparse.linalg.onenormest for ||c B_h A_h - I||_{inf->inf}
and weighted Power Iteration for ||c B_h A_h - I||_{L2_w -> L2_w}.

Covers:
  - Darcy 64^2 ID (Liouville DST-II & AMG-V2)
  - Darcy 64^2 OOD-B (Liouville DST-II & AMG-V2)
  - L-shape Darcy 64^2 ID (AMG-V2)
  - 2D Elasticity T_c ID (2-Mode SA-AMG & 3-RBM SA-AMG)
  - 2D Elasticity T_c OOD-Lame (2-Mode SA-AMG & 3-RBM SA-AMG)

Carries forward the 5-seed instance-level Prop 3 bounds (frac_gt_0, frac_gt_1, 100% compliance)
computed in results/phase3_revision_v5/task1_theory_bridge.json.
Zero retraining; strictly read-only against sealed assets.
Outputs written to results/phase3_revision_v6/task1_prop3_joint.json.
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
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import LinearOperator, onenormest

from darcy_data import apply_operator as darcy_apply_op, coefficient as darcy_coeff
from darcy_day15 import arrays
from darcy_day15_ops import lift as darcy_lift
from phase3_common import finite_json
import phase3_p2_lshape_amg as lsh
from phase3_summarize import SEEDS, stat
from rev2_task1_fidelity import build_rect_amg_hierarchy
import rev4_task1_elasticity_fem as r4
import rev5_task2_elasticity_v5 as r5e


OUT = Path("results/phase3_revision_v6")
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
        "per_seed": {str(s): float(v) for s, v in zip(SEEDS, values)},
    }


def _weighted_l2_defect_vec(app_a, app_b, sqrt_w, inv_sqrt_w, init_vec, max_iter=60, tol=2e-4):
    """Power iteration on G^T G where G = D_w^{1/2} (B A - I) D_w^{-1/2} on R^m (with A=A^T, B=B^T)."""
    v = np.asarray(init_vec, dtype=np.float64).ravel().copy()
    v /= max(float(np.linalg.norm(v)), 1e-30)
    prev = -1.0
    val = 0.0
    for it in range(max_iter):
        u = inv_sqrt_w * v
        gu = sqrt_w * (app_b(app_a(u)) - u)
        val = float(np.linalg.norm(gu))
        # G^T (gu) = inv_sqrt_w * (A B - I) * (sqrt_w * gu)
        y = sqrt_w * gu
        gt_gu = inv_sqrt_w * (app_a(app_b(y)) - y)
        ng = float(np.linalg.norm(gt_gu))
        if ng <= 1e-30:
            val = 0.0
            break
        v = gt_gu / ng
        if it >= 3 and abs(val - prev) <= tol * max(val, 1e-12):
            break
        prev = val
    return float(val)


def _linf_norm_vec(app_a, app_b, m, c=1.0, seed=777):
    """Estimate ||c B A - I||_{inf->inf} = ||(c B A - I)^T||_{1->1} via onenormest (A=A^T, B=B^T)."""
    def _mv(v):
        vv = np.asarray(v, dtype=np.float64).ravel()
        return c * app_a(app_b(vv)) - vv

    def _rmv(v):
        vv = np.asarray(v, dtype=np.float64).ravel()
        return c * app_b(app_a(vv)) - vv

    op_t = LinearOperator((m, m), matvec=_mv, rmatvec=_rmv, dtype=np.float64)
    np.random.seed(seed)
    return float(onenormest(op_t, t=4, itmax=10))


def _energy_defect_vec(app_a, app_b, init_vec, max_iter=60, tol=2e-4):
    """Power iteration in A-inner product for ||I - B A||_A."""
    v = np.asarray(init_vec, dtype=np.float64).ravel().copy()
    av = app_a(v)
    va = float(np.dot(v, av))
    v /= math.sqrt(max(va, 1e-30))
    prev = -1.0
    val = 0.0
    for it in range(max_iter):
        ev = v - app_b(app_a(v))
        aev = app_a(ev)
        val = math.sqrt(max(float(np.dot(ev, aev)), 0.0))
        e2v = ev - app_b(aev)
        ae2v = app_a(e2v)
        e2_a = float(np.dot(e2v, ae2v))
        if e2_a <= 1e-30:
            val = 0.0
            break
        v = e2v / math.sqrt(e2_a)
        if it >= 3 and abs(val - prev) <= tol * max(val, 1e-12):
            break
        prev = val
    return float(val)


def unit_check_operators():
    """Verify operator symmetry (<x, By> == <y, Bx>) and onenormest accuracy vs exact dense ||M||_inf."""
    rng = np.random.default_rng(1234)
    # 1) Small 16x16 Darcy & L-shape
    a_r = darcy_coeff(16, 1.3, 99, 16, 0.08, False)
    lv_r = build_rect_amg_hierarchy(a_r, min_n=4)
    mask_l = lsh.lshape_mask(16)
    act_l = np.flatnonzero(mask_l)
    a_l = darcy_coeff(16, 1.3, 101, 16, 0.08, False)
    lv_l = lsh.build_amg_hierarchy(a_l, min_n=4)

    def _lsh_a(u_vec):
        u2 = np.zeros((16, 16), dtype=np.float64)
        u2.ravel()[act_l] = u_vec
        return (lsh.apply_flux(lv_l[0], u2) * (16 * 16)).ravel()[act_l]

    def _lsh_b(r_vec):
        r2 = np.zeros((16, 16), dtype=np.float64)
        r2.ravel()[act_l] = r_vec
        return lsh.lift_amg_v2(lv_l, r2, cycles=2, nu=2, omega_coarse=1.6).ravel()[act_l]

    # Small perforated plate for 2-mode & 3-RBM SA-AMG
    mesh_sm = r4.build_perforated_plate_mesh(0.039, 0.080, n_edge=13, n_hole=32, smooth_iters=15, verify=True)
    w, _, nu_p, _, _ = r4.draw_elasticity_case(rng, [0.40, 0.55], [0.25, 0.34], r4.ELAST_CFG)
    _, mu_s, lam_s = r4.case_lame_on_mesh(mesh_sm, w, nu_p, r4.ELAST_CFG)
    K_sm = r4.assemble_stiffness_csc(mesh_sm, mu_s, lam_s)
    B0_sm = r5e.build_rbm_nullspace(mesh_sm["pts"][mesh_sm["free_nodes"]])
    lv_e2 = r4.build_vector_sa_amg(K_sm)
    lv_e3 = r5e.build_vector_sa_amg_3rbm(K_sm, B0_sm)

    checks = [
        ("rect_liouville", 256,
         lambda u: darcy_apply_op(a_r, u.reshape(16, 16)).ravel(),
         lambda r: darcy_lift("liouville", a_r, r.reshape(16, 16)).ravel()),
        ("rect_amg_v2", 256,
         lambda u: darcy_apply_op(a_r, u.reshape(16, 16)).ravel(),
         lambda r: lsh.lift_amg_v2(lv_r, r.reshape(16, 16), cycles=2, nu=2, omega_coarse=1.6).ravel()),
        ("lshape_amg_v2", len(act_l), _lsh_a, _lsh_b),
        ("elast_2mode", K_sm.shape[0], lambda u: K_sm @ u, lambda r: r4.lift_vector_amg_v2(lv_e2, r, cycles=2, nu=2)),
        ("elast_3rbm", K_sm.shape[0], lambda u: K_sm @ u, lambda r: r5e.lift_vector_amg_v2_3rbm(lv_e3, r, cycles=2, nu=2)),
    ]

    summary = {}
    for nm, m, app_a, app_b in checks:
        x = rng.normal(size=m)
        y = rng.normal(size=m)
        sym_err = abs(float(np.dot(x, app_b(y)) - np.dot(y, app_b(x)))) / max(abs(float(np.dot(x, app_b(y)))), 1e-12)
        assert sym_err < 1e-10, f"Operator {nm} failed symmetry check: {sym_err:.2e}"
        A_mat = np.column_stack([app_a(np.eye(m)[j]) for j in range(m)])
        B_mat = np.column_stack([app_b(np.eye(m)[j]) for j in range(m)])
        M_mat = B_mat @ A_mat - np.eye(m)
        exact_inf = float(np.linalg.norm(M_mat, np.inf))
        est_inf = _linf_norm_vec(app_a, app_b, m, c=1.0, seed=777)
        rel_err = abs(est_inf - exact_inf) / max(exact_inf, 1e-12)
        assert rel_err < 0.02, f"onenormest mismatch on {nm}: est={est_inf:.5f} vs exact={exact_inf:.5f} (rel={rel_err:.3e})"
        summary[nm] = {"sym_err": sym_err, "exact_inf": exact_inf, "est_inf": est_inf, "rel_err": rel_err}
    print("[Rev6 Task 1 Unit Check] Symmetry (<1e-10) & onenormest accuracy PASS:",
          {k: round(v["rel_err"], 5) for k, v in summary.items()}, flush=True)
    return summary


def _measure_joint_defect(app_a, app_b, m, sqrt_w, inv_sqrt_w, init_vec):
    """Compute classical delta_inv and projective delta_proj in L2_w, A_h, inf, and joint (2, inf)."""
    d_inv_l2 = _weighted_l2_defect_vec(app_a, app_b, sqrt_w, inv_sqrt_w, init_vec, max_iter=55, tol=2e-4)
    d_inv_en = _energy_defect_vec(app_a, app_b, init_vec, max_iter=55, tol=2e-4)
    d_inv_inf = _linf_norm_vec(app_a, app_b, m, c=1.0, seed=777)

    # Estimate scale factor bracket from smooth probe
    probe = np.ones(m, dtype=np.float64)
    ba_p = app_b(app_a(probe))
    c_est = float(np.dot(probe, ba_p) / max(float(np.dot(ba_p, ba_p)), 1e-30))
    lo = min(0.02 * c_est, 1e-3)
    hi = max(5.0 * c_est, 4.0)

    opt_l2 = minimize_scalar(
        lambda c: _weighted_l2_defect_vec(app_a, lambda r, cc=c: cc * app_b(r), sqrt_w, inv_sqrt_w, init_vec, max_iter=40, tol=5e-4),
        bounds=(lo, hi), method="bounded", options={"xatol": 1e-3, "maxiter": 14},
    )
    opt_en = minimize_scalar(
        lambda c: _energy_defect_vec(app_a, lambda r, cc=c: cc * app_b(r), init_vec, max_iter=40, tol=5e-4),
        bounds=(lo, hi), method="bounded", options={"xatol": 1e-3, "maxiter": 14},
    )
    opt_inf = minimize_scalar(
        lambda c: _linf_norm_vec(app_a, app_b, m, c=float(c), seed=777),
        bounds=(lo, hi), method="bounded", options={"xatol": 1e-3, "maxiter": 14},
    )
    # Joint (2, inf): min_c max( ||c B A - I||_{L2_w}, ||c B A - I||_inf )
    opt_joint = minimize_scalar(
        lambda c: max(
            _weighted_l2_defect_vec(app_a, lambda r, cc=c: cc * app_b(r), sqrt_w, inv_sqrt_w, init_vec, max_iter=40, tol=5e-4),
            _linf_norm_vec(app_a, app_b, m, c=float(c), seed=777),
        ),
        bounds=(lo, hi), method="bounded", options={"xatol": 1e-3, "maxiter": 14},
    )

    return {
        "delta_inv_l2w": float(d_inv_l2),
        "delta_proj_l2w": float(opt_l2.fun),
        "delta_inv_en": float(d_inv_en),
        "delta_proj_en": float(opt_en.fun),
        "delta_inv_inf": float(d_inv_inf),
        "delta_proj_inf": float(opt_inf.fun),
        "c_opt_inf": float(opt_inf.x),
        "delta_proj_joint_2_inf": float(opt_joint.fun),
        "c_opt_joint": float(opt_joint.x),
    }


def _rect_lshape_worker(job):
    dom, a, draw_seed = job
    n = a.shape[-1]
    rng = np.random.default_rng(draw_seed)

    if dom == "darcy_rect":
        m = n * n
        w_vec = np.full(m, 1.0 / m, dtype=np.float64)
        sqrt_w = np.sqrt(w_vec)
        inv_sqrt_w = 1.0 / sqrt_w
        init = rng.normal(size=m)
        lv = build_rect_amg_hierarchy(a, min_n=4)
        app_a = lambda u: darcy_apply_op(a, u.reshape(n, n)).ravel()
        ops = {
            "liouville": lambda r: darcy_lift("liouville", a, r.reshape(n, n)).ravel(),
            "amg_v2": lambda r: lsh.lift_amg_v2(lv, r.reshape(n, n), cycles=2, nu=2, omega_coarse=1.6).ravel(),
        }
    else:
        mask = lsh.lshape_mask(n)
        act = np.flatnonzero(mask)
        m = len(act)
        w_vec = np.full(m, 1.0 / m, dtype=np.float64)
        sqrt_w = np.sqrt(w_vec)
        inv_sqrt_w = 1.0 / sqrt_w
        init = rng.normal(size=m)
        lv = lsh.build_amg_hierarchy(a, min_n=4)

        def _la(u):
            u2 = np.zeros((n, n), dtype=np.float64)
            u2.ravel()[act] = u
            return (lsh.apply_flux(lv[0], u2) * (n * n)).ravel()[act]

        def _lb(r):
            r2 = np.zeros((n, n), dtype=np.float64)
            r2.ravel()[act] = r
            return lsh.lift_amg_v2(lv, r2, cycles=2, nu=2, omega_coarse=1.6).ravel()[act]

        app_a = _la
        ops = {"amg_v2": _lb}

    return {nm: _measure_joint_defect(app_a, app_b, m, sqrt_w, inv_sqrt_w, init) for nm, app_b in ops.items()}


_WORK_MESH_C = None
_WORK_B0_C = None
_WORK_SW_C = None
_WORK_ISW_C = None


def _init_elast_joint_worker(mesh_c, b0_c, sw_c, isw_c):
    global _WORK_MESH_C, _WORK_B0_C, _WORK_SW_C, _WORK_ISW_C
    _WORK_MESH_C = mesh_c
    _WORK_B0_C = b0_c
    _WORK_SW_C = sw_c
    _WORK_ISW_C = isw_c


def _elast_joint_worker(job):
    w, nu_p, draw_seed = job
    rng = np.random.default_rng(draw_seed)
    _, mu_t, lam_t = r4.case_lame_on_mesh(_WORK_MESH_C, w, nu_p, r4.ELAST_CFG)
    K_ff = r4.assemble_stiffness_csc(_WORK_MESH_C, mu_t, lam_t)
    m = K_ff.shape[0]
    init = rng.normal(size=m)
    lv2 = r4.build_vector_sa_amg(K_ff)
    lv3 = r5e.build_vector_sa_amg_3rbm(K_ff, _WORK_B0_C)
    app_a = lambda u: K_ff @ u
    ops = {
        "mode2": lambda r: r4.lift_vector_amg_v2(lv2, r, cycles=2, nu=2),
        "mode3_rbm": lambda r: r5e.lift_vector_amg_v2_3rbm(lv3, r, cycles=2, nu=2),
    }
    return {nm: _measure_joint_defect(app_a, app_b, m, _WORK_SW_C, _WORK_ISW_C, init) for nm, app_b in ops.items()}


def run_task1_prop3_joint(workers=6):
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    unit_res = unit_check_operators()

    # Load existing Rev5 Prop3 instance-level verification summary
    assert R5_T1.is_file(), f"Missing Rev5 Task 1 JSON: {R5_T1}"
    r5_t1 = json.loads(R5_T1.read_text(encoding="utf-8"))

    mesh_c = r4.build_perforated_plate_mesh(0.0165, 0.037, n_edge=30, n_hole=76, smooth_iters=26, verify=True)
    B0_c = r5e.build_rbm_nullspace(mesh_c["pts"][mesh_c["free_nodes"]])
    wf = np.repeat(mesh_c["nodal_area"][mesh_c["free_nodes"]], 2)
    wf /= wf.sum()
    sw_c = np.sqrt(wf)
    isw_c = 1.0 / sw_c

    joint_per_seed = {str(s): {} for s in SEEDS}
    print("[Rev6 Task 1] Computing joint (L2_w, l_inf) projective defects across 5 seeds (20 fields/seed)...", flush=True)

    for seed in SEEDS:
        # 1) Darcy 64^2 ID & OOD-B
        root_d = REV_CACHE / "darcy" / f"seed_{seed}"
        for sp_k in ("id_test", "ood_b"):
            d = arrays(root_d / f"data/{sp_k}.npz")
            a = d["a"][:20].astype(np.float64)
            with ProcessPoolExecutor(max_workers=workers) as pool:
                rows = list(pool.map(_rect_lshape_worker, [("darcy_rect", a[i], int(seed * 10000 + i * 17)) for i in range(20)], chunksize=4))
            joint_per_seed[str(seed)][f"darcy_rect_{sp_k}"] = {
                op: {mk: float(np.mean([rw[op][mk] for rw in rows])) for mk in rows[0][op]}
                for op in rows[0]
            }

        # 2) L-shape Darcy 64^2 ID
        d_l = arrays(LSHAPE_ROOT / f"seed_{seed}" / "data/id_test.npz")
        a_l = d_l["a"][:20].astype(np.float64)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows_l = list(pool.map(_rect_lshape_worker, [("darcy_lshape", a_l[i], int(seed * 20000 + i * 19)) for i in range(20)], chunksize=4))
        joint_per_seed[str(seed)]["lshape_id"] = {
            op: {mk: float(np.mean([rw[op][mk] for rw in rows_l])) for mk in rows_l[0][op]}
            for op in rows_l[0]
        }

        # 3) 2D Elasticity T_c ID & OOD-Lame
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_init_elast_joint_worker,
            initargs=(mesh_c, B0_c, sw_c, isw_c),
        ) as pool:
            for sp_k in ("id", "ood"):
                with np.load(V4_ELAST / f"seed_{seed}/data/{sp_k}.npz") as raw:
                    w_sp, nu_sp = raw["w"][:20].astype(np.float64), raw["nu"][:20].astype(np.float64)
                rows_e = list(pool.map(
                    _elast_joint_worker,
                    [(w_sp[i], float(nu_sp[i]), int(seed * 30000 + i * 23 + int(sp_k == "ood"))) for i in range(20)],
                    chunksize=4,
                ))
                joint_per_seed[str(seed)][f"elasticity_{sp_k}"] = {
                    op: {mk: float(np.mean([rw[op][mk] for rw in rows_e])) for mk in rows_e[0][op]}
                    for op in rows_e[0]
                }

        d_ob = joint_per_seed[str(seed)]["darcy_rect_ood_b"]
        el_id = joint_per_seed[str(seed)]["elasticity_id"]
        print(f"  seed={seed} | Darcy OOD-B Liouv inf: {d_ob['liouville']['delta_inv_inf']:.2f}->{d_ob['liouville']['delta_proj_inf']:.2f} "
              f"(joint {d_ob['liouville']['delta_proj_joint_2_inf']:.2f}), AMG inf: {d_ob['amg_v2']['delta_inv_inf']:.3f}->{d_ob['amg_v2']['delta_proj_inf']:.3f} | "
              f"Elast 3-RBM inf: {el_id['mode3_rbm']['delta_inv_inf']:.3f}->{el_id['mode3_rbm']['delta_proj_inf']:.3f} "
              f"(joint {el_id['mode3_rbm']['delta_proj_joint_2_inf']:.3f})", flush=True)

    joint_sum = {
        sp: {
            op: {mk: _seed_stats([joint_per_seed[str(s)][sp][op][mk] for s in SEEDS]) for mk in joint_per_seed[str(SEEDS[0])][sp][op]}
            for op in joint_per_seed[str(SEEDS[0])][sp]
        }
        for sp in joint_per_seed[str(SEEDS[0])]
    }

    out = {
        "seeds": list(SEEDS),
        "elapsed_s": perf_counter() - t0,
        "unit_checks": unit_res,
        "prop3_summary": r5_t1["prop3_summary"],
        "joint_projective_summary": joint_sum,
        "joint_projective_per_seed": joint_per_seed,
    }
    path = OUT / "task1_prop3_joint.json"
    path.write_text(json.dumps(finite_json(out), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Rev6 Task 1] Done in {out['elapsed_s']:.1f}s -> {path}", flush=True)
    return out


if __name__ == "__main__":
    run_task1_prop3_joint()
