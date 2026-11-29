"""Revision v9 Task 2 (P1 Theorem 2 Operational Triage & Nonlinear Density Ratio Diagnostics):
Zero retraining; strictly reads frozen phase3 predictions and caches.
1) Verifies exact <1e-10 parity for Linear LogReg (C=1) against results/phase3_revision_v2/task4_delta_w.json.
2) Evaluates shallow Additive GBT (max_depth=1, n_estimators=50, lr=0.1, random_state=seed) on Compact
   Physical Summaries to reduce linear misspecification bias on truncated step-ratio shifts (Burgers & AC).
3) Computes strictly LABEL-FREE observable covariate-balance diagnostics on out-of-sample split-fit folds
   (no ground truth, no w^*):
     - Weighted max Kolmogorov-Smirnov discrepancy KS_{w_tilde} across the p compact summary coordinates
     - Weighted max Standardized Mean Difference SMD_{w_tilde} across the p compact summary coordinates
   confirming how KS_{w_tilde} exposes Full-Grid overfitting and linear misspecification without labels.

Outputs written to results/phase3_revision_v9/task2_wcp_diagnostics.json.
"""

import json
import math
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from darcy_day15 import arrays, oracle_weights, weighted_quantile
from phase3_common import OP, finite_json, summarize
from phase3_summarize import SEEDS, stat
import rev2_task4_delta_w as r2t4


OUT = Path("results/phase3_revision_v9")
REV_CACHE = Path("results/phase3_revision/cache")
R2_JSON = Path("results/phase3_revision_v2/task4_delta_w.json")


def _seed_stats(values):
    _, avg, sd, lo, hi = stat(values)
    return {
        "mean": float(avg),
        "sd": float(sd),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "per_seed": {str(s): float(v) for s, v in zip(SEEDS, values)},
    }


def _weighted_ks_and_smd(x_p, w_p, x_q):
    """Purely label-free weighted max KS discrepancy & SMD between w_tilde*P and Q across coordinates j<=p."""
    w_norm = np.maximum(np.asarray(w_p, dtype=np.float64), 0.0)
    w_norm /= max(float(w_norm.sum()), 1e-30)
    n_q = len(x_q)
    w_q = np.full(n_q, 1.0 / max(n_q, 1), dtype=np.float64)

    max_ks = 0.0
    max_smd = 0.0
    for j in range(x_p.shape[1]):
        xp = x_p[:, j].astype(np.float64)
        xq = x_q[:, j].astype(np.float64)

        # Exact step-function supremum |F_{wP}(t) - F_Q(t)| evaluated at all pooled sorted points
        vals = np.concatenate((xp, xq))
        dp = np.concatenate((w_norm, np.zeros(n_q, dtype=np.float64)))
        dq = np.concatenate((np.zeros(len(xp), dtype=np.float64), w_q))
        ord_idx = np.argsort(vals, kind="mergesort")
        vs = vals[ord_idx]
        cp = np.cumsum(dp[ord_idx])
        cq = np.cumsum(dq[ord_idx])
        # Group ties: evaluate CDF only at the last index of each distinct value
        diff_mask = np.empty(len(vs), dtype=bool)
        diff_mask[:-1] = vs[:-1] != vs[1:]
        diff_mask[-1] = True
        ks_j = float(np.max(np.abs(cp[diff_mask] - cq[diff_mask])))
        max_ks = max(max_ks, ks_j)

        mu_p = float(np.sum(w_norm * xp))
        mu_q = float(np.mean(xq))
        var_p = float(np.var(xp))
        var_q = float(np.var(xq))
        pooled_sd = math.sqrt(max(0.5 * (var_p + var_q), 1e-12))
        max_smd = max(max_smd, abs(mu_p - mu_q) / pooled_sd)
    return max_ks, max_smd


def _fit_logreg_fn(x_src, x_tgt, c_reg=1.0, clip=(0.02, 50.0)):
    est = make_pipeline(StandardScaler(), LogisticRegression(C=c_reg, max_iter=1000))
    x = np.concatenate((x_src, x_tgt), axis=0)
    y = np.concatenate((np.zeros(len(x_src), dtype=int), np.ones(len(x_tgt), dtype=int)))
    est.fit(x, y)
    prior = len(x_src) / float(len(x_tgt))
    return lambda arr: np.clip(np.exp(est.decision_function(arr)) * prior, clip[0], clip[1])


def _fit_gbt_fn(x_src, x_tgt, seed, clip=(0.02, 50.0)):
    est = GradientBoostingClassifier(
        max_depth=1, n_estimators=50, learning_rate=0.1, random_state=int(seed)
    )
    x = np.concatenate((x_src, x_tgt), axis=0)
    y = np.concatenate((np.zeros(len(x_src), dtype=int), np.ones(len(x_tgt), dtype=int)))
    est.fit(x, y)
    prior = len(x_src) / float(len(x_tgt))
    return lambda arr: np.clip(np.exp(np.clip(est.decision_function(arr), -20.0, 20.0)) * prior, clip[0], clip[1])


def _eval_full_diag(xc, xt, x_id, cal_op, tgt_op, w_star_cal, w_star_id, sum_cal, sum_tgt, estimator_kind, seed):
    fit_fn = (lambda xs, xq: _fit_gbt_fn(xs, xq, seed)) if estimator_kind == "gbt_d1" else _fit_logreg_fn

    # 1) Transductive
    wf_tr = fit_fn(xc, xt)
    wc_tr = wf_tr(xc)
    wt_tr = wf_tr(xt)
    wid_tr = wf_tr(x_id)
    q_tr, pt_tr, ess_tr = weighted_quantile(cal_op[:, 0], wc_tr, wt_tr, 0.10)
    row_tr = summarize(tgt_op, q_tr, 0.10)
    ks_tr, smd_tr = _weighted_ks_and_smd(sum_cal, wc_tr, sum_tgt)
    tr_out = {
        "delta_w_heldout_P": r2t4._delta_w_tv(wid_tr, w_star_id),
        "coverage": row_tr["coverage"],
        "infinite_rate": row_tr["infinite_rate"],
        "finite_rate": 1.0 - row_tr["infinite_rate"],
        "finite_coverage": row_tr["finite_coverage"],
        "ess": ess_tr,
        "ks_w": ks_tr,
        "smd_w": smd_tr,
    }

    # 2) Strict Split-Fit (Theorem 2 premise)
    half = len(xc) // 2
    th = len(xt) // 2
    q_sp = np.empty(len(xt), dtype=float)
    pt_sp = np.empty(len(xt), dtype=float)
    ess_folds, dw_cal_folds, dw_id_folds, ks_folds, smd_folds = [], [], [], [], []
    for fit_sl, eval_sl in ((slice(th, None), slice(0, th)), (slice(0, th), slice(th, None))):
        wf = fit_fn(xc[:half], xt[fit_sl])
        wc_eval = wf(xc[half:])
        wt_eval = wf(xt[eval_sl])
        wid_eval = wf(x_id)
        dw_cal_folds.append(r2t4._delta_w_tv(wc_eval, w_star_cal[half:]))
        dw_id_folds.append(r2t4._delta_w_tv(wid_eval, w_star_id))
        # Strictly out-of-sample label-free balance on summary coordinates (Cal[250:] vs Target[eval_sl])
        ks_f, smd_f = _weighted_ks_and_smd(sum_cal[half:], wc_eval, sum_tgt[eval_sl])
        ks_folds.append(ks_f)
        smd_folds.append(smd_f)
        qf, pf, essf = weighted_quantile(cal_op[half:, 0], wc_eval, wt_eval, 0.10)
        q_sp[eval_sl] = qf
        pt_sp[eval_sl] = pf
        ess_folds.append(essf)

    row_sp = summarize(tgt_op, q_sp, 0.10)
    dw_p = float(np.mean(dw_id_folds))
    sp_out = {
        "delta_w_heldout_P": dw_p,
        "delta_w_disjoint_cal": float(np.mean(dw_cal_folds)),
        "thm2_lower_bound_no_suf": max(0.0, 0.90 - dw_p),
        "coverage": row_sp["coverage"],
        "infinite_rate": row_sp["infinite_rate"],
        "finite_rate": 1.0 - row_sp["infinite_rate"],
        "finite_coverage": row_sp["finite_coverage"],
        "finite_width": row_sp["finite_width"],
        "ess": float(np.mean(ess_folds)),
        "ks_w": float(np.mean(ks_folds)),
        "smd_w": float(np.mean(smd_folds)),
    }
    return {"transductive": tr_out, "split_fit": sp_out}


def run_task2():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    r2_old = json.loads(R2_JSON.read_text(encoding="utf-8"))["summary"]

    results = {
        "darcy_ood_a": {},
        "burgers_visc_overlap": {},
        "allen_cahn_react_overlap": {},
    }

    # --- 1. Darcy Contrast OOD-A (100% overlap) ---
    cfg_d = json.loads(Path("configs/phase0_darcy.json").read_text(encoding="utf-8"))
    for arm_name, feat_key, est_kind in (
        ("Summary (p=5) LogReg", "_input", "logreg"),
        ("Summary (p=5) Additive GBT (d=1)", "_input", "gbt_d1"),
        ("Full-Grid (d=4096) LogReg", "_full", "logreg"),
        ("Oracle 1D sigma LogReg", "_oracle_1d", "logreg"),
    ):
        ps = {}
        for seed in SEEDS:
            root3 = r2t4.result_root("darcy", seed)
            c_root = REV_CACHE / f"darcy/seed_{seed}/data"
            cal_d, id_d, ood_d = arrays(c_root / "cal.npz"), arrays(c_root / "id_test.npz"), arrays(c_root / "ood_a.npz")
            w_sc = oracle_weights(cal_d["sigma"], cfg_d)
            w_si = oracle_weights(id_d["sigma"], cfg_d)
            with np.load(root3 / "fields_grid64_cal.npz") as zc, \
                 np.load(root3 / "fields_grid64_id_test_64.npz") as zi, \
                 np.load(root3 / "fields_grid64_ood_a_64.npz") as zt:
                cal_op, tgt_op = zc[OP], zt[OP]
                sum_cal, sum_tgt = zc["_input"], zt["_input"]
                if feat_key == "_oracle_1d":
                    xc, x_id, xt = cal_d["sigma"][:, None], id_d["sigma"][:, None], ood_d["sigma"][:, None]
                elif feat_key == "_full":
                    xc, x_id, xt = zc["_full"].astype(np.float32), zi["_full"].astype(np.float32), zt["_full"].astype(np.float32)
                else:
                    xc, x_id, xt = zc["_input"], zi["_input"], zt["_input"]
            ps[str(seed)] = _eval_full_diag(xc, xt, x_id, cal_op, tgt_op, w_sc, w_si, sum_cal, sum_tgt, est_kind, seed)
        results["darcy_ood_a"][arm_name] = ps

    # --- 2. Burgers Viscosity Overlap (29.64% support overlap, delta_suf = 0) ---
    burg_ov_scale = math.log(0.07 / 0.02) / math.log(0.028 / 0.02)
    for arm_name, feat_kind, est_kind in (
        ("Summary (p=3) LogReg", "summary", "logreg"),
        ("Summary (p=3) Additive GBT (d=1)", "summary", "gbt_d1"),
        ("Full-Grid (d=65) LogReg", "full", "logreg"),
    ):
        ps = {}
        for seed in SEEDS:
            root3 = r2t4.result_root("burgers", seed)
            c_root = REV_CACHE / f"burgers/seed_{seed}/data"
            cal_d, id_d, ood_d = arrays(c_root / "cal.npz"), arrays(c_root / "id.npz"), arrays(c_root / "ood.npz")
            ov = ood_d["nu"] >= 0.02
            w_sc = np.where(cal_d["nu"] <= 0.028, burg_ov_scale, 0.0)
            w_si = np.where(id_d["nu"] <= 0.028, burg_ov_scale, 0.0)
            with np.load(root3 / "fields_cal.npz") as zc, \
                 np.load(root3 / "fields_id.npz") as zi, \
                 np.load(root3 / "fields_ood.npz") as zt:
                cal_op, tgt_op = zc[OP], zt[OP][ov]
                sum_cal, sum_tgt = zc["_input"], zt["_input"][ov]
                if feat_kind == "summary":
                    xc, x_id, xt = zc["_input"], zi["_input"], zt["_input"][ov]
                else:
                    xc = np.column_stack((cal_d["u64"][:, 0], cal_d["nu"])).astype(np.float32)
                    x_id = np.column_stack((id_d["u64"][:, 0], id_d["nu"])).astype(np.float32)
                    xt = np.column_stack((ood_d["u64"][ov, 0], ood_d["nu"][ov])).astype(np.float32)
            ps[str(seed)] = _eval_full_diag(xc, xt, x_id, cal_op, tgt_op, w_sc, w_si, sum_cal, sum_tgt, est_kind, seed)
        results["burgers_visc_overlap"][arm_name] = ps

    # --- 3. Allen-Cahn Reaction Overlap (33.33% support overlap, delta_suf = 0) ---
    ac_ov_scale = (1.1 - 0.5) / (1.1 - 0.9)
    for arm_name, feat_key, est_kind in (
        ("Summary (p=4) LogReg", "_input", "logreg"),
        ("Summary (p=4) Additive GBT (d=1)", "_input", "gbt_d1"),
        ("Full-Grid (d=4098) LogReg", "_full", "logreg"),
    ):
        ps = {}
        for seed in SEEDS:
            root3 = r2t4.result_root("allen_cahn", seed)
            c_root = REV_CACHE / f"allen_cahn/seed_{seed}/data"
            cal_d, id_d, ood_d = arrays(c_root / "cal.npz"), arrays(c_root / "id.npz"), arrays(c_root / "ood.npz")
            ov = ood_d["rho"] <= 1.1
            w_sc = np.where(cal_d["rho"] >= 0.9, ac_ov_scale, 0.0)
            w_si = np.where(id_d["rho"] >= 0.9, ac_ov_scale, 0.0)
            with np.load(root3 / "fields_short_cal.npz") as zc, \
                 np.load(root3 / "fields_short_id.npz") as zi, \
                 np.load(root3 / "fields_short_ood.npz") as zt:
                cal_op, tgt_op = zc[OP], zt[OP][ov]
                sum_cal, sum_tgt = zc["_input"], zt["_input"][ov]
                xc = zc[feat_key].astype(np.float32) if feat_key == "_full" else zc[feat_key]
                x_id = zi[feat_key].astype(np.float32) if feat_key == "_full" else zi[feat_key]
                xt = (zt[feat_key].astype(np.float32) if feat_key == "_full" else zt[feat_key])[ov]
            ps[str(seed)] = _eval_full_diag(xc, xt, x_id, cal_op, tgt_op, w_sc, w_si, sum_cal, sum_tgt, est_kind, seed)
        results["allen_cahn_react_overlap"][arm_name] = ps

    summary = {}
    for bench, arms in results.items():
        summary[bench] = {}
        for aname, ps in arms.items():
            summary[bench][aname] = {}
            for proto in ("transductive", "split_fit"):
                keys = list(ps[str(SEEDS[0])][proto].keys())
                agg = {}
                for k in keys:
                    vals = [ps[str(s)][proto][k] for s in SEEDS if ps[str(s)][proto][k] is not None]
                    agg[k] = _seed_stats(vals) if len(vals) == len(SEEDS) else {"mean": None}
                summary[bench][aname][proto] = agg
            sp = summary[bench][aname]["split_fit"]
            print(
                f"  [Rev9 Task 2] {bench:24s} | {aname:32s} | "
                f"dw={sp['delta_w_heldout_P']['mean']:.4f} LB={100*sp['thm2_lower_bound_no_suf']['mean']:.1f}% | "
                f"KS_w={sp['ks_w']['mean']:.3f} SMD_w={sp['smd_w']['mean']:.3f} | "
                f"ESS={sp['ess']['mean']:.1f} cov={100*sp['coverage']['mean']:.2f}%",
                flush=True,
            )

    # Parity assertion against sealed Rev2 Task 4 Linear LogReg
    parity_map = [
        ("darcy_ood_a", "Summary (p=5) LogReg", "Summary (p=5)"),
        ("darcy_ood_a", "Full-Grid (d=4096) LogReg", "Full-Grid (d=4096)"),
        ("darcy_ood_a", "Oracle 1D sigma LogReg", "Oracle 1D sigma"),
        ("burgers_visc_overlap", "Summary (p=3) LogReg", "Summary (p=3)"),
        ("burgers_visc_overlap", "Full-Grid (d=65) LogReg", "Full-Grid (d=65)"),
        ("allen_cahn_react_overlap", "Summary (p=4) LogReg", "Summary (p=4)"),
        ("allen_cahn_react_overlap", "Full-Grid (d=4098) LogReg", "Full-Grid (d=4098)"),
    ]
    for b, n_new, n_old in parity_map:
        for proto in ("transductive", "split_fit"):
            for k in ("delta_w_heldout_P", "ess", "coverage", "infinite_rate"):
                vn = summary[b][n_new][proto][k]["mean"]
                vo = r2_old[b][n_old][proto][k]["mean"]
                assert abs(vn - vo) < 1e-10, f"Rev2 parity mismatch {b}.{n_new}.{proto}.{k}: {vn} vs {vo}"
    print("[Rev9 Task 2] Linear LogReg parity check PASS (<1e-10 vs Rev2)", flush=True)

    out = {
        "seeds": list(SEEDS),
        "elapsed_s": perf_counter() - t0,
        "support_overlap_pct": {
            "darcy_ood_a": 100.0,
            "burgers_visc_overlap": 100.0 * (1.0 - math.log(0.02 / 0.009) / math.log(0.028 / 0.009)),
            "allen_cahn_react_overlap": 100.0 * (1.1 - 0.9) / (1.5 - 0.9),
        },
        "summary": summary,
        "per_seed": results,
    }
    path = OUT / "task2_wcp_diagnostics.json"
    path.write_text(json.dumps(finite_json(out), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Rev9 Task 2 Complete] -> {path}", flush=True)


if __name__ == "__main__":
    run_task2()
