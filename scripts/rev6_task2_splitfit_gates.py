"""Revision v6 Task 2 (P0 Statistical Independence):
Strict 3-role disjoint (D_aux, D_cal, D_test) Split-Fit Input Gates across all 5 formal seeds
[42, 137, 314, 271, 811], comparing against:
  - Predetermined parameter-free Spectral Energy gate (Burgers High-OOD)
  - Empirical Transductive (full-Cal 500) logistic ratio control (not Theorem 2 guaranteed)

Zero retraining; reads strictly read-only from sealed phase3 replay .npz files.
Outputs written to results/phase3_revision_v6/task2_splitfit_gates.json.
"""

import json
import os
from pathlib import Path
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from sklearn.metrics import roc_auc_score

from darcy_day15 import arrays, estimated_weights
from darcy_phase0_eval import quantile
from darcy_phase2 import gate_point
from phase3_common import OP, finite_json
from phase3_summarize import SEEDS, read, result_root, stat


OUT = Path("results/phase3_revision_v6")


def _seed_stats(values):
    _, avg, sd, lo, hi = stat(values)
    return {
        "mean": float(avg),
        "sd": float(sd),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "per_seed": {str(s): float(v) for s, v in zip(SEEDS, values)},
    }


def _eval_gate_fold(score_cal, score_test, g_cal, g_test, scale_test, rel_err_test, is_ood_test, q_cal, betas=(0.01, 0.02)):
    """Evaluate one disjoint fold or combined evaluation."""
    hit_test = score_test <= q_cal
    width_test = 2.0 * q_cal * scale_test
    base = {
        "coverage": hit_test,
        "width": width_test,
        "pixel": hit_test,
        "top_coverage": hit_test,
        "top_width": width_test,
        "infinite": np.zeros(len(score_test), dtype=bool),
    }
    pt_err = rel_err_test > 0.15
    curve = gate_point(g_test, pt_err, is_ood_test, base, {"gate_p_test_thresholds": []})
    ops = {}
    for beta in betas:
        tau = quantile(g_cal, beta)
        keep = g_test <= tau
        ops[f"{beta:.2f}"] = {
            "tau": float(tau),
            "cal_fpr_realized": float((g_cal > tau).mean()),
            "id_reject": float((~keep[~is_ood_test]).mean()),
            "ood_reject": float((~keep[is_ood_test]).mean()),
            "n_accepted": int(keep.sum()),
            "n_total": int(len(keep)),
            "accepted_coverage": float(hit_test[keep].mean()) if keep.any() else None,
            "accepted_width": float(width_test[keep].mean()) if keep.any() else None,
            "accepted_point_failure": float(pt_err[keep].mean()) if keep.any() else None,
        }
    return {
        "auroc": float(roc_auc_score(is_ood_test, g_test)),
        "point_aurc": float(curve["point_aurc"]),
        "operations": ops,
    }


def _run_benchmark_gates(pde, cal_group, id_group, ood_group, feat_key, has_spectral=False):
    per_seed = {}
    w_opts = {"base_weight_clip": [0.02, 50.0], "weight_logistic_c": 1.0}

    for seed in SEEDS:
        root = result_root(pde, seed)
        mjson = read(root / "metrics.json")
        q_locked = float(mjson["grid64"]["thresholds"][OP]["0.1"] if pde == "darcy" else mjson["thresholds"][OP]["0.1"])

        with np.load(root / f"fields_{cal_group}.npz") as fc, \
             np.load(root / f"fields_{id_group}.npz") as fi, \
             np.load(root / f"fields_{ood_group}.npz") as fo:
            op_c = fc[OP].astype(np.float64)
            op_i = fi[OP].astype(np.float64)
            op_o = fo[OP].astype(np.float64)
            xf_c = fc[feat_key].astype(np.float64)
            xf_i = fi[feat_key].astype(np.float64)
            xf_o = fo[feat_key].astype(np.float64)

        sc_c, _, _ = op_c.T
        n_cal = len(sc_c)
        assert n_cal == 500, f"Expected 500 cal cases, got {n_cal}"
        sc_i, wd_i, pe_i = op_i.T
        sc_o, wd_o, pe_o = op_o.T
        n_id, n_oo = len(sc_i), len(sc_o)

        # Target mix: 500 ID + 500 OOD = 1000
        sc_t = np.concatenate((sc_i, sc_o))
        wd_t = np.concatenate((wd_i, wd_o))
        pe_t = np.concatenate((pe_i, pe_o))
        xf_t = np.concatenate((xf_i, xf_o))
        is_ood = np.concatenate((np.zeros(n_id, dtype=bool), np.ones(n_oo, dtype=bool)))

        # --- 1) Strict 3-role disjoint 2-fold Split-Fit Logistic Gate ---
        # D_aux = Cal[:250] + Mix_{other_fold}, D_cal = Cal[250:], D_test = Mix_{eval_fold}
        x_aux_c = xf_c[:250]
        x_cal_d = xf_c[250:]
        sc_cal_d = sc_c[250:]
        q_cal_split = quantile(sc_cal_d, 0.10)

        h_id = n_id // 2
        h_oo = n_oo // 2
        foldA_mask = np.zeros(len(sc_t), dtype=bool)
        foldA_mask[:h_id] = True
        foldA_mask[n_id:n_id + h_oo] = True
        foldB_mask = ~foldA_mask

        g_test_full = np.empty(len(sc_t), dtype=np.float64)
        tau_folds = {"0.01": [], "0.02": []}
        keep_folds = {"0.01": np.zeros(len(sc_t), dtype=bool), "0.02": np.zeros(len(sc_t), dtype=bool)}
        cal_fprs = {"0.01": [], "0.02": []}

        for eval_mask, aux_mask in ((foldA_mask, foldB_mask), (foldB_mask, foldA_mask)):
            # Fit classifier ONLY on (D_aux_cal, D_aux_mix)
            # Evaluate ONLY on D_cal (Cal[250:]) and D_test (eval_mask)
            x_fit_mix = xf_t[aux_mask]
            x_eval_all = np.concatenate((x_cal_d, xf_t[eval_mask]))
            # estimated_weights fits LogisticRegression(cal_aux vs tgt) without using eval_all in fit?
            # Wait! estimated_weights fits on (cal_x, target_x)!
            # So we must NOT pass x_eval_all to estimated_weights directly!
            # Instead fit StandardScaler + LogisticRegression strictly on (x_aux_c, x_fit_mix),
            # then predict g(x) = clip(exp(decision) * len(x_aux_c) / len(x_fit_mix), 0.02, 50.0).
            from sklearn.linear_model import LogisticRegression
            from sklearn.pipeline import make_pipeline
            from sklearn.preprocessing import StandardScaler

            clf = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
            x_fit = np.concatenate((x_aux_c, x_fit_mix), axis=0)
            y_fit = np.concatenate((np.zeros(len(x_aux_c), dtype=int), np.ones(len(x_fit_mix), dtype=int)))
            clf.fit(x_fit, y_fit)
            prior_ratio = float(len(x_aux_c) / len(x_fit_mix))

            g_cal_f = np.clip(np.exp(clf.decision_function(x_cal_d)) * prior_ratio, 0.02, 50.0)
            g_eval_f = np.clip(np.exp(clf.decision_function(xf_t[eval_mask])) * prior_ratio, 0.02, 50.0)
            g_test_full[eval_mask] = g_eval_f

            for beta in (0.01, 0.02):
                bk = f"{beta:.2f}"
                tau_f = quantile(g_cal_f, beta)
                tau_folds[bk].append(float(tau_f))
                cal_fprs[bk].append(float((g_cal_f > tau_f).mean()))
                keep_folds[bk][eval_mask] = (g_eval_f <= tau_f)

        # Combine both blind test folds cleanly (all 1000 cases in denominator, q_cal_split from Cal[250:])
        hit_split = sc_t <= q_cal_split
        width_split = 2.0 * q_cal_split * wd_t
        pt_err = pe_t > 0.15
        base_split = {
            "coverage": hit_split,
            "width": width_split,
            "pixel": hit_split,
            "top_coverage": hit_split,
            "top_width": width_split,
            "infinite": np.zeros(len(sc_t), dtype=bool),
        }
        curve_split = gate_point(g_test_full, pt_err, is_ood, base_split, {"gate_p_test_thresholds": []})
        split_ops = {}
        for bk in ("0.01", "0.02"):
            keep = keep_folds[bk]
            split_ops[bk] = {
                "tau": float(np.mean(tau_folds[bk])),
                "cal_fpr_realized": float(np.mean(cal_fprs[bk])),
                "id_reject": float((~keep[~is_ood]).mean()),
                "ood_reject": float((~keep[is_ood]).mean()),
                "n_accepted": int(keep.sum()),
                "n_total": int(len(keep)),
                "accepted_coverage": float(hit_split[keep].mean()) if keep.any() else None,
                "accepted_width": float(width_split[keep].mean()) if keep.any() else None,
                "accepted_point_failure": float(pt_err[keep].mean()) if keep.any() else None,
            }
        res_seed = {
            "split_fit_logistic_250": {
                "auroc": float(roc_auc_score(is_ood, g_test_full)),
                "point_aurc": float(curve_split["point_aurc"]),
                "q90_cal250": float(q_cal_split),
                "operations": split_ops,
            }
        }

        # --- 2) Transductive (full-Cal 500 empirical control) ---
        wc_tr, wt_tr = estimated_weights(xf_c, xf_t, w_opts)
        res_seed["transductive_logistic_500"] = _eval_gate_fold(
            sc_c, sc_t, wc_tr, wt_tr, wd_t, pe_t, is_ood, q_locked, betas=(0.01, 0.02),
        )

        # --- 3) Predetermined Parameter-Free Spectral Energy Gate (Burgers) ---
        if has_spectral:
            g_spec_c = xf_c[:, -1]
            g_spec_t = xf_t[:, -1]
            res_seed["predetermined_spectral_500"] = _eval_gate_fold(
                sc_c, sc_t, g_spec_c, g_spec_t, wd_t, pe_t, is_ood, q_locked, betas=(0.01, 0.02),
            )
            res_seed["predetermined_spectral_250"] = _eval_gate_fold(
                sc_cal_d, sc_t, g_spec_c[250:], g_spec_t, wd_t, pe_t, is_ood, q_cal_split, betas=(0.01, 0.02),
            )

        per_seed[str(seed)] = res_seed

    # Aggregate 5 seeds
    summary = {}
    first = per_seed[str(SEEDS[0])]
    for gk in first:
        g_sum = {
            "auroc": _seed_stats([per_seed[str(s)][gk]["auroc"] for s in SEEDS]),
            "point_aurc": _seed_stats([per_seed[str(s)][gk]["point_aurc"] for s in SEEDS]),
            "operations": {},
        }
        for bk in ("0.01", "0.02"):
            op_keys = list(first[gk]["operations"][bk].keys())
            g_sum["operations"][bk] = {
                mk: _seed_stats([per_seed[str(s)][gk]["operations"][bk][mk] for s in SEEDS])
                for mk in op_keys
            }
        summary[gk] = g_sum

    return {"summary": summary, "per_seed": per_seed}


def run_task2_splitfit_gates():
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = perf_counter()
    print("[Rev6 Task 2] Running strict 3-role disjoint Split-Fit input gate verification...", flush=True)

    darcy_res = _run_benchmark_gates("darcy", "grid64_cal", "grid64_id_test_64", "grid64_ood_b_64", "_input", has_spectral=False)
    burgers_res = _run_benchmark_gates("burgers", "cal", "id", "ood_high", "_spectrum", has_spectral=True)

    for bname, res in (("Darcy OOD-B", darcy_res), ("Burgers High-OOD", burgers_res)):
        for gk, gs in res["summary"].items():
            op1 = gs["operations"]["0.01"]
            print(f"  [{bname:16s} | {gk:27s}] AUROC={gs['auroc']['mean']:.4f}, "
                  f"ID_rej@1%={100*op1['id_reject']['mean']:.2f}%, OOD_rej={100*op1['ood_reject']['mean']:.2f}%, "
                  f"n_acc={op1['n_accepted']['mean']:.1f}, cov={100*op1['accepted_coverage']['mean']:.2f}%, "
                  f"w={op1['accepted_width']['mean']:.4f}", flush=True)

    out = {
        "seeds": list(SEEDS),
        "elapsed_s": perf_counter() - t0,
        "darcy_ood_b_equal_mix": darcy_res,
        "burgers_high_ood_equal_mix": burgers_res,
    }
    path = OUT / "task2_splitfit_gates.json"
    path.write_text(json.dumps(finite_json(out), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[Rev6 Task 2] Done in {out['elapsed_s']:.1f}s -> {path}", flush=True)
    return out


if __name__ == "__main__":
    run_task2_splitfit_gates()
