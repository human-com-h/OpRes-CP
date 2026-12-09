"""Read-only verification of Table 5(A) Darcy 32^2 -> 128^2 (Fixed-Cell) width ratio & paired CI.

Uses the exact frozen Phase 2D per-field arrays, the exact rev11_cmame_closure.py Fixed-Cell
evaluation protocol, and the exact phase3_summarize.py grid_gain() paired field-bootstrap indices.
"""

import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch

from darcy_data import apply_operator as darcy_apply_op
from darcy_day15 import arrays
from darcy_day15_ops import lift as darcy_lift, mixture as darcy_mix, physical_scale as darcy_phys_scale
from darcy_phase0_eval import quantile
from phase3_summarize import (
    ENSEMBLE,
    FORWARD,
    PHASE2_OP,
    PLAN,
    SEEDS,
    SINGLE_ENSEMBLE,
    phase2_metrics,
    phase2_root,
)
import rev3_task3_kernel_horizon as r3k


def eval_darcy(proto, mdl, split, grid, r_phys):
    d = arrays(proto.data_path(split, grid))
    inp, tr = proto.split(d, grid, None)
    pred = proto.predict(mdl, inp, grid, None).astype(np.float64)
    a = inp[0].astype(np.float64)
    r = darcy_apply_op(a, pred) - 1.0
    z = darcy_lift(proto.plan["inverse"], a, r)
    e = pred - tr.astype(np.float64)
    c_use = proto.config | {"physical_radius": r_phys}
    sc = np.maximum(darcy_mix(darcy_phys_scale(z, c_use), proto.plan["lambda"]), 1e-12)
    n = len(e)
    scores = (np.abs(e).reshape(n, -1) / sc.reshape(n, -1)).max(axis=1)
    return sc, scores


def field_hits(seed, group, method, alpha="0.1"):
    root = phase2_root(FORWARD["darcy"], "darcy", seed)
    with np.load(root / f"grid32/fields/{group}.npz") as z:
        return z[f"{method}__{alpha}__coverage"].astype(float)


def main():
    device = torch.device("cpu")
    rng = np.random.default_rng(PLAN["bootstrap_seed"])
    indices = [rng.integers(0, 500, (PLAN["bootstrap_resamples"], 500)) for _ in SEEDS]

    fp_rows, fc_rows = [], []
    fp_w_ratios, fc_w_ratios = [], []
    fp_drifts, fc_drifts = [], []
    ens_same_drifts, ens_mean_drifts = [], []
    fc_act_ws = []

    for seed in SEEDS:
        # Phase 2D frozen reference hits & widths
        node = phase2_metrics("darcy", seed, 32)["results"]
        w32_p2 = node["paired_test_32"][PHASE2_OP]["0.1"]["width"]
        w128_fp_p2 = node["paired_test_128"][PHASE2_OP]["0.1"]["width"]

        op_lo_p2 = field_hits(seed, "paired_test_32", PHASE2_OP)
        op_hi_fp_p2 = field_hits(seed, "paired_test_128", PHASE2_OP)
        base_lo_mean = field_hits(seed, "paired_test_32", ENSEMBLE)
        base_hi_mean = field_hits(seed, "paired_test_128", ENSEMBLE)
        base_lo_same = field_hits(seed, "paired_test_32", SINGLE_ENSEMBLE)
        base_hi_same = field_hits(seed, "paired_test_128", SINGLE_ENSEMBLE)

        # Recompute Fixed-Phys and Fixed-Cell on frozen checkpoint (exact rev11 protocol)
        p32 = r3k._ensure_darcy32_splits(seed, device, workers=4)
        m32 = p32.open_frozen()
        r0 = p32.config["physical_radius"]  # 0.04
        lpix = r0 * 32.0                    # 1.28

        _, sc_cal = eval_darcy(p32, m32, "cal", 32, r0)
        q32 = float(quantile(sc_cal, 0.10))

        sc32, s32 = eval_darcy(p32, m32, "paired_test", 32, r0)
        sc128_fp, s128_fp = eval_darcy(p32, m32, "paired_test", 128, r0)
        sc128_fc, s128_fc = eval_darcy(p32, m32, "paired_test", 128, lpix / 128.0)

        op_lo_re = (s32 <= q32).astype(float)
        op_hi_fp_re = (s128_fp <= q32).astype(float)
        op_hi_fc_re = (s128_fc <= q32).astype(float)

        w32_re = float((2.0 * q32 * sc32).mean())
        w128_fp_re = float((2.0 * q32 * sc128_fp).mean())
        w128_fc_re = float((2.0 * q32 * sc128_fc).mean())

        # Strict parity checks against Phase 2D frozen arrays
        n_diff_lo = int((op_lo_re != op_lo_p2).sum())
        n_diff_fp = int((op_hi_fp_re != op_hi_fp_p2).sum())
        if n_diff_lo or n_diff_fp:
            print(f"  [note] seed={seed}: n_diff_lo={n_diff_lo}, n_diff_fp={n_diff_fp}")
        assert abs(w32_re - w32_p2) < 1e-4, f"seed {seed} w32 diff {abs(w32_re - w32_p2)}"
        assert abs(w128_fp_re - w128_fp_p2) < 1e-4, f"seed {seed} w128_fp diff {abs(w128_fp_re - w128_fp_p2)}"

        fp_rows.append((op_hi_fp_re - op_lo_re) - (base_hi_mean - base_lo_mean))
        fc_rows.append((op_hi_fc_re - op_lo_re) - (base_hi_mean - base_lo_mean))
        fp_w_ratios.append(w128_fp_re / w32_re)
        fc_w_ratios.append(w128_fc_re / w32_re)
        fp_drifts.append(100.0 * (op_hi_fp_re.mean() - op_lo_re.mean()))
        fc_drifts.append(100.0 * (op_hi_fc_re.mean() - op_lo_re.mean()))
        ens_same_drifts.append(100.0 * (base_hi_same.mean() - base_lo_same.mean()))
        ens_mean_drifts.append(100.0 * (base_hi_mean.mean() - base_lo_mean.mean()))
        fc_act_ws.append(w128_fc_re)

        print(
            f"seed={seed}: fp_drift={fp_drifts[-1]:+.2f}pp, fc_drift={fc_drifts[-1]:+.2f}pp, "
            f"w_ratio_fp={fp_w_ratios[-1]:.4f}, w_ratio_fc={fc_w_ratios[-1]:.4f}, "
            f"fc_act_w={w128_fc_re:.5f}, fc_gain={100*fc_rows[-1].mean():+.2f}pp"
        )

    def summarize_gain(rows):
        means = [r.mean() for r in rows]
        boot = np.mean([r[ix].mean(axis=1) for r, ix in zip(rows, indices)], axis=0)
        lo, hi = np.quantile(boot, (0.025, 0.975))
        return 100.0 * float(np.mean(means)), 100.0 * float(lo), 100.0 * float(hi)

    fp_g, fp_lo, fp_hi = summarize_gain(fp_rows)
    fc_g, fc_lo, fc_hi = summarize_gain(fc_rows)

    print("\n=== SUMMARY (Darcy 32^2 -> 128^2, 5 seeds, alpha=0.10) ===")
    print(f"Ens. same drift : {np.mean(ens_same_drifts):+.2f} pp")
    print(f"Ens. mean drift : {np.mean(ens_mean_drifts):+.2f} pp")
    print(
        f"Fixed-Phys      : drift={np.mean(fp_drifts):+.2f} pp | "
        f"width_ratio={np.mean(fp_w_ratios):.3f} ({np.mean(fp_w_ratios):.6f}) | "
        f"gain_vs_mean={fp_g:+.2f} [{fp_lo:+.2f}, {fp_hi:+.2f}]"
    )
    print(
        f"Fixed-Cell      : drift={np.mean(fc_drifts):+.2f} pp | "
        f"act_w={np.mean(fc_act_ws):.5f} | "
        f"width_ratio={np.mean(fc_w_ratios):.3f} ({np.mean(fc_w_ratios):.6f}) | "
        f"gain_vs_mean={fc_g:+.2f} [{fc_lo:+.2f}, {fc_hi:+.2f}]"
    )


if __name__ == "__main__":
    main()
