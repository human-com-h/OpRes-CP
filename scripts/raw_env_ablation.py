"""Read-only zero-retraining ablation for `|R| + env.` across 5 locked seeds.

Reads frozen FNO checkpoints and locked datasets from
`results/phase3_revision/cache/{darcy,burgers,allen_cahn}/seed_{42,137,314,271,811}`
using identical locked hyperparameters (l_phys, rho_rel=0.10, lambda=0.85,
boundary modes, and Cal/Test splits) as `scripts/phase3_{darcy,burgers,allen_cahn}.py`.

Writes only `results/phase3_revision_v12/raw_env_ablation.json`.
"""

import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import burgers_phase1_ops as burg_ops
from allen_cahn_phase2_probe import reconstruct as ac_reconstruct, scale as ac_scale
from darcy_data import apply_operator
from darcy_day15 import arrays
from darcy_day15_ops import lift, mixture, physical_scale
from phase2d import batches, take
from phase2d_data import Protocol
from phase3_common import calibrate, compare, envelope, field_row, finite_json, mix
from phase3_summarize import SEEDS, STAGE, stat


CACHE = Path("results/phase3_revision/cache")
OUT = Path("results/phase3_revision_v12/raw_env_ablation.json")


def _frozen_dir(seed):
    return STAGE / "phase2d_frozen" / f"seed_{seed}"


def _predict_all(protocol, model, data, grid, frames, batch=16):
    inputs, truth = protocol.split(data, grid, frames)
    preds = []
    for sl in batches(len(truth), batch):
        preds.append(protocol.predict(model, take(inputs, sl), grid, frames).astype(float))
    return inputs, truth, np.concatenate(preds, axis=0)


def _seed_summary(per_seed, split, method, key):
    vals = [per_seed[str(s)]["metrics"][split][method]["0.1"][key] for s in SEEDS]
    _, avg, sd, lo, hi = stat(vals)
    return {
        "mean": avg,
        "sd": sd,
        "ci95_low": lo,
        "ci95_high": hi,
        "per_seed": {str(s): float(v) for s, v in zip(SEEDS, vals)},
    }


def eval_darcy(device):
    per_seed = {}
    for seed in SEEDS:
        root = CACHE / "darcy" / f"seed_{seed}"
        p = Protocol("darcy", seed, 64, root, _frozen_dir(seed), device)
        model = p.open_frozen()
        cfg, inv, lam = p.config, p.plan["inverse"], p.plan["lambda"]
        rows = {}
        for split in ("cal", "id_test", "ood_a", "ood_b"):
            data = arrays(root / "data" / f"{split}.npz")
            inputs, truth, pred = _predict_all(p, model, data, 64, None, batch=32)
            a = inputs[0].astype(float)
            r = apply_operator(a, pred) - 1.0
            z = lift(inv, a, r)
            s_raw = mixture(envelope(r, 0, 2, "reflect", cfg["relative_floor"]), lam)
            s_raw_env = mixture(physical_scale(r, cfg), lam)
            s_opres = mixture(physical_scale(z, cfg), lam)
            rows[split] = {
                "raw": field_row(pred, truth, s_raw),
                "raw_env": field_row(pred, truth, s_raw_env),
                "opres": field_row(pred, truth, s_opres),
            }
        cal = rows.pop("cal")
        th = calibrate(cal)
        per_seed[str(seed)] = {
            "thresholds": th,
            "metrics": {sp: compare(r, th) for sp, r in rows.items()},
        }
        print(f"[Darcy] seed {seed} done", flush=True)
    return per_seed


def eval_burgers(device):
    per_seed = {}
    for seed in SEEDS:
        root = CACHE / "burgers" / f"seed_{seed}"
        p = Protocol("burgers", seed, 64, root, _frozen_dir(seed), device)
        model = p.open_frozen()
        cfg = p.config
        lam = 0.85
        floor = cfg["envelope_relative_floor"]
        rows = {}
        for split in ("cal", "id", "ood", "ood_high"):
            data = arrays(root / "data" / f"{split}.npz")
            inputs, truth, pred = _predict_all(p, model, data, 64, p.frames, batch=32)
            initial, nu = inputs
            full = np.concatenate((initial[:, None], pred), axis=1)
            r = burg_ops.trajectory_residual(full, nu, cfg)
            z = burg_ops.lift("adv_diff", full, r, nu, cfg)
            radius = cfg["spatial_radius"] * pred.shape[-1] / (2 * np.pi)
            s_raw = mix(envelope(r, 0, 1, "wrap", floor), lam)
            s_raw_env = mix(envelope(r, radius, 1, "wrap", floor), lam)
            s_opres = mix(envelope(z, radius, 1, "wrap", floor), lam)
            rows[split] = {
                "raw": field_row(pred, truth, s_raw),
                "raw_env": field_row(pred, truth, s_raw_env),
                "opres": field_row(pred, truth, s_opres),
            }
        cal = rows.pop("cal")
        th = calibrate(cal)
        per_seed[str(seed)] = {
            "thresholds": th,
            "metrics": {sp: compare(r, th) for sp, r in rows.items()},
        }
        print(f"[Burgers] seed {seed} done", flush=True)
    return per_seed


def eval_allen_cahn(device):
    per_seed = {}
    for seed in SEEDS:
        root = CACHE / "allen_cahn" / f"seed_{seed}"
        p = Protocol("allen_cahn", seed, 64, root, _frozen_dir(seed), device)
        model = p.open_frozen()
        cfg = p.config
        rows = {}
        for split in ("cal", "id", "ood"):
            data = arrays(root / "data" / f"{split}.npz")
            inputs, truth, pred = _predict_all(p, model, data, 64, p.cal_frames, batch=16)
            initial, nu, rho = inputs
            full = np.concatenate((initial[:, None], pred), axis=1)
            z, r = ac_reconstruct(full, nu, rho, cfg, "reaction_strang")
            s_raw = mix(envelope(r, 0, 2, "wrap", 0.1), cfg["lambda"])
            s_raw_env = ac_scale(r, cfg)
            s_opres = ac_scale(z, cfg)
            rows[split] = {
                "raw": field_row(pred, truth, s_raw),
                "raw_env": field_row(pred, truth, s_raw_env),
                "opres": field_row(pred, truth, s_opres),
            }
        cal = rows.pop("cal")
        th = calibrate(cal)
        per_seed[str(seed)] = {
            "thresholds": th,
            "metrics": {sp: compare(r, th) for sp, r in rows.items()},
        }
        print(f"[Allen-Cahn] seed {seed} done", flush=True)
    return per_seed


def main():
    t0 = perf_counter()
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running read-only |R|+env. ablation on {device}...", flush=True)

    darcy_ps = eval_darcy(device)
    burgers_ps = eval_burgers(device)
    ac_ps = eval_allen_cahn(device)

    summary = {}
    for pde, ps, splits in (
        ("darcy", darcy_ps, ("id_test", "ood_a", "ood_b")),
        ("burgers", burgers_ps, ("id", "ood", "ood_high")),
        ("allen_cahn", ac_ps, ("id", "ood")),
    ):
        summary[pde] = {}
        for sp in splits:
            summary[pde][sp] = {}
            for m in ("raw", "raw_env", "opres"):
                summary[pde][sp][m] = {
                    "coverage": _seed_summary(ps, sp, m, "coverage"),
                    "width": _seed_summary(ps, sp, m, "width"),
                    "matched_width": _seed_summary(ps, sp, m, "matched_width"),
                }

    out = {
        "seeds": list(SEEDS),
        "alpha": 0.10,
        "elapsed_s": perf_counter() - t0,
        "summary": summary,
        "per_seed": {
            "darcy": darcy_ps,
            "burgers": burgers_ps,
            "allen_cahn": ac_ps,
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(finite_json(out), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT} in {out['elapsed_s']:.1f}s.\n")
    for pde, sp_list in (("darcy", ("id_test", "ood_a", "ood_b")), ("burgers", ("id", "ood", "ood_high")), ("allen_cahn", ("id", "ood"))):
        for sp in sp_list:
            print(f"=== {pde} / {sp} ===")
            for m in ("raw", "raw_env", "opres"):
                s = summary[pde][sp][m]
                print(f"  {m:8s}: cov={100*s['coverage']['mean']:6.2f}%  act_w={s['width']['mean']:.5f}  m90_w={s['matched_width']['mean']:.5f}")


if __name__ == "__main__":
    main()
