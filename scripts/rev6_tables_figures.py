#!/usr/bin/env python3
"""Generate Revision v6 pure-ASCII LaTeX tables, upgraded fig10_elasticity_fem (Panel g 2x2),
and figure assets.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
R5_DIR = ROOT / "results" / "phase3_revision_v5"
R6_DIR = ROOT / "results" / "phase3_revision_v6"
OUT_TBL = ROOT / "outputs" / "tables"
OUT_FIG = ROOT / "outputs" / "figures"
PUB_TBL = OUT_TBL
PUB_FIG = OUT_FIG

for d in (OUT_TBL, OUT_FIG):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial"],
    "font.size": 8.4,
    "axes.titlesize": 9.0,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "legend.fontsize": 6.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "savefig.dpi": 300,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

OP_COLOR = "#006B62"
OP_LIGHT = "#DDF0ED"
EN_COLOR = "#C45A2A"
MC_COLOR = "#6256A5"
SLATE = "#2B5C8F"
DARK = "#1F2937"


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def fmt_val(st: dict, dec: int = 4, pct: bool = False) -> str:
    v = st["mean"] * (100.0 if pct else 1.0)
    return f"{v:.{dec}f}"


def fmt_ms(st: dict, dec: int = 3, pct: bool = False) -> str:
    m = st["mean"] * (100.0 if pct else 1.0)
    s = st["sd"] * (100.0 if pct else 1.0)
    return f"${m:.{dec}f} \\pm {s:.{dec}f}$"


def write_tex_both(name: str, text: str) -> None:
    assert all(ord(c) < 128 for c in text), f"Non-ASCII detected in {name}"
    (OUT_TBL / name).write_text(text, encoding="ascii")


# ---------------------------------------------------------------------------
# 1. Upgraded Appendix A Proposition 3 Table (Joint (2, inf) + Frac >0 / >1)
# ---------------------------------------------------------------------------
def build_prop3_table(t1_v6: dict) -> None:
    p3 = t1_v6["prop3_summary"]
    jp = t1_v6["joint_projective_summary"]

    rows = [
        ("darcy_id", r"Darcy $64^2$ ID (Liouv.)"),
        ("darcy_ood_a", r"Darcy $64^2$ OOD-A (Liouv.)"),
        ("darcy_ood_b_liouv", r"Darcy $64^2$ OOD-B (Liouv.)"),
        ("darcy_ood_b_amg", r"Darcy $64^2$ OOD-B (AMG-V2)"),
        ("lshape_id", r"L-shape $64^2$ ID (AMG-PCG2)"),
        ("burgers_id", r"Burgers $64$ ID (Adv-Diff)"),
        ("burgers_high_ood", r"Burgers $64$ High-OOD"),
        ("ac_t1_id", r"AC $64^2$ $T=1$ ID (Strang)"),
        ("elasticity_id_ux", r"2D Elast.\ $\mathcal{T}_c$ ID ($u_x$, 3-RBM)"),
        ("elasticity_id_vm", r"2D Elast.\ $\mathcal{T}_c$ ID ($\sigma_{\rm vM}$, NL)"),
    ]

    lines = [
        r"% Auto-generated Revision v6 Appendix A Proposition 3 joint verification table (pure ASCII).",
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\caption{Five-seed verification of Proposition~\ref{prop:order-bridge} (mean $\pm$ SD). Top: instance-level bound~\eqref{eq:prop3-bridge} with exact $[c_W,C_W]$, fraction with non-trivial ($\rho_{\rm lb}>0$) / certified ($\rho_{\rm lb}>1$) lower bounds, and $100.0\%$ bound compliance ($\rho_{\rm lb}\le\rho_i$). Bottom: classical worst-case $\delta_{\rm inv}$ vs.\ projective defects $\delta_{\rm proj}$ in $L^2_w$, energy $A_h$, $\ell_\infty$ (\texttt{onenormest}), and joint $(2,\infty)$ norms ($\delta_{\rm proj}^{(2,\infty)} = \inf_{c>0}\max\{\|cB_hA_h-I\|_{L^2_w}, \|cB_hA_h-I\|_\infty\}$).}",
        r"\label{tab:opres-prop3-check}",
        r"\fittable{%",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textbf{(A) Proposition~\ref{prop:order-bridge} instance-level bound $\rho_{\rm lb} \le \rho_i$ across all five PDE families ($100.0\%$ compliance throughout):}} \\",
        r"Benchmark / split & $[c_W, C_W]$ & $\eta_2(c^*)$ & $\eta_\infty(c^*)$ & $\kappa_e$ & $\gamma_\ell$ & $\rho_{\rm lb}$ & $\rho_i$ (meas.) & Frac $>0 / >1$ (\%) \\",
        r"\midrule",
    ]
    for rk, rlbl in rows:
        d = p3[rk]
        cw, Cw = d["c_W"]["mean"], d["C_W"]["mean"]
        f0 = 100.0 * d["frac_nontrivial_gt_0"]["mean"]
        f1 = 100.0 * d["frac_lb_gt_1"]["mean"]
        lines.append(
            f"{rlbl} & $[{cw:.2f},{Cw:.2f}]$ & {fmt_ms(d['eta2_mean'],3)} & {fmt_ms(d['eta_inf_mean'],3)} & "
            f"{fmt_ms(d['kappa_e_mean'],2)} & {fmt_ms(d['gamma_l_mean'],3)} & {fmt_ms(d['rho_lb_mean'],3)} & "
            f"{fmt_ms(d['rho_meas_mean'],3)} & {f0:.1f} / {f1:.1f} \\\\"
        )

    lines += [
        r"\midrule",
        r"\multicolumn{9}{l}{\textbf{(B) Linear elliptic worst-case $\delta_{\rm inv}$ vs.\ projective $\delta_{\rm proj}$ across $L^2_w$, energy $A_h$, $\ell_\infty$, and joint $(2,\infty)$ norms:}} \\",
        r"Domain / split & Operator $B_h$ & $\delta_{\rm inv}^{L^2_w}$ & $\delta_{\rm proj}^{L^2_w}$ & $\delta_{\rm inv}^{A_h}$ & $\delta_{\rm proj}^{A_h}$ & $\delta_{\rm inv}^{\infty\to\infty}$ & $\delta_{\rm proj}^{\infty\to\infty}$ & $\delta_{\rm proj}^{(2,\infty)}$ ($c^*$) \\",
        r"\midrule",
    ]
    p_rows = [
        ("darcy_rect_id_test", "liouville", r"Darcy $64^2$ ID", "Liouville DST-II"),
        ("darcy_rect_id_test", "amg_v2", r"Darcy $64^2$ ID", "AMG-V2"),
        ("darcy_rect_ood_b", "liouville", r"Darcy $64^2$ OOD-B", "Liouville DST-II"),
        ("darcy_rect_ood_b", "amg_v2", r"Darcy $64^2$ OOD-B", "AMG-V2"),
        ("lshape_id", "amg_v2", r"L-shape $64^2$ ID", "AMG-V2"),
        ("elasticity_id", "mode2", r"2D Elast.\ $\mathcal{T}_c$ ID", "2-Mode SA-AMG"),
        ("elasticity_id", "mode3_rbm", r"2D Elast.\ $\mathcal{T}_c$ ID", "3-RBM SA-AMG"),
        ("elasticity_ood", "mode2", r"2D Elast.\ OOD-Lam\'e", "2-Mode SA-AMG"),
        ("elasticity_ood", "mode3_rbm", r"2D Elast.\ OOD-Lam\'e", "3-RBM SA-AMG"),
    ]
    for pk, opk, dlbl, onm in p_rows:
        m = jp[pk][opk]
        lines.append(
            f"{dlbl} & {onm} & "
            f"{fmt_ms(m['delta_inv_l2w'],2)} & {fmt_ms(m['delta_proj_l2w'],3)} & "
            f"{fmt_ms(m['delta_inv_en'],2)} & {fmt_ms(m['delta_proj_en'],3)} & "
            f"{fmt_ms(m['delta_inv_inf'],2)} & {fmt_ms(m['delta_proj_inf'],3)} & "
            f"${m['delta_proj_joint_2_inf']['mean']:.3f}\\;({m['c_opt_joint']['mean']:.2f})$ \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    write_tex_both("rev6_prop3_table.tex", "\n".join(lines) + "\n")
    print("Wrote rev6_prop3_table.tex")


# ---------------------------------------------------------------------------
# 2. Strict Split-Fit vs Predetermined vs Transductive Gate Table
# ---------------------------------------------------------------------------
def build_gates_table(t2_gates: dict) -> None:
    d_sum = t2_gates["darcy_ood_b_equal_mix"]["summary"]
    b_sum = t2_gates["burgers_high_ood_equal_mix"]["summary"]

    lines = [
        r"% Auto-generated Revision v6 Supplementary Input Gate table (pure ASCII).",
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\caption{Equal-mix input-gate operating points ($500$ ID $+$ $500$ OOD $=1{,}000$ targets per formal seed; five-seed mean). \textbf{Top:} \mainthm{thm:shift} / \mainsec{sec:theory} compliant gates---either predetermined parameter-free (\texttt{Spectral energy}) or fitted via strict $3$-way disjoint $2$-fold split-fit ($\mathcal{D}_{\rm aux} = \texttt{Cal}[:250]+\texttt{Mix}_{\rm other}$, thresholded on disjoint $\mathcal{D}_{\rm cal}=\texttt{Cal}[250:]$). \textbf{Bottom:} empirical full-\texttt{Cal} ($n=500$) transductive logistic controls (outside \mainthm{thm:shift}'s disjoint independence assumption).}",
        r"\label{tab:opres-gates}",
        r"\fittable{%",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Protocol tier & Benchmark / gate & Target $\beta$ & AUROC & ID rej.\ (\%) & OOD rej.\ (\%) & Accepted $n$ & Accepted cov.\ (\%) & Accepted width \\",
        r"\midrule",
    ]
    spec_rows = [
        ("Predetermined (Thm.~2 / Sec.~4.2)", r"Burgers: Spectral energy ($n_{\rm cal}=500$)", b_sum["predetermined_spectral_500"]),
        ("Predetermined (Thm.~2 / Sec.~4.2)", r"Burgers: Spectral energy ($n_{\rm cal}=250$)", b_sum["predetermined_spectral_250"]),
        ("Split-fit 250/250 (Thm.~2 / Sec.~4.2)", r"Burgers: Input logistic ratio", b_sum["split_fit_logistic_250"]),
        ("Split-fit 250/250 (Thm.~2 / Sec.~4.2)", r"Darcy OOD-B: Input logistic ratio", d_sum["split_fit_logistic_250"]),
    ]
    trans_rows = [
        ("Transductive (500 empirical ctrl.)", r"Burgers: Full-Cal logistic ratio", b_sum["transductive_logistic_500"]),
        ("Transductive (500 empirical ctrl.)", r"Darcy OOD-B: Full-Cal logistic ratio", d_sum["transductive_logistic_500"]),
    ]
    for grp, (tier, blbl, gs) in ([("top", r) for r in spec_rows] + [("bot", r) for r in trans_rows]):
        if grp == "bot" and tier == trans_rows[0][0] and blbl == trans_rows[0][1]:
            lines.append(r"\midrule")
        for beta in ("0.01", "0.02"):
            op = gs["operations"][beta]
            b_pct = int(round(100 * float(beta)))
            lines.append(
                f"{tier} & {blbl} & {b_pct}\\% & {gs['auroc']['mean']:.4f} & "
                f"{100.0*op['id_reject']['mean']:.2f} & {100.0*op['ood_reject']['mean']:.2f} & "
                f"{op['n_accepted']['mean']:.1f} & {100.0*op['accepted_coverage']['mean']:.2f} & "
                f"{op['accepted_width']['mean']:.4f} \\\\"
            )
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    write_tex_both("rev6_gates_table.tex", "\n".join(lines) + "\n")
    print("Wrote rev6_gates_table.tex")


# ---------------------------------------------------------------------------
# 3. Perforated Plate Main Table (with 2x2 & Mabtoul CW)
# ---------------------------------------------------------------------------
def build_rev6_plate_main_table(t2_v5: dict, t3_v6: dict) -> None:
    sp5 = t2_v5["summary"]["splits"]
    sp6 = t3_v6["summary"]["splits"]

    # Sanity parity check on identical frozen predictions
    for spk in ("id", "fine_paired", "ood_lame"):
        d5 = sp5[spk]["displacement"]["OpRes-CP (3-RBM Local-h)"]["matched90_width"]["mean"]
        d6 = sp6[spk]["displacement"]["OpRes-CP (3-RBM Local-h)"]["matched90_width"]["mean"]
        assert abs(d5 - d6) < 1e-10, f"Plate parity mismatch on {spk}: {d5} vs {d6}"

    def _get(src, spk, kind, key):
        return (sp6 if src == 6 else sp5)[spk][kind][key]

    # Rows: (label, src_d, key_d, src_v, key_v)
    rows = [
        ("Uniform-CP", 5, "Uniform-CP", 5, "Uniform-CP"),
        ("FEM BR/Verf\\\"urth + CP", 5, "BR/Verfurth FEM + CP", 5, "BR/Verfurth FEM + CP"),
        ("Zienkiewicz--Zhu + CP", 5, "Zienkiewicz-Zhu + CP", 5, "Zienkiewicz-Zhu + CP"),
        ("Mabtoul-adapted CW (GBR)", 6, "Mabtoul-adapted CW (GBR)", 6, "Mabtoul-adapted CW (GBR)"),
        ("Jha Corr.\\ + Uniform-CP", 5, "Jha Corrector + Unif-CP", 5, "Jha Corrector + Unif-CP"),
        ("Jha Corr.\\ + OpRes-CP", 5, "Jha Corrector + OpRes-CP", 5, "Jha Corrector + OpRes-CP"),
        ("5-DeepONet Ens.\\ (same)", 5, "5-Ens. (same center)", 5, "5-Ens. (same center)"),
        ("5-DeepONet Ens.\\ (mean)", 5, "5-Ens. (mean center)", 5, "5-Ens. (mean center)"),
        ("Unsigned 3-RBM SA-AMG", 5, "Unsigned Vector SA-AMG-V2", 5, "Unsigned Vector SA-AMG-V2"),
        ("OpRes (2-mode Fixed-$\\ell$ + Gat.)", 6, "OpRes-CP (2-mode Fixed-l)", 6, "OpRes-CP (2-mode Fixed-l + Gateaux)"),
        ("OpRes (2-mode Fixed-$\\ell$ + NL)", 6, "OpRes-CP (2-mode Fixed-l)", 6, "OpRes-CP (2-mode Fixed-l + NL-Diff)"),
        ("OpRes (3-RBM Fixed-$\\ell$ + Gat.)", 6, "OpRes-CP (3-RBM Fixed-l)", 6, "OpRes-CP (3-RBM Fixed-l + Gateaux)"),
        ("OpRes (3-RBM Fixed-$\\ell$ + NL)", 6, "OpRes-CP (3-RBM Fixed-l)", 6, "OpRes-CP (3-RBM Fixed-l + NL-Diff)"),
        ("OpRes (3-RBM Local-$h$ + Gat.)", 6, "OpRes-CP (3-RBM Local-h)", 6, "OpRes-CP (3-RBM Local-h + Gateaux)"),
        ("\\textbf{OpRes (3-RBM Local-$h$ + NL)}", 6, "OpRes-CP (3-RBM Local-h)", 6, "OpRes-CP (3-RBM Local-h + NL-Diff)"),
        ("OpRes (Exact $K^{-1}$, Local-$h$ + NL)", 5, "OpRes-CP (Exact K^-1, Local-h)", 5, "OpRes-CP (Exact K^-1, Local-h + NL-Diff)"),
    ]

    lines = [
        r"% Auto-generated Revision v6 main Perforated Plate 2D elasticity table (pure ASCII).",
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.35pt}",
        r"\caption{Five-seed 2D plane-strain linear elasticity FEM benchmark on $\Omega_{\rm plate}=(0,1)^2\setminus B_{0.20}(0.5,0.5)$ ($\alpha=0.10$; coarse $\mathcal{T}_c$: $1{,}164$ nodes, fine $\mathcal{T}_f$: $4{,}144$ nodes; zero retraining). Entries report simultaneous coverage (\%) / matched-$90\%$ full width for $\mathbf u_h$ and elementwise $P_1$ $\sigma_{\rm vM}$ (bottom: continuous nodal $\sigma_{\rm vM}^*$). Full $2\times 2$ stress/envelope ablation exposes non-additive synergy between \texttt{Local-$h$} ($c_h=1.5$) and \texttt{NL-Diff} on $\mathcal{T}_f$, while narrowing ID widths $7.2$--$9.3\times$ vs.\ ensembles and outperforming Mabtoul CW-Adaptive (GBR). Full SDs, actual widths, and bootstrap CIs appear in \supptab{tab:opres-elasticity-v5-ablation}.}",
        r"\label{tab:opres-elasticity}",
        r"\fittable{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Vector displacement $\mathbf u_h$ (cov.\ / m90 w)} & \multicolumn{3}{c}{Derived von Mises stress $\sigma_{\rm vM}$ (cov.\ / m90 w)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Method & ID ($\mathcal{T}_c$) & Paired Fine ($\mathcal{T}_f$) & OOD-Lam\'e & ID ($\mathcal{T}_c$) & Paired Fine ($\mathcal{T}_f$) & OOD-Lam\'e \\",
        r"\midrule",
    ]
    for lbl, sd, kd, sv, kv in rows:
        d_id, d_fn, d_oo = _get(sd, "id", "displacement", kd), _get(sd, "fine_paired", "displacement", kd), _get(sd, "ood_lame", "displacement", kd)
        v_id, v_fn, v_oo = _get(sv, "id", "von_mises_elem", kv), _get(sv, "fine_paired", "von_mises_elem", kv), _get(sv, "ood_lame", "von_mises_elem", kv)
        lines.append(
            f"{lbl} & "
            f"{fmt_val(d_id['coverage'],2,True)}/{fmt_val(d_id['matched90_width'],4)} & "
            f"{fmt_val(d_fn['coverage'],2,True)}/{fmt_val(d_fn['matched90_width'],4)} & "
            f"{fmt_val(d_oo['coverage'],2,True)}/{fmt_val(d_oo['matched90_width'],4)} & "
            f"{fmt_val(v_id['coverage'],2,True)}/{fmt_val(v_id['matched90_width'],3)} & "
            f"{fmt_val(v_fn['coverage'],2,True)}/{fmt_val(v_fn['matched90_width'],3)} & "
            f"{fmt_val(v_oo['coverage'],2,True)}/{fmt_val(v_oo['matched90_width'],3)} \\\\"
        )

    lines.append(r"\midrule")
    for nlbl, src, mk in (
        (r"\textbf{Nodal $\sigma_{\rm vM}^*$}: OpRes (3-RBM Local-$h$ + NL)", 6, "OpRes-CP (3-RBM Local-h + NL-Diff)"),
        (r"\textbf{Nodal $\sigma_{\rm vM}^*$}: Mabtoul-adapted CW (GBR)", 6, "Mabtoul-adapted CW (GBR)"),
        (r"\textbf{Nodal $\sigma_{\rm vM}^*$}: 5-Ens.\ (mean)", 6, "5-Ens. (mean center)"),
    ):
        vn_id = _get(src, "id", "von_mises_nodal", mk)
        vn_fn = _get(src, "fine_paired", "von_mises_nodal", mk)
        vn_oo = _get(src, "ood_lame", "von_mises_nodal", mk)
        lines.append(
            f"{nlbl} & -- & -- & -- & "
            f"{fmt_val(vn_id['coverage'],2,True)}/{fmt_val(vn_id['matched90_width'],3)} & "
            f"{fmt_val(vn_fn['coverage'],2,True)}/{fmt_val(vn_fn['matched90_width'],3)} & "
            f"{fmt_val(vn_oo['coverage'],2,True)}/{fmt_val(vn_oo['matched90_width'],3)} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    write_tex_both("rev6_elasticity_main.tex", "\n".join(lines) + "\n")
    print("Wrote rev6_elasticity_main.tex")


# ---------------------------------------------------------------------------
# 4. 4:1 Partially Clamped Cantilever Compact Main Table
# ---------------------------------------------------------------------------
def build_rev6_cantilever_main_table(t4_cant: dict) -> None:
    sp = t4_cant["summary"]["splits"]
    ec = t4_cant["summary"]["energy_contraction"]
    mc = t4_cant["meshes"]["coarse"]
    mf = t4_cant["meshes"]["fine"]

    rows = [
        ("Uniform-CP", "Uniform-CP", "Uniform-CP"),
        ("FEM BR/Verf\\\"urth + CP", "BR/Verfurth FEM + CP", "BR/Verfurth FEM + CP"),
        ("Zienkiewicz--Zhu + CP", "Zienkiewicz-Zhu + CP", "Zienkiewicz-Zhu + CP"),
        ("Mabtoul-adapted CW (GBR)", "Mabtoul-adapted CW (GBR)", "Mabtoul-adapted CW (GBR)"),
        ("Jha Corr.\\ + Uniform-CP", "Jha Corrector + Unif-CP", "Jha Corrector + Unif-CP"),
        ("Jha Corr.\\ + OpRes-CP", "Jha Corrector + OpRes-CP", "Jha Corrector + OpRes-CP"),
        ("5-DeepONet Ens.\\ (same)", "5-Ens. (same center)", "5-Ens. (same center)"),
        ("5-DeepONet Ens.\\ (mean)", "5-Ens. (mean center)", "5-Ens. (mean center)"),
        ("OpRes (2-mode Fixed-$\\ell$ + NL)", "OpRes-CP (2-mode Fixed-l)", "OpRes-CP (2-mode Fixed-l + NL-Diff)"),
        ("OpRes (3-RBM Fixed-$\\ell$ + Gat.)", "OpRes-CP (3-RBM Fixed-l)", "OpRes-CP (3-RBM Fixed-l + Gateaux)"),
        ("\\textbf{OpRes (3-RBM Local-$h$ + NL)}", "OpRes-CP (3-RBM Local-h)", "OpRes-CP (3-RBM Local-h + NL-Diff)"),
        ("OpRes (Exact $K^{-1}$, Local-$h$ + NL)", "OpRes-CP (Exact K^-1, Local-h)", "OpRes-CP (Exact K^-1, Local-h + NL-Diff)"),
    ]
    c_h = t4_cant["config"].get("locked_c_h_vm", 1.5)
    lines = [
        r"% Auto-generated Revision v6 main 4:1 Cantilever 2D elasticity table (pure ASCII).",
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.35pt}",
        rf"\caption{{Second unstructured FEM geometry: five-seed rotation-dominated $4:1$ partially clamped cantilever ($\Omega_{{\rm cant}}=(0,4)\times(0,1)$, clamped $x=0, y\in[0.25,0.75]$; $\mathcal{{T}}_c$: {mc['n_pts']:,} nodes, $\theta_{{\min}}={mc['min_angle_deg']:.1f}^\circ$; $\mathcal{{T}}_f$: {mf['n_pts']:,} nodes; $\alpha=0.10$; identical $3$-RBM + \texttt{{Local-$h$}} ($c_h={c_h:.1f}$) + \texttt{{NL-Diff}} rule with no geometry-specific tuning). On this bending-dominated domain, translation-only $2$-mode AMG stalls in energy ($\|I-B_h\mathbf{{K}}_h\|_{{\mathbf{{K}}_h}}={ec['id']['mode2_energy_mean']['mean']:.3f}$ ID / ${ec['ood_lame']['mode2_energy_mean']['mean']:.3f}$ OOD) whereas $3$-RBM maintains ${ec['id']['mode3_energy_mean']['mean']:.3f}$ / ${ec['ood_lame']['mode3_energy_mean']['mean']:.3f}$. Full $2\times 2$ ablation, SDs, bootstrap CIs, and timing appear in \supptab{{tab:opres-cantilever-ablation}}.}}",
        r"\label{tab:opres-cantilever}",
        r"\fittable{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Vector displacement $\mathbf u_h$ (cov.\ / m90 w)} & \multicolumn{3}{c}{Derived von Mises stress $\sigma_{\rm vM}$ (cov.\ / m90 w)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Method & ID ($\mathcal{T}_c$) & Paired Fine ($\mathcal{T}_f$) & OOD-Lam\'e & ID ($\mathcal{T}_c$) & Paired Fine ($\mathcal{T}_f$) & OOD-Lam\'e \\",
        r"\midrule",
    ]
    for lbl, kd, kv in rows:
        d_id, d_fn, d_oo = sp["id"]["displacement"][kd], sp["fine_paired"]["displacement"][kd], sp["ood_lame"]["displacement"][kd]
        v_id, v_fn, v_oo = sp["id"]["von_mises_elem"][kv], sp["fine_paired"]["von_mises_elem"][kv], sp["ood_lame"]["von_mises_elem"][kv]
        lines.append(
            f"{lbl} & "
            f"{fmt_val(d_id['coverage'],2,True)}/{fmt_val(d_id['matched90_width'],3)} & "
            f"{fmt_val(d_fn['coverage'],2,True)}/{fmt_val(d_fn['matched90_width'],3)} & "
            f"{fmt_val(d_oo['coverage'],2,True)}/{fmt_val(d_oo['matched90_width'],3)} & "
            f"{fmt_val(v_id['coverage'],2,True)}/{fmt_val(v_id['matched90_width'],3)} & "
            f"{fmt_val(v_fn['coverage'],2,True)}/{fmt_val(v_fn['matched90_width'],3)} & "
            f"{fmt_val(v_oo['coverage'],2,True)}/{fmt_val(v_oo['matched90_width'],3)} \\\\"
        )

    lines.append(r"\midrule")
    for nlbl, mk in (
        (r"\textbf{Nodal $\sigma_{\rm vM}^*$}: OpRes (3-RBM Local-$h$ + NL)", "OpRes-CP (3-RBM Local-h + NL-Diff)"),
        (r"\textbf{Nodal $\sigma_{\rm vM}^*$}: 5-Ens.\ (mean)", "5-Ens. (mean center)"),
    ):
        vn_id, vn_fn, vn_oo = sp["id"]["von_mises_nodal"][mk], sp["fine_paired"]["von_mises_nodal"][mk], sp["ood_lame"]["von_mises_nodal"][mk]
        lines.append(
            f"{nlbl} & -- & -- & -- & "
            f"{fmt_val(vn_id['coverage'],2,True)}/{fmt_val(vn_id['matched90_width'],3)} & "
            f"{fmt_val(vn_fn['coverage'],2,True)}/{fmt_val(vn_fn['matched90_width'],3)} & "
            f"{fmt_val(vn_oo['coverage'],2,True)}/{fmt_val(vn_oo['matched90_width'],3)} \\\\"
        )
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    write_tex_both("rev6_cantilever_main.tex", "\n".join(lines) + "\n")
    print("Wrote rev6_cantilever_main.tex")


# ---------------------------------------------------------------------------
# 5. Supplementary Tables (Plate 2x2 + Mabtoul + AMG + Conv + Timing + Cantilever)
# ---------------------------------------------------------------------------
def build_rev6_elasticity_supp_tables(t2_v5: dict, t3_v6: dict, t4_cant: dict) -> None:
    sp5 = t2_v5["summary"]["splits"]
    sp6 = t3_v6["summary"]["splits"]
    bs6 = t3_v6["summary"]["bootstrap"]
    abl = t2_v5["operator_ablations"]
    tm = t2_v5["summary"]["timings"]
    hw = t2_v5["hardware"]

    # --- Plate Complete 2x2 + Mabtoul + Bootstrap CIs ---
    t_lines = [
        r"% Auto-generated Revision v6 Supplementary Elasticity & Cantilever tables (pure ASCII).",
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\caption{Complete five-seed perforated-plate $2\times 2$ stress/envelope ablation, Mabtoul CW-Adaptive (GBR), and $2{,}000$-resample paired bootstrap $95\%$ CIs (mean $\pm$ SD). Missing Revision~v5 cells (\texttt{Fixed-$\ell$ + NL-Diff} and \texttt{Local-$h$ + Gateaux}) confirm non-additive synergy on fine mesh $\mathcal{T}_f$.}",
        r"\label{tab:opres-elasticity-v5-ablation}",
        r"\fittable{%",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Target / repr. & Method & Cov.\ (\%) & Hole cov.\ (\%) & Actual w & Matched-90 w & OOD cov.\ (\%) & OOD actual w \\",
        r"\midrule",
    ]
    p_rows = [
        ("Elem. $P_1$ ($\\mathcal{T}_c$ ID)", 6, "von_mises_elem", "Mabtoul-adapted CW (GBR)", "Mabtoul CW (GBR)"),
        ("Elem. $P_1$ ($\\mathcal{T}_c$ ID)", 6, "von_mises_elem", "OpRes-CP (3-RBM Fixed-l + Gateaux)", "3-RBM Fixed-$\\ell$ + G\\^ateaux"),
        ("Elem. $P_1$ ($\\mathcal{T}_c$ ID)", 6, "von_mises_elem", "OpRes-CP (3-RBM Fixed-l + NL-Diff)", "3-RBM Fixed-$\\ell$ + NL-Diff"),
        ("Elem. $P_1$ ($\\mathcal{T}_c$ ID)", 6, "von_mises_elem", "OpRes-CP (3-RBM Local-h + Gateaux)", "3-RBM Local-$h$ + G\\^ateaux"),
        ("Elem. $P_1$ ($\\mathcal{T}_c$ ID)", 6, "von_mises_elem", "OpRes-CP (3-RBM Local-h + NL-Diff)", "\\textbf{3-RBM Local-$h$ + NL-Diff}"),
        ("Elem. $P_1$ ($\\mathcal{T}_c$ ID)", 6, "von_mises_elem", "5-Ens. (mean center)", "5-Ens.\\ (mean center)"),
        ("Elem. $P_1$ ($\\mathcal{T}_f$ Fine)", 6, "von_mises_elem", "Mabtoul-adapted CW (GBR)", "Mabtoul CW (GBR)"),
        ("Elem. $P_1$ ($\\mathcal{T}_f$ Fine)", 6, "von_mises_elem", "OpRes-CP (3-RBM Fixed-l + Gateaux)", "3-RBM Fixed-$\\ell$ + G\\^ateaux"),
        ("Elem. $P_1$ ($\\mathcal{T}_f$ Fine)", 6, "von_mises_elem", "OpRes-CP (3-RBM Fixed-l + NL-Diff)", "3-RBM Fixed-$\\ell$ + NL-Diff"),
        ("Elem. $P_1$ ($\\mathcal{T}_f$ Fine)", 6, "von_mises_elem", "OpRes-CP (3-RBM Local-h + Gateaux)", "3-RBM Local-$h$ + G\\^ateaux"),
        ("Elem. $P_1$ ($\\mathcal{T}_f$ Fine)", 6, "von_mises_elem", "OpRes-CP (3-RBM Local-h + NL-Diff)", "\\textbf{3-RBM Local-$h$ + NL-Diff}"),
        ("Nodal ZZ ($\\mathcal{T}_c$ ID)", 6, "von_mises_nodal", "Mabtoul-adapted CW (GBR)", "Mabtoul CW (GBR)"),
        ("Nodal ZZ ($\\mathcal{T}_c$ ID)", 6, "von_mises_nodal", "OpRes-CP (3-RBM Local-h + NL-Diff)", "\\textbf{3-RBM Local-$h$ + NL-Diff}"),
        ("Nodal ZZ ($\\mathcal{T}_f$ Fine)", 6, "von_mises_nodal", "OpRes-CP (3-RBM Fixed-l + Gateaux)", "3-RBM Fixed-$\\ell$ + G\\^ateaux"),
        ("Nodal ZZ ($\\mathcal{T}_f$ Fine)", 6, "von_mises_nodal", "OpRes-CP (3-RBM Fixed-l + NL-Diff)", "3-RBM Fixed-$\\ell$ + NL-Diff"),
        ("Nodal ZZ ($\\mathcal{T}_f$ Fine)", 6, "von_mises_nodal", "OpRes-CP (3-RBM Local-h + Gateaux)", "3-RBM Local-$h$ + G\\^ateaux"),
        ("Nodal ZZ ($\\mathcal{T}_f$ Fine)", 6, "von_mises_nodal", "OpRes-CP (3-RBM Local-h + NL-Diff)", "\\textbf{3-RBM Local-$h$ + NL-Diff}"),
        ("Nodal ZZ ($\\mathcal{T}_f$ Fine)", 5, "von_mises_nodal", "BR/Verfurth FEM + CP", "FEM BR + CP"),
        ("Nodal ZZ ($\\mathcal{T}_f$ Fine)", 5, "von_mises_nodal", "Zienkiewicz-Zhu + CP", "ZZ + CP"),
        ("Disp. $\\mathbf u_h$ ($\\mathcal{T}_c$ ID)", 6, "displacement", "Mabtoul-adapted CW (GBR)", "Mabtoul CW (GBR)"),
        ("Disp. $\\mathbf u_h$ ($\\mathcal{T}_c$ ID)", 6, "displacement", "OpRes-CP (3-RBM Local-h)", "\\textbf{3-RBM Local-$h$}"),
        ("Disp. $\\mathbf u_h$ ($\\mathcal{T}_f$ Fine)", 6, "displacement", "OpRes-CP (3-RBM Local-h)", "\\textbf{3-RBM Local-$h$}"),
    ]
    for tgt, src, kind, mk, mlbl in p_rows:
        sk = "fine_paired" if "Fine" in tgt else "id"
        sp_use = sp6 if src == 6 else sp5
        m = sp_use[sk][kind][mk]
        oo = sp_use["ood_lame"][kind][mk]
        dec = 4 if kind == "displacement" else 3
        t_lines.append(
            f"{tgt} & {mlbl} & {fmt_ms(m['coverage'],2,True)} & {fmt_ms(m['hole_zone_cov'],2,True)} & "
            f"{fmt_ms(m['actual_width'],dec)} & {fmt_ms(m['matched90_width'],dec)} & "
            f"{fmt_val(oo['coverage'],2,True)} & {fmt_val(oo['actual_width'],dec)} \\\\"
        )
    bd_s = bs6["id"]["displacement"]["5-Ens. (same center)"]["m90_ratio_ref_over_opres"]
    bd_m = bs6["id"]["displacement"]["5-Ens. (mean center)"]["m90_ratio_ref_over_opres"]
    bd_g = bs6["id"]["displacement"]["Mabtoul-adapted CW (GBR)"]["m90_ratio_ref_over_opres"]
    bv_m = bs6["id"]["von_mises_elem"]["5-Ens. (mean center)"]["m90_ratio_ref_over_opres"]
    bv_g = bs6["id"]["von_mises_elem"]["Mabtoul-adapted CW (GBR)"]["m90_ratio_ref_over_opres"]
    bn_m = bs6["id"]["von_mises_nodal"]["5-Ens. (mean center)"]["m90_ratio_ref_over_opres"]
    t_lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        rf"\par\smallskip\raggedright\footnotesize \textbf{{Paired bootstrap 95\% CIs (2{{,}}000 resamples, ID m90 width ratio):}} "
        rf"Disp.\ vs.\ Ens.\ (same/mean) ${bd_s['mean']:.2f}\times\,[{bd_s['boot_ci95_low']:.2f},{bd_s['boot_ci95_high']:.2f}]$ / ${bd_m['mean']:.2f}\times\,[{bd_m['boot_ci95_low']:.2f},{bd_m['boot_ci95_high']:.2f}]$, vs.\ Mabtoul ${bd_g['mean']:.2f}\times\,[{bd_g['boot_ci95_low']:.2f},{bd_g['boot_ci95_high']:.2f}]$; "
        rf"Elem.\ vM vs.\ Ens.\ (mean) ${bv_m['mean']:.2f}\times\,[{bv_m['boot_ci95_low']:.2f},{bv_m['boot_ci95_high']:.2f}]$, vs.\ Mabtoul ${bv_g['mean']:.2f}\times\,[{bv_g['boot_ci95_low']:.2f},{bv_g['boot_ci95_high']:.2f}]$; "
        rf"Nodal vM vs.\ Ens.\ ${bn_m['mean']:.2f}\times\,[{bn_m['boot_ci95_low']:.2f},{bn_m['boot_ci95_high']:.2f}]$.",
        r"\end{table}",
        "",
    ]

    # --- Plate Operator AMG scaling, Poisson sweep, Cantilever AMG, FEM convergence, Plate timing ---
    mp = abl["multiscale_plate"]
    ms_l = mp["log_log_slopes"]
    ns = abl["poisson_sweep_m3"]
    ct = abl["cantilever_partial_clamp"]

    t_lines += [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\caption{Operator ablation: translation-only $2$-mode vs.\ complete $3$-mode RBM \texttt{Vector SA-AMG-V2} across perforated-plate meshes M1--M5 ($1{,}018$--$40{,}692$ DOFs), Poisson sweep $\nu_{\rm P}\in\{0.25,0.34,0.43,0.46\}$ on M3, and $4:1$ partially clamped cantilever.}",
        r"\label{tab:opres-elasticity-amg}",
        r"\fittable{%",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textbf{(A) Perforated-plate multiscale scaling M1--M5 (solve slopes: 3-RBM $\beta=" + f"{ms_l['mode3_solve']:.2f}" + r"$, 2-mode $\beta=" + f"{ms_l['mode2_solve']:.2f}" + r"$, \texttt{spsolve} $\beta=" + f"{ms_l['spsolve']:.2f}" + r"$):}} \\",
        r"Mesh & Free DOFs & 2-m.\ $C_G/C_O$ & 3-RBM $C_G/C_O$ & 2-m.\ $\|I-BK\|_K$ & 3-RBM $\|I-BK\|_K$ & 2-m.\ $\kappa$ & 3-RBM $\kappa$ & 3-RBM solve / tot / \texttt{spsolve} (ms) \\",
        r"\midrule",
    ]
    for r in mp["levels"]:
        m2, m3 = r["mode2"], r["mode3_rbm"]
        t_lines.append(
            f"{r['label']} & {r['free_dofs']:,} & {m2['CG']:.2f}/{m2['CO']:.2f} & {m3['CG']:.2f}/{m3['CO']:.2f} & "
            f"{m2['energy_norm']['mean']:.3f} & {m3['energy_norm']['mean']:.3f} & "
            f"{m2['kappa']['mean']:.2f} & {m3['kappa']['mean']:.2f} & "
            f"{m3['solve_p50_ms']:.2f} / {m3['total_p50_ms']:.1f} / {r['spsolve_p50_ms']:.2f} \\\\"
        )
    t_lines += [
        r"\midrule",
        r"\multicolumn{9}{l}{\textbf{(B) Poisson sweep on plate M3 ($6{,}254$ DOFs) and $4:1$ partially clamped cantilever ($" + f"{ct['free_dofs']:,}" + r"$ DOFs):}} \\",
        r"Geometry & $\nu_{\rm P}$ & \multicolumn{2}{c}{2-mode $\|I-BK\|_K$ / $\kappa$} & \multicolumn{2}{c}{3-RBM $\|I-BK\|_K$ / $\kappa$} & 3-RBM $C_G/C_O$ & Defect red. & $\kappa$ red. \\",
        r"\midrule",
    ]
    for nv in ("0.25", "0.34", "0.43", "0.46"):
        d = ns[nv]
        e2, e3 = d["mode2"]["energy_norm"]["mean"], d["mode3_rbm"]["energy_norm"]["mean"]
        k2, k3 = d["mode2"]["kappa"]["mean"], d["mode3_rbm"]["kappa"]["mean"]
        t_lines.append(f"Plate M3 & {nv} & \\multicolumn{{2}}{{c}}{{{e2:.4f} / {k2:.2f}}} & \\multicolumn{{2}}{{c}}{{{e3:.4f} / {k3:.2f}}} & -- & ${e2/e3:.1f}\\times$ & ${k2/k3:.1f}\\times$ \\\\")
    for nv in ("0.30", "0.43"):
        d = ct["nu_cases"][nv]
        e2, e3 = d["mode2"]["energy_norm"]["mean"], d["mode3_rbm"]["energy_norm"]["mean"]
        k2, k3 = d["mode2"]["kappa"]["mean"], d["mode3_rbm"]["kappa"]["mean"]
        t_lines.append(f"Cantilever $4:1$ & {nv} & \\multicolumn{{2}}{{c}}{{{e2:.4f} / {k2:.1f}}} & \\multicolumn{{2}}{{c}}{{{e3:.4f} / {k3:.2f}}} & {d['mode3_rbm']['CO']:.2f} (O) / {d['mode3_rbm']['CG']:.2f} (G) & ${e2/e3:.1f}\\times$ & ${k2/k3:.1f}\\times$ \\\\")
    t_lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]

    fc = abl["fem_convergence"]
    t_lines += [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\caption{Five-seed $P_1$ finite-element reference mesh convergence across M1--M5 ($1{,}018$--$40{,}692$ free DOFs, measured against M5). Displacement $L^2$ slope $" + f"{fc['l2_slope']:.2f}" + r"$ ($O(h^2)$) and energy-norm slope $" + f"{fc['energy_slope']:.2f}" + r"$ ($O(h)$).}",
        r"\label{tab:opres-elasticity-convergence}",
        r"\fittable{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Mesh & $h_{\rm hole}$ & Free DOFs & Disp.\ rel.\ $L^2$ & Energy rel.\ err. & Hole max $\sigma_{\rm vM}$ (elem.) & Hole max $\sigma_{\rm vM}^*$ (nodal) \\",
        r"\midrule",
    ]
    for m_nm in ("M1", "M2", "M3", "M4", "M5"):
        lv = fc["levels"][m_nm]
        l2s = "-- (ref.)" if m_nm == "M5" else f"{lv['l2_rel']['mean']:.5f}"
        ens = "-- (ref.)" if m_nm == "M5" else f"{lv['energy_rel']['mean']:.5f}"
        t_lines.append(f"{m_nm} & {lv['h_hole']:.4f} & {lv['free_dofs']:,} & {l2s} & {ens} & {fmt_ms(lv['hole_max_vm_elem'],2)} & {fmt_ms(lv['hole_max_vm_nodal'],2)} \\\\")
    t_lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}", ""]

    gpu_lbl = hw["gpu"].replace("_", "\\_")
    cpu_lbl = hw["cpu"].replace("_", "\\_")
    t_lines += [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        f"\\caption{{Perforated-plate five-seed stage-by-stage P50 inference latency decomposition (ms) on $\\mathcal{{T}}_c$ ($2{{,}}266$ DOFs) and $\\mathcal{{T}}_f$ ($8{{,}}166$ DOFs) on GPU (\\texttt{{{gpu_lbl}}}) and CPU (\\texttt{{{cpu_lbl}}}).}}",
        r"\label{tab:opres-elasticity-timing}",
        r"\fittable{%",
        r"\begin{tabular}{llrr}",
        r"\toprule",
        r"Stage / pipeline configuration & Device & Coarse $\mathcal{T}_c$ (ms) & Fine $\mathcal{T}_f$ (ms) \\",
        r"\midrule",
        f"1. Single VectorDeepONet forward & GPU & {fmt_ms(tm['coarse']['single_deeponet_gpu_ms'],2)} & {fmt_ms(tm['fine']['single_deeponet_gpu_ms'],2)} \\\\",
        f"2a. FEM assembly + residual (varying $E,\\nu_{{\\rm P}}$) & CPU & {fmt_ms(tm['coarse']['fem_assembly_res_cpu_ms'],2)} & {fmt_ms(tm['fine']['fem_assembly_res_cpu_ms'],2)} \\\\",
        f"2b. Sparse residual (fixed material) & CPU & {fmt_ms(tm['coarse']['fixed_mat_spmv_res_cpu_ms'],2)} & {fmt_ms(tm['fine']['fixed_mat_spmv_res_cpu_ms'],2)} \\\\",
        f"3. 3-RBM SA-AMG-V2 hierarchy setup (varying material) & CPU & {fmt_ms(tm['coarse']['amg_setup_3rbm_cpu_ms'],2)} & {fmt_ms(tm['fine']['amg_setup_3rbm_cpu_ms'],2)} \\\\",
        f"4. 3-RBM SA-AMG-V2 $2$-V-cycle solve (Numba) & CPU & {fmt_ms(tm['coarse']['amg_solve_3rbm_cpu_ms'],2)} & {fmt_ms(tm['fine']['amg_solve_3rbm_cpu_ms'],2)} \\\\",
        f"5. Envelope + NL-Diff stress propagation & CPU & {fmt_ms(tm['coarse']['env_nldiff_cpu_ms'],2)} & {fmt_ms(tm['fine']['env_nldiff_cpu_ms'],2)} \\\\",
        r"\midrule",
        f"\\textbf{{OpRes-CP total (varying material per case)}} & GPU+CPU & {fmt_ms(tm['coarse']['per_case_varying_mat_total_ms'],2)} & {fmt_ms(tm['fine']['per_case_varying_mat_total_ms'],2)} \\\\",
        f"\\textbf{{OpRes-CP total (fixed material, multi-load)}} & GPU+CPU & {fmt_ms(tm['coarse']['fixed_mat_amortized_total_ms'],2)} & {fmt_ms(tm['fine']['fixed_mat_amortized_total_ms'],2)} \\\\",
        f"5-Member VectorDeepONet Ensemble & GPU & {fmt_ms(tm['coarse']['ensemble_5_gpu_ms'],2)} & {fmt_ms(tm['fine']['ensemble_5_gpu_ms'],2)} \\\\",
        f"Exact direct sparse solver (\\texttt{{spsolve}} only) & CPU & {fmt_ms(tm['coarse']['exact_spsolve_cpu_ms'],2)} & {fmt_ms(tm['fine']['exact_spsolve_cpu_ms'],2)} \\\\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        "",
    ]

    # --- New Table S38: Complete 4:1 Cantilever Detailed Ablation, Bootstrap CIs & Timing ---
    csp = t4_cant["summary"]["splits"]
    cbs = t4_cant["summary"]["bootstrap"]
    ctm = t4_cant["summary"]["timings"]
    cec = t4_cant["summary"]["energy_contraction"]
    t_lines += [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}",
        rf"\caption{{Complete five-seed $4:1$ partially clamped cantilever ablation (mean $\pm$ SD): $2\times 2$ stress/envelope combinations across Elem.\ $P_1$ and Nodal ZZ, clamp-corner zone coverage ($\min(d_{{c_1}},d_{{c_2}})\le 0.25$), deployed actual vs.\ matched-$90\%$ widths, and $2{{,}}000$-resample paired bootstrap $95\%$ CIs. Single VectorDeepONet training time: ${t4_cant['summary']['train_time_single_s']['mean']:.1f}$ s vs.\ $5$-Ensemble ${t4_cant['summary']['train_time_ens5_s']['mean']:.1f}$ s; P50 fixed-material amortized latency: ${ctm['coarse']['fixed_mat_amortized_total_ms']['mean']:.2f}$ ms ($\mathcal{{T}}_c$) / ${ctm['fine']['fixed_mat_amortized_total_ms']['mean']:.2f}$ ms ($\mathcal{{T}}_f$) vs.\ $5$-Ens.\ ${ctm['coarse']['ensemble_5_gpu_ms']['mean']:.2f}$ / ${ctm['fine']['ensemble_5_gpu_ms']['mean']:.2f}$ ms (varying-material total ${ctm['coarse']['per_case_varying_mat_total_ms']['mean']:.2f}$ / ${ctm['fine']['per_case_varying_mat_total_ms']['mean']:.2f}$ ms).}}",
        r"\label{tab:opres-cantilever-ablation}",
        r"\fittable{%",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Target / repr. & Method & Cov.\ (\%) & Corner cov.\ (\%) & Actual w & Matched-90 w & OOD cov.\ (\%) & OOD actual w \\",
        r"\midrule",
    ]
    c_rows = [
        ("Disp. $\\mathbf u_h$ ($\\mathcal{T}_c$ ID)", "displacement", "5-Ens. (mean center)", "5-Ens.\\ (mean center)"),
        ("Disp. $\\mathbf u_h$ ($\\mathcal{T}_c$ ID)", "displacement", "Mabtoul-adapted CW (GBR)", "Mabtoul CW (GBR)"),
        ("Disp. $\\mathbf u_h$ ($\\mathcal{T}_c$ ID)", "displacement", "OpRes-CP (2-mode Fixed-l)", "2-mode Fixed-$\\ell$"),
        ("Disp. $\\mathbf u_h$ ($\\mathcal{T}_c$ ID)", "displacement", "OpRes-CP (3-RBM Fixed-l)", "3-RBM Fixed-$\\ell$"),
        ("Disp. $\\mathbf u_h$ ($\\mathcal{T}_c$ ID)", "displacement", "OpRes-CP (3-RBM Local-h)", "\\textbf{3-RBM Local-$h$}"),
        ("Disp. $\\mathbf u_h$ ($\\mathcal{T}_f$ Fine)", "displacement", "OpRes-CP (3-RBM Local-h)", "\\textbf{3-RBM Local-$h$}"),
        ("Elem. $P_1$ ($\\mathcal{T}_c$ ID)", "von_mises_elem", "5-Ens. (mean center)", "5-Ens.\\ (mean center)"),
        ("Elem. $P_1$ ($\\mathcal{T}_c$ ID)", "von_mises_elem", "Mabtoul-adapted CW (GBR)", "Mabtoul CW (GBR)"),
        ("Elem. $P_1$ ($\\mathcal{T}_c$ ID)", "von_mises_elem", "OpRes-CP (3-RBM Fixed-l + Gateaux)", "3-RBM Fixed-$\\ell$ + G\\^ateaux"),
        ("Elem. $P_1$ ($\\mathcal{T}_c$ ID)", "von_mises_elem", "OpRes-CP (3-RBM Fixed-l + NL-Diff)", "3-RBM Fixed-$\\ell$ + NL-Diff"),
        ("Elem. $P_1$ ($\\mathcal{T}_c$ ID)", "von_mises_elem", "OpRes-CP (3-RBM Local-h + Gateaux)", "3-RBM Local-$h$ + G\\^ateaux"),
        ("Elem. $P_1$ ($\\mathcal{T}_c$ ID)", "von_mises_elem", "OpRes-CP (3-RBM Local-h + NL-Diff)", "\\textbf{3-RBM Local-$h$ + NL-Diff}"),
        ("Elem. $P_1$ ($\\mathcal{T}_f$ Fine)", "von_mises_elem", "BR/Verfurth FEM + CP", "FEM BR + CP"),
        ("Elem. $P_1$ ($\\mathcal{T}_f$ Fine)", "von_mises_elem", "Zienkiewicz-Zhu + CP", "ZZ + CP"),
        ("Elem. $P_1$ ($\\mathcal{T}_f$ Fine)", "von_mises_elem", "OpRes-CP (3-RBM Fixed-l + Gateaux)", "3-RBM Fixed-$\\ell$ + G\\^ateaux"),
        ("Elem. $P_1$ ($\\mathcal{T}_f$ Fine)", "von_mises_elem", "OpRes-CP (3-RBM Fixed-l + NL-Diff)", "3-RBM Fixed-$\\ell$ + NL-Diff"),
        ("Elem. $P_1$ ($\\mathcal{T}_f$ Fine)", "von_mises_elem", "OpRes-CP (3-RBM Local-h + Gateaux)", "3-RBM Local-$h$ + G\\^ateaux"),
        ("Elem. $P_1$ ($\\mathcal{T}_f$ Fine)", "von_mises_elem", "OpRes-CP (3-RBM Local-h + NL-Diff)", "\\textbf{3-RBM Local-$h$ + NL-Diff}"),
        ("Nodal ZZ ($\\mathcal{T}_c$ ID)", "von_mises_nodal", "OpRes-CP (3-RBM Local-h + NL-Diff)", "\\textbf{3-RBM Local-$h$ + NL-Diff}"),
        ("Nodal ZZ ($\\mathcal{T}_f$ Fine)", "von_mises_nodal", "OpRes-CP (3-RBM Local-h + NL-Diff)", "\\textbf{3-RBM Local-$h$ + NL-Diff}"),
    ]
    for tgt, kind, mk, mlbl in c_rows:
        sk = "fine_paired" if "Fine" in tgt else "id"
        m = csp[sk][kind][mk]
        oo = csp["ood_lame"][kind][mk]
        t_lines.append(
            f"{tgt} & {mlbl} & {fmt_ms(m['coverage'],2,True)} & {fmt_ms(m['hole_zone_cov'],2,True)} & "
            f"{fmt_ms(m['actual_width'],3)} & {fmt_ms(m['matched90_width'],3)} & "
            f"{fmt_val(oo['coverage'],2,True)} & {fmt_val(oo['actual_width'],3)} \\\\"
        )
    cd_m = cbs["id"]["displacement"]["5-Ens. (mean center)"]["m90_ratio_ref_over_opres"]
    cd_g = cbs["id"]["displacement"]["Mabtoul-adapted CW (GBR)"]["m90_ratio_ref_over_opres"]
    cv_m = cbs["id"]["von_mises_elem"]["5-Ens. (mean center)"]["m90_ratio_ref_over_opres"]
    cv_g = cbs["id"]["von_mises_elem"]["Mabtoul-adapted CW (GBR)"]["m90_ratio_ref_over_opres"]
    cn_m = cbs["id"]["von_mises_nodal"]["5-Ens. (mean center)"]["m90_ratio_ref_over_opres"]
    t_lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        rf"\par\smallskip\raggedright\footnotesize \textbf{{Cantilever paired bootstrap 95\% CIs (ID m90 width ratio):}} "
        rf"Disp.\ vs.\ Ens.\ (mean) ${cd_m['mean']:.2f}\times\,[{cd_m['boot_ci95_low']:.2f},{cd_m['boot_ci95_high']:.2f}]$, vs.\ Mabtoul ${cd_g['mean']:.2f}\times\,[{cd_g['boot_ci95_low']:.2f},{cd_g['boot_ci95_high']:.2f}]$; "
        rf"Elem.\ vM vs.\ Ens.\ ${cv_m['mean']:.2f}\times\,[{cv_m['boot_ci95_low']:.2f},{cv_m['boot_ci95_high']:.2f}]$, vs.\ Mabtoul ${cv_g['mean']:.2f}\times\,[{cv_g['boot_ci95_low']:.2f},{cv_g['boot_ci95_high']:.2f}]$; "
        rf"Nodal vM vs.\ Ens.\ ${cn_m['mean']:.2f}\times\,[{cn_m['boot_ci95_low']:.2f},{cn_m['boot_ci95_high']:.2f}]$. "
        rf"SA-AMG $\|I-B_h\mathbf{{K}}_h\|_{{\mathbf{{K}}_h}}$ (ID/Fine/OOD): $3$-RBM ${cec['id']['mode3_energy_mean']['mean']:.3f}/{cec['fine_paired']['mode3_energy_mean']['mean']:.3f}/{cec['ood_lame']['mode3_energy_mean']['mean']:.3f}$ ($\kappa\le {cec['ood_lame']['mode3_kappa_mean']['mean']:.2f}$) vs.\ $2$-mode ${cec['id']['mode2_energy_mean']['mean']:.3f}/{cec['fine_paired']['mode2_energy_mean']['mean']:.3f}/{cec['ood_lame']['mode2_energy_mean']['mean']:.3f}$.",
        r"\end{table}",
    ]
    write_tex_both("rev6_elasticity_supp_tables.tex", "\n".join(t_lines) + "\n")
    print("Wrote rev6_elasticity_supp_tables.tex")


# ---------------------------------------------------------------------------
# 6. Upgraded fig10_elasticity_fem.{pdf,png} (Panel g: 2x2 non-additive synergy)
# ---------------------------------------------------------------------------
def plot_fig10_elasticity_v6(t2_v5: dict, t3_v6: dict) -> None:
    ex = np.load(R5_DIR / "elasticity_example_s42_v5.npz")
    pts, tris = ex["pts_c"], ex["tris_c"]
    triang = mtri.Triangulation(pts[:, 0], pts[:, 1], tris)

    fig, axes = plt.subplots(2, 4, figsize=(11.8, 5.6), dpi=300)
    th = np.linspace(0, 2 * np.pi, 100)

    ax = axes[0, 0]
    ax.triplot(triang, lw=0.28, color="#374151")
    ax.fill(0.5 + 0.2 * np.cos(th), 0.5 + 0.2 * np.sin(th), color="#E5E7EB", zorder=3)
    ax.plot(0.5 + 0.2 * np.cos(th), 0.5 + 0.2 * np.sin(th), color=DARK, lw=0.9, zorder=4)
    ax.set_aspect("equal"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
    ax.set_title(r"(a) Plate mesh $\mathcal{T}_c$ ($2{,}266$ DOFs)")

    vmax_vm = float(np.quantile(ex["vm_true_c"], 0.99))
    vmax_err = float(max(np.quantile(ex["vm_err_c"], 0.99), np.quantile(ex["vm_opres_width_c"] * 0.5, 0.99)))
    for ax, vals, title, cmap, vmx in (
        (axes[0, 1], ex["vm_true_c"], r"(b) Reference $\sigma_{\rm vM}(U_h)$", "viridis", vmax_vm),
        (axes[0, 2], ex["vm_err_c"], r"(c) DeepONet $|\hat{\sigma}_{\rm vM}-\sigma_{\rm vM}|$", "magma", vmax_err),
        (axes[0, 3], ex["vm_opres_width_c"], r"(d) OpRes (3-RBM+NL) width", "magma", 2.0 * vmax_err),
    ):
        pc = ax.tripcolor(triang, facecolors=vals, cmap=cmap, vmin=0.0, vmax=vmx, shading="flat", rasterized=True)
        ax.fill(0.5 + 0.2 * np.cos(th), 0.5 + 0.2 * np.sin(th), color="#E5E7EB", zorder=3)
        ax.set_aspect("equal"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
        ax.set_title(title)
        cb = fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.04)
        cb.ax.tick_params(labelsize=6.5)

    sp5 = t2_v5["summary"]["splits"]
    sp6 = t3_v6["summary"]["splits"]

    disp_keys = [
        ("5-Ens. (mean center)", "5-Ens. (mean)", EN_COLOR, 6),
        ("Zienkiewicz-Zhu + CP", "ZZ+CP", "#9CA3AF", 5),
        ("BR/Verfurth FEM + CP", "BR+CP", "#6B7280", 5),
        ("Mabtoul-adapted CW (GBR)", "Mabtoul CW", "#D97706", 6),
        ("Uniform-CP", "Uniform", "#4B5563", 5),
        ("OpRes-CP (2-mode Fixed-l)", "OpRes (2-m.)", MC_COLOR, 6),
        ("OpRes-CP (3-RBM Local-h)", "OpRes (3-RBM)", OP_COLOR, 6),
    ]
    vm_keys = [
        ("5-Ens. (mean center)", "5-Ens. (mean)", EN_COLOR, 6),
        ("Zienkiewicz-Zhu + CP", "ZZ+CP", "#9CA3AF", 5),
        ("BR/Verfurth FEM + CP", "BR+CP", "#6B7280", 5),
        ("Mabtoul-adapted CW (GBR)", "Mabtoul CW", "#D97706", 6),
        ("Uniform-CP", "Uniform", "#4B5563", 5),
        ("OpRes-CP (3-RBM Fixed-l + Gateaux)", "Fix-l+Gat.", MC_COLOR, 6),
        ("OpRes-CP (3-RBM Local-h + NL-Diff)", "Loc-h+NL", OP_COLOR, 6),
    ]

    ax = axes[1, 0]
    y_p = np.arange(len(disp_keys))
    vals = [(sp6 if sr == 6 else sp5)["id"]["displacement"][k]["matched90_width"]["mean"] for k, _, _, sr in disp_keys]
    sds = [(sp6 if sr == 6 else sp5)["id"]["displacement"][k]["matched90_width"]["sd"] for k, _, _, sr in disp_keys]
    ax.barh(y_p, vals, xerr=sds, color=[c for _, _, c, _ in disp_keys], height=0.65, capsize=2)
    ax.text(vals[-1] + 0.03 * max(vals), y_p[-1], f"{vals[-1]:.4f}", va="center", ha="left", fontsize=6.2, color=OP_COLOR, fontweight="bold")
    ax.set_yticks(y_p); ax.set_yticklabels([l for _, l, _, _ in disp_keys], fontsize=6.7)
    ax.invert_yaxis()
    ax.set_xlabel("Matched-90% width (disp.)")
    ax.set_title(r"(e) ID displacement width ($\mathcal{T}_c$)")

    ax = axes[1, 1]
    vals_v = [(sp6 if sr == 6 else sp5)["id"]["von_mises_elem"][k]["matched90_width"]["mean"] for k, _, _, sr in vm_keys]
    sds_v = [(sp6 if sr == 6 else sp5)["id"]["von_mises_elem"][k]["matched90_width"]["sd"] for k, _, _, sr in vm_keys]
    ax.barh(y_p, vals_v, xerr=sds_v, color=[c for _, _, c, _ in vm_keys], height=0.65, capsize=2)
    ax.text(vals_v[-1] + 0.03 * max(vals_v), y_p[-1], f"{vals_v[-1]:.4f}", va="center", ha="left", fontsize=6.2, color=OP_COLOR, fontweight="bold")
    ax.set_yticks(y_p); ax.set_yticklabels([l for _, l, _, _ in vm_keys], fontsize=6.7)
    ax.invert_yaxis()
    ax.set_xlabel(r"Matched-90% width ($\sigma_{\rm vM}$)")
    ax.set_title(r"(f) ID von Mises stress width")

    # (g) Rev6 2x2 Non-Additive Synergy on Fine Mesh T_f (Elem P1 vs Nodal ZZ)
    ax = axes[1, 2]
    fine_2x2 = [
        ("BR\n+CP", "BR/Verfurth FEM + CP", 5),
        ("Mab.\nCW", "Mabtoul-adapted CW (GBR)", 6),
        ("Fix-l\n+Gat.", "OpRes-CP (3-RBM Fixed-l + Gateaux)", 6),
        ("Fix-l\n+NL", "OpRes-CP (3-RBM Fixed-l + NL-Diff)", 6),
        ("Loc-h\n+Gat.", "OpRes-CP (3-RBM Local-h + Gateaux)", 6),
        ("Loc-h\n+NL", "OpRes-CP (3-RBM Local-h + NL-Diff)", 6),
    ]
    xf = np.arange(len(fine_2x2))
    cv_t = [100.0 * (sp6 if sr == 6 else sp5)["fine_paired"]["von_mises_elem"][k]["coverage"]["mean"] for _, k, sr in fine_2x2]
    cv_n = [100.0 * (sp6 if sr == 6 else sp5)["fine_paired"]["von_mises_nodal"][k]["coverage"]["mean"] for _, k, sr in fine_2x2]
    w_b = 0.34
    b1 = ax.bar(xf - w_b / 2, cv_t, width=w_b, color=OP_COLOR, label=r"Elem. $P_1$ $\sigma_{\rm vM}$")
    b2 = ax.bar(xf + w_b / 2, cv_n, width=w_b, color=EN_COLOR, label=r"Nodal ZZ $\sigma_{\rm vM}^*$")
    for idx_b, (vt, vn) in enumerate(zip(cv_t, cv_n)):
        if idx_b >= 2:
            ax.text(xf[idx_b] - w_b * 0.60, vt + 1.8, f"{vt:.0f}", ha="center", va="bottom", fontsize=5.0, color=OP_COLOR, fontweight="bold")
            y_off_n = 4.2 if idx_b == 5 else 1.8
            ax.text(xf[idx_b] + w_b * 0.62, vn + y_off_n, f"{vn:.0f}", ha="center", va="bottom", fontsize=5.0, color=EN_COLOR, fontweight="bold")
    ax.axhline(90.0, ls="--", lw=0.9, color=DARK)
    ax.set_xticks(xf); ax.set_xticklabels([l for l, _, _ in fine_2x2], fontsize=5.6)
    ax.set_ylim(0, 114)
    ax.set_ylabel(r"Fine $\mathcal{T}_f$ stress cov. (%)")
    ax.set_title(r"(g) $2\times 2$ $\mathcal{T}_f$ non-additive synergy")
    ax.legend(frameon=False, loc="upper left", fontsize=5.8)

    # (h) 2-mode vs 3-RBM Energy Contraction & Cantilever Stress Test
    ax = axes[1, 3]
    abl = t2_v5["operator_ablations"]
    nu_s = ["0.25", "0.34", "0.43", "0.46"]
    xn = np.array([float(v) for v in nu_s])
    p2 = [abl["poisson_sweep_m3"][v]["mode2"]["energy_norm"]["mean"] for v in nu_s]
    p3 = [abl["poisson_sweep_m3"][v]["mode3_rbm"]["energy_norm"]["mean"] for v in nu_s]
    ax.plot(xn, p2, "o--", color=EN_COLOR, lw=1.6, ms=4.5, label="Plate M3: 2-mode")
    ax.plot(xn, p3, "s-", color=OP_COLOR, lw=1.8, ms=4.8, label="Plate M3: 3-RBM")
    cant = abl["cantilever_partial_clamp"]["nu_cases"]
    xc = np.array([0.30, 0.43])
    c2 = [cant[v]["mode2"]["energy_norm"]["mean"] for v in ("0.30", "0.43")]
    c3 = [cant[v]["mode3_rbm"]["energy_norm"]["mean"] for v in ("0.30", "0.43")]
    ax.plot(xc, c2, "^:", color=MC_COLOR, lw=1.5, ms=5.0, label="4:1 Cant.: 2-mode")
    ax.plot(xc, c3, "d-", color=SLATE, lw=1.6, ms=5.0, label="4:1 Cant.: 3-RBM")
    ax.axhline(1.0, color=DARK, ls=":", lw=0.8)
    ax.set_ylim(0.0, 1.06)
    ax.set_xlabel(r"Poisson ratio $\nu_{\rm P}$")
    ax.set_ylabel(r"$\|I - B_h \mathbf{K}_h\|_{\mathbf{K}_h}$")
    ax.set_title(r"(h) 2-mode vs. 3-RBM contraction")
    ax.legend(frameon=False, loc="center right", fontsize=5.8)

    fig.tight_layout(w_pad=1.35, h_pad=1.8)
    for out_dir in (OUT_FIG,):
        fig.savefig(out_dir / "fig10_elasticity_fem.pdf", bbox_inches="tight")
        fig.savefig(out_dir / "fig10_elasticity_fem.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved updated Rev6 fig10_elasticity_fem.{pdf,png}")


# ---------------------------------------------------------------------------
# 7. Export Ordered Figure_1..11 into submission_package/
# ---------------------------------------------------------------------------
def collect_manuscript_figures(tex_path: Path) -> list[str]:
    seen: list[str] = []
    text = re.sub(r"(?<!\\)%.*", "", tex_path.read_text(encoding="utf-8"))
    for m in re.finditer(r"\\(input|includegraphics)(?:\[[^\]]*\])?\{([^}]+)\}", text):
        cmd, arg = m.group(1), m.group(2).strip()
        if cmd == "input":
            sub = tex_path.parent / (arg if arg.endswith(".tex") else f"{arg}.tex")
            if sub.is_file():
                for item in collect_manuscript_figures(sub):
                    if item not in seen:
                        seen.append(item)
        else:
            stem = Path(arg).name
            if stem not in seen:
                seen.append(stem)
    return seen


def export_ordered_figures() -> None:
    manuscript_dir = ROOT / "manuscript"
    main_tex = manuscript_dir / "main.tex"
    if not main_tex.is_file():
        print("[skip] manuscript/main.tex not present; skipping ordered figure export.")
        return
    sub_pkg = manuscript_dir / "submission_package"
    sub_pkg.mkdir(parents=True, exist_ok=True)
    for old in sub_pkg.glob("Figure_*.*"):
        old.unlink()
    figs = collect_manuscript_figures(main_tex)
    for idx, fname in enumerate(figs, 1):
        src_pdf = PUB_FIG / fname
        if not src_pdf.is_file():
            src_pdf = PUB_FIG / f"{Path(fname).stem}.pdf"
        assert src_pdf.is_file(), f"Missing manuscript figure PDF: {src_pdf}"
        shutil.copy2(src_pdf, sub_pkg / f"Figure_{idx}.pdf")

        src_png = PUB_FIG / f"{src_pdf.stem}.png"
        if not src_png.is_file():
            alt_png = ROOT / "results" / "phase3_figures" / f"{src_pdf.stem}.png"
            if alt_png.is_file():
                shutil.copy2(alt_png, src_png)
            else:
                tmp_prefix = PUB_FIG / f"_tmp_{src_pdf.stem}"
                subprocess.run(
                    ["pdftoppm", "-png", "-r", "300", "-singlefile", str(src_pdf), str(tmp_prefix)],
                    check=True,
                )
                Path(f"{tmp_prefix}.png").replace(src_png)
        shutil.copy2(src_png, sub_pkg / f"Figure_{idx}.png")
    print(f"Exported {len(figs)} ordered figures to {sub_pkg}: {figs}")


def main() -> None:
    t1_v6 = load_json(R6_DIR / "task1_prop3_joint.json")
    t2_gates = load_json(R6_DIR / "task2_splitfit_gates.json")
    t2_v5 = load_json(R5_DIR / "task2_elasticity_v5.json")
    t3_v6 = load_json(R6_DIR / "task3_plate_2x2_mabtoul.json")
    t4_cant = load_json(R6_DIR / "task4_cantilever_fem.json")

    build_prop3_table(t1_v6)
    build_gates_table(t2_gates)
    build_rev6_plate_main_table(t2_v5, t3_v6)
    build_rev6_cantilever_main_table(t4_cant)
    build_rev6_elasticity_supp_tables(t2_v5, t3_v6, t4_cant)
    plot_fig10_elasticity_v6(t2_v5, t3_v6)
    export_ordered_figures()
    print("[Rev6 Tables & Figures] All Rev6 tables, fig10, and ordered Figure_1..11 updated cleanly.")


if __name__ == "__main__":
    main()
