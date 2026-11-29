#!/usr/bin/env python3
"""Generate Revision v5 pure-ASCII LaTeX tables, Figure 1 (fig0_mechanism_pipeline),
upgraded fig10_elasticity_fem, upgraded Graphical Abstract, and ordered submission figures.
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
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import matplotlib.tri as mtri
import numpy as np


ROOT = Path(__file__).resolve().parent.parent
R5_DIR = ROOT / "results" / "phase3_revision_v5"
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
EN_LIGHT = "#FBE9E1"
MC_COLOR = "#6256A5"
SLATE = "#2B5C8F"
GRAY = "#6B7280"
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
# 1. Section 3.2 Vector SA-AMG-V2 (3-RBM) Algorithm & Hyperparameter Table
# ---------------------------------------------------------------------------
def build_sa_amg_spec_table(t2: dict) -> None:
    ec = t2["summary"]["energy_contraction"]
    uc = t2["unit_checks"]
    abl = t2["operator_ablations"]
    cant = abl["cantilever_partial_clamp"]["nu_cases"]
    tex = rf"""% Auto-generated Revision v5 Section 3.2 SA-AMG spec table (pure ASCII).
\begin{{table}}[t]
\centering
\scriptsize
\setlength{{\tabcolsep}}{{2.6pt}}
\caption{{Complete algorithmic specification and contraction verification of the upgraded $3$-mode rigid-body-motion (\texttt{{3-RBM}}) \texttt{{Vector SA-AMG-V2}} lifting operator $B_h^{{\rm SA\text{{-}}AMG}}$ (Section~\ref{{sec:method-inverses}}).}}
\label{{tab:opres-sa-amg-spec}}
\fittable{{%
\begin{{tabular}}{{ll> {{\raggedright\arraybackslash}}p{{6.4cm}}}}
\toprule
Component & Locked setting / value & Implementation \& quantitative verification \\
\midrule
Near-nullspace $B_0$ & $3$ planar RBMs ($b_0=2 \to b_\ell=3$) & Translations $(1,0),(0,1)$ and centered rotation $(-(y-\bar y)/L,(x-\bar x)/L)$ \\
Strength \& aggregation & Frobenius $s_{{ij}}\ge \theta_{{\rm str}}=0.08$ & Two-pass greedy ($|\mathcal{{A}}_a|\ge 2$ on $\ell=0$); singleton neighbor merge \\
Tentative prolongator $P_\ell^{{(0)}}$ & Local reduced QR ($B_\ell|_{{\mathcal{{A}}_a}}=Q_a R_a$) & Passes rigid rotations cleanly across coarse levels ($C_G\approx {uc['cg_3rbm']:.2f}$, $C_O\approx {uc['co_3rbm']:.2f}$) \\
Prolongation smoothing & $P_\ell=(I-\omega_\ell D_{{\rm blk}}^{{-1}}\mathbf{{K}}_\ell)P_\ell^{{(0)}}$ & Exact $b\times b$ diag.\ inv.; $\omega_\ell=\frac{{4}}{{3\hat\rho_\ell}}$, $\hat\rho_\ell=1.05\rho(D_{{\rm blk}}^{{-1}}\mathbf{{K}}_\ell)$ ($12$ power it.) \\
Galerkin coarse ops & $\mathbf{{K}}_{{\ell+1}}=\frac{{1}}{{2}}(P_\ell^T\mathbf{{K}}_\ell P_\ell + (P_\ell^T\mathbf{{K}}_\ell P_\ell)^T)$ & Exact Galerkin parity (rel.\ err.\ ${uc['galerkin_err']:.1e}$); stop at $\le 60$ blks, $\le 8$ lvls, or rate $\ge 0.85$ \\
V-cycle smoother & $2$ V-cycles, $\nu=2$ sym.\ block GS & Numba $b\times b$ ($b\in\{{2,3\}}$) fwd/bwd sweeps; exact \texttt{{spsolve}} coarse solve; sym.\ err.\ ${uc['sym_err']:.1e}$ \\
Energy contraction & $\|I-B_h\mathbf{{K}}_h\|_{{\mathbf{{K}}_h}} < 1$ ($100\%$) & Plate ID ${ec['id']['mode3_energy_mean']['mean']:.3f}$, Fine ${ec['fine_paired']['mode3_energy_mean']['mean']:.3f}$, OOD-Lam\'e ${ec['ood_lame']['mode3_energy_mean']['mean']:.3f}$; $4:1$ Cantilever $(\nu_{{\rm P}}=0.43)$ ${cant['0.43']['mode3_rbm']['energy_norm']['mean']:.3f}$ \\
\bottomrule
\end{{tabular}}%
}}
\end{{table}}
"""
    # Fix typo "> {" -> ">{" in column spec if any
    tex = tex.replace("> {", ">{")
    write_tex_both("rev5_sa_amg_spec.tex", tex)
    print("Wrote rev5_sa_amg_spec.tex")


# ---------------------------------------------------------------------------
# 2. Appendix A Proposition 3 Numerical Verification Table
# ---------------------------------------------------------------------------
def build_prop3_table(t1: dict) -> None:
    p3 = t1["prop3_summary"]
    pj = t1["projective_defect_summary"]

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
        r"% Auto-generated Revision v5 Appendix A Proposition 3 verification table (pure ASCII).",
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.9pt}",
        r"\caption{Five-seed numerical verification of Proposition~\ref{prop:order-bridge} (strict inequality~\eqref{eq:prop3-bridge} with $\epsilon_{\rm abs}=0$ and exact quadrature constants $c_W, C_W$; mean $\pm$ SD across formal seeds). Top: instance-level projective error ratios $(\eta_2,\eta_\infty)$, error concentration $\kappa_e$, envelope retention $\gamma_\ell$, theoretical lower bound $\rho_{\rm lb}$, measured $\rho_i$, and $100.0\%$ bound compliance. Bottom: worst-case classical $\delta_{\rm inv}$ vs.\ projective defect $\delta_{\rm proj} = \inf_{c>0}\|c B_h A_h - I\|$ on linear elliptic operators (explaining why Liouville DST-II scales well on Darcy OOD-B despite $\delta_{\rm inv}\gg 1$, and why 3-RBM cuts $\delta_{\rm proj}$ by $>4\times$ on 2D elasticity).}",
        r"\label{tab:opres-prop3-check}",
        r"\fittable{%",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textbf{(A) Proposition~\ref{prop:order-bridge} instance-level bound $\rho_{\rm lb} \le \rho_i$ across all five PDE families:}} \\",
        r"Benchmark / split & $[c_W, C_W]$ & $\eta_2(c^*)$ & $\eta_\infty(c^*)$ & $\kappa_e$ & $\gamma_\ell(e_h;\tau^*)$ & $\rho_{\rm lb}$ & $\rho_i$ (meas.) & Comp.\ (\%) \\",
        r"\midrule",
    ]
    for rk, rlbl in rows:
        d = p3[rk]
        cw = d["c_W"]["mean"]
        Cw = d["C_W"]["mean"]
        lines.append(
            f"{rlbl} & $[{cw:.2f},{Cw:.2f}]$ & {fmt_ms(d['eta2_mean'],3)} & {fmt_ms(d['eta_inf_mean'],3)} & "
            f"{fmt_ms(d['kappa_e_mean'],2)} & {fmt_ms(d['gamma_l_mean'],3)} & {fmt_ms(d['rho_lb_mean'],3)} & "
            f"{fmt_ms(d['rho_meas_mean'],3)} & {100.0*d['compliance_rate']['mean']:.1f}\\% \\\\"
        )

    lines += [
        r"\midrule",
        r"\multicolumn{9}{l}{\textbf{(B) Linear elliptic worst-case defect $\delta_{\rm inv}$ vs.\ projective defect $\delta_{\rm proj}$ (Power Iteration / Lanczos):}} \\",
        r"Domain / split & Operator $B_h$ & $\delta_{\rm inv}^{2\to 2}$ & $\delta_{\rm proj}^{2\to 2}$ & $c^*_{2\to 2}$ & $\delta_{\rm inv}^{A_h}$ & $\delta_{\rm proj}^{A_h}$ & $c^*_{A_h}$ & $\delta_{\rm inv}/\delta_{\rm proj}$ \\",
        r"\midrule",
    ]
    p_rows = [
        ("darcy_rect_id_test", "liouville", r"Darcy $64^2$ ID", "Liouville DST-II", False),
        ("darcy_rect_ood_b", "liouville", r"Darcy $64^2$ OOD-B", "Liouville DST-II", False),
        ("darcy_rect_ood_b", "amg_v2", r"Darcy $64^2$ OOD-B", "AMG-V2", False),
        ("lshape_id", "amg_v2", r"L-shape $64^2$ ID", "AMG-V2", False),
        ("elasticity_id", "mode2", r"2D Elast.\ $\mathcal{T}_c$ ID", "2-Mode SA-AMG", True),
        ("elasticity_id", "mode3_rbm", r"2D Elast.\ $\mathcal{T}_c$ ID", "3-RBM SA-AMG", True),
        ("elasticity_ood", "mode2", r"2D Elast.\ OOD-Lam\'e", "2-Mode SA-AMG", True),
        ("elasticity_ood", "mode3_rbm", r"2D Elast.\ OOD-Lam\'e", "3-RBM SA-AMG", True),
    ]
    for pk, opk, dlbl, onm, en_only in p_rows:
        m = pj[pk][opk]
        di_en = m["delta_inv_en"]["mean"]
        dp_en = m["delta_proj_en"]["mean"]
        rat = di_en / max(dp_en, 1e-12)
        if en_only:
            lines.append(
                f"{dlbl} & {onm} & -- & -- & -- & {fmt_ms(m['delta_inv_en'],3)} & {fmt_ms(m['delta_proj_en'],3)} & -- & ${rat:.2f}\\times$ \\\\"
            )
        else:
            lines.append(
                f"{dlbl} & {onm} & {fmt_ms(m['delta_inv_l2'],2)} & {fmt_ms(m['delta_proj_l2'],2)} & {fmt_val(m['c_opt_l2'],2)} & "
                f"{fmt_ms(m['delta_inv_en'],2)} & {fmt_ms(m['delta_proj_en'],2)} & {fmt_val(m['c_opt_en'],2)} & ${rat:.2f}\\times$ \\\\"
            )

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    write_tex_both("rev5_prop3_table.tex", "\n".join(lines) + "\n")
    print("Wrote rev5_prop3_table.tex")


# ---------------------------------------------------------------------------
# 3. Upgraded Main 2D Elasticity Table (rev5_elasticity_main.tex)
# ---------------------------------------------------------------------------
def build_rev5_elasticity_main_table(t2: dict) -> None:
    sp = t2["summary"]["splits"]
    rows = [
        ("Uniform-CP", "Uniform-CP", "disp_vmt"),
        ("BR/Verfurth FEM + CP", "FEM BR/Verf\\\"urth + CP", "disp_vmt"),
        ("Zienkiewicz-Zhu + CP", "Zienkiewicz--Zhu + CP", "disp_vmt"),
        ("Jha Corrector + Unif-CP", "Jha Corr.\\ + Uniform-CP", "disp_vmt"),
        ("Jha Corrector + OpRes-CP", "Jha Corr.\\ + OpRes-CP", "disp_vmt"),
        ("5-Ens. (same center)", "5-DeepONet Ens.\\ (same)", "disp_vmt"),
        ("5-Ens. (mean center)", "5-DeepONet Ens.\\ (mean)", "disp_vmt"),
        ("Unsigned Vector SA-AMG-V2", "Unsigned 3-RBM SA-AMG", "disp_vmt"),
        ("OpRes-CP (2-mode Fixed-l)", "OpRes (2-mode Fixed-$\\ell$)", "disp_2m_vmt"),
        ("OpRes-CP (3-RBM Fixed-l)", "OpRes (3-RBM Fixed-$\\ell$)", "fix_gateaux"),
        ("OpRes-CP (3-RBM Local-h)", "\\textbf{OpRes (3-RBM Local-$h$ + NL)}", "main"),
        ("OpRes-CP (Exact K^-1, Local-h)", "OpRes (Exact $K^{-1}$, Local-$h$ + NL)", "exact"),
    ]
    lines = [
        r"% Auto-generated Revision v5 main 2D elasticity table (pure ASCII).",
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\caption{Five-seed 2D plane-strain linear elasticity FEM benchmark on $\Omega_{\rm plate}=(0,1)^2\setminus B_{0.20}(0.5,0.5)$ around a frozen Vector DeepONet ($\alpha=0.10$; coarse $\mathcal{T}_c$: $1{,}164$ nodes, paired fine $\mathcal{T}_f$: $4{,}144$ nodes). Entries report simultaneous coverage (\%) / retrospective matched-$90\%$ full width for vector displacement $\mathbf u_h$ and elementwise $P_1$ von Mises stress $\sigma_{\rm vM}$ (bottom row reports continuous nodal stress $\sigma_{\rm vM}^*$). Upgrading to \texttt{3-RBM SA-AMG-V2} plus local-$h$ ($c_h=1.5$) and nonlinear stress increment $Z_{h,\rm vM}^{\rm NL}$ narrows ID width $7.2$--$9.3\times$ vs.\ ensembles while restoring $\mathcal{T}_f$ stress transfer and avoiding BR/ZZ mesh collapse. Full SDs, actual widths, and bootstrap CIs appear in \supptab{tab:opres-elasticity-v5-ablation}.}",
        r"\label{tab:opres-elasticity}",
        r"\fittable{%",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{Vector displacement $\mathbf u_h$ (cov.\ / m90 w)} & \multicolumn{3}{c}{Derived von Mises stress $\sigma_{\rm vM}$ (cov.\ / m90 w)} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Method & ID ($\mathcal{T}_c$) & Paired Fine ($\mathcal{T}_f$) & OOD-Lam\'e & ID ($\mathcal{T}_c$) & Paired Fine ($\mathcal{T}_f$) & OOD-Lam\'e \\",
        r"\midrule",
    ]
    for dk, lbl, mode in rows:
        if mode == "disp_vmt":
            vk = dk
        elif mode == "disp_2m_vmt":
            vk = "OpRes-CP (2-mode Fixed-l + NL-Diff)"
        elif mode == "fix_gateaux":
            vk = "OpRes-CP (3-RBM Fixed-l + Gateaux)"
        elif mode == "main":
            vk = "OpRes-CP (3-RBM Local-h + NL-Diff)"
        else:
            vk = "OpRes-CP (Exact K^-1, Local-h + NL-Diff)"
        d_id, d_fn, d_oo = sp["id"]["displacement"][dk], sp["fine_paired"]["displacement"][dk], sp["ood_lame"]["displacement"][dk]
        v_id, v_fn, v_oo = sp["id"]["von_mises_elem"][vk], sp["fine_paired"]["von_mises_elem"][vk], sp["ood_lame"]["von_mises_elem"][vk]
        lines.append(
            f"{lbl} & "
            f"{fmt_val(d_id['coverage'],2,True)}/{fmt_val(d_id['matched90_width'],4)} & "
            f"{fmt_val(d_fn['coverage'],2,True)}/{fmt_val(d_fn['matched90_width'],4)} & "
            f"{fmt_val(d_oo['coverage'],2,True)}/{fmt_val(d_oo['matched90_width'],4)} & "
            f"{fmt_val(v_id['coverage'],2,True)}/{fmt_val(v_id['matched90_width'],3)} & "
            f"{fmt_val(v_fn['coverage'],2,True)}/{fmt_val(v_fn['matched90_width'],3)} & "
            f"{fmt_val(v_oo['coverage'],2,True)}/{fmt_val(v_oo['matched90_width'],3)} \\\\"
        )
    # Bottom continuous nodal stress comparison row
    vn_op = "OpRes-CP (3-RBM Local-h + NL-Diff)"
    vn_en = "5-Ens. (mean center)"
    lines.append(r"\midrule")
    lines.append(
        r"\textbf{Nodal recovered $\sigma_{\rm vM}^*$}: OpRes (3-RBM) & -- & -- & -- & "
        f"{fmt_val(sp['id']['von_mises_nodal'][vn_op]['coverage'],2,True)}/{fmt_val(sp['id']['von_mises_nodal'][vn_op]['matched90_width'],3)} & "
        f"{fmt_val(sp['fine_paired']['von_mises_nodal'][vn_op]['coverage'],2,True)}/{fmt_val(sp['fine_paired']['von_mises_nodal'][vn_op]['matched90_width'],3)} & "
        f"{fmt_val(sp['ood_lame']['von_mises_nodal'][vn_op]['coverage'],2,True)}/{fmt_val(sp['ood_lame']['von_mises_nodal'][vn_op]['matched90_width'],3)} \\\\"
    )
    lines.append(
        r"\textbf{Nodal recovered $\sigma_{\rm vM}^*$}: 5-Ens.\ (mean) & -- & -- & -- & "
        f"{fmt_val(sp['id']['von_mises_nodal'][vn_en]['coverage'],2,True)}/{fmt_val(sp['id']['von_mises_nodal'][vn_en]['matched90_width'],3)} & "
        f"{fmt_val(sp['fine_paired']['von_mises_nodal'][vn_en]['coverage'],2,True)}/{fmt_val(sp['fine_paired']['von_mises_nodal'][vn_en]['matched90_width'],3)} & "
        f"{fmt_val(sp['ood_lame']['von_mises_nodal'][vn_en]['coverage'],2,True)}/{fmt_val(sp['ood_lame']['von_mises_nodal'][vn_en]['matched90_width'],3)} \\\\"
    )
    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
    ]
    write_tex_both("rev5_elasticity_main.tex", "\n".join(lines) + "\n")
    print("Wrote rev5_elasticity_main.tex")


# ---------------------------------------------------------------------------
# 4. Supplementary Elasticity Tables (rev5_elasticity_supp_tables.tex)
# ---------------------------------------------------------------------------
def build_rev5_elasticity_supp_tables(t2: dict) -> None:
    s = t2["summary"]
    sp = s["splits"]
    bs = s["bootstrap_vs_ens"]
    abl = t2["operator_ablations"]
    tm = s["timings"]
    hw = t2["hardware"]

    # --- Table S_el_1: Stress & Envelope Ablation + Mean+-SD + Actual Widths + Bootstrap CIs ---
    t_lines = [
        r"% Auto-generated Revision v5 Supplementary Elasticity tables (pure ASCII).",
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.6pt}",
        r"\caption{Complete five-seed 2D elasticity stress representation, envelope radius, and displacement ablations (mean $\pm$ SD across formal seeds). Reports simultaneous coverage (\%), hole-zone coverage (\%), deployed actual width, retrospective matched-$90\%$ width, and $2{,}000$-resample paired bootstrap $95\%$ CIs for width ratios against \texttt{5-Ens.\ (same center)} and \texttt{5-Ens.\ (mean center)}.}",
        r"\label{tab:opres-elasticity-v5-ablation}",
        r"\fittable{%",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Target / repr. & Method & Cov.\ (\%) & Hole cov.\ (\%) & Actual w & Matched-90 w & OOD cov.\ (\%) & OOD actual w \\",
        r"\midrule",
    ]
    v_diag = [
        ("Elem. $P_1$ ($\\mathcal{T}_c$ ID)", "von_mises_elem", "OpRes-CP (3-RBM Fixed-l + Gateaux)", "Fixed-$\\ell$ + G\\^ateaux"),
        ("Elem. $P_1$ ($\\mathcal{T}_c$ ID)", "von_mises_elem", "OpRes-CP (3-RBM Local-h + Gateaux)", "Local-$h$ + G\\^ateaux"),
        ("Elem. $P_1$ ($\\mathcal{T}_c$ ID)", "von_mises_elem", "OpRes-CP (3-RBM Local-h + NL-Diff)", "\\textbf{Local-$h$ + NL-Diff}"),
        ("Elem. $P_1$ ($\\mathcal{T}_c$ ID)", "von_mises_elem", "5-Ens. (same center)", "5-Ens.\\ (same center)"),
        ("Elem. $P_1$ ($\\mathcal{T}_c$ ID)", "von_mises_elem", "5-Ens. (mean center)", "5-Ens.\\ (mean center)"),
        ("Elem. $P_1$ ($\\mathcal{T}_f$ Fine)", "von_mises_elem", "OpRes-CP (3-RBM Fixed-l + Gateaux)", "Fixed-$\\ell$ + G\\^ateaux"),
        ("Elem. $P_1$ ($\\mathcal{T}_f$ Fine)", "von_mises_elem", "OpRes-CP (3-RBM Local-h + Gateaux)", "Local-$h$ + G\\^ateaux"),
        ("Elem. $P_1$ ($\\mathcal{T}_f$ Fine)", "von_mises_elem", "OpRes-CP (3-RBM Local-h + NL-Diff)", "\\textbf{Local-$h$ + NL-Diff}"),
        ("Elem. $P_1$ ($\\mathcal{T}_f$ Fine)", "von_mises_elem", "5-Ens. (mean center)", "5-Ens.\\ (mean center)"),
        ("Nodal ZZ ($\\mathcal{T}_c$ ID)", "von_mises_nodal", "OpRes-CP (3-RBM Fixed-l + Gateaux)", "Fixed-$\\ell$ + G\\^ateaux"),
        ("Nodal ZZ ($\\mathcal{T}_c$ ID)", "von_mises_nodal", "OpRes-CP (3-RBM Local-h + NL-Diff)", "\\textbf{Local-$h$ + NL-Diff}"),
        ("Nodal ZZ ($\\mathcal{T}_c$ ID)", "von_mises_nodal", "5-Ens. (same center)", "5-Ens.\\ (same center)"),
        ("Nodal ZZ ($\\mathcal{T}_f$ Fine)", "von_mises_nodal", "OpRes-CP (3-RBM Fixed-l + Gateaux)", "Fixed-$\\ell$ + G\\^ateaux"),
        ("Nodal ZZ ($\\mathcal{T}_f$ Fine)", "von_mises_nodal", "OpRes-CP (3-RBM Local-h + NL-Diff)", "\\textbf{Local-$h$ + NL-Diff}"),
        ("Nodal ZZ ($\\mathcal{T}_f$ Fine)", "von_mises_nodal", "BR/Verfurth FEM + CP", "FEM BR + CP"),
        ("Nodal ZZ ($\\mathcal{T}_f$ Fine)", "von_mises_nodal", "Zienkiewicz-Zhu + CP", "ZZ + CP"),
        ("Disp. $\\mathbf u_h$ ($\\mathcal{T}_c$ ID)", "displacement", "OpRes-CP (2-mode Fixed-l)", "2-mode Fixed-$\\ell$"),
        ("Disp. $\\mathbf u_h$ ($\\mathcal{T}_c$ ID)", "displacement", "OpRes-CP (3-RBM Fixed-l)", "3-RBM Fixed-$\\ell$"),
        ("Disp. $\\mathbf u_h$ ($\\mathcal{T}_c$ ID)", "displacement", "OpRes-CP (3-RBM Local-h)", "\\textbf{3-RBM Local-$h$}"),
        ("Disp. $\\mathbf u_h$ ($\\mathcal{T}_c$ ID)", "displacement", "5-Ens. (same center)", "5-Ens.\\ (same center)"),
        ("Disp. $\\mathbf u_h$ ($\\mathcal{T}_f$ Fine)", "displacement", "OpRes-CP (3-RBM Local-h)", "\\textbf{3-RBM Local-$h$}"),
    ]
    for tgt, kind, mk, mlbl in v_diag:
        sk = "fine_paired" if "Fine" in tgt else "id"
        m = sp[sk][kind][mk]
        oo = sp["ood_lame"][kind][mk]
        dec = 4 if kind == "displacement" else 3
        t_lines.append(
            f"{tgt} & {mlbl} & {fmt_ms(m['coverage'],2,True)} & {fmt_ms(m['hole_zone_cov'],2,True)} & "
            f"{fmt_ms(m['actual_width'],dec)} & {fmt_ms(m['matched90_width'],dec)} & "
            f"{fmt_val(oo['coverage'],2,True)} & {fmt_val(oo['actual_width'],dec)} \\\\"
        )
    # Paired bootstrap ratios on ID
    bd_s = bs["id"]["displacement"]["5-Ens. (same center)"]["m90_ratio_ens_over_opres"]
    bd_m = bs["id"]["displacement"]["5-Ens. (mean center)"]["m90_ratio_ens_over_opres"]
    bv_s = bs["id"]["von_mises_elem"]["5-Ens. (same center)"]["m90_ratio_ens_over_opres"]
    bv_m = bs["id"]["von_mises_elem"]["5-Ens. (mean center)"]["m90_ratio_ens_over_opres"]
    bn_m = bs["id"]["von_mises_nodal"]["5-Ens. (mean center)"]["m90_ratio_ens_over_opres"]
    t_lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        rf"\par\smallskip\raggedright\footnotesize \textbf{{Paired bootstrap 95\% CIs (2{{,}}000 resamples, ID m90 width ratio Ens./OpRes):}} "
        rf"Disp.\ vs.\ same/mean ${bd_s['mean']:.2f}\times\,[{bd_s['boot_ci95_low']:.2f},{bd_s['boot_ci95_high']:.2f}]$ / ${bd_m['mean']:.2f}\times\,[{bd_m['boot_ci95_low']:.2f},{bd_m['boot_ci95_high']:.2f}]$; "
        rf"Elem.\ vM ${bv_s['mean']:.2f}\times\,[{bv_s['boot_ci95_low']:.2f},{bv_s['boot_ci95_high']:.2f}]$ / ${bv_m['mean']:.2f}\times\,[{bv_m['boot_ci95_low']:.2f},{bv_m['boot_ci95_high']:.2f}]$; "
        rf"Nodal vM ${bn_m['mean']:.2f}\times\,[{bn_m['boot_ci95_low']:.2f},{bn_m['boot_ci95_high']:.2f}]$.",
        r"\end{table}",
        "",
    ]

    # --- Table S_el_2: 2-Mode vs 3-Mode RBM Plate M1-M5, nu_P Sweep, & 4:1 Cantilever ---
    mp = abl["multiscale_plate"]
    ms_l = mp["log_log_slopes"]
    ns = abl["poisson_sweep_m3"]
    ct = abl["cantilever_partial_clamp"]

    t_lines += [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.8pt}",
        r"\caption{Operator ablation: translation-only $2$-mode vs.\ complete $3$-mode RBM \texttt{Vector SA-AMG-V2} across perforated-plate meshes M1--M5 ($1{,}018$--$40{,}692$ DOFs), Poisson sweep $\nu_{\rm P}\in\{0.25,0.34,0.43,0.46\}$ on M3, and a bending/rotation-dominated $4:1$ cantilever beam with partial clamp ($y\in[0.25,0.75]$ on $x=0$; $\theta_{\min}=31.9^\circ$). \texttt{3-RBM} preserves $\kappa(M_h\mathbf K_h) \le 2.1$ and cuts energy contraction defect $6$--$16\times$ even on the slender cantilever.}",
        r"\label{tab:opres-elasticity-amg}",
        r"\fittable{%",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textbf{(A) Perforated-plate multiscale scaling M1--M5 (log--log solve slopes: 3-RBM $\beta=" + f"{ms_l['mode3_solve']:.2f}" + r"$, 2-mode $\beta=" + f"{ms_l['mode2_solve']:.2f}" + r"$, \texttt{spsolve} $\beta=" + f"{ms_l['spsolve']:.2f}" + r"$):}} \\",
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
        t_lines.append(
            f"Plate M3 & {nv} & \\multicolumn{{2}}{{c}}{{{e2:.4f} / {k2:.2f}}} & \\multicolumn{{2}}{{c}}{{{e3:.4f} / {k3:.2f}}} & -- & ${e2/e3:.1f}\\times$ & ${k2/k3:.1f}\\times$ \\\\"
        )
    for nv in ("0.30", "0.43"):
        d = ct["nu_cases"][nv]
        e2, e3 = d["mode2"]["energy_norm"]["mean"], d["mode3_rbm"]["energy_norm"]["mean"]
        k2, k3 = d["mode2"]["kappa"]["mean"], d["mode3_rbm"]["kappa"]["mean"]
        t_lines.append(
            f"Cantilever $4:1$ & {nv} & \\multicolumn{{2}}{{c}}{{{e2:.4f} / {k2:.1f}}} & \\multicolumn{{2}}{{c}}{{{e3:.4f} / {k3:.2f}}} & {d['mode3_rbm']['CO']:.2f} (O) / {d['mode3_rbm']['CG']:.2f} (G) & ${e2/e3:.1f}\\times$ & ${k2/k3:.1f}\\times$ \\\\"
        )
    t_lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        "",
    ]

    # --- Table S_el_3: FEM Reference Mesh Convergence ---
    fc = abl["fem_convergence"]
    t_lines += [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.0pt}",
        r"\caption{Five-seed $P_1$ finite-element reference mesh convergence across M1--M5 ($1{,}018$--$40{,}692$ free DOFs, measured against M5). Displacement $L^2$ error decays with empirical slope " + f"${fc['l2_slope']:.2f}$" + r" (theoretical $O(h^2)$) and Galerkin energy-norm error with slope " + f"${fc['energy_slope']:.2f}$" + r" (theoretical $O(h)$), while hole-rim peak von Mises stress converges smoothly under refinement.}",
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
        t_lines.append(
            f"{m_nm} & {lv['h_hole']:.4f} & {lv['free_dofs']:,} & {l2s} & {ens} & "
            f"{fmt_ms(lv['hole_max_vm_elem'],2)} & {fmt_ms(lv['hole_max_vm_nodal'],2)} \\\\"
        )
    t_lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table}",
        "",
    ]

    # --- Table S_el_4: Complete Stage-by-Stage & Fixed-Material Amortized Timing Breakdown ---
    gpu_lbl = hw["gpu"].replace("_", "\\_")
    cpu_lbl = hw["cpu"].replace("_", "\\_")
    t_lines += [
        r"\begin{table}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        f"\\caption{{Five-seed stage-by-stage P50 single-case inference latency decomposition (ms) on $\\mathcal{{T}}_c$ ($2{{,}}266$ DOFs) and $\\mathcal{{T}}_f$ ($8{{,}}166$ DOFs) measured on GPU (\\texttt{{{gpu_lbl}}}) and CPU (\\texttt{{{cpu_lbl}}}). Multi-load deployments with fixed material geometry amortize stiffness assembly and SA-AMG setup across load vectors, cutting per-case cost to ${tm['coarse']['fixed_mat_amortized_total_ms']['mean']:.2f}$--${tm['fine']['fixed_mat_amortized_total_ms']['mean']:.2f}$ ms.}}",
        r"\label{tab:opres-elasticity-timing}",
        r"\fittable{%",
        r"\begin{tabular}{llrr}",
        r"\toprule",
        r"Stage / pipeline configuration & Device & Coarse $\mathcal{T}_c$ (ms) & Fine $\mathcal{T}_f$ (ms) \\",
        r"\midrule",
        f"1. Single VectorDeepONet forward & GPU & {fmt_ms(tm['coarse']['single_deeponet_gpu_ms'],2)} & {fmt_ms(tm['fine']['single_deeponet_gpu_ms'],2)} \\\\",
        f"2a. FEM assembly + residual $\\mathbf K_h\\widehat{{\\mathbf U}}_h-\\mathbf F_h$ (varying $E,\\nu_{{\\rm P}}$) & CPU & {fmt_ms(tm['coarse']['fem_assembly_res_cpu_ms'],2)} & {fmt_ms(tm['fine']['fem_assembly_res_cpu_ms'],2)} \\\\",
        f"2b. Sparse residual $\\mathbf K_{{ff}}\\hat{{\\mathbf u}}_f-\\mathbf f_f$ (fixed material) & CPU & {fmt_ms(tm['coarse']['fixed_mat_spmv_res_cpu_ms'],2)} & {fmt_ms(tm['fine']['fixed_mat_spmv_res_cpu_ms'],2)} \\\\",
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
    ]

    write_tex_both("rev5_elasticity_supp_tables.tex", "\n".join(t_lines) + "\n")
    print("Wrote rev5_elasticity_supp_tables.tex")


# ---------------------------------------------------------------------------
# 5. NEW Figure 1: fig0_mechanism_pipeline.{pdf,png}
# ---------------------------------------------------------------------------
def plot_fig0_mechanism_pipeline() -> None:
    d = np.load(R5_DIR / "mechanism_strip_s42.npz")
    x = d["x"]

    fig = plt.figure(figsize=(11.6, 5.9), dpi=300)
    gs = fig.add_gridspec(2, 1, height_ratios=[0.88, 1.05], hspace=0.28)

    # --- Top Tier: Crisp Vector Pipeline Schematic ---
    ax0 = fig.add_subplot(gs[0])
    ax0.set_xlim(0, 100)
    ax0.set_ylim(0, 32)
    ax0.axis("off")

    def pbox(xc, yc, w, h, fc, ec, title, sub, tc=DARK, lw=1.25, tfz=8.0, sfz=6.7):
        p = FancyBboxPatch((xc - w / 2, yc - h / 2), w, h,
                           boxstyle="round,pad=0.35,rounding_size=0.9",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax0.add_patch(p)
        ax0.text(xc, yc + h * 0.19, title, ha="center", va="center", fontsize=tfz, fontweight="bold", color=tc)
        ax0.text(xc, yc - h * 0.19, sub, ha="center", va="center", fontsize=sfz, color=DARK, linespacing=1.25)

    pbox(8.8, 21.5, 15.6, 11.2, "#F3F4F6", SLATE,
         "1. Frozen Surrogate",
         "Single pre-trained $\\widehat{U}_h(A)$\n(FNO / U-Net / DeepONet)\nPoint forecast untouched", SLATE, tfz=7.7, sfz=6.3)
    pbox(27.5, 21.5, 16.0, 11.2, "#F8FAFC", DARK,
         "2. Discrete Residual",
         "Conservative $R_h = \\mathcal{N}_h(\\widehat{U}_h; A)$\nor FEM $\\mathbf{K}_h\\widehat{\\mathbf{U}}_h - \\mathbf{F}_h$\n$R_h = L_h e_h + \\tau_h + N_h$", DARK, tfz=7.7, sfz=6.3)
    pbox(49.5, 21.5, 22.8, 11.8, OP_LIGHT, OP_COLOR,
         "3. Boundary-Consistent Signed Lift",
         "$Z_h = B_h R_h$ (sign-preserving $\\approx L_h^{-1}$)\nLiouville DST-II | Adv-Diff | Guarded Strang\n$O(M)$ L-shape AMG | 3-RBM SA-AMG", OP_COLOR, lw=1.7, tfz=7.4, sfz=6.15)
    pbox(72.5, 21.5, 16.6, 11.2, "#ECFDF5", OP_COLOR,
         "4. RMS Envelope & Mix",
         "Physical / Local-$h$ $G_{\\ell,h}(Z_h^2)$\n$\\sigma_h = \\sqrt{(1-\\lambda)\\mathrm{RMS}^2 + \\lambda\\tilde{\\sigma}_h^2}$\nDeg.-1 pos. homogeneous", OP_COLOR, tfz=7.7, sfz=6.3)
    pbox(91.2, 21.5, 15.6, 11.2, "#EBF3FA", SLATE,
         "5. Conformal Band",
         r"Max-score $S_h=\max|\widehat{U}-U|/\sigma_h$" "\n"
         r"$\widehat{U}_h(x) \pm \widehat{q}_{1-\alpha}\,\sigma_h(x)$" "\n"
         "Exact ID + resolved $h\\to h/2$", SLATE, lw=1.5, tfz=7.7, sfz=6.3)

    for x0, x1, col in ((17.0, 19.1, DARK), (35.9, 37.7, DARK), (61.3, 63.8, OP_COLOR), (81.2, 83.0, OP_COLOR)):
        ax0.add_patch(FancyArrowPatch((x0, 21.5), (x1, 21.5), arrowstyle="-|>", mutation_scale=11, lw=1.4, color=col))

    # Dashed Engineering Extension Branches underneath (well separated)
    pbox(25.0, 5.2, 45.0, 8.2, EN_LIGHT, EN_COLOR,
         "Engineering Branch A: Orthogonal Point-Corrector Stacking",
         r"If $B_h$ is contractive ($\delta_{\rm inv}<1$), update $\widehat{U}_h^{\rm corr} = \widehat{U}_h - Z_h$," "\n"
         "then stack a fresh OpRes-CP conformal scale",
         EN_COLOR, lw=1.1, tfz=7.2, sfz=6.1)
    pbox(74.5, 5.2, 47.0, 8.2, "#F5F3FF", MC_COLOR,
         "Engineering Branch B: Shift Weighting, Kernel Rule & Adaptive Gate",
         r"Compact $p$-D summary WCP | Pre-deploy $\ell_{\rm pix}\geq 2$ rule |" "\n"
         r"Cal Input+Phys gate & Val-anchored mixture $\lambda(A)$",
         MC_COLOR, lw=1.1, tfz=7.2, sfz=6.1)

    ax0.add_patch(FancyArrowPatch((44.0, 15.2), (32.0, 9.7), arrowstyle="-|>", mutation_scale=10, lw=1.1, ls="--", color=EN_COLOR))
    ax0.add_patch(FancyArrowPatch((72.0, 15.5), (74.5, 9.7), arrowstyle="-|>", mutation_scale=10, lw=1.1, ls="--", color=MC_COLOR))
    ax0.text(50.0, 30.2, "Physics-as-Scale Pipeline: Signed Residual Lifting & Engineering Extensions",
             ha="center", va="center", fontsize=9.6, fontweight="bold", color=DARK)

    # --- Bottom Tier: 4-Panel Real Seed-42 Data Mechanism Strip ---
    gs_bot = gs[1].subgridspec(1, 4, wspace=0.60)
    axs = [fig.add_subplot(gs_bot[0, j]) for j in range(4)]

    # (a) Raw |R_h| vs |e_h|
    ax = axs[0]
    r_abs = np.abs(d["id_r"])
    e_abs = np.abs(d["id_e"])
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    l1, = ax.plot(x, e_abs, color=DARK, lw=1.7, label=r"True $|e_h|$ (left)")
    l2, = ax_r.plot(x, r_abs, color=EN_COLOR, lw=1.05, alpha=0.85, ls="-", label=r"Raw $|R_h|$ (right)")
    ax.set_xlabel(r"Coordinate $x$ ($y$ slice)")
    ax.set_ylabel(r"$|e_h(x)|$", color=DARK)
    ax_r.set_ylabel(r"$|R_h|$", color=EN_COLOR, fontsize=7.6, labelpad=2)
    ax_r.tick_params(axis="y", labelcolor=EN_COLOR, labelsize=7.0)
    ax.set_title("(a) Raw residual mismatch")
    ax.legend([l1, l2], [r"True $|e_h|$", r"Raw $|R_h|$"], frameon=False, loc="upper left", fontsize=6.4)

    # (b) Unsigned B_h|R_h| vs Signed Z_h
    ax = axs[1]
    ax.plot(x, d["id_e"], color=DARK, lw=1.7, label=r"True $e_h$")
    ax.plot(x, d["id_z_signed"], color=OP_COLOR, lw=1.6, ls="--", label=r"Signed $Z_h = B_h R_h$")
    ax.plot(x, d["id_z_unsigned"], color=EN_COLOR, lw=1.3, ls=":", label=r"Unsigned $B_h |R_h|$")
    ax.axhline(0.0, color=GRAY, lw=0.6, ls="-", alpha=0.5)
    ax.set_xlabel(r"Coordinate $x$")
    ax.set_ylabel("Lifted field", labelpad=2)
    ax.set_title("(b) Sign cancellation")
    ax.legend(frameon=False, loc="upper right", fontsize=6.1, handlelength=1.4)

    # (c) |Z_h| zero-trough vs RMS Envelope sigma_h
    ax = axs[2]
    z_abs = np.abs(d["id_z_signed"])
    ax.plot(x, e_abs, color=DARK, lw=1.4, label=r"True $|e_h|$")
    ax.plot(x, z_abs, color=SLATE, lw=1.2, ls="-.", label=r"$|Z_h|$ (unsmoothed)")
    ax.plot(x, d["id_sigma"], color=OP_COLOR, lw=1.8, label=r"RMS env. $\sigma_h$")
    # Annotate minimum zero-trough inside middle region where |e_h| is non-negligible
    mid_m = (x > 0.15) & (x < 0.85) & (e_abs > 0.15 * e_abs.max())
    if np.any(mid_m):
        cand = np.flatnonzero(mid_m)
        t_idx = cand[np.argmin(z_abs[cand])]
        ax.scatter([x[t_idx]], [z_abs[t_idx]], color=EN_COLOR, s=22, zorder=5)
        ax.annotate("zero trough", xy=(x[t_idx], z_abs[t_idx]),
                    xytext=(max(x[t_idx] - 0.42, 0.36), 0.14 * e_abs.max()),
                    arrowprops=dict(arrowstyle="->", color=EN_COLOR, lw=0.9),
                    fontsize=6.2, color=EN_COLOR, fontweight="bold")
    ax.set_xlabel(r"Coordinate $x$")
    ax.set_ylabel("Scale / error")
    ax.set_title("(c) Zero-trough filling")
    ax.legend(frameon=False, loc="upper left", fontsize=6.1, handlelength=1.4)

    # (d) Darcy OOD-B (Prop 3): Point Corrector Overshoot vs OpRes-CP Band
    ax = axs[3]
    ut = d["ob_u_true"]
    uh = d["ob_u_hat"]
    uc = d["ob_u_corr"]
    bh = d["ob_band_half"]
    ax.fill_between(x, uh - bh, uh + bh, color=OP_LIGHT, alpha=0.85, label="OpRes-CP band")
    ax.plot(x, ut, color=DARK, lw=1.7, label=r"True $U_h$")
    ax.plot(x, uh, color=SLATE, lw=1.2, ls="--", label=r"Frozen $\widehat{U}_h$")
    ax.plot(x, uc, color=EN_COLOR, lw=1.3, ls="-.", label=r"Pt. corr. $\widehat{U}_h-Z_h$")
    ax.set_xlabel(r"Coordinate $x$ (Darcy OOD-B)")
    ax.set_ylabel(r"Solution $u$")
    dh_val = float(d["ob_d_h"])
    ax.set_title(f"(d) Prop. 3 ($d_h={dh_val:.1f}>1$)")
    ax.legend(frameon=False, loc="best", fontsize=5.9, handlelength=1.3)

    for out_dir in (OUT_FIG,):
        fig.savefig(out_dir / "fig0_mechanism_pipeline.pdf", bbox_inches="tight")
        fig.savefig(out_dir / "fig0_mechanism_pipeline.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved fig0_mechanism_pipeline.{pdf,png}")


# ---------------------------------------------------------------------------
# 6. Upgraded fig10_elasticity_fem.{pdf,png} (Rev5 3-RBM + Local-h + NL-Diff)
# ---------------------------------------------------------------------------
def plot_fig10_elasticity_v5(t2: dict) -> None:
    ex = np.load(R5_DIR / "elasticity_example_s42_v5.npz")
    pts, tris = ex["pts_c"], ex["tris_c"]
    triang = mtri.Triangulation(pts[:, 0], pts[:, 1], tris)

    fig, axes = plt.subplots(2, 4, figsize=(11.8, 5.6), dpi=300)
    th = np.linspace(0, 2 * np.pi, 100)

    # Top row: Mesh + Reference vM + Error vM + Rev5 Full Width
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

    s = t2["summary"]
    disp_keys = [
        ("5-Ens. (mean center)", "5-Ens. (mean)", EN_COLOR),
        ("Zienkiewicz-Zhu + CP", "ZZ+CP", "#9CA3AF"),
        ("BR/Verfurth FEM + CP", "BR+CP", "#6B7280"),
        ("Uniform-CP", "Uniform", "#4B5563"),
        ("OpRes-CP (2-mode Fixed-l)", "OpRes (2-m.)", MC_COLOR),
        ("OpRes-CP (3-RBM Local-h)", "OpRes (3-RBM)", OP_COLOR),
        ("Jha Corrector + OpRes-CP", "Jha+OpRes", SLATE),
    ]
    vm_keys = [
        ("5-Ens. (mean center)", "5-Ens. (mean)", EN_COLOR),
        ("Zienkiewicz-Zhu + CP", "ZZ+CP", "#9CA3AF"),
        ("BR/Verfurth FEM + CP", "BR+CP", "#6B7280"),
        ("Uniform-CP", "Uniform", "#4B5563"),
        ("OpRes-CP (3-RBM Fixed-l + Gateaux)", "Fixed-l+Gat.", MC_COLOR),
        ("OpRes-CP (3-RBM Local-h + NL-Diff)", "Local-h+NL", OP_COLOR),
        ("Jha Corrector + OpRes-CP", "Jha+OpRes", SLATE),
    ]

    ax = axes[1, 0]
    y_p = np.arange(len(disp_keys))
    vals = [s["splits"]["id"]["displacement"][k]["matched90_width"]["mean"] for k, _, _ in disp_keys]
    sds = [s["splits"]["id"]["displacement"][k]["matched90_width"]["sd"] for k, _, _ in disp_keys]
    ax.barh(y_p, vals, xerr=sds, color=[c for _, _, c in disp_keys], height=0.65, capsize=2)
    ax.text(vals[-1] + 0.03 * max(vals), y_p[-1], f"{vals[-1]:.4f}", va="center", ha="left", fontsize=6.2, color=SLATE, fontweight="bold")
    ax.set_yticks(y_p); ax.set_yticklabels([l for _, l, _ in disp_keys], fontsize=7.0)
    ax.invert_yaxis()
    ax.set_xlabel("Matched-90% width (disp.)")
    ax.set_title(r"(e) ID displacement width ($\mathcal{T}_c$)")

    ax = axes[1, 1]
    vals_v = [s["splits"]["id"]["von_mises_elem"][k]["matched90_width"]["mean"] for k, _, _ in vm_keys]
    sds_v = [s["splits"]["id"]["von_mises_elem"][k]["matched90_width"]["sd"] for k, _, _ in vm_keys]
    ax.barh(y_p, vals_v, xerr=sds_v, color=[c for _, _, c in vm_keys], height=0.65, capsize=2)
    ax.text(vals_v[-1] + 0.03 * max(vals_v), y_p[-1], f"{vals_v[-1]:.4f}", va="center", ha="left", fontsize=6.2, color=SLATE, fontweight="bold")
    ax.set_yticks(y_p); ax.set_yticklabels([l for _, l, _ in vm_keys], fontsize=7.0)
    ax.invert_yaxis()
    ax.set_xlabel(r"Matched-90% width ($\sigma_{\rm vM}$)")
    ax.set_title(r"(f) ID von Mises stress width")

    # (g) Fine Mesh Recovery: Disp & Stress on T_f across key baselines
    ax = axes[1, 2]
    fine_bars = [
        ("BR+CP", "BR/Verfurth FEM + CP", "BR/Verfurth FEM + CP"),
        ("ZZ+CP", "Zienkiewicz-Zhu + CP", "Zienkiewicz-Zhu + CP"),
        ("5-Ens.", "5-Ens. (mean center)", "5-Ens. (mean center)"),
        ("Fixed-l\n+Gat.", "OpRes-CP (3-RBM Fixed-l)", "OpRes-CP (3-RBM Fixed-l + Gateaux)"),
        ("Local-h\n+NL", "OpRes-CP (3-RBM Local-h)", "OpRes-CP (3-RBM Local-h + NL-Diff)"),
    ]
    xf = np.arange(len(fine_bars))
    cd = [100.0 * s["splits"]["fine_paired"]["displacement"][dk]["coverage"]["mean"] for _, dk, _ in fine_bars]
    cv_t = [100.0 * s["splits"]["fine_paired"]["von_mises_elem"][vk]["coverage"]["mean"] for _, _, vk in fine_bars]
    cv_n = [
        100.0 * s["splits"]["fine_paired"]["von_mises_nodal"][
            "OpRes-CP (3-RBM Fixed-l + Gateaux)" if vk == "OpRes-CP (3-RBM Fixed-l + Gateaux)"
            else "OpRes-CP (3-RBM Local-h + NL-Diff)" if vk == "OpRes-CP (3-RBM Local-h + NL-Diff)"
            else vk
        ]["coverage"]["mean"]
        for _, _, vk in fine_bars
    ]
    w_b = 0.26
    ax.bar(xf - w_b, cd, width=w_b, color=SLATE, label=r"Fine disp. $\mathbf{u}_h$")
    ax.bar(xf, cv_t, width=w_b, color=OP_COLOR, label=r"Fine $\sigma_{\rm vM}$ (elem)")
    ax.bar(xf + w_b, cv_n, width=w_b, color=EN_COLOR, label=r"Fine $\sigma_{\rm vM}^*$ (nodal)")
    ax.axhline(90.0, ls="--", lw=0.9, color=DARK)
    ax.set_xticks(xf); ax.set_xticklabels([l for l, _, _ in fine_bars], fontsize=6.6)
    ax.set_ylim(0, 114)
    ax.set_ylabel(r"Zero-shot $\mathcal{T}_f$ cov. (%)")
    ax.set_title(r"(g) Fine-mesh $\mathcal{T}_f$ recovery")
    ax.legend(frameon=False, loc="upper left", fontsize=5.8, ncol=1)

    # (h) 2-mode vs 3-RBM Energy Contraction & Cantilever Stress Test
    ax = axes[1, 3]
    abl = t2["operator_ablations"]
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
    print("Saved updated fig10_elasticity_fem.{pdf,png}")


# ---------------------------------------------------------------------------
# 7. Upgraded Graphical Abstract (>= 2400 x 1000 px, embedded real mechanism curves)
# ---------------------------------------------------------------------------
def plot_graphical_abstract_v5(t2: dict) -> None:
    d = np.load(R5_DIR / "mechanism_strip_s42.npz")
    x = d["x"]

    fig = plt.figure(figsize=(10.6, 4.3), dpi=300)
    # Outer canvas for header + workflow + cards, plus 2 inset real-data mechanism plots
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 42)
    ax.axis("off")

    ax.text(50, 40.0,
            "OpRes-CP: Signed Residual Lifting for Scalar & Vector PDE Conformal Bands",
            ha="center", va="center", fontsize=11.4, fontweight="bold", color=DARK)
    ax.text(50, 37.3,
            "Scale Order-Preservation << Contractive Point Correction  |  Zero Surrogate Retraining",
            ha="center", va="center", fontsize=8.3, color=OP_COLOR, fontweight="bold")

    def card(x0, y0, w, h, fc, ec, title, body, tc=DARK, lw=1.25):
        p = FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.45,rounding_size=1.0",
                           facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(p)
        ax.text(x0 + w / 2, y0 + h - 1.6, title, ha="center", va="top", fontsize=7.9, fontweight="bold", color=tc)
        if body:
            ax.text(x0 + w / 2, y0 + h / 2 - 1.0, body, ha="center", va="center", fontsize=6.7, color=DARK, linespacing=1.28)

    # Left column: Prior UQ pitfalls & Pipeline stage 1
    card(1.8, 19.8, 25.0, 14.4, EN_LIGHT, EN_COLOR,
         "1. Frozen Surrogate & Residual",
         "Ensembles: 5x cost; shared-bias troughs\n"
         "Raw |R_h|: O(h^-m) high-freq spikes\n"
         "FEM BR/ZZ: collapse as h -> h/2\n\n"
         "OpRes keeps U_hat frozen and computes\n"
         "R_h = N_h(U_hat) or K_h U_hat - F_h",
         EN_COLOR)
    card(1.8, 2.2, 25.0, 15.2, OP_LIGHT, OP_COLOR,
         "2. Signed Inverse Lifting",
         "Z_h = B_h R_h (sign-preserving ~ L_h^-1)\n"
         "- Structured: Liouville DST-II / Causal / Strang\n"
         "- L-shape: O(M) Galerkin AMG\n"
         "- Unstr. FEM: 3-RBM Vector SA-AMG-V2\n"
         "  ||I-BK||_K = 0.04-0.19 (up to nu=0.43)",
         OP_COLOR, lw=1.6)

    # Center block frame holding 2 REAL DATA plots + Proposition 3 highlight
    card(29.8, 2.2, 40.4, 32.0, "#FAFAFA", SLATE,
         "3. Real-Data Mechanism & Proposition 3 Bridge",
         "", SLATE, lw=1.4)
    ax.text(50.0, 4.3,
            "Envelope + deg.-1 hom. guarantee rho_i >= rho_lb (100% pass across 5 PDEs)\neven when point correction diverges (delta_inv > 1)",
            ha="center", va="center", fontsize=6.0, color=DARK, fontweight="bold", linespacing=1.22)

    # Inset real-data plot 1: Sign cancellation & envelope
    ax_in1 = fig.add_axes([0.325, 0.21, 0.165, 0.48])
    ax_in1.plot(x, np.abs(d["id_e"]), color=DARK, lw=1.2, label="|e_h|")
    ax_in1.plot(x, np.abs(d["id_z_signed"]), color=SLATE, lw=0.95, ls="--", label="|Z_h|")
    ax_in1.plot(x, d["id_sigma"], color=OP_COLOR, lw=1.3, label="sigma_h")
    ax_in1.set_title("Signed Z_h & RMS env.", fontsize=7.0, pad=3)
    ax_in1.set_xticks([0, 0.5, 1.0]); ax_in1.tick_params(labelsize=6.0)
    ax_in1.legend(frameon=False, fontsize=5.6, loc="upper left", handlelength=1.1)

    # Inset real-data plot 2: Darcy OOD-B point corrector overshoot vs OpRes-CP band
    ax_in2 = fig.add_axes([0.520, 0.21, 0.165, 0.48])
    ax_in2.fill_between(x, d["ob_u_hat"] - d["ob_band_half"], d["ob_u_hat"] + d["ob_band_half"],
                        color=OP_LIGHT, alpha=0.9, label="Band")
    ax_in2.plot(x, d["ob_u_true"], color=DARK, lw=1.2, label="True u")
    ax_in2.plot(x, d["ob_u_corr"], color=EN_COLOR, lw=1.05, ls="-.", label="Pt corr.")
    ax_in2.set_title("OOD-B: Pt-Corr. vs Band", fontsize=7.0, pad=3)
    ax_in2.set_xticks([0, 0.5, 1.0]); ax_in2.tick_params(labelsize=6.0)
    ax_in2.legend(frameon=False, fontsize=5.6, loc="best", handlelength=1.1)

    # Right column: Quantitative Impact
    sp_id = t2["summary"]["splits"]["id"]
    sp_fn = t2["summary"]["splits"]["fine_paired"]
    d_rat = sp_id["displacement"]["5-Ens. (mean center)"]["matched90_width"]["mean"] / sp_id["displacement"]["OpRes-CP (3-RBM Local-h)"]["matched90_width"]["mean"]
    v_rat = sp_id["von_mises_elem"]["5-Ens. (mean center)"]["matched90_width"]["mean"] / sp_id["von_mises_elem"]["OpRes-CP (3-RBM Local-h + NL-Diff)"]["matched90_width"]["mean"]
    f_dcov = 100.0 * sp_fn["displacement"]["OpRes-CP (3-RBM Local-h)"]["coverage"]["mean"]
    f_vcov = 100.0 * sp_fn["von_mises_elem"]["OpRes-CP (3-RBM Local-h + NL-Diff)"]["coverage"]["mean"]

    card(73.2, 19.8, 25.0, 14.4, "#EBF3FA", SLATE,
         "4A. Simultaneous Sharpness",
         "Structured ID m90 (5 seeds):\n"
         "  47%-92% narrower vs. 5-FNO Ens.\n"
         "  57%-90% narrower vs. Val-Fit LSCI\n"
         f"2D FEM Elasticity (vs. 5-Ens.):\n"
         f"  {d_rat:.1f}x disp & {v_rat:.1f}x von Mises narrower",
         SLATE)
    card(73.2, 2.2, 25.0, 15.2, "#ECFDF5", OP_COLOR,
         "4B. Generalization & Diagnostics",
         f"Fine T_f recovery: {f_dcov:.1f}% u_h / {f_vcov:.1f}% vM\n"
         "Stacks onto Jha corr. (2.1-5.1x)\n"
         "SPD-PCG Cheb. bound + exact NL rem.\n"
         "Compact WCP, ell_pix>=2 rule, &\n"
         "exchangeable gate lambda(A)",
         OP_COLOR)

    ax.add_patch(FancyArrowPatch((14.3, 19.4), (14.3, 17.8), arrowstyle="-|>", mutation_scale=11, lw=1.3, color=DARK))
    ax.add_patch(FancyArrowPatch((27.2, 9.8), (29.4, 9.8), arrowstyle="-|>", mutation_scale=12, lw=1.4, color=OP_COLOR))
    ax.add_patch(FancyArrowPatch((70.6, 26.8), (72.8, 26.8), arrowstyle="-|>", mutation_scale=12, lw=1.4, color=SLATE))
    ax.add_patch(FancyArrowPatch((70.6, 9.8), (72.8, 9.8), arrowstyle="-|>", mutation_scale=12, lw=1.4, color=OP_COLOR))

    for ext in ("pdf", "png"):
        fig.savefig(OUT_FIG / f"graphical_abstract.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved upgraded graphical_abstract.{pdf,png}")


# ---------------------------------------------------------------------------
# 8. Export Ordered Figure_1..N into submission_package/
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
    t1 = load_json(R5_DIR / "task1_theory_bridge.json")
    t2 = load_json(R5_DIR / "task2_elasticity_v5.json")

    build_sa_amg_spec_table(t2)
    build_prop3_table(t1)
    build_rev5_elasticity_main_table(t2)
    build_rev5_elasticity_supp_tables(t2)
    plot_fig0_mechanism_pipeline()
    plot_fig10_elasticity_v5(t2)
    plot_graphical_abstract_v5(t2)
    export_ordered_figures()
    print("[Rev5 Tables & Figures] All Rev5 tables, fig0, fig10, GA, and ordered Figure_1..11 updated cleanly.")


if __name__ == "__main__":
    main()
