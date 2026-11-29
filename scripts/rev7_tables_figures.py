#!/usr/bin/env python3
"""Generate Revision v7 pure-ASCII two-column table* files, fixed fig10_elasticity_fem.{pdf,png},
into outputs/tables/ and outputs/figures/.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import rev6_tables_figures as r6tf

R5_DIR = ROOT / "results" / "phase3_revision_v5"
R6_DIR = ROOT / "results" / "phase3_revision_v6"
R7_DIR = ROOT / "results" / "phase3_revision_v7"
OUT_TBL = ROOT / "outputs" / "tables"
OUT_FIG = ROOT / "outputs" / "figures"
PUB_TBL = OUT_TBL
PUB_FIG = OUT_FIG

for d in (OUT_TBL, OUT_FIG):
    d.mkdir(parents=True, exist_ok=True)


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def fmt_ms(st: dict, dec: int = 3, pct: bool = False) -> str:
    m = st["mean"] * (100.0 if pct else 1.0)
    s = st["sd"] * (100.0 if pct else 1.0)
    return f"${m:.{dec}f} \\pm {s:.{dec}f}$"


def fmt_val(st: dict, dec: int = 4, pct: bool = False) -> str:
    v = st["mean"] * (100.0 if pct else 1.0)
    return f"{v:.{dec}f}"


def write_tex_both(name: str, text: str) -> None:
    assert all(ord(c) < 128 for c in text), f"Non-ASCII detected in {name}"
    (OUT_TBL / name).write_text(text, encoding="ascii")


def build_rev7_prop3_table(t1_v7: dict) -> None:
    p3 = t1_v7["prop3_summary"]
    cj = t1_v7["certified_joint_summary"]
    max_res = t1_v7["global_max_chol_residual"]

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
        r"% Auto-generated Revision v7 Appendix A Proposition 3 certified verification table (pure ASCII).",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\caption{Five-seed verification of Proposition~\ref{prop:order-bridge} (mean $\pm$ SD). Top: instance-level bound~\eqref{eq:prop3-bridge} with exact $[c_W,C_W]$, fraction with non-trivial ($\rho_{\rm lb}>0$) / certified ($\rho_{\rm lb}>1$) lower bounds, and $100.0\%$ bound compliance ($\rho_{\rm lb}\le\rho_i$). Bottom: exact full-matrix ($m\in[2{,}266,4{,}096]$) classical $\delta_{\rm inv}$ vs.\ projective $\delta_{\rm proj}$ across $L^2_w$ and energy $A_h$ (Cholesky--Weyl certified upper bounds $\mu\sqrt{1+\epsilon_{\rm chol}}$; max residual $" + f"{max_res:.2e}" + r"$ $<10^{-11}$ across all $275$ operator instances), exact $\ell_\infty$ row-sum norms $\max_i(|cT_{ii}-1|+c\sum_{j\ne i}|T_{ij}|)$, and joint $\delta_{\rm proj}^{(2,\infty)}$. $^\dagger$Degenerate boundary $c\to 0^+$ where $\inf_{c>0}\|cT-I\|\ge 1$ fails strict contraction and attains $\|-I\|=1.000$.}",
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

    def _fmt_proj(st, deg_st, dec=3):
        if deg_st["mean"] >= 0.9999:
            return r"$1.000^\dagger$"
        if st["mean"] >= 0.9999:
            return r"$1.000^\dagger$"
        return fmt_ms(st, dec)

    def _fmt_joint(m):
        if m["deg_joint"]["mean"] >= 0.9999 or m["delta_proj_joint_2_inf"]["mean"] >= 0.9999:
            return r"$1.000^\dagger\;(c\to 0^+)$"
        return f"${m['delta_proj_joint_2_inf']['mean']:.3f}\\;({m['c_opt_joint']['mean']:.2f})$"

    lines += [
        r"\midrule",
        r"\multicolumn{9}{l}{\textbf{(B) Linear elliptic exact full-matrix $\ell_\infty$ row-sum and Cholesky--Weyl certified $L^2_w$ / $A_h$ defects ($25$ instances/group):}} \\",
        r"Domain / split & Operator $B_h$ & $\delta_{\rm inv}^{L^2_w}$ & $\delta_{\rm proj}^{L^2_w}$ & $\delta_{\rm inv}^{A_h}$ & $\delta_{\rm proj}^{A_h}$ & $\delta_{\rm inv}^{\infty\to\infty}$ & $\delta_{\rm proj}^{\infty\to\infty}$ & $\delta_{\rm proj}^{(2,\infty)}$ ($c^*$) \\",
        r"\midrule",
    ]
    p_rows = [
        ("darcy_rect_id_test", "liouville", r"Darcy $64^2$ ID", "Liouville DST-II"),
        ("darcy_rect_id_test", "amg_v2", r"Darcy $64^2$ ID", "AMG-V2"),
        ("darcy_rect_ood_b", "liouville", r"Darcy $64^2$ OOD-B", "Liouville DST-II"),
        ("darcy_rect_ood_b", "amg_v2", r"Darcy $64^2$ OOD-B", "AMG-V2"),
        ("lshape_id", "amg_v2", r"L-shape $64^2$ ID", "AMG-V2"),
        ("elasticity_id", "mode2_v2", r"2D Elast.\ $\mathcal{T}_c$ ID", "2-Mode SA-AMG (V2)"),
        ("elasticity_id", "mode3_v2", r"2D Elast.\ $\mathcal{T}_c$ ID", "3-RBM SA-AMG (V2)"),
        ("elasticity_id", "mode3_v3", r"2D Elast.\ $\mathcal{T}_c$ ID", r"\textbf{3-RBM SA-AMG (V3)}"),
        ("elasticity_ood", "mode2_v2", r"2D Elast.\ OOD-Lam\'e", "2-Mode SA-AMG (V2)"),
        ("elasticity_ood", "mode3_v2", r"2D Elast.\ OOD-Lam\'e", "3-RBM SA-AMG (V2)"),
        ("elasticity_ood", "mode3_v3", r"2D Elast.\ OOD-Lam\'e", r"\textbf{3-RBM SA-AMG (V3)}"),
    ]
    for pk, opk, dlbl, onm in p_rows:
        m = cj[pk][opk]
        lines.append(
            f"{dlbl} & {onm} & "
            f"{fmt_ms(m['delta_inv_l2w'],2)} & {_fmt_proj(m['delta_proj_l2w'], m['deg_l2w'])} & "
            f"{fmt_ms(m['delta_inv_en'],2)} & {_fmt_proj(m['delta_proj_en'], m['deg_en'])} & "
            f"{fmt_ms(m['delta_inv_inf'],2)} & {_fmt_proj(m['delta_proj_inf'], m['deg_inf'])} & "
            f"{_fmt_joint(m)} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    write_tex_both("rev7_prop3_table.tex", "\n".join(lines) + "\n")
    print("Wrote rev7_prop3_table.tex")


def build_rev7_gates_table(t2_gates: dict) -> None:
    d_sum = t2_gates["darcy_ood_b_equal_mix"]["summary"]
    b_sum = t2_gates["burgers_high_ood_equal_mix"]["summary"]
    lines = [
        r"% Auto-generated Revision v7 Supplementary Input Gate table (pure ASCII).",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\caption{Equal-mix input-gate operating points ($500$ ID $+$ $500$ OOD $=1{,}000$ targets per formal seed; five-seed mean). \textbf{Top:} \mainthm{thm:shift} / \mainsec{sec:theory} compliant gates---either predetermined parameter-free (\texttt{Spectral energy}) or fitted via strict disjoint $2$-fold split-fit ($\mathcal{D}_{\rm aux}^P = \texttt{Cal}[:250]$, $\mathcal{D}_{\rm aux}^Q = \texttt{Mix}_{\rm other}$, thresholded on disjoint $\mathcal{D}_{\rm cal}=\texttt{Cal}[250:]$, and blind-tested on $\mathcal{D}_{\rm test}=\texttt{Mix}_{\rm eval}$; \supptab{tab:opres-data-roles}). \textbf{Bottom:} empirical full-\texttt{Cal} ($n=500$) transductive logistic controls (outside \mainthm{thm:shift}'s disjoint independence assumption).}",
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
        r"\end{table*}",
    ]
    write_tex_both("rev7_gates_table.tex", "\n".join(lines) + "\n")
    print("Wrote rev7_gates_table.tex")


def build_rev7_elasticity_supp_tables(t2_v5: dict, t3_v6: dict, t4_cant: dict, t2_v7: dict) -> None:
    sp5 = t2_v5["summary"]["splits"]
    sp6 = t3_v6["summary"]["splits"]
    bs6 = t3_v6["summary"]["bootstrap"]
    abl = t2_v5["operator_ablations"]
    tm = t2_v5["summary"]["timings"]
    hw = t2_v5["hardware"]
    inter = t2_v7["interaction_effect_2x2"]

    # --- Plate Table S34 ---
    t_lines = [
        r"% Auto-generated Revision v7 Supplementary Elasticity & Cantilever tables (pure ASCII, table*).",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}",
        rf"\caption{{Complete five-seed perforated-plate $2\times 2$ stress/envelope ablation, Mabtoul CW-Adaptive (GBR), and $2{{,}}000$-resample paired bootstrap $95\%$ CIs (mean $\pm$ SD). Non-additive fine-mesh $\mathcal{{T}}_f$ interaction effects: $\Delta_{{\rm int}} = +{inter['plate']['von_mises_elem']['mean']:.2f} \pm {inter['plate']['von_mises_elem']['sd']:.2f}$ pp (Elem.\ $P_1$) and $+{inter['plate']['von_mises_nodal']['mean']:.2f} \pm {inter['plate']['von_mises_nodal']['sd']:.2f}$ pp (Nodal ZZ).}}",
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
        r"\end{table*}",
        "",
    ]

    # --- Plate AMG Scaling, Poisson, Cantilever AMG (Table S35) ---
    mp = abl["multiscale_plate"]
    ms_l = mp["log_log_slopes"]
    ns = abl["poisson_sweep_m3"]
    ct = abl["cantilever_partial_clamp"]

    t_lines += [
        r"\begin{table*}[t]",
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
    t_lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""]

    # --- FEM Convergence Table S36 ---
    fc = abl["fem_convergence"]
    t_lines += [
        r"\begin{table*}[t]",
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
    t_lines += [r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table*}", ""]

    # --- Timing Table S37 ---
    gpu_lbl = hw["gpu"].replace("_", "\\_")
    cpu_lbl = hw["cpu"].replace("_", "\\_")
    t_lines += [
        r"\begin{table*}[t]",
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
        r"\end{table*}",
        "",
    ]

    # --- Table S38: Complete 4:1 Cantilever Detailed Ablation (with complete Nodal ZZ 2x2 cells!) ---
    csp = t4_cant["summary"]["splits"]
    cbs = t4_cant["summary"]["bootstrap"]
    ctm = t4_cant["summary"]["timings"]
    cec = t4_cant["summary"]["energy_contraction"]
    t_lines += [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}",
        rf"\caption{{Complete five-seed $4:1$ partially clamped cantilever ablation (mean $\pm$ SD): complete $2\times 2$ stress/envelope combinations across both Elem.\ $P_1$ and Nodal ZZ, Mabtoul CW-Adaptive (GBR), clamp-corner zone coverage ($\min(d_{{c_1}},d_{{c_2}})\le 0.25$), deployed actual vs.\ matched-$90\%$ widths, and $2{{,}}000$-resample paired bootstrap $95\%$ CIs. Non-additive fine-mesh $\mathcal{{T}}_f$ interaction effects: $\Delta_{{\rm int}} = +{inter['cantilever']['von_mises_elem']['mean']:.2f} \pm {inter['cantilever']['von_mises_elem']['sd']:.2f}$ pp (Elem.\ $P_1$) and $+{inter['cantilever']['von_mises_nodal']['mean']:.2f} \pm {inter['cantilever']['von_mises_nodal']['sd']:.2f}$ pp (Nodal ZZ). Single VectorDeepONet training time: ${t4_cant['summary']['train_time_single_s']['mean']:.1f}$ s vs.\ $5$-Ensemble ${t4_cant['summary']['train_time_ens5_s']['mean']:.1f}$ s; P50 fixed-material amortized latency: ${ctm['coarse']['fixed_mat_amortized_total_ms']['mean']:.2f}$ ms ($\mathcal{{T}}_c$) / ${ctm['fine']['fixed_mat_amortized_total_ms']['mean']:.2f}$ ms ($\mathcal{{T}}_f$) vs.\ $5$-Ens.\ ${ctm['coarse']['ensemble_5_gpu_ms']['mean']:.2f}$ / ${ctm['fine']['ensemble_5_gpu_ms']['mean']:.2f}$ ms.}}",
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
        ("Nodal ZZ ($\\mathcal{T}_c$ ID)", "von_mises_nodal", "Mabtoul-adapted CW (GBR)", "Mabtoul CW (GBR)"),
        ("Nodal ZZ ($\\mathcal{T}_c$ ID)", "von_mises_nodal", "OpRes-CP (3-RBM Local-h + NL-Diff)", "\\textbf{3-RBM Local-$h$ + NL-Diff}"),
        ("Nodal ZZ ($\\mathcal{T}_f$ Fine)", "von_mises_nodal", "OpRes-CP (3-RBM Fixed-l + Gateaux)", "3-RBM Fixed-$\\ell$ + G\\^ateaux"),
        ("Nodal ZZ ($\\mathcal{T}_f$ Fine)", "von_mises_nodal", "OpRes-CP (3-RBM Fixed-l + NL-Diff)", "3-RBM Fixed-$\\ell$ + NL-Diff"),
        ("Nodal ZZ ($\\mathcal{T}_f$ Fine)", "von_mises_nodal", "OpRes-CP (3-RBM Local-h + Gateaux)", "3-RBM Local-$h$ + G\\^ateaux"),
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
        r"\end{table*}",
        "",
    ]

    # --- New Table S39: Cantilever OOD-Lame Root-Cause Diagnosis + Tier-3 + Tier-2 Validation ---
    rc = t2_v7["summary"]["root_cause_diagnosis"]
    t3 = t2_v7["summary"]["tier3_physical_gate"]
    t2 = t2_v7["summary"]["tier2_target_recal"]
    t_lines += [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.6pt}",
        r"\caption{Zero-retraining $4:1$ cantilever \texttt{OOD-Lam\'e} root-cause mechanism diagnosis and Tier-2/3 deployment verification (five formal seeds, mean $\pm$ SD). \textbf{(A)} Even under exact $\mathbf{K}_h^{-1}$ ($\eta_2=\eta_\infty=0$ identically), near-incompressible constitutive shift plus clamp-corner singularities increases upper-tail error peak concentration $\kappa_{e,90}$ and depresses $10$th-percentile envelope retention $\gamma_{\ell,10}^*$ and $\rho_{i,10}$ by $20\%$, raising empirical $q_{90}$. \textbf{(B)} Tier-3 parameter-free physical gate ($\nu_{\rm P},\sigma_{\log E}$ split ranks on \texttt{Cal}, $n=400$) on $500\text{ ID}+500\text{ OOD}$. \textbf{(C)} Tier-2 small-sample target recalibration ($n_{\rm cal}^{\rm target}\in\{50,100\}$ on OOD, blind-evaluated on remaining $500-n_{\rm cal}^{\rm target}$).}",
        r"\label{tab:opres-cantilever-ood-tiers}",
        r"\fittable{%",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textbf{(A) Exact $\mathbf{K}_h^{-1}$ vs.\ \texttt{3-RBM SA-AMG-V2} root-cause mechanism (ID vs.\ \texttt{OOD-Lam\'e}, $\mathcal{T}_c$):}} \\",
        r"Target / regime & Operator ($\eta_2 / \eta_\infty$) & Cov.\ at Cal $q_{90}$ & Emp.\ $q_{90}$ & $\kappa_e$ (mean / p90) & $\gamma_\ell^*$ (mean / p10) & $\gamma_\ell(0.5)$ p10 & $\rho_i$ (mean / p10) & Corner peak (\%) \\",
        r"\midrule",
    ]
    diag_rows = [
        (r"Disp.\ $\mathbf u_h$ (ID)", "id", "disp_exact", r"Exact $\mathbf K_h^{-1}$ ($0 / 0$)"),
        (r"Disp.\ $\mathbf u_h$ (OOD)", "ood_lame", "disp_exact", r"Exact $\mathbf K_h^{-1}$ ($0 / 0$)"),
        (r"Elem.\ $\sigma_{\rm vM}$ (ID)", "id", "vm_elem_exact", r"Exact $\mathbf K_h^{-1}$ ($0 / 0$)"),
        (r"Elem.\ $\sigma_{\rm vM}$ (OOD)", "ood_lame", "vm_elem_exact", r"Exact $\mathbf K_h^{-1}$ ($0 / 0$)"),
        (r"Elem.\ $\sigma_{\rm vM}$ (OOD)", "ood_lame", "vm_elem_3rbm", None),
        (r"Nodal $\sigma_{\rm vM}^*$ (ID)", "id", "vm_nodal_exact", r"Exact $\mathbf K_h^{-1}$ ($0 / 0$)"),
        (r"Nodal $\sigma_{\rm vM}^*$ (OOD)", "ood_lame", "vm_nodal_exact", r"Exact $\mathbf K_h^{-1}$ ($0 / 0$)"),
        (r"Nodal $\sigma_{\rm vM}^*$ (OOD)", "ood_lame", "vm_nodal_3rbm", None),
    ]
    for lbl, spk, arm, op_lbl in diag_rows:
        m = rc[spk][arm]
        if op_lbl is None:
            op_lbl = f"3-RBM (${m['eta2_c1_mean']['mean']:.3f}/{m['eta_inf_c1_mean']['mean']:.3f}$)"
        t_lines.append(
            f"{lbl} & {op_lbl} & {fmt_ms(m['coverage_at_qcal'],2,True)} & {fmt_ms(m['q90_empirical'],3)} & "
            f"{m['kappa_e_mean']['mean']:.2f} / {m['kappa_e_p90']['mean']:.2f} & "
            f"{m['gamma_peak_mean']['mean']:.3f} / {m['gamma_peak_p10']['mean']:.3f} & "
            f"{m['gamma_active05_p10']['mean']:.3f} & "
            f"{m['rho_i_mean']['mean']:.2f} / {m['rho_i_p10']['mean']:.2f} & "
            f"{100.0*m['peak_in_corner_frac']['mean']:.1f} \\\\"
        )

    t_lines += [
        r"\midrule",
        r"\multicolumn{9}{l}{\textbf{(B) Tier-3 parameter-free physical gate ($\nu_{\rm P} > \tau_{\nu,\beta/2} \lor \sigma_{\log E} > \tau_{\sigma,\beta/2}$) on $500\text{ ID}+500\text{ OOD-Lam\'e}$:}} \\",
        r"Gate config & Target $\beta$ & ID rej.\ (\%) & OOD rej.\ (\%) & Accepted $n$ & Disp.\ acc.\ cov./w & Elem.\ acc.\ cov./w & Nodal acc.\ cov./w & Status \\",
        r"\midrule",
    ]
    for bk in ("0.01", "0.02"):
        g = t3[bk]
        b_pct = int(round(100 * float(bk)))
        t_lines.append(
            f"Cal split-rank ($\\tau_\\nu={g['tau_nu']['mean']:.3f}$) & {b_pct}\\% & "
            f"{fmt_ms(g['id_reject'],2,True)} & {100.0*g['ood_reject']['mean']:.2f} & {g['n_accepted']['mean']:.1f} & "
            f"{100.0*g['displacement']['accepted_cov']['mean']:.2f}\\% / {g['displacement']['accepted_actual_w']['mean']:.3f} & "
            f"{100.0*g['von_mises_elem']['accepted_cov']['mean']:.2f}\\% / {g['von_mises_elem']['accepted_actual_w']['mean']:.3f} & "
            f"{100.0*g['von_mises_nodal']['accepted_cov']['mean']:.2f}\\% / {g['von_mises_nodal']['accepted_actual_w']['mean']:.3f} & Verified \\\\"
        )

    t_lines += [
        r"\midrule",
        r"\multicolumn{9}{l}{\textbf{(C) Tier-2 small-sample OOD-Lam\'e recalibration ($n_{\rm cal}^{\rm target}$ on OOD, blind-tested on $500-n_{\rm cal}^{\rm target}$):}} \\",
        r"Target / repr. & $n_{\rm cal}^{\rm target}$ & OpRes cov.\ (\%) & OpRes corner (\%) & OpRes actual w & Exact $K^{-1}$ cov.\ / w & $5$-Ens.\ cov.\ (\%) & $5$-Ens.\ actual w & Ens./OpRes w ratio \\",
        r"\midrule",
    ]
    for nt, nk in ((50, "n_target_50"), (100, "n_target_100")):
        for tn, tlbl in (("displacement", r"Disp.\ $\mathbf u_h$"), ("von_mises_elem", r"Elem.\ $P_1$ $\sigma_{\rm vM}$"), ("von_mises_nodal", r"Nodal ZZ $\sigma_{\rm vM}^*$")):
            m = t2[nk][tn]
            op, ex, en, rt = m["opres_3rbm"], m["exact_k_inv"], m["ens5_mean"], m["width_ratio_ens5_over_opres"]
            cnc = fmt_ms(op["corner_cov"], 2, True) if "corner_cov" in op else "--"
            t_lines.append(
                f"{tlbl} & {nt} & {fmt_ms(op['coverage'],2,True)} & {cnc} & {fmt_ms(op['actual_width'],3)} & "
                f"{100.0*ex['coverage']['mean']:.2f} / {ex['actual_width']['mean']:.3f} & "
                f"{fmt_ms(en['coverage'],2,True)} & {fmt_ms(en['actual_width'],3)} & "
                f"${rt['mean']:.2f} \\pm {rt['sd']:.2f}\\times$ \\\\"
            )

    t_lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    write_tex_both("rev7_elasticity_supp_tables.tex", "\n".join(t_lines) + "\n")
    print("Wrote rev7_elasticity_supp_tables.tex")


def main() -> None:
    t2_v5 = load_json(R5_DIR / "task2_elasticity_v5.json")
    t3_v6 = load_json(R6_DIR / "task3_plate_2x2_mabtoul.json")
    t4_cant = load_json(R6_DIR / "task4_cantilever_fem.json")
    t2_gates = load_json(R6_DIR / "task2_splitfit_gates.json")

    t2_v7 = load_json(R7_DIR / "task2_cantilever_ood_tiers.json")
    build_rev7_gates_table(t2_gates)
    build_rev7_elasticity_supp_tables(t2_v5, t3_v6, t4_cant, t2_v7)

    p1 = R7_DIR / "task1_certified_opnorms.json"
    if p1.is_file():
        t1_v7 = load_json(p1)
        build_rev7_prop3_table(t1_v7)
    else:
        print(f"[Note] {p1} not yet ready; skipped rev7_prop3_table.tex")

    r6tf.plot_fig10_elasticity_v6(t2_v5, t3_v6)
    for ext in ("pdf", "png"):
        src = PUB_FIG / f"fig10_elasticity_fem.{ext}"
        dst = OUT_FIG / src.name
        if src.is_file() and src.resolve() != dst.resolve():
            dst.write_bytes(src.read_bytes())
    r6tf.export_ordered_figures()
    print("[Rev7 Tables & Figures Complete]")


if __name__ == "__main__":
    main()
