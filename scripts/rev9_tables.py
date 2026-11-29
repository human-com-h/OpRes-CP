#!/usr/bin/env python3
"""Generate Revision v9 pure-ASCII two-column table* files:
  1) rev9_prop3_table.tex:
       Panel (A) + Panel (B) from rev8_prop3_table + compact Panel (C) Label-Free Online
       Sharpness Certificate Corollary verification across 25 exact instances/group.
  2) rev9_wcp_unified.tex:
       - Upgraded tab:opres-delta-w (Support overlap %, delta_suf status, Thm 2 LB,
         label-free KS_{w_tilde} / SMD_{w_tilde}, Additive GBT d=1 comparison)
       - New tab:opres-unified-shift-regimes (Unified 7-Regime Shift Summary Table across
         Tier-2 Moderate self-scaling, Overlapping WCP, and Tier-3 Support-external/drift)
Writes to outputs/tables/.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

R7_DIR = ROOT / "results" / "phase3_revision_v7"
R8_DIR = ROOT / "results" / "phase3_revision_v8"
R9_DIR = ROOT / "results" / "phase3_revision_v9"
OUT_TBL = ROOT / "outputs" / "tables"

OUT_TBL.mkdir(parents=True, exist_ok=True)


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def fmt_ms(st: dict, dec: int = 3, pct: bool = False) -> str:
    m = st["mean"] * (100.0 if pct else 1.0)
    s = st["sd"] * (100.0 if pct else 1.0)
    return f"${m:.{dec}f} \\pm {s:.{dec}f}$"


def write_tex_both(name: str, text: str) -> None:
    assert all(ord(c) < 128 for c in text), f"Non-ASCII detected in {name}"
    (OUT_TBL / name).write_text(text, encoding="ascii")


def build_rev9_prop3_table(t1_v7: dict, t1_v8: dict, t1_v9: dict) -> None:
    p3 = t1_v7["prop3_summary"]
    cert = t1_v8["certified_opnorms_with_v4"]
    cj = cert["certified_joint_summary"]
    max_res = cert["global_max_chol_residual"]
    n_tot = cert["total_instances_all_13_groups"]
    m_base, m_exp = f"{max_res:.2e}".split("e")
    max_res_tex = f"{m_base}\\times 10^{{{int(m_exp)}}}"

    lfc = t1_v9["summary"]
    ms_vals = [v["p50_ms"] for v in t1_v9["online_compute_ms"].values()]
    ms_hi = max(ms_vals)

    rows_a = [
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
        r"% Auto-generated Revision v9 Appendix A Proposition 3 + Corollary 1 certified verification table (pure ASCII).",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.2pt}",
        r"{\renewcommand{\arraystretch}{0.92}",
        rf"\caption{{Five-seed verification of Proposition~\ref{{prop:order-bridge}} and Corollary~\ref{{cor:label-free-cert}} (mean $\pm$ SD). \textbf{{(A)}} Instance-level bound~\eqref{{eq:prop3-bridge}} ($100.0\%$ compliance). \textbf{{(B)}} Exact full-matrix ($m\in[2{{,}}266,4{{,}}096]$) $\ell_\infty$ row-sum and Cholesky--Weyl $L^2_w$/$A_h$ defects (max residual ${max_res_tex}<10^{{-11}}$, ${n_tot}$ instances) and strict joint contraction ($\%<1$). \textbf{{(C)}} Label-free online certificate $\widehat\rho_{{\rm cert}}(Z_h;\delta_\infty^{{(i)}})\le\rho_i$ ($100.0\%$ compliance across $375$ instances, P50 compute $\le {ms_hi:.3f}$ ms; full $15$-group table in \supptab{{tab:opres-cert-full}}). $^\dagger$Degenerate boundary $c\to 0^+$ where $\inf_{{c>0}}\|cT-I\|\ge 1$ attains $\|-I\|=1.000$.}}",
        r"\label{tab:opres-prop3-check}",
        r"\fittable{%",
        r"\begin{tabular}{lrrrrrrrr}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textbf{(A) Proposition~\ref{prop:order-bridge} instance-level bound $\rho_{\rm lb} \le \rho_i$ across all five PDE families ($100.0\%$ compliance throughout):}} \\",
        r"Benchmark / split & $[c_W, C_W]$ & $\eta_2(c^*)$ & $\eta_\infty(c^*)$ & $\kappa_e$ & $\gamma_\ell$ & $\rho_{\rm lb}$ & $\rho_i$ (meas.) & Frac $>0 / >1$ (\%) \\",
        r"\midrule",
    ]
    for rk, rlbl in rows_a:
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
        if deg_st["mean"] >= 0.9999 or st["mean"] >= 0.9999:
            return r"$1.000^\dagger$"
        return fmt_ms(st, dec)

    def _fmt_joint(m):
        spct = int(round(100.0 * m["strict_joint_frac"]["mean"]))
        if m["deg_joint"]["mean"] >= 0.9999 or m["delta_proj_joint_2_inf"]["mean"] >= 0.9999:
            return rf"$1.000^\dagger\;(c\to 0^+,\,{spct}\%)$"
        return rf"${m['delta_proj_joint_2_inf']['mean']:.3f}\;({m['c_opt_joint']['mean']:.2f},\,{spct}\%)$"

    lines += [
        r"\midrule",
        r"\multicolumn{9}{l}{\textbf{(B) Linear elliptic exact full-matrix $\ell_\infty$ row-sum and Cholesky--Weyl certified $L^2_w$ / $A_h$ defects ($25$ instances/group):}} \\",
        r"Domain / split & Operator $B_h$ & $\delta_{\rm inv}^{L^2_w}$ & $\delta_{\rm proj}^{L^2_w}$ & $\delta_{\rm inv}^{A_h}$ & $\delta_{\rm proj}^{A_h}$ & $\delta_{\rm inv}^{\infty\to\infty}$ & $\delta_{\rm proj}^{\infty\to\infty}$ & $\delta_{\rm proj}^{(2,\infty)}$ ($c^*$, $\%<1$) \\",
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
        ("elasticity_id", "mode3_v3", r"2D Elast.\ $\mathcal{T}_c$ ID", "3-RBM SA-AMG (V3)"),
        ("elasticity_id", "mode3_v4", r"2D Elast.\ $\mathcal{T}_c$ ID", r"\textbf{3-RBM SA-AMG (V4)}"),
        ("elasticity_ood", "mode2_v2", r"2D Elast.\ OOD-Lam\'e", "2-Mode SA-AMG (V2)"),
        ("elasticity_ood", "mode3_v2", r"2D Elast.\ OOD-Lam\'e", "3-RBM SA-AMG (V2)"),
        ("elasticity_ood", "mode3_v3", r"2D Elast.\ OOD-Lam\'e", "3-RBM SA-AMG (V3)"),
        ("elasticity_ood", "mode3_v4", r"2D Elast.\ OOD-Lam\'e", r"\textbf{3-RBM SA-AMG (V4)}"),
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
        r"\midrule",
        r"\multicolumn{9}{l}{\textbf{(C) Corollary~\ref{cor:label-free-cert} label-free online certificate $\widehat\rho_{\rm cert}(Z_h;\delta_\infty^{(i)})$ (exact per-instance $\delta_\infty^{(i)}$, $100.0\%$ comp., $\le 0.018$ ms; full $15$-group table in \supptab{tab:opres-cert-full}):}} \\",
        r"Domain / split & Operator $B_h$ & $\delta_\infty^{(i)}$ ($\%<1$) & $\widehat\rho_{\rm cert}$ (mean) & $\widehat\rho_{\rm cert}$ (p10) & $\rho_i$ (true) & Tight.\ (\%) & $\% > 1$ & Comp.\ (\%) \\",
        r"\midrule",
    ]
    # Compact representative 6 rows in Table A.1 Panel C; full 15 groups emitted to rev9_wcp_unified.tex (tab:opres-cert-full)
    c_rows_compact = [
        ("darcy_id_amg_v2", r"Darcy $64^2$ ID", "AMG-V2"),
        ("lshape_id_amg_v2", r"L-shape $64^2$ ID", "AMG-V2"),
        ("plate_id_v2", r"Plate $\mathcal{T}_c$ ID", "3-RBM (V2)"),
        ("plate_id_v4", r"Plate $\mathcal{T}_c$ ID", r"\textbf{3-RBM (V4)}"),
        ("plate_ood_v4", r"Plate OOD-Lam\'e", r"\textbf{3-RBM (V4)}"),
        ("cant_id_v4", r"Cant.\ $4:1$ $\mathcal{T}_c$ ID", r"\textbf{3-RBM (V4)}"),
    ]
    for gk, dlbl, onm in c_rows_compact:
        g = lfc[gk]
        dinf = g["delta_inf_mean"]["mean"]
        sfrac = int(round(100.0 * g["strict_inf_frac"]["mean"]))
        dstr = rf"$1.000^\dagger\;({sfrac}\%)$" if sfrac == 0 else rf"${dinf:.3f}\;({sfrac}\%)$"
        lines.append(
            f"{dlbl} & {onm} & {dstr} & {fmt_ms(g['rho_cert_mean'],3)} & {g['rho_cert_p10']['mean']:.3f} & "
            f"{fmt_ms(g['rho_true_f64_mean'],3)} & {100*g['tightness_ratio']['mean']:.1f} & "
            f"{100*g['frac_cert_gt_1']['mean']:.1f} & {100*g['compliance_f64']['mean']:.1f} \\\\"
        )

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"}",
        r"\end{table*}",
    ]
    write_tex_both("rev9_prop3_table.tex", "\n".join(lines) + "\n")
    print("Wrote rev9_prop3_table.tex")


def build_rev9_wcp_unified(t2_v9: dict, t1_v9: dict | None = None) -> None:
    d2 = t2_v9["summary"]
    ov = t2_v9["support_overlap_pct"]

    # --- 1. Upgraded Theorem 2 table (tab:opres-delta-w) ---
    lines = [
        r"% Auto-generated Revision v9 Supplementary Theorem 2 Operational Triage & Unified Shift Tables (pure ASCII).",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.5pt}",
        r"\caption{Quantitative and purely label-free verification of \mainthm{thm:shift} (five-seed mean $\pm$ SD). Compact summaries cut Darcy weight error $\widehat\delta_w = \frac12\widehat{\mathbb E}_P|\widetilde w - w^*|$ by $12$--$15\times$, while shallow \texttt{Additive GBT (d=1)} removes linear-logistic misspecification on truncated step-ratio shifts (halving $\widehat\delta_w$ on Burgers and Allen--Cahn overlap). Without any test labels or $w^*$, the out-of-sample weighted KS discrepancy $\mathrm{KS}_{\widetilde w}$ and $\mathrm{SMD}_{\widetilde w}$ flag both high-dimensional overfitting and linear misspecification.}",
        r"\label{tab:opres-delta-w}",
        r"\fittable{%",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Shift regime (Overlap / $\delta_{\rm suf}$) & Features / estimator (Protocol) & $\widehat\delta_w$ ($P$) & LB ($90-\widehat\delta_w$) & Label-free $\mathrm{KS}_{\widetilde w}$ & $\mathrm{SMD}_{\widetilde w}$ & ESS & Cov.\ (\%) & Fin.\ (\%) \\",
        r"\midrule",
    ]
    bench_meta = [
        ("darcy_ood_a", rf"Darcy contr.\ ({ov['darcy_ood_a']:.0f}\% ov., $\delta_{{\rm suf}}\approx 0$)", [
            ("Summary (p=5) LogReg", "Summary ($p=5$) LogReg (Transd.)", "transductive"),
            ("Summary (p=5) LogReg", "Summary ($p=5$) LogReg (Split-fit)", "split_fit"),
            ("Summary (p=5) Additive GBT (d=1)", r"\textbf{Summary ($p=5$) Add.\ GBT ($d=1$, Split)}", "split_fit"),
            ("Full-Grid (d=4096) LogReg", "Full-Grid ($d=4096$) LogReg (Transd.)", "transductive"),
            ("Full-Grid (d=4096) LogReg", "Full-Grid ($d=4096$) LogReg (Split-fit)", "split_fit"),
            ("Oracle 1D sigma LogReg", r"Oracle $1\text{D}\;\sigma$ LogReg (Split-fit)", "split_fit"),
        ]),
        ("burgers_visc_overlap", rf"Burgers visc.\ ({ov['burgers_visc_overlap']:.2f}\% ov., $\delta_{{\rm suf}}=0$)", [
            ("Summary (p=3) LogReg", "Summary ($p=3$) LogReg (Transd.)", "transductive"),
            ("Summary (p=3) LogReg", "Summary ($p=3$) LogReg (Split-fit)", "split_fit"),
            ("Summary (p=3) Additive GBT (d=1)", r"\textbf{Summary ($p=3$) Add.\ GBT ($d=1$, Split)}", "split_fit"),
            ("Full-Grid (d=65) LogReg", "Full-Grid ($d=65$) LogReg (Split-fit)", "split_fit"),
        ]),
        ("allen_cahn_react_overlap", rf"AC react.\ ({ov['allen_cahn_react_overlap']:.2f}\% ov., $\delta_{{\rm suf}}=0$)", [
            ("Summary (p=4) LogReg", "Summary ($p=4$) LogReg (Transd.)", "transductive"),
            ("Summary (p=4) LogReg", "Summary ($p=4$) LogReg (Split-fit)", "split_fit"),
            ("Summary (p=4) Additive GBT (d=1)", r"\textbf{Summary ($p=4$) Add.\ GBT ($d=1$, Split)}", "split_fit"),
            ("Full-Grid (d=4098) LogReg", "Full-Grid ($d=4098$) LogReg (Split-fit)", "split_fit"),
        ]),
    ]
    for bidx, (bk, blbl, rows) in enumerate(bench_meta):
        for ridx, (ak, albl, pk) in enumerate(rows):
            m = d2[bk][ak][pk]
            lb_str = "--" if pk == "transductive" else f"{100*m['thm2_lower_bound_no_suf']['mean']:.1f}\\%"
            lines.append(
                f"{blbl if ridx == 0 else ''} & {albl} & "
                f"{fmt_ms(m['delta_w_heldout_P'],4)} & {lb_str} & "
                f"{m['ks_w']['mean']:.3f} & {m['smd_w']['mean']:.3f} & "
                f"{fmt_ms(m['ess'],1)} & {100*m['coverage']['mean']:.2f} & {100*m['finite_rate']['mean']:.2f} \\\\"
            )
        if bidx < len(bench_meta) - 1:
            lines.append(r"\addlinespace[2.5pt]")

    lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
        "",
    ]

    # --- 2. Unified Shift Regime Summary Table (tab:opres-unified-shift-regimes) ---
    lines += [
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.6pt}",
        r"\caption{Unified shift-regime summary across all seven benchmark shifts (five formal seeds, $\alpha=0.10$), organized by deployment tier: Tier-2 moderate physics self-scaling, overlapping-support WCP / recalibration, and Tier-3 support-external / temporal-drift abstention or horizon recalibration.}",
        r"\label{tab:opres-unified-shift-regimes}",
        r"\fittable{%",
        r"\begin{tabular}{llllrrr}",
        r"\toprule",
        r"Tier / regime & Benchmark shift & Overlap / $\delta_{\rm suf}$ & Prescr.\ zero-retrain response & Unlocked cov. & Adapted cov. & Finite / acc.\ (\%) \\",
        r"\midrule",
        r"Tier-2: Self-scaling & Burgers viscosity & 29.64\% ($\delta_{\rm suf}=0$ on ov.) & Locked OpRes (or Sum.\ WCP) & 95.32\% & 93.41\% (GBT ov.) & 100.0\% / 100.0\% \\",
        r" & Perforated-plate OOD-Lam\'e & 0\% ($\nu_{\rm P},\sigma_{\log E}$ shift) & Locked \texttt{3-RBM Local-h + NL} & 96.48 / 99.12\% & -- (passes at $q_{\rm ID}$) & 100.0\% \\",
        r"\addlinespace[2pt]",
        r"Tier-2: Overlap WCP / recal. & Darcy contrast (OOD-A) & 100\% ($\delta_{\rm suf}\approx 0$) & Compact-sum.\ Split-Fit WCP & 88.48\% & 87.84\% (89.20\% Tr.) & 100.0\% \\",
        r" & Allen--Cahn reaction ($T=1$) & 33.33\% ($\delta_{\rm suf}=0$ on ov.) & Compact Add.\ GBT WCP (ov.) & 87.84\% & 93.40\% (97.28\% Tr.) & 46.7\% fin.\ (100\% ov.) \\",
        r" & Cantilever OOD-Lam\'e ($\sigma_{\rm vM}$) & 0\% ($\nu_{\rm P}\to 0.43$ corner sing.) & Tier-2 recal.\ ($n=50$) / Tier-3 gate & 72.16\% ($\mathbf u_h$: 94.96) & 89.24\% (recal.) & 100.0\% (Tier-3: 0.6\% ID rej.) \\",
        r"\addlinespace[2pt]",
        r"Tier-3: Abstention / drift & Darcy structure (OOD-B) & 0\% (piecewise $q_a$) & Split-fit gate + \texttt{AMG-V2} & 91.64\% ($\rho$: 0.489) & 88.93\% acc.\ (0.68\% ID rej.) & 100.0\% OOD rej. \\",
        r" & Burgers high-freq.\ (FNO) & 0\% ($k=9$--$16$, $\delta_{\rm suf}>0$) & Spectral gate ($\lambda(A)$ / $\lambda=0$) & 35.60\% ($\lambda=0$: 90.68) & 91.03\% acc.\ (91.0\%--93.7\% Val) & 100\% clean / AUROC 0.948 \\",
        r" & Allen--Cahn $T=2$ OOD & Horizon drift $P_{t_1}\neq P_{t_2}$ & Same-window Cal / T1 95\% heur. & 55.56\% & 73.96\% (ID T2: 90.60\%) & 100.0\% \\",
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    if t1_v9 is not None:
        lfc = t1_v9["summary"]
        ms_hi = max(v["p50_ms"] for v in t1_v9["online_compute_ms"].values())
        c_rows_all = [
            ("darcy_id_amg_v2", r"Darcy $64^2$ ID", "AMG-V2"),
            ("darcy_ood_b_amg_v2", r"Darcy $64^2$ OOD-B", "AMG-V2"),
            ("lshape_id_amg_v2", r"L-shape $64^2$ ID", "AMG-V2"),
            ("plate_id_v2", r"Plate $\mathcal{T}_c$ ID", "3-RBM (V2)"),
            ("plate_id_v3", r"Plate $\mathcal{T}_c$ ID", "3-RBM (V3)"),
            ("plate_id_v4", r"Plate $\mathcal{T}_c$ ID", r"\textbf{3-RBM (V4)}"),
            ("plate_ood_v2", r"Plate OOD-Lam\'e", "3-RBM (V2) [triv.]"),
            ("plate_ood_v3", r"Plate OOD-Lam\'e", "3-RBM (V3)"),
            ("plate_ood_v4", r"Plate OOD-Lam\'e", r"\textbf{3-RBM (V4)}"),
            ("cant_id_v2", r"Cant.\ $4:1$ $\mathcal{T}_c$ ID", "3-RBM (V2) [triv.]"),
            ("cant_id_v3", r"Cant.\ $4:1$ $\mathcal{T}_c$ ID", "3-RBM (V3)"),
            ("cant_id_v4", r"Cant.\ $4:1$ $\mathcal{T}_c$ ID", r"\textbf{3-RBM (V4)}"),
            ("cant_ood_v2", r"Cant.\ $4:1$ OOD", "3-RBM (V2) [triv.]"),
            ("cant_ood_v3", r"Cant.\ $4:1$ OOD", "3-RBM (V3) [triv.]"),
            ("cant_ood_v4", r"Cant.\ $4:1$ OOD", r"\textbf{3-RBM (V4)}"),
        ]
        lines += [
            "",
            r"\begin{table*}[t]",
            r"\centering",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{1.5pt}",
            rf"\caption{{Complete $15$-group five-seed verification of \maincor{{cor:label-free-cert}} ($\widehat\rho_{{\rm cert}}(Z_h;\delta_\infty^{{(i)}})\le\rho_i$, $25$ exact instances/group $=375$ total, float64 reference $\tau_{{\rm rel}}<10^{{-9}}$, $100.0\%$ compliance, P50 compute $\le {ms_hi:.3f}$ ms). Whenever $\delta_\infty^{{(i)}}\ge 1$ ($^\dagger$), \maineq{{eq:label-free-cert}} reduces to trivial $\min_x\tilde\sigma_h(x)\le 1$.}}",
            r"\label{tab:opres-cert-full}",
            r"\fittable{%",
            r"\begin{tabular}{llrrrrrrr}",
            r"\toprule",
            r"Domain / split & Operator $B_h$ & $\delta_\infty^{(i)}$ ($\%<1$) & $\widehat\rho_{\rm cert}$ (mean) & $\widehat\rho_{\rm cert}$ (p10) & $\rho_i$ (true) & Tight.\ (\%) & $\% > 1$ & Comp.\ (\%) \\",
            r"\midrule",
        ]
        for gk, dlbl, onm in c_rows_all:
            g = lfc[gk]
            dinf = g["delta_inf_mean"]["mean"]
            sfrac = int(round(100.0 * g["strict_inf_frac"]["mean"]))
            dstr = rf"$1.000^\dagger\;({sfrac}\%)$" if sfrac == 0 else rf"${dinf:.3f}\;({sfrac}\%)$"
            lines.append(
                f"{dlbl} & {onm} & {dstr} & {fmt_ms(g['rho_cert_mean'],3)} & {g['rho_cert_p10']['mean']:.3f} & "
                f"{fmt_ms(g['rho_true_f64_mean'],3)} & {100*g['tightness_ratio']['mean']:.1f} & "
                f"{100*g['frac_cert_gt_1']['mean']:.1f} & {100*g['compliance_f64']['mean']:.1f} \\\\"
            )
        lines += [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            r"\end{table*}",
        ]
    write_tex_both("rev9_wcp_unified.tex", "\n".join(lines) + "\n")
    print("Wrote rev9_wcp_unified.tex")


def main() -> None:
    t2_v9 = load_json(R9_DIR / "task2_wcp_diagnostics.json")
    t1_p = R9_DIR / "task1_label_free_cert.json"
    t1_v9 = load_json(t1_p) if t1_p.is_file() else None
    build_rev9_wcp_unified(t2_v9, t1_v9=t1_v9)
    if t1_v9 is not None:
        t1_v7 = load_json(R7_DIR / "task1_certified_opnorms.json")
        t1_v8 = load_json(R8_DIR / "task1_v2_v3_v4_bridge.json")
        build_rev9_prop3_table(t1_v7, t1_v8, t1_v9)
    else:
        print("Note: task1_label_free_cert.json not yet ready; skipped rev9_prop3_table.tex")


if __name__ == "__main__":
    main()
