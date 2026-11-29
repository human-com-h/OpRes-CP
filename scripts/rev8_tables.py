#!/usr/bin/env python3
"""Generate Revision v8 pure-ASCII two-column table* files:
  1) rev8_prop3_table.tex (Panel A + Panel B with 3-RBM SA-AMG V4 and strict <1% fraction)
  2) rev8_v2_v3_v4_main.tex (compact V2/V3/V4 vs Exact K^-1 bridge table for Sec. 5.8)
  3) rev8_v2_v3_v4_supp.tex (full 5-seed V2/V3/V4 vs Exact K^-1 bridge table for Supplementary)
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


def build_rev8_prop3_table(t1_v7: dict, t1_v8: dict) -> None:
    p3 = t1_v7["prop3_summary"]
    cert = t1_v8["certified_opnorms_with_v4"]
    cj = cert["certified_joint_summary"]
    max_res = cert["global_max_chol_residual"]
    n_tot = cert["total_instances_all_13_groups"]
    m_base, m_exp = f"{max_res:.2e}".split("e")
    max_res_tex = f"{m_base}\\times 10^{{{int(m_exp)}}}"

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
        r"% Auto-generated Revision v8 Appendix A Proposition 3 certified verification table (pure ASCII).",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.35pt}",
        rf"\caption{{Five-seed verification of Proposition~\ref{{prop:order-bridge}} (mean $\pm$ SD). \textbf{{(A)}} Instance-level bound~\eqref{{eq:prop3-bridge}} with exact $[c_W,C_W]$, non-trivial ($\rho_{{\rm lb}}>0$) / certified ($\rho_{{\rm lb}}>1$) fractions, and $100.0\%$ compliance ($\rho_{{\rm lb}}\le\rho_i$). \textbf{{(B)}} Exact full-matrix ($m\in[2{{,}}266,4{{,}}096]$) classical $\delta_{{\rm inv}}$ vs.\ projective $\delta_{{\rm proj}}$ across $L^2_w$ and energy $A_h$ (Cholesky--Weyl certified upper bounds; max residual ${max_res_tex}<10^{{-11}}$ across all ${n_tot}$ operator instances), exact $\ell_\infty$ row-sum norms, joint $\delta_{{\rm proj}}^{{(2,\infty)}}$, and strict joint contraction rate ($\%<1$, i.e.\ $1-\mathrm{{deg\_joint}}$ over $25$ instances/group). $^\dagger$Degenerate boundary $c\to 0^+$ where $\inf_{{c>0}}\|cT-I\|\ge 1$ attains $\|-I\|=1.000$.}}",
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
        ("elasticity_id", "mode3_v3", r"2D Elast.\ $\mathcal{T}_c$ ID", r"3-RBM SA-AMG (V3)"),
        ("elasticity_id", "mode3_v4", r"2D Elast.\ $\mathcal{T}_c$ ID", r"\textbf{3-RBM SA-AMG (V4)}"),
        ("elasticity_ood", "mode2_v2", r"2D Elast.\ OOD-Lam\'e", "2-Mode SA-AMG (V2)"),
        ("elasticity_ood", "mode3_v2", r"2D Elast.\ OOD-Lam\'e", "3-RBM SA-AMG (V2)"),
        ("elasticity_ood", "mode3_v3", r"2D Elast.\ OOD-Lam\'e", r"3-RBM SA-AMG (V3)"),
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
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    write_tex_both("rev8_prop3_table.tex", "\n".join(lines) + "\n")
    print("Wrote rev8_prop3_table.tex")


def build_rev8_v2_v3_v4_tables(t1_v8: dict) -> None:
    pl = t1_v8["plate"]["summary"]
    ct = t1_v8["cantilever"]["summary"]

    # --- 1. Compact Main-Text Bridge Table ---
    m_lines = [
        r"% Auto-generated Revision v8 compact V2/V3/V4 vs Exact K^-1 bridge table (pure ASCII).",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.6pt}",
        r"\caption{Five-seed \texttt{3-RBM SA-AMG} cycle ablation ($k\in\{2,3,4\}$ on the identical prebuilt hierarchy, zero setup increment) vs.\ exact $\mathbf{K}_h^{-1}$ across perforated-plate and $4:1$ cantilever meshes (\texttt{Local-$h$ + NL-Diff}). Energy contraction reports 5-seed mean / global absolute max across all $100$ evaluated operators ($100.0\%$ strictly $<1$).}",
        r"\label{tab:opres-v2-v3-v4-main}",
        r"\fittable{%",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Geometry & Operator & ID $\|I-BK\|_K$ & OOD $\|I-BK\|_K$ & ID $\mathbf u_h$ cov / act / m90 & ID $\sigma_{\rm vM}$ cov / act / m90 & OOD $\mathbf u_h$ cov / act & OOD $\sigma_{\rm vM}$ cov / act & $\mathcal{T}_c$ solve (tot.\ fix) ms \\",
        r"\midrule",
    ]
    for gname, gsum in (("Plate", pl), ("Cantilever 4:1", ct)):
        dec_d = 4 if gname == "Plate" else 3
        dec_v = 3
        tm_c = gsum["timings"]["coarse"]
        for idx, (opk, oplbl) in enumerate((
            ("v2", r"\textbf{3-RBM V2}"),
            ("v3", "3-RBM V3"),
            ("v4", "3-RBM V4"),
            ("exact", r"Exact $\mathbf K_h^{-1}$"),
        )):
            if opk == "exact":
                en_id = r"$0.0000$ / $0.0000$"
                en_oo = r"$0.0000$ / $0.0000$"
                ms_col = f"{tm_c['exact_spsolve_cpu_ms']['mean']:.2f} (--)"
            else:
                e_id = gsum["energy_contraction"]["id"][opk]
                e_oo = gsum["energy_contraction"]["ood_lame"][opk]
                en_id = f"{e_id['energy_mean']['mean']:.4f} / {e_id['global_abs_max']:.4f}"
                en_oo = f"{e_oo['energy_mean']['mean']:.4f} / {e_oo['global_abs_max']:.4f}"
                ms_col = f"{tm_c[f'solve_{opk}_ms']['mean']:.2f} ({tm_c[f'fixed_mat_amortized_{opk}_ms']['mean']:.2f})"
            id_d = gsum["splits"]["id"]["displacement"][opk]
            id_v = gsum["splits"]["id"]["von_mises_elem"][opk]
            oo_d = gsum["splits"]["ood_lame"]["displacement"][opk]
            oo_v = gsum["splits"]["ood_lame"]["von_mises_elem"][opk]
            m_lines.append(
                f"{gname if idx == 0 else ''} & {oplbl} & {en_id} & {en_oo} & "
                f"{100*id_d['coverage']['mean']:.2f} / {id_d['actual_width']['mean']:.{dec_d}f} / {id_d['matched90_width']['mean']:.{dec_d}f} & "
                f"{100*id_v['coverage']['mean']:.2f} / {id_v['actual_width']['mean']:.{dec_v}f} / {id_v['matched90_width']['mean']:.{dec_v}f} & "
                f"{100*oo_d['coverage']['mean']:.2f} / {oo_d['actual_width']['mean']:.{dec_d}f} & "
                f"{100*oo_v['coverage']['mean']:.2f} / {oo_v['actual_width']['mean']:.{dec_v}f} & "
                f"{ms_col} \\\\"
            )
        if gname == "Plate":
            m_lines.append(r"\addlinespace[2pt]")

    m_lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    write_tex_both("rev8_v2_v3_v4_main.tex", "\n".join(m_lines) + "\n")
    print("Wrote rev8_v2_v3_v4_main.tex")

    # --- 2. Complete Supplementary Bridge Table (all splits, nodal vM*, timings) ---
    s_lines = [
        r"% Auto-generated Revision v8 Supplementary full V2/V3/V4 vs Exact K^-1 bridge table (pure ASCII).",
        r"\begin{table*}[t]",
        r"\centering",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{1.45pt}",
        r"\caption{Complete five-seed \texttt{3-RBM SA-AMG} cycle ablation ($k\in\{2,3,4\}$ on the identical hierarchy) vs.\ exact $\mathbf{K}_h^{-1}$ across perforated-plate and $4:1$ cantilever meshes (\texttt{Local-$h$ + NL-Diff}). Panel~(A): energy contraction ($\|I-B_h\mathbf{K}_h\|_{\mathbf{K}_h}$ 5-seed mean / seed-max mean / global absolute max over $100$ operators, $100\%$ $<1$) and P50 latency decomposition (ms). Panel~(B): deployed coverage (\%), actual width, and matched-$90\%$ width across $\mathbf{u}_h$, elementwise $P_1$ $\sigma_{\rm vM}$, and nodal $\sigma_{\rm vM}^*$ on ID ($\mathcal{T}_c$), Fine ($\mathcal{T}_f$), and OOD-Lam\'e.}",
        r"\label{tab:opres-v2-v3-v4-bridge}",
        r"\fittable{%",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"\multicolumn{9}{l}{\textbf{(A) Energy contraction (mean / seed-max mean / global abs max) and P50 solve / amortized-fix / varying-mat total latency (ms):}} \\",
        r"Geometry & Operator & ID $\mathcal{T}_c$ $\|I-BK\|_K$ & Fine $\mathcal{T}_f$ $\|I-BK\|_K$ & OOD-Lam\'e $\|I-BK\|_K$ & $\mathcal{T}_c$ solve ($\Delta$) & $\mathcal{T}_c$ fix / var & $\mathcal{T}_f$ solve ($\Delta$) & $\mathcal{T}_f$ fix / var \\",
        r"\midrule",
    ]
    for gname, gsum in (("Plate", pl), ("Cantilever 4:1", ct)):
        tc, tf = gsum["timings"]["coarse"], gsum["timings"]["fine"]
        for idx, (opk, oplbl) in enumerate((
            ("v2", r"\textbf{3-RBM V2}"),
            ("v3", "3-RBM V3"),
            ("v4", "3-RBM V4"),
            ("exact", r"Exact $\mathbf K_h^{-1}$"),
        )):
            if opk == "exact":
                s_lines.append(
                    f"{gname if idx == 0 else ''} & {oplbl} & $0.0000$ (exact) & $0.0000$ (exact) & $0.0000$ (exact) & "
                    f"{tc['exact_spsolve_cpu_ms']['mean']:.2f} (--) & -- & "
                    f"{tf['exact_spsolve_cpu_ms']['mean']:.2f} (--) & -- \\\\"
                )
            else:
                cols_e = []
                for spk in ("id", "fine_paired", "ood_lame"):
                    e = gsum["energy_contraction"][spk][opk]
                    cols_e.append(f"{e['energy_mean']['mean']:.4f} / {e['seed_max_mean']['mean']:.4f} / {e['global_abs_max']:.4f}")
                dc = "--" if opk == "v2" else f"+{tc[f'delta_{opk}_vs_v2_ms']['mean']:.2f}"
                df = "--" if opk == "v2" else f"+{tf[f'delta_{opk}_vs_v2_ms']['mean']:.2f}"
                s_lines.append(
                    f"{gname if idx == 0 else ''} & {oplbl} & {cols_e[0]} & {cols_e[1]} & {cols_e[2]} & "
                    f"{tc[f'solve_{opk}_ms']['mean']:.2f} ({dc}) & "
                    f"{tc[f'fixed_mat_amortized_{opk}_ms']['mean']:.2f} / {tc[f'varying_mat_total_{opk}_ms']['mean']:.2f} & "
                    f"{tf[f'solve_{opk}_ms']['mean']:.2f} ({df}) & "
                    f"{tf[f'fixed_mat_amortized_{opk}_ms']['mean']:.2f} / {tf[f'varying_mat_total_{opk}_ms']['mean']:.2f} \\\\"
                )
        if gname == "Plate":
            s_lines.append(r"\addlinespace[2pt]")

    s_lines += [
        r"\midrule",
        r"\multicolumn{9}{l}{\textbf{(B) Simultaneous coverage (\%), deployed actual width, and matched-$90\%$ width invariance across V2, V3, V4, and Exact $\mathbf K_h^{-1}$:}} \\",
        r"Geometry / split & Operator & \multicolumn{2}{c}{Disp.\ $\mathbf u_h$ (cov.\ / act.\ / m90)} & \multicolumn{2}{c}{Elem.\ $\sigma_{\rm vM}$ (cov.\ / act.\ / m90)} & \multicolumn{2}{c}{Nodal $\sigma_{\rm vM}^*$ (cov.\ / act.\ / m90)} & Parity \\",
        r"\midrule",
    ]
    for gname, gsum in (("Plate", pl), ("Cantilever", ct)):
        dec_d = 4 if gname == "Plate" else 3
        for spk, splbl in (("id", r"ID ($\mathcal{T}_c$)"), ("fine_paired", r"Fine ($\mathcal{T}_f$)"), ("ood_lame", r"OOD-Lam\'e")):
            for idx, (opk, oplbl) in enumerate((
                ("v2", r"\textbf{3-RBM V2}"),
                ("v3", "3-RBM V3"),
                ("v4", "3-RBM V4"),
                ("exact", r"Exact $\mathbf K_h^{-1}$"),
            )):
                dd = gsum["splits"][spk]["displacement"][opk]
                vv = gsum["splits"][spk]["von_mises_elem"][opk]
                nn = gsum["splits"][spk]["von_mises_nodal"][opk]
                par = "Ref." if opk == "exact" else f"{100*abs(vv['actual_width']['mean']-gsum['splits'][spk]['von_mises_elem']['exact']['actual_width']['mean'])/max(gsum['splits'][spk]['von_mises_elem']['exact']['actual_width']['mean'],1e-12):.2f}\\%"
                s_lines.append(
                    f"{gname + ' ' + splbl if idx == 0 else ''} & {oplbl} & "
                    f"\\multicolumn{{2}}{{c}}{{{100*dd['coverage']['mean']:.2f}\\% / {dd['actual_width']['mean']:.{dec_d}f} / {dd['matched90_width']['mean']:.{dec_d}f}}} & "
                    f"\\multicolumn{{2}}{{c}}{{{100*vv['coverage']['mean']:.2f}\\% / {vv['actual_width']['mean']:.3f} / {vv['matched90_width']['mean']:.3f}}} & "
                    f"\\multicolumn{{2}}{{c}}{{{100*nn['coverage']['mean']:.2f}\\% / {nn['actual_width']['mean']:.3f} / {nn['matched90_width']['mean']:.3f}}} & "
                    f"{par} \\\\"
                )
            if not (gname == "Cantilever" and spk == "ood_lame"):
                s_lines.append(r"\addlinespace[2pt]")

    s_lines += [
        r"\bottomrule",
        r"\end{tabular}%",
        r"}",
        r"\end{table*}",
    ]
    write_tex_both("rev8_v2_v3_v4_supp.tex", "\n".join(s_lines) + "\n")
    print("Wrote rev8_v2_v3_v4_supp.tex")


def main() -> None:
    t1_v7 = load_json(R7_DIR / "task1_certified_opnorms.json")
    t1_v8 = load_json(R8_DIR / "task1_v2_v3_v4_bridge.json")
    build_rev8_prop3_table(t1_v7, t1_v8)
    build_rev8_v2_v3_v4_tables(t1_v8)
    print("[Rev8 Tables Complete]")


if __name__ == "__main__":
    main()
