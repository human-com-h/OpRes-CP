"""Revision v12 Publication Figures Builder (CMAME Two-Column Vector Style).

Rebuilds Figures 1-3 cleanly into results/phase3_revision_v12/figures/ and paper_cmame/figures/:
  - fig1_framework_pipeline.{pdf,png}: Dual-swimlane (Offline Calibration vs. Online Inference)
      pipeline with full formulas, pure-white pill connector, complete lifting list, and
      subordinate dashed optional extensions (removing obsolete l_pix >= 2 label).
  - fig2_mechanism_slices.{pdf,png}: Full-width 4-panel empirical mechanism strip built strictly
      from real seed-42 Darcy 64^2 slice data (mechanism_strip_s42.npz), featuring a clean
      zoomed inset (+/- 0.0025) inside panel (b) to resolve signed Z_h vs. e_h.
  - fig3_physics_scale.{pdf,png}: Two-row spectral-to-pareto summary (top: 3 spatial spectra;
      bottom: matched-90% width ratio vs. warm T4 P50 latency), removing the redundant pipeline row.
"""

from pathlib import Path
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import FormatStrFormatter
import numpy as np
from scipy.fft import dstn, rfft, rfft2, fftfreq

from phase3_summarize import DROPOUT, ENSEMBLE, PHASE2_OP, SEEDS, phase2_metrics, result_root, stat


# ---------------------------------------------------------------------------
# Unified CMAME Color Palette & Output Directories
# ---------------------------------------------------------------------------

NAVY = "#1B365D"          # Core / True error / Offline dark stroke
TEAL = "#00796B"          # Signed inverse / RMS envelope / Online dark stroke
TEAL_LIGHT = "#D5EFEA"    # Soft teal band / highlight
ONLINE_TINT = "#EDF7F4"   # Online lane background
OFFLINE_TINT = "#EEF5FB"  # Offline lane background
BAND_FILL = "#CFE5F5"     # Conformal band fill in Panel (d)
ORANGE = "#D95F02"        # Raw residual / Point-correction failure / Unsigned
VIOLET = "#6A51A3"        # MC-Dropout
SLATE = "#64748B"         # Optional dashed modules / Secondary neutral curve
SLATE_TINT = "#F8FAFC"    # Optional box fill
AMBER = "#9A5B13"         # Cross-lane quantile reuse connector
TEXT_DARK = "#142334"
TEXT_MUTED = "#475569"
GRID_COL = "#DCE4EA"

V12_FIG_DIR = Path("results/phase3_revision_v12/figures")
CMAME_FIG_DIR = Path("paper_cmame/figures")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 9.0,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.0,
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "axes.edgecolor": "#7E8C98",
    "axes.linewidth": 0.85,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": TEXT_DARK,
    "axes.labelcolor": TEXT_DARK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
})


def _save_fig(fig, basename: str) -> None:
    for d in (V12_FIG_DIR, CMAME_FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)
    pdf_path = V12_FIG_DIR / f"{basename}.pdf"
    png_path = V12_FIG_DIR / f"{basename}.png"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.10, facecolor="white")
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.10, dpi=300, facecolor="white")
    shutil.copy2(pdf_path, CMAME_FIG_DIR / f"{basename}.pdf")
    shutil.copy2(png_path, CMAME_FIG_DIR / f"{basename}.png")
    plt.close(fig)
    print(f"Saved {basename}.{{pdf,png}} -> {V12_FIG_DIR} & {CMAME_FIG_DIR}", flush=True)


# ---------------------------------------------------------------------------
# Figure 1: Dual-Swimlane Framework Pipeline
# ---------------------------------------------------------------------------

def build_fig1_framework_pipeline() -> None:
    fig, ax = plt.subplots(figsize=(14.4, 7.25), dpi=300)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 54.5)
    ax.axis("off")

    # Main Title & Subtitle
    ax.text(50.0, 52.3, "OpRes-CP: Signed Residual Lifting for Simultaneous Conformal Bands",
            ha="center", va="center", fontsize=14.8, fontweight="bold", color=NAVY)
    ax.text(50.0, 49.7, "Separate label-dependent offline calibration from label-free test-time deployment",
            ha="center", va="center", fontsize=9.6, color=TEXT_MUTED)

    def add_round_panel(x0, y0, w, h, fc, ec, lw=1.2, ls="-", rsize=1.0, zorder=1):
        patch = FancyBboxPatch(
            (x0, y0), w, h,
            boxstyle=f"round,pad=0.0,rounding_size={rsize}",
            facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
        )
        ax.add_patch(patch)
        return patch

    def add_step_box(xc, yc, w, h, title_str, body_lines, ec, fc="white",
                     lw=1.35, title_color=NAVY, title_fs=8.5, body_fs=7.3, line_gap=2.05):
        add_round_panel(xc - w / 2.0, yc - h / 2.0, w, h, fc=fc, ec=ec, lw=lw, rsize=0.65, zorder=3)
        n_lines = len(body_lines)
        # Position title cleanly in upper third, body lines centered in lower portion
        top_pad = h * 0.27 if n_lines <= 2 else h * 0.30
        ax.text(xc, yc + top_pad, title_str, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=title_color, zorder=4)
        start_y = yc + top_pad - line_gap * 1.15
        for idx, line in enumerate(body_lines):
            ly = start_y - idx * line_gap
            fs_use = body_fs - 0.55 if idx >= 2 or line.startswith("(") or "DST-II" in line or "L-shape" in line or "augm." in line else body_fs
            col_use = TEXT_MUTED if (line.startswith("(") or "DST-II" in line or "L-shape" in line or "same linear" in line or "Val-locked" in line or "point forecast" in line or "finite-sample" in line) else TEXT_DARK
            ax.text(xc, ly, line, ha="center", va="center", fontsize=fs_use, color=col_use, zorder=4)

    def add_arrow(x0, y0, x1, y1, color, lw=1.5, mscale=11):
        arr = FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=mscale,
                              lw=lw, color=color, shrinkA=0.0, shrinkB=0.0, zorder=5)
        ax.add_patch(arr)

    # ---- SWIMLANE 1: OFFLINE CALIBRATION (y = 32.8 .. 47.2) ----
    add_round_panel(1.2, 32.8, 97.6, 14.4, fc=OFFLINE_TINT, ec=NAVY, lw=1.15, rsize=1.1, zorder=1)
    ax.text(2.6, 45.2, r"OFFLINE CALIBRATION   |   labeled calibration set $\mathcal{D}_{\rm cal}$",
            ha="left", va="center", fontsize=10.0, fontweight="bold", color=NAVY, zorder=4)

    yc_top = 38.6
    bh_top = 9.8
    # Exact contiguous coordinates [x0, w] leaving clean 1.35 arrow gaps
    top_specs = [
        (7.0, 9.6, "Calibration data",
         [r"$(A_i,\, U_i)$", r"($i = 1, \dots, n$)"]),
        (18.3, 10.4, "Frozen surrogate",
         [r"$\widehat{U}_i = \widehat{U}(A_i)$", "(weights untouched)"]),
        (30.6, 11.4, "Discrete residual",
         [r"$R_i = \mathcal{N}_h(\widehat{U}_i; A_i)$", "(PDE / FEM defect)"]),
        (46.0, 16.6, "Boundary-consistent signed lift",
         [r"$Z_i = B_h R_i$", "DST-II | Adv-Diff | Strang", "L-shape AMG | 3-RBM SA-AMG"]),
        (65.1, 18.8, "RMS envelope & mix",
         [r"$\tilde{\sigma}_h = \sqrt{G_{\ell,h}(Z_h^2)+\rho_{\rm rel}^2\mathrm{RMS}_w^2+\epsilon_{\rm abs}^2}$",
          r"$\sigma_h = \sqrt{(1-\lambda)\mathrm{RMS}_w^2 + \lambda\tilde{\sigma}_h^2}$"]),
        (80.9, 10.0, "Max-score",
         [r"$S_i = \max_{x\in I_h}\frac{|U_i - \widehat{U}_i|}{\sigma_i}$"]),
        (92.4, 10.0, "Calibrated quantile",
         [r"$\widehat{q}_{1-\alpha} = S_{(k)}$", r"$k = \lceil (n{+}1)(1{-}\alpha)\rceil$", r"(augm. $S_{n+1}=+\infty$)"]),
    ]
    for idx, (xc, w, ttl, blines) in enumerate(top_specs):
        bfs_use = 6.75 if ttl == "RMS envelope & mix" else 7.3
        add_step_box(xc, yc_top, w, bh_top, ttl, blines, ec=NAVY, title_color=NAVY, body_fs=bfs_use, line_gap=2.05)
        if idx < len(top_specs) - 1:
            xc_next, w_next = top_specs[idx + 1][0], top_specs[idx + 1][1]
            add_arrow(xc + w / 2.0 + 0.12, yc_top, xc_next - w_next / 2.0 - 0.12, yc_top, color=NAVY)

    # ---- SWIMLANE 2: ONLINE INFERENCE (y = 13.8 .. 28.0) ----
    add_round_panel(1.2, 13.8, 97.6, 14.2, fc=ONLINE_TINT, ec=TEAL, lw=1.15, rsize=1.1, zorder=1)
    ax.text(2.6, 26.1, "ONLINE INFERENCE   |   test labels are not used",
            ha="left", va="center", fontsize=10.0, fontweight="bold", color=TEAL, zorder=4)

    yc_bot = 20.6
    bh_bot = 8.4
    bot_specs = [
        (7.7, 10.8, "Test input",
         [r"$A_{\rm test}$", r"(grid or mesh $I_{h'}$)"]),
        (20.9, 11.8, "Frozen surrogate",
         [r"$\widehat{U}_{\rm test} = \widehat{U}(A_{\rm test})$", "(single forward pass)"]),
        (35.3, 13.0, "Discrete residual",
         [r"$R_{\rm test} = \mathcal{N}_{h'}(\widehat{U}_{\rm test}; A_{\rm test})$", "(zero-label residual)"]),
        (52.4, 17.2, "Boundary-consistent signed lift",
         [r"$Z_{\rm test} = B_{h'} R_{\rm test}$", "(same linear op / cycle rule)"]),
        (71.2, 16.4, "RMS envelope & mix",
         [r"$\sigma_{\rm test} = \mathrm{EnvMix}(Z_{\rm test})$", r"(Val-locked $\ell,\rho_{\rm rel},\lambda$)"]),
        (90.0, 15.2, "Simultaneous band",
         [r"$\widehat{U}_{\rm test}(x) \pm \widehat{q}_{1-\alpha}\,\sigma_{\rm test}(x)$", r"($\forall x\in I_{h'}$, marginal $1-\alpha$)"]),
    ]
    for idx, (xc, w, ttl, blines) in enumerate(bot_specs):
        add_step_box(xc, yc_bot, w, bh_bot, ttl, blines, ec=TEAL, title_color=TEAL, line_gap=2.15)
        if idx < len(bot_specs) - 1:
            xc_next, w_next = bot_specs[idx + 1][0], bot_specs[idx + 1][1]
            add_arrow(xc + w / 2.0 + 0.15, yc_bot, xc_next - w_next / 2.0 - 0.15, yc_bot, color=TEAL)

    ax.text(50.0, 15.05,
            "Same frozen surrogate, conservative residual, signed inverse lift, and scale rule connect calibration to blind deployment",
            ha="center", va="center", fontsize=8.4, style="italic", color=TEXT_MUTED, zorder=4)

    # ---- Cross-lane Amber Connector: reuse \hat{q}_{1-\alpha} ----
    x_src, y_src = 92.4, yc_top - bh_top / 2.0 - 0.10
    x_dst, y_dst = 92.0, yc_bot + bh_bot / 2.0 + 0.25
    q_arrow = FancyArrowPatch(
        (x_src, y_src), (x_dst, y_dst),
        connectionstyle="arc3,rad=-0.12",
        arrowstyle="-|>", mutation_scale=13, lw=2.0, color=AMBER, zorder=6,
    )
    ax.add_patch(q_arrow)
    # Place pure-white pill label cleanly beside the curved shaft in the inter-lane corridor
    ax.text(85.2, 30.35, r"reuse $\widehat{q}_{1-\alpha}$",
            ha="center", va="center", fontsize=8.8, fontweight="bold", color=AMBER, zorder=7,
            bbox=dict(boxstyle="round,pad=0.30", facecolor="white", edgecolor=AMBER, linewidth=0.95))

    # ---- OPTIONAL ENGINEERING EXTENSIONS (y = 1.0 .. 11.4) ----
    ax.text(1.4, 11.2, "OPTIONAL ENGINEERING EXTENSIONS  (visually subordinate; modular add-ons to the core pipeline)",
            ha="left", va="center", fontsize=9.0, fontweight="bold", color=SLATE)

    # Box A
    add_round_panel(1.2, 1.2, 44.0, 8.6, fc=SLATE_TINT, ec=SLATE, lw=1.05, ls="--", rsize=0.85, zorder=2)
    ax.text(23.2, 7.35, "A. Orthogonal point-corrector stacking",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color=NAVY)
    ax.text(23.2, 4.10,
            r"Use $\widehat{U}_{\rm corr} = \widehat{U} - Z_h$ only when $\delta_{\rm inv} < 1$; then recalibrate OpRes-CP",
            ha="center", va="center", fontsize=8.1, color=TEXT_MUTED)

    # Box B
    add_round_panel(46.8, 1.2, 52.0, 8.6, fc=SLATE_TINT, ec=SLATE, lw=1.05, ls="--", rsize=0.85, zorder=2)
    ax.text(72.8, 7.35, "B. Shift-aware, cross-grid & certification extensions",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color=NAVY)
    ax.text(72.8, 4.10,
            "Compact p-D WCP  |  Two-regime kernel rule (Fixed-Phys / Fixed-Cell / Local-h)\n"
            r"Input + Phys gate  |  Optional Cor. 1 label-free certificate ($\widehat{\rho}_{\rm cert}$)",
            ha="center", va="center", fontsize=8.0, color=TEXT_MUTED, linespacing=1.45)

    _save_fig(fig, "fig1_framework_pipeline")


# ---------------------------------------------------------------------------
# Figure 2: Real Seed-42 Darcy 64^2 Mechanism Slices
# ---------------------------------------------------------------------------

def build_fig2_mechanism_slices() -> None:
    npz_path = Path("results/phase3_revision_v5/mechanism_strip_s42.npz")
    d = np.load(npz_path)
    x = d["x"].astype(np.float64)

    fig = plt.figure(figsize=(14.4, 3.85), dpi=300)
    gs = fig.add_gridspec(1, 4, wspace=0.44, top=0.82, bottom=0.17, left=0.055, right=0.985)
    fig.suptitle("Mechanistic Empirical Slices: Frozen Seed-42 Darcy 64² Solutions (Peak-Error Row)",
                 fontsize=12.4, fontweight="bold", color=NAVY, y=0.96)

    # (a) Raw residual mismatch (dual axis)
    ax = fig.add_subplot(gs[0, 0])
    e_abs = np.abs(d["id_e"].astype(np.float64))
    r_abs = np.abs(d["id_r"].astype(np.float64))
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.spines["left"].set_visible(False)
    l1, = ax.plot(x, e_abs, color=NAVY, lw=1.8, label=r"True $|e_h|$ (left)")
    l2, = ax_r.plot(x, r_abs, color=ORANGE, lw=1.15, alpha=0.88, ls="-", label=r"Raw $|R_h|$ (right)")
    ax.set_ylim(-0.00038, 0.00265)
    ax_r.set_ylim(-0.42, 3.35)
    ax.set_xlabel(r"Spatial coordinate $x$ ($y$-slice)")
    ax.set_ylabel(r"$|e_h(x)|$", color=NAVY, labelpad=2)
    ax_r.set_ylabel(r"$|R_h(x)|$", color=ORANGE, labelpad=2)
    ax_r.tick_params(axis="y", colors=ORANGE, labelsize=7.5)
    ax.tick_params(axis="y", colors=NAVY, labelsize=7.5)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    ax.grid(True, color=GRID_COL, lw=0.55, alpha=0.8)
    ax.set_title("(a) Raw residual mismatch", loc="left", pad=8)
    ax.legend([l1, l2], [r"True $|e_h|$ (left)", r"Raw $|R_h|$ (right)"],
              frameon=False, loc="upper left", fontsize=7.2, handlelength=1.4)
    ax.text(0.50, 0.032, r"Sobolev $O(h^{-m})$ amplification", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=7.2, color=NAVY, style="italic",
            bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.92))

    # (b) Signed inverse lifting + zoomed inset (+/- 0.0025) inside clean arch cavity
    ax = fig.add_subplot(gs[0, 1])
    e_raw = d["id_e"].astype(np.float64)
    z_sig = d["id_z_signed"].astype(np.float64)
    z_uns = d["id_z_unsigned"].astype(np.float64)
    ax.plot(x, z_uns, color=ORANGE, lw=1.55, ls=":", label=r"Unsigned $B_h |R_h|$")
    ax.plot(x, e_raw, color=NAVY, lw=1.75, label=r"True $e_h$")
    ax.plot(x, z_sig, color=TEAL, lw=1.60, ls="--", label=r"Signed $Z_h = B_h R_h$")
    ax.axhline(0.0, color=SLATE, lw=0.6, alpha=0.5)
    ax.set_ylim(-0.008, 0.160)
    ax.set_xlabel(r"Spatial coordinate $x$")
    ax.set_ylabel("Lifted field amplitude", labelpad=2)
    ax.grid(True, color=GRID_COL, lw=0.55, alpha=0.8)
    ax.set_title("(b) Signed inverse lifting", loc="left", pad=8)
    ax.legend(frameon=False, loc="upper right", fontsize=7.0, handlelength=1.5)

    # Highlight zoomed region on main axis
    ax.axhspan(-0.0025, 0.0025, color=TEAL_LIGHT, alpha=0.45, zorder=0)
    # Place inset cleanly inside the empty arch beneath unsigned curve (strictly below orange dotted curve)
    axins = ax.inset_axes([0.23, 0.11, 0.56, 0.29])
    axins.plot(x, e_raw, color=NAVY, lw=1.55)
    axins.plot(x, z_sig, color=TEAL, lw=1.45, ls="--")
    axins.axhline(0.0, color=SLATE, lw=0.5, alpha=0.55)
    axins.set_xlim(0.0, 1.0)
    axins.set_ylim(-0.0025, 0.0025)
    axins.set_yticks([-0.002, 0.0, 0.002])
    axins.set_xticks([0.0, 0.5, 1.0])
    axins.tick_params(labelsize=6.2, pad=1.2)
    axins.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    axins.set_facecolor("white")
    for sp in ("top", "right", "bottom", "left"):
        axins.spines[sp].set_visible(True)
        axins.spines[sp].set_edgecolor(TEAL)
        axins.spines[sp].set_linewidth(0.75)
    axins.set_title(r"Zoom ($\pm 0.0025$): $e_h$ vs. $Z_h$", fontsize=6.5, fontweight="bold",
                    color=TEAL, pad=2.5, loc="left")

    # (c) RMS envelope trough filling
    ax = fig.add_subplot(gs[0, 2])
    z_abs = np.abs(z_sig)
    sig_h = d["id_sigma"].astype(np.float64)
    ax.fill_between(x, 0.0, sig_h, color=TEAL_LIGHT, alpha=0.55)
    ax.plot(x, e_abs, color=NAVY, lw=1.55, label=r"True $|e_h|$")
    ax.plot(x, z_abs, color=SLATE, lw=1.25, ls="-.", label=r"$|Z_h|$ (unsmoothed)")
    ax.plot(x, sig_h, color=TEAL, lw=2.0, label=r"RMS env. $\sigma_h$")
    mid_m = (x > 0.15) & (x < 0.85) & (e_abs > 0.15 * e_abs.max())
    if np.any(mid_m):
        cand = np.flatnonzero(mid_m)
        t_idx = cand[np.argmin(z_abs[cand])]
        ax.scatter([x[t_idx]], [z_abs[t_idx]], color=ORANGE, s=26, zorder=6)
        ax.annotate("zero-crossing trough",
                    xy=(x[t_idx], z_abs[t_idx]),
                    xytext=(0.14, 0.00018),
                    arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=1.0),
                    fontsize=7.0, color=ORANGE, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.85))
    ax.set_ylim(-0.00008, 0.00265)
    ax.set_xlabel(r"Spatial coordinate $x$")
    ax.set_ylabel("Scale / error magnitude", labelpad=2)
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.4f"))
    ax.grid(True, color=GRID_COL, lw=0.55, alpha=0.8)
    ax.set_title("(c) RMS envelope trough filling", loc="left", pad=8)
    ax.legend(frameon=False, loc="upper left", fontsize=7.0, handlelength=1.45)

    # (d) Band vs. point correction under structural OOD-B (d_h = 11.6 > 1)
    ax = fig.add_subplot(gs[0, 3])
    ut = d["ob_u_true"].astype(np.float64)
    uh = d["ob_u_hat"].astype(np.float64)
    uc = d["ob_u_corr"].astype(np.float64)
    bh = d["ob_band_half"].astype(np.float64)
    dh_val = float(d["ob_d_h"])
    ax.fill_between(x, uh - bh, uh + bh, color=BAND_FILL, alpha=0.72, label="OpRes-CP band")
    ax.plot(x, ut, color=NAVY, lw=1.75, label=r"True $U_h$")
    ax.plot(x, uh, color=SLATE, lw=1.25, ls="--", label=r"Frozen $\widehat{U}_h$")
    ax.plot(x, uc, color=ORANGE, lw=1.45, ls="-.", label=r"Pt. corr. $\widehat{U}_h{-}Z_h$")
    ax.set_ylim(-0.34, 0.49)
    ax.set_xlabel(r"Coordinate $x$ (Darcy OOD-B)")
    ax.set_ylabel(r"Solution $u(x)$", labelpad=2)
    ax.grid(True, color=GRID_COL, lw=0.55, alpha=0.8)
    ax.set_title(rf"(d) Band vs. pt. corr. ($d_h={dh_val:.1f}>1$)", loc="left", pad=8)
    ax.legend(frameon=False, loc="upper right", fontsize=6.7, handlelength=1.4, ncol=1)
    ax.text(0.03, 0.05, r"Avoid point update when $\delta_{\rm inv}\!>\!1$",
            transform=ax.transAxes, fontsize=7.1, color=ORANGE, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.85))

    _save_fig(fig, "fig2_mechanism_slices")


# ---------------------------------------------------------------------------
# Figure 3: Spatial Spectra & Width-Latency Pareto Advantage (No Top Pipeline)
# ---------------------------------------------------------------------------

def _compute_spectrum(arr: np.ndarray, pde: str) -> np.ndarray:
    if pde == "burgers":
        power = (np.abs(rfft(arr, axis=-1, norm="ortho")) ** 2).sum(0)
        power[1:-1] *= 2.0
    else:
        n = arr.shape[-1]
        if pde == "darcy":
            values = np.abs(dstn(arr, type=2, norm="ortho")) ** 2
            rad = np.hypot(np.arange(1, n + 1)[:, None], np.arange(1, n + 1)).astype(int)
        else:
            values = (np.abs(rfft2(arr, norm="ortho")) ** 2).sum(0)
            values[:, 1:-1] *= 2.0
            rad = np.hypot((fftfreq(n) * n)[:, None], np.arange(n // 2 + 1)).astype(int)
        power = np.bincount(rad.ravel(), weights=values.ravel())
    return power / max(float(power.sum()), 1e-30)


def _span(vals):
    _, avg, _, lo, hi = stat(vals)
    return avg, avg - lo, hi - avg


def build_fig3_physics_scale() -> None:
    pde_names = {"darcy": "Darcy", "burgers": "Burgers", "allen_cahn": "Allen–Cahn"}
    main_keys = {"darcy": "id_test_64", "burgers": "id_64", "allen_cahn": "id_64_20"}
    methods = (PHASE2_OP, ENSEMBLE, DROPOUT)
    method_labels = ("OpRes-CP", "Ensemble mean", "MC-Dropout")
    method_colors = (TEAL, ORANGE, VIOLET)

    accepted = {pde: {s: phase2_metrics(pde, s) for s in SEEDS} for pde in pde_names}
    with np.load(result_root("darcy", SEEDS[0]) / "example_id_test.npz") as z:
        ex_darcy = {k: z[k] for k in z.files}
    with np.load(Path("results/phase3_revision/examples/example_burgers_id.npz")) as z:
        ex_burg = {k: z[k] for k in z.files}
    with np.load(Path("results/phase3_revision/examples/example_allen_cahn_id.npz")) as z:
        ex_ac = {k: z[k] for k in z.files}
    id_examples = {"darcy": ex_darcy, "burgers": ex_burg, "allen_cahn": ex_ac}

    fig = plt.figure(figsize=(12.4, 6.95), dpi=300)
    spec = fig.add_gridspec(2, 3, height_ratios=(1.05, 1.25), hspace=0.38, wspace=0.25,
                            top=0.835, bottom=0.10, left=0.07, right=0.98)
    fig.suptitle("Physics as Scale with a Frozen Neural Operator: Spectral Recovery & Width–Latency Advantage",
                 fontsize=13.2, fontweight="bold", color=NAVY, x=0.07, ha="left", y=0.955)
    fig.text(0.07, 0.905,
             "Top: Seed-42 ID sample-0 spatial energy spectra (Darcy 64², Burgers 64, Allen–Cahn 64² T=1). "
             "Bottom: Five-seed ID matched-90% width ratio vs. warm T4 P50 latency (95% seed t-CIs).",
             fontsize=8.6, color=TEXT_MUTED, ha="left", va="center")

    spec_titles = {
        "darcy": "Darcy (ID 64², FNO)",
        "burgers": "Burgers (ID 64, FNO)",
        "allen_cahn": "Allen–Cahn (ID 64² T=1, FNO)",
    }
    for i, (pde, z) in enumerate(id_examples.items()):
        ax = fig.add_subplot(spec[0, i])
        curves = (z["residual"], z["prediction"] - z["truth"], z["lifted"])
        for arr, lbl, col, ls_u in zip(
            curves,
            (r"Raw defect $R_h$", r"True error $e_h$", r"Signed inverse $Z_h$"),
            (ORANGE, NAVY, TEAL),
            ("-", "-", "--"),
        ):
            y = _compute_spectrum(arr.astype(float), pde)
            k = np.arange(len(y))
            ax.semilogy(k[1:], np.maximum(y[1:], 1e-17), color=col, lw=1.65, ls=ls_u, label=lbl)
        ax.set_title(spec_titles[pde], loc="left", fontsize=10.2, color=NAVY, pad=6)
        ax.set_xlabel("Spatial wavenumber $k$")
        ax.set_ylim(1e-10, 1.6)
        ax.grid(True, axis="y", color=GRID_COL, lw=0.6, alpha=0.85)
        ax.set_axisbelow(True)
        if i == 0:
            ax.set_ylabel("Fraction of spectral energy")
            ax.legend(fontsize=8.2, loc="lower left", frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)

    # Bottom Pareto Scatter Plot
    ax = fig.add_subplot(spec[1, :])
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Warm T4 P50 end-to-end latency (ms, log scale)")
    ax.set_ylabel("Matched 90% width / 5-member ensemble")
    ax.set_title("Whole-field simultaneous sharpness vs. test-time inference latency (five seeds)",
                 loc="left", fontsize=10.8, color=NAVY, pad=7)
    ax.grid(True, which="major", color=GRID_COL, lw=0.65, alpha=0.9)
    ax.set_axisbelow(True)
    ax.axhline(1.0, color=SLATE, linestyle=":", linewidth=1.1, zorder=1)
    ax.text(1.02, 1.07, "5-Ensemble width parity (1.0)", fontsize=8.0, color=SLATE, style="italic")

    offsets = {
        ("darcy", 0): (-10, 9),    ("darcy", 1): (8, -12),   ("darcy", 2): (8, 5),
        ("burgers", 0): (-12, -14), ("burgers", 1): (8, 6), ("burgers", 2): (8, -12),
        ("allen_cahn", 0): (8, 4), ("allen_cahn", 1): (8, -12), ("allen_cahn", 2): (-74, 6),
    }
    for pde, marker in zip(pde_names, ("o", "s", "D")):
        for i, (method, col) in enumerate(zip(methods, method_colors)):
            widths, times = [], []
            for seed in SEEDS:
                node = accepted[pde][seed]
                key = main_keys[pde]
                grp = node["results"][key]
                widths.append(grp[method]["0.1"]["matched_width"] / grp[ENSEMBLE]["0.1"]["matched_width"])
                if pde == "darcy" and i < 2:
                    item = node["phase2a_ensemble"]["ensemble_timing_export"]["64"]
                    times.append(item[("single_plus_opres", "ensemble_total")[i]]["p50_ms"])
                else:
                    times.append(node["latency"][key][("OpRes end-to-end", "ensemble", "mc_dropout")[i]]["p50_ms"])
            xv, xl, xu = _span(times)
            yv, yl, yu = _span(widths)
            ax.errorbar(
                xv, yv, xerr=[[xl], [xu]], yerr=[[yl], [yu]],
                fmt=marker, lw=1.35, ms=6.8, capsize=3.0, color=col,
                label=method_labels[i] if pde == "darcy" else None, zorder=4,
            )
            dx, dy = offsets[(pde, i)]
            ax.annotate(pde_names[pde], (xv, yv), xytext=(dx, dy),
                        textcoords="offset points", fontsize=8.5, fontweight="bold", color=col)

    ax.set_xlim(0.85, 2200.0)
    ax.set_ylim(0.042, 2.2)
    ax.legend(loc="lower left", ncol=3, fontsize=9.0, frameon=True,
              facecolor="white", edgecolor="#CBD5E1", framealpha=0.95)

    _save_fig(fig, "fig3_physics_scale")


def main() -> None:
    build_fig1_framework_pipeline()
    build_fig2_mechanism_slices()
    build_fig3_physics_scale()
    print("[Rev12 Figures Complete] All 3 dual-column figures generated cleanly.", flush=True)


if __name__ == "__main__":
    main()
