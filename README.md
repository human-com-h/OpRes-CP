# OpRes-CP: Signed PDE Residual Lifting for Simultaneous Conformal Uncertainty Quantification of Neural Operators

**Post-Hoc Physics-Guided Simultaneous Conformal Bands Around Frozen Neural Operators**

[![License: MIT](https://img.shields.io/badge/License-MIT-006B62.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch 2.2+](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C.svg)](https://pytorch.org/)
[![Seeds: 5 Locked](https://img.shields.io/badge/Seeds-42%2C137%2C314%2C271%2C811-2B5C8F.svg)](configs/phase3.json)

> **Authors:** [Zida Hao](https://orcid.org/0009-0006-7718-2000)<sup>*</sup>, [Yubo Li](https://orcid.org/0009-0005-8391-9155) — School of Software, Xinjiang University  
> **Repository:** <https://github.com/human-com-h/OpRes-CP>

![OpRes-CP Graphical Abstract](assets/graphical_abstract.png)

---

## Core Idea

Given a **single frozen neural operator** $\widehat{U}_h$ without retraining or modifying point predictions, OpRes-CP forms a **signed, boundary-consistent approximate inverse** of the linearized PDE operator acting on the discrete residual $R_h = \mathcal{L}_h(\widehat{U}_h) - f_h$, extracts a physical-radius root-mean-square envelope, and calibrates a split-conformal simultaneous $L^\infty$ band:

$$R_h \;\longrightarrow\; Z_h = B_h R_h \;\longrightarrow\; s_h(x) = \sqrt{\big(K_{\ell_{\rm phys}} * Z_h^2\big)(x) + \big(\rho_{\rm rel}\,\mathrm{RMS}(Z_h)\big)^2}, \quad \sigma_h(x) = \sqrt{(1-\lambda)\,\mathrm{RMS}(s_h)^2 + \lambda\,s_h(x)^2}$$

Because split conformal calibration fits $\widehat{q}_{1-\alpha}$ over $S_i = \max_{x \in I_h} |e_i(x)| / \sigma_i(x)$, conformal sharpness requires only **scale order-preservation** rather than operator contraction:

$$\text{Scale Order-Preservation } \big(\|I - B_h A_h\| \text{ may exceed } 1\big) \;\ll\; \text{Contractive Point Correction } \big(\delta_{\rm inv} = \|B_h A_h - I\| < 1\big)$$

---

## Headline Five-Seed Results ($\alpha = 0.10$, $90\%$ Nominal Simultaneous Coverage)

All metrics below are means across the five locked seeds `[42, 137, 314, 271, 811]` against a five-member independent ensemble (`mean center`) trained with identical architecture and schedule:

| Benchmark | PDE & Lift $B_h$ | OpRes-CP ID Cov. | OpRes-CP m90 Width | 5-Ens. m90 Width | Width Reduction / Narrowing | Train Cost (1 vs. 5) |
|---|---|---:|---:|---:|---:|---:|
| **2D Darcy ($64^2$)** | Heterogeneous diffusion, DST-II Liouville | `90.20%` | `0.01731` | `0.05391` | **67.54% narrower** (`3.11x`) | `21.4%` (`78.8s` vs `367.6s`) |
| **1D Burgers ($64$)** | Viscous transport, Causal Semi-Lagrangian | `90.00%` | `0.13934` | `0.26484` | **47.40% narrower** (`1.90x`) | `22.6%` (`33.7s` vs `149.4s`) |
| **2D Allen–Cahn ($64^2, T=1$)** | Reaction–diffusion, Strang Jacobian lift | `88.68%` | `0.01027` | `0.13651` | **92.48% narrower** (`13.29x`) | `20.7%` (`76.3s` vs `368.6s`) |
| **L-Shape Darcy ($64^2$)** | Re-entrant domain, $O(M)$ `AMG-PCG2` | `90.40%` | `0.01019` | `0.03254` | **68.61% narrower** (`3.19x`) | `20.2%` (`20.4s` vs `100.6s`) |
| **2D Plate ($P_1$ FEM, Disp.)** | Perforated plate, `3-RBM SA-AMG-V2` (`Local-h`) | `90.48%` | `0.1060` | `0.9893` | **89.28% narrower** (`9.33x` boot) | `20.9%` (`12.6s` vs `60.4s`) |
| **2D Plate ($P_1$ FEM, Elem. vM)** | `NL-Diff` stress via `3-RBM SA-AMG-V2` (`Local-h`) | `90.92%` | `1.1667` | `8.4402` | **86.18% narrower** (`7.24x` boot) | *(shared surrogate)* |
| **2D Plate ($P_1$ FEM, Nodal $\text{vM}^*$)** | Nodal ZZ `NL-Diff` via `3-RBM SA-AMG-V2` (`Local-h`) | `89.96%` | `0.7718` | `7.0086` | **88.99% narrower** (`9.08x` boot) | *(shared surrogate)* |
| **4:1 Cantilever ($P_1$ FEM, Disp.)** | Bending-dominated beam, `3-RBM SA-AMG-V2` (`Local-h`) | `90.52%` | `4.3743` | `40.0722` | **89.08% narrower** (`9.20x` boot) | `20.9%` (`13.4s` vs `64.2s`) |
| **4:1 Cantilever ($P_1$ FEM, Elem. vM)** | `NL-Diff` stress via `3-RBM SA-AMG-V2` (`Local-h`) | `90.40%` | `8.8446` | `75.0365` | **88.21% narrower** (`8.52x` boot) | *(shared surrogate)* |
| **4:1 Cantilever ($P_1$ FEM, Nodal $\text{vM}^*$)** | Nodal ZZ `NL-Diff` via `3-RBM SA-AMG-V2` (`Local-h`) | `89.64%` | `6.8521` | `65.7735` | **89.58% narrower** (`9.63x` boot) | *(shared surrogate)* |

- Warm single-case end-to-end T4 speedups: **1.1–4.2x** over 5-member ensembles and **7.8–29.0x** over $K=30$ MC-Dropout (GPU-resident Allen–Cahn $128^2$ reaches **3.64–4.03x** batched speedup on RTX 4060).
- On unstructured $P_1$ FEM elasticity ($\mathcal{T}_c \to \mathcal{T}_f$), `3-RBM SA-AMG` (`V2`–`V4`) achieves **100.0% empirical energy contraction** ($\|I - B_h \mathbf{K}_h\|_{\mathbf{K}_h} < 1$), bridges smoothly to exact $\mathbf{K}_h^{-1}$ (`0.1060`–`0.1074` on Plate; `4.3743`–`4.4245` on 4:1 Cantilever), avoids fine-mesh collapse of classical Babuška–Rheinboldt and Zienkiewicz–Zhu estimators, and orthogonally sharpens contractive Jha-style point correctors.
- **Five-Way Mechanism Ablation (`scripts/raw_env_ablation.py`):** Applying the identical RMS envelope and global–local mixture directly to raw $|R_h|$ (`|R|+env.`) leaves ID matched-90% bands `3.84x` wider on Darcy (`0.0664` vs. `0.0173`), `1.90x` wider on Burgers (`0.2654` vs. `0.1393`), and `6.66x` wider on Allen–Cahn (`0.0684` vs. `0.0103`), isolating signed inverse lifting as the dominant sharpness driver.
- **Two-Regime Cross-Grid Transfer (`scripts/audit_darcy32_fc_table5.py`):** Under the pre-deployment verifiable $\ell_{\rm phys}/h_{\rm train}$ criterion (Proposition 1), activating `Fixed-Cell` in coarse-underresolved Regime B (`Darcy 32^2 -> 128^2`) restores `90.40%` coverage (`+0.40 pp` drift, `0.02435` actual width, `1.430` width ratio, paired gain **`+7.72 [+6.00, +9.40] pp`** vs. ensemble mean), beating the mean-center ensemble on **6/7** paired grid-transfer tracks (7th track tied at `-0.24 [-1.28, +0.80] pp`).
- **Label-Free Online Sharpness Certificate (Proposition 2):** Across 15 benchmark–operator groups (`375/375` exact instances), the online certificate achieves **100.0% bound compliance** with Chebyshev tolerance error `max_exact_tau_rel = 1.66e-10` in **`<0.02 ms`** online compute time.
- **Moderate-Overlap WCP Diagnostics:** Structural sufficiency ($\delta_{\rm suf}=0$) holds across Darcy OOD-A (zero-mean $\log a$, contrast amplitude $\sigma \equiv \operatorname{std}(\log a)$), Burgers viscosity overlap, and Allen–Cahn reaction overlap; split-fit Additive GBT (`d=1`) and compact summaries maintain `87.84%–93.41%` simultaneous coverage with `0.0%` infinite-band rate.
- **Parameter-Overlap Stiffness Anomaly Gating:** On 4:1 Cantilever local stiffness anomalies indistinguishable in input space (`input_param_only` AUROC `0.5091`), the residual-lifted `phys_rms_z` gate detects out-of-manifold deviations with AUROC **`0.9903`** (`0.5x` softening) and **`0.8390`** (`2.0x` stiffening).

---

## Quickstart (Three-Tier Reproducibility)

### Environment Setup

```bash
conda env create -f environment.yml
conda activate opres-cp
# or with pip:
pip install -r requirements.txt
```

### Tier 1 — <30-Second CPU-Only Self-Check (Zero Weights Required)

Validates all 6 core integrity & mathematical suites without downloading checkpoints or using a GPU:
1. Locked `configs/*.json` & `configs/phase3.json` SHA-256 verification;
2. 2D unstructured $P_1$ FEM Patch Test + Gâteaux stress derivative + `Vector SA-AMG-V2` contraction (`--unit-only`);
3. `SPD-AMG-PCG2` positive homogeneity ($<10^{-13}$) & Chebyshev bound (Proposition 2);
4. Structured PDE operator smoke checks (Darcy DST-II, Burgers causal SL, Allen–Cahn Strang);
5. Core five-seed summary JSON/CSV headline consistency;
6. Extended summary integrity & Corollary 1 certificate (`375/375` = `100.0%`), `3-RBM SA-AMG` `V2`/`V3`/`V4` bridge, Additive GBT WCP diagnostics, and Cantilever stiffness-gate audit.

```bash
python -X utf8 tests/quick_verify.py
```

### Tier 2 — Zero-Retraining Table & Figure Reconstruction

Rebuilds all **27** publication booktabs `.tex` tables and **12** diagnostic figure assets (`fig0`, `fig7`–`fig10`, `graphical_abstract` in `.pdf`/`.png`) directly from committed five-seed summary JSONs into `outputs/tables/` and `outputs/figures/`:

```bash
python -X utf8 scripts/reproduce_summary_artifacts.py
```

### Tier 3 — Full Sealed Five-Seed Replay & From-Scratch Training

#### 3A. Download and SHA-256 Verify Frozen Release Assets

`scripts/download_artifacts.py` automatically retrieves `phase2d` & `lshape_elasticity` from Release `v1.0.0` and `cantilever` from Release `v1.1.0`, verifies every checksum against `SHA256SUMS.txt`, and extracts into `results/`:

```bash
# From GitHub Releases (human-com-h/OpRes-CP: v1.0.0 + v1.1.0)
python -X utf8 scripts/download_artifacts.py

# Download only the 4:1 Cantilever frozen weights (v1.1.0, ~28.6 MiB)
python -X utf8 scripts/download_artifacts.py --archives cantilever

# Or from Zenodo once a DOI record is minted:
python -X utf8 scripts/download_artifacts.py --source zenodo --zenodo-base-url https://zenodo.org/records/<RECORD_ID>/files
```

#### 3B. Replay & Audit Suite (Read-Only Against Frozen Weights)

```bash
python -X utf8 scripts/phase2d_summarize.py --require-complete
python -X utf8 scripts/phase2d_verify.py
python -X utf8 scripts/phase3_summarize.py
python -X utf8 scripts/phase3_revision.py
python -X utf8 scripts/phase3_revision_v2.py
python -X utf8 scripts/phase3_revision_v3.py
python -X utf8 scripts/phase3_revision_v4.py --tasks 1 2 3 tf
python -X utf8 scripts/phase3_figures.py
python -X utf8 scripts/phase3_tables.py
python -X utf8 scripts/rev5_task1_theory_bridge.py
python -X utf8 scripts/rev5_task2_elasticity_v5.py
python -X utf8 scripts/rev6_task1_prop3_joint.py
python -X utf8 scripts/rev6_task2_splitfit_gates.py
python -X utf8 scripts/rev6_task3_plate_2x2_mabtoul.py
python -X utf8 scripts/rev7_task1_certified_opnorms.py
python -X utf8 scripts/rev7_task2_cantilever_ood_tiers.py
python -X utf8 scripts/rev8_task1_v2_v3_v4_bridge.py
python -X utf8 scripts/rev9_task1_label_free_cert.py
python -X utf8 scripts/rev9_task2_wcp_diagnostics.py
python -X utf8 scripts/rev9_task3_cantilever_overlap_gate.py
python -X utf8 scripts/verify_final_checks.py
python -X utf8 scripts/verify_theory_certification.py
python -X utf8 scripts/verify_deployment_polish.py
python -X utf8 scripts/raw_env_ablation.py
python -X utf8 scripts/audit_darcy32_fc_table5.py
python -X utf8 scripts/rev12_rebuild_figures.py
```

#### 3C. From-Scratch Training & Full Benchmark Execution

| Benchmark | Command (Single Seed / Five Seeds) | Approximate Wall Time |
|---|---|---|
| **2D Plate $P_1$ FEM** (5 seeds + `VectorDeepONet` + `Vector SA-AMG-V2`) | `python -X utf8 scripts/rev4_task1_elasticity_fem.py --workers 6` | ~15 min (RTX 4060 / 6 CPU workers) |
| **4:1 Cantilever $P_1$ FEM** (5 seeds + `VectorDeepONet` + `3-RBM SA-AMG-V2`) | `python -X utf8 scripts/rev6_task4_cantilever_fem.py` | ~12 min (RTX 4060) |
| **L-shape 2D Darcy AMG** (5 seeds + `LShapeFNO`) | `python -X utf8 scripts/phase3_p2_lshape_amg.py` | ~12 min (1 GPU) |
| **2D Darcy $64^2$/$32^2$** (single seed `42`, data + FNO/U-Net/DeepONet/Ens) | `python -X utf8 scripts/darcy_phase2.py --seed 42` | ~8 min (T4/RTX 4060) |
| **1D Burgers $64$** (single seed `42`, data + FNO/U-Net/DeepONet/Ens) | `python -X utf8 scripts/burgers_phase2.py --seed 42` | ~4 min (T4/RTX 4060) |
| **2D Allen–Cahn $64^2$** (single seed `42`, data + StepFNO/StepUNet/Ens) | `python -X utf8 scripts/allen_cahn_phase2_formal.py --seed 42` | ~12 min (T4/RTX 4060) |

---

## Repository Map & Mapping to Manuscript Tables / Figures

```text
OpRes-CP/
├── assets/graphical_abstract.png       # Graphical Abstract
├── configs/*.json                      # 8 locked experimental & ablation specifications
├── results/                            # Committed five-seed summary JSON/CSV & frozen manifests
├── scripts/                            # 78 scripts (76 core experiment/audit/plotting + 2 Tier 2/3 helpers)
│   ├── download_artifacts.py           # Tier 3 GitHub/Zenodo artifact downloader & SHA-256 verifier
│   ├── reproduce_summary_artifacts.py  # Tier 2 zero-weight table & figure builder (27 .tex, 12 figs)
│   ├── verify_final_checks.py          # Zero-retraining margin, fine BR/ZZ, homogeneity & D.7/latency checks
│   ├── verify_theory_certification.py  # Two-regime cross-grid, Alg. S1 streaming scaling, B_trim & cost ledger
│   ├── verify_deployment_polish.py     # KW Thm. 4.2(a) DGKS Lanczos (M1–M5, Delta_fp), V2/V4/V_{k_min} bridge, eps_abs audit
│   ├── raw_env_ablation.py             # Five-way mechanism ablation isolating |R|+env. from signed B_h R_h lifting
│   ├── audit_darcy32_fc_table5.py      # Read-only five-seed paired bootstrap audit for Darcy 32^2->128^2 Fixed-Cell
│   └── rev12_rebuild_figures.py        # Publication Main Figures 1–3 (dual-swimlane, seed-42 Darcy slices, Pareto)
├── tests/quick_verify.py               # Tier 1 <30s CPU self-check (6 suites)
├── SHA256SUMS.txt                      # SHA-256 digest manifest (configs, summaries, release tars)
├── CITATION.cff                        # Citation metadata (CFF 1.2.0)
├── requirements.txt / environment.yml  # Exact dependency specifications
└── LICENSE                             # MIT License
```

#### Release Archive Manifest (`v1.0.0` + `v1.1.0`; reused unchanged by `v1.3.0` JoCS Submission Snapshot)

Frozen checkpoint bundles verified by `scripts/download_artifacts.py` and `SHA256SUMS.txt` (hosted on GitHub Releases `v1.0.0`/`v1.1.0` and referenced unchanged by `v1.3.0`, packaged alongside `release_manifest.json` and `RELEASE_NOTES_v1.3.0.md`):

| Archive | Release Tag | Size | Files | SHA-256 |
|---|---|---:|---:|---|
| `opres_cp_phase2d_frozen_weights.tar.gz` | `v1.0.0` | `1,712,601,719 B` | `785` | `6d3bd858060a70359784edce6a877a1228fff17cb6759412ded8f5201eb386ad` |
| `opres_cp_lshape_elasticity_weights.tar.gz` | `v1.0.0` | `249,929,352 B` | `51` | `7cca1069cbeea3d6535eb6c50b979058dad4cb4ca858b436981ffb8c53891cb8` |
| `opres_cp_cantilever_weights.tar.gz` | `v1.1.0` | `29,933,346 B` | `25` | `5f685495d3e0da662e18d3c514b7bc2fd52a020c564e6fe33be36757147419fb` |

| Manuscript Artifact | Script(s) | Output Location (in this repo / Tier 3 replay) |
|---|---|---|
| **Publication Main Figures 1–3** (`fig1_framework_pipeline`, `fig2_mechanism_slices`, `fig3_physics_scale`) | `scripts/rev12_rebuild_figures.py` | `outputs/figures/fig{1_framework_pipeline,2_mechanism_slices,3_physics_scale}.{pdf,png}` |
| **Figure 1 (legacy ref) & Figures 7–11** (`fig0`, `fig7`–`fig10`, `graphical_abstract`) | `scripts/rev2_tables_figures.py`–`rev7_tables_figures.py` | `outputs/figures/` (Tier 2) |
| **Legacy Figures 2–6** (`fig2_darcy_bands`–`fig5_frozen_ablations`) | `scripts/phase3_figures.py` | `paper/figures/fig2_*.pdf`–`fig5_*.pdf` (Tier 3 replay) |
| **Figure 7 (L-shape)** (`fig6_lshape_amg`) | `scripts/phase3_p2_lshape_amg.py` | `results/phase3_p2/figures/fig6_lshape_amg.pdf` (Tier 3 replay) |
| **Positioning & Spec Tables** (`rev4_sec2_positioning`, `rev5_sa_amg_spec`) | `scripts/rev4_tables_figures.py`, `scripts/rev5_tables_figures.py` | `outputs/tables/rev4_sec2_positioning.tex`, `rev5_sa_amg_spec.tex` |
| **Main Benchmark & Cross-Arch Tables** | `scripts/phase3_tables.py`, `rev3_tables_figures.py` | `outputs/tables/phase3_main_tables.tex`, `phase3_promoted_tables.tex` |
| **Fidelity, Signed Recovery & Op-Approx Tables** | `scripts/rev2_tables_figures.py`, `rev3_tables_figures.py`, `rev4_tables_figures.py` | `outputs/tables/phase3_rev2_main_tables.tex`, `phase3_rev2_appendix_tables.tex` |
| **2D Plate & 4:1 Cantilever FEM Tables** | `scripts/rev6_tables_figures.py`, `rev7_tables_figures.py`, `rev8_tables.py` | `outputs/tables/rev6_elasticity_main.tex`, `rev6_cantilever_main.tex`, `rev7_elasticity_supp_tables.tex`, `rev8_v2_v3_v4_main.tex`, `rev8_v2_v3_v4_supp.tex` |
| **Proposition 3, Operator Norms & Certificate Tables** | `scripts/rev5_tables_figures.py`–`rev9_tables.py` | `outputs/tables/rev5_prop3_table.tex`–`rev9_prop3_table.tex` |
| **WCP Diagnostics, Unified Shift Regimes & Gates** | `scripts/rev7_tables_figures.py`, `scripts/rev9_tables.py` | `outputs/tables/rev7_gates_table.tex`, `rev9_wcp_unified.tex` |
| **Cross-Grid Margins, Fine BR/ZZ, Floor & D.7 Audit** | `scripts/verify_final_checks.py` | `results/phase3_revision_v10/`, `outputs/tables/rev10_final_audit_tables.tex` |
| **Two-Regime Kernel, Alg. S1 Scaling, $B_{\rm trim}$ & Cost Ledger** | `scripts/verify_theory_certification.py` | `results/phase3_revision_v11/`, `outputs/tables/rev11_closure_tables.tex` |
| **KW Thm. 4.2(a) Lanczos M1–M5 ($\Delta_{\rm fp}$), 45/45 Overlap, V2/V4/$V_{k_{\min}}$ Bridge & $\epsilon_{\rm abs}$ Audit** | `scripts/verify_deployment_polish.py` | `results/phase3_revision_v12/`, `outputs/tables/rev12_final_polish_tables.tex` |
| **Five-Way Mechanism Ablation (`\|R\|+env.`) & Darcy $32^2\to 128^2$ `Fixed-Cell` Paired CI** | `scripts/raw_env_ablation.py`, `scripts/audit_darcy32_fc_table5.py` | `results/phase3_revision_v12/raw_env_ablation.json` (read-only Table 5A audit) |

---

## Hardware & Determinism Notes

- **Formal Seeds:** `[42, 137, 314, 271, 811]` (locked across all five-seed experiments).
- **Precision:** All surrogate backbones train and evaluate in `float32` with TensorFloat-32 disabled (`torch.backends.cuda.matmul.allow_tf32 = False`, `torch.backends.cudnn.allow_tf32 = False`); PDE discrete operators, AMG hierarchies, and FEM assembly run in `float64`.
- **Locked Phase 3 Ablation Config SHA-256 (`configs/phase3.json`):**
  ```text
  f241e0d197c57a348219d9756d7a7f01f794d63c7f431f926ba993bb3c37c363
  ```
- **Frozen Replay Parity:** Across all 110 parent method–split–level comparisons, frozen replay reproduces identical simultaneous coverage with maximum relative width discrepancy `8.45e-8`.

---

## Citation

```bibtex
@misc{hao2026oprescp,
  title  = {Signed PDE Residual Lifting for Simultaneous Conformal Uncertainty Quantification of Neural Operators},
  author = {Hao, Zida and Li, Yubo},
  year   = {2026},
  url    = {https://github.com/human-com-h/OpRes-CP}
}
```
