# OpRes-CP: Physics-as-Scale vs. Ensembles-as-Scale

**Signed Residual Lifting for Simultaneous Conformal Bands**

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
| **2D Plate ($P_1$ FEM, Disp.)** | Perforated plate, 2-DOF `Vector SA-AMG-V2` | `88.96%` | `0.20599` | `0.98926` | **79.18% narrower** (`4.80x`) | `20.9%` (`12.6s` vs `60.4s`) |
| **2D Plate ($P_1$ FEM, vM Stress)** | Gâteaux stress proxy via `Vector SA-AMG-V2` | `89.52%` | `1.86267` | `8.44022` | **77.93% narrower** (`4.53x`) | *(shared surrogate)* |
| **4:1 Cantilever ($P_1$ FEM, Disp.)** | Bending-dominated beam, `3-RBM SA-AMG-V2` | `90.52%` | `4.37426` | `40.07220` | **89.08% narrower** (`9.16x`) | `20.9%` (`13.4s` vs `64.2s`) |
| **4:1 Cantilever ($P_1$ FEM, Elem. vM)** | Nonlinear stress diff. via `3-RBM SA-AMG-V2` | `90.40%` | `8.84456` | `75.03645` | **88.21% narrower** (`8.48x`) | *(shared surrogate)* |
| **4:1 Cantilever ($P_1$ FEM, Nodal $\text{vM}^*$)** | Nodal nonlinear stress diff. via `3-RBM SA-AMG-V2` | `89.64%` | `6.85210` | `65.77352` | **89.58% narrower** (`9.60x`) | *(shared surrogate)* |

- Warm single-case end-to-end T4 speedups: **1.1–4.2x** over 5-member ensembles and **7.8–29.0x** over $K=30$ MC-Dropout (GPU-resident Allen–Cahn $128^2$ reaches **3.64–4.03x** batched speedup on RTX 4060).
- On unstructured $P_1$ FEM elasticity ($\mathcal{T}_c \to \mathcal{T}_f$), `3-RBM SA-AMG` (`V2`–`V4`) achieves **100.0% empirical energy contraction** ($\|I - B_h \mathbf{K}_h\|_{\mathbf{K}_h} < 1$), bridges smoothly to exact $\mathbf{K}_h^{-1}$ (`0.1060`–`0.1074` on Plate; `4.3743`–`4.4245` on 4:1 Cantilever), avoids fine-mesh collapse of classical Babuška–Rheinboldt and Zienkiewicz–Zhu estimators, and orthogonally sharpens contractive Jha-style point correctors.
- **Label-Free Online Sharpness Certificate (Corollary 1):** Across 15 benchmark–operator groups (`375/375` exact instances), the online certificate achieves **100.0% bound compliance** with Chebyshev tolerance error `max_exact_tau_rel = 1.66e-10` in **`<0.02 ms`** online compute time.
- **Moderate-Overlap WCP Diagnostics:** Split-fit vs. transductive Additive GBT (`d=1`) likelihood weighting maintains `88.00%–93.41%` simultaneous coverage with `0.0%` infinite-band rate across Darcy OOD-A, Burgers viscosity overlap, and Allen–Cahn reaction overlap regimes.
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
├── scripts/                            # 72 scripts (70 core experiment/audit/plotting + 2 Tier 2/3 helpers)
│   ├── download_artifacts.py           # Tier 3 GitHub/Zenodo artifact downloader & SHA-256 verifier
│   └── reproduce_summary_artifacts.py  # Tier 2 zero-weight table & figure builder (27 .tex, 12 figs)
├── tests/quick_verify.py               # Tier 1 <30s CPU self-check (6 suites)
├── SHA256SUMS.txt                      # SHA-256 digest manifest (configs, summaries, release tars)
├── CITATION.cff                        # Citation metadata (CFF 1.2.0)
├── requirements.txt / environment.yml  # Exact dependency specifications
└── LICENSE                             # MIT License
```

| Manuscript Artifact | Script(s) | Output Location (in this repo) |
|---|---|---|
| **Figure 1** (`fig0_mechanism_pipeline`, Mechanism Pipeline) | `scripts/rev5_tables_figures.py` | `outputs/figures/fig0_mechanism_pipeline.pdf` |
| **Figures 2–6** (`fig1_physics_scale`–`fig5_frozen_ablations`) | `scripts/phase3_figures.py` | `outputs/figures/fig1_*.pdf`–`fig5_*.pdf` |
| **Figure 7** (`fig6_lshape_amg`) | `scripts/phase3_p2_lshape_amg.py` | `outputs/figures/fig6_lshape_amg.pdf` |
| **Figures 8–9** (`fig7_fidelity_bands`, `fig8_stress_and_amg`) | `scripts/rev2_tables_figures.py` + `scripts/rev4_tables_figures.py` | `outputs/figures/fig7_*.pdf`, `fig8_*.pdf` |
| **Figure 10** (`fig9_rev3_diagnostics`) | `scripts/rev3_tables_figures.py` | `outputs/figures/fig9_rev3_diagnostics.pdf` |
| **Figure 11** (`fig10_elasticity_fem`) | `scripts/rev6_tables_figures.py` / `scripts/rev7_tables_figures.py` | `outputs/figures/fig10_elasticity_fem.pdf` |
| **Positioning & Spec Tables** (`rev4_sec2_positioning`, `rev5_sa_amg_spec`) | `scripts/rev4_tables_figures.py`, `scripts/rev5_tables_figures.py` | `outputs/tables/rev4_sec2_positioning.tex`, `rev5_sa_amg_spec.tex` |
| **Main Benchmark & Cross-Arch Tables** | `scripts/phase3_tables.py` + `scripts/rev3_tables_figures.py` | `outputs/tables/phase3_main_tables.tex`, `phase3_promoted_tables.tex` |
| **Fidelity, Signed Recovery & Op-Approx Tables** | `scripts/rev2_tables_figures.py` -> `rev3` -> `rev4` | `outputs/tables/phase3_rev2_main_tables.tex`, `phase3_rev2_appendix_tables.tex` |
| **2D Plate & 4:1 Cantilever FEM Tables** | `scripts/rev6_tables_figures.py`, `scripts/rev7_tables_figures.py`, `scripts/rev8_tables.py` | `outputs/tables/rev6_elasticity_main.tex`, `rev6_cantilever_main.tex`, `rev8_v2_v3_v4_main.tex`, `rev8_v2_v3_v4_supp.tex` |
| **Proposition 3, Operator Norms & Certificate Tables** | `scripts/rev5..rev9` table scripts | `outputs/tables/rev5..rev9_prop3_table.tex` |
| **WCP Diagnostics, Unified Shift Regimes & Gates** | `scripts/rev7_tables_figures.py`, `scripts/rev9_tables.py` | `outputs/tables/rev7_gates_table.tex`, `rev9_wcp_unified.tex` |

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
  title  = {Physics-as-Scale vs. Ensembles-as-Scale: Signed Residual Lifting for Simultaneous Conformal Bands},
  author = {Hao, Zida and Li, Yubo},
  year   = {2026},
  url    = {https://github.com/human-com-h/OpRes-CP}
}
```
