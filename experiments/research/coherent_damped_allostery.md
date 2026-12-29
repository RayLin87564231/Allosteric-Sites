# Coherent Damped Allostery: Zero-Parameter Viscoelastic Harmonic & Watertight Pocket Framework

> **Status:** `ACTIVE_PROPOSAL`  
> **Target Stage:** Stages 2–4 | **Hypotheses:** `H1`–`H7` (Post-`NR-009`/`NR-010` Pivot: Smooth `FF-1b` Elastic Backbone + Exact 1–3 Angle Stiffness + `R2-B` Envelope + Watertight Delaunay Dual-Graph Pockets + Solvent-Damped Viscoelastic Green's Function `Gw_rSASA` vs. Matched `ClDiff` & Multiplet-Invariant `HingeLog × ClStat`) | **Active Submission:** [submissions/coherent_damped_allostery/](../../submissions/coherent_damped_allostery/README.md)  
> **Linked Reports:** [experiments/README.md](../README.md), [quantum_solution_roadmap.md](quantum_solution_roadmap.md), [negative_results.md](../negative_results.md) (`NR-009`, `NR-010`), [quantum.md](../benchmarks/quantum.md), [classical_physics.md](../benchmarks/classical_physics.md), [hybrid_methods.md](../benchmarks/hybrid_methods.md), [evaluation_protocol.md](../../docs/protocol/evaluation_protocol.md), [references.bib](../../docs/references.bib)

---

## 1. Scientific Motivation & Pivot Scope

Following the empirical falsifications logged in `NR-009` (infinite-time degenerate pinching saturation, per-simplex multiplicity drowning, missing 1–3 covalent bond-angle pin-joint modes, `R2` `[3.4, 6.2] Å` intra-backbone void collapse, and 3D translational Galerkin Shear-Locking) and `NR-010` (exploratory falsification of balanced-damped quantum scalar advantage, $\omega^{-4}$ fidelity-susceptibility collapse, $F^c/F^m$ null specificity, and multi-chain oligomer seeded decay), **Coherent Damped Allostery (`CDA`)** introduces a zero-parameter, strictly `SE(3)`- and residue-permutation-invariant (`<= 1e-12`) static-apo framework implemented in [submissions/coherent_damped_allostery/](../../submissions/coherent_damped_allostery/README.md).

### Core Design Principles (Zero-Heuristic & Honest-Science Contract)
1. **Zero Fitted Parameters or Ad-Hoc Cutoffs:** Every physical constant derives verbatim from fundamental physics ($T = 310\text{ K}$, $k_B T_{310} = 0.616\text{ kcal/mol}$, bulk water molecular volume $v_w = 30.116\text{ Å}^3$, covalent C–C bond length $1.54\text{ Å}$), published force fields (`mayo1990dreiding`, `Hinsen2000`, `miyazawa1996residue` `MIYS960101`, `wimley1996solvation` $\Delta G_{\text{woct}}$), or exact operator invariants ($\omega_a$, $R_g^2$, $\kappa_{\text{bal}}$).
2. **Strict Separation of Thermodynamic Receptivity ($A_c$) and Finite-Rate Mechanical Coupling ($B_c$):** Discrete watertight pockets extracted from the Delaunay dual graph (`scipy.spatial.Delaunay.neighbors`, zero clustering-radius hyperparameter) eliminate per-simplex multiplicity drowning while preserving intra-pocket ranking via $\sqrt{v_{\text{share}} / V_{\text{total}}}$.
3. **Matched-Control Scientific Neutrality (`5B_Early_FTQC` Simulation, Zero Quantum-Advantage Overclaim):** The viscoelastic harmonic resolvent solver (`cda_gw_rsasa_blind`, `H-CQ`, `5B_Early_FTQC`, `subspace_reference_sim`, `opaque_multi_qubit_unitary = False`) is evaluated head-to-head against its range-matched classical overdamped diffusion control (`cda_cldiff_blind`, `H-CC`), multiplet-invariant hinge-scattering control (`cda_hinge_clstat_blind`, `H-CC`), and orthosteric-seeded counterpart (`cda_gw_rsasa_seeded`, `H-CQ`) through the identical `evalpipe 0.6.1` (`Protocol v3.5`) harness.

---

## 2. First-Principles Mathematical Architecture

All four solvers in [submissions/coherent_damped_allostery/](../../submissions/coherent_damped_allostery/README.md) share an identical zero-parameter mechanical and geometric foundation (`elastic_network.py`, `pocket_entities.py`) paired with distinct dynamical propagators and coupled `connectivity_matrix` operators (`propagators.py`).

### 2.1 Native 3D Elastic Network (`FF-1b` + Exact DREIDING Eq. C1.1 1–3 Angle Stiffness)

On the full biological assembly $\mathcal{A}$ ($N$ residues, inter-chain $d_{\text{bb}} = \infty$), the 3D dynamical stiffness matrix $\mathbf{H}_{\text{3D}} = B_{\text{3D}} B_{\text{3D}}^\top \in \mathbb{R}^{3N \times 3N}$ is assembled with exact $O(3)$-covariant edge projectors $\hat{\mathbf{u}}_{ij}\hat{\mathbf{u}}_{ij}^\top$:
- **Tiers `R1` & `R2` (`FF-1b` Smooth Non-Bonded Packing + Covalent Backbone & 1–3 Chord Stiffness):**
  1. *Covalent Peptide Backbone (`mayo1990dreiding`):* Sequential intra-chain backbone springs $k_{\text{bb}} = 262.50\text{ kcal}\cdot\text{mol}^{-1}\text{Å}^{-2}$ ($d^{\text{C}\alpha}_{ij} \le 4.5\text{ Å}$).
  2. *Exact Intra-Chain 1–3 Bond-Angle Chord Stiffness (DREIDING Eq. C1.1, curing `NR-009` Maxwell–Calladine pin-joint floppy modes):* For every contiguous intra-chain triple $(i-1, i, i+1)$ with sequential chord lengths $r_1, r_2$ and 1–3 span $r_{13}$,
     $$k_{13} = \frac{100}{3}\,\frac{r_{13}^2}{r_1^2 r_2^2}\ \text{kcal}\cdot\text{mol}^{-1}\text{Å}^{-2}. \tag{2.1}$$
  3. *Zero-Parameter $sp^2$ Backbone `N–H···O` Hydrogen Bonds (`d_bb >= 3`):* Reconstructed amide $\hat{\mathbf{d}}_{\text{NH}} = -\operatorname{norm}(\hat{\mathbf{u}}_{\text{NC}} + \hat{\mathbf{u}}_{\text{NC}\alpha})$ with DREIDING 12–10 $\cos^4(\theta_{\text{DHA}})\,\mathbb{I}[\theta_{\text{DHA}} > 90^\circ]$ directional weighting.
  4. *Smooth Hinsen–MJ96 Non-Bonded C$\beta$ Packing (`d_bb >= 3`, $r_{ij}^{\text{C}\beta} \le 15.0\text{ Å}$, `CA` for `GLY`):* Continuous `Hinsen2000` Eq. (25) radial profile modulated by verbatim `MIYS960101` (`miyazawa1996residue`) unit-mean upper-right contact ratios $m^{\text{MJ}}(a_i, a_j) = e^{\text{MJ}}(a_i, a_j)/(-3.1757) \in [0.0378, 2.3207]$, eliminating cutoff discontinuities.
- **Tier `R3` (Strict `Cα`-Only Guardrail):** Uses verbatim continuous `Hinsen2000` Eq. (25) on `Cα` coordinates only, with verified `heavy_atom_edge_count == 0` and zero accesses to `heavy_atoms_by_idx`, `cb_coords`, or `rsasa_array`.

### 2.2 Watertight Delaunay Dual-Graph Pocket Entities & `R2-B` Resolution Compensation

To eliminate both simplex-multiplicity drowning (`NR-009`) and `R1 -> R2` sidechain-stripping void artifacts:
1. **Tier-Consistent Envelope Geometry (`R2-B`):** Alpha-sphere circumspheres are extracted from the 3D Delaunay triangulation (`scipy.spatial.Delaunay`) using heavy-atom coordinates (`+0.0 Å`) on `R1`, sidechain-compensated `Cβ` centroids (`+1.54 Å` covalent C–C bond offset) on `R2`, and `Cα` coordinates (`+1.54 Å`) on `R3`.
2. **Watertight Dual-Graph Connected Components (Zero Clustering Cutoff):** Retained concave tetrahedra are grouped into connected pocket entities $\{X_c\}$ strictly via shared triangular facets (`Delaunay.neighbors`), avoiding Euclidean clustering-radius hyperparameters.
3. **Thermodynamic Pocket Receptivity ($A_{\text{bal}}$) & $\sqrt{\text{share}}$ Projection:** Each pocket's intrinsic receptivity multiplies its concavity-weighted water-equivalent volume ($V_c / 30.116\text{ Å}^3$ at $310\text{ K}$) by the zero-parameter Wimley–Creamer–White (`wimley1996solvation`) hydrophobic transfer factor:
   $$A_{\text{bal}}(X_c) = \frac{V_c^{\text{conc}}}{v_w}\left[1 + \ln\!\left(1 + \max\!\left(0,\, \overline{-\Delta G_{\text{woct}}}(X_c)/k_B T_{310}\right)\right)\right], \qquad w_{i,c} = \sqrt{\frac{v_{\text{share}}(i, c)}{V_{\text{total}}(c)}}. \tag{2.2}$$
   Residue scores project pocket values $P_c = A_{\text{bal}}(X_c)\cdot B_c$ via $s_i = \max_{c \ni i} \bigl(P_c\,w_{i,c}\bigr)$ (or `0` for non-lining residues), preserving pocket-level dynamical separation while breaking intra-pocket ranking ties in favor of the deepest-lining residues.

### 2.3 Dynamical Propagators, Coupled Connectivity Matrices & Exact Invariance

Let $\mathbf{H}_{\text{3D}} = \sum_{a > 6c} \omega_a^2 \mathbf{u}_a \mathbf{u}_a^\top$ be the non-zero normal-mode decomposition (with degenerate-multiplet grouping $\Delta\omega / \omega_{\max} \le 10^{-5}$ ensuring exact $O(d_g)$ orthogonal invariance), and let $\kappa_{\text{bal}} > 0$ be the unique zero-parameter ballistic gyration-radius relaxation rate matching the macroscopic mean-squared displacement $\langle d^2 \rangle = \frac{1}{2}R_g^2$.

| Solver (`submissions/coherent_damped_allostery/`) | Taxonomy & Tier | Propagator & Pocket Factor $B_c$ | Coupled `connectivity_matrix` ($N \times N$) |
| :--- | :---: | :--- | :--- |
| **`cda_gw_rsasa_blind`** (`CoherentDampedAllosteryBlindSolver`) | `H-CQ` · `5B_Early_FTQC` (`subspace_reference_sim`) | Solvent-damped viscoelastic harmonic Green's function $\mathbf{G}(\omega + i\Gamma(\text{rSASA}))$ at clock $\kappa_{\text{bal}}$ (`Gw_rSASA`; `R3` uses strictly `Cα`-only packing exposure $\Gamma_i = \Gamma_0(1 + \phi_i^{\mathrm{C}\alpha})$ without touching `rsasa_array`); distal cross-pocket response $B_c^{(Gw)}$. | $C^{(Gw)}_{ij}$: exact viscoelastic residue-pair coupling derived directly from the identical damped harmonic resolvent (zero `power=0` decoupling). |
| **`cda_cldiff_blind`** (`ClassicalDiffusiveAllosteryBlindSolver`) | `H-CC` · `classical_cpu_gpu` | Range-matched classical overdamped 3D diffusion (`ClDiff`, Gauss–Laguerre quadrature over $\mathbf{H}_{\text{3D}}$ at matched $\eta_g^{\text{cl}}$); distal response $B_c^{(\text{ClDiff})}$. | $C^{(\text{ClDiff})}_{ij}$: exact coupled overdamped diffusive residue-pair operator. |
| **`cda_hinge_clstat_blind`** (`HingeCoherentAllosteryBlindSolver`) | `H-CC` · `classical_cpu_gpu` | Multiplet-invariant whole-pocket sign-crossover hinge susceptibility (`HingeLog`, motivated by `zhang2024hinge`, thermally weighted across `99%` cumulative partition weight, `<= 512` modes) multiplied by coherent static distal escape (`ClStat`, $\mathbf{H}_{\text{3D}}^+$). | $C^{(\text{ClStat})}_{ij}$: exact coupled coherent static compliance residue-pair operator. |
| **`cda_gw_rsasa_seeded`** (`CoherentDampedAllosterySeededSolver`) | `H-CQ` · `5B_Early_FTQC` (`subspace_reference_sim`) | Orthosteric-seeded pocket readout from positive coupled $C^{(Gw)}_{ij}$ averaged over pocket residues $i \in \mathcal{L}(X_c)$ and orthosteric residues $o \in \mathcal{O}$ (`C_bar_pos`). | Identical $C^{(Gw)}_{ij}$ (Axis-5 exact identity vs `cda_gw_rsasa_blind`: Mantel $\rho = 1.0000$, relFrob $= 0.0000$). |

**Exact `SE(3) × S_N × O(d_g)` Invariance:** Every geometric input (pairwise distances, tetrahedron circumradii/volumes, and $sp^2$ bond angles) depends exclusively on Euclidean norms and dot products invariant under rigid motions $R \in SO(3), \mathbf{t} \in \mathbb{R}^3$. Every normal-mode trace sums over complete degenerate multiplets $\Pi_g = \sum_{a \in g} \mathbf{u}_a \mathbf{u}_a^\top$, which are invariant under $O(d_g)$ basis rotations and residue permutations $S_N$. Empirically verified under `evalpipe --verify-invariance`: `max_abs_score_drift <= 2.63e-13` and `max_abs_cmat_drift <= 5.98e-13` across all four solvers (`<< 1e-6` contract threshold).

**Honest Quantum Simulation Boundary (`5B_Early_FTQC` vs. `5A_NISQ`):** The harmonic viscoelastic dynamics of $\mathbf{H}_{\text{3D}}$ map natively to the sparse bipartite coupled-oscillator Hamiltonian $H_{\text{osc}}^{\text{3D}}$ (`babbush2023exponential`) with non-Markovian / viscoelastic damping (`schade2026quantum`) and gap-free Green's-function readout (`nelson2026roqam`). Both `cda_gw_rsasa_blind` and `cda_gw_rsasa_seeded` declare `hardware_tier = "5B_Early_FTQC"`, `quantum_execution_mode = "subspace_reference_sim"`, and `opaque_multi_qubit_unitary = False` with full elementary `{"rz", "sx", "x", "cx"}` prefix-QROM + sparse bipartite evolution gate accounting (`n_qubits = 26–34` [median `30`], median `n_1q = 2.825e7`, median `n_2q = 1.647e7`, max `n_2q = 7.368e7`, median `depth_2q = 1.618e7` across `tier1_dev`). Per `NR-009`, `5A_NISQ` (`K <= 16`) coarsening MUST operate strictly on scalar effective compliance $L_{\text{eff}}^{(K)}$ (never 3D translational Galerkin $(P \otimes I_3)^\top \mathbf{H}_{\text{3D}} (P \otimes I_3)$, which suffers elasticity Shear-Locking).

---

## 3. Official Stage 1C Certified Evaluation (`evalpipe 0.6.1 --mode full`, SSOT)

All numbers below are transcribed verbatim with `0` drift from the audited Stage 1C SSOT artifact `outputs/runs/coherent_damped_allostery/certified_summary.json` (`evalpipe 0.6.1`, `Protocol v3.5`, `seed = 42`, `beta = 0.5`, single `solver_sha256 = cfd83c46287a08cb15ad98fd4a1b3f8a22bee476fea208031ba34f14d3692100` verified across `16 / 16` runs, `5 / 5` manifest SHA-256 locks OK, `0` failed targets, `0` `NaN`/`Inf`, fixed denominators throughout).

> **Forensic Note on Pre-Certification Screening vs. Native `evalpipe 0.6.1` Full-Tier `R1` Execution:** Pre-certification rapid screening passes (`pivot_pilot_results.md`, `pocket_engine_lock.md`) called `load_and_clean_structure()` without passing `fallback_resolution_A=entry.apo_resolution_A`, silently downgrading the `13` assembly mmCIF targets lacking `_refine.ls_d_res_high` headers to `ResolutionTier.R2` (`cb_coords + 1.54 Å`). Official Stage 1C native `evalpipe 0.6.1 --mode full` and `evalpipe specificity` evaluate **all `27/27` `tier1_dev` and `11/11` `aux_rigid_negatives` targets at genuine `ResolutionTier.R1`**, and constitute the sole authoritative SSOT for all reported CDA metrics.

### 3.1 Primary Panel (`v1.3` `tier1_dev`, `n = 27`: `17` Preformed, `10` Cryptic)

| Solver | Paradigm / Tier | `ok/27` | `PR-AUC` | Pre (`17`) | Cry (`10`) | `AUROC` | `max-JI@5` | `Top-5` | `DCA<=4Å` | `DCC<=10Å` | `C2A` (`p<.05`, med $z$) | Inv. Drift (`score / cmat`) | Coupled `CMat` (`A1/A2/AP/A3`, med `PR_dc`, med $\delta$) |
| :--- | :---: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :--- |
| **`cda_gw_rsasa_blind`** | `H-CQ` (`5B`) | `27/27` | **`0.1657`** | `0.1311` | **`0.2244`** | **`0.6907`** | `0.1389` | `22.2%` | `25.9%` | `33.3%` | `10/27` (`+0.3452`) | `2.56e-13 / 1.45e-13` | **`27/27/27/11`** (`16/27` $\delta>0, p<.05$; `50.26`; **`+0.156`**) |
| **`cda_cldiff_blind`** | `H-CC` (`CPU`) | `27/27` | `0.1650` | `0.1310` | `0.2229` | `0.6873` | **`0.1420`** | **`25.9%`** | **`33.3%`** | **`40.7%`** | `10/27` (`+0.2952`) | `2.63e-13 / 5.98e-13` | `27/27/27/5` (`7/27`; `118.22`; `-0.053`) |
| **`cda_hinge_clstat_blind`** | `H-CC` (`CPU`) | `27/27` | `0.1526` | **`0.1423`** | `0.1701` | `0.6747` | `0.1225` | `22.2%` | `22.2%` | `33.3%` | `8/27` (`+0.1476`) | `6.99e-17 / 5.30e-13` | `27/23/27/5` (`10/27`; `9.03`; `-0.057`) |
| **`cda_gw_rsasa_seeded`** | `H-CQ` (`5B`, Seed) | `27/27` | `0.1285` | `0.1125` | `0.1557` | `0.6522` | `0.1230` | `22.2%` | `22.2%` | `29.6%` | `9/27` (`+0.4111`) | `5.30e-16 / 1.45e-13` | **`27/27/27/11`** (`16/27`; `50.26`; **`+0.156`**) |
| *Ref: `pykvfinder`* | `classical` | `27/27` | `0.1472` | `0.1176` | `0.1975` | `0.7039` | `0.1585` | `29.6%` | `25.9%` | `37.0%` | — | — | *(Certified Track B classical reference)* |
| *Ref: `ctqw_rin_mohtashim`* | `quantum` (`5B`) | `27/27` | `0.0606` | `0.0519` | `0.0753` | `0.5165` | `0.0615` | `0.0%` | `3.7%` | `18.5%` | — | — | *(Certified Tier-1 pure quantum floor)* |

- **Null `N4` Random-Seed Audit (`cda_gw_rsasa_seeded`):** `obs PR-AUC = 0.1285` vs. `N4_random_seed_patches = 0.1369` (`Δ = -0.0084`, `median_z = -0.6488`, `p_greater = 1.0`), confirming honest falsification of un-detrended orthosteric seeding on large multi-chain oligomers (`NR-010`).

### 3.2 Native `evalpipe compare` Paired Verdicts & Axis-5 Connectivity Non-Redundancy (`n = 27`)

| Comparison Pair | `ΔPR-AUC` | `p_1sided` | `p_Holm` | `r_rb` | 95% BCa CI | `ΔAUROC` | `TOST` | Official Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :-: | :---: |
| `cda_gw_rsasa_blind` vs `ctqw_rin_mohtashim` | **`+0.1051`** | `0.00112` | **`0.00307`** | `+0.6508` | `[+0.0508, +0.1928]` | `+0.1742` | `False` | **`SUPERIOR`** |
| `cda_cldiff_blind` vs `ctqw_rin_mohtashim` | **`+0.1044`** | `0.00102` | **`0.00307`** | `+0.6561` | `[+0.0502, +0.1921]` | `+0.1708` | `False` | **`SUPERIOR`** |
| `cda_hinge_clstat_blind` vs `ctqw_rin_mohtashim` | **`+0.0920`** | `0.01312` | **`0.01312`** | `+0.4868` | `[+0.0356, +0.1830]` | `+0.1581` | `False` | **`SUPERIOR`** |
| `cda_gw_rsasa_blind` vs `pykvfinder` | `+0.0185` | `0.54234` | `1.00000` | `-0.0212` | `[-0.0206, +0.0903]` | `-0.0133` | `False` | `NOT_SUPERIOR` |
| `cda_cldiff_blind` vs `pykvfinder` | `+0.0178` | `0.57034` | `1.00000` | `-0.0370` | `[-0.0224, +0.0899]` | `-0.0167` | `False` | `NOT_SUPERIOR` |
| `cda_hinge_clstat_blind` vs `pykvfinder` | `+0.0054` | `0.89457` | `1.00000` | `-0.2751` | `[-0.0541, +0.0763]` | `-0.0293` | `False` | `NOT_SUPERIOR` |
| **`cda_gw_rsasa_blind` vs `cda_cldiff_blind`** | `+0.0007` | `0.30353` | `0.60705` | `+0.1200` | `[-0.0027, +0.0042]` | `+0.0034` | **`True`** | **`NOT_SUPERIOR` (TOST Eq.)** |

**Axis-5 Coupled Connectivity Matrix Comparison (`evalpipe compare-connectivity`, `n = 27`):**
- **`cda_gw_rsasa_blind` vs. `cda_cldiff_blind`:** Median Mantel Spearman $\rho = 0.5603$, median off-diagonal relative Frobenius error $= 0.4974$, **`27 / 27 (100.0%)` non-redundant**. Although both operators are statistically equivalent (`TOST = True`) on scalar residue `PR-AUC`, `C^{Gw}` encodes a physically distinct viscoelastic coupling operator that more than doubles `evalpipe` Axis-3 mechanistic enrichment (`11/27`, median Cliff's $\delta = +0.156$ vs. `5/27`, $\delta = -0.053$).
- **`cda_gw_rsasa_blind` vs. `cda_hinge_clstat_blind`:** $\rho = 0.4371$, relFrob $= 0.8999$, `27 / 27 (100.0%)` non-redundant.
- **`cda_cldiff_blind` vs. `cda_hinge_clstat_blind`:** $\rho = 0.7309$, relFrob $= 0.9141$, `17 / 27 (63.0%)` non-redundant.
- **`cda_gw_rsasa_blind` vs. `cda_gw_rsasa_seeded`:** $\rho = 1.0000$, relFrob $= 0.0000$, `0 / 27` (exact operator identity).

### 3.3 Specificity Calibration (`aux_rigid_negatives`, `n = 11`), Kinome Panel (`aux_kinase_allostery`, `n = 18`) & `R1 -> R2 -> R3` Ablations (`n = 27`)

| Solver | `Z_sep` | `Z_res` | `H*_ann` | `H*_ann_res` | `Z_ann` | `FAR_Z` (`FAR_res`) | `FAR_ann` | Kinase `PR` (`n=18`) | Kinase `AUROC` / `Top-5` / `DCC10` | `R1 -> R2` (`Δ%`) | `R1 -> R3` (`Δ%`, `max_hec`) |
| :--- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| **`cda_gw_rsasa_blind`** | `0.5084` | `0.5118` | `0.4949` | `0.4916` | `0.5556` | `27.3%` (`36.4%`) | `63.6%` (`7/11`) | **`0.2012`** | `0.6849` / **`38.9%`** / `50.0%` | `0.1432` (**`-13.6%`**) | `0.1133` (`-31.6%`, `0`) |
| **`cda_cldiff_blind`** | `0.4781` | `0.4916` | `0.5152` | `0.5286` | `0.5892` | `45.5%` (`45.5%`) | `72.7%` (`8/11`) | `0.2006` | **`0.6861`** / `33.3%` / **`55.6%`** | `0.1443` (**`-12.5%`**) | `0.1130` (`-31.5%`, `0`) |
| **`cda_hinge_clstat_blind`** | **`0.7273`** | **`0.7374`** | **`0.6599`** | **`0.6532`** | **`0.6195`** | **`18.2%`** (`18.2%`) | **`36.4%`** (`4/11`) | `0.1985` | `0.6736` / `33.3%` / `50.0%` | `0.1423` (**`-6.7%`**) | `0.1226` (`-19.6%`, `0`) |
| **`cda_gw_rsasa_seeded`** | *N/A* (`0.5892`*) | *N/A* (`0.5926`*) | *N/A* (`0.4949`*) | *N/A* (`0.5017`*) | *N/A* (`0.5253`*) | *N/A* (`54.5%`*) | *N/A* (`81.8%`*) | `0.1972` | `0.6566` / `22.2%` / `44.4%` | `0.1203` (**`-6.3%`**) | **`0.1350`** (`+5.1%`, `0`) |

*\*`cda_gw_rsasa_seeded` returns `status = "not_applicable_seed_required"` on unseeded `aux_rigid_negatives`; values in parentheses report the secondary canonical-BFS-patch `pseudo_seed_diagnostic`.*

**Key Takeaways from Stage 1C:**
1. **`4 / 4` Resolution-Degradation Pass:** Every CDA solver satisfies the strict `R1 -> R2 <= 15%` degradation gate (`-6.3%` to `-13.6%`, curing `NR-009`'s `-50.6%` drop), achieves `27 / 27 (100%)` `Tier R3` completion with `max_heavy_atom_edge_count == 0` and zero `heavy_atoms_by_idx` reads, and beats zero-leakage clean `unisite_3d` (`0.1048`) on `R3` (`0.1130–0.1350`).
2. **Sharp Pareto Frontier Between Sensitivity (`Gw_rSASA` / `ClDiff`) and Specificity (`HingeLog × ClStat`):** `cda_gw_rsasa_blind` leads zero-ML `PR-AUC` (`0.1657`, Cryptic `0.2244`, Kinase `0.2012` / `Top-5 = 38.9%`, coupled Axis-3 `11/27`), while `cda_hinge_clstat_blind` delivers strong zero-parameter rigid-negative separation (`Z_res = 0.7374`, `H*_ann = 0.6599`, `FAR_Z = 18.2% [2/11]`).
3. **Honest Scientific Ceiling & Next-Stage Gate:** None of the zero-ML CDA finalists achieves Holm-corrected `SUPERIOR` against `pykvfinder` (`0.1472`) on `n = 27`, and `cda_gw_rsasa_blind` vs. `cda_cldiff_blind` is `TOST = True` on scalar `PR-AUC`. Promotion to `src/allostery/` and any future Phase 3B/4 work (`H-CDQ`/`H-CMDQ` or `5A_NISQ` $L_{\text{eff}}^{(K)}$) must respect the `m_explore = 149` exploration budget (`NR-010`) and never tune on sealed `tier2_holdout` or `tier3_challenge`.
