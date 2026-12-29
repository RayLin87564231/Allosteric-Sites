# Coherent Damped Allostery (`submissions/coherent_damped_allostery`)

Zero-parameter, strictly `SE(3)`- and residue-permutation-invariant (`<= 1e-9`) allosteric site discovery solvers adhering to the `evalpipe 0.6.1` (Protocol v3.5) [`AllostericSolver`](../../src/evalpipe/contract.py) contract.

## Physics Summary

All four solvers share the same zero-parameter physical backbone and watertight pocket representation:

1. **Native 3D Elastic Network (`elastic_network.py`):**
   - **Tiers `R1` & `R2`:** Smooth Hinsen–MJ96 `Cβ` packing (`d_bb >= 3`, `r_cb <= 15.0 Å`), zero-parameter $sp^2$ peptide-plane backbone `N–H···O` hydrogen bonds, DREIDING covalent peptide backbone (`262.50 kcal mol^-1 Å^-2`), and exact intra-chain DREIDING 1–3 bond-angle chord stiffness (`k_13 = (100/3) * r_13^2 / (r_1^2 r_2^2)`) to eliminate pin-joint floppy modes.
   - **Tier `R3`:** Strictly `Cα`-only continuous Hinsen (2000) Eq. (25) with zero access to heavy-atom coordinates, `Cβ` coordinates, or solvent accessibility.
2. **Watertight Delaunay Dual-Graph Pocket Entities (`pocket_entities.py`):**
   - Extracts connected concave alpha-sphere pockets directly from `scipy.spatial.Delaunay.neighbors` (zero Euclidean clustering-radius hyperparameter; `R1` heavy atoms `+0.0 Å`, `R2` `Cβ + 1.54 Å`, `R3` `Cα + 1.54 Å`).
   - Scores intrinsic thermodynamic receptivity via concavity-weighted water-equivalent volume (`30.116 Å^3` at 310 K) modulated by Wimley–Creamer–White (1996) water-to-octanol transfer free energy (`A_bal`), and projects pocket scores back to residues by `sqrt(v_share / V_total)`.
3. **Dynamical Propagators & Coupled Connectivity (`propagators.py`):**
   - **`CoherentDampedAllosteryBlindSolver` (`cda_gw_rsasa_blind`, `H-CQ`, `5B_Early_FTQC`):** Solvent-damped viscoelastic harmonic Green's function (`Gw_rSASA`) driven at the zero-parameter ballistic gyration-radius clock `kappa_bal`, evaluated via exact subspace reference simulation of the Babbush et al. (2023) sparse bipartite coupled-oscillator Hamiltonian (`opaque_multi_qubit_unitary=False`). Emits coupled `C^{Gw}` connectivity.
   - **`ClassicalDiffusiveAllosteryBlindSolver` (`cda_cldiff_blind`, `H-CC`, `classical_cpu_gpu`):** Range-matched classical overdamped diffusion control (`ClDiff`, Gauss–Laguerre quadrature), emitting coupled `C^{ClDiff}`.
   - **`HingeCoherentAllosteryBlindSolver` (`cda_hinge_clstat_blind`, `H-CC`, `classical_cpu_gpu`):** Multiplet-invariant whole-pocket sign-crossover susceptibility (`HingeLog`) multiplied by coherent static distal escape (`ClStat`), emitting coupled `C^{ClStat}`.
   - **`CoherentDampedAllosterySeededSolver` (`cda_gw_rsasa_seeded`, `H-CQ`, `5B_Early_FTQC`):** Orthosteric-seeded pocket readout from positive coupled `C^{Gw}` (`C_bar_pos`), emitting the same coupled `C^{Gw}` connectivity matrix.

## Quickstart & CLI Verification

Run offline unit, contract, `SE(3)`+permutation invariance, and `R3`-purity tests:

```bash
uv run pytest -v -W error::RuntimeWarning submissions/coherent_damped_allostery
```

Run `evalpipe evaluate` on `tier1_dev` (with `--verify-invariance` and `--mode full`):

```bash
uv run evalpipe evaluate \
  --solver submissions/coherent_damped_allostery/solver.py:CoherentDampedAllosteryBlindSolver \
  --tier tier1_dev \
  --mode full \
  --seed 42 \
  --verify-invariance \
  --output outputs/runs/cda_gw_rsasa_blind_tier1_full.json

uv run evalpipe evaluate \
  --solver submissions/coherent_damped_allostery/solver.py:ClassicalDiffusiveAllosteryBlindSolver \
  --tier tier1_dev \
  --mode full \
  --seed 42 \
  --verify-invariance \
  --output outputs/runs/cda_cldiff_blind_tier1_full.json

uv run evalpipe evaluate \
  --solver submissions/coherent_damped_allostery/solver.py:HingeCoherentAllosteryBlindSolver \
  --tier tier1_dev \
  --mode full \
  --seed 42 \
  --verify-invariance \
  --output outputs/runs/cda_hinge_clstat_blind_tier1_full.json

uv run evalpipe evaluate \
  --solver submissions/coherent_damped_allostery/solver.py:CoherentDampedAllosterySeededSolver \
  --tier tier1_dev \
  --mode full \
  --seed 42 \
  --verify-invariance \
  --output outputs/runs/cda_gw_rsasa_seeded_tier1_full.json
```

See [submissions/README.md](../README.md) and [Protocol v3.5](../../docs/protocol/evaluation_protocol.md) for benchmark governance rules.
