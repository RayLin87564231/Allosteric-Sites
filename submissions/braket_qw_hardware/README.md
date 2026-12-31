# Decoupled AWS Braket Ising/PUBO Quantum-Walk Compiler, QEM & Budget Guard (`submissions/braket_qw_hardware/`)

Hardware-ready, upstream-decoupled quantum-walk compilation, error mitigation (QEM), and strict USD budget enforcement layer designed to bridge static-apo allosteric solvers (such as `quantum_cavity_allostery` and future thermodynamic/SBSMMA upgrades) onto **Amazon Braket** QPUs (`IQM Garnet/Emerald`, `Rigetti Ankaa/Cepheus`, `IonQ Forte`) and local/managed simulators (`local_sv`, `local_dm`, `DM1`).

## Design Principles

1. **Clean Physics ↔ Hardware Decoupling (`ir.py`):** Upstream solvers emit a pure-JSON Pauli-$Z$ polynomial `SpinHamiltonianIR` (`h`, `J`, optional sparse `K`, `gammas`, `betas`, `mixer`). Any non-polynomial oracle (`sqrt`, `min`, `quantile`, `tanh`) is structurally excluded, guaranteeing `opaque_multi_qubit_unitary = False` under `evalpipe 0.6.1 / Protocol v3.5`.
2. **Hardware-Aware Sparsification (`sparsify.py`):** Supports `all_to_all` (IonQ) and `iqm_grid` (2D superconducting lattice) pruning plus vertex `max_degree` capping to eliminate hub-qubit depth spikes while reporting exact energy-landscape fidelity (`spearman_rho`, `top5pct_overlap`).
3. **Zero-Ancilla Compiler + Parallel Edge-Coloring (`compiler.py`):** Compiles 1-body (`RZ`), 2-body (`CNOT-RZ-CNOT` or native `ZZ`), and 3-body (`4-CNOT` phase gadget) terms with greedy edge-coloring layer scheduling to minimize `depth_2q`, and emits exact `evalpipe`-compatible `hardware_provenance`.
4. **NISQ-Ready QEM & CVaR Readout (`qem.py`):** Combines lightweight 2-circuit tensor readout calibration (`|0...0>`, `|1...1>`), zero-extra-cost **CVaR** tail bitstring selection (Barkoutsos et al., *Quantum* 2020), and optional 2-point global unitary-folding ZNE.
5. **Hard USD Budget Guard (`budget.py`, `executor.py`):** Defaults to `dry_run = True`, enforces `max_budget_usd` (e.g., `$950` cap under a `$1,000` AWS grant) via `BudgetExceededError`, respects provider shot floors (e.g., IonQ 2,500-shot mitigation minimum), and logs all runs to a persistent JSONL ledger.

## Module Layout (1-to-1 Mirrored Structure-Free Tests)

| Module | Mirrored Unit Test | Role |
| :--- | :--- | :--- |
| `ir.py` | `test_ir.py` | `SpinHamiltonianIR` schema, JSON I/O, Parseval $O(\|\mathcal{E}\|)$ standardization, QCA `backbone` & exact 2-body `coupled` converters |
| `sparsify.py` | `test_sparsify.py` | `all_to_all` / `iqm_grid` pruning, `max_degree` capping, landscape fidelity |
| `compiler.py` | `test_compiler.py` | Zero-ancilla Pauli-$Z$ Phase-Gadget compilation, edge-coloring depth minimization, Braket `Circuit`, ZNE folding |
| `budget.py` | `test_budget.py` | On-Demand Braket pricing table, `dry_run=True` guard, `BudgetExceededError`, JSONL audit ledger |
| `qem.py` | `test_qem.py` | 2-circuit readout calibration/mitigation, CVaR tail selection, 2-point linear ZNE |
| `executor.py` | `test_executor.py` | Unified `local_sv` / `local_dm` / AWS Braket execution, exact `< 1e-12` parity with PR #1 `12q` FWHT |

## Optional AWS Braket Installation

All unit tests run 100% offline with pure NumPy/SciPy (zero optional dependencies required in CI). To materialize live `braket.circuits.Circuit` objects and run on Amazon Braket simulators or QPUs:

```bash
pip install "amazon-braket-sdk>=1.88"
```
