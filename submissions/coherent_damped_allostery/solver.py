"""Coherent Damped Allostery solvers adhering to ``evalpipe.contract.AllostericSolver``.

Exports four zero-parameter, SE(3)- and permutation-invariant solvers combining watertight
Delaunay dual-graph pocket entities with native 3D viscoelastic/elastic network dynamics:

  1. ``CoherentDampedAllosteryBlindSolver`` (``cda_gw_rsasa_blind``, ``H-CQ``, ``5B_Early_FTQC``):
     Blind pocket-level solvent-damped viscoelastic harmonic Green's function (``Gw_rSASA``)
     evaluated via classical subspace reference simulation of the Babbush et al. (2023)
     coupled-oscillator Hamiltonian, emitting coupled ``C^{Gw}`` connectivity.
  2. ``ClassicalDiffusiveAllosteryBlindSolver`` (``cda_cldiff_blind``, ``H-CC``, ``classical_cpu_gpu``):
     Range-matched classical overdamped diffusion control (``ClDiff``), emitting coupled ``C^{ClDiff}``.
  3. ``HingeCoherentAllosteryBlindSolver`` (``cda_hinge_clstat_blind``, ``H-CC``, ``classical_cpu_gpu``):
     Multiplet-invariant whole-pocket sign-crossover susceptibility times coherent static distal
     escape (``HingeLog x ClStat``), emitting coupled ``C^{ClStat}``.
  4. ``CoherentDampedAllosterySeededSolver`` (``cda_gw_rsasa_seeded``, ``H-CQ``, ``5B_Early_FTQC``):
     Orthosteric-seeded pocket-to-orthosteric positive coupled ``C^{Gw}`` readout, emitting
     the same coupled ``C^{Gw}`` connectivity matrix.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from evalpipe.contract import SolverMetadata, SolverOutput
from evalpipe.hygiene import CleanedStructure, GraphBundle
from evalpipe.models import ResolutionTier

if not __package__:
    _submissions_root = str(Path(__file__).resolve().parent.parent)
    if _submissions_root not in sys.path:
        sys.path.insert(0, _submissions_root)
    from coherent_damped_allostery.elastic_network import (
        StiffnessSystem3D,
        build_elastic_stiffness,
        canonical_residue_order,
    )
    from coherent_damped_allostery.pocket_entities import (
        extract_delaunay_dual_pockets,
        project_pocket_scores_sqrt_share,
    )
    from coherent_damped_allostery.propagators import (
        compute_cldiff_response,
        compute_clstat_hinge_response,
        compute_gw_rsasa_response,
        compute_pocket_distal_escape,
        compute_seeded_cbar_pocket_scores,
        decompose_h3d,
        estimate_oscillator3d_resources,
        solve_macroscopic_clocks,
    )
else:
    from .elastic_network import (
        StiffnessSystem3D,
        build_elastic_stiffness,
        canonical_residue_order,
    )
    from .pocket_entities import (
        extract_delaunay_dual_pockets,
        project_pocket_scores_sqrt_share,
    )
    from .propagators import (
        compute_cldiff_response,
        compute_clstat_hinge_response,
        compute_gw_rsasa_response,
        compute_pocket_distal_escape,
        compute_seeded_cbar_pocket_scores,
        decompose_h3d,
        estimate_oscillator3d_resources,
        solve_macroscopic_clocks,
    )


def _canonicalize_inputs(
    structure: CleanedStructure,
    graph: GraphBundle,
) -> tuple[CleanedStructure, GraphBundle, np.ndarray, np.ndarray]:
    """Reorder ``structure`` and ``graph`` into canonical biological residue order.

    Eliminates arbitrary input-order sensitivity in LAPACK eigensolvers and Delaunay
    tessellation while guaranteeing zero access to heavy-atom, C-beta, or rSASA arrays
    when ``structure.resolution_tier == ResolutionTier.R3``.
    """
    n = len(structure.residues)
    order = canonical_residue_order(structure)
    inv_order = np.empty(n, dtype=np.int64)
    inv_order[order] = np.arange(n, dtype=np.int64)

    if n <= 1 or bool(np.array_equal(order, np.arange(n, dtype=np.int64))):
        return structure, graph, order, inv_order

    idx_list = order.tolist()
    residues_c = [structure.residues[i] for i in idx_list]
    key_to_idx_c = {res.key: new_i for new_i, res in enumerate(residues_c)}
    ca_c = np.asarray(structure.ca_coords, dtype=np.float64)[order]

    if structure.resolution_tier == ResolutionTier.R3:
        heavy_c: list[list[tuple[str, str, np.ndarray]]] = [[] for _ in range(n)]
        cb_c = ca_c
        rsasa_c = np.zeros(n, dtype=np.float64)
    else:
        heavy_c = [structure.heavy_atoms_by_idx[i] for i in idx_list]
        cb_c = np.asarray(structure.cb_coords, dtype=np.float64)[order]
        rsasa_c = np.asarray(structure.rsasa_array, dtype=np.float64)[order]

    ix = np.ix_(order, order)
    struct_c = CleanedStructure(
        pdb_id=structure.pdb_id,
        cif_path=structure.cif_path,
        chains=list(structure.chains),
        method=structure.method,
        resolution_A=structure.resolution_A,
        title=structure.title,
        resolution_tier=structure.resolution_tier,
        b_factor_valid=structure.b_factor_valid,
        b_factor_reason=structure.b_factor_reason,
        stripped_het_counts=dict(structure.stripped_het_counts),
        residues=residues_c,
        ca_coords=ca_c,
        cb_coords=cb_c,
        rsasa_array=rsasa_c,
        ca_neighbors_10a_array=np.asarray(structure.ca_neighbors_10a_array, dtype=np.int32)[order],
        z_b_array=np.asarray(structure.z_b_array, dtype=np.float64)[order],
        ca_dmat=np.asarray(structure.ca_dmat, dtype=np.float64)[ix],
        key_to_idx=key_to_idx_c,
        heavy_atoms_by_idx=heavy_c,
    )
    graph_c = GraphBundle(
        resolution_tier=graph.resolution_tier,
        n_residues=graph.n_residues,
        beta=graph.beta,
        backbone_mask=np.asarray(graph.backbone_mask, dtype=bool)[ix],
        noncovalent_mask=np.asarray(graph.noncovalent_mask, dtype=bool)[ix],
        eps_matrix=np.asarray(graph.eps_matrix, dtype=np.float64)[ix],
        weight_matrix=np.asarray(graph.weight_matrix, dtype=np.float64)[ix],
        heavy_atom_edge_count=graph.heavy_atom_edge_count,
        edge_class_counts=dict(graph.edge_class_counts),
    )
    return struct_c, graph_c, order, inv_order


def _resolve_ortho_indices(structure: CleanedStructure, orthosteric_keys: Sequence[str]) -> list[int]:
    n = len(structure.residues)
    out: list[int] = []
    for key in orthosteric_keys:
        idx = structure.key_to_idx.get(key)
        if idx is not None and 0 <= idx < n:
            out.append(int(idx))
    return out


def _build_representative_oscillator_provenance(trotter_steps: int = 10) -> dict[str, Any]:
    """Build representative ``5B_Early_FTQC`` provenance for a median 700-residue protein."""
    rep_n = 700
    rep_edges = 2790
    res = estimate_oscillator3d_resources(rep_n, rep_edges, trotter_steps=trotter_steps)
    return {
        "platform": "superconducting",
        "n_qubits": res["n_qubits"],
        "n_1q_gates": res["n_1q_gates"],
        "n_2q_gates": res["n_2q_gates"],
        "depth_2q": res["depth_2q"],
        "data_loading_2q_gates": res["data_loading_2q_gates"],
        "evolution_2q_gates": res["evolution_2q_gates"],
        "gate_basis": res["gate_basis"],
        "opaque_multi_qubit_unitary": False,
        "compilation_method": res["compilation_method"],
        "reference_execution_model": "exact_viscoelastic_damped_coupled_oscillator_green_function",
        "representative_n_residues": rep_n,
        "per_target_breakdown_in_output": True,
    }


def _system_breakdown(system: StiffnessSystem3D, n_pockets: int) -> dict[str, Any]:
    return {
        "resolution_tier": system.resolution_tier.value,
        "n_residues": system.n_residues,
        "n_edges": system.n_edges,
        "heavy_atom_edge_count": system.heavy_atom_edge_count,
        "n_components": system.n_components,
        "n_pockets": int(n_pockets),
    }


def _finalize_output(
    structure: CleanedStructure,
    scores_c: np.ndarray,
    cmat_c: np.ndarray,
    inv_order: np.ndarray,
    metadata: SolverMetadata,
    t0: float,
    breakdown: dict[str, Any],
) -> SolverOutput:
    keys = [r.key for r in structure.residues]
    n = len(keys)
    if n == 0:
        elapsed = max(0.0, time.perf_counter() - t0)
        breakdown["runtime_sec"] = round(elapsed, 6)
        return SolverOutput(
            target_id=structure.pdb_id,
            residue_keys=[],
            residue_scores=[],
            connectivity_matrix=[],
            compute_breakdown=breakdown,
            metadata=metadata,
            runtime_sec=elapsed,
        )

    scores = np.nan_to_num(scores_c[inv_order], nan=0.0, posinf=0.0, neginf=0.0)
    cmat = np.nan_to_num(cmat_c[np.ix_(inv_order, inv_order)], nan=0.0, posinf=0.0, neginf=0.0)
    cmat = 0.5 * (cmat + cmat.T)
    np.fill_diagonal(cmat, 0.0)

    elapsed = max(0.0, time.perf_counter() - t0)
    breakdown["runtime_sec"] = round(elapsed, 6)

    return SolverOutput(
        target_id=structure.pdb_id,
        residue_keys=keys,
        residue_scores=[float(x) for x in scores.tolist()],
        connectivity_matrix=[[float(v) for v in row] for row in cmat.tolist()],
        compute_breakdown=breakdown,
        metadata=metadata,
        runtime_sec=elapsed,
    )


class CoherentDampedAllosteryBlindSolver:
    """Blind viscoelastic damped coupled-oscillator allosteric pocket solver (``H-CQ``)."""

    def __init__(self, *, trotter_steps: int = 10) -> None:
        self.trotter_steps = int(trotter_steps)
        self.metadata = SolverMetadata(
            solver_name="cda_gw_rsasa_blind",
            family="coherent_damped_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CQ",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            quantum_execution_mode="subspace_reference_sim",
            coarsening_regime="none",
            coarsening_k_blocks=None,
            hardware_tier="5B_Early_FTQC",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hardware_provenance=_build_representative_oscillator_provenance(trotter_steps=self.trotter_steps),
            hyperparameters={
                "elastic_network": "smooth_hinsen_mj96_sp2_hb_dreiding_13_angle",
                "pocket_engine": "delaunay_dual_a_bal_sqrt_share",
                "propagator": "viscoelastic_damped_harmonic_gw_rsasa",
                "clock_law": "macroscopic_rg2_ballistic_cauchy",
                "readout": "blind_pocket_distal_escape",
                "trotter_steps": self.trotter_steps,
                "emits_connectivity_matrix": True,
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        struct_c, graph_c, _, inv_order = _canonicalize_inputs(structure, graph)
        system = build_elastic_stiffness(struct_c, graph_c)
        decomp = decompose_h3d(system.H_3D)
        clocks = solve_macroscopic_clocks(decomp, struct_c.ca_coords)
        pockets = extract_delaunay_dual_pockets(struct_c)

        W_gw, C_gw = compute_gw_rsasa_response(pockets, struct_c, system, decomp, clocks.kappa_bal)
        if pockets:
            a_bal = np.asarray([pk.a_bal for pk in pockets], dtype=np.float64)
            e_dist = compute_pocket_distal_escape(W_gw, pockets, struct_c.ca_dmat)
            scores_c = project_pocket_scores_sqrt_share(pockets, a_bal * e_dist, system.n_residues)
        else:
            scores_c = np.zeros(system.n_residues, dtype=np.float64)

        q_res = estimate_oscillator3d_resources(system.n_residues, system.n_edges, trotter_steps=self.trotter_steps)
        breakdown = {
            **_system_breakdown(system, len(pockets)),
            "gamma0": decomp.gamma0,
            "kappa_bal": clocks.kappa_bal,
            "rho_bal": clocks.rho_bal,
            "n_zero_modes": decomp.n_zero,
            "quantum_resources": q_res,
        }
        return _finalize_output(structure, scores_c, C_gw, inv_order, self.metadata, t0, breakdown)


class ClassicalDiffusiveAllosteryBlindSolver:
    """Range-matched classical overdamped diffusion allosteric pocket control (``H-CC``)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="cda_cldiff_blind",
            family="coherent_damped_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CC",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            quantum_execution_mode=None,
            coarsening_regime="none",
            coarsening_k_blocks=None,
            hardware_tier="classical_cpu_gpu",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hyperparameters={
                "elastic_network": "smooth_hinsen_mj96_sp2_hb_dreiding_13_angle",
                "pocket_engine": "delaunay_dual_a_bal_sqrt_share",
                "propagator": "classical_overdamped_diffusion_gauss_laguerre",
                "clock_law": "macroscopic_rg2_classical_diffusive",
                "readout": "blind_pocket_distal_escape",
                "emits_connectivity_matrix": True,
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        struct_c, graph_c, _, inv_order = _canonicalize_inputs(structure, graph)
        system = build_elastic_stiffness(struct_c, graph_c)
        decomp = decompose_h3d(system.H_3D)
        clocks = solve_macroscopic_clocks(decomp, struct_c.ca_coords)
        pockets = extract_delaunay_dual_pockets(struct_c)

        W_diff, C_diff = compute_cldiff_response(pockets, decomp, clocks.kappa_cl, struct_c.ca_dmat)
        if pockets:
            a_bal = np.asarray([pk.a_bal for pk in pockets], dtype=np.float64)
            e_dist = compute_pocket_distal_escape(W_diff, pockets, struct_c.ca_dmat)
            scores_c = project_pocket_scores_sqrt_share(pockets, a_bal * e_dist, system.n_residues)
        else:
            scores_c = np.zeros(system.n_residues, dtype=np.float64)

        breakdown = {
            **_system_breakdown(system, len(pockets)),
            "gamma0": decomp.gamma0,
            "kappa_cl": clocks.kappa_cl,
            "n_zero_modes": decomp.n_zero,
        }
        return _finalize_output(structure, scores_c, C_diff, inv_order, self.metadata, t0, breakdown)


class HingeCoherentAllosteryBlindSolver:
    """Multiplet-invariant hinge sign-crossover and coherent static compliance solver (``H-CC``)."""

    def __init__(self) -> None:
        self.metadata = SolverMetadata(
            solver_name="cda_hinge_clstat_blind",
            family="coherent_damped_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CC",
            track="B",
            uses_orthosteric_seed=False,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            quantum_execution_mode=None,
            coarsening_regime="none",
            coarsening_k_blocks=None,
            hardware_tier="classical_cpu_gpu",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hyperparameters={
                "elastic_network": "smooth_hinsen_mj96_sp2_hb_dreiding_13_angle",
                "pocket_engine": "delaunay_dual_a_bal_sqrt_share",
                "propagator": "multiplet_hinge_log_times_coherent_static_compliance",
                "readout": "blind_pocket_hinge_distal_escape",
                "emits_connectivity_matrix": True,
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del orthosteric_keys, seed
        t0 = time.perf_counter()
        struct_c, graph_c, _, inv_order = _canonicalize_inputs(structure, graph)
        system = build_elastic_stiffness(struct_c, graph_c)
        decomp = decompose_h3d(system.H_3D)
        pockets = extract_delaunay_dual_pockets(struct_c)

        W_stat, b_hinge, C_stat = compute_clstat_hinge_response(pockets, struct_c, system, decomp)
        if pockets:
            a_bal = np.asarray([pk.a_bal for pk in pockets], dtype=np.float64)
            e_dist = compute_pocket_distal_escape(W_stat, pockets, struct_c.ca_dmat)
            scores_c = project_pocket_scores_sqrt_share(pockets, a_bal * b_hinge * e_dist, system.n_residues)
        else:
            scores_c = np.zeros(system.n_residues, dtype=np.float64)

        breakdown = {
            **_system_breakdown(system, len(pockets)),
            "gamma0": decomp.gamma0,
            "n_zero_modes": decomp.n_zero,
        }
        return _finalize_output(structure, scores_c, C_stat, inv_order, self.metadata, t0, breakdown)


class CoherentDampedAllosterySeededSolver:
    """Orthosteric-seeded viscoelastic damped coupled-oscillator pocket solver (``H-CQ``)."""

    def __init__(self, *, trotter_steps: int = 10) -> None:
        self.trotter_steps = int(trotter_steps)
        self.metadata = SolverMetadata(
            solver_name="cda_gw_rsasa_seeded",
            family="coherent_damped_allostery",
            paradigm="hybrid_prior",
            taxonomy_group="hybrid",
            hybrid_subtype="H-CQ",
            track="B",
            uses_orthosteric_seed=True,
            uses_custom_graph=True,
            consumes_canonical_graph=False,
            uses_external_ml=False,
            r3_policy="native_ca",
            invariance_mode="strict_deterministic",
            quantum_execution_mode="subspace_reference_sim",
            coarsening_regime="none",
            coarsening_k_blocks=None,
            hardware_tier="5B_Early_FTQC",
            uses_se3_canonicalization=False,
            raw_native_se3_drift=0.0,
            hardware_provenance=_build_representative_oscillator_provenance(trotter_steps=self.trotter_steps),
            hyperparameters={
                "elastic_network": "smooth_hinsen_mj96_sp2_hb_dreiding_13_angle",
                "pocket_engine": "delaunay_dual_a_bal_sqrt_share",
                "propagator": "viscoelastic_damped_harmonic_gw_rsasa",
                "clock_law": "macroscopic_rg2_ballistic_cauchy",
                "readout": "seeded_coupled_cbar_pos",
                "trotter_steps": self.trotter_steps,
                "emits_connectivity_matrix": True,
            },
            version="1.0.0",
        )

    def solve(
        self,
        structure: CleanedStructure,
        graph: GraphBundle,
        orthosteric_keys: Sequence[str],
        *,
        seed: int = 42,
    ) -> SolverOutput:
        del seed
        t0 = time.perf_counter()
        struct_c, graph_c, _, inv_order = _canonicalize_inputs(structure, graph)
        system = build_elastic_stiffness(struct_c, graph_c)
        decomp = decompose_h3d(system.H_3D)
        clocks = solve_macroscopic_clocks(decomp, struct_c.ca_coords)
        pockets = extract_delaunay_dual_pockets(struct_c)

        _, C_gw = compute_gw_rsasa_response(pockets, struct_c, system, decomp, clocks.kappa_bal)
        if pockets:
            a_bal = np.asarray([pk.a_bal for pk in pockets], dtype=np.float64)
            ortho_idx = _resolve_ortho_indices(struct_c, orthosteric_keys)
            c_bar = compute_seeded_cbar_pocket_scores(pockets, C_gw, ortho_idx)
            scores_c = project_pocket_scores_sqrt_share(pockets, a_bal * c_bar, system.n_residues)
        else:
            scores_c = np.zeros(system.n_residues, dtype=np.float64)

        q_res = estimate_oscillator3d_resources(system.n_residues, system.n_edges, trotter_steps=self.trotter_steps)
        breakdown = {
            **_system_breakdown(system, len(pockets)),
            "gamma0": decomp.gamma0,
            "kappa_bal": clocks.kappa_bal,
            "rho_bal": clocks.rho_bal,
            "n_zero_modes": decomp.n_zero,
            "quantum_resources": q_res,
        }
        return _finalize_output(structure, scores_c, C_gw, inv_order, self.metadata, t0, breakdown)


__all__ = [
    "ClassicalDiffusiveAllosteryBlindSolver",
    "CoherentDampedAllosteryBlindSolver",
    "CoherentDampedAllosterySeededSolver",
    "HingeCoherentAllosteryBlindSolver",
]
