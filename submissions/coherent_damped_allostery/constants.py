"""Verbatim physical, force-field, statistical-potential, and solvation constants.

Every numerical constant in this module is strictly one of:
  (a) a universal physical or mathematical constant (CODATA / IAPWS-95),
  (b) a verbatim published force-field, statistical-potential, or experimental value:
      - Mayo, Olafson & Goddard (1990), J. Phys. Chem. 94:8897 (DREIDING Tables III, IV, VII),
      - Hinsen et al. (2000), Chem. Phys. 261:25-37, Eq. (25) Amber94 C-alpha spring force field,
      - Miyazawa & Jernigan (1996), J. Mol. Biol. 256:623-644, Table 3 (AAindex3 MIYS960101),
      - Wimley, Creamer & White (1996), Biochemistry 35:5109-5124, Table 1 water-to-octanol scale,
      - Le Guilloux, Schmidtke & Tuffery (2009), BMC Bioinformatics 10:168 (alpha-sphere bounds),
      - Wagner & Pruss (2002), J. Phys. Chem. Ref. Data 31:387 (IAPWS-95 liquid water volume at 310 K),
  (c) a locked evaluation-protocol domain cutoff or numerical convergence tolerance.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# (a) Universal physical constants (physiological T = 310 K)
# ---------------------------------------------------------------------------
T_PHYSIOL_K: float = 310.0
KBT_310_KCAL: float = 0.616
KJ_NM2_TO_KCAL_A2: float = 1.0 / 418.4
WATER_VOL_310K_A3: float = 30.116

# ---------------------------------------------------------------------------
# (b) Verbatim DREIDING force-field constants (Mayo, Olafson & Goddard 1990)
# ---------------------------------------------------------------------------
# Table III harmonic covalent bond force constant (3-bond series CA-C 700, C-N 1050, N-CA 700)
DREIDING_K_BB: float = 262.50  # kcal mol^-1 A^-2
# Table IV harmonic bond-angle force constant (100 kcal mol^-1 rad^-2; 3-angle series along peptide chain)
DREIDING_K_THETA: float = 100.0
DREIDING_K_THETA_SERIES3: float = DREIDING_K_THETA / 3.0

# Table VII hydrogen-bond 12-10 parameters & sp2 amide N-H bond length
DREIDING_D_HB: float = 4.0  # kcal/mol (DREIDING-A)
DREIDING_R_HB: float = 2.75  # A
DREIDING_HB_CUTOFF_A: float = 2.5 * DREIDING_R_HB  # 6.875 A
PEPTIDE_R_NH: float = 1.01  # A
BACKBONE_ACCEPTOR_ATOMS: frozenset[str] = frozenset({"O", "OXT"})

# ---------------------------------------------------------------------------
# (b) Verbatim Hinsen (2000) Eq. (25) Amber94 C-alpha spring constants
# ---------------------------------------------------------------------------
HINSEN_LINEAR_SLOPE: float = 8.6e5  # kJ mol^-1 nm^-3
HINSEN_LINEAR_INTERCEPT: float = 2.39e5  # kJ mol^-1 nm^-2
HINSEN_POWER_COEFF: float = 128.0  # kJ mol^-1 nm^4
HINSEN_SWITCH_A: float = 4.0  # A
HINSEN_CUTOFF_A: float = 15.0  # A
HINSEN_CIS_FLOOR_KCAL_A2: float = (HINSEN_POWER_COEFF * ((HINSEN_SWITCH_A / 10.0) ** -6)) * KJ_NM2_TO_KCAL_A2

# ---------------------------------------------------------------------------
# (b) Canonical amino acid mapping
# ---------------------------------------------------------------------------
MODIFIED_AA_FALLBACK: dict[str, str] = {
    "MSE": "MET",
    "SEC": "CYS",
    "PYL": "LYS",
    "SEP": "SER",
    "TPO": "THR",
    "PTR": "TYR",
}

MJ96_AA1_ORDER: str = "ARNDCQEGHILKMFPSTWYV"
MJ96_AA3_ORDER: tuple[str, ...] = (
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
)
AA3_TO_MJ96_IDX: dict[str, int] = {aa: idx for idx, aa in enumerate(MJ96_AA3_ORDER)}

# ---------------------------------------------------------------------------
# (b) Verbatim Miyazawa & Jernigan (1996) MIYS960101 AAindex3 Table 3
#     Upper-right solvent-referenced contact energies e_ij (units: RT)
#     Row/column order: A R N D C Q E G H I L K M F P S T W Y V
# ---------------------------------------------------------------------------
_MJ96_LOWER_TRIANGLE: tuple[tuple[float, ...], ...] = (
    (-2.72,),
    (-1.83, -1.55),
    (-1.84, -1.64, -1.68),
    (-1.70, -2.29, -1.68, -1.21),
    (-3.57, -2.57, -2.59, -2.41, -5.44),
    (-1.89, -1.80, -1.71, -1.46, -2.85, -1.54),
    (-1.51, -2.27, -1.51, -1.02, -2.27, -1.42, -0.91),
    (-2.31, -1.72, -1.74, -1.59, -3.16, -1.66, -1.22, -2.24),
    (-2.41, -2.16, -2.08, -2.32, -3.60, -1.98, -2.15, -2.15, -3.05),
    (-4.58, -3.63, -3.24, -3.17, -5.50, -3.67, -3.27, -3.78, -4.14, -6.54),
    (-4.91, -4.03, -3.74, -3.40, -5.83, -4.04, -3.59, -4.16, -4.54, -7.04, -7.37),
    (-1.31, -0.59, -1.21, -1.68, -1.95, -1.29, -1.80, -1.15, -1.35, -3.01, -3.37, -0.12),
    (-3.94, -3.12, -2.95, -2.57, -4.99, -3.30, -2.89, -3.39, -3.98, -6.02, -6.41, -2.48, -5.46),
    (-4.81, -3.98, -3.75, -3.48, -5.80, -4.10, -3.56, -4.13, -4.77, -6.84, -7.28, -3.36, -6.56, -7.26),
    (-2.03, -1.70, -1.53, -1.33, -3.07, -1.73, -1.26, -1.87, -2.25, -3.76, -4.20, -0.97, -3.45, -4.25, -1.75),
    (-2.01, -1.62, -1.58, -1.63, -2.86, -1.49, -1.48, -1.82, -2.11, -3.52, -3.92, -1.05, -3.03, -4.02, -1.57, -1.67),
    (
        -2.32,
        -1.90,
        -1.88,
        -1.80,
        -3.11,
        -1.90,
        -1.74,
        -2.08,
        -2.42,
        -4.03,
        -4.34,
        -1.31,
        -3.51,
        -4.28,
        -1.90,
        -1.96,
        -2.12,
    ),
    (
        -3.82,
        -3.41,
        -3.07,
        -2.84,
        -4.95,
        -3.11,
        -2.99,
        -3.42,
        -3.98,
        -5.78,
        -6.14,
        -2.69,
        -5.55,
        -6.16,
        -3.73,
        -2.99,
        -3.22,
        -5.06,
    ),
    (
        -3.36,
        -3.16,
        -2.76,
        -2.76,
        -4.16,
        -2.97,
        -2.79,
        -3.01,
        -3.52,
        -5.25,
        -5.67,
        -2.60,
        -4.91,
        -5.66,
        -3.19,
        -2.78,
        -3.01,
        -4.66,
        -4.17,
    ),
    (
        -4.04,
        -3.07,
        -2.83,
        -2.48,
        -4.96,
        -3.07,
        -2.67,
        -3.38,
        -3.58,
        -6.05,
        -6.48,
        -2.49,
        -5.32,
        -6.29,
        -3.32,
        -3.05,
        -3.46,
        -5.18,
        -4.62,
        -5.52,
    ),
)


def _build_mj96_matrices() -> tuple[np.ndarray, float, np.ndarray]:
    e_mat = np.zeros((20, 20), dtype=np.float64)
    for i, row in enumerate(_MJ96_LOWER_TRIANGLE):
        for j, val in enumerate(row):
            e_mat[i, j] = val
            e_mat[j, i] = val
    iu, ju = np.triu_indices(20)
    mean_e = float(np.mean(e_mat[iu, ju]))
    mod_mat = e_mat / mean_e
    e_mat.setflags(write=False)
    mod_mat.setflags(write=False)
    return e_mat, mean_e, mod_mat


MJ96_E_MATRIX, MJ96_MEAN_E, MJ96_MODULATION_MATRIX = _build_mj96_matrices()

# ---------------------------------------------------------------------------
# (b) Verbatim Wimley, Creamer & White (1996) Table 1 water-to-octanol scale
#     Whole-residue transfer free energy dG_woct (kcal/mol) at pH 7.4
#     (ionized Arg+, Lys+, Asp-, Glu-; neutral His0 since side-chain pKa ~ 6.0)
# ---------------------------------------------------------------------------
WIMLEY_WHITE_WOCT_KCAL: dict[str, float] = {
    "ALA": 0.50,
    "ARG": 1.81,
    "ASN": 0.85,
    "ASP": 3.64,
    "CYS": -0.02,
    "GLN": 0.77,
    "GLU": 3.63,
    "GLY": 1.15,
    "HIS": 0.11,
    "ILE": -1.12,
    "LEU": -1.25,
    "LYS": 2.80,
    "MET": -0.67,
    "PHE": -1.71,
    "PRO": 0.14,
    "SER": 0.46,
    "THR": 0.25,
    "TRP": -2.09,
    "TYR": -0.71,
    "VAL": -0.46,
}

# ---------------------------------------------------------------------------
# (b) Verbatim alpha-sphere cavitation geometry constants
#     Le Guilloux, Schmidtke & Tuffery (2009) and Pauling/DREIDING Csp3-Csp3 bond
# ---------------------------------------------------------------------------
ALPHA_SPHERE_R_MIN_A: float = 3.4
ALPHA_SPHERE_R_MAX_A: float = 6.2
CAVITATION_SHELL_R_A: float = 10.0
CC_SINGLE_BOND_A: float = 1.54

# ---------------------------------------------------------------------------
# (c) Locked protocol domain cutoffs & numerical tolerances
# ---------------------------------------------------------------------------
DISTAL_EUCLIDEAN_CUTOFF_A: float = 12.0
ZERO_MODE_REL_TOL: float = 1e-10
DEGENERATE_MODE_REL_TOL: float = 1e-5
PAVA_TIE_TOL_A: float = 1e-9
ELEMENTARY_GATE_BASIS: tuple[str, ...] = ("rz", "sx", "x", "cx")


def normalize_aa3(comp: str) -> str:
    """Map three-letter residue code (including standard modified residues) to canonical 20-AA code."""
    code = comp.strip().upper()
    return MODIFIED_AA_FALLBACK.get(code, code)


__all__ = [
    "AA3_TO_MJ96_IDX",
    "ALPHA_SPHERE_R_MAX_A",
    "ALPHA_SPHERE_R_MIN_A",
    "BACKBONE_ACCEPTOR_ATOMS",
    "CAVITATION_SHELL_R_A",
    "CC_SINGLE_BOND_A",
    "DEGENERATE_MODE_REL_TOL",
    "DISTAL_EUCLIDEAN_CUTOFF_A",
    "DREIDING_D_HB",
    "DREIDING_HB_CUTOFF_A",
    "DREIDING_K_BB",
    "DREIDING_K_THETA",
    "DREIDING_K_THETA_SERIES3",
    "DREIDING_R_HB",
    "ELEMENTARY_GATE_BASIS",
    "HINSEN_CIS_FLOOR_KCAL_A2",
    "HINSEN_CUTOFF_A",
    "HINSEN_LINEAR_INTERCEPT",
    "HINSEN_LINEAR_SLOPE",
    "HINSEN_POWER_COEFF",
    "HINSEN_SWITCH_A",
    "KBT_310_KCAL",
    "KJ_NM2_TO_KCAL_A2",
    "MJ96_AA1_ORDER",
    "MJ96_AA3_ORDER",
    "MJ96_E_MATRIX",
    "MJ96_MEAN_E",
    "MJ96_MODULATION_MATRIX",
    "MODIFIED_AA_FALLBACK",
    "PAVA_TIE_TOL_A",
    "PEPTIDE_R_NH",
    "T_PHYSIOL_K",
    "WATER_VOL_310K_A3",
    "WIMLEY_WHITE_WOCT_KCAL",
    "ZERO_MODE_REL_TOL",
    "normalize_aa3",
]
