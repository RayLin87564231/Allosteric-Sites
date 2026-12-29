"""Unit tests for submissions/coherent_damped_allostery/constants.py."""

from __future__ import annotations

import math

import numpy as np
import pytest

from .constants import (
    ALPHA_SPHERE_R_MAX_A,
    ALPHA_SPHERE_R_MIN_A,
    CAVITATION_SHELL_R_A,
    CC_SINGLE_BOND_A,
    DREIDING_D_HB,
    DREIDING_HB_CUTOFF_A,
    DREIDING_K_BB,
    DREIDING_K_THETA,
    DREIDING_K_THETA_SERIES3,
    DREIDING_R_HB,
    HINSEN_CIS_FLOOR_KCAL_A2,
    KBT_310_KCAL,
    MJ96_AA3_ORDER,
    MJ96_E_MATRIX,
    MJ96_MEAN_E,
    MJ96_MODULATION_MATRIX,
    WATER_VOL_310K_A3,
    WIMLEY_WHITE_WOCT_KCAL,
    normalize_aa3,
)


def test_mj96_matrix_exact_published_moments_and_immutability() -> None:
    assert MJ96_E_MATRIX.shape == (20, 20)
    assert np.allclose(MJ96_E_MATRIX, MJ96_E_MATRIX.T, atol=0.0)
    iu, ju = np.triu_indices(20)
    vals = MJ96_E_MATRIX[iu, ju]
    assert vals.size == 210
    assert math.isclose(float(np.min(vals)), -7.37, abs_tol=1e-12)
    assert math.isclose(float(np.max(vals)), -0.12, abs_tol=1e-12)
    assert math.isclose(MJ96_MEAN_E, -3.175667, abs_tol=1e-5)
    assert math.isclose(float(np.mean(MJ96_MODULATION_MATRIX[iu, ju])), 1.0, abs_tol=1e-12)
    assert bool(np.all(MJ96_MODULATION_MATRIX > 0.0))
    with pytest.raises(ValueError):
        MJ96_E_MATRIX[0, 0] = 0.0
    with pytest.raises(ValueError):
        MJ96_MODULATION_MATRIX[0, 0] = 0.0


def test_wimley_white_and_physical_constants() -> None:
    assert set(WIMLEY_WHITE_WOCT_KCAL.keys()) == set(MJ96_AA3_ORDER)
    assert math.isclose(WIMLEY_WHITE_WOCT_KCAL["TRP"], -2.09, abs_tol=1e-12)
    assert math.isclose(WIMLEY_WHITE_WOCT_KCAL["PHE"], -1.71, abs_tol=1e-12)
    assert math.isclose(WIMLEY_WHITE_WOCT_KCAL["ASP"], 3.64, abs_tol=1e-12)
    assert math.isclose(WIMLEY_WHITE_WOCT_KCAL["HIS"], 0.11, abs_tol=1e-12)

    assert math.isclose(KBT_310_KCAL, 0.616, abs_tol=1e-12)
    assert math.isclose(WATER_VOL_310K_A3, 30.116, abs_tol=1e-12)
    assert math.isclose(DREIDING_K_BB, 262.50, abs_tol=1e-12)
    assert math.isclose(DREIDING_K_THETA, 100.0, abs_tol=1e-12)
    assert math.isclose(DREIDING_K_THETA_SERIES3, 100.0 / 3.0, abs_tol=1e-12)
    assert math.isclose(DREIDING_D_HB, 4.0, abs_tol=1e-12)
    assert math.isclose(DREIDING_R_HB, 2.75, abs_tol=1e-12)
    assert math.isclose(DREIDING_HB_CUTOFF_A, 6.875, abs_tol=1e-12)
    assert math.isclose(HINSEN_CIS_FLOOR_KCAL_A2, 74.69, abs_tol=0.02)
    assert math.isclose(ALPHA_SPHERE_R_MIN_A, 3.4, abs_tol=1e-12)
    assert math.isclose(ALPHA_SPHERE_R_MAX_A, 6.2, abs_tol=1e-12)
    assert math.isclose(CAVITATION_SHELL_R_A, 10.0, abs_tol=1e-12)
    assert math.isclose(CC_SINGLE_BOND_A, 1.54, abs_tol=1e-12)


def test_normalize_aa3_modified_fallbacks() -> None:
    assert normalize_aa3("mse") == "MET"
    assert normalize_aa3(" SEC ") == "CYS"
    assert normalize_aa3("PTR") == "TYR"
    assert normalize_aa3("TRP") == "TRP"
