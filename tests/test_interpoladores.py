"""Pruebas de los interpoladores 1D contra NumPy y SciPy."""

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from interpolacion.interpoladores_1d import InterpoladorLineal, SplineCubicoNatural


def test_lineal_vs_numpy():
    rng = np.random.default_rng(1)
    x = np.arange(15, dtype=float)
    y = rng.standard_normal(15)
    xq = np.linspace(0, 14, 300)
    assert np.allclose(InterpoladorLineal(x, y)(xq), np.interp(xq, x, y), atol=1e-12)


def test_lineal_pasa_por_los_nodos():
    x = np.arange(6, dtype=float)
    y = np.array([0.0, 2.0, -1.0, 3.0, 0.5, 4.0])
    assert np.allclose(InterpoladorLineal(x, y)(x), y, atol=1e-12)


def test_spline_vs_scipy_natural():
    rng = np.random.default_rng(2)
    x = np.arange(12, dtype=float)
    y = rng.standard_normal(12)
    xq = np.linspace(0, 11, 400)
    ref = CubicSpline(x, y, bc_type="natural")(xq)
    assert np.allclose(SplineCubicoNatural(x, y)(xq), ref, atol=1e-10)


def test_spline_pasa_por_los_nodos():
    x = np.arange(8, dtype=float)
    y = np.array([1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 5.5, 7.0])
    assert np.allclose(SplineCubicoNatural(x, y)(x), y, atol=1e-10)


def test_lineal_rechaza_pocos_nodos():
    with pytest.raises(ValueError):
        InterpoladorLineal([0.0], [1.0])


def test_spline_rechaza_pocos_nodos():
    with pytest.raises(ValueError):
        SplineCubicoNatural([0.0, 1.0], [1.0, 2.0])
