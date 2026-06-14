"""Pruebas del solver tridiagonal (algoritmo de Thomas) contra NumPy."""

import numpy as np
import pytest

from interpolacion.algebra import resolver_tridiagonal


def _matriz_densa(a, b, c):
    n = len(b)
    A = np.zeros((n, n))
    for i in range(n):
        A[i, i] = b[i]
        if i > 0:
            A[i, i - 1] = a[i]
        if i < n - 1:
            A[i, i + 1] = c[i]
    return A


def test_thomas_coincide_con_numpy():
    rng = np.random.default_rng(42)
    n = 20
    # Diagonal dominante para garantizar estabilidad.
    a = rng.uniform(-1, 1, n)
    c = rng.uniform(-1, 1, n)
    b = np.abs(a) + np.abs(c) + rng.uniform(1, 2, n)
    a[0] = 0.0
    c[-1] = 0.0
    d = rng.standard_normal(n)

    x_mio = resolver_tridiagonal(a, b, c, d)
    x_ref = np.linalg.solve(_matriz_densa(a, b, c), d)

    assert np.allclose(x_mio, x_ref, atol=1e-12)


def test_thomas_sistema_pequeno():
    # Sistema 3x3 resuelto a mano: 2x+y=3 ; x+2y+z=4 ; y+2z=3 -> x=y=z=1
    a = [0.0, 1.0, 1.0]
    b = [2.0, 2.0, 2.0]
    c = [1.0, 1.0, 0.0]
    d = [3.0, 4.0, 3.0]
    x = resolver_tridiagonal(a, b, c, d)
    assert np.allclose(x, [1.0, 1.0, 1.0])


def test_thomas_vector_vacio():
    assert resolver_tridiagonal([], [], [], []).size == 0
