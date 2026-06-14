"""
algebra.py
----------
Resolución de sistemas lineales tridiagonales AX = b mediante el
algoritmo de Thomas (eliminación gaussiana especializada para matrices
tridiagonales).

Este módulo es la pieza que conecta la UC2 ("sistemas lineales AX = b")
con la interpolación: el spline cúbico natural requiere resolver un
sistema tridiagonal para hallar las segundas derivadas en los nodos.

El algoritmo de Thomas tiene complejidad O(n), frente a O(n^3) de la
eliminación gaussiana general, porque aprovecha que la matriz solo tiene
tres diagonales no nulas.
"""

from __future__ import annotations

import numpy as np


def resolver_tridiagonal(a, b, c, d):
    """Resuelve un sistema tridiagonal A x = d por el algoritmo de Thomas.

    La matriz A (n x n) queda descrita por sus tres diagonales:

        | b0 c0  0  ...        |   | x0 |   | d0 |
        | a1 b1 c1  0 ...      |   | x1 |   | d1 |
        |  0 a2 b2 c2 ...      | * | .. | = | .. |
        |          ...         |   |    |   |    |
        |        a_{n-1} b_{n-1}|  |x_{n-1}| |d_{n-1}|

    Parámetros
    ----------
    a : array (n,)  subdiagonal. a[0] se ignora (no existe).
    b : array (n,)  diagonal principal.
    c : array (n,)  superdiagonal. c[n-1] se ignora (no existe).
    d : array (n,)  término independiente.

    Devuelve
    --------
    x : array (n,)  solución del sistema.

    Notas
    -----
    Implementación propia (no usa np.linalg.solve). Se valida contra
    SciPy en las pruebas. Lanza ZeroDivisionError implícito si encuentra
    un pivote nulo; para los sistemas de spline natural los pivotes son
    siempre estrictamente positivos (matriz diagonalmente dominante).
    """
    a = np.asarray(a, dtype=float).copy()
    b = np.asarray(b, dtype=float).copy()
    c = np.asarray(c, dtype=float).copy()
    d = np.asarray(d, dtype=float).copy()

    n = len(d)
    if not (len(a) == len(b) == len(c) == n):
        raise ValueError("a, b, c y d deben tener la misma longitud.")
    if n == 0:
        return np.array([], dtype=float)

    # --- Eliminación hacia adelante (barrido directo) ---
    cp = np.zeros(n)  # superdiagonal modificada
    dp = np.zeros(n)  # término independiente modificado

    if b[0] == 0.0:
        raise ValueError("Pivote nulo en la primera fila; sistema mal condicionado.")
    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]

    for i in range(1, n):
        denom = b[i] - a[i] * cp[i - 1]
        if denom == 0.0:
            raise ValueError(f"Pivote nulo en la fila {i}; sistema singular.")
        cp[i] = c[i] / denom
        dp[i] = (d[i] - a[i] * dp[i - 1]) / denom

    # --- Sustitución hacia atrás ---
    x = np.zeros(n)
    x[-1] = dp[-1]
    for i in range(n - 2, -1, -1):
        x[i] = dp[i] - cp[i] * x[i + 1]

    return x
