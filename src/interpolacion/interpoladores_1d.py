"""
interpoladores_1d.py
--------------------
Interpoladores unidimensionales implementados DESDE CERO:

  * InterpoladorLineal      -> interpolación lineal por tramos.
  * SplineCubicoNatural     -> spline cúbico con frontera natural,
                               resuelto vía sistema tridiagonal A x = b.

El escalado 2D de imágenes (módulo escalado.py) aplica estos
interpoladores de forma separable: primero sobre las filas y luego
sobre las columnas. Trabajar en 1D mantiene el código simple y permite
validar cada método contra su referencia de SciPy/NumPy.
"""

from __future__ import annotations

import numpy as np

from .algebra import resolver_tridiagonal


class InterpoladorLineal:
    """Interpolación lineal por tramos sobre nodos x crecientes.

    Para un punto de consulta xq dentro de [x_i, x_{i+1}]:

        y(xq) = y_i + (y_{i+1} - y_i) * (xq - x_i) / (x_{i+1} - x_i)

    Fuera del rango se aplica extrapolación de borde (clamp): se usa el
    valor del extremo más cercano. Esto evita valores absurdos al
    reescalar en los bordes de la imagen.
    """

    def __init__(self, x, y):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        if self.x.ndim != 1 or self.y.ndim != 1:
            raise ValueError("x e y deben ser vectores 1D.")
        if len(self.x) != len(self.y):
            raise ValueError("x e y deben tener la misma longitud.")
        if len(self.x) < 2:
            raise ValueError("Se requieren al menos 2 nodos para interpolar.")
        if np.any(np.diff(self.x) <= 0):
            raise ValueError("Los nodos x deben ser estrictamente crecientes.")

    def __call__(self, xq):
        xq = np.asarray(xq, dtype=float)
        # np.searchsorted localiza el tramo; se acota a indices validos.
        idx = np.searchsorted(self.x, xq, side="right") - 1
        idx = np.clip(idx, 0, len(self.x) - 2)

        x0 = self.x[idx]
        x1 = self.x[idx + 1]
        y0 = self.y[idx]
        y1 = self.y[idx + 1]

        t = (xq - x0) / (x1 - x0)
        # clamp para extrapolacion de borde
        t = np.clip(t, 0.0, 1.0)
        return y0 + (y1 - y0) * t


class SplineCubicoNatural:
    """Spline cúbico natural construido resolviendo A m = d (tridiagonal).

    Sea h_i = x_{i+1} - x_i. Las segundas derivadas m_i en los nodos
    interiores satisfacen, para i = 1 .. n-1:

        h_{i-1} m_{i-1} + 2(h_{i-1}+h_i) m_i + h_i m_{i+1}
            = 6[ (y_{i+1}-y_i)/h_i - (y_i-y_{i-1})/h_{i-1} ]

    con la condición de frontera natural m_0 = m_n = 0. El sistema
    resultante es tridiagonal y se resuelve con el algoritmo de Thomas
    (módulo algebra.py). En cada tramo [x_i, x_{i+1}] el spline es:

        S(x) = m_i (x_{i+1}-x)^3 / (6 h_i) + m_{i+1}(x-x_i)^3 / (6 h_i)
               + (y_i/h_i - m_i h_i/6)(x_{i+1}-x)
               + (y_{i+1}/h_i - m_{i+1} h_i/6)(x-x_i)
    """

    def __init__(self, x, y):
        self.x = np.asarray(x, dtype=float)
        self.y = np.asarray(y, dtype=float)
        if self.x.ndim != 1 or self.y.ndim != 1:
            raise ValueError("x e y deben ser vectores 1D.")
        if len(self.x) != len(self.y):
            raise ValueError("x e y deben tener la misma longitud.")
        if len(self.x) < 3:
            raise ValueError("El spline cúbico natural requiere al menos 3 nodos.")
        if np.any(np.diff(self.x) <= 0):
            raise ValueError("Los nodos x deben ser estrictamente crecientes.")

        self.m = self._segundas_derivadas()

    def _segundas_derivadas(self):
        x, y = self.x, self.y
        n = len(x) - 1                # número de tramos
        h = np.diff(x)                # h[i] = x[i+1]-x[i], longitud n

        # Sistema para las incógnitas interiores m_1 .. m_{n-1}
        # (m_0 = m_n = 0 por frontera natural).
        interiores = n - 1
        if interiores <= 0:
            # Solo 2 nodos: el spline natural degenera en recta -> m = 0.
            return np.zeros(len(x))

        sub = np.zeros(interiores)    # subdiagonal a
        dia = np.zeros(interiores)    # diagonal b
        sup = np.zeros(interiores)    # superdiagonal c
        rhs = np.zeros(interiores)    # término independiente d

        for k in range(interiores):
            i = k + 1                 # índice real del nodo interior
            sub[k] = h[i - 1]
            dia[k] = 2.0 * (h[i - 1] + h[i])
            sup[k] = h[i]
            rhs[k] = 6.0 * ((y[i + 1] - y[i]) / h[i]
                            - (y[i] - y[i - 1]) / h[i - 1])

        m_interior = resolver_tridiagonal(sub, dia, sup, rhs)

        m = np.zeros(len(x))
        m[1:-1] = m_interior          # m_0 y m_n quedan en 0 (natural)
        return m

    def __call__(self, xq):
        xq = np.asarray(xq, dtype=float)
        x, y, m = self.x, self.y, self.m

        idx = np.searchsorted(x, xq, side="right") - 1
        idx = np.clip(idx, 0, len(x) - 2)

        xi = x[idx]
        xi1 = x[idx + 1]
        hi = xi1 - xi
        yi = y[idx]
        yi1 = y[idx + 1]
        mi = m[idx]
        mi1 = m[idx + 1]

        # Para extrapolación de borde, acotamos el punto al rango del tramo.
        xc = np.clip(xq, xi, xi1)
        A = (xi1 - xc)
        B = (xc - xi)

        return (mi * A**3 / (6.0 * hi)
                + mi1 * B**3 / (6.0 * hi)
                + (yi / hi - mi * hi / 6.0) * A
                + (yi1 / hi - mi1 * hi / 6.0) * B)
