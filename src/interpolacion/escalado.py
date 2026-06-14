"""
escalado.py
-----------
Escalado (redimensionamiento) de imágenes 2D mediante interpolación
separable: se interpola primero a lo largo de las filas (eje horizontal)
y luego a lo largo de las columnas (eje vertical), reutilizando los
interpoladores 1D implementados desde cero.

Métodos disponibles:
  * "bilineal"  -> interpolación lineal en cada eje (bilineal en 2D).
  * "bicubico"  -> spline cúbico natural en cada eje (bicúbico en 2D).

Convención de coordenadas
-------------------------
Para escalar un eje de longitud N a longitud M (M >= 2) mapeamos el
índice de salida k a la coordenada de entrada:

        x_in(k) = k * (N - 1) / (M - 1)

Así los extremos coinciden exactamente (0 -> 0, M-1 -> N-1), lo que evita
sesgos en los bordes y hace el resultado fácil de validar.
"""

from __future__ import annotations

import numpy as np

from .interpoladores_1d import InterpoladorLineal, SplineCubicoNatural
from .validaciones import (
    validar_arreglo_imagen,
    validar_dimensiones_salida,
    validar_factor,
)

_INTERPOLADORES = {
    "bilineal": InterpoladorLineal,
    "bicubico": SplineCubicoNatural,
}


def _coordenadas_salida(n_in: int, n_out: int) -> np.ndarray:
    """Coordenadas de entrada correspondientes a cada píxel de salida."""
    if n_out == 1:
        return np.array([0.0])
    return np.arange(n_out, dtype=float) * (n_in - 1) / (n_out - 1)


def _interpolar_eje(matriz: np.ndarray, n_out: int, Interpolador) -> np.ndarray:
    """Interpola cada fila de `matriz` (2D) a `n_out` columnas.

    Se construye un interpolador por fila usando como nodos los índices
    0..n_in-1 y se evalúa en las coordenadas de salida.
    """
    n_filas, n_in = matriz.shape
    x_nodos = np.arange(n_in, dtype=float)
    x_query = _coordenadas_salida(n_in, n_out)

    salida = np.empty((n_filas, n_out), dtype=np.float64)
    for f in range(n_filas):
        interp = Interpolador(x_nodos, matriz[f])
        salida[f] = interp(x_query)
    return salida


def _escalar_canal(canal: np.ndarray, alto_out: int, ancho_out: int,
                   Interpolador) -> np.ndarray:
    """Escala un único canal 2D a (alto_out, ancho_out)."""
    # Paso 1: interpolar a lo ancho (filas).
    tmp = _interpolar_eje(canal, ancho_out, Interpolador)
    # Paso 2: interpolar a lo alto (columnas) -> trabajamos sobre la transpuesta.
    tmp = _interpolar_eje(tmp.T, alto_out, Interpolador).T
    return tmp


def escalar_imagen(imagen: np.ndarray, factor=None, *, tamano=None,
                   metodo: str = "bicubico") -> np.ndarray:
    """Reescala una imagen con el método indicado.

    Parámetros
    ----------
    imagen : np.ndarray
        Imagen 2D (gris) o 3D (color). Se valida internamente.
    factor : float, opcional
        Factor de escala uniforme (>0). Excluyente con `tamano`.
    tamano : tuple(int, int), opcional
        Tamaño de salida (alto, ancho). Excluyente con `factor`.
    metodo : {"bilineal", "bicubico"}
        Interpolador a utilizar.

    Devuelve
    --------
    np.ndarray float64 con la imagen reescalada (sin recortar rango).
    Para guardar como imagen use utilidades.a_uint8().
    """
    if metodo not in _INTERPOLADORES:
        raise ValueError(
            f"Método '{metodo}' no válido. Use 'bilineal' o 'bicubico'."
        )
    if (factor is None) == (tamano is None):
        raise ValueError("Especifique exactamente uno: 'factor' o 'tamano'.")

    arr = validar_arreglo_imagen(imagen)
    alto_in, ancho_in = arr.shape[0], arr.shape[1]

    if factor is not None:
        f = validar_factor(factor)
        alto_out = max(1, int(round(alto_in * f)))
        ancho_out = max(1, int(round(ancho_in * f)))
    else:
        alto_out, ancho_out = int(tamano[0]), int(tamano[1])

    validar_dimensiones_salida(alto_out, ancho_out)
    Interpolador = _INTERPOLADORES[metodo]

    if arr.ndim == 2:
        return _escalar_canal(arr, alto_out, ancho_out, Interpolador)

    # Imagen a color: escalar cada canal por separado.
    n_canales = arr.shape[2]
    salida = np.empty((alto_out, ancho_out, n_canales), dtype=np.float64)
    for c in range(n_canales):
        salida[..., c] = _escalar_canal(arr[..., c], alto_out, ancho_out,
                                        Interpolador)
    return salida
