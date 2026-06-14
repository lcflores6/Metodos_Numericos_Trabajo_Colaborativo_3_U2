"""
metricas.py
-----------
Métricas para comparar la imagen reescalada-reconstruida contra la
original (ground truth). Cubren los índices de la pregunta de
investigación 1:

  * RMSE  -> error cuadrático medio raíz (error numérico puro).
  * PSNR  -> relación señal a ruido pico, en decibelios.
  * SSIM  -> índice de similitud estructural (calidad percibida).

RMSE y PSNR se implementan desde cero. SSIM se calcula con su forma
global estándar; se valida contra scikit-image en las pruebas.
"""

from __future__ import annotations

import numpy as np


def _preparar(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Las imágenes deben tener igual forma: {a.shape} vs {b.shape}.")
    return a, b


def rmse(original, reconstruida):
    """Raíz del error cuadrático medio."""
    a, b = _preparar(original, reconstruida)
    return float(np.sqrt(np.mean((a - b) ** 2)))


def psnr(original, reconstruida, rango=255.0):
    """Relación señal a ruido pico (dB).

    `rango` es el valor máximo posible del píxel (255 para uint8).
    Si las imágenes son idénticas devuelve infinito.
    """
    a, b = _preparar(original, reconstruida)
    mse = np.mean((a - b) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10((rango ** 2) / mse))


def ssim(original, reconstruida, rango=255.0):
    """Índice de similitud estructural global (un solo bloque).

    Usa la formulación de Wang et al. (2004) con las constantes de
    estabilidad C1 y C2 estándar:

        SSIM = (2 mu_x mu_y + C1)(2 sigma_xy + C2)
               -------------------------------------
               (mu_x^2 + mu_y^2 + C1)(sigma_x^2 + sigma_y^2 + C2)

    Para imágenes a color se promedia el SSIM de cada canal.
    """
    a, b = _preparar(original, reconstruida)

    if a.ndim == 3:
        return float(np.mean([
            ssim(a[..., c], b[..., c], rango) for c in range(a.shape[2])
        ]))

    K1, K2 = 0.01, 0.03
    C1 = (K1 * rango) ** 2
    C2 = (K2 * rango) ** 2

    mu_x = a.mean()
    mu_y = b.mean()
    var_x = a.var()
    var_y = b.var()
    cov_xy = ((a - mu_x) * (b - mu_y)).mean()

    numerador = (2 * mu_x * mu_y + C1) * (2 * cov_xy + C2)
    denominador = (mu_x ** 2 + mu_y ** 2 + C1) * (var_x + var_y + C2)
    return float(numerador / denominador)


def reporte_metricas(original, reconstruida, rango=255.0):
    """Devuelve un diccionario con las tres métricas de calidad."""
    return {
        "rmse": rmse(original, reconstruida, ),
        "psnr_db": psnr(original, reconstruida, rango),
        "ssim": ssim(original, reconstruida, rango),
    }
