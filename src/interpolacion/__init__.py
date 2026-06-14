"""
Paquete `interpolacion`
=======================
Escalado de imágenes digitales mediante interpolación bilineal y splines
cúbicos, implementados desde cero, con validaciones de entrada y
comparación contra las funciones de referencia de SciPy/NumPy.

Proyecto Colaborativo — Métodos Numéricos, UC2.
"""

from .algebra import resolver_tridiagonal
from .interpoladores_1d import InterpoladorLineal, SplineCubicoNatural
from .escalado import escalar_imagen
from .metricas import rmse, psnr, ssim, reporte_metricas
from .benchmark import a_uint8, medir_tiempo, medir_memoria
from .validaciones import (
    ErrorValidacionImagen,
    cargar_imagen,
    validar_arreglo_imagen,
    validar_factor,
)

__all__ = [
    "resolver_tridiagonal",
    "InterpoladorLineal",
    "SplineCubicoNatural",
    "escalar_imagen",
    "rmse",
    "psnr",
    "ssim",
    "reporte_metricas",
    "a_uint8",
    "medir_tiempo",
    "medir_memoria",
    "ErrorValidacionImagen",
    "cargar_imagen",
    "validar_arreglo_imagen",
    "validar_factor",
]
