"""
validaciones.py
---------------
Validaciones de entrada para el escalado de imágenes. Responde a la
consigna del equipo: "qué tipo de imágenes se pueden reescalar y demás
validaciones".

Filosofía: fallar temprano y con un mensaje claro. Antes de gastar
tiempo de cómputo, comprobamos que la imagen y los parámetros son
válidos. Cada validación lanza una excepción específica con un texto
explicativo, lo que facilita las pruebas y el informe.
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image

# Formatos de archivo que aceptamos abrir.
FORMATOS_SOPORTADOS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Límite de seguridad para no agotar la RAM con imágenes gigantes.
MAX_PIXELES = 64_000_000           # ~64 megapíxeles (p. ej. 8000 x 8000)

# Tamaño mínimo: el spline cúbico natural necesita al menos 3 nodos
# por eje; pedimos 4 para tener margen y bordes razonables.
MIN_LADO = 4


class ErrorValidacionImagen(ValueError):
    """Excepción propia para entradas inválidas del escalador."""


def validar_extension(ruta: str) -> str:
    """Comprueba que la extensión del archivo está soportada."""
    if not isinstance(ruta, str) or not ruta:
        raise ErrorValidacionImagen("La ruta de la imagen debe ser un texto no vacío.")
    if not os.path.exists(ruta):
        raise ErrorValidacionImagen(f"No se encontró el archivo: {ruta}")
    ext = os.path.splitext(ruta)[1].lower()
    if ext not in FORMATOS_SOPORTADOS:
        soportados = ", ".join(sorted(FORMATOS_SOPORTADOS))
        raise ErrorValidacionImagen(
            f"Formato '{ext}' no soportado. Use uno de: {soportados}."
        )
    return ext


def validar_arreglo_imagen(img: np.ndarray) -> np.ndarray:
    """Valida un arreglo NumPy como imagen lista para reescalar.

    Acepta:
      * Escala de grises: forma (alto, ancho).
      * Color: forma (alto, ancho, canales) con 3 (RGB) o 4 (RGBA) canales.

    Comprueba tamaño mínimo, ausencia de NaN/Inf y límite de píxeles.
    Devuelve el arreglo en float64 para el cálculo interno.
    """
    if not isinstance(img, np.ndarray):
        raise ErrorValidacionImagen("La imagen debe ser un arreglo de NumPy.")

    if img.ndim not in (2, 3):
        raise ErrorValidacionImagen(
            f"La imagen debe ser 2D (gris) o 3D (color); recibí {img.ndim} dimensiones."
        )

    if img.ndim == 3 and img.shape[2] not in (3, 4):
        raise ErrorValidacionImagen(
            f"Una imagen a color debe tener 3 (RGB) o 4 (RGBA) canales; "
            f"recibí {img.shape[2]}."
        )

    alto, ancho = img.shape[0], img.shape[1]
    if alto < MIN_LADO or ancho < MIN_LADO:
        raise ErrorValidacionImagen(
            f"La imagen es demasiado pequeña ({alto}x{ancho}). "
            f"Cada lado debe tener al menos {MIN_LADO} píxeles."
        )

    if alto * ancho > MAX_PIXELES:
        raise ErrorValidacionImagen(
            f"La imagen excede el límite de {MAX_PIXELES} píxeles "
            f"({alto}x{ancho}). Reduzca su tamaño antes de procesar."
        )

    arr = img.astype(np.float64)
    if not np.all(np.isfinite(arr)):
        raise ErrorValidacionImagen("La imagen contiene valores NaN o infinitos.")

    return arr


def validar_factor(factor) -> float:
    """Valida el factor de escala (debe ser un número positivo finito)."""
    try:
        f = float(factor)
    except (TypeError, ValueError):
        raise ErrorValidacionImagen("El factor de escala debe ser numérico.")
    if not np.isfinite(f):
        raise ErrorValidacionImagen("El factor de escala debe ser finito.")
    if f <= 0:
        raise ErrorValidacionImagen("El factor de escala debe ser mayor que 0.")
    return f


def validar_dimensiones_salida(alto_out: int, ancho_out: int) -> None:
    """Comprueba que el tamaño de salida sigue siendo utilizable."""
    if alto_out < MIN_LADO or ancho_out < MIN_LADO:
        raise ErrorValidacionImagen(
            f"El factor produce una imagen demasiado pequeña "
            f"({alto_out}x{ancho_out}). Use un factor mayor."
        )
    if alto_out * ancho_out > MAX_PIXELES:
        raise ErrorValidacionImagen(
            f"El factor produce una imagen demasiado grande "
            f"({alto_out}x{ancho_out}), supera {MAX_PIXELES} píxeles."
        )


def cargar_imagen(ruta: str) -> np.ndarray:
    """Carga una imagen desde disco aplicando todas las validaciones.

    Devuelve un arreglo float64 ya verificado. No altera el archivo.
    """
    validar_extension(ruta)
    try:
        with Image.open(ruta) as im:
            im.load()
            arr = np.asarray(im)
    except Exception as exc:  # noqa: BLE001  (queremos un mensaje uniforme)
        raise ErrorValidacionImagen(
            f"No se pudo abrir la imagen (¿archivo corrupto?): {exc}"
        )
    return validar_arreglo_imagen(arr)
