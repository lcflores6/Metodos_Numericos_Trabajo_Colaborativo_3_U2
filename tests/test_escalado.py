"""Pruebas del escalado 2D contra una referencia construida con SciPy.

La referencia replica la misma tubería separable (filas y luego
columnas) pero usando los interpoladores de SciPy. Si nuestra
implementación es correcta, las imágenes deben coincidir a precisión de
máquina.
"""

import numpy as np
import pytest
from scipy.interpolate import CubicSpline

from interpolacion.escalado import escalar_imagen


def _coords(n_in, n_out):
    if n_out == 1:
        return np.array([0.0])
    return np.arange(n_out, dtype=float) * (n_in - 1) / (n_out - 1)


def _ref_eje(matriz, n_out, hacer_interp):
    n_filas, n_in = matriz.shape
    x = np.arange(n_in, dtype=float)
    xq = _coords(n_in, n_out)
    out = np.empty((n_filas, n_out))
    for f in range(n_filas):
        out[f] = hacer_interp(x, matriz[f], xq)
    return out


def _ref_escalar(canal, alto_out, ancho_out, hacer_interp):
    tmp = _ref_eje(canal, ancho_out, hacer_interp)
    tmp = _ref_eje(tmp.T, alto_out, hacer_interp).T
    return tmp


def _interp_lineal(x, y, xq):
    return np.interp(xq, x, y)


def _interp_spline(x, y, xq):
    return CubicSpline(x, y, bc_type="natural")(xq)


@pytest.mark.parametrize("metodo,ref", [
    ("bilineal", _interp_lineal),
    ("bicubico", _interp_spline),
])
def test_escalado_gris_vs_scipy(metodo, ref):
    rng = np.random.default_rng(7)
    img = rng.uniform(0, 255, size=(20, 24))
    out_mio = escalar_imagen(img, tamano=(35, 40), metodo=metodo)
    out_ref = _ref_escalar(img, 35, 40, ref)
    assert np.allclose(out_mio, out_ref, atol=1e-9)


@pytest.mark.parametrize("metodo,ref", [
    ("bilineal", _interp_lineal),
    ("bicubico", _interp_spline),
])
def test_escalado_color_vs_scipy(metodo, ref):
    rng = np.random.default_rng(8)
    img = rng.uniform(0, 255, size=(16, 18, 3))
    out_mio = escalar_imagen(img, factor=1.5, metodo=metodo)
    alto_out = round(16 * 1.5)
    ancho_out = round(18 * 1.5)
    out_ref = np.stack([
        _ref_escalar(img[..., c], alto_out, ancho_out, ref)
        for c in range(3)
    ], axis=-1)
    assert np.allclose(out_mio, out_ref, atol=1e-9)


def test_escalado_factor_unitario_preserva():
    rng = np.random.default_rng(9)
    img = rng.uniform(0, 255, size=(10, 10))
    out = escalar_imagen(img, factor=1.0, metodo="bicubico")
    assert np.allclose(out, img, atol=1e-9)


def test_escalado_rechaza_metodo_invalido():
    img = np.zeros((10, 10))
    with pytest.raises(ValueError):
        escalar_imagen(img, factor=2.0, metodo="vecino")


def test_escalado_factor_y_tamano_excluyentes():
    img = np.zeros((10, 10))
    with pytest.raises(ValueError):
        escalar_imagen(img, factor=2.0, tamano=(20, 20))
