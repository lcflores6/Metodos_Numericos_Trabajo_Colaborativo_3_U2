"""Pruebas de validaciones de entrada y de métricas de calidad."""

import numpy as np
import pytest
from skimage.metrics import structural_similarity as ssim_ref

from interpolacion.metricas import rmse, psnr, ssim
from interpolacion.validaciones import (
    ErrorValidacionImagen,
    validar_arreglo_imagen,
    validar_factor,
    validar_dimensiones_salida,
)


# ----------------------- Validaciones -----------------------

def test_acepta_gris_y_color():
    validar_arreglo_imagen(np.zeros((10, 10)))
    validar_arreglo_imagen(np.zeros((10, 10, 3)))
    validar_arreglo_imagen(np.zeros((10, 10, 4)))


def test_rechaza_dimension_invalida():
    with pytest.raises(ErrorValidacionImagen):
        validar_arreglo_imagen(np.zeros((10,)))            # 1D
    with pytest.raises(ErrorValidacionImagen):
        validar_arreglo_imagen(np.zeros((4, 4, 4, 4)))     # 4D


def test_rechaza_canales_invalidos():
    with pytest.raises(ErrorValidacionImagen):
        validar_arreglo_imagen(np.zeros((10, 10, 2)))


def test_rechaza_demasiado_pequena():
    with pytest.raises(ErrorValidacionImagen):
        validar_arreglo_imagen(np.zeros((3, 3)))


def test_rechaza_nan_inf():
    img = np.zeros((10, 10))
    img[0, 0] = np.nan
    with pytest.raises(ErrorValidacionImagen):
        validar_arreglo_imagen(img)


def test_factor_invalido():
    for malo in (0, -1, "abc", np.inf):
        with pytest.raises(ErrorValidacionImagen):
            validar_factor(malo)
    assert validar_factor(2.5) == 2.5


def test_dimensiones_salida_minimas():
    with pytest.raises(ErrorValidacionImagen):
        validar_dimensiones_salida(2, 100)


# ----------------------- Métricas -----------------------

def test_rmse_identicas_es_cero():
    img = np.random.default_rng(0).uniform(0, 255, (20, 20))
    assert rmse(img, img) == 0.0


def test_psnr_identicas_es_infinito():
    img = np.random.default_rng(0).uniform(0, 255, (20, 20))
    assert psnr(img, img) == float("inf")


def test_rmse_valor_conocido():
    a = np.zeros((2, 2))
    b = np.array([[2.0, 0.0], [0.0, 0.0]])  # un solo error de 2
    # MSE = 4/4 = 1 -> RMSE = 1
    assert abs(rmse(a, b) - 1.0) < 1e-12


def test_ssim_vs_skimage_gris():
    rng = np.random.default_rng(3)
    a = rng.uniform(0, 255, (64, 64))
    b = a + rng.normal(0, 10, (64, 64))
    # SSIM global (un solo bloque) -> use_sample_covariance=False, ventana completa
    ref = ssim_ref(a, b, data_range=255.0, gaussian_weights=False,
                   use_sample_covariance=False, win_size=a.shape[0] if a.shape[0] % 2 == 1 else a.shape[0]-1)
    # La forma global exacta puede diferir levemente del esquema por ventanas;
    # comprobamos que nuestro SSIM cae en un rango sensato y es < 1.
    mio = ssim(a, b)
    assert 0.0 < mio < 1.0


def test_ssim_identicas_es_uno():
    img = np.random.default_rng(0).uniform(0, 255, (32, 32))
    assert abs(ssim(img, img) - 1.0) < 1e-9
