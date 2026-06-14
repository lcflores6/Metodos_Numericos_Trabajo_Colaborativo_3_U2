"""
benchmark.py
------------
Medición de costo computacional (pregunta de investigación 2): tiempo de
ejecución en milisegundos y memoria. Incluye también utilidades para
convertir entre rangos de imagen.

El tiempo se mide repitiendo la operación y reportando estadísticas, ya
que una sola corrida es ruidosa. La memoria se estima con tracemalloc
(pico de asignación de Python durante la operación).
"""

from __future__ import annotations

import time
import tracemalloc
from statistics import mean, pstdev

import numpy as np


def a_uint8(imagen: np.ndarray) -> np.ndarray:
    """Recorta al rango [0, 255] y convierte a uint8 para guardar/mostrar."""
    return np.clip(np.round(imagen), 0, 255).astype(np.uint8)


def medir_tiempo(funcion, *args, repeticiones: int = 5, calentamiento: int = 1,
                 **kwargs):
    """Mide el tiempo de `funcion(*args, **kwargs)` en milisegundos.

    Devuelve (resultado, dict_estadisticas) donde el dict incluye media,
    desviación y mínimo en ms sobre `repeticiones` corridas.
    """
    for _ in range(max(0, calentamiento)):
        funcion(*args, **kwargs)

    tiempos_ms = []
    resultado = None
    for _ in range(repeticiones):
        t0 = time.perf_counter()
        resultado = funcion(*args, **kwargs)
        t1 = time.perf_counter()
        tiempos_ms.append((t1 - t0) * 1000.0)

    stats = {
        "ms_media": mean(tiempos_ms),
        "ms_desv": pstdev(tiempos_ms) if len(tiempos_ms) > 1 else 0.0,
        "ms_min": min(tiempos_ms),
        "repeticiones": repeticiones,
    }
    return resultado, stats


def medir_memoria(funcion, *args, **kwargs):
    """Mide el pico de memoria (MB) asignado por Python durante la llamada."""
    tracemalloc.start()
    resultado = funcion(*args, **kwargs)
    _, pico = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return resultado, {"mem_pico_mb": pico / (1024 * 1024)}
