# Métodos Numéricos — Trabajo Colaborativo (UC2)
## Escalado de imágenes: interpolación bilineal vs. splines cúbicos

Implementación **desde cero** de dos métodos de interpolación para
reescalar imágenes digitales, con validación contra las funciones de
referencia de SciPy/NumPy. Une los dos ejes de la UC2: el spline cúbico
se resuelve mediante un **sistema lineal tridiagonal A·x = b**
(algoritmo de Thomas), implementado también desde cero.

---

### Estructura del proyecto

```
src/interpolacion/
  algebra.py            # Solver tridiagonal (Thomas) — sistemas A x = b
  interpoladores_1d.py  # Interpolación lineal y spline cúbico natural (1D)
  escalado.py           # Escalado 2D separable (filas y columnas)
  validaciones.py       # Validaciones de entrada (formato, tamaño, NaN, factor)
  metricas.py           # RMSE, PSNR, SSIM
  benchmark.py          # Medición de tiempo (ms) y memoria (MB)
tests/                  # Pruebas: validación contra SciPy/NumPy/skimage
demo.py                 # Experimento de extremo a extremo (tabla de resultados)
requirements.txt
```

### Instalación

```bash
pip install -r requirements.txt
```

### Cómo ejecutar

Experimento completo (genera la tabla de calidad y costo):

```bash
PYTHONPATH=src python3 demo.py
```

Pruebas de validación (deben pasar todas):

```bash
PYTHONPATH=src python3 -m pytest tests/ -v
```

### Uso básico

```python
from interpolacion import cargar_imagen, escalar_imagen, a_uint8, reporte_metricas

img = cargar_imagen("datos/foto.png")              # valida formato y contenido
grande = escalar_imagen(img, factor=2.0, metodo="bicubico")
chico  = escalar_imagen(img, tamano=(64, 64), metodo="bilineal")

# guardar resultado
from PIL import Image
Image.fromarray(a_uint8(grande)).save("resultados/foto_2x.png")
```

### Validaciones de entrada

El escalador rechaza, con un mensaje claro, entradas que no se pueden
procesar:

- Formatos no soportados (solo `.png .jpg .jpeg .bmp .tif .tiff`).
- Archivos inexistentes o corruptos.
- Arreglos que no sean 2D (gris) o 3D con 3/4 canales (RGB/RGBA).
- Imágenes con menos de 4 píxeles por lado (mínimo para el spline cúbico).
- Imágenes con valores `NaN` o infinitos.
- Factores de escala nulos, negativos o no finitos.
- Tamaños de salida demasiado pequeños o demasiado grandes.

### Correspondencia con la rúbrica

| Criterio de la rúbrica            | Dónde se cubre                                  |
|-----------------------------------|-------------------------------------------------|
| Algoritmo propio (no solo librería) | `algebra.py`, `interpoladores_1d.py`, `escalado.py` |
| Validación contra librería        | `tests/` (residuo ≈ 1e-13 vs SciPy)             |
| Reproducibilidad / pruebas        | `tests/` + `demo.py` + este README              |
| Análisis (error, tiempo)          | `metricas.py`, `benchmark.py`, salida de `demo.py` |

### Notas técnicas

- **Spline cúbico natural**: frontera `m_0 = m_n = 0`; coincide con
  `scipy.interpolate.CubicSpline(bc_type="natural")` a precisión de máquina.
- **Escalado 2D separable**: se interpola por filas y luego por columnas,
  lo que es equivalente al esquema bilineal/bicúbico de tensor-producto.
- **Convención de coordenadas**: `x_in(k) = k·(N-1)/(M-1)`, de modo que
  los extremos del eje se mapean exactamente.
