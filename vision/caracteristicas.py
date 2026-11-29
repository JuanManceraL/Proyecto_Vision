from typing import Optional
import numpy as np

from vision.filtros import filtro_gaussiano, sobel

def respuesta_harris(img: np.ndarray, sigma: float = 1.0, k: float = 0.04) -> np.ndarray:
    gx, gy = sobel(img)

    # Tensor de estructura ponderado con una ventana Gaussiana
    sxx = filtro_gaussiano(gx * gx, sigma)
    syy = filtro_gaussiano(gy * gy, sigma)
    sxy = filtro_gaussiano(gx * gy, sigma)

    return sxx * syy - sxy ** 2 - k * (sxx + syy) ** 2

def maximos_locales(r: np.ndarray, radio: int = 1) -> np.ndarray:
    h, w = r.shape
    p = np.pad(r, radio, mode="constant", constant_values=-np.inf)
    maximo = np.full_like(r, -np.inf)
    for dy in range(2 * radio + 1):
        for dx in range(2 * radio + 1):
            maximo = np.maximum(maximo, p[dy:dy + h, dx:dx + w])
    return r >= maximo

def detectar_esquinas(
    img: np.ndarray,
    max_esquinas: int = 100,
    calidad: float = 0.01,
    distancia_min: float = 5.0,
    mascara: Optional[np.ndarray] = None,
    sigma: float = 1.0,
    k: float = 0.04
) -> np.ndarray:
    r = respuesta_harris(img, sigma, k)
    if r.max() <= 0:
        return np.zeros((0, 2), dtype=np.float32)

    candidatos = maximos_locales(r) & (r > calidad * r.max())
    if mascara is not None:
        candidatos &= mascara

    ys, xs = np.nonzero(candidatos)
    orden = np.argsort(-r[ys, xs])
    xs, ys = xs[orden], ys[orden]

    # Supresión por distancia mínima, de la respuesta más fuerte a la más débil
    elegidas = np.zeros((max_esquinas, 2), dtype=np.float32)
    n = 0
    d2_min = distancia_min ** 2
    for x, y in zip(xs, ys):
        if n and np.min((elegidas[:n, 0] - x) ** 2 + (elegidas[:n, 1] - y) ** 2) < d2_min:
            continue
        elegidas[n] = (x, y)
        n += 1
        if n == max_esquinas:
            break
    return elegidas[:n]
