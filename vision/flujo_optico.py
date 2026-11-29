from typing import List, Optional, Tuple
import numpy as np

from vision.filtros import sobel

def muestreo_bilineal(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    # img puede ser (h, w) o (h, w, canales); con canales devuelve (..., canales)
    h, w = img.shape[:2]
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0 = x.astype(np.int32)  # x >= 0, truncar equivale a floor
    y0 = y.astype(np.int32)
    ax = x - x0
    ay = y - y0

    # Indexación plana: más rápida que la indexación 2D
    idx = y0 * w + x0
    plano = img.reshape(h * w, -1)
    if img.ndim == 3:
        ax, ay = ax[..., None], ay[..., None]
    else:
        plano = plano[:, 0]
    sup_izq, sup_der = plano.take(idx, axis=0), plano.take(idx + 1, axis=0)
    inf_izq, inf_der = plano.take(idx + w, axis=0), plano.take(idx + w + 1, axis=0)
    superior = sup_izq + ax * (sup_der - sup_izq)
    inferior = inf_izq + ax * (inf_der - inf_izq)
    return superior + ay * (inferior - superior)

def gradientes_piramide(piramide: List[np.ndarray]) -> List[np.ndarray]:
    # Por nivel: imagen, gx y gy apilados para muestrearlos en una sola pasada
    return [np.dstack((nivel, *sobel(nivel))) for nivel in piramide]

def lucas_kanade_piramidal(
    piramide_ant: List[np.ndarray],
    piramide_sig: List[np.ndarray],
    puntos: np.ndarray,
    radio: int = 4,
    iteraciones: int = 10,
    eps: float = 0.03,
    min_autovalor: float = 1.0,
    gradientes_ant: Optional[List[np.ndarray]] = None,
    estimacion: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    # Devuelve (puntos_nuevos, estado). Vectorizado sobre todos los puntos (Bouguet, 2001)
    n = len(puntos)
    if n == 0:
        return puntos.copy(), np.zeros(0, dtype=bool)
    if gradientes_ant is None:
        gradientes_ant = gradientes_piramide(piramide_ant)

    desp = np.arange(-radio, radio + 1, dtype=np.float32)
    dx, dy = (m.ravel() for m in np.meshgrid(desp, desp))
    n_ventana = dx.size

    g = np.zeros((n, 2), dtype=np.float32)  # Estimación propagada entre niveles
    if estimacion is not None:
        # Desplazamiento previsto (p. ej. la velocidad anterior): LK solo tiene que corregir el error
        g += np.asarray(estimacion, dtype=np.float32) / (2.0 ** (len(piramide_ant) - 1))
    valido = np.ones(n, dtype=bool)

    for nivel in range(len(piramide_ant) - 1, -1, -1):
        p = puntos / (2.0 ** nivel)
        img_j = piramide_sig[nivel]

        xs = p[:, :1] + dx
        ys = p[:, 1:] + dy
        plantilla = muestreo_bilineal(gradientes_ant[nivel], xs, ys)
        iw, ix, iy = plantilla[..., 0], plantilla[..., 1], plantilla[..., 2]

        gxx = (ix * ix).sum(1)
        gyy = (iy * iy).sum(1)
        gxy = (ix * iy).sum(1)
        det = gxx * gyy - gxy ** 2
        det_seguro = np.where(np.abs(det) < 1e-9, 1e-9, det)

        v = np.zeros_like(g)
        activos = np.arange(n)
        for _ in range(iteraciones):
            # Solo se siguen iterando los puntos que no han convergido
            pos = g[activos] + v[activos]
            jw = muestreo_bilineal(img_j, xs[activos] + pos[:, :1], ys[activos] + pos[:, 1:])
            it = iw[activos] - jw
            bx = (it * ix[activos]).sum(1)
            by = (it * iy[activos]).sum(1)
            d = det_seguro[activos]
            eta = np.stack([(gyy[activos] * bx - gxy[activos] * by) / d,
                            (gxx[activos] * by - gxy[activos] * bx) / d], axis=1)
            v[activos] += eta
            activos = activos[np.abs(eta).max(1) >= eps]
            if len(activos) == 0:
                break

        if nivel == 0:
            g = g + v
            # Ventanas sin textura suficiente no se pueden seguir
            autovalor_min = ((gxx + gyy) - np.sqrt((gxx - gyy) ** 2 + 4 * gxy ** 2)) / (2 * n_ventana)
            valido &= autovalor_min > min_autovalor
        else:
            g = 2 * (g + v)

    nuevos = puntos + g
    h, w = piramide_sig[0].shape
    valido &= (nuevos[:, 0] >= 0) & (nuevos[:, 0] <= w - 1) & (nuevos[:, 1] >= 0) & (nuevos[:, 1] <= h - 1)
    valido &= np.isfinite(nuevos).all(1)
    return nuevos.astype(np.float32), valido
