from typing import List, Optional, Tuple
import numpy as np

from vision.filtros import sobel

def muestreo_bilineal(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    h, w = img.shape
    x = np.clip(x, 0, w - 1.001)
    y = np.clip(y, 0, h - 1.001)
    x0 = x.astype(np.int32)  # x >= 0, truncar equivale a floor
    y0 = y.astype(np.int32)
    ax = x - x0
    ay = y - y0

    # Indexación plana: más rápida que la indexación 2D
    idx = y0 * w + x0
    plano = img.ravel()
    sup_izq, sup_der = plano.take(idx), plano.take(idx + 1)
    inf_izq, inf_der = plano.take(idx + w), plano.take(idx + w + 1)
    superior = sup_izq + ax * (sup_der - sup_izq)
    inferior = inf_izq + ax * (inf_der - inf_izq)
    return superior + ay * (inferior - superior)

def gradientes_piramide(piramide: List[np.ndarray]) -> List[Tuple[np.ndarray, np.ndarray]]:
    return [sobel(nivel) for nivel in piramide]

def lucas_kanade_piramidal(
    piramide_ant: List[np.ndarray],
    piramide_sig: List[np.ndarray],
    puntos: np.ndarray,
    radio: int = 4,
    iteraciones: int = 10,
    eps: float = 0.01,
    min_autovalor: float = 1.0,
    gradientes_ant: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None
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
    valido = np.ones(n, dtype=bool)

    for nivel in range(len(piramide_ant) - 1, -1, -1):
        p = puntos / (2.0 ** nivel)
        img_i, img_j = piramide_ant[nivel], piramide_sig[nivel]
        gx, gy = gradientes_ant[nivel]

        xs = p[:, :1] + dx
        ys = p[:, 1:] + dy
        ix = muestreo_bilineal(gx, xs, ys)
        iy = muestreo_bilineal(gy, xs, ys)
        iw = muestreo_bilineal(img_i, xs, ys)

        gxx = (ix * ix).sum(1)
        gyy = (iy * iy).sum(1)
        gxy = (ix * iy).sum(1)
        det = gxx * gyy - gxy ** 2
        det_seguro = np.where(np.abs(det) < 1e-9, 1e-9, det)

        v = np.zeros_like(g)
        for _ in range(iteraciones):
            jw = muestreo_bilineal(img_j, xs + (g[:, :1] + v[:, :1]), ys + (g[:, 1:] + v[:, 1:]))
            it = iw - jw
            bx = (it * ix).sum(1)
            by = (it * iy).sum(1)
            eta = np.stack([(gyy * bx - gxy * by) / det_seguro, (gxx * by - gxy * bx) / det_seguro], axis=1)
            v += eta
            if np.max(np.abs(eta)) < eps:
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
