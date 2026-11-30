from typing import Optional
import numpy as np

def bgr_a_ycrcb(img: np.ndarray) -> np.ndarray:
    img = img.astype(np.float32, copy=False)
    b, g, r = img[..., 0], img[..., 1], img[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    cr = (r - y) * 0.713 + 128.0
    cb = (b - y) * 0.564 + 128.0
    return np.stack([y, cr, cb], axis=-1)

class SkinModel:
    # Modelo Gaussiano de piel en (Cr, Cb) aprendido del propio usuario
    def __init__(self, umbral: float = 3.0):
        self.umbral = umbral
        self.media: Optional[np.ndarray] = None
        self.cov_inv: Optional[np.ndarray] = None

    def fit(self, ycrcb: np.ndarray):
        muestras = ycrcb[..., 1:].reshape(-1, 2)
        self.media = muestras.mean(0)
        cov = np.cov(muestras.T) + np.eye(2) * 1e-3  # Evita covarianza singular
        self.cov_inv = np.linalg.inv(cov)

    def distancia2(self, ycrcb: np.ndarray) -> np.ndarray:
        # Distancia de Mahalanobis al cuadrado al color de piel aprendido
        d = ycrcb[..., 1:] - self.media
        return np.einsum("...i,ij,...j->...", d, self.cov_inv, d)

    def segment(self, ycrcb: np.ndarray) -> np.ndarray:
        return self.distancia2(ycrcb) < self.umbral ** 2

    def update(self, ycrcb: np.ndarray, alfa: float, umbral: float) -> bool:
        # Promedio exponencial con muestras nuevas; las lejanas al modelo (fondo, pelo) no cuentan
        muestras = ycrcb[..., 1:][self.distancia2(ycrcb) < umbral ** 2]
        if len(muestras) < 20:
            return False
        # Solo se mueve el centro: un cambio de luz desplaza el color de la piel, pero no cambia su dispersión
        self.media = (1 - alfa) * self.media + alfa * muestras.mean(0)
        return True
