from typing import Optional
import numpy as np

class KalmanFilter:
    # Modelo de velocidad constante, independiente por componente. Estado por componente: (valor, velocidad)
    def __init__(self, dimension: int, aceleracion: float, ruido_medida: float, angular: bool = False):
        # aceleracion: desviación de la aceleración no modelada (unidades/s²); ruido_medida: desviación de la medida
        self.dimension = dimension
        self.q = aceleracion ** 2
        self.r = ruido_medida ** 2
        self.angular = angular  # Ángulos en grados: la innovación se lleva a [-180, 180)
        self.x: Optional[np.ndarray] = None
        self.p: Optional[np.ndarray] = None

    def reset(self):
        self.x = self.p = None

    @property
    def iniciado(self) -> bool:
        return self.x is not None

    def predict(self, dt: float) -> Optional[np.ndarray]:
        if self.x is None:
            return None
        f = np.array([[1.0, dt], [0.0, 1.0]])
        # Ruido de proceso de una aceleración aleatoria constante durante dt
        q = self.q * np.array([[dt ** 4 / 4, dt ** 3 / 2], [dt ** 3 / 2, dt ** 2]])
        self.x = self.x @ f.T
        self.p = f @ self.p @ f.T + q
        return self.x[:, 0].copy()

    def update(self, medida: np.ndarray) -> np.ndarray:
        medida = np.asarray(medida, dtype=np.float64)
        if self.x is None:
            self.x = np.stack([medida, np.zeros(self.dimension)], axis=1)
            self.p = np.tile(np.diag([self.r, self.r * 100]), (self.dimension, 1, 1))
            return medida.copy()

        # Solo se mide el valor (H = [1, 0])
        innovacion = medida - self.x[:, 0]
        if self.angular:
            innovacion = (innovacion + 180.0) % 360.0 - 180.0
        s = self.p[:, 0, 0] + self.r
        k = self.p[:, :, 0] / s[:, None]
        self.x = self.x + k * innovacion[:, None]
        self.p = self.p - k[:, :, None] * self.p[:, None, 0, :]
        return self.x[:, 0].copy()
