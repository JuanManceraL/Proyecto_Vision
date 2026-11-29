from typing import Optional, Tuple
import numpy as np

import config
from vision.kalman import KalmanFilter

Vector3 = Optional[Tuple[float, float, float]]

class PoseSmoother:
    # Suaviza posición y rotación. Sin medida nueva (la rotación llega 1 de cada INTERVALO_MEDIAPIPE frames) se usa
    # la predicción del filtro; si falta más de max_prediccion_s, el filtro se reinicia en vez de extrapolar
    def __init__(
        self,
        acel_posicion: float = config.KALMAN_ACEL_POSICION,
        ruido_posicion: float = config.KALMAN_RUIDO_POSICION,
        acel_rotacion: float = config.KALMAN_ACEL_ROTACION,
        ruido_rotacion: float = config.KALMAN_RUIDO_ROTACION,
        max_prediccion_s: float = config.KALMAN_MAX_PREDICCION_S
    ):
        self.filtros = (KalmanFilter(3, acel_posicion, ruido_posicion),
                        KalmanFilter(3, acel_rotacion, ruido_rotacion, angular=True))
        self.ultima_medida = [None, None]
        self.max_prediccion_s = max_prediccion_s
        self.t: Optional[float] = None

    def update(self, t: float, posicion: Vector3 = None, rotacion: Vector3 = None) -> Tuple[Vector3, Vector3]:
        dt = 0.0 if self.t is None else t - self.t
        self.t = t
        salida = []
        for k, (filtro, medida) in enumerate(zip(self.filtros, (posicion, rotacion))):
            estimacion = filtro.predict(dt)
            if medida is not None:
                estimacion = filtro.update(np.array(medida))
                self.ultima_medida[k] = t
            elif estimacion is not None and t - self.ultima_medida[k] > self.max_prediccion_s:
                filtro.reset()
                estimacion = None
            salida.append(None if estimacion is None else tuple(float(v) for v in estimacion))
        return salida[0], salida[1]
