import math
from typing import Tuple
import numpy as np

import config

# Cámara de MediaPipe (X derecha de la imagen, Y arriba, la cara en Z negativa) a Unity
# (X derecha del usuario, Y arriba, Z hacia dentro de la pantalla). Invertir X cambia de mano derecha a izquierda.
CAMARA_A_UNITY = np.diag([-1.0, 1.0, 1.0])

def calcular_rotacion_cabeza(matriz: np.ndarray) -> Tuple[float, float, float]:
    # Devuelve (yaw, pitch, roll) en grados, compatible con Quaternion.Euler(pitch, yaw, roll) de Unity
    r = CAMARA_A_UNITY @ matriz[:3, :3] @ CAMARA_A_UNITY

    # Unity aplica R = Ry(yaw) * Rx(pitch) * Rz(roll)
    pitch = math.asin(float(np.clip(-r[1, 2], -1.0, 1.0)))
    yaw = math.atan2(r[0, 2], r[2, 2])
    roll = math.atan2(r[1, 0], r[1, 1])

    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)

def calcular_posicion_cabeza_matriz(
    matriz: np.ndarray,
    ancho_frame: int,
    alto_frame: int,
    fov_h_grados: float = config.FOV_H_GRADOS,
    fov_v_mediapipe_grados: float = config.FOV_V_MEDIAPIPE_GRADOS,
    offset_cam_y_cm: float = config.OFFSET_CAM_Y_CM
) -> Tuple[float, float, float]:
    # Misma convención que calcular_posicion_cabeza_cm: x derecha del usuario, y arriba, z distancia positiva
    tx, ty, tz = matriz[:3, 3]

    # MediaPipe supone su propia focal; con el tamaño de cara fijo solo Z escala con la focal real
    focal_real = (ancho_frame / 2.0) / math.tan(math.radians(fov_h_grados / 2.0))
    focal_mediapipe = (alto_frame / 2.0) / math.tan(math.radians(fov_v_mediapipe_grados / 2.0))

    posx = -tx
    posy = ty + offset_cam_y_cm  # La cámara está offset_cam_y_cm por encima del centro de la pantalla
    posz = -tz * focal_real / focal_mediapipe

    return float(posx), float(posy), float(posz)
