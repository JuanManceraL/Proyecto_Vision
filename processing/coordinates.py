import math
from typing import Tuple, Union
import config
from detectors.face_detector import FaceData
from detectors.head_pose_detector import HeadPoseData

def calcular_posicion_cabeza_cm(
    face: Union[FaceData, HeadPoseData],
    ancho_frame: int,
    alto_frame: int,
    constante_focal: float = config.CONSTANTE_FOCAL,
    fov_h_grados: float = config.FOV_H_GRADOS,
    offset_cam_y_cm: float = config.OFFSET_CAM_Y_CM,
    yaw_grados: float = 0.0
) -> Tuple[float, float, float]:
    # Distancia en píxeles entre ojos para estimar Z
    px0, py0 = face.ojo_izq_norm[0] * ancho_frame, face.ojo_izq_norm[1] * alto_frame
    px1, py1 = face.ojo_der_norm[0] * ancho_frame, face.ojo_der_norm[1] * alto_frame
    dist_ojos = max(math.dist((px0, py0), (px1, py1)), 1.0)  # Evita división por cero
    # Al girar la cabeza la distancia aparente entre ojos se reduce en cos(yaw)
    dist_ojos /= max(math.cos(math.radians(yaw_grados)), 0.5)
    posz = constante_focal / dist_ojos

    # Punto medio normalizado [0, 1]
    u = (face.ojo_izq_norm[0] + face.ojo_der_norm[0]) / 2.0
    v = (face.ojo_izq_norm[1] + face.ojo_der_norm[1]) / 2.0

    # Conversión a cm respecto al centro de la pantalla
    dx = -u + 0.5
    dy = -v + 1.0 #0.5 #dy = v - 0.5
    aspecto_cam = ancho_frame / alto_frame

    ancho_visible_cm = 2.0 * posz * math.tan(math.radians(fov_h_grados / 2.0))
    alto_visible_cm = ancho_visible_cm / aspecto_cam

    posx = dx * ancho_visible_cm
    posy = (dy * alto_visible_cm) - offset_cam_y_cm

    return posx, posy, posz

def calcular_posicion_cabeza_flujo(
    centro_px: Tuple[float, float],
    escala: float,
    z_inicial_cm: float,
    ancho_frame: int,
    alto_frame: int,
    fov_h_grados: float = config.FOV_H_GRADOS,
    offset_cam_y_cm: float = config.OFFSET_CAM_Y_CM
) -> Tuple[float, float, float]:
    # Pinhole: el tamaño aparente es inversamente proporcional a la distancia
    posz = z_inicial_cm / max(escala, 1e-3)
    focal = (ancho_frame / 2.0) / math.tan(math.radians(fov_h_grados / 2.0))

    # Retroproyección del centro de la cara; x positivo = derecha del usuario, y positivo = arriba
    posx = -(centro_px[0] - ancho_frame / 2.0) * posz / focal
    posy = -(centro_px[1] - alto_frame / 2.0) * posz / focal + offset_cam_y_cm

    return float(posx), float(posy), float(posz)