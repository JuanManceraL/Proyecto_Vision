from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import config

# Índices de la malla de MediaPipe (478 puntos)
IRIS_IZQ = 468
IRIS_DER = 473
PUNTA_NARIZ = 1
# Tras cada centro de iris vienen sus 4 bordes: derecho, superior, izquierdo, inferior
BORDES_IRIS = [469, 470, 471, 472, 474, 475, 476, 477]

@dataclass
class HeadPoseData:
    ojo_izq_norm: Tuple[float, float]
    ojo_der_norm: Tuple[float, float]
    nariz_norm: Tuple[float, float]
    caja_norm: Tuple[float, float, float, float]  # x0, y0, x1, y1 de la malla
    matriz: np.ndarray  # 4x4, cara canónica -> espacio de cámara (cm)
    bordes_iris_norm: np.ndarray  # (2 ojos, 4 bordes, xy)

class HeadPoseTracker:
    def __init__(self, model_path: str = str(config.FACE_LANDMARKER_PATH), min_confidence: float = config.FACE_MIN_CONFIDENCE,
                 asincrono: bool = False, intervalo: int = 1):
        # Asíncrono: MediaPipe corre en su propio hilo y detect() devuelve el último resultado disponible
        self.asincrono = asincrono
        # Con intervalo > 1 solo se procesa 1 de cada `intervalo` frames y se repite el último resultado
        self.intervalo = intervalo
        self.llamadas = 0
        self.ultimo: Optional[HeadPoseData] = None
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.LIVE_STREAM if asincrono else vision.RunningMode.VIDEO,
            result_callback=self._al_recibir if asincrono else None,
            num_faces=1,
            min_face_detection_confidence=min_confidence,
            min_face_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
            output_facial_transformation_matrixes=True
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)

    def detect(self, mp_image: mp.Image, timestamp_ms: int) -> Optional[HeadPoseData]:
        self.llamadas += 1
        if (self.llamadas - 1) % self.intervalo:
            return self.ultimo
        if self.asincrono:
            self.detector.detect_async(mp_image, timestamp_ms)
        else:
            self.ultimo = self._convertir(self.detector.detect_for_video(mp_image, timestamp_ms))
        return self.ultimo

    def _al_recibir(self, result, output_image: mp.Image, timestamp_ms: int):
        self.ultimo = self._convertir(result)

    def _convertir(self, result) -> Optional[HeadPoseData]:
        if not result.face_landmarks or not result.facial_transformation_matrixes:
            return None

        puntos = result.face_landmarks[0]
        xs = [p.x for p in puntos]
        ys = [p.y for p in puntos]
        return HeadPoseData(
            ojo_izq_norm=(puntos[IRIS_IZQ].x, puntos[IRIS_IZQ].y),
            ojo_der_norm=(puntos[IRIS_DER].x, puntos[IRIS_DER].y),
            nariz_norm=(puntos[PUNTA_NARIZ].x, puntos[PUNTA_NARIZ].y),
            caja_norm=(min(xs), min(ys), max(xs), max(ys)),
            matriz=np.array(result.facial_transformation_matrixes[0]),
            bordes_iris_norm=np.array([(puntos[i].x, puntos[i].y) for i in BORDES_IRIS]).reshape(2, 4, 2)
        )

    def close(self):
        self.detector.close()
