from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import config
from processing.forma_mano import clasificar_forma

@dataclass
class HandData:
    centro_norm: Tuple[float, float]
    forma: Optional[str]

class HandShapeTracker:
    def __init__(self, model_path: str = str(config.HAND_MODEL_PATH), min_confidence: float = config.HAND_MIN_CONFIDENCE,
                 asincrono: bool = config.MANOS_ASINCRONO, intervalo: int = config.INTERVALO_MANOS,
                 pausa_ms: int = config.PAUSA_MANOS_MS):
        self.asincrono = asincrono
        self.intervalo = intervalo
        self.pausa_ms = pausa_ms
        self.llamadas = 0
        self.ultimo: List[HandData] = []
        self.ts_llamada = self.ts_minimo = -1
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.LIVE_STREAM if asincrono else vision.RunningMode.VIDEO,
            result_callback=self._al_recibir if asincrono else None,
            num_hands=2,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def detect(self, mp_image: mp.Image, timestamp_ms: int) -> List[HandData]:
        # Solo se llama mientras hay actividad; al reactivarse no se reutilizan resultados de antes de la pausa
        if timestamp_ms - self.ts_llamada > self.pausa_ms:
            self.ultimo, self.ts_minimo = [], timestamp_ms
        self.ts_llamada = timestamp_ms
        self.llamadas += 1
        if (self.llamadas - 1) % self.intervalo == 0:
            if self.asincrono:
                self.detector.detect_async(mp_image, timestamp_ms)
            else:
                self._al_recibir(self.detector.detect_for_video(mp_image, timestamp_ms), mp_image, timestamp_ms)
        return self.ultimo

    def _al_recibir(self, result, output_image: mp.Image, timestamp_ms: int):
        if timestamp_ms < self.ts_minimo:
            return
        manos = []
        for puntos, mundo in zip(result.hand_landmarks, result.hand_world_landmarks):
            centro = (float(np.mean([p.x for p in puntos])), float(np.mean([p.y for p in puntos])))
            manos.append(HandData(centro, clasificar_forma(np.array([(p.x, p.y, p.z) for p in mundo]))))
        self.ultimo = manos

    def close(self):
        self.detector.close()
