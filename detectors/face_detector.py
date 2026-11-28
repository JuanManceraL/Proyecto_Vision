from dataclasses import dataclass
from typing import Optional, Tuple
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

import config

@dataclass
class FaceData:
    ojo_izq_norm: Tuple[float, float]
    ojo_der_norm: Tuple[float, float]
    score: float

class FaceTracker:
    def __init__(self, model_path: str = str(config.FACE_MODEL_PATH), min_confidence: float = config.FACE_MIN_CONFIDENCE):
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceDetectorOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            min_detection_confidence=min_confidence
        )
        self.detector = vision.FaceDetector.create_from_options(options)

    def detect(self, mp_image: mp.Image, timestamp_ms: int) -> Optional[FaceData]:
        result = self.detector.detect_for_video(mp_image, timestamp_ms)
        if not result.detections:
            return None

        # Tomamos el primer rostro detectado
        det = result.detections[0]
        kp0, kp1 = det.keypoints[0], det.keypoints[1]
        return FaceData(
            ojo_izq_norm=(kp0.x, kp0.y),
            ojo_der_norm=(kp1.x, kp1.y),
            score=det.categories[0].score
        )

    def close(self):
        self.detector.close()