"""Mide el tiempo por etapa del modo flujo sobre un video de prueba, sin ventanas ni UDP."""
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from main import preparar_piramide
from detectors.head_pose_detector import HeadPoseTracker
from detectors.head_flow_tracker import HeadFlowTracker
from processing.gestos import MotionGestureDetector

def medir(video: str = "vid_manos.mp4", max_frames: int = 300):
    cap = cv2.VideoCapture(str(config.ASSETS_DIR / video))
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30
    pose_tracker = HeadPoseTracker(asincrono=config.MEDIAPIPE_ASINCRONO, intervalo=config.INTERVALO_MEDIAPIPE)
    head_flow, gestos = HeadFlowTracker(), MotionGestureDetector()
    piramide_ant = gradientes_ant = None
    tiempos = {"lectura": [], "mediapipe": [], "piramide": [], "cabeza": [], "gestos": [], "total": []}

    for i in range(max_frames):
        inicio = time.perf_counter()
        ok, frame = cap.read()
        if not ok:
            break
        tiempos["lectura"].append(time.perf_counter() - inicio)

        t = time.perf_counter()
        pose = pose_tracker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)),
                                   int(i * 1000 / fps_video))
        tiempos["mediapipe"].append(time.perf_counter() - t)

        t = time.perf_counter()
        piramide, gradientes, color = preparar_piramide(frame)
        tiempos["piramide"].append(time.perf_counter() - t)
        alto_t, ancho_t = piramide[0].shape

        if head_flow.activo and piramide_ant is not None:
            t = time.perf_counter()
            flujo = head_flow.update(piramide_ant, gradientes_ant, piramide, gradientes, color)
            tiempos["cabeza"].append(time.perf_counter() - t)
            if flujo:
                t = time.perf_counter()
                gestos.update(piramide_ant, gradientes_ant, piramide, flujo.caja_px, flujo.velocidad_px)
                tiempos["gestos"].append(time.perf_counter() - t)
        elif pose:
            x0, y0, x1, y1 = pose.caja_norm
            head_flow.initialize(piramide[0], color, (x0 * ancho_t, y0 * alto_t, x1 * ancho_t, y1 * alto_t))

        piramide_ant, gradientes_ant = piramide, gradientes
        tiempos["total"].append(time.perf_counter() - inicio)

    total = 1000 * np.mean(tiempos["total"])
    print(f"{video}, {len(tiempos['total'])} frames")
    for etapa, valores in tiempos.items():
        if valores:
            ms = 1000 * np.mean(valores)
            print(f"  {etapa:10s} {ms:7.1f} ms  (p95 {1000 * np.percentile(valores, 95):6.1f})" + ("" if etapa == "total" else f"  {100 * ms / total:4.0f}%"))
    print(f"  => {1000 / total:.1f} FPS")

if __name__ == "__main__":
    medir(*sys.argv[1:2])
