"""Evalúa el seguimiento clásico frente a la matriz de Face Landmarker y lista los gestos detectados."""
import sys
import time
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from main import crear_ecualizador, medir_z, preparar_piramide
from detectors.head_pose_detector import HeadPoseTracker
from detectors.head_flow_tracker import HeadFlowTracker
from detectors.hand_shape_detector import HandShapeTracker
from processing.coordinates import DepthReference, calcular_posicion_cabeza_flujo
from processing.pose import calcular_posicion_cabeza_matriz
from processing.gestos import MotionGestureDetector, asignar_manos
from processing.gestos_faciales import FacialGestureDetector
from rendering.flow_overlay import dibujar_seguimiento

def evaluar(video: str, carpeta_salida: Path = None, paso: int = 1):
    # paso > 1 procesa 1 de cada `paso` frames, como una cámara cuando el programa no alcanza su velocidad
    cap = cv2.VideoCapture(str(config.ASSETS_DIR / video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    pose_tracker, head_flow, gestos = HeadPoseTracker(), HeadFlowTracker(), MotionGestureDetector()
    hand_tracker = HandShapeTracker(asincrono=False)
    gestos_cara = FacialGestureDetector()
    maximos_cara = {}
    formas_vistas = {}
    ecualizador = crear_ecualizador()
    piramide_ant = gradientes_ant = None
    referencia_z = DepthReference()
    filas, eventos, tiempos = [], [], {"mediapipe": [], "piramide": [], "cabeza": [], "manos": [], "gestos": []}
    reinicios = i = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % paso:
            i += 1
            continue
        alto, ancho = frame.shape[:2]

        t = time.perf_counter()
        pose = pose_tracker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), int(i * 1000 / fps))
        tiempos["mediapipe"].append(time.perf_counter() - t)

        if pose and pose.expresiones:
            eventos += [(i, "cara", e["gesto"]) for e in gestos_cara.update(pose.expresiones, pose.lengua, i / fps)]
            for g, v in gestos_cara.medidas.items():
                maximos_cara[g] = max(maximos_cara.get(g, 0.0), v)

        t = time.perf_counter()
        piramide, gradientes, color = preparar_piramide(frame, ecualizador)
        tiempos["piramide"].append(time.perf_counter() - t)
        alto_t, ancho_t = piramide[0].shape

        flujo = None
        t = time.perf_counter()
        if head_flow.activo and piramide_ant is not None:
            flujo = head_flow.update(piramide_ant, gradientes_ant, piramide, gradientes, color)
            tiempos["cabeza"].append(time.perf_counter() - t)
        elif pose:
            x0, y0, x1, y1 = pose.caja_norm
            if head_flow.initialize(piramide[0], color, (x0 * ancho_t, y0 * alto_t, x1 * ancho_t, y1 * alto_t)):
                referencia_z.reset()
                referencia_z.add(medir_z(pose, ancho, alto), 1.0)
                reinicios += 1

        if flujo:
            manos = []
            if gestos.activo or gestos.manos:
                t = time.perf_counter()
                imagen_mp = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                manos = hand_tracker.detect(imagen_mp, int(i * 1000 / fps))
                tiempos["manos"].append(time.perf_counter() - t)
            asignadas = asignar_manos(manos, gestos.ventanas(flujo.caja_px, ancho_t, alto_t), ancho_t, alto_t)
            for lado, mano in asignadas.items():
                formas_vistas[(lado, mano.forma)] = formas_vistas.get((lado, mano.forma), 0) + 1

            t = time.perf_counter()
            nuevos = gestos.update(piramide_ant, gradientes_ant, piramide, flujo.caja_px, flujo.velocidad_px, i / fps, asignadas)
            tiempos["gestos"].append(time.perf_counter() - t)
            eventos += [(i, e["mano"], e["gesto"] + (f" ({e['forma']})" if "forma" in e else "")) for e in nuevos]

            if pose:
                referencia_z.add(medir_z(pose, ancho, alto), flujo.escala)
            pos = calcular_posicion_cabeza_flujo(flujo.centro_px, flujo.escala, referencia_z.z_inicial, ancho_t, alto_t)
            ref = calcular_posicion_cabeza_matriz(pose.matriz, ancho, alto) if pose else (np.nan,) * 3
            filas.append((i, *pos, *ref, len(flujo.puntos)))

            if carpeta_salida and i % 60 == 0:
                ventanas = gestos.ventanas(flujo.caja_px, ancho_t, alto_t)
                imagen = dibujar_seguimiento(frame.copy(), flujo, ventanas, gestos.velocidades, "", ancho / ancho_t)
                cv2.imwrite(str(carpeta_salida / f"{Path(video).stem}_{i:04d}.jpg"), cv2.resize(imagen, None, fx=0.5, fy=0.5))

        piramide_ant, gradientes_ant = piramide, gradientes
        i += 1

    a = np.array(filas)
    procesados = (i + paso - 1) // paso
    print(f"\n== {video}: {procesados} de {i} frames procesados, seguimiento activo en {len(a)} ({100 * len(a) / procesados:.0f}%), inicializaciones {reinicios}")
    if len(a):
        validos = ~np.isnan(a[:, 4])
        for k, eje in enumerate("xyz"):
            propio, ref = a[validos, 1 + k], a[validos, 4 + k]
            print(f"  {eje}: clásico {propio.mean():7.1f}±{propio.std():5.1f}  matriz {ref.mean():7.1f}±{ref.std():5.1f}  "
                  f"corr {np.corrcoef(propio, ref)[0, 1]:.3f}  error medio {np.mean(np.abs(propio - ref)):5.1f} cm  "
                  f"ruido {np.median(np.abs(np.diff(propio))):.2f} vs {np.median(np.abs(np.diff(ref))):.2f} cm/frame")
        print(f"  puntos seguidos: mediana {np.median(a[:, 7]):.0f}, mínimo {a[:, 7].min():.0f}")
    print("  tiempo medio por etapa: " + ", ".join(f"{k} {1000 * np.mean(v):.1f} ms" for k, v in tiempos.items() if v))
    print(f"  Gesture Recognizer activo en {len(tiempos['manos'])} frames; formas: "
          + ", ".join(f"{l}:{f} {n}" for (l, f), n in sorted(formas_vistas.items(), key=str)))
    print(f"  máximo de cada medida facial: " + ", ".join(f"{g} {v:.2f}" for g, v in maximos_cara.items()))
    print(f"  gestos ({len(eventos)}): " + ", ".join(f"f{f} {m}:{g}" for f, m, g in eventos))
    return a, eventos

if __name__ == "__main__":
    # Uso: evaluar_seguimiento.py [paso] [carpeta_salida]
    paso = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    salida = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if salida:
        salida.mkdir(parents=True, exist_ok=True)
    for video in ("video_mov.mp4", "vid_manos.mp4", "vid_ambos.mp4"):
        evaluar(video, salida, paso)
