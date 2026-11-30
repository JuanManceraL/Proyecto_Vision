"""Calibra el campo de visión horizontal de la cámara con la cara a distancias medidas con cinta métrica.

Uso: python db_Validacion/calibrar_camara.py --source 0 --distancias 50 80 110
Para cada distancia (de la cámara a los ojos) mira de frente a la cámara y pulsa ESPACIO; q cancela.
Al terminar guarda calibracion_camara.json, que config.py carga en lugar de FOV_H_GRADOS y REFERENCIA_Z.
Volver a correrlo con el archivo ya guardado sirve para comprobar que la Z en pantalla coincide con la cinta.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from main import parse_source
from detectors.head_pose_detector import HeadPoseTracker
from processing.coordinates import diametro_iris_px
from processing.pose import calcular_rotacion_cabeza

MUESTRAS = 30
MAX_GIRO_GRADOS = 12.0  # Con la cabeza girada el iris se ve más pequeño y la matriz es menos fiable

def focal_desde_fov(ancho: int, fov_grados: float) -> float:
    return (ancho / 2.0) / math.tan(math.radians(fov_grados / 2.0))

def medidas_sin_focal(pose, ancho: int, alto: int) -> dict:
    # Ambas referencias son z = focal * q: q no depende del FOV, que es lo que se busca
    focal_mediapipe = focal_desde_fov(alto, config.FOV_V_MEDIAPIPE_GRADOS)
    return {"iris": config.DIAMETRO_IRIS_CM / diametro_iris_px(pose, ancho, alto),
            "matriz": -pose.matriz[2, 3] / focal_mediapipe}

def ajustar_focal(q: np.ndarray, distancias: np.ndarray):
    # Mínimos cuadrados del error relativo de z = focal * q
    focal = np.sum(q / distancias) / np.sum(q ** 2 / distancias ** 2)
    return float(focal), focal * q / distancias - 1

def texto(frame, linea, fila, color=(255, 255, 255)):
    cv2.putText(frame, linea, (10, 30 + 28 * fila), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(frame, linea, (10, 30 + 28 * fila), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

def capturar(source, distancias):
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la fuente de video: {source}")
    tracker = HeadPoseTracker(asincrono=False)
    medidas, actual, muestras = [], 0, None
    ancho = alto = 0
    t = 0
    try:
        while actual < len(distancias):
            ok, frame = cap.read()
            if not ok:
                break
            alto, ancho = frame.shape[:2]
            t += 33
            pose = tracker.detect(mp.Image(image_format=mp.ImageFormat.SRGB,
                                           data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), t)

            texto(frame, f"Distancia {actual + 1}/{len(distancias)}: {distancias[actual]:g} cm (camara a ojos)", 0)
            if pose:
                yaw, pitch, _ = calcular_rotacion_cabeza(pose.matriz)
                q = medidas_sin_focal(pose, ancho, alto)
                focal = focal_desde_fov(ancho, config.FOV_H_GRADOS)
                texto(frame, f"z con FOV {config.FOV_H_GRADOS:.1f}: iris {focal * q['iris']:.1f} cm, "
                             f"matriz {focal * q['matriz']:.1f} cm", 1)
                de_frente = abs(yaw) < MAX_GIRO_GRADOS and abs(pitch) < MAX_GIRO_GRADOS
                if not de_frente:
                    texto(frame, "Mira de frente a la camara", 2, (0, 0, 255))
                elif muestras is not None:
                    muestras.append(q)
                    texto(frame, f"Midiendo {len(muestras)}/{MUESTRAS}", 2, (0, 255, 0))
                    if len(muestras) == MUESTRAS:
                        medidas.append({r: float(np.median([m[r] for m in muestras])) for r in ("iris", "matriz")})
                        actual, muestras = actual + 1, None
                else:
                    texto(frame, "ESPACIO para medir, q para salir", 2, (0, 255, 255))
            else:
                texto(frame, "No se detecta la cara", 2, (0, 0, 255))

            cv2.imshow("Calibracion", frame)
            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("q"):
                break
            if tecla == ord(" ") and muestras is None:
                muestras = []
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()
    return medidas, ancho, alto

def calibrar(medidas, distancias, ancho, alto):
    distancias = np.array(distancias[:len(medidas)], dtype=float)
    resultados = {}
    print(f"\nResolución {ancho}x{alto}")
    for referencia in ("iris", "matriz"):
        focal, errores = ajustar_focal(np.array([m[referencia] for m in medidas]), distancias)
        fov = math.degrees(2 * math.atan(ancho / 2.0 / focal))
        resultados[referencia] = (fov, errores)
        print(f"  {referencia:6s}: FOV {fov:5.1f}°  error relativo por distancia "
              + ", ".join(f"{d:g} cm {100 * e:+.1f}%" for d, e in zip(distancias, errores)))

    # Con una sola distancia cualquier referencia se ajusta perfecto: se conserva la configurada.
    # Con varias, la mejor es la que mantiene la proporción con la distancia real
    if len(distancias) > 1:
        referencia = min(resultados, key=lambda r: np.abs(resultados[r][1]).max())
    else:
        referencia = config.REFERENCIA_Z
    fov = resultados[referencia][0]
    print(f"Referencia elegida: {referencia}, FOV {fov:.1f}° (antes {config.FOV_H_GRADOS:.1f}°)")

    config.ARCHIVO_CALIBRACION.write_text(json.dumps({
        "fov_h_grados": round(fov, 2),
        "referencia_z": referencia,
        "resolucion": [ancho, alto],
        "distancias_cm": distancias.tolist(),
        "error_max_iris": round(float(np.abs(resultados["iris"][1]).max()), 4),
        "error_max_matriz": round(float(np.abs(resultados["matriz"][1]).max()), 4),
    }, indent=2) + "\n")
    print(f"Guardado en {config.ARCHIVO_CALIBRACION}")

def main():
    parser = argparse.ArgumentParser(description="Calibración del FOV de la cámara a distancias conocidas")
    parser.add_argument("--source", type=parse_source, default=config.CAMERA_SOURCE)
    parser.add_argument("--distancias", type=float, nargs="+", default=[50.0, 80.0, 110.0],
                        help="Distancias en cm, en el orden en que te vas a colocar")
    args = parser.parse_args()

    medidas, ancho, alto = capturar(args.source, args.distancias)
    if not medidas:
        raise SystemExit("No se tomó ninguna medida; no se guarda nada")
    calibrar(medidas, args.distancias, ancho, alto)

if __name__ == "__main__":
    main()
