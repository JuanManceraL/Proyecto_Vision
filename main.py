import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp

import config
from detectors.face_detector import FaceTracker
from detectors.head_pose_detector import HeadPoseTracker
from processing.coordinates import calcular_posicion_cabeza_cm
from processing.pose import calcular_posicion_cabeza_matriz, calcular_rotacion_cabeza
from rendering.window_renderer import renderizar_ventana
from rendering.pose_overlay import dibujar_pose_cabeza
from network.udp_sender import UDPSender


def parse_source(valor: str):
    """Convierte '1' en índice de cámara; cualquier otra cosa se trata como ruta de video."""
    if valor.isdigit():
        return int(valor)
    ruta = Path(valor)
    return str(ruta if ruta.is_absolute() else config.BASE_DIR / ruta)


def parse_args():
    parser = argparse.ArgumentParser(description="Tracking de cabeza y envío por UDP")
    parser.add_argument("--source", type=parse_source, default=config.CAMERA_SOURCE,
                        help="Índice de cámara (ej. 0) o ruta a video (ej. Elem_Prueba/video_mov.mp4)")
    parser.add_argument("--render", action="store_true",
                        help="Muestra la ventana con el efecto de paralaje (renderizado en Python)")
    parser.add_argument("--detector", choices=("landmarker", "blazeface"), default=config.DETECTOR,
                        help="landmarker: posición y rotación; blazeface: solo posición")
    parser.add_argument("--posicion", choices=("matriz", "ojos"), default=config.FUENTE_POSICION,
                        help="Origen de x, y, z con landmarker")
    parser.add_argument("--debug", action="store_true",
                        help="Dibuja los ejes de la cabeza y los valores sobre el frame")
    return parser.parse_args()


def main():
    args = parse_args()

    cap = cv2.VideoCapture(args.source)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la fuente de video: {args.source}")

    imagen = None
    if args.render:
        imagen = cv2.imread(str(config.ESCENARIO_PATH))
        if imagen is None:
            raise SystemExit(f"No se pudo cargar la imagen de escenario: {config.ESCENARIO_PATH}")
        cv2.namedWindow("Ventana", cv2.WINDOW_NORMAL)

    if args.detector == "landmarker":
        face_tracker = HeadPoseTracker(model_path=str(config.FACE_LANDMARKER_PATH),
                                       min_confidence=config.FACE_MIN_CONFIDENCE)
    else:
        face_tracker = FaceTracker(model_path=str(config.FACE_MODEL_PATH),
                                   min_confidence=config.FACE_MIN_CONFIDENCE)
    udp_sender = UDPSender(ip=config.UDP_IP, port=config.UDP_PORT)

    last_timestamp_ms = -1
    frame_count = 0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # Preparar frame para los detectores
            alto, ancho, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = int(time.monotonic() * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            # Obtener datos del detector de rostro
            face_data = face_tracker.detect(mp_image, timestamp_ms)

            if face_data:
                paquete = {"frame": frame_count}

                if args.detector == "landmarker":
                    yaw, pitch, roll = calcular_rotacion_cabeza(face_data.matriz)
                    if args.posicion == "matriz":
                        x, y, z = calcular_posicion_cabeza_matriz(face_data.matriz, ancho, alto)
                    else:
                        x, y, z = calcular_posicion_cabeza_cm(face_data, ancho, alto, yaw_grados=yaw)
                    paquete.update({"yaw": round(yaw, 3), "pitch": round(pitch, 3), "roll": round(roll, 3)})

                    if args.debug:
                        dibujar_pose_cabeza(frame, face_data, (x, y, z), (yaw, pitch, roll))
                else:
                    x, y, z = calcular_posicion_cabeza_cm(face_data, ancho, alto)

                if imagen is not None:
                    cv2.imshow("Ventana", renderizar_ventana(imagen, x, y, z))

                paquete.update({"x": round(x, 3), "y": round(y, 3), "z": round(z, 3)})
                udp_sender.send(paquete)

            frame_count += 1

            cv2.imshow("Face Detector - Video", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        face_tracker.close()
        udp_sender.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
