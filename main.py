import argparse
import time
from pathlib import Path

import cv2
import mediapipe as mp

import config
from detectors.face_detector import FaceTracker
from processing.coordinates import calcular_posicion_cabeza_cm
from rendering.window_renderer import renderizar_ventana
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
                x, y, z = calcular_posicion_cabeza_cm(face_data, ancho, alto)

                if imagen is not None:
                    cv2.imshow("Ventana", renderizar_ventana(imagen, x, y, z))

                udp_sender.send({
                    "frame": frame_count,
                    "x": round(x, 3),
                    "y": round(y, 3),
                    "z": round(z, 3)
                })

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
