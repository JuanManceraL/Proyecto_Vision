import time
import cv2
import mediapipe as mp

from detectors.face_detector import FaceTracker
from processing.coordinates import calcular_posicion_cabeza_cm
from rendering.window_renderer import renderizar_ventana
from network.udp_sender import UDPSender

def main():
    #cap = cv2.VideoCapture("VideosPrueba\\video_mov.mp4")
    cap = cv2.VideoCapture(1)
    imagen = cv2.imread("actualMP\\Escenario.jpg")

    face_tracker = FaceTracker(model_path='blaze_face_short_range.tflite')
    cv2.namedWindow("Ventana", cv2.WINDOW_NORMAL)

    last_timestamp_ms = -1

    udp_sender = UDPSender(ip="127.0.0.1", port=5052)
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

            # Convertir y renderizar si hubo detección
            if face_data:
                x, y, z = calcular_posicion_cabeza_cm(face_data, ancho, alto)
                #vista = renderizar_ventana(imagen, x, y, z)
                #cv2.imshow("Ventana", vista)

                # Enviar por UDP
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
        cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()