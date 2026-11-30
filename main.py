import argparse
from pathlib import Path

import cv2
import mediapipe as mp

import config
from capture.frame_grabber import FrameGrabber
from detectors.face_detector import FaceTracker
from detectors.head_pose_detector import HeadPoseTracker
from detectors.head_flow_tracker import HeadFlowTracker
from detectors.hand_shape_detector import HandShapeTracker
from processing.coordinates import (DepthReference, calcular_distancia_iris, calcular_posicion_cabeza_cm,
                                   calcular_posicion_cabeza_flujo)
from processing.pose import calcular_posicion_cabeza_matriz, calcular_rotacion_cabeza
from processing.gestos import MotionGestureDetector, asignar_manos
from processing.gestos_faciales import FacialGestureDetector
from processing.suavizado import PoseSmoother
from rendering.window_renderer import renderizar_ventana
from rendering.pose_overlay import dibujar_pose_cabeza
from rendering.flow_overlay import dibujar_seguimiento
from network.udp_sender import UDPSender
from vision.filtros import bgr_a_gris
from vision.piramide import piramide_gaussiana
from vision.ecualizacion import AdaptiveEqualizer
from vision.flujo_optico import gradientes_piramide


def medir_z(face_data, ancho, alto):
    if config.REFERENCIA_Z == "iris":
        return calcular_distancia_iris(face_data, ancho, alto)
    return calcular_posicion_cabeza_matriz(face_data.matriz, ancho, alto)[2]


ETIQUETAS_CARA = {"sacar_lengua": "lengua", "boca_abierta": "boca", "sonrisa": "sonrisa",
                  "cejas_arriba": "cejas", "guino_izquierdo": "guino izq", "guino_derecho": "guino der"}


def describir_mano(lado, mano):
    datos = {"mano": lado}
    if mano.forma:
        datos["forma"] = mano.forma
    if mano.forma != "cerrada":  # Con el puño la distancia pulgar-índice no significa nada
        datos["pinza"] = round(mano.pinza, 3)
    return datos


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
    parser.add_argument("--detector", choices=("flujo", "landmarker", "blazeface"), default=config.DETECTOR,
                        help="flujo: seguimiento clásico + gestos; landmarker: posición y rotación; blazeface: solo posición")
    parser.add_argument("--posicion", choices=("matriz", "ojos"), default=config.FUENTE_POSICION,
                        help="Origen de x, y, z con landmarker")
    parser.add_argument("--tiempo-real", action="store_true",
                        help="Reproduce un video a su velocidad real, descartando frames como haría una cámara")
    parser.add_argument("--debug", action="store_true",
                        help="Dibuja los ejes de la cabeza y los valores sobre el frame")
    return parser.parse_args()


def crear_ecualizador():
    if not config.ECUALIZAR:
        return None
    return AdaptiveEqualizer(config.LIMITE_CLAHE, config.CELDAS_CLAHE, config.ALFA_CLAHE, config.MAX_GANANCIA_CLAHE)


def preparar_piramide(frame, ecualizador=None):
    # El primer nivel se submuestrea directo: suavizar a resolución completa es el paso más caro
    gris = bgr_a_gris(frame[::2, ::2])
    trabajo = piramide_gaussiana(gris, config.NIVEL_TRABAJO)[-1]
    paso = 2 ** config.NIVEL_TRABAJO
    color = frame[::paso, ::paso]  # Solo para estadísticas de color de piel
    if ecualizador:
        trabajo, color = ecualizador.apply(trabajo, color)
    piramide = piramide_gaussiana(trabajo, config.NIVELES_PIRAMIDE)
    return piramide, gradientes_piramide(piramide), color


def main():
    args = parse_args()

    # Una cámara siempre se lee en tiempo real; un video solo con --tiempo-real
    cap = FrameGrabber(args.source, tiempo_real=isinstance(args.source, int) or args.tiempo_real)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la fuente de video: {args.source}")

    imagen = None
    if args.render:
        imagen = cv2.imread(str(config.ESCENARIO_PATH))
        if imagen is None:
            raise SystemExit(f"No se pudo cargar la imagen de escenario: {config.ESCENARIO_PATH}")
        cv2.namedWindow("Ventana", cv2.WINDOW_NORMAL)

    if args.detector in ("flujo", "landmarker"):
        face_tracker = HeadPoseTracker(model_path=str(config.FACE_LANDMARKER_PATH),
                                       min_confidence=config.FACE_MIN_CONFIDENCE,
                                       asincrono=config.MEDIAPIPE_ASINCRONO,
                                       intervalo=config.INTERVALO_MEDIAPIPE if args.detector == "flujo" else 1)
    else:
        face_tracker = FaceTracker(model_path=str(config.FACE_MODEL_PATH),
                                   min_confidence=config.FACE_MIN_CONFIDENCE)
    udp_sender = UDPSender(ip=config.UDP_IP, port=config.UDP_PORT)

    head_flow = HeadFlowTracker()
    gesture_detector = MotionGestureDetector()
    hand_tracker = HandShapeTracker() if args.detector == "flujo" else None
    ecualizador = crear_ecualizador()
    piramide_ant = gradientes_ant = None
    referencia_z = DepthReference()
    face_anterior = None
    suavizado = PoseSmoother() if config.SUAVIZADO else None
    gestos_cara = FacialGestureDetector() if args.detector != "blazeface" else None
    gesto_reciente, frames_gesto = "", 0

    last_timestamp_ms = -1
    frame_count = 0

    try:
        while True:
            ret, frame, t = cap.read()
            if not ret:
                if frame_count == 0:
                    print(f"La fuente {args.source} se abrió pero no entregó ningún frame; prueba con otro --source")
                break

            # Preparar frame para los detectores
            alto, ancho, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            timestamp_ms = int(t * 1000)
            if timestamp_ms <= last_timestamp_ms:
                timestamp_ms = last_timestamp_ms + 1
            last_timestamp_ms = timestamp_ms

            # Obtener datos del detector de rostro
            face_data = face_tracker.detect(mp_image, timestamp_ms)
            # Con intervalo o modo asíncrono detect() repite el último resultado; solo uno nuevo es una medida
            cara_nueva = face_data is not None and face_data is not face_anterior
            face_anterior = face_data

            posicion = rotacion = None
            eventos = []

            if face_data and args.detector != "blazeface":
                rotacion = calcular_rotacion_cabeza(face_data.matriz)

            if args.detector == "flujo":
                piramide, gradientes, color = preparar_piramide(frame, ecualizador)
                alto_t, ancho_t = piramide[0].shape

                flujo = None
                if head_flow.activo and piramide_ant is not None:
                    flujo = head_flow.update(piramide_ant, gradientes_ant, piramide, gradientes, color)
                elif face_data:
                    # Face Landmarker solo (re)inicializa el seguimiento
                    x0, y0, x1, y1 = face_data.caja_norm
                    caja = (x0 * ancho_t, y0 * alto_t, x1 * ancho_t, y1 * alto_t)
                    if head_flow.initialize(piramide[0], color, caja):
                        referencia_z.reset()
                        referencia_z.add(medir_z(face_data, ancho, alto), 1.0)

                if flujo:
                    # Cada resultado nuevo de Face Landmarker refina la referencia absoluta de Z
                    if cara_nueva:
                        referencia_z.add(medir_z(face_data, ancho, alto), flujo.escala)
                    posicion = calcular_posicion_cabeza_flujo(flujo.centro_px, flujo.escala, referencia_z.z_inicial,
                                                              ancho_t, alto_t)
                    # Gesture Recognizer solo corre mientras hay una mano en movimiento o visible en las ventanas
                    manos = []
                    if gesture_detector.activo or gesture_detector.manos:
                        manos = hand_tracker.detect(mp_image, timestamp_ms)
                    ventanas = gesture_detector.ventanas(flujo.caja_px, ancho_t, alto_t)
                    eventos = gesture_detector.update(piramide_ant, gradientes_ant, piramide, flujo.caja_px,
                                                      flujo.velocidad_px, t, asignar_manos(manos, ventanas, ancho_t, alto_t))
                    if eventos:
                        gesto_reciente, frames_gesto = f"{eventos[-1]['mano']}: {eventos[-1]['gesto']}", 30
                    if args.debug:
                        dibujar_seguimiento(frame, flujo, ventanas, gesture_detector.velocidades,
                                            gesto_reciente if frames_gesto > 0 else "", ancho / ancho_t,
                                            gesture_detector.formas)
                piramide_ant, gradientes_ant = piramide, gradientes
                frames_gesto -= 1

            elif face_data and args.detector == "landmarker":
                if args.posicion == "matriz":
                    posicion = calcular_posicion_cabeza_matriz(face_data.matriz, ancho, alto)
                else:
                    posicion = calcular_posicion_cabeza_cm(face_data, ancho, alto, yaw_grados=rotacion[0])

            elif face_data:
                posicion = calcular_posicion_cabeza_cm(face_data, ancho, alto)

            if gestos_cara and cara_nueva and face_data.expresiones:
                eventos_cara = gestos_cara.update(face_data.expresiones, face_data.lengua, t)
                eventos = eventos + eventos_cara
                if eventos_cara:
                    gesto_reciente, frames_gesto = eventos_cara[-1]["gesto"], 30
            if args.debug and gestos_cara and gestos_cara.medidas:
                texto = "  ".join(f"{ETIQUETAS_CARA[g]} {v:.2f}" for g, v in gestos_cara.medidas.items())
                cv2.putText(frame, texto, (10, frame.shape[0] - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

            if suavizado:
                posicion, rotacion = suavizado.update(t, posicion, rotacion if cara_nueva else None)

            if args.debug and face_data and posicion and rotacion:
                dibujar_pose_cabeza(frame, face_data, posicion, rotacion)

            if posicion:
                x, y, z = posicion
                if imagen is not None:
                    cv2.imshow("Ventana", renderizar_ventana(imagen, x, y, z))

                paquete = {"frame": frame_count}
                if rotacion:
                    yaw, pitch, roll = rotacion
                    paquete.update({"yaw": round(yaw, 3), "pitch": round(pitch, 3), "roll": round(roll, 3)})
                paquete.update({"x": round(x, 3), "y": round(y, 3), "z": round(z, 3)})
                if eventos:
                    paquete["gestos"] = eventos
                if args.detector == "flujo" and gesture_detector.manos:
                    paquete["manos"] = [describir_mano(lado, mano) for lado, mano in gesture_detector.manos.items()]
                udp_sender.send(paquete)

            frame_count += 1

            cv2.imshow("Face Detector - Video", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        if cap.tiempo_real and cap.leidos:
            print(f"Frames procesados: {frame_count} de {cap.leidos} ({cap.descartados} descartados)")
        face_tracker.close()
        if hand_tracker:
            hand_tracker.close()
        udp_sender.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
