import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import math
import numpy as np

def renderizar_ventana(img, x, y, z, ancho_pantalla_cm=34.0, alto_pantalla_cm=19.0, profundidad_cm=50.0, res_salida=(1280, 720)):
    """
    img: imagen cargada con cv2.imread (debe ser de alta resolución)
    x, y: posición de la cabeza respecto al centro de la pantalla (en cm)
    z: distancia de la cabeza a la pantalla (en cm, debe ser > 0)
    profundidad_cm: qué tan 'detrás' de la pantalla está la imagen (controla la intensidad del efecto)
    res_salida: resolución de la ventana de tu monitor (ancho, alto)
    """
    h_img, w_img = img.shape[:2]
    z = max(z, 5.0)  # Evitar división por cero o valores extremos si te acercas demasiado

    # 1. Bordes de la pantalla en cm (origen en el centro)
    sx_izq, sx_der = -ancho_pantalla_cm / 2, ancho_pantalla_cm / 2
    sy_arr, sy_aba = -alto_pantalla_cm / 2, alto_pantalla_cm / 2

    # 2. Proyectar las 4 esquinas de la pantalla sobre el plano de la imagen
    factor = profundidad_cm / z
    px_izq = sx_izq + (sx_izq - x) * factor
    px_der = sx_der + (sx_der - x) * factor
    py_arr = sy_arr + (sy_arr - y) * factor
    py_aba = sy_aba + (sy_aba - y) * factor

    # 3. Convertir de cm a píxeles de la imagen
    # Asumimos que la imagen completa mide, por ejemplo, 100 cm de ancho en el mundo virtual
    escala_px_por_cm = w_img / 100.0
    cx, cy = w_img / 2, h_img / 2

    x1 = int(cx + px_izq * escala_px_por_cm)
    x2 = int(cx + px_der * escala_px_por_cm)
    y1 = int(cy + py_arr * escala_px_por_cm)
    y2 = int(cy + py_aba * escala_px_por_cm)

    # 4. Asegurar que el recorte no se salga de los límites de la imagen
    """
    x1 = np.clip(x1, 0, w_img - 1)
    x2 = np.clip(x2, x1 + 1, w_img)
    y1 = np.clip(y1, 0, h_img - 1)
    y2 = np.clip(y2, y1 + 1, h_img)
    """
    x1 = cx + px_izq * escala_px_por_cm
    x2 = cx + px_der * escala_px_por_cm
    y1 = cy + py_arr * escala_px_por_cm
    y2 = cy + py_aba * escala_px_por_cm
    """
    # 5. Recortar y redimensionar al tamaño de la ventana
    recorte = img[y1:y2, x1:x2]
    return cv2.resize(recorte, res_salida, interpolation=cv2.INTER_LINEAR)
    """
    # 4. Calcular matriz de transformación hacia la resolución de salida
    w_out, h_out = res_salida
    sx = w_out / (x2 - x1)
    sy = h_out / (y2 - y1)

    M = np.array([
        [sx, 0, -x1 * sx],
        [0, sy, -y1 * sy]
    ], dtype=np.float32)

    # 5. Proyectar y rellenar lo que sobre con negro (0, 0, 0)
    return cv2.warpAffine(
        img, M, res_salida,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )

import math

def normalizado_a_cm(u, v, z_cm, fov_h_grados=65.0, aspecto_cam=16/9, offset_cam_y_cm=10.0):
    """
    u, v: posición de tu rostro en la imagen de la cámara (valores entre 0.0 y 1.0)
    z_cm: distancia calculada del usuario a la cámara en cm
    fov_h_grados: ángulo de visión horizontal de tu webcam (60° a 70° es lo estándar)
    aspecto_cam: ancho / alto de la resolución de tu cámara (ej. 1280/720 = 1.777)
    offset_cam_y_cm: distancia vertical desde el centro de la pantalla hasta la cámara
    """
    # Pasar de [0, 1] a [-0.5, 0.5] // Corrección, invertir movimiento en x
    dx = - u + 0.5
    #dy = - v + 0.5
    dy = v - 0.5

    # 2. Calcular cuántos cm abarca la cámara a la distancia actual
    ancho_visible_cm = 2.0 * z_cm * math.tan(math.radians(fov_h_grados / 2.0))
    alto_visible_cm = ancho_visible_cm / aspecto_cam

    # 3. Convertir a cm
    x = dx * ancho_visible_cm
    y = dy * alto_visible_cm

    # 4. Compensar que la webcam suele estar en el borde superior del monitor
    # (Si tu cámara está arriba, réstale la mitad del alto de tu pantalla)
    y -= offset_cam_y_cm

    return x, y

# Configurar el detector en modo VIDEO
base_options = python.BaseOptions(model_asset_path='blaze_face_short_range.tflite')
options = vision.FaceDetectorOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.VIDEO,
    min_detection_confidence=0.7
)

# Abrir la cámara web (usa 'video.mp4' en lugar de 0 para un archivo)
cap = cv2.VideoCapture(1)
#cap = cv2.VideoCapture("Elem_Prueba\\video_mov.mp4")
# Cargar imagen del fondo
imagen = cv2.imread("Elem_Prueba\\Escenario.jpg")

cv2.namedWindow("Ventana", cv2.WINDOW_NORMAL)
#cv2.setWindowProperty("Ventana", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

last_timestamp_ms = -1  # Agrega esto ANTES del bucle while

with vision.FaceDetector.create_from_options(options) as detector:
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # Preprocesamiento: BGR a RGB y empaquetado en mp.Image
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

        # Calcular marca de tiempo en milisegundos (siempre creciente)
        timestamp_ms = int(time.monotonic() * 1000)
        if timestamp_ms <= last_timestamp_ms:
            timestamp_ms = last_timestamp_ms + 1
        last_timestamp_ms = timestamp_ms

        # Ejecutar detección
        detection_result = detector.detect_for_video(mp_image, timestamp_ms)

        alto, ancho, _ = frame.shape

        # Dibujar resultados sobre el fotograma original (BGR)
        for detection in detection_result.detections:
            bbox = detection.bounding_box
            x, y, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height
            score = round(detection.categories[0].score * 100, 1)

            '''
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(frame, f"{score}%", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            '''
            '''
            # Recorrer los 6 keypoints
            for kp in detection.keypoints:
                px = int(kp.x * ancho)
                py = int(kp.y * alto)

                # Dibujar un círculo rojo en cada punto
                cv2.circle(frame, (px, py), 4, (0, 0, 255), -1)
            '''

            px0 = int(detection.keypoints[0].x * ancho)
            py0 = int(detection.keypoints[0].y * alto)
            
            # Dibujar un círculo rojo en cada punto
            cv2.circle(frame, (px0, py0), 4, (255, 0, 0), -1)

            px1 = int(detection.keypoints[1].x * ancho)
            py1 = int(detection.keypoints[1].y * alto)
                        
            # Dibujar un círculo rojo en cada punto
            cv2.circle(frame, (px1, py1), 4, (0, 255, 0), -1)

            dist_ojos = math.dist((px0, py0),(px1, py1))

            #print("Ancho de cara: " + str(w) + " // ancho de ojos " + str(dist_ojos))

            dist_pant = 3500 / dist_ojos
            print("Distancia de la pantalla: " + str(dist_pant) + "cm")

            ojoIzq = (detection.keypoints[0].x, detection.keypoints[0].y)
            ojoDer = (detection.keypoints[1].x, detection.keypoints[1].y)

            midpoint = ((ojoIzq[0] + ojoDer[0]) / 2, (ojoIzq[1] + ojoDer[1]) / 2)
                                                
            # Dibujar un círculo rojo en cada punto
            #print("Posicion: (" + str(midpoint) + ")")
            posx,  posy = normalizado_a_cm(midpoint[0],midpoint[1], dist_pant)
            #print("Posicion: (" + str(posx) + "," + str(posy) + "," + str(dist_pant) + ")")

            vista = renderizar_ventana(imagen, posx, posy, dist_pant)
            cv2.imshow("Ventana", vista)

        cv2.imshow('Face Detector - Video', frame)

        # Presiona 'q' para salir
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()