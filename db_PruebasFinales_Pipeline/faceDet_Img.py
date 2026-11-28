import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path='blaze_face_short_range.tflite')
options = vision.FaceDetectorOptions(
    base_options=base_options,
    running_mode=vision.RunningMode.IMAGE,
    min_detection_confidence=0.3  # Umbral mínimo de confianza (0.0 a 1.0)
)

# 2. Crear el detector usando un manejador de contexto (libera memoria al terminar)
with vision.FaceDetector.create_from_options(options) as detector:
    
    # 3. Cargar y preprocesar la imagen
    mp_image = mp.Image.create_from_file('Elem_Prueba\\personas2.jpg')
    
    # 4. Ejecutar la detección
    detection_result = detector.detect(mp_image)

    # --- Visualización con OpenCV ---
    # Convertimos la imagen de vuelta a BGR para mostrarla con OpenCV
    imagen_bgr = cv2.cvtColor(mp_image.numpy_view(), cv2.COLOR_RGB2BGR)

    for detection in detection_result.detections:
        # Coordenadas del recuadro (ya vienen en píxeles)
        bbox = detection.bounding_box
        x, y, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height
        
        # Puntaje de confianza
        score = round(detection.categories[0].score * 100, 1)

        # Dibujar rectángulo y texto
        cv2.rectangle(imagen_bgr, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.putText(imagen_bgr, f"{score}%", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        for keys in detection.keypoints:
            print("Key ", keys)
            #print(f"Key: x={key.x}, y={key.y}")

    cv2.imshow('Face Detector', imagen_bgr)
    cv2.waitKey(0)
    cv2.destroyAllWindows()