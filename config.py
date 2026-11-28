"""Configuración central del proyecto.

Todos los parámetros que antes estaban fijos en el código viven aquí.
Las rutas se resuelven respecto a la raíz del proyecto, así que funcionan
igual en Linux, macOS y Windows sin importar desde dónde se ejecute.
"""
from pathlib import Path

# --- Rutas -------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR
ASSETS_DIR = BASE_DIR / "Elem_Prueba"

FACE_MODEL_PATH = MODELS_DIR / "blaze_face_short_range.tflite"
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
ESCENARIO_PATH = ASSETS_DIR / "Escenario.jpg"

# --- Captura -----------------------------------------------------------------
# Índice de la cámara (int) o ruta a un video (str/Path).
# Se puede sobrescribir desde la línea de comandos: python main.py --source 0
CAMERA_SOURCE = 1

# --- Detector de rostro ------------------------------------------------------
FACE_MIN_CONFIDENCE = 0.7

# --- Geometría cámara / pantalla (cm) ----------------------------------------
CONSTANTE_FOCAL = 3500.0      # Z = CONSTANTE_FOCAL / distancia_ojos_px
FOV_H_GRADOS = 65.0           # Campo de visión horizontal de la cámara
OFFSET_CAM_Y_CM = 10.0        # Desfase vertical de la cámara respecto al centro de la pantalla
ANCHO_PANTALLA_CM = 34.0
ALTO_PANTALLA_CM = 19.0
PROFUNDIDAD_ESCENA_CM = 50.0  # Qué tan "detrás" de la pantalla está la escena
RES_SALIDA = (1280, 720)

# --- Red ---------------------------------------------------------------------
UDP_IP = "127.0.0.1"
UDP_PORT = 5052
