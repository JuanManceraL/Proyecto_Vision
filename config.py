"""Configuración central del proyecto.

Todos los parámetros que antes estaban fijos en el código viven aquí.
Las rutas se resuelven respecto a la raíz del proyecto, así que funcionan
igual en Linux, macOS y Windows sin importar desde dónde se ejecute.
"""
import json
from pathlib import Path

# --- Rutas -------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR
ASSETS_DIR = BASE_DIR / "Elem_Prueba"

FACE_MODEL_PATH = MODELS_DIR / "blaze_face_short_range.tflite"
FACE_LANDMARKER_PATH = MODELS_DIR / "face_landmarker.task"
HAND_MODEL_PATH = MODELS_DIR / "hand_landmarker.task"
GESTURE_MODEL_PATH = MODELS_DIR / "gesture_recognizer.task"
ESCENARIO_PATH = ASSETS_DIR / "Escenario.jpg"

# --- Captura -----------------------------------------------------------------
# Índice de la cámara (int) o ruta a un video (str/Path).
# Se puede sobrescribir desde la línea de comandos: python main.py --source 0
CAMERA_SOURCE = 1

# --- Detector de rostro ------------------------------------------------------
# "flujo": Face Landmarker inicializa y da la rotación; la posición y los gestos salen de vision/.
# "landmarker": posición y rotación (Face Landmarker). "blazeface": solo posición.
DETECTOR = "flujo"
# Origen de x, y, z con landmarker: "matriz" (pose 3D) u "ojos" (distancia entre ojos corregida por yaw)
FUENTE_POSICION = "matriz"
FACE_MIN_CONFIDENCE = 0.5
MEDIAPIPE_ASINCRONO = True    # Face Landmarker en su propio hilo (modo LIVE_STREAM)
INTERVALO_MEDIAPIPE = 3       # En modo flujo, Face Landmarker procesa 1 de cada N frames

# --- Geometría cámara / pantalla (cm) ----------------------------------------
CONSTANTE_FOCAL = 3500.0      # Z = CONSTANTE_FOCAL / distancia_ojos_px
FOV_H_GRADOS = 65.0           # Campo de visión horizontal de la cámara
FOV_V_MEDIAPIPE_GRADOS = 63.0 # FOV vertical que asume Face Landmarker al calcular la matriz
OFFSET_CAM_Y_CM = 10.0        # Desfase vertical de la cámara respecto al centro de la pantalla
ANCHO_PANTALLA_CM = 34.0
ALTO_PANTALLA_CM = 19.0
PROFUNDIDAD_ESCENA_CM = 50.0  # Qué tan "detrás" de la pantalla está la escena
RES_SALIDA = (1280, 720)
DIAMETRO_IRIS_CM = 1.17       # Casi constante entre personas adultas
# Referencia absoluta de Z en modo flujo: "iris" (diámetro del iris) o "matriz" (pose 3D)
REFERENCIA_Z = "matriz"
MUESTRAS_Z = 30               # Medidas de Face Landmarker que se combinan con la mediana
# db_Validacion/calibrar_camara.py guarda aquí el FOV medido y la referencia de Z más fiel; si existe, manda
ARCHIVO_CALIBRACION = BASE_DIR / "calibracion_camara.json"
if ARCHIVO_CALIBRACION.exists():
    _calibracion = json.loads(ARCHIVO_CALIBRACION.read_text())
    FOV_H_GRADOS = _calibracion["fov_h_grados"]
    REFERENCIA_Z = _calibracion["referencia_z"]

# --- Suavizado (filtro de Kalman de velocidad constante) ----------------------------
SUAVIZADO = True
KALMAN_ACEL_POSICION = 1000.0  # Aceleración no modelada (cm/s²): más alto sigue mejor movimientos bruscos y suaviza menos
KALMAN_RUIDO_POSICION = 0.5    # Ruido de la medida (cm)
KALMAN_ACEL_ROTACION = 300.0   # °/s²
KALMAN_RUIDO_ROTACION = 1.0    # °
KALMAN_MAX_PREDICCION_S = 0.3  # Sin medidas durante más tiempo el filtro se reinicia

# --- Seguimiento clásico (vision/) --------------------------------------------
NIVEL_TRABAJO = 2             # Reducciones de pirámide antes de seguir (1280x720 -> 320x180)
NIVELES_PIRAMIDE = 4          # Niveles sobre la imagen de trabajo; los gestos (mano rápida) usan todos
NIVELES_CABEZA = 3            # Con frames descartados la cabeza salta más de lo que cubren dos niveles
RADIO_VENTANA_LK = 4          # Ventana de 9x9
ITERACIONES_LK = 10
UMBRAL_IDA_VUELTA_PX = 1.0
MAX_PUNTOS = 60
MIN_PUNTOS = 8
CALIDAD_HARRIS = 0.001
DISTANCIA_MIN_ESQUINAS = 3.0
INTERVALO_RESIEMBRA = 15      # Frames entre detecciones de esquinas
UMBRAL_PIEL = 3.0             # Distancia de Mahalanobis máxima en (Cr, Cb)
# El modelo de piel se reajusta en cada resiembra con la piel de la cara, para seguir cambios lentos de luz
ADAPTACION_PIEL = 0.2         # Peso de las muestras nuevas (0 = modelo fijo desde la inicialización)
UMBRAL_ADAPTACION_PIEL = 6.0  # Solo aprende de píxeles a menos de esta distancia del modelo actual

# --- Iluminación (CLAHE sobre la imagen de trabajo) ----------------------------------
ECUALIZAR = True
LIMITE_CLAHE = 2.0            # Recorte del histograma: más alto da más contraste y más ruido
CELDAS_CLAHE = (4, 4)         # Filas, columnas
ALFA_CLAHE = 0.2              # Peso de las tablas del frame nuevo en el promedio temporal
MAX_GANANCIA_CLAHE = 4.0      # Ganancia máxima aplicada al color

# --- Gestos por movimiento ------------------------------------------------------
PASO_REJILLA_GESTOS = 10      # Separación de los puntos de flujo en las ventanas laterales (px de trabajo)
UMBRAL_MOVIMIENTO_PX_S = 30.0 # Velocidad mínima (px de trabajo por segundo) para considerar un punto en movimiento
RADIO_VENTANA_GESTOS = 3      # Ventana de 7x7
ITERACIONES_GESTOS = 3
UMBRAL_TEXTURA = 2.0          # |gx| + |gy| mínimo para seguir un punto de la rejilla
AREA_MOVIMIENTO_CARAS = 0.5   # Área mínima en movimiento para que haya una mano, en áreas de cara
# Zona de cada mano, en tamaños de cara: a su lado desde VENTANA_SEPARACION hasta el borde de la imagen, de
# VENTANA_ARRIBA por encima de la cara a VENTANA_ABAJO por debajo, y delante del pecho hasta el centro de la cara
VENTANA_SEPARACION_CARAS = 0.6
VENTANA_ARRIBA_CARAS = 1.5
VENTANA_ABAJO_CARAS = 2.5
# Duraciones en segundos: no dependen de cuántos frames por segundo alcance a procesar el programa
SEGUNDOS_QUIETUD = 0.1        # Quietud que cierra un trazo
MAX_SEGUNDOS_TRAZO = 1.5
# Un trazo en el que la cabeza avanzó en el mismo sentido más de esta fracción es el cuerpo entero, no la mano
MAX_FRACCION_CABEZA = 0.5
TRAZO_MIN_CARAS = 0.5         # Desplazamiento mínimo de un trazo, en anchos de cara
SEGUNDOS_BLOQUEO_DESLIZAR = 1.0  # Tras un deslizamiento se ignora el primer trazo contrario que empiece en este tiempo
DESPLAZAMIENTO_MIN_CARAS = 1.5  # Desplazamiento mínimo de un deslizamiento
TRAZOS_SALUDO = 3             # Trazos horizontales alternos que forman un saludo
SEGUNDOS_ESPERA_CADENA = 0.8  # Tiempo sin trazos nuevos que cierra la cadena

# --- Forma de la mano (Gesture Recognizer) -----------------------------------------
HAND_MIN_CONFIDENCE = 0.5
MIN_CONFIANZA_FORMA = 0.5     # Por debajo, la forma la decide la regla de dedos estirados
MANOS_ASINCRONO = True        # Gesture Recognizer en su propio hilo; solo corre si hay una mano junto a la cara
INTERVALO_MANOS = 3           # Procesa 1 de cada N frames mientras está activo
PAUSA_MANOS_MS = 300          # Tras una pausa más larga se descartan los resultados anteriores
RAZON_DEDO_EXTENDIDO = 1.15   # |punta - muñeca| / |articulación media - muñeca|
RAZON_DEDO_DOBLADO = 1.0      # Entre ambos umbrales la forma se considera dudosa
PINZA_ABIERTA = 0.6           # |pulgar - índice| / tamaño de la palma con la mano abierta (pinza = 0)
PINZA_CERRADA = 0.15          # Puntas juntas (pinza = 1)
SEGUNDOS_FORMA_MANTENIDA = 0.5  # Una forma quieta durante este tiempo es un gesto
SEGUNDOS_OLVIDO_FORMA = 0.3   # Sin ver la forma durante más tiempo se reinicia la cuenta

# --- Gestos faciales ----------------------------------------------------------------
# Medida mínima de cada gesto: coeficientes de expresión de Face Landmarker (0-1), salvo la lengua, que es la fracción
# de la boca abierta con color de lengua. En reposo los videos de prueba no pasan de 0.37 en ninguno.
UMBRALES_CARA = {
    "sacar_lengua": 0.3,
    "boca_abierta": 0.6,
    "sonrisa": 0.6,
    "cejas_arriba": 0.5,
    "guino_izquierdo": 0.4,
    "guino_derecho": 0.4,
}
SEGUNDOS_GESTO_CARA = 0.3     # Tiempo mínimo por encima del umbral
FRACCION_REARME_CARA = 0.7    # El gesto se puede repetir tras bajar de esta fracción del umbral
DELTA_CR_LENGUA = 8.0         # Cuánto más roja (Cr) que la piel de las mejillas es la lengua
Y_MIN_LENGUA = 50.0           # Más oscuro es el interior de la boca
APERTURA_MIN_LENGUA = 0.03    # Separación de los labios / ancho de cara; con la boca cerrada solo se verían los labios

# --- Red ---------------------------------------------------------------------
UDP_IP = "127.0.0.1"
UDP_PORT = 5052
