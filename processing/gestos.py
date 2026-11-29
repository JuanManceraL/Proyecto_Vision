from collections import Counter
from typing import Dict, List, Optional, Tuple
import numpy as np

import config
from vision.flujo_optico import lucas_kanade_piramidal

def es_horizontal(trazo: np.ndarray) -> bool:
    return abs(trazo[0]) >= abs(trazo[1])

def direccion_trazo(trazo: np.ndarray) -> str:
    # La imagen no está en espejo: hacia la izquierda de la imagen es hacia la derecha del usuario
    if es_horizontal(trazo):
        return "deslizar_derecha" if trazo[0] < 0 else "deslizar_izquierda"
    return "deslizar_arriba" if trazo[1] < 0 else "deslizar_abajo"

def clasificar_cadena(
    trazos: List[np.ndarray],
    ancho_cara: float,
    trazos_saludo: int = config.TRAZOS_SALUDO,
    desplazamiento_min: float = config.DESPLAZAMIENTO_MIN_CARAS
) -> Optional[str]:
    # Trazos horizontales consecutivos en sentidos opuestos forman un saludo, en cualquier punto de la cadena
    racha = mejor = 1
    for anterior, actual in zip(trazos, trazos[1:]):
        alterna = es_horizontal(anterior) and es_horizontal(actual) and anterior[0] * actual[0] < 0
        racha = racha + 1 if alterna else 1
        mejor = max(mejor, racha)
    if mejor >= trazos_saludo:
        return "saludo"

    # Si no, solo cuenta el primer trazo; el resto suele ser el regreso de la mano
    if np.linalg.norm(trazos[0]) >= desplazamiento_min * ancho_cara:
        return direccion_trazo(trazos[0])
    return None

def asignar_formas(manos, ventanas: Dict[str, Tuple[int, int, int, int]], ancho: int, alto: int) -> Dict[str, str]:
    # Cada mano detectada se asigna a la ventana lateral que contiene su centro
    formas = {}
    for mano in manos:
        x, y = mano.centro_norm[0] * ancho, mano.centro_norm[1] * alto
        for lado, (x0, y0, x1, y1) in ventanas.items():
            if mano.forma and x0 <= x < x1 and y0 <= y < y1:
                formas.setdefault(lado, mano.forma)
    return formas

class MotionGestureDetector:
    def __init__(
        self,
        paso: int = config.PASO_REJILLA_GESTOS,
        radio: int = config.RADIO_VENTANA_GESTOS,
        iteraciones: int = config.ITERACIONES_GESTOS,
        umbral_px: float = config.UMBRAL_MOVIMIENTO_PX,
        umbral_textura: float = config.UMBRAL_TEXTURA,
        fraccion_min: float = config.FRACCION_MOVIMIENTO,
        frames_quietud: int = config.FRAMES_QUIETUD,
        max_frames: int = config.MAX_FRAMES_GESTO,
        trazo_min: float = config.TRAZO_MIN_CARAS,
        frames_espera: int = config.FRAMES_ESPERA_CADENA
    ):
        self.paso = paso
        self.radio = radio
        self.iteraciones = iteraciones
        self.umbral_px = umbral_px
        self.umbral_textura = umbral_textura
        self.fraccion_min = fraccion_min
        self.frames_quietud = frames_quietud
        self.max_frames = max_frames
        self.trazo_min = trazo_min
        self.frames_espera = frames_espera

        lados = ("derecha", "izquierda")
        self.segmentos: Dict[str, List[np.ndarray]] = {lado: [] for lado in lados}
        self.quietud = {lado: 0 for lado in lados}
        self.cadenas: Dict[str, List[np.ndarray]] = {lado: [] for lado in lados}
        self.espera = {lado: 0 for lado in lados}
        self.velocidades: Dict[str, Optional[np.ndarray]] = {}
        self.formas: Dict[str, str] = {}
        self.formas_gesto: Dict[str, List[str]] = {lado: [] for lado in lados}

    @property
    def activo(self) -> bool:
        # Hay una mano en movimiento o un gesto a medias: vale la pena mirar su forma
        return (any(v is not None for v in self.velocidades.values())
                or any(self.segmentos.values()) or any(self.cadenas.values()))

    def ventanas(self, caja_cara, ancho: int, alto: int) -> Dict[str, Tuple[int, int, int, int]]:
        x0, y0, x1, y1 = caja_cara
        w, h = x1 - x0, y1 - y0
        # A la altura de la cara, sin llegar a hombros ni torso
        arriba, abajo = max(int(y0 - 1.0 * h), 0), min(int(y1 + 0.4 * h), alto)
        # Ventana a la izquierda de la imagen = mano derecha del usuario
        candidatas = {
            "derecha": (max(int(x0 - 4.0 * w), 0), arriba, max(int(x0 - 0.8 * w), 0), abajo),
            "izquierda": (min(int(x1 + 0.8 * w), ancho), arriba, min(int(x1 + 4.0 * w), ancho), abajo),
        }
        return {lado: v for lado, v in candidatas.items() if v[2] - v[0] >= 2 * self.paso and v[3] - v[1] >= 2 * self.paso}

    def update(self, piramide_ant, gradientes_ant, piramide, caja_cara, velocidad_cabeza,
               formas: Optional[Dict[str, str]] = None) -> List[Dict[str, str]]:
        alto, ancho = piramide[0].shape
        ancho_cara = caja_cara[2] - caja_cara[0]
        vel_cabeza = np.asarray(velocidad_cabeza, dtype=np.float32)
        eventos = []
        self.velocidades = {}
        self.formas = formas or {}

        for lado, (x0, y0, x1, y1) in self.ventanas(caja_cara, ancho, alto).items():
            xs, ys = np.meshgrid(np.arange(x0, x1, self.paso), np.arange(y0, y1, self.paso))
            rejilla = np.stack([xs.ravel(), ys.ravel()], axis=1).astype(np.float32)
            n_rejilla = len(rejilla)

            # Sin gradiente el flujo no se puede estimar: se descartan antes de Lucas-Kanade
            base = gradientes_ant[0]  # Canales: imagen, gx, gy
            textura = np.abs(base[ys.ravel(), xs.ravel(), 1]) + np.abs(base[ys.ravel(), xs.ravel(), 2])
            rejilla = rejilla[textura > self.umbral_textura]

            # Para la dirección de la mano basta una estimación gruesa
            nuevos, ok = lucas_kanade_piramidal(piramide_ant, piramide, rejilla, self.radio,
                                                self.iteraciones, gradientes_ant=gradientes_ant)
            desplazamiento = (nuevos - rejilla)[ok]
            # Se mueve la mano si no se mueve como el fondo (quieto) ni como la cabeza y el cuerpo
            moviendo = ((np.linalg.norm(desplazamiento, axis=1) > self.umbral_px)
                        & (np.linalg.norm(desplazamiento - vel_cabeza, axis=1) > self.umbral_px))

            velocidad = None
            if moviendo.sum() >= self.fraccion_min * n_rejilla:
                velocidad = desplazamiento[moviendo].mean(0)
            self.velocidades[lado] = velocidad

            trazo = self._actualizar_segmento(lado, velocidad)
            gesto = self._actualizar_cadena(lado, trazo, ancho_cara)
            evento = self._con_forma(lado, gesto, velocidad is not None)
            if evento:
                eventos.append(evento)
        return eventos

    def _con_forma(self, lado: str, gesto: Optional[str], moviendo: bool) -> Optional[Dict[str, str]]:
        # Formas vistas mientras dura el gesto; la más frecuente lo acompaña
        en_curso = moviendo or self.segmentos[lado] or self.cadenas[lado]
        if lado in self.formas and (en_curso or gesto):
            self.formas_gesto[lado].append(self.formas[lado])
        if not gesto:
            if not en_curso:
                self.formas_gesto[lado] = []
            return None

        vistas = self.formas_gesto[lado]
        self.formas_gesto[lado] = []
        forma = Counter(vistas).most_common(1)[0][0] if vistas else None
        # Agitar el puño no es un saludo
        if gesto == "saludo" and forma == "cerrada":
            return None
        evento = {"mano": lado, "gesto": gesto}
        if forma:
            evento["forma"] = forma
        return evento

    def _actualizar_segmento(self, lado: str, velocidad: Optional[np.ndarray]) -> Optional[np.ndarray]:
        # Devuelve el desplazamiento total de un trazo cuando termina
        segmento = self.segmentos[lado]
        if velocidad is not None:
            self.quietud[lado] = 0
            # Un cambio de sentido cierra el trazo actual y empieza otro
            if segmento and np.dot(velocidad, np.sum(segmento, axis=0)) < 0:
                self.segmentos[lado] = [velocidad]
                return np.sum(segmento, axis=0)
            segmento.append(velocidad)
            if len(segmento) < self.max_frames:
                return None
        elif not segmento:
            return None
        else:
            self.quietud[lado] += 1
            if self.quietud[lado] < self.frames_quietud:
                return None

        self.segmentos[lado] = []
        return np.sum(segmento, axis=0)

    def _actualizar_cadena(self, lado: str, trazo: Optional[np.ndarray], ancho_cara: float) -> Optional[str]:
        cadena = self.cadenas[lado]
        if trazo is not None and np.linalg.norm(trazo) >= self.trazo_min * ancho_cara:
            cadena.append(trazo)
            self.espera[lado] = 0
            # El saludo se emite en cuanto se completa, sin esperar a que la mano pare
            if clasificar_cadena(cadena, ancho_cara) == "saludo":
                self.cadenas[lado] = []
                return "saludo"
            return None
        if not cadena or self.segmentos[lado]:
            return None

        # La cadena se clasifica cuando la mano lleva un rato sin empezar otro trazo
        self.espera[lado] += 1
        if self.espera[lado] < self.frames_espera:
            return None
        self.cadenas[lado] = []
        return clasificar_cadena(cadena, ancho_cara)
