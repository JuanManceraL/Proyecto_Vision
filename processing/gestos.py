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

def alternan(anterior: np.ndarray, actual: np.ndarray) -> bool:
    return es_horizontal(anterior) and es_horizontal(actual) and anterior[0] * actual[0] < 0

def es_saludo(trazos: List[np.ndarray], trazos_saludo: int = config.TRAZOS_SALUDO) -> bool:
    # Trazos horizontales consecutivos en sentidos opuestos, en cualquier punto de la cadena
    racha = mejor = 1
    for anterior, actual in zip(trazos, trazos[1:]):
        racha = racha + 1 if alternan(anterior, actual) else 1
        mejor = max(mejor, racha)
    return mejor >= trazos_saludo

# Formas que, mantenidas con la mano quieta, son un gesto. La mano abierta no: es la postura de reposo y del saludo
GESTOS_FORMA = {
    "cerrada": "agarrar",
    "indice": "indice",
    "victoria": "victoria",
    "pulgar_arriba": "pulgar_arriba",
    "pulgar_abajo": "pulgar_abajo",
    "te_quiero": "te_quiero",
}

Rect = Tuple[int, int, int, int]

def asignar_manos(manos, ventanas: Dict[str, List[Rect]], ancho: int, alto: int) -> Dict:
    # Cada mano detectada se asigna a la zona que contiene su centro
    asignadas = {}
    for mano in manos:
        x, y = mano.centro_norm[0] * ancho, mano.centro_norm[1] * alto
        for lado, rectangulos in ventanas.items():
            if any(x0 <= x < x1 and y0 <= y < y1 for x0, y0, x1, y1 in rectangulos):
                asignadas.setdefault(lado, mano)
    return asignadas

class MotionGestureDetector:
    def __init__(
        self,
        paso: int = config.PASO_REJILLA_GESTOS,
        radio: int = config.RADIO_VENTANA_GESTOS,
        iteraciones: int = config.ITERACIONES_GESTOS,
        umbral_px_s: float = config.UMBRAL_MOVIMIENTO_PX_S,
        umbral_textura: float = config.UMBRAL_TEXTURA,
        area_min_caras: float = config.AREA_MOVIMIENTO_CARAS,
        separacion: float = config.VENTANA_SEPARACION_CARAS,
        arriba: float = config.VENTANA_ARRIBA_CARAS,
        abajo: float = config.VENTANA_ABAJO_CARAS,
        segundos_quietud: float = config.SEGUNDOS_QUIETUD,
        max_segundos_trazo: float = config.MAX_SEGUNDOS_TRAZO,
        trazo_min: float = config.TRAZO_MIN_CARAS,
        max_fraccion_cabeza: float = config.MAX_FRACCION_CABEZA,
        segundos_espera: float = config.SEGUNDOS_ESPERA_CADENA,
        desplazamiento_min: float = config.DESPLAZAMIENTO_MIN_CARAS,
        segundos_bloqueo: float = config.SEGUNDOS_BLOQUEO_DESLIZAR,
        segundos_forma: float = config.SEGUNDOS_FORMA_MANTENIDA,
        segundos_olvido: float = config.SEGUNDOS_OLVIDO_FORMA
    ):
        self.paso = paso
        self.radio = radio
        self.iteraciones = iteraciones
        self.umbral_px_s = umbral_px_s
        self.umbral_textura = umbral_textura
        self.area_min_caras = area_min_caras
        self.separacion = separacion
        self.arriba = arriba
        self.abajo = abajo
        self.segundos_quietud = segundos_quietud
        self.max_segundos_trazo = max_segundos_trazo
        self.trazo_min = trazo_min
        self.max_fraccion_cabeza = max_fraccion_cabeza
        self.segundos_espera = segundos_espera
        self.desplazamiento_min = desplazamiento_min
        self.segundos_bloqueo = segundos_bloqueo
        self.segundos_forma = segundos_forma
        self.segundos_olvido = segundos_olvido

        lados = ("derecha", "izquierda")
        self.segmentos: Dict[str, List[np.ndarray]] = {lado: [] for lado in lados}
        # Tiempos acumulados en segundos
        self.duracion = {lado: 0.0 for lado in lados}
        self.cabeza_segmento = {lado: np.zeros(2, dtype=np.float32) for lado in lados}
        self.quietud = {lado: 0.0 for lado in lados}
        self.cadenas: Dict[str, List[np.ndarray]] = {lado: [] for lado in lados}
        self.espera = {lado: 0.0 for lado in lados}
        # Instante en que empezó el segmento en curso y el último trazo cerrado
        self.inicio_segmento = {lado: 0.0 for lado in lados}
        self.inicio_trazo = {lado: 0.0 for lado in lados}
        # Tras un deslizamiento: (dirección, instante hasta el que se ignora la vuelta de la mano)
        self.vuelta_pendiente: Dict[str, Optional[Tuple[np.ndarray, float]]] = {lado: None for lado in lados}
        self.t_anterior: Optional[float] = None
        self.velocidades: Dict[str, Optional[np.ndarray]] = {}
        self.manos: Dict = {}
        self.formas_gesto: Dict[str, List[str]] = {lado: [] for lado in lados}
        # Por lado: [forma, inicio con la mano quieta, última vez vista, ya emitida]
        self.forma_mantenida: Dict[str, Optional[list]] = {lado: None for lado in lados}

    @property
    def formas(self) -> Dict[str, str]:
        return {lado: mano.forma for lado, mano in self.manos.items() if mano.forma}

    @property
    def activo(self) -> bool:
        # Hay una mano en movimiento o un gesto a medias: vale la pena mirar su forma
        return (any(v is not None for v in self.velocidades.values())
                or any(self.segmentos.values()) or any(self.cadenas.values()))

    def ventanas(self, caja_cara, ancho: int, alto: int) -> Dict[str, List[Rect]]:
        x0, y0, x1, y1 = caja_cara
        w, h = x1 - x0, y1 - y0
        centro = int((x0 + x1) / 2)
        arriba, abajo = max(int(y0 - self.arriba * h), 0), min(int(y1 + self.abajo * h), alto)
        pecho = min(int(y1 + 0.3 * h), alto)  # Delante del pecho, bajo la barbilla
        lado_izq, lado_der = max(int(x0 - self.separacion * w), 0), min(int(x1 + self.separacion * w), ancho)
        # La zona a la izquierda de la imagen es la de la mano derecha del usuario
        candidatas = {
            "derecha": [(0, arriba, lado_izq, abajo), (lado_izq, pecho, centro, abajo)],
            "izquierda": [(lado_der, arriba, ancho, abajo), (centro, pecho, lado_der, abajo)],
        }
        zonas = {}
        for lado, rectangulos in candidatas.items():
            validos = [r for r in rectangulos if r[2] - r[0] >= 2 * self.paso and r[3] - r[1] >= 2 * self.paso]
            if validos:
                zonas[lado] = validos
        return zonas

    def update(self, piramide_ant, gradientes_ant, piramide, caja_cara, velocidad_cabeza, t: float,
               manos: Optional[Dict] = None) -> List[Dict[str, str]]:
        # t: instante del frame en segundos
        dt = 0.0 if self.t_anterior is None else t - self.t_anterior
        self.t_anterior = t
        # Umbral en píxeles entre los dos frames procesados; el primero no tiene dt y se supone a 30 fps
        umbral = self.umbral_px_s * (dt if dt > 0 else 1 / 30)
        alto, ancho = piramide[0].shape
        ancho_cara = caja_cara[2] - caja_cara[0]
        vel_cabeza = np.asarray(velocidad_cabeza, dtype=np.float32)
        eventos = []
        self.velocidades = {}
        self.manos = manos or {}

        # Puntos de rejilla que deben moverse: media cara de área
        min_puntos = self.area_min_caras * ancho_cara * (caja_cara[3] - caja_cara[1]) / self.paso ** 2
        for lado, rectangulos in self.ventanas(caja_cara, ancho, alto).items():
            rejilla = np.concatenate([np.stack(np.meshgrid(np.arange(x0, x1, self.paso), np.arange(y0, y1, self.paso)),
                                               axis=-1).reshape(-1, 2) for x0, y0, x1, y1 in rectangulos])
            xs, ys = rejilla[:, 0], rejilla[:, 1]
            rejilla = rejilla.astype(np.float32)

            # Sin gradiente el flujo no se puede estimar: se descartan antes de Lucas-Kanade
            base = gradientes_ant[0]  # Canales: imagen, gx, gy
            textura = np.abs(base[ys, xs, 1]) + np.abs(base[ys, xs, 2])
            rejilla = rejilla[textura > self.umbral_textura]

            # Para la dirección de la mano basta una estimación gruesa
            nuevos, ok = lucas_kanade_piramidal(piramide_ant, piramide, rejilla, self.radio,
                                                self.iteraciones, gradientes_ant=gradientes_ant)
            desplazamiento = (nuevos - rejilla)[ok]
            # Se mueve la mano si no se mueve como el fondo (quieto) ni como la cabeza y el cuerpo
            moviendo = ((np.linalg.norm(desplazamiento, axis=1) > umbral)
                        & (np.linalg.norm(desplazamiento - vel_cabeza, axis=1) > umbral))

            velocidad = None
            if moviendo.sum() >= min_puntos:
                velocidad = desplazamiento[moviendo].mean(0)
            self.velocidades[lado] = velocidad

            trazo = self._actualizar_segmento(lado, velocidad, vel_cabeza, t, dt)
            gesto = self._actualizar_cadena(lado, trazo, ancho_cara, dt)
            evento = self._con_forma(lado, gesto, velocidad is not None)
            if evento:
                eventos.append(evento)
            # Un temblor de la mano no reinicia la cuenta de una forma mantenida; desplazarla, sí
            segmento = self.segmentos[lado]
            desplazada = ((trazo is not None and np.linalg.norm(trazo) >= self.trazo_min * ancho_cara)
                          or (segmento and np.linalg.norm(np.sum(segmento, axis=0)) >= self.trazo_min * ancho_cara))
            evento = self._forma_mantenida(lado, t, not desplazada)
            if evento:
                eventos.append(evento)

        # Las dos manos haciendo el mismo gesto a la vez son un solo gesto
        if len(eventos) == 2 and eventos[0]["mano"] != eventos[1]["mano"] and eventos[0]["gesto"] == eventos[1]["gesto"]:
            eventos = [{**eventos[0], "mano": "ambas"}]
        return eventos

    def _forma_mantenida(self, lado: str, t: float, quieta: bool) -> Optional[Dict[str, str]]:
        forma = self.formas.get(lado)
        estado = self.forma_mantenida[lado]
        if forma:
            if estado is None or estado[0] != forma:
                estado = self.forma_mantenida[lado] = [forma, t, t, False]
            estado[2] = t
        elif estado is not None and t - estado[2] > self.segundos_olvido:
            self.forma_mantenida[lado] = None
            return None
        if estado is None or estado[3] or estado[0] not in GESTOS_FORMA:
            return None
        if not quieta:
            estado[1] = t  # La cuenta empieza cuando la mano se detiene
            return None
        if t - estado[1] + 1e-6 < self.segundos_forma:
            return None
        estado[3] = True
        return {"mano": lado, "gesto": GESTOS_FORMA[estado[0]], "forma": estado[0]}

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
        # Desplazar el puño cerrado es arrastrar
        if gesto.startswith("deslizar_") and forma == "cerrada":
            gesto = gesto.replace("deslizar_", "arrastrar_")
        evento = {"mano": lado, "gesto": gesto}
        if forma:
            evento["forma"] = forma
        return evento

    def _actualizar_segmento(self, lado: str, velocidad: Optional[np.ndarray], vel_cabeza: np.ndarray,
                             t: float, dt: float) -> Optional[np.ndarray]:
        # Devuelve el desplazamiento total de un trazo cuando termina
        segmento = self.segmentos[lado]
        if velocidad is not None:
            self.quietud[lado] = 0.0
            # Un cambio de sentido cierra el trazo actual y empieza otro
            if segmento and np.dot(velocidad, np.sum(segmento, axis=0)) < 0:
                trazo = self._cerrar_trazo(lado, segmento)
                self.segmentos[lado] = [velocidad]
                self.cabeza_segmento[lado] = vel_cabeza.copy()
                self.inicio_segmento[lado] = t
                return trazo
            if segmento:
                self.duracion[lado] += dt
            else:
                self.inicio_segmento[lado] = t
            segmento.append(velocidad)
            self.cabeza_segmento[lado] += vel_cabeza
            if self.duracion[lado] + 1e-6 < self.max_segundos_trazo:
                return None
        elif not segmento:
            return None
        else:
            self.quietud[lado] += dt
            if self.quietud[lado] + 1e-6 < self.segundos_quietud:
                return None

        self.segmentos[lado] = []
        trazo = self._cerrar_trazo(lado, segmento)
        self.cabeza_segmento[lado] = np.zeros(2, dtype=np.float32)
        return trazo

    def _cerrar_trazo(self, lado: str, segmento: List[np.ndarray]) -> Optional[np.ndarray]:
        self.duracion[lado] = self.quietud[lado] = 0.0
        self.inicio_trazo[lado] = self.inicio_segmento[lado]
        trazo = np.sum(segmento, axis=0)
        largo = np.linalg.norm(trazo)
        # Si la cabeza recorrió buena parte del trazo en el mismo sentido se movió el cuerpo, no la mano
        avance_cabeza = np.dot(self.cabeza_segmento[lado], trazo) / max(largo, 1e-6)
        return None if avance_cabeza > self.max_fraccion_cabeza * largo else trazo

    def _actualizar_cadena(self, lado: str, trazo: Optional[np.ndarray], ancho_cara: float, dt: float) -> Optional[str]:
        cadena = self.cadenas[lado]
        # La mano volviendo tras un deslizamiento no cuenta
        if trazo is not None and self.vuelta_pendiente[lado] is not None:
            direccion, limite = self.vuelta_pendiente[lado]
            self.vuelta_pendiente[lado] = None
            if np.dot(direccion, trazo) < 0 and self.inicio_trazo[lado] < limite:
                return None
        if trazo is not None and np.linalg.norm(trazo) >= self.trazo_min * ancho_cara:
            vaiven = bool(cadena) and alternan(cadena[-1], trazo)
            cadena.append(trazo)
            self.espera[lado] = 0.0
            # El saludo se emite en cuanto se completa, sin esperar a que la mano pare
            if es_saludo(cadena):
                self.cadenas[lado] = []
                return "saludo"
            # Un trazo largo que no es la vuelta de un vaivén es un deslizamiento, y se emite al terminar
            if not vaiven and np.linalg.norm(trazo) >= self.desplazamiento_min * ancho_cara:
                self.cadenas[lado] = []
                self.vuelta_pendiente[lado] = (trazo, self.t_anterior + self.segundos_bloqueo)
                return direccion_trazo(trazo)
            return None
        if not cadena or self.segmentos[lado]:
            return None

        # Sin trazos nuevos durante un rato la cadena se descarta
        self.espera[lado] += dt
        if self.espera[lado] + 1e-6 >= self.segundos_espera:
            self.cadenas[lado] = []
        return None
