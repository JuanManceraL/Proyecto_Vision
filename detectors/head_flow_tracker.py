from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np

import config
from vision.caracteristicas import detectar_esquinas
from vision.flujo_optico import lucas_kanade_piramidal
from vision.segmentacion import SkinModel, bgr_a_ycrcb

@dataclass
class FlowHeadData:
    centro_px: Tuple[float, float]
    escala: float  # Tamaño aparente respecto al de la inicialización
    velocidad_px: Tuple[float, float]
    caja_px: Tuple[float, float, float, float]
    puntos: np.ndarray

def estimar_similitud(origen: np.ndarray, destino: np.ndarray) -> Tuple[complex, complex]:
    # Mínimos cuadrados de destino = a * origen + t, con a = s * e^(i*theta), usando números complejos
    zo = origen[:, 0] + 1j * origen[:, 1]
    zd = destino[:, 0] + 1j * destino[:, 1]
    mo, md = zo.mean(), zd.mean()
    a = np.sum(np.conj(zo - mo) * (zd - md)) / max(np.sum(np.abs(zo - mo) ** 2), 1e-9)
    return a, md - a * mo

class HeadFlowTracker:
    def __init__(
        self,
        radio: int = config.RADIO_VENTANA_LK,
        iteraciones: int = config.ITERACIONES_LK,
        max_puntos: int = config.MAX_PUNTOS,
        min_puntos: int = config.MIN_PUNTOS,
        intervalo_resiembra: int = config.INTERVALO_RESIEMBRA,
        umbral_ida_vuelta: float = config.UMBRAL_IDA_VUELTA_PX,
        umbral_piel: float = config.UMBRAL_PIEL,
        adaptacion_piel: float = config.ADAPTACION_PIEL
    ):
        self.radio = radio
        self.iteraciones = iteraciones
        self.max_puntos = max_puntos
        self.min_puntos = min_puntos
        self.intervalo_resiembra = intervalo_resiembra
        self.umbral_ida_vuelta = umbral_ida_vuelta
        self.skin_model = SkinModel(umbral_piel)
        self.adaptacion_piel = adaptacion_piel
        self.activo = False
        self.puntos = np.zeros((0, 2), dtype=np.float32)

    def initialize(self, gris: np.ndarray, color: np.ndarray, caja_px: Tuple[float, float, float, float]) -> bool:
        x0, y0, x1, y1 = caja_px
        ancho, alto = x1 - x0, y1 - y0
        self.centro = complex((x0 + x1) / 2, (y0 + y1) / 2)
        self.tam_inicial = (ancho, alto)
        self.escala = 1.0
        self.velocidad = 0j

        zona = self._zona_piel(color, caja_px)
        if zona.size == 0:
            return False
        self.skin_model.fit(bgr_a_ycrcb(zona))

        self._fijar_semilla(self._sembrar(gris, color))
        self.activo = len(self.puntos) >= self.min_puntos
        return self.activo

    @staticmethod
    def _zona_piel(color: np.ndarray, caja_px) -> np.ndarray:
        # Mejillas y nariz, sin pelo ni fondo
        x0, y0, x1, y1 = caja_px
        ancho, alto = x1 - x0, y1 - y0
        return color[max(int(y0 + 0.45 * alto), 0):max(int(y0 + 0.75 * alto), 0),
                     max(int(x0 + 0.3 * ancho), 0):max(int(x0 + 0.7 * ancho), 0)]

    def _fijar_semilla(self, puntos: np.ndarray):
        # La pose se estima contra la semilla, no frame a frame, para no acumular error
        self.puntos = puntos
        self.semilla = puntos.copy()
        self.n_sembrados = len(puntos)
        self.centro_base = self.centro
        self.escala_base = self.escala
        self.frames_desde_siembra = 0

    def caja_actual(self) -> Tuple[float, float, float, float]:
        mitad_w = self.tam_inicial[0] * self.escala / 2
        mitad_h = self.tam_inicial[1] * self.escala / 2
        return (self.centro.real - mitad_w, self.centro.imag - mitad_h,
                self.centro.real + mitad_w, self.centro.imag + mitad_h)

    def _sembrar(self, gris: np.ndarray, color: np.ndarray) -> np.ndarray:
        alto, ancho = gris.shape
        x0, y0, x1, y1 = self.caja_actual()
        x0, y0 = max(int(x0), 0), max(int(y0), 0)
        x1, y1 = min(int(x1), ancho), min(int(y1), alto)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return np.zeros((0, 2), dtype=np.float32)

        # Esquinas de Harris solo sobre la piel dentro de la caja de la cara
        mascara = self.skin_model.segment(bgr_a_ycrcb(color[y0:y1, x0:x1]))
        esquinas = detectar_esquinas(gris[y0:y1, x0:x1], self.max_puntos, config.CALIDAD_HARRIS,
                                     config.DISTANCIA_MIN_ESQUINAS, mascara)
        return esquinas + np.array([x0, y0], dtype=np.float32)

    def _seguir(self, piramide_ant, gradientes_ant, piramide, gradientes, prevision: np.ndarray):
        n = config.NIVELES_CABEZA
        nuevos, ok = lucas_kanade_piramidal(piramide_ant[:n], piramide[:n], self.puntos, self.radio,
                                            self.iteraciones, gradientes_ant=gradientes_ant[:n], estimacion=prevision)
        # Verificación ida y vuelta: descarta puntos que no regresan a su origen
        vuelta, ok_vuelta = lucas_kanade_piramidal(piramide[:n], piramide_ant[:n], nuevos, self.radio, self.iteraciones,
                                                   gradientes_ant=gradientes[:n], estimacion=-prevision)
        ok &= ok_vuelta & (np.linalg.norm(vuelta - self.puntos, axis=1) < self.umbral_ida_vuelta)
        return nuevos, ok

    def update(self, piramide_ant: List[np.ndarray], gradientes_ant, piramide: List[np.ndarray],
               gradientes, color: np.ndarray) -> Optional[FlowHeadData]:
        if not self.activo:
            return None

        piramides = (piramide_ant, gradientes_ant, piramide, gradientes)
        nuevos, ok = self._seguir(*piramides, np.zeros(2, dtype=np.float32))
        # Si se pierden muchos puntos la cabeza se movió más de lo que alcanza LK: se reintenta suponiendo que
        # sigue a la velocidad anterior. No se usa siempre porque falla cuando la cabeza cambia de sentido.
        if ok.sum() < max(self.min_puntos, len(self.puntos) // 2) and self.velocidad != 0:
            prevision = np.array([self.velocidad.real, self.velocidad.imag], dtype=np.float32)
            nuevos_prev, ok_prev = self._seguir(*piramides, prevision)
            if ok_prev.sum() > ok.sum():
                nuevos, ok = nuevos_prev, ok_prev
        if ok.sum() < self.min_puntos:
            self.activo = False
            return None

        self.puntos, self.semilla = nuevos[ok], self.semilla[ok]
        origen, destino = self.semilla, self.puntos
        a, t = estimar_similitud(origen, destino)
        # Segundo ajuste sin los puntos que no siguen el movimiento de la cabeza
        residuo = np.abs(a * (origen[:, 0] + 1j * origen[:, 1]) + t - (destino[:, 0] + 1j * destino[:, 1]))
        inliers = residuo < max(1.0, 3 * np.median(residuo))
        if inliers.sum() >= self.min_puntos:
            self.puntos, self.semilla = destino[inliers], origen[inliers]
            a, t = estimar_similitud(self.semilla, self.puntos)

        centro_ant = self.centro
        self.centro = complex(a * self.centro_base + t)
        self.escala = float(self.escala_base * abs(a))

        self.frames_desde_siembra += 1
        if self.frames_desde_siembra >= self.intervalo_resiembra or len(self.puntos) < self.n_sembrados // 2:
            if self.adaptacion_piel > 0:
                zona = self._zona_piel(color, self.caja_actual())
                if zona.size:
                    self.skin_model.update(bgr_a_ycrcb(zona), self.adaptacion_piel, config.UMBRAL_ADAPTACION_PIEL)
            nuevos_puntos = self._sembrar(piramide[0], color)
            if len(nuevos_puntos) >= self.min_puntos:
                self._fijar_semilla(nuevos_puntos)

        velocidad = self.velocidad = self.centro - centro_ant
        return FlowHeadData(
            centro_px=(self.centro.real, self.centro.imag),
            escala=self.escala,
            velocidad_px=(velocidad.real, velocidad.imag),
            caja_px=self.caja_actual(),
            puntos=self.puntos
        )
