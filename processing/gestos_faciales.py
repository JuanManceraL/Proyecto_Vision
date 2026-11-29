from typing import Dict, List, Optional
import cv2
import numpy as np

import config
from vision.segmentacion import bgr_a_ycrcb

# Contorno interior de los labios en la malla de MediaPipe (478 puntos)
BOCA_INTERIOR = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
MEJILLAS = (50, 280)
LABIO_SUPERIOR, LABIO_INFERIOR = 13, 14

def fraccion_lengua(rgb: np.ndarray, puntos_px: np.ndarray, delta_cr: float = config.DELTA_CR_LENGUA,
                    y_min: float = config.Y_MIN_LENGUA, apertura_min: float = config.APERTURA_MIN_LENGUA) -> float:
    # Fracción de la boca abierta con color de lengua: más roja (Cr) que la piel de las mejillas y no oscura
    ancho_cara = max(np.ptp(puntos_px[:, 0]), 1.0)
    if np.linalg.norm(puntos_px[LABIO_SUPERIOR] - puntos_px[LABIO_INFERIOR]) < apertura_min * ancho_cara:
        return 0.0
    poligono = puntos_px[BOCA_INTERIOR]
    x0, y0 = np.floor(poligono.min(0)).astype(int)
    x1, y1 = np.ceil(poligono.max(0)).astype(int) + 1
    alto, ancho = rgb.shape[:2]
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, ancho), min(y1, alto)
    if (x1 - x0) * (y1 - y0) < 20:
        return 0.0
    mascara = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    cv2.fillPoly(mascara, [np.round(poligono - (x0, y0)).astype(np.int32)], 1)
    if mascara.sum() < 10:
        return 0.0

    # Referencia de piel: mediana de Cr en un parche de cada mejilla
    radio = max(int(0.02 * ancho_cara), 2)
    cr_piel = []
    for indice in MEJILLAS:
        cx, cy = np.round(puntos_px[indice]).astype(int)
        parche = rgb[max(cy - radio, 0):cy + radio, max(cx - radio, 0):cx + radio, ::-1]
        if parche.size:
            cr_piel.append(np.median(bgr_a_ycrcb(parche)[..., 1]))
    if not cr_piel:
        return 0.0

    boca = bgr_a_ycrcb(rgb[y0:y1, x0:x1, ::-1])[mascara.astype(bool)]
    lengua = (boca[:, 1] > np.mean(cr_piel) + delta_cr) & (boca[:, 0] > y_min)
    return float(lengua.mean())

def medidas_cara(expresiones: Dict[str, float], lengua: float) -> Dict[str, float]:
    # Una medida por gesto, comparable con su umbral en config.UMBRALES_CARA
    ojo_izq, ojo_der = expresiones["eyeBlinkLeft"], expresiones["eyeBlinkRight"]
    return {
        "sacar_lengua": lengua,
        "boca_abierta": expresiones["jawOpen"],
        "sonrisa": (expresiones["mouthSmileLeft"] + expresiones["mouthSmileRight"]) / 2,
        "cejas_arriba": max(expresiones["browInnerUp"],
                            (expresiones["browOuterUpLeft"] + expresiones["browOuterUpRight"]) / 2),
        # Guiño: un ojo cerrado y el otro abierto; parpadear con los dos no cuenta
        "guino_izquierdo": ojo_izq - ojo_der,
        "guino_derecho": ojo_der - ojo_izq,
    }

class FacialGestureDetector:
    # Un gesto se emite cuando su medida supera el umbral durante segundos_min, y se rearma al bajar de
    # fraccion_rearme * umbral (histéresis)
    def __init__(self, umbrales: Dict[str, float] = None, segundos_min: float = config.SEGUNDOS_GESTO_CARA,
                 fraccion_rearme: float = config.FRACCION_REARME_CARA):
        self.umbrales = umbrales or config.UMBRALES_CARA
        self.segundos_min = segundos_min
        self.fraccion_rearme = fraccion_rearme
        self.inicio: Dict[str, Optional[float]] = {g: None for g in self.umbrales}
        self.emitido = {g: False for g in self.umbrales}
        self.medidas: Dict[str, float] = {}

    def update(self, expresiones: Dict[str, float], lengua: float, t: float) -> List[Dict[str, str]]:
        self.medidas = medidas_cara(expresiones, lengua)
        activos = {g for g, umbral in self.umbrales.items() if self.medidas[g] >= umbral}
        # Con la lengua fuera la boca también está abierta: cuenta solo la lengua
        if "sacar_lengua" in activos:
            activos.discard("boca_abierta")

        eventos = []
        for gesto, umbral in self.umbrales.items():
            if gesto in activos:
                if self.inicio[gesto] is None:
                    self.inicio[gesto] = t
                if not self.emitido[gesto] and t - self.inicio[gesto] + 1e-6 >= self.segundos_min:
                    self.emitido[gesto] = True
                    eventos.append({"gesto": gesto, "origen": "cara"})
            else:
                self.inicio[gesto] = None
                if self.medidas[gesto] < self.fraccion_rearme * umbral:
                    self.emitido[gesto] = False
        return eventos
