from typing import Optional, Tuple
import numpy as np

import config

# Índices de la mano de MediaPipe (21 puntos)
MUNECA = 0
# (punta, articulación media) de índice, medio, anular y meñique; el pulgar se ocluye demasiado
DEDOS = ((8, 6), (12, 10), (16, 14), (20, 18))
# Categorías de Gesture Recognizer (red pre-entrenada de MediaPipe)
FORMAS_RED = {
    "Open_Palm": "abierta",
    "Closed_Fist": "cerrada",
    "Pointing_Up": "indice",
    "Victory": "victoria",
    "Thumb_Up": "pulgar_arriba",
    "Thumb_Down": "pulgar_abajo",
    "ILoveYou": "te_quiero",
}
PULGAR, INDICE, BASE_MEDIO = 4, 8, 9
FORMAS = {
    (1, 1, 1, 1): "abierta",
    (0, 0, 0, 0): "cerrada",
    (1, 0, 0, 0): "indice",
    (1, 1, 0, 0): "victoria",
}

def dedos_extendidos(
    puntos_mundo: np.ndarray,
    razon_extendido: float = config.RAZON_DEDO_EXTENDIDO,
    razon_doblado: float = config.RAZON_DEDO_DOBLADO
) -> Optional[Tuple[int, ...]]:
    # Estirado, la punta queda más lejos de la muñeca que la articulación media; doblado, más cerca
    estados = []
    for punta, media in DEDOS:
        razon = (np.linalg.norm(puntos_mundo[punta] - puntos_mundo[MUNECA])
                 / max(np.linalg.norm(puntos_mundo[media] - puntos_mundo[MUNECA]), 1e-6))
        if razon > razon_extendido:
            estados.append(1)
        elif razon < razon_doblado:
            estados.append(0)
        else:
            return None
    return tuple(estados)

def clasificar_forma(puntos_mundo: np.ndarray) -> Optional[str]:
    estados = dedos_extendidos(puntos_mundo)
    return FORMAS.get(estados) if estados else None

def apertura_pinza(
    puntos_mundo: np.ndarray,
    abierta: float = config.PINZA_ABIERTA,
    cerrada: float = config.PINZA_CERRADA
) -> float:
    # 0 con pulgar e índice separados, 1 con las puntas juntas; relativo al tamaño de la palma
    palma = max(np.linalg.norm(puntos_mundo[BASE_MEDIO] - puntos_mundo[MUNECA]), 1e-6)
    razon = np.linalg.norm(puntos_mundo[PULGAR] - puntos_mundo[INDICE]) / palma
    return float(np.clip((abierta - razon) / (abierta - cerrada), 0.0, 1.0))
