from typing import List
import numpy as np

# Aproximación binomial de la Gaussiana (sigma ~ 1)
KERNEL_PIRAMIDE = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16

def reducir(img: np.ndarray) -> np.ndarray:
    # Suavizado Gaussiano separable evaluado solo en filas y columnas pares, las que sobreviven al submuestreo
    alto, ancho = img.shape
    p = np.pad(img.astype(np.float32, copy=False), 2, mode="reflect")
    horizontal = sum(peso * p[:, i:i + ancho:2] for i, peso in enumerate(KERNEL_PIRAMIDE))
    return sum(peso * horizontal[i:i + alto:2, :] for i, peso in enumerate(KERNEL_PIRAMIDE))

def piramide_gaussiana(img: np.ndarray, niveles: int) -> List[np.ndarray]:
    piramide = [img.astype(np.float32, copy=False)]
    for _ in range(niveles - 1):
        piramide.append(reducir(piramide[-1]))
    return piramide
