from typing import List
import numpy as np

from vision.filtros import convolucion_separable

# Aproximación binomial de la Gaussiana (sigma ~ 1)
KERNEL_PIRAMIDE = np.array([1, 4, 6, 4, 1], dtype=np.float32) / 16

def reducir(img: np.ndarray) -> np.ndarray:
    # Suavizar antes de submuestrear evita aliasing
    return convolucion_separable(img, KERNEL_PIRAMIDE, KERNEL_PIRAMIDE)[::2, ::2]

def piramide_gaussiana(img: np.ndarray, niveles: int) -> List[np.ndarray]:
    piramide = [img.astype(np.float32, copy=False)]
    for _ in range(niveles - 1):
        piramide.append(reducir(piramide[-1]))
    return piramide
