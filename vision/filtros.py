from typing import Optional, Tuple
import numpy as np

def kernel_gaussiano(sigma: float, radio: Optional[int] = None) -> np.ndarray:
    if radio is None:
        radio = max(1, int(np.ceil(3 * sigma)))
    x = np.arange(-radio, radio + 1, dtype=np.float32)
    k = np.exp(-(x ** 2) / (2 * sigma ** 2))
    return (k / k.sum()).astype(np.float32)

def convolucion_1d(img: np.ndarray, kernel: np.ndarray, eje: int) -> np.ndarray:
    # Borde reflejado sin repetir el píxel del borde (equivale a BORDER_REFLECT_101)
    r = len(kernel) // 2
    relleno = [(0, 0), (0, 0)]
    relleno[eje] = (r, r)
    p = np.pad(img.astype(np.float32, copy=False), relleno, mode="reflect")

    n = img.shape[eje]
    salida = np.zeros(img.shape, dtype=np.float32)
    # Convolución: el kernel se invierte
    for i, peso in enumerate(kernel[::-1]):
        if peso == 0:
            continue
        salida += peso * (p[i:i + n, :] if eje == 0 else p[:, i:i + n])
    return salida

def convolucion_separable(img: np.ndarray, kernel_x: np.ndarray, kernel_y: np.ndarray) -> np.ndarray:
    return convolucion_1d(convolucion_1d(img, kernel_x, eje=1), kernel_y, eje=0)

def filtro_gaussiano(img: np.ndarray, sigma: float, radio: Optional[int] = None) -> np.ndarray:
    k = kernel_gaussiano(sigma, radio)
    return convolucion_separable(img, k, k)

SOBEL_SUAVIZADO = np.array([1, 2, 1], dtype=np.float32) / 4
SOBEL_DERIVADA = np.array([1, 0, -1], dtype=np.float32) / 2

def sobel(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    # Normalizado para que gx, gy sean la derivada en intensidad por píxel
    gx = convolucion_separable(img, SOBEL_DERIVADA, SOBEL_SUAVIZADO)
    gy = convolucion_separable(img, SOBEL_SUAVIZADO, SOBEL_DERIVADA)
    return gx, gy

def bgr_a_gris(img: np.ndarray) -> np.ndarray:
    # Escalares float32 para no convertir antes la imagen completa de 3 canales
    return np.float32(0.114) * img[..., 0] + np.float32(0.587) * img[..., 1] + np.float32(0.299) * img[..., 2]
