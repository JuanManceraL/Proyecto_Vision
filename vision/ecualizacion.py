from typing import Optional, Tuple
import numpy as np

def tamano_celda(alto: int, ancho: int, celdas: Tuple[int, int]) -> Tuple[int, int]:
    # Como OpenCV: si un lado no es divisible se rellenan ambos (el divisible con una celda entera de más)
    ny, nx = celdas
    if alto % ny or ancho % nx:
        alto, ancho = alto + ny - alto % ny, ancho + nx - ancho % nx
    return alto // ny, ancho // nx

def calcular_luts(img: np.ndarray, limite: float, celdas: Tuple[int, int]) -> np.ndarray:
    # Una tabla de ecualización por celda, con el histograma recortado para no amplificar el ruido (CLAHE)
    q = np.clip(img, 0, 255).astype(np.uint8)
    alto, ancho = q.shape
    ny, nx = celdas
    th, tw = tamano_celda(alto, ancho, celdas)
    q = np.pad(q, ((0, ny * th - alto), (0, nx * tw - ancho)), mode="reflect")

    celda = (np.arange(ny * th) // th)[:, None] * nx + (np.arange(nx * tw) // tw)[None, :]
    hist = np.bincount((celda * 256 + q).ravel(), minlength=ny * nx * 256).reshape(ny, nx, 256)

    # Recorte y reparto del exceso en enteros, igual que OpenCV
    area = th * tw
    tope = max(int(limite * area / 256), 1)
    exceso = np.maximum(hist - tope, 0).sum(-1, keepdims=True)
    lote, residuo = exceso // 256, exceso % 256
    paso = np.maximum(256 // np.maximum(residuo, 1), 1)
    nivel = np.arange(256)
    extra = (nivel % paso == 0) & (nivel // paso < residuo)
    hist = np.minimum(hist, tope) + lote + extra
    return np.round(np.cumsum(hist, -1) * (255.0 / area)).astype(np.float32)

def aplicar_luts(img: np.ndarray, luts: np.ndarray) -> np.ndarray:
    # Interpolación bilineal entre las tablas de los cuatro centros de celda más cercanos
    q = np.clip(img, 0, 255).astype(np.uint8)
    alto, ancho = q.shape
    ny, nx = luts.shape[:2]
    th, tw = tamano_celda(alto, ancho, (ny, nx))

    def vecinos(n, tam, celdas):
        pos = np.arange(n, dtype=np.float32) / tam - 0.5
        c1 = np.floor(pos).astype(np.int32)
        peso = pos - c1
        return np.clip(c1, 0, celdas - 1), np.clip(c1 + 1, 0, celdas - 1), peso

    y1, y2, py = vecinos(alto, th, ny)
    x1, x2, px = vecinos(ancho, tw, nx)
    # Índices planos (celda, nivel) para leer las cuatro tablas con np.take
    plana = luts.reshape(-1).astype(np.float32, copy=False)
    q = q.astype(np.int32)
    fila1, fila2 = (y1 * nx * 256)[:, None] + q, (y2 * nx * 256)[:, None] + q
    col1, col2 = x1 * 256, x2 * 256
    # a + (b - a) * peso: una multiplicación por interpolación en lugar de dos
    arriba = np.take(plana, fila1 + col1)
    arriba += (np.take(plana, fila1 + col2) - arriba) * px
    abajo = np.take(plana, fila2 + col1)
    abajo += (np.take(plana, fila2 + col2) - abajo) * px
    arriba += (abajo - arriba) * py[:, None]
    return arriba

def clahe(img: np.ndarray, limite: float = 2.0, celdas: Tuple[int, int] = (8, 8)) -> np.ndarray:
    return aplicar_luts(img, calcular_luts(img, limite, celdas))

class AdaptiveEqualizer:
    # CLAHE con las tablas promediadas en el tiempo: un cambio brusco de una sola celda (una mano que entra)
    # no cambia de golpe la intensidad del resto, lo que el flujo óptico tomaría por movimiento
    def __init__(self, limite: float, celdas: Tuple[int, int], alfa: float, max_ganancia: float):
        self.limite = limite
        self.celdas = celdas
        self.alfa = alfa
        self.max_ganancia = max_ganancia
        self.luts: Optional[np.ndarray] = None

    def apply(self, gris: np.ndarray, color: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        # El histograma de una celda se estima igual de bien con la mitad de filas y columnas
        nuevas = calcular_luts(gris[::2, ::2], self.limite, self.celdas)
        if self.luts is None:
            self.luts = nuevas
        else:
            self.luts += (nuevas - self.luts) * self.alfa
        ecualizada = aplicar_luts(gris, self.luts)

        # El color se escala con la misma ganancia: con poca luz Cr y Cb se aplastan hacia 128 junto con Y
        ganancia = ecualizada / np.maximum(gris, np.float32(1.0))
        np.minimum(ganancia, np.float32(self.max_ganancia), out=ganancia)
        color = color * ganancia[:color.shape[0], :color.shape[1], None]
        np.minimum(color, np.float32(255.0), out=color)
        return ecualizada, color
