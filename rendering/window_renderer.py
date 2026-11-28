import cv2
import numpy as np

import config

def renderizar_ventana(img, x, y, z, ancho_pantalla_cm=config.ANCHO_PANTALLA_CM, alto_pantalla_cm=config.ALTO_PANTALLA_CM,
                       profundidad_cm=config.PROFUNDIDAD_ESCENA_CM, res_salida=config.RES_SALIDA):
    h_img, w_img = img.shape[:2]
    z = max(z, 5.0)

    sx_izq, sx_der = -ancho_pantalla_cm / 2, ancho_pantalla_cm / 2
    sy_arr, sy_aba = -alto_pantalla_cm / 2, alto_pantalla_cm / 2

    factor = profundidad_cm / z
    px_izq = sx_izq + (sx_izq - x) * factor
    px_der = sx_der + (sx_der - x) * factor
    py_arr = sy_arr + (sy_arr - y) * factor
    py_aba = sy_aba + (sy_aba - y) * factor

    escala_px_por_cm = w_img / 100.0
    cx, cy = w_img / 2, h_img / 2

    x1 = cx + px_izq * escala_px_por_cm
    x2 = cx + px_der * escala_px_por_cm
    y1 = cy + py_arr * escala_px_por_cm
    y2 = cy + py_aba * escala_px_por_cm

    w_out, h_out = res_salida
    sx = w_out / (x2 - x1)
    sy = h_out / (y2 - y1)

    M = np.array([
        [sx, 0, -x1 * sx],
        [0, sy, -y1 * sy]
    ], dtype=np.float32)

    return cv2.warpAffine(
        img, M, res_salida,
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0)
    )