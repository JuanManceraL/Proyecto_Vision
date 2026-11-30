"""Compara cada algoritmo implementado en vision/ con su equivalente de OpenCV."""
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config
from vision.filtros import bgr_a_gris, filtro_gaussiano, sobel
from vision.piramide import piramide_gaussiana, reducir
from vision.caracteristicas import detectar_esquinas
from vision.flujo_optico import lucas_kanade_piramidal
from vision.segmentacion import bgr_a_ycrcb
from vision.ecualizacion import clahe

def cronometrar(funcion, repeticiones=10):
    inicio = time.perf_counter()
    for _ in range(repeticiones):
        resultado = funcion()
    return resultado, 1000 * (time.perf_counter() - inicio) / repeticiones

def fila(nombre, error, t_propio, t_cv):
    print(f"| {nombre:28s} | {error:34s} | {t_propio:8.2f} | {t_cv:8.2f} |")

def leer_frames(video, indices):
    cap = cv2.VideoCapture(str(config.ASSETS_DIR / video))
    frames = []
    for i in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        frames.append(cap.read()[1])
    return frames

def main():
    f0, f1 = leer_frames("video_mov.mp4", (100, 101))
    gris = bgr_a_gris(f0)
    gris_cv = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY).astype(np.float32)
    pequena = piramide_gaussiana(gris, 3)[2]  # 320x180, resolución de trabajo

    print(f"Imagen completa {gris.shape[::-1]}, resolución de trabajo {pequena.shape[::-1]}\n")
    print("| Algoritmo                    | Diferencia con OpenCV              | propio ms | OpenCV ms |")
    print("|---|---|---|---|")

    # Conversión de color
    (ycc), t1 = cronometrar(lambda: bgr_a_ycrcb(f0))
    ycc_cv, t2 = cronometrar(lambda: cv2.cvtColor(f0, cv2.COLOR_BGR2YCrCb))
    fila("BGR -> YCrCb (1280x720)", f"máx {np.abs(ycc - ycc_cv).max():.3f} niveles (redondeo)", t1, t2)
    fila("BGR -> gris (1280x720)", f"máx {np.abs(gris - gris_cv).max():.3f} niveles (redondeo)", 0, 0)

    # Filtro Gaussiano
    sigma, radio = 1.5, 5
    g, t1 = cronometrar(lambda: filtro_gaussiano(pequena, sigma, radio))
    g_cv, t2 = cronometrar(lambda: cv2.GaussianBlur(pequena, (2 * radio + 1,) * 2, sigma, borderType=cv2.BORDER_REFLECT_101))
    fila("Gaussiano separable", f"máx {np.abs(g - g_cv).max():.2e}", t1, t2)

    # Sobel
    (gx, gy), t1 = cronometrar(lambda: sobel(pequena))
    gx_cv, t2 = cronometrar(lambda: cv2.Sobel(pequena, cv2.CV_32F, 1, 0, ksize=3) / 8)
    gy_cv = cv2.Sobel(pequena, cv2.CV_32F, 0, 1, ksize=3) / 8
    fila("Sobel (gx, gy)", f"máx {max(np.abs(gx - gx_cv).max(), np.abs(gy - gy_cv).max()):.2e}", t1, t2)

    # Pirámide
    r, t1 = cronometrar(lambda: reducir(gris))
    r_cv, t2 = cronometrar(lambda: cv2.pyrDown(gris))
    fila("Reducción de pirámide", f"máx {np.abs(r - r_cv).max():.2e}, forma {r.shape == r_cv.shape}", t1, t2)

    # Harris: repetibilidad frente a goodFeaturesToTrack con Harris
    esquinas, t1 = cronometrar(lambda: detectar_esquinas(pequena, 80, 0.01, 4))
    esquinas_cv, t2 = cronometrar(lambda: cv2.goodFeaturesToTrack(pequena, 80, 0.01, 4, useHarrisDetector=True, k=0.04))
    esquinas_cv = esquinas_cv.reshape(-1, 2)
    d = np.sqrt(((esquinas[:, None] - esquinas_cv[None]) ** 2).sum(-1)).min(1)
    fila("Esquinas de Harris", f"{100 * np.mean(d <= 2):.0f}% a <=2 px de OpenCV", t1, t2)

    # CLAHE sobre la imagen de trabajo oscurecida, como con poca luz
    oscura = np.round(pequena * 0.3)
    e, t1 = cronometrar(lambda: clahe(oscura, 2.0, (8, 8)))
    e_cv, t2 = cronometrar(lambda: cv2.createCLAHE(2.0, (8, 8)).apply(oscura.astype(np.uint8)))
    fila("CLAHE (ecualización local)", f"máx {np.abs(e - e_cv).max():.2f} niveles (redondeo)", t1, t2)

    # Lucas-Kanade piramidal entre frames consecutivos
    p0 = piramide_gaussiana(gris, 3)[2]
    p1 = piramide_gaussiana(bgr_a_gris(f1), 3)[2]
    pir0, pir1 = piramide_gaussiana(p0, 3), piramide_gaussiana(p1, 3)
    puntos = detectar_esquinas(p0, 80, 0.01, 4)
    (nuevos, ok), t1 = cronometrar(lambda: lucas_kanade_piramidal(pir0, pir1, puntos))
    (nuevos_cv, ok_cv, _), t2 = cronometrar(lambda: cv2.calcOpticalFlowPyrLK(
        p0.astype(np.uint8), p1.astype(np.uint8), puntos.reshape(-1, 1, 2), None, winSize=(9, 9), maxLevel=2))
    nuevos_cv = nuevos_cv.reshape(-1, 2)
    ambos = ok & ok_cv.ravel().astype(bool)
    err = np.sqrt(((nuevos - nuevos_cv) ** 2).sum(1))[ambos]
    fila("Lucas-Kanade piramidal", f"mediana {np.median(err):.3f} px, {ambos.sum()}/{len(puntos)} pts", t1, t2)

if __name__ == "__main__":
    main()
