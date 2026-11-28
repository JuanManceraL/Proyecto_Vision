import cv2
import numpy as np

from detectors.head_pose_detector import HeadPoseData

def dibujar_pose_cabeza(frame, pose: HeadPoseData, posicion, rotacion, largo_px: int = 80):
    alto, ancho = frame.shape[:2]
    origen = np.array([pose.nariz_norm[0] * ancho, pose.nariz_norm[1] * alto])

    # Proyección ortográfica de los ejes de la cabeza (Y de la imagen crece hacia abajo)
    r = pose.matriz[:3, :3]
    for eje, color in ((0, (0, 0, 255)), (1, (0, 255, 0)), (2, (255, 0, 0))):
        fin = origen + largo_px * np.array([r[0, eje], -r[1, eje]])
        cv2.line(frame, tuple(origen.astype(int)), tuple(fin.astype(int)), color, 2)

    x, y, z = posicion
    yaw, pitch, roll = rotacion
    textos = (f"x={x:6.1f} y={y:6.1f} z={z:6.1f} cm",
              f"yaw={yaw:6.1f} pitch={pitch:6.1f} roll={roll:6.1f}")
    for i, texto in enumerate(textos):
        cv2.putText(frame, texto, (10, 25 + 25 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return frame
