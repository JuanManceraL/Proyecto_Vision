import cv2

from detectors.head_flow_tracker import FlowHeadData

def dibujar_seguimiento(frame, flujo: FlowHeadData, ventanas, velocidades, gesto_reciente: str, escala_px: float,
                        formas=None):
    a_frame = lambda x, y: (int(x * escala_px), int(y * escala_px))

    for x, y in flujo.puntos:
        cv2.circle(frame, a_frame(x, y), 3, (0, 255, 0), -1)
    x0, y0, x1, y1 = flujo.caja_px
    cv2.rectangle(frame, a_frame(x0, y0), a_frame(x1, y1), (0, 255, 0), 2)
    cv2.circle(frame, a_frame(*flujo.centro_px), 6, (0, 0, 255), -1)

    for lado, rectangulos in ventanas.items():
        activa = velocidades.get(lado) is not None
        for x0, y0, x1, y1 in rectangulos:
            cv2.rectangle(frame, a_frame(x0, y0), a_frame(x1, y1), (0, 165, 255) if activa else (128, 128, 128), 2)
        x0, y0, x1, y1 = rectangulos[0]
        if activa:
            cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            vx, vy = velocidades[lado] * 10
            cv2.arrowedLine(frame, a_frame(cx, cy), a_frame(cx + vx, cy + vy), (0, 165, 255), 3)
        if formas and lado in formas:
            cv2.putText(frame, formas[lado], a_frame(x0, y0 + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)

    if gesto_reciente:
        cv2.putText(frame, gesto_reciente, (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 165, 255), 3)
    return frame
