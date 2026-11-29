import threading
import time
from typing import Optional, Tuple
import cv2
import numpy as np

class FrameGrabber:
    # Con tiempo_real la fuente se lee en su propio hilo y solo se guarda el último frame: si el procesamiento es
    # más lento que la cámara se descartan los intermedios en vez de acumular retraso. Un video se reproduce a su
    # velocidad real, como lo entregaría una cámara.
    def __init__(self, source, tiempo_real: bool = True, espera_max_s: float = 5.0):
        self.cap = cv2.VideoCapture(source)
        self.es_video = isinstance(source, str)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.tiempo_real = tiempo_real
        self.espera_max_s = espera_max_s
        self.leidos = self.descartados = 0
        self.frame: Optional[np.ndarray] = None
        self.t = 0.0
        self.nuevo = self.terminado = False
        self.condicion = threading.Condition()
        self.hilo: Optional[threading.Thread] = None

    def isOpened(self) -> bool:
        return self.cap.isOpened()

    def read(self) -> Tuple[bool, Optional[np.ndarray], float]:
        # Devuelve (ok, frame, t) con t en segundos desde el inicio de la captura
        if not self.tiempo_real:
            ok, frame = self.cap.read()
            t = self.leidos / self.fps
            self.leidos += ok
            return ok, frame, t

        if self.hilo is None:
            # Se arranca en la primera lectura para no perder frames mientras cargan los modelos
            self.hilo = threading.Thread(target=self._leer, daemon=True)
            self.hilo.start()
        with self.condicion:
            self.condicion.wait_for(lambda: self.nuevo or self.terminado, timeout=self.espera_max_s)
            if not self.nuevo:
                return False, None, self.t
            self.nuevo = False
            return True, self.frame, self.t

    def _leer(self):
        inicio = time.monotonic()
        while not self.terminado:
            ok, frame = self.cap.read()
            if not ok:
                break
            if self.es_video:
                t = self.leidos / self.fps
                espera = inicio + t - time.monotonic()
                if espera > 0:
                    time.sleep(espera)
            else:
                t = time.monotonic() - inicio
            with self.condicion:
                self.descartados += self.nuevo
                self.frame, self.t, self.nuevo = frame, t, True
                self.condicion.notify()
            self.leidos += 1
        with self.condicion:
            self.terminado = True
            self.condicion.notify()

    def release(self):
        self.terminado = True
        if self.hilo is not None:
            self.hilo.join(timeout=1.0)
        self.cap.release()
