# Salida UDP para Unity

`main.py` envía un JSON por UDP a `UDP_IP:UDP_PORT` (por defecto `127.0.0.1:5052`) en cada frame con cara detectada.
Si no hay cara en un frame, no se envía nada.

## Formato

Con `DETECTOR = "flujo"` (por defecto) o `"landmarker"`:

```json
{"frame": 200, "yaw": -4.39, "pitch": -1.776, "roll": 4.198, "x": -14.344, "y": 12.185, "z": 106.906}
```

Con `"flujo"`, el frame en que termina un gesto incluye además `gestos`, y mientras haya una mano junto a la cara
se envía su forma en `manos`:

```json
{"frame": 212, "yaw": -4.1, "pitch": -1.6, "roll": 4.0, "x": -14.1, "y": 12.0, "z": 106.2,
 "gestos": [{"mano": "derecha", "gesto": "saludo", "forma": "abierta"}],
 "manos": [{"mano": "derecha", "forma": "abierta"}]}
```

Si Face Landmarker no detecta la cara en un frame pero el seguimiento continúa, se envía la posición sin `yaw`, `pitch`, `roll`.

Con `DETECTOR = "blazeface"` (solo posición, formato anterior):

```json
{"frame": 200, "x": -14.344, "y": 12.185, "z": 106.906}
```

| Campo | Unidad | Significado |
|---|---|---|
| `frame` | — | Número de frame de la captura |
| `x` | cm | Posición horizontal de la cabeza respecto al centro de la pantalla. Positivo = derecha del usuario |
| `y` | cm | Posición vertical respecto al centro de la pantalla. Positivo = arriba |
| `z` | cm | Distancia de la cabeza a la pantalla. Siempre positiva |
| `yaw` | grados | Giro a los lados. Positivo = mira a su derecha |
| `pitch` | grados | Giro arriba/abajo. Positivo = mira hacia abajo |
| `roll` | grados | Inclinación. Positivo = inclina hacia su hombro izquierdo |
| `gestos[].mano` | — | `derecha` o `izquierda` del usuario |
| `gestos[].gesto` | — | `saludo`, `deslizar_derecha`, `deslizar_izquierda`, `deslizar_arriba`, `deslizar_abajo` (dirección desde el punto de vista del usuario) |
| `gestos[].forma` | — | Forma más frecuente de la mano durante el gesto. Se omite si no se reconoció |
| `manos[].mano` | — | `derecha` o `izquierda` del usuario |
| `manos[].forma` | — | `abierta`, `cerrada`, `indice` (solo el índice) o `victoria` (índice y medio) |

## Uso en Unity

Los ángulos ya están en la convención de Unity (mano izquierda, `Quaternion.Euler` aplica Z, X, Y).
Tomando la pantalla como origen y la escena hacia `+Z`, el usuario queda en `-Z`:

```csharp
[System.Serializable]
public class Gesto { public string mano, gesto, forma; }

[System.Serializable]
public class Mano { public string mano, forma; }

[System.Serializable]
public class PoseCabeza { public int frame; public float x, y, z, yaw, pitch, roll; public Gesto[] gestos; public Mano[] manos; }

var pose = JsonUtility.FromJson<PoseCabeza>(json);
transform.localPosition = new Vector3(pose.x, pose.y, -pose.z) / 100f;  // cm -> m
transform.localRotation = Quaternion.Euler(pose.pitch, pose.yaw, pose.roll);
```

El socket debe leerse en un hilo aparte y aplicar el último valor recibido en `Update()`.

Un gesto se envía una sola vez, cuando el movimiento de la mano termina.

## Origen de la posición

Con `flujo`, Face Landmarker solo inicializa el seguimiento y da la rotación. La posición sale de esquinas de Harris
sobre la piel seguidas con Lucas-Kanade piramidal: la traslación da `x, y` y el cambio de escala da `z` (modelo pinhole).
Los gestos salen del flujo óptico en dos ventanas a los lados de la cara.

Mientras el flujo detecta una mano en movimiento, Hand Landmarker (en su propio hilo, 1 de cada `INTERVALO_MANOS`
frames) da sus 21 puntos 3D. La forma se decide por qué dedos están estirados: un dedo lo está si su punta queda más
lejos de la muñeca que su articulación media. Un saludo hecho con el puño cerrado se descarta.

`z` combina el seguimiento con medidas de Face Landmarker: el flujo da el cambio de escala entre frames y la mediana
de las últimas `MUESTRAS_Z` medidas fija la escala absoluta. `REFERENCIA_Z` elige la medida: `matriz` (pose 3D) o
`iris` (diámetro del iris de 11.7 mm).

`FUENTE_POSICION` en `config.py` (o `--posicion`) elige cómo se calculan `x, y, z` con el landmarker:

- `matriz`: traslación de la matriz de pose de MediaPipe, con Z corregida al `FOV_H_GRADOS` de la cámara.
- `ojos`: distancia entre iris con `CONSTANTE_FOCAL`, corregida por `cos(yaw)`.

## Limitaciones actuales

- Con `flujo` el pipeline va a unos 8–13 FPS en un portátil de 4 núcleos, según la carga; la rotación se actualiza cada 3 frames procesados (`INTERVALO_MEDIAPIPE`).
- La cámara se lee en un hilo aparte y solo se procesa el último frame: si el programa va más lento que la cámara se descartan frames en vez de acumular retraso. Con un video, `--tiempo-real` simula ese comportamiento.
- Probado procesando 1 de cada 3 frames (~10 FPS) sin perder la cabeza ni dar gestos falsos; a 1 de cada 5 (~6 FPS) aparece algún gesto falso al mover todo el cuerpo.
- Un saludo largo puede emitirse dos veces. El pulgar no se usa para la forma porque se ocluye demasiado.
- Con una mano visible junto a la cara, Hand Landmarker baja el pipeline unos 1–2 FPS.
- Si la rotación no llega en un paquete, `JsonUtility` deja `yaw`, `pitch`, `roll` en 0: conviene conservar el último valor.
- Valores sin suavizar: hay temblor de unos 0.2–0.7 cm entre frames.
- La escala de `z` depende de `FOV_H_GRADOS`, que no se ha medido para ninguna cámara; `iris` da ~9% menos que `matriz`.
- Los rangos de ángulos medidos en `Elem_Prueba/video_mov.mp4`: yaw −25° a 21°, pitch −10° a 6°, roll −19° a 14°.
