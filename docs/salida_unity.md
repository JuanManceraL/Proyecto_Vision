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
 "manos": [{"mano": "derecha", "forma": "abierta", "pinza": 0.12}]}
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
| `gestos[].mano` | — | `derecha`, `izquierda` o `ambas` (las dos manos a la vez). No aparece en los gestos faciales |
| `gestos[].origen` | — | `cara` en los gestos faciales; no aparece en los de las manos |
| `gestos[].gesto` | — | Ver la tabla de gestos |
| `gestos[].forma` | — | Forma de la mano durante el gesto. Se omite si no se reconoció |
| `manos[].mano` | — | `derecha` o `izquierda` del usuario |
| `manos[].forma` | — | `abierta`, `cerrada`, `indice`, `victoria`, `pulgar_arriba`, `pulgar_abajo` o `te_quiero`. Se omite si no se reconoce |
| `manos[].pinza` | 0–1 | 0 con pulgar e índice separados, 1 con las puntas juntas. Se omite con el puño cerrado |

### Gestos

| Gesto | Cómo se hace |
|---|---|
| `saludo` | Vaivén lateral de la mano abierta (no cuenta con el puño cerrado) |
| `deslizar_derecha`, `_izquierda`, `_arriba`, `_abajo` | Desplazar la mano al menos 1.5 anchos de cara en esa dirección (desde el punto de vista del usuario). Se emite al terminar el movimiento; la vuelta de la mano se ignora |
| `arrastrar_derecha`, `_izquierda`, `_arriba`, `_abajo` | Igual que deslizar, con el puño cerrado |
| `agarrar` | Puño cerrado mantenido 0.5 s |
| `indice`, `victoria`, `pulgar_arriba`, `pulgar_abajo`, `te_quiero` | Esa forma mantenida 0.5 s |

Una forma mantenida se emite una vez; para repetirla hay que cambiar de forma o mover la mano.

Un saludo se distingue de un deslizamiento por la amplitud: los vaivenes de un saludo miden menos de 1.5 anchos de cara.

### Gestos faciales

Llegan en la misma lista `gestos`, con `"origen": "cara"` y sin `mano`. Cada uno se emite una vez al mantenerlo 0.3 s.

| Gesto | Cómo se detecta |
|---|---|
| `sacar_lengua` | Color: parte de la boca abierta más roja que la piel de las mejillas (YCrCb). Face Landmarker no tiene un coeficiente para la lengua |
| `boca_abierta` | Coeficiente `jawOpen` de Face Landmarker (no cuenta si se detecta la lengua) |
| `sonrisa` | `mouthSmileLeft` y `mouthSmileRight` |
| `cejas_arriba` | `browInnerUp` o `browOuterUp*` |
| `guino_izquierdo`, `guino_derecho` | Un ojo cerrado y el otro abierto (`eyeBlink*`); parpadear con los dos no cuenta |

Los umbrales están en `UMBRALES_CARA` en `config.py`; con `--debug` se muestran los valores en vivo.

## Uso en Unity

Los ángulos ya están en la convención de Unity (mano izquierda, `Quaternion.Euler` aplica Z, X, Y).
Tomando la pantalla como origen y la escena hacia `+Z`, el usuario queda en `-Z`:

```csharp
[System.Serializable]
public class Gesto { public string mano, gesto, forma, origen; }

[System.Serializable]
public class Mano { public string mano, forma; public float pinza; }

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
Los gestos salen del flujo óptico en una zona por mano: a su lado de la cara, de arriba de la cabeza a la altura del
pecho y hasta el borde de la imagen, más la parte delante del pecho hasta el centro de la cara (`VENTANA_*` en
`config.py`). La cara queda fuera. Un movimiento en el que la cabeza avanza en el mismo sentido se atribuye al cuerpo y
no cuenta.

Mientras hay una mano en movimiento o visible junto a la cara, Gesture Recognizer (red pre-entrenada de MediaPipe, en su
propio hilo, 1 de cada `INTERVALO_MANOS` frames) da la forma de la mano y sus 21 puntos 3D. Si la red no reconoce la
forma con confianza, se usa una regla geométrica: un dedo está estirado si su punta queda más lejos de la muñeca que su
articulación media. El movimiento (saludo, deslizar, arrastrar) sale siempre del flujo óptico; la red solo aporta la
forma. Un saludo hecho con el puño cerrado se descarta.

`z` combina el seguimiento con medidas de Face Landmarker: el flujo da el cambio de escala entre frames y la mediana
de las últimas `MUESTRAS_Z` medidas fija la escala absoluta. `REFERENCIA_Z` elige la medida: `matriz` (pose 3D) o
`iris` (diámetro del iris de 11.7 mm).

La escala de `x, y, z` depende del campo de visión de la cámara. `db_Validacion/calibrar_camara.py` lo mide con la cara a
distancias conocidas (por defecto 50, 80 y 110 cm, medidas con cinta de la cámara a los ojos), elige la referencia de
`z` que mejor mantiene la proporción con la distancia real y lo guarda en `calibracion_camara.json`, que `config.py`
carga en lugar de `FOV_H_GRADOS` y `REFERENCIA_Z`.

Antes del seguimiento, la imagen de trabajo se ecualiza con CLAHE (`ECUALIZAR` en `config.py`) y el color se escala con
la misma ganancia, lo que mantiene puntos y piel detectables con poca luz. El modelo de piel actualiza su color medio en
cada resiembra (`ADAPTACION_PIEL`) para seguir cambios lentos de iluminación.

`FUENTE_POSICION` en `config.py` (o `--posicion`) elige cómo se calculan `x, y, z` con el landmarker:

- `matriz`: traslación de la matriz de pose de MediaPipe, con Z corregida al `FOV_H_GRADOS` de la cámara.
- `ojos`: distancia entre iris con `CONSTANTE_FOCAL`, corregida por `cos(yaw)`.

## Limitaciones actuales

- Con `flujo` el pipeline va a unos 8–13 FPS en un portátil de 4 núcleos, según la carga; la rotación se actualiza cada 3 frames procesados (`INTERVALO_MEDIAPIPE`).
- La cámara se lee en un hilo aparte y solo se procesa el último frame: si el programa va más lento que la cámara se descartan frames en vez de acumular retraso. Con un video, `--tiempo-real` simula ese comportamiento.
- Probado procesando 1 de cada 3 frames (~10 FPS) sin perder la cabeza ni dar gestos falsos; a 1 de cada 5 (~6 FPS) aparece algún gesto falso al mover todo el cuerpo.
- Un saludo largo puede emitirse dos veces.
- Con una mano visible, Gesture Recognizer baja el pipeline unos 1–2 FPS. Las zonas de las manos grandes cuestan un ~10% de velocidad frente a las ventanas pequeñas anteriores; `PASO_REJILLA_GESTOS` más alto lo reduce.
- Probado con webcam: mano abierta, puño, `agarrar` y pulgares. `pinza` no funciona bien todavía.
- Los gestos faciales no aparecen en los videos de prueba: los umbrales solo están comprobados para que no salten con la cara en reposo. La lengua depende de la iluminación y no se ha probado.
- Si la rotación no llega en un paquete, `JsonUtility` deja `yaw`, `pitch`, `roll` en 0: conviene conservar el último valor.
- Posición y rotación pasan por un filtro de Kalman (`SUAVIZADO` en `config.py`). En los frames sin medida nueva de Face Landmarker la rotación es la predicción del filtro; si no hay medidas durante más de 0.3 s deja de enviarse.
- La escala de `z` depende de `FOV_H_GRADOS`; mientras no exista `calibracion_camara.json` se usa el valor supuesto de 65°, con el que `iris` da ~9% menos que `matriz`.
- La ecualización cuesta unos milisegundos por frame. Con buena luz no cambia el resultado y se puede desactivar con `ECUALIZAR = False`.
- Los rangos de ángulos medidos en `Elem_Prueba/video_mov.mp4`: yaw −25° a 21°, pitch −10° a 6°, roll −19° a 14°.
