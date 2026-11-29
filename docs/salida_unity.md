# Salida UDP para Unity

`main.py` envía un JSON por UDP a `UDP_IP:UDP_PORT` (por defecto `127.0.0.1:5052`) en cada frame con cara detectada.
Si no hay cara en un frame, no se envía nada.

## Formato

Con `DETECTOR = "flujo"` (por defecto) o `"landmarker"`:

```json
{"frame": 200, "yaw": -4.39, "pitch": -1.776, "roll": 4.198, "x": -14.344, "y": 12.185, "z": 106.906}
```

Con `"flujo"`, el frame en que termina un gesto incluye además `gestos`:

```json
{"frame": 212, "yaw": -4.1, "pitch": -1.6, "roll": 4.0, "x": -14.1, "y": 12.0, "z": 106.2,
 "gestos": [{"mano": "derecha", "gesto": "saludo"}]}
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

## Uso en Unity

Los ángulos ya están en la convención de Unity (mano izquierda, `Quaternion.Euler` aplica Z, X, Y).
Tomando la pantalla como origen y la escena hacia `+Z`, el usuario queda en `-Z`:

```csharp
[System.Serializable]
public class Gesto { public string mano, gesto; }

[System.Serializable]
public class PoseCabeza { public int frame; public float x, y, z, yaw, pitch, roll; public Gesto[] gestos; }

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

`FUENTE_POSICION` en `config.py` (o `--posicion`) elige cómo se calculan `x, y, z` con el landmarker:

- `matriz`: traslación de la matriz de pose de MediaPipe, con Z corregida al `FOV_H_GRADOS` de la cámara.
- `ojos`: distancia entre iris con `CONSTANTE_FOCAL`, corregida por `cos(yaw)`.

## Limitaciones actuales

- Con `flujo` el pipeline va a unos 12–13 FPS en un portátil de 4 núcleos; la rotación se actualiza cada 3 frames (`INTERVALO_MEDIAPIPE`).
- Los gestos detectan movimiento de la mano junto a la cara, no su forma (puño, palma). Un saludo largo puede emitirse dos veces.
- Si la rotación no llega en un paquete, `JsonUtility` deja `yaw`, `pitch`, `roll` en 0: conviene conservar el último valor.
- Valores sin suavizar: hay temblor de unos 0.2–0.7 cm entre frames.
- La escala de `z` no está calibrada; en el video de prueba `matriz` da ~107 cm y `ojos` ~55 cm para la misma escena.
- Los rangos de ángulos medidos en `Elem_Prueba/video_mov.mp4`: yaw −25° a 21°, pitch −10° a 6°, roll −19° a 14°.
