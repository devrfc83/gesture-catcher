# GestureCatcher

Detección de gestos de manos, cara y cuerpo con Python, OpenCV y MediaPipe.

## Nota sobre el vibe coding

Normalmente sólo uso herramientas de IA para iterar sobre ideas, no la uso nunca sobre proyectos de terceras personas, y me enorgullezco de ser un programador a la antigua. Pero este proyecto es para satisfacer una necesidad básica en alguien como yo: saber cómo funcionan las cosas, porque sí.

## La historia

Llevaba tiempo viendo demos geniales de detección de movimientos de la mano: izquierda y derecha, los números del 1 al 5, el puño cerrado, la pistola. Cada vez que intentaba programarlo, no conseguía sacarlo adelante. Con el tiempo la pregunta dejó de ser "cómo lo hago" y se volvió curiosidad: ¿cómo funciona de verdad una de esas demos?

Este proyecto nació de esa curiosidad. Lo construimos entre Claude Code (con Claude Sonnet 5.5) y yo, de forma conversada: primero un arnés mínimo (cámara, detector, pruebas) y luego, pieza a pieza, todo lo demás. Básicamente el modelo hizo por mí lo que yo mismo no pude hacer con Google.

Por el camino aprendí cosas que ninguna demo cuenta:

- **Las demos casi nunca usan OpenCV solo.** Los puntos verdes y rojos sobre los nudillos vienen de un modelo de MediaPipe (21 landmarks por mano). OpenCV se encarga de la cámara, del espejado y del dibujo. El enfoque clásico con color de piel y contornos es mucho más frágil, y probablemente por eso nunca me funcionaba.
- **MediaPipe etiqueta la mano al revés** cuando el vídeo está espejado: levantaba la derecha y decía `Left`. Se corrige en un solo sitio, `HandDetector`.
- **Ya existía casi todo.** El `GestureRecognizer` de MediaPipe reconoce varios gestos sin entrenar nada. Solamente faltaban el 3, el 4, la pistola, el OK y el corazón con dos manos, que salen de contar dedos sobre los landmarks.
- **Sin suavizado, las etiquetas parpadean** de un frame a otro. Un gesto sólo se acepta si se mantiene un instante.

## Qué hace

| Fuente                    | Gestos                                                                                     |
| ------------------------- | ------------------------------------------------------------------------------------------ |
| Manos (MediaPipe)         | `Closed_Fist`, `Open_Palm`, `Pointing_Up`, `Victory`, `Thumb_Up`, `Thumb_Down`, `ILoveYou` |
| Manos (landmarks propios) | `Pistol`, `Three`, `Four`, `OK`                                                            |
| Dos manos                 | `Heart` (pulgares e índices juntos)                                                        |
| Cara (`--face`)           | `Smile`, `MouthOpen`, `BrowsUp`, `Blink`, `Wink`                                           |
| Cuerpo (`--pose`)         | `ArmsUp`, `HandRaised`, `TPose`                                                            |

`Wink` y `HandRaised` no indican el lado, porque la lateralidad de MediaPipe sale invertida con el frame espejado y no está verificada para ojos ni brazos.

## Instalación

Necesitas [uv](https://docs.astral.sh/uv/), Python 3.12 o superior y una cámara.

```sh
uv sync
uv run python scripts/download_model.py   # descarga los modelos de MediaPipe a models/
```

## Uso

```sh
uv run gesturecatcher                # manos
uv run gesturecatcher --face         # manos y cara
uv run gesturecatcher --pose         # manos y cuerpo
uv run gesturecatcher --face --pose  # todo
```

Otras opciones: `--camera N` para elegir cámara y `--hold-ms N` para el suavizado (por defecto 150 ms; `0` lo desactiva). Pulsa `q` o `Esc` para salir.

Cada modelo extra suma trabajo por frame, así que los FPS bajan al activarlos.

## Estructura

```
src/gesturecatcher/
  detector.py   HandDetector, FaceDetector, PoseDetector (envoltorios de MediaPipe)
  hand.py       Hand: 21 landmarks, gesto y confianza
  gestures.py   Pistol, Three, Four, OK y Heart a partir de landmarks
  face.py       Face: 478 landmarks y blendshapes; expresiones de la cara
  pose.py       Pose: 33 landmarks; gestos de cuerpo entero
  smoothing.py  Debouncer: suavizado temporal de las etiquetas
  overlay.py    dibujo sobre el frame
  app.py        bucle de cámara
tests/          pruebas con manos, caras y poses sintéticas
scripts/        descarga de modelos
```

## Ajustar los gestos

Los umbrales están como constantes al principio de cada módulo (`gestures.py`, `face.py`, `pose.py`). Son valores de partida: cada mano, cara y cámara es distinta, así que lo normal es ajustarlos viendo cómo responde la tuya.

## Pruebas

```sh
uv run pytest
uv run ruff check .
```

Las pruebas usan landmarks sintéticos, no la cámara. Comprueban la lógica, pero no sustituyen a probar con una mano real.

## Autoría

- **Claude Sonnet 5.5** (<noreply@anthropic.com>): autor del proyecto; escribió casi todo el código de base y me dio el código y las explicaciones que necesitaba.
- **Rodrigo Fuentealba Cartes** (<devrfc83@gmail.com>): coautor; la idea, la curiosidad y la dirección del proyecto, además de revisar, interpretar, entender y agregar el código.

## Licencia

[MIT](LICENSE). Los modelos de MediaPipe pertenecen a Google, se descargan aparte y no se incluyen en el repositorio.
