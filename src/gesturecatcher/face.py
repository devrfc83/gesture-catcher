"""Modelo de datos de una cara y clasificación de expresiones a partir de blendshapes."""

from dataclasses import dataclass

import numpy as np

SMILE = 0.5
MOUTH_OPEN = 0.4
BROWS_UP = 0.5
EYE_CLOSED = 0.5
EYE_OPEN = 0.3


@dataclass(frozen=True)
class Face:
    """points: (478, 3) normalizados; blendshapes: nombre -> puntuación 0..1 (52 expresiones)."""

    points: np.ndarray
    blendshapes: dict[str, float]


def classify_face(face: Face) -> list[str]:
    """Expresiones activas (pueden ser varias a la vez), p. ej. ["Smile", "Wink"]."""
    b = face.blendshapes.get
    left_blink, right_blink = b("eyeBlinkLeft", 0.0), b("eyeBlinkRight", 0.0)
    found = []
    if (b("mouthSmileLeft", 0.0) + b("mouthSmileRight", 0.0)) / 2 > SMILE:
        found.append("Smile")
    if b("jawOpen", 0.0) > MOUTH_OPEN:
        found.append("MouthOpen")
    if b("browInnerUp", 0.0) > BROWS_UP:
        found.append("BrowsUp")
    if left_blink > EYE_CLOSED and right_blink > EYE_CLOSED:
        found.append("Blink")
    elif (left_blink > EYE_CLOSED and right_blink < EYE_OPEN) or (
        right_blink > EYE_CLOSED and left_blink < EYE_OPEN
    ):
        found.append(
            "Wink"
        )  # sin lado: no hemos verificado la lateralidad de los ojos con el frame espejado
    return found
