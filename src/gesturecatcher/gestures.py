"""Gestos que el GestureRecognizer de MediaPipe no trae (3, 4, pistola), a partir de landmarks.

Un dedo cuenta como extendido si su punta está más lejos de la muñeca que su articulación PIP
(el pulgar se compara contra la base del meñique). Es invariante a la rotación de la mano.
"""

import numpy as np

from .hand import Hand, L

MIN_SCORE = 0.5
OK_PINCH = 0.35  # distancia pulgar-índice máxima, en tamaños de mano
HEART_TOUCH = 0.5  # distancia máxima entre puntas de las dos manos, en tamaños de mano
HEART_APART = 0.5  # distancia mínima pulgar-índice de la misma mano en el corazón

_FINGERS = {
    "index": (L.INDEX_PIP, L.INDEX_TIP),
    "middle": (L.MIDDLE_PIP, L.MIDDLE_TIP),
    "ring": (L.RING_PIP, L.RING_TIP),
    "pinky": (L.PINKY_PIP, L.PINKY_TIP),
}


def extended_fingers(hand: Hand) -> dict[str, bool]:
    p = hand.points[:, :2]

    def dist(a: int, b: int) -> float:
        return float(np.linalg.norm(p[a] - p[b]))

    out = {name: dist(L.WRIST, tip) > dist(L.WRIST, pip) for name, (pip, tip) in _FINGERS.items()}
    out["thumb"] = dist(L.THUMB_TIP, L.PINKY_MCP) > dist(L.THUMB_IP, L.PINKY_MCP)
    return out


def _dist(hand: Hand, a: int, b: int) -> float:
    return float(np.linalg.norm(hand.points[a, :2] - hand.points[b, :2]))


def hand_size(hand: Hand) -> float:
    """Muñeca a base del dedo corazón: referencia para medir distancias sin depender de la cámara."""
    return _dist(hand, L.WRIST, L.MIDDLE_MCP)


def classify(hand: Hand) -> str | None:
    """Nombre del gesto: OK, Pistol, Three o Four si encajan; si no, el de MediaPipe.

    Devuelve None si no hay gesto, o si MediaPipe no está suficientemente seguro.
    """
    f = extended_fingers(hand)
    pinch = _dist(hand, L.THUMB_TIP, L.INDEX_TIP) / hand_size(hand)
    if pinch < OK_PINCH and f["middle"] and f["ring"] and f["pinky"]:
        return "OK"
    pattern = (f["thumb"], f["index"], f["middle"], f["ring"], f["pinky"])
    own = {
        (True, True, False, False, False): "Pistol",
        (False, True, True, True, False): "Three",
        (False, True, True, True, True): "Four",
    }
    if pattern in own:
        return own[pattern]
    return hand.gesture if hand.score >= MIN_SCORE else None


def classify_pair(a: Hand, b: Hand) -> str | None:
    """Gestos de dos manos. Hoy sólo "Heart": pulgares juntos abajo, índices juntos arriba."""
    size = (hand_size(a) + hand_size(b)) / 2

    def between(i: int) -> float:
        return float(np.linalg.norm(a.points[i, :2] - b.points[i, :2])) / size

    thumbs_touch = between(L.THUMB_TIP) < HEART_TOUCH
    indexes_touch = between(L.INDEX_TIP) < HEART_TOUCH
    opened = all(_dist(h, L.THUMB_TIP, L.INDEX_TIP) / hand_size(h) > HEART_APART for h in (a, b))
    return "Heart" if thumbs_touch and indexes_touch and opened else None
