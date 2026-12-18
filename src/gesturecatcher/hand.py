"""Modelo de datos de una mano: 21 landmarks de MediaPipe."""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class L(IntEnum):
    """Índices de los 21 landmarks de la mano.

    Referencia: https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker
    """

    WRIST = 0
    THUMB_CMC = 1
    THUMB_MCP = 2
    THUMB_IP = 3
    THUMB_TIP = 4
    INDEX_MCP = 5
    INDEX_PIP = 6
    INDEX_DIP = 7
    INDEX_TIP = 8
    MIDDLE_MCP = 9
    MIDDLE_PIP = 10
    MIDDLE_DIP = 11
    MIDDLE_TIP = 12
    RING_MCP = 13
    RING_PIP = 14
    RING_DIP = 15
    RING_TIP = 16
    PINKY_MCP = 17
    PINKY_PIP = 18
    PINKY_DIP = 19
    PINKY_TIP = 20


# Pares de landmarks conectados, para dibujar el esqueleto.
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]  # fmt: skip


@dataclass(frozen=True)
class Hand:
    """Una mano detectada.

    points: array (21, 3) con x, y normalizados a [0, 1] (y crece hacia abajo) y z relativa
        a la muñeca.
    gesture: nombre del gesto de MediaPipe ("Closed_Fist", "Open_Palm", "Pointing_Up",
        "Thumb_Down", "Thumb_Up", "Victory", "ILoveYou") o None si no reconoce ninguno.
    score: confianza del gesto, de 0 a 1.
    handedness: "Left" o "Right" de la mano real del usuario (el detector corrige la
        etiqueta del modelo).
    """

    points: np.ndarray
    handedness: str
    gesture: str | None = None
    score: float = 0.0

    def __post_init__(self) -> None:
        if self.points.shape != (21, 3):
            raise ValueError(f"Se esperaban 21 landmarks (21, 3), llegó {self.points.shape}")
