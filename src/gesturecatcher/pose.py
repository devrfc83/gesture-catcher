"""Modelo de datos del cuerpo (33 landmarks de MediaPipe Pose) y gestos de cuerpo entero."""

from dataclasses import dataclass
from enum import IntEnum

import numpy as np


class P(IntEnum):
    NOSE = 0
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12
    LEFT_WRIST = 15
    RIGHT_WRIST = 16


CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
    (27, 29), (29, 31), (27, 31), (28, 30), (30, 32), (28, 32),
]  # fmt: skip

MIN_VISIBILITY = 0.5
T_POSE_SPAN = 2.5  # separación entre muñecas, en anchos de hombros
T_POSE_LEVEL = 0.3  # tolerancia vertical muñeca-hombro, en anchos de hombros


@dataclass(frozen=True)
class Pose:
    """points: (33, 3) normalizados (y crece hacia abajo); visibility: (33,) de 0 a 1."""

    points: np.ndarray
    visibility: np.ndarray

    def __post_init__(self) -> None:
        if self.points.shape != (33, 3) or self.visibility.shape != (33,):
            raise ValueError("Se esperaban 33 landmarks (33, 3) y visibilidad (33,)")


def classify_pose(pose: Pose) -> str | None:
    """ "ArmsUp", "HandRaised" o "TPose"; None si no encaja o faltan puntos visibles.

    Sin lado izquierdo/derecho a propósito: con el frame espejado no hemos verificado cuál es
    cuál en el cuerpo (en las manos MediaPipe lo da al revés).
    """
    needed = [P.NOSE, P.LEFT_SHOULDER, P.RIGHT_SHOULDER, P.LEFT_WRIST, P.RIGHT_WRIST]
    if (pose.visibility[needed] < MIN_VISIBILITY).any():
        return None
    pt = pose.points
    nose_y = pt[P.NOSE, 1]
    shoulder_w = abs(pt[P.LEFT_SHOULDER, 0] - pt[P.RIGHT_SHOULDER, 0])
    shoulder_y = (pt[P.LEFT_SHOULDER, 1] + pt[P.RIGHT_SHOULDER, 1]) / 2
    up = [pt[w, 1] < nose_y for w in (P.LEFT_WRIST, P.RIGHT_WRIST)]
    if all(up):
        return "ArmsUp"
    if any(up):
        return "HandRaised"
    span = abs(pt[P.LEFT_WRIST, 0] - pt[P.RIGHT_WRIST, 0])
    level = all(
        abs(pt[w, 1] - shoulder_y) < T_POSE_LEVEL * shoulder_w
        for w in (P.LEFT_WRIST, P.RIGHT_WRIST)
    )
    if level and span > T_POSE_SPAN * shoulder_w:
        return "TPose"
    return None
