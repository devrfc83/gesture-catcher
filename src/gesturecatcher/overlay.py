"""Dibujo sobre el frame: esqueleto de la mano y textos."""

import cv2
import numpy as np

from .face import Face
from .hand import CONNECTIONS, Hand
from .pose import CONNECTIONS as POSE_CONNECTIONS
from .pose import MIN_VISIBILITY, Pose


def draw_hand(frame: np.ndarray, hand: Hand, text: str) -> None:
    h, w = frame.shape[:2]
    pts = (hand.points[:, :2] * (w, h)).astype(int)
    for a, b in CONNECTIONS:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (0, 255, 0), 2)
    for p in pts:
        cv2.circle(frame, tuple(p), 4, (0, 0, 255), -1)
    x, y = pts[:, 0].min(), max(pts[:, 1].min() - 10, 20)
    cv2.putText(frame, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)


def draw_hud(frame: np.ndarray, lines: list[str]) -> None:
    for i, line in enumerate(lines):
        cv2.putText(
            frame, line, (10, 25 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2
        )


def draw_face(frame: np.ndarray, face: Face, text: str) -> None:
    h, w = frame.shape[:2]
    pts = (face.points[:, :2] * (w, h)).astype(int)
    for x, y in pts:
        cv2.circle(frame, (int(x), int(y)), 1, (0, 200, 255), -1)
    x, y = pts[:, 0].min(), max(pts[:, 1].min() - 10, 20)
    cv2.putText(frame, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 255), 2)


def draw_pose(frame: np.ndarray, pose: Pose, text: str) -> None:
    h, w = frame.shape[:2]
    pts = (pose.points[:, :2] * (w, h)).astype(int)
    seen = pose.visibility >= MIN_VISIBILITY
    for a, b in POSE_CONNECTIONS:
        if seen[a] and seen[b]:
            cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (255, 128, 0), 2)
    for i, (x, y) in enumerate(pts):
        if seen[i]:
            cv2.circle(frame, (int(x), int(y)), 4, (255, 255, 0), -1)
    if text:
        cv2.putText(frame, text, (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 128, 0), 2)
