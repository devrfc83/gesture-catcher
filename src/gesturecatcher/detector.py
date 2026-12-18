"""Envoltorio de MediaPipe GestureRecognizer: frame BGR de OpenCV -> list[Hand] con su gesto."""

from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

from .face import Face
from .hand import Hand
from .pose import Pose

# El modelo etiqueta la mano al revés de como la ve el usuario (comprobado con el frame ya
# espejado), así que invertimos aquí para que Hand.handedness sea la mano real.
_FLIP = {"Left": "Right", "Right": "Left"}

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"
DEFAULT_MODEL = MODELS_DIR / "gesture_recognizer.task"
FACE_MODEL = MODELS_DIR / "face_landmarker.task"
POSE_MODEL = MODELS_DIR / "pose_landmarker_lite.task"


class HandDetector:
    def __init__(self, model_path: Path = DEFAULT_MODEL, max_hands: int = 2) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Falta el modelo {model_path}. Ejecuta: uv run python scripts/download_model.py"
            )
        options = vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
        )
        self._recognizer = vision.GestureRecognizer.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[Hand]:
        """timestamp_ms debe ser estrictamente creciente entre llamadas."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._recognizer.recognize_for_video(image, timestamp_ms)
        hands = []
        for landmarks, handedness, gestures in zip(
            result.hand_landmarks, result.handedness, result.gestures
        ):
            top = gestures[0] if gestures else None
            # MediaPipe llama "None" al caso sin gesto; aquí lo representamos con None.
            name = top.category_name if top and top.category_name != "None" else None
            hands.append(
                Hand(
                    points=np.array([[p.x, p.y, p.z] for p in landmarks]),
                    handedness=_FLIP[handedness[0].category_name],
                    gesture=name,
                    score=top.score if top else 0.0,
                )
            )
        return hands

    def close(self) -> None:
        self._recognizer.close()


class FaceDetector:
    def __init__(self, model_path: Path = FACE_MODEL) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Falta el modelo {model_path}. Ejecuta: uv run python scripts/download_model.py"
            )
        options = vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            output_face_blendshapes=True,
            num_faces=1,
        )
        self._landmarker = vision.FaceLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[Face]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        return [
            Face(
                points=np.array([[p.x, p.y, p.z] for p in landmarks]),
                blendshapes={c.category_name: c.score for c in shapes},
            )
            for landmarks, shapes in zip(result.face_landmarks, result.face_blendshapes)
        ]

    def close(self) -> None:
        self._landmarker.close()


class PoseDetector:
    def __init__(self, model_path: Path = POSE_MODEL) -> None:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Falta el modelo {model_path}. Ejecuta: uv run python scripts/download_model.py"
            )
        options = vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
        )
        self._landmarker = vision.PoseLandmarker.create_from_options(options)

    def detect(self, frame_bgr: np.ndarray, timestamp_ms: int) -> list[Pose]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(image, timestamp_ms)
        return [
            Pose(
                points=np.array([[p.x, p.y, p.z] for p in landmarks]),
                visibility=np.array([p.visibility or 0.0 for p in landmarks]),
            )
            for landmarks in result.pose_landmarks
        ]

    def close(self) -> None:
        self._landmarker.close()
