"""Bucle de cámara: detecta manos, reconoce el gesto (MediaPipe) y lo dibuja.

Teclas: q / Esc para salir.
"""

import argparse
import time

import cv2
import numpy as np

from .detector import FaceDetector, HandDetector, PoseDetector
from .face import classify_face
from .gestures import classify, classify_pair
from .overlay import draw_face, draw_hand, draw_hud, draw_pose
from .pose import classify_pose
from .smoothing import Debouncer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detector de gestos de mano, cara y cuerpo")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument(
        "--face", action="store_true", help="detectar también expresiones de la cara"
    )
    parser.add_argument("--pose", action="store_true", help="detectar también el cuerpo entero")
    parser.add_argument(
        "--hold-ms",
        type=int,
        default=150,
        help="ms que un gesto debe mantenerse para aceptarlo (0 desactiva el suavizado)",
    )
    return parser.parse_args()


def process_frame(
    frame: np.ndarray,
    ts: int,
    smooth: Debouncer,
    hands_detector: HandDetector,
    face_detector: FaceDetector | None,
    pose_detector: PoseDetector | None,
) -> None:
    """Detecta, clasifica, suaviza y dibuja sobre el frame (lo modifica en el sitio)."""
    hands = hands_detector.detect(frame, ts)
    for hand in hands:
        gesture = smooth.update(f"hand:{hand.handedness}", classify(hand), ts)
        draw_hand(frame, hand, f"{hand.handedness}: {gesture or '-'}")

    if len(hands) == 2:
        pair = smooth.update("pair", classify_pair(*hands), ts)
        if pair:
            draw_hud(frame, ["", pair])

    if face_detector:
        for face in face_detector.detect(frame, ts):
            shown = smooth.update("face", " ".join(classify_face(face)) or None, ts)
            draw_face(frame, face, shown or "-")

    if pose_detector:
        for pose in pose_detector.detect(frame, ts):
            shown = smooth.update("pose", classify_pose(pose), ts)
            draw_pose(frame, pose, shown or "")


def main() -> None:
    args = parse_args()

    # Los detectores primero: si falta un modelo, falla antes de abrir la cámara.
    hands_detector = HandDetector()
    face_detector = FaceDetector() if args.face else None
    pose_detector = PoseDetector() if args.pose else None
    smooth = Debouncer(hold_ms=args.hold_ms)

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la cámara {args.camera}")

    last = time.perf_counter()
    fps = 0.0
    start = time.monotonic()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # espejo, como un selfie
            ts = int((time.monotonic() - start) * 1000)
            process_frame(frame, ts, smooth, hands_detector, face_detector, pose_detector)

            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            draw_hud(frame, [f"FPS {fps:4.1f}"])
            cv2.imshow("GestureCatcher", frame)

            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        hands_detector.close()
        if face_detector:
            face_detector.close()
        if pose_detector:
            pose_detector.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
