"""Descarga los modelos de MediaPipe (manos, cara y pose) a models/."""

import urllib.request
from pathlib import Path

BASE = "https://storage.googleapis.com/mediapipe-models"
MODELS = {
    "gesture_recognizer.task": "gesture_recognizer/gesture_recognizer/float16/latest",
    "face_landmarker.task": "face_landmarker/face_landmarker/float16/latest",
    "pose_landmarker_lite.task": "pose_landmarker/pose_landmarker_lite/float16/latest",
}
DEST_DIR = Path(__file__).resolve().parent.parent / "models"

DEST_DIR.mkdir(exist_ok=True)
for name, path in MODELS.items():
    dest = DEST_DIR / name
    if dest.exists():
        print(f"Ya existe: {dest}")
        continue
    url = f"{BASE}/{path}/{name}"
    print(f"Descargando {url}")
    urllib.request.urlretrieve(url, dest)
    print(f"Guardado en {dest} ({dest.stat().st_size / 1e6:.1f} MB)")
