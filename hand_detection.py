import os
from pathlib import Path
from urllib.request import urlretrieve

# OpenCV incluye el plugin Qt xcb en este entorno; usarlo también en sesiones Wayland.
os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision


MODEL_PATH = Path(__file__).with_name("hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)


def ensure_model() -> None:
    if MODEL_PATH.exists():
        return

    print("Descargando el modelo de detección de manos...")
    try:
        urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as error:
        MODEL_PATH.unlink(missing_ok=True)
        raise RuntimeError(
            "No se pudo descargar hand_landmarker.task. "
            "Comprueba tu conexión a internet."
        ) from error


ensure_model()
options = vision.HandLandmarkerOptions(
    base_options=python.BaseOptions(model_asset_path=str(MODEL_PATH)),
    running_mode=vision.RunningMode.VIDEO,
    num_hands=2,
    min_hand_detection_confidence=0.7,
    min_hand_presence_confidence=0.7,
    min_tracking_confidence=0.7,
)
landmarker = vision.HandLandmarker.create_from_options(options)
mp_draw = vision.drawing_utils
connections = vision.HandLandmarksConnections.HAND_CONNECTIONS

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    landmarker.close()
    raise RuntimeError("No se pudo abrir la cámara. Verifica el índice o los permisos.")

timestamp_ms = 0
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            raise RuntimeError("No se pudo leer un fotograma de la cámara.")

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
        results = landmarker.detect_for_video(mp_image, timestamp_ms)
        timestamp_ms += 1

        for hand_landmarks in results.hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, connections)

        cv2.imshow("Detección de Manos", frame)
        if cv2.waitKey(1) & 0xFF == 27:
            break
finally:
    cap.release()
    landmarker.close()
    cv2.destroyAllWindows()
