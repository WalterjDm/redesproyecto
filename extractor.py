"""Extracción de puntos clave (postura y manos) con MediaPipe.

Lo usan captura.py y grabar_dataset.py. Cada cuadro de la cámara se reduce a un
vector de 258 números:

    postura   33 puntos x (x, y, z, visibilidad) = 132
    mano izq. 21 puntos x (x, y, z)              =  63
    mano der. 21 puntos x (x, y, z)              =  63

Si una mano o la postura no aparecen en el cuadro, su parte del vector va en ceros.
"""

import os
import sys
import time
from pathlib import Path
from urllib.request import urlretrieve

# La rueda de OpenCV instalada incluye Qt con el plugin xcb, pero no wayland.
# En Linux se fuerza xcb aunque la sesión exporte QT_QPA_PLATFORM=wayland.
if sys.platform.startswith("linux"):
    os.environ["QT_QPA_PLATFORM"] = "xcb"

# En Windows, el backend de cámara por defecto (Media Foundation) tardaba ~30 s en abrir
# la cámara por sus transformaciones por hardware; sin ellas abre en 0.3 s a 30 cuadros/s.
# OpenCV lee esta variable al importarse: este módulo debe importarse ANTES que cv2.
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

CARPETA = Path(__file__).resolve().parent

MODELOS = {
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    ),
    "pose_landmarker_lite.task": (
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/1/pose_landmarker_lite.task"
    ),
}

N_POSTURA = 33 * 4
N_MANO = 21 * 3
N_TOTAL = N_POSTURA + 2 * N_MANO  # 258


def asegurar_modelo(nombre: str) -> Path:
    """Devuelve la ruta del modelo; si no está, lo descarga de Google."""
    ruta = CARPETA / nombre
    if ruta.exists():
        return ruta
    print(f"Descargando {nombre}...")
    try:
        urlretrieve(MODELOS[nombre], ruta)
    except Exception as error:
        ruta.unlink(missing_ok=True)
        raise RuntimeError(
            f"No se pudo descargar {nombre}. Comprueba tu conexión a internet."
        ) from error
    return ruta


def abrir_camara(indice: int = 0, ancho: int = 640, alto: int = 480,
                 fps: float = 30.0):
    """Abre la cámara con el backend por defecto (en Windows, Media Foundation, ya
    acelerado por la variable de arriba). Si no abre, en Windows prueba DirectShow,
    que abre rápido pero en la prueba se quedó en 15 cuadros/s."""
    cap = cv2.VideoCapture(indice)
    if cap.isOpened():
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, ancho)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, alto)
        cap.set(cv2.CAP_PROP_FPS, fps)
        if sys.platform.startswith("linux"):
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap
    cap.release()
    if sys.platform == "win32":
        cap = cv2.VideoCapture(indice, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    raise RuntimeError("No se pudo abrir la cámara. Verifica el índice o los permisos.")


def leer_cuadro(cap, espera_max: float = 3.0):
    """Lee un cuadro tolerando lecturas vacías momentáneas; solo se considera error si
    la cámara no entrega nada durante `espera_max` segundos. En la prueba del 7 nov eso
    pasó porque otro proceso tenía la cámara abierta: Windows deja abrirla igual, pero
    no entrega imágenes."""
    limite = time.monotonic() + espera_max
    while True:
        ok, cuadro = cap.read()
        if ok and cuadro is not None:
            return cuadro
        if time.monotonic() > limite:
            raise RuntimeError("La cámara no entrega imágenes. ¿La está usando otro programa?")
        time.sleep(0.05)


def leer_modelo(nombre: str) -> bytes:
    """Lee el modelo desde Python y se lo pasa a MediaPipe como bytes.

    En Windows, MediaPipe no puede abrir un model_asset_path que tenga tildes u otros
    caracteres no ASCII (p. ej. una carpeta "Fusión" o "Año"): falla con
    FileNotFoundError aunque el archivo exista. Python sí abre esas rutas.
    """
    return asegurar_modelo(nombre).read_bytes()


def _ajustar_contraste_local(cuadro_bgr, clahe):
    if clahe is None:
        return cuadro_bgr
    ycrcb = cv2.cvtColor(cuadro_bgr, cv2.COLOR_BGR2YCrCb)
    luminancia, croma_rojo, croma_azul = cv2.split(ycrcb)
    luminancia = clahe.apply(luminancia)
    return cv2.cvtColor(
        cv2.merge((luminancia, croma_rojo, croma_azul)),
        cv2.COLOR_YCrCb2BGR,
    )


class Extractor:
    """Envuelve los detectores de manos y de postura de MediaPipe."""

    def __init__(
        self,
        confianza: float = 0.5,
        ancho_procesamiento: int = 640,
        normalizar_iluminacion: bool = False,
    ):
        modo = vision.RunningMode.VIDEO
        if ancho_procesamiento < 160:
            raise ValueError("--ancho-proceso debe ser al menos 160")
        self.ancho_procesamiento = ancho_procesamiento
        self.normalizar_iluminacion = normalizar_iluminacion
        self._clahe = (
            cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
            if normalizar_iluminacion
            else None
        )
        self.manos = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=python.BaseOptions(
                    model_asset_buffer=leer_modelo("hand_landmarker.task")
                ),
                running_mode=modo,
                num_hands=2,
                min_hand_detection_confidence=confianza,
                min_hand_presence_confidence=confianza,
                min_tracking_confidence=confianza,
            )
        )
        self.postura = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=python.BaseOptions(
                    model_asset_buffer=leer_modelo("pose_landmarker_lite.task")
                ),
                running_mode=modo,
                min_pose_detection_confidence=confianza,
                min_tracking_confidence=confianza,
            )
        )
        self._ultimo_ms = -1

    def _marca_de_tiempo(self) -> int:
        # El modo VIDEO exige marcas en milisegundos estrictamente crecientes.
        # Se usa el reloj real (cada cuadro dura ~33 ms), no un contador de 1 en 1.
        ms = int(time.perf_counter() * 1000)  # monotonic() en Windows salta de ~15.6 ms
        if ms <= self._ultimo_ms:
            ms = self._ultimo_ms + 1
        self._ultimo_ms = ms
        return ms

    def procesar(self, cuadro_bgr):
        """Procesa un cuadro YA VOLTEADO en espejo.

        MediaPipe decide si una mano es izquierda o derecha suponiendo una imagen
        en espejo (como una cámara frontal), por eso el cuadro se voltea antes.
        Devuelve (vector de 258 float32, resultado_manos, resultado_postura).
        """
        if cuadro_bgr.shape[1] > self.ancho_procesamiento:
            escala = self.ancho_procesamiento / cuadro_bgr.shape[1]
            alto = max(1, round(cuadro_bgr.shape[0] * escala))
            cuadro_proceso = cv2.resize(
                cuadro_bgr,
                (self.ancho_procesamiento, alto),
                interpolation=cv2.INTER_AREA,
            )
        else:
            cuadro_proceso = cuadro_bgr
        cuadro_proceso = _ajustar_contraste_local(cuadro_proceso, self._clahe)
        rgb = cv2.cvtColor(cuadro_proceso, cv2.COLOR_BGR2RGB)
        imagen = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ms = self._marca_de_tiempo()
        res_manos = self.manos.detect_for_video(imagen, ms)
        res_postura = self.postura.detect_for_video(imagen, ms)
        return vectorizar(res_manos, res_postura), res_manos, res_postura

    def cerrar(self):
        self.manos.close()
        self.postura.close()


def vectorizar(res_manos, res_postura) -> np.ndarray:
    """Convierte los resultados de MediaPipe en el vector de 258 valores."""
    postura = np.zeros(N_POSTURA, dtype=np.float32)
    if res_postura.pose_landmarks:
        postura = np.array(
            [[p.x, p.y, p.z, p.visibility] for p in res_postura.pose_landmarks[0]],
            dtype=np.float32,
        ).flatten()

    izquierda = np.zeros(N_MANO, dtype=np.float32)
    derecha = np.zeros(N_MANO, dtype=np.float32)
    for puntos, lateralidad in zip(res_manos.hand_landmarks, res_manos.handedness):
        valores = np.array([[p.x, p.y, p.z] for p in puntos], dtype=np.float32).flatten()
        if lateralidad[0].category_name == "Left":
            izquierda = valores
        else:
            derecha = valores

    return np.concatenate([postura, izquierda, derecha])


def dibujar(cuadro_bgr, res_manos, res_postura) -> None:
    """Dibuja los puntos y conexiones sobre el cuadro (en el mismo arreglo)."""
    dibujo = vision.drawing_utils
    for puntos in res_postura.pose_landmarks:
        dibujo.draw_landmarks(
            cuadro_bgr, puntos, vision.PoseLandmarksConnections.POSE_LANDMARKS
        )
    for puntos in res_manos.hand_landmarks:
        dibujo.draw_landmarks(
            cuadro_bgr, puntos, vision.HandLandmarksConnections.HAND_CONNECTIONS
        )
