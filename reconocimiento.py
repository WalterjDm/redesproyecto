"""Inferencia de señas a partir de ventanas de landmarks."""

import json
import time
from collections import deque
from pathlib import Path

import numpy as np

FORMA = (30, 258)


class Reconocedor:
    """Carga el modelo LSTM y clasifica ventanas de 30 cuadros."""

    def __init__(self, carpeta: Path = Path("modelos"), confianza_minima: float = 0.70,
                 margen_minimo: float = 0.08):
        try:
            from tensorflow import keras
        except ImportError as error:
            raise RuntimeError(
                "No se pudo cargar TensorFlow. Ejecuta: "
                "python -m pip install -r requirements.txt, con el Python del entorno "
                "(.venv\\Scripts\\python en Windows, .venv/bin/python en Linux)"
            ) from error

        modelo = carpeta / "mejor_modelo.keras"
        etiquetas = carpeta / "etiquetas.json"
        normalizacion = carpeta / "normalizacion.npz"
        faltantes = [str(ruta) for ruta in (modelo, etiquetas, normalizacion) if not ruta.exists()]
        if faltantes:
            raise RuntimeError(
                "Faltan archivos del modelo: " + ", ".join(faltantes) +
                ". Ejecuta entrenar.py primero."
            )

        self.modelo = keras.models.load_model(modelo)
        self.etiquetas = json.loads(etiquetas.read_text(encoding="utf-8"))
        datos = np.load(normalizacion)
        self.media = datos["media"].astype(np.float32)
        self.desviacion = datos["desviacion"].astype(np.float32)
        if len(self.etiquetas) < 2 or self.media.shape != (258,) or self.desviacion.shape != (258,):
            raise RuntimeError("Los archivos del modelo tienen un formato incompatible.")
        self.confianza_minima = confianza_minima
        self.margen_minimo = margen_minimo
        self._calentar()

    def _calentar(self) -> None:
        """Ejecuta una inferencia para evitar la demora de la primera predicción real."""
        self.modelo.predict(np.zeros((1, *FORMA), dtype=np.float32), verbose=0)

    def predecir(self, ventana: np.ndarray) -> tuple[str | None, float]:
        if ventana.shape != FORMA:
            raise ValueError(f"Ventana {ventana.shape}; se esperaba {FORMA}.")
        entrada = ((ventana.astype(np.float32) - self.media) / self.desviacion)[None, ...]
        probabilidades = self.modelo.predict(entrada, verbose=0)[0]
        mejores = np.argsort(probabilidades)[-2:]
        indice = int(mejores[-1])
        confianza = float(probabilidades[indice])
        segunda = float(probabilidades[int(mejores[-2])])
        margen = confianza - segunda
        aceptable = confianza >= self.confianza_minima and margen >= self.margen_minimo
        etiqueta = self.etiquetas[indice] if aceptable else None
        return etiqueta, confianza


class VentanaSena:
    """Mantiene los landmarks recientes y limita mensajes repetidos."""

    def __init__(
        self,
        reconocedor: Reconocedor,
        salto: int = 6,
        repeticion_s: float = 3.5,
        minimo_manos: float = 0.7,
    ):
        self.reconocedor = reconocedor
        self.cuadros: deque[np.ndarray] = deque(maxlen=FORMA[0])
        self.predicciones: deque[str] = deque(maxlen=3)
        self.salto = salto
        self.recibidos = 0
        self.ultima_etiqueta: str | None = None
        self.ultimo_anuncio = 0.0
        self.repeticion_s = repeticion_s
        self.minimo_manos = minimo_manos

    def agregar(self, vector: np.ndarray) -> tuple[str | None, float] | None:
        if vector.shape != (258,):
            raise ValueError(f"Vector {vector.shape}; se esperaban 258 valores.")
        self.cuadros.append(vector)
        self.recibidos += 1
        if len(self.cuadros) < FORMA[0] or self.recibidos % self.salto:
            return None

        ventana = np.stack(self.cuadros)
        cuadros_con_manos = np.any(ventana[:, 132:], axis=1)
        manos_suficientes = float(np.mean(cuadros_con_manos)) >= self.minimo_manos
        if not manos_suficientes:
            self.predicciones.clear()
            self.ultima_etiqueta = None
            if len(self.cuadros) == FORMA[0]:
                self.cuadros.clear()
            return None

        etiqueta, confianza = self.reconocedor.predecir(ventana)
        if etiqueta is None:
            self.predicciones.clear()
            return None
        if etiqueta == "SIN_SENA":
            self.predicciones.clear()
            self.ultima_etiqueta = None
            return None
        self.predicciones.append(etiqueta)
        if len(self.predicciones) < 3 or self.predicciones.count(etiqueta) < 3:
            return None
        ahora = time.monotonic()
        if etiqueta != self.ultima_etiqueta or ahora - self.ultimo_anuncio >= self.repeticion_s:
            self.ultima_etiqueta = etiqueta
            self.ultimo_anuncio = ahora
            self.cuadros.clear()
            self.predicciones.clear()
            return etiqueta, confianza
        return None
