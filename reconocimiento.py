"""Inferencia de señas a partir de ventanas de landmarks."""

import json
import time
from collections import deque
from pathlib import Path

import numpy as np

from caracteristicas import FORMATO, transformar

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
        # Los modelos nuevos guardan el formato de sus datos (valores relativos al cuerpo,
        # ver caracteristicas.py). Un modelo viejo sin ese dato usa los 258 valores crudos.
        formato = str(datos["formato"]) if "formato" in datos.files else "crudo"
        if formato not in (FORMATO, "crudo"):
            raise RuntimeError(f"Formato de modelo desconocido: {formato}")
        self.transformar = transformar if formato == FORMATO else (lambda v: v)
        dimension = self.modelo.input_shape[-1]
        if (len(self.etiquetas) < 2 or self.media.shape != (dimension,)
                or self.desviacion.shape != (dimension,)):
            raise RuntimeError("Los archivos del modelo tienen un formato incompatible.")
        self.confianza_minima = confianza_minima
        self.margen_minimo = margen_minimo
        self._calentar()

    def _calentar(self) -> None:
        """Ejecuta una inferencia para evitar la demora de la primera predicción real."""
        self.probabilidades(np.zeros(FORMA, dtype=np.float32))

    def probabilidades(self, ventana: np.ndarray) -> np.ndarray:
        """Probabilidad de cada seña para una ventana de 30 cuadros crudos."""
        if ventana.shape != FORMA:
            raise ValueError(f"Ventana {ventana.shape}; se esperaba {FORMA}.")
        valores = self.transformar(ventana.astype(np.float32))
        entrada = ((valores - self.media) / self.desviacion)[None, ...]
        return self.modelo(entrada, training=False).numpy()[0]

    def decidir(self, probabilidades: np.ndarray) -> tuple[str | None, float]:
        """Devuelve la seña más probable, o None si no supera confianza y margen."""
        mejores = np.argsort(probabilidades)[-2:]
        indice = int(mejores[-1])
        confianza = float(probabilidades[indice])
        segunda = float(probabilidades[int(mejores[-2])])
        margen = confianza - segunda
        aceptable = confianza >= self.confianza_minima and margen >= self.margen_minimo
        etiqueta = self.etiquetas[indice] if aceptable else None
        return etiqueta, confianza

    def predecir(self, ventana: np.ndarray) -> tuple[str | None, float]:
        return self.decidir(self.probabilidades(ventana))


class VentanaSena:
    """Mantiene los landmarks recientes y limita mensajes repetidos.

    Cada 6 cuadros clasifica la última ventana de 30 y decide con el PROMEDIO de las
    3 últimas predicciones. Antes exigía 3 predicciones idénticas seguidas y borraba
    todo ante una sola duda, así que muchas señas bien hechas no se anunciaban.
    """

    def __init__(
        self,
        reconocedor: Reconocedor,
        salto: int = 6,
        repeticion_s: float = 3.5,
        minimo_manos: float = 0.7,
    ):
        self.reconocedor = reconocedor
        self.cuadros: deque[np.ndarray] = deque(maxlen=FORMA[0])
        self.predicciones: deque[np.ndarray] = deque(maxlen=3)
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

        self.predicciones.append(self.reconocedor.probabilidades(ventana))
        if len(self.predicciones) < self.predicciones.maxlen:
            return None
        promedio = np.mean(self.predicciones, axis=0)
        etiqueta, confianza = self.reconocedor.decidir(promedio)
        if etiqueta is None:
            return None
        if etiqueta == "SIN_SENA":
            self.ultima_etiqueta = None
            return None
        ahora = time.monotonic()
        if etiqueta != self.ultima_etiqueta or ahora - self.ultimo_anuncio >= self.repeticion_s:
            self.ultima_etiqueta = etiqueta
            self.ultimo_anuncio = ahora
            self.cuadros.clear()
            self.predicciones.clear()
            return etiqueta, confianza
        return None
