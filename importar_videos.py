"""Importa videos de señas al formato de dataset del proyecto.

Se espera que cada video contenga una sola seña o palabra. El nombre del archivo
se usa como etiqueta, por ejemplo ``Querer.mp4`` se guarda en ``QUERER``.

Uso:
    python importar_videos.py --origen /home/walter/LESHO
    python importar_videos.py --origen /home/walter/LESHO \
        --salida dataset --max-ventanas 6 --paso 15

Los videos originales no se modifican. Para evitar que una sola fuente domine el
dataset, por defecto se generan como máximo seis ventanas por video.
"""

import argparse
import re
import unicodedata
from pathlib import Path

# extractor debe importarse antes que cv2 por la configuración del backend de cámara.
from extractor import Extractor

import cv2
import numpy as np

CUADROS_POR_SECUENCIA = 30
EXTENSIONES = {".mp4", ".mov", ".avi", ".mkv"}


def normalizar_sena(nombre: str) -> str:
    """Convierte el nombre del archivo a una etiqueta segura para una carpeta."""
    sin_tildes = unicodedata.normalize("NFKD", nombre.strip().upper())
    sin_tildes = "".join(c for c in sin_tildes if not unicodedata.combining(c))
    limpio = re.sub(r"[^A-Z0-9]+", "_", sin_tildes).strip("_")
    if not limpio:
        raise ValueError(f"Nombre de seña inválido: {nombre!r}")
    return limpio


def siguiente_indice(carpeta: Path) -> int:
    existentes = [int(p.stem) for p in carpeta.glob("*.npy") if p.stem.isdigit()]
    return max(existentes, default=-1) + 1


def videos_en(origen: Path) -> list[Path]:
    return sorted(
        ruta for ruta in origen.rglob("*")
        if ruta.is_file() and ruta.suffix.lower() in EXTENSIONES
    )


def extraer_landmarks(ruta: Path, extractor: Extractor) -> np.ndarray:
    captura = cv2.VideoCapture(str(ruta))
    if not captura.isOpened():
        raise RuntimeError("no se pudo abrir el video")

    cuadros = []
    try:
        while True:
            ok, cuadro = captura.read()
            if not ok:
                break
            cuadro = cv2.flip(cuadro, 1)
            vector, _, _ = extractor.procesar(cuadro)
            cuadros.append(vector)
    finally:
        captura.release()

    if len(cuadros) < CUADROS_POR_SECUENCIA:
        raise ValueError(
            f"solo tiene {len(cuadros)} cuadros; se necesitan "
            f"al menos {CUADROS_POR_SECUENCIA}"
        )
    return np.stack(cuadros)


def guardar_ventanas(
    cuadros: np.ndarray,
    carpeta: Path,
    paso: int,
    max_ventanas: int | None,
    min_manos: float,
) -> int:
    carpeta.mkdir(parents=True, exist_ok=True)
    indice = siguiente_indice(carpeta)
    candidatas = []
    for inicio in range(0, len(cuadros) - CUADROS_POR_SECUENCIA + 1, paso):
        ventana = cuadros[inicio:inicio + CUADROS_POR_SECUENCIA]
        fraccion_con_manos = float(np.mean(np.any(ventana[:, 132:], axis=1)))
        if fraccion_con_manos >= min_manos:
            candidatas.append((fraccion_con_manos, inicio, ventana))

    # Prioriza ventanas donde las manos aparecen en más cuadros. El orden por inicio
    # mantiene resultados reproducibles cuando varias ventanas tienen igual calidad.
    candidatas.sort(key=lambda item: (-item[0], item[1]))
    if max_ventanas is not None:
        candidatas = candidatas[:max_ventanas]

    for _, _, ventana in sorted(candidatas, key=lambda item: item[1]):
        np.save(carpeta / f"{indice:03d}.npy",
                ventana)
        indice += 1
    return len(candidatas)


def main() -> None:
    parser = argparse.ArgumentParser(description="Importa videos LESHO al dataset")
    parser.add_argument("--origen", type=Path, required=True,
                        help="Carpeta con videos, por ejemplo /home/walter/LESHO")
    parser.add_argument("--salida", type=Path, default=Path("dataset"),
                        help="Carpeta de salida (por defecto: dataset)")
    parser.add_argument("--paso", type=int, default=15,
                        help="Separación entre ventanas en cuadros")
    parser.add_argument("--max-ventanas", type=int, default=6,
                        help="Máximo por video; use 0 para no limitar")
    parser.add_argument("--min-manos", type=float, default=0.7,
                        help="Fracción mínima de cuadros con manos visibles")
    parser.add_argument("--solo", nargs="+", metavar="SEÑA",
                        help="Importar únicamente estas etiquetas normalizadas")
    args = parser.parse_args()

    if not args.origen.is_dir():
        raise SystemExit(f"No existe la carpeta de origen: {args.origen}")
    if args.paso < 1:
        raise SystemExit("--paso debe ser mayor que cero")
    if args.max_ventanas < 0:
        raise SystemExit("--max-ventanas no puede ser negativo")
    if not 0 <= args.min_manos <= 1:
        raise SystemExit("--min-manos debe estar entre 0 y 1")

    videos = videos_en(args.origen)
    if not videos:
        raise SystemExit(f"No se encontraron videos en {args.origen}")
    etiquetas_permitidas = {normalizar_sena(etiqueta) for etiqueta in args.solo or []}
    if etiquetas_permitidas:
        videos = [
            video for video in videos
            if normalizar_sena(video.stem) in etiquetas_permitidas
        ]
    if not videos:
        raise SystemExit("Ningún video coincide con --solo")

    max_ventanas = args.max_ventanas or None
    extractor = Extractor()
    totales: dict[str, int] = {}
    try:
        for numero, video in enumerate(videos, 1):
            etiqueta = normalizar_sena(video.stem)
            try:
                cuadros = extraer_landmarks(video, extractor)
                guardadas = guardar_ventanas(
                    cuadros, args.salida / etiqueta, args.paso, max_ventanas,
                    args.min_manos
                )
            except (OSError, RuntimeError, ValueError) as error:
                print(f"[{numero}/{len(videos)}] OMITIDO {video.name}: {error}")
                continue
            totales[etiqueta] = totales.get(etiqueta, 0) + guardadas
            print(f"[{numero}/{len(videos)}] {video.name} -> "
                  f"{etiqueta}: {guardadas} ventanas")
    finally:
        extractor.cerrar()

    print(f"\nDataset generado en {args.salida}")
    for etiqueta, cantidad in sorted(totales.items()):
        print(f"  {etiqueta}: {cantidad} secuencias")


if __name__ == "__main__":
    main()
