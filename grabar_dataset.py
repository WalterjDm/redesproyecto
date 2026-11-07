"""Grabación del dataset de señas.

Graba N secuencias de 30 cuadros de una seña y guarda cada una como un arreglo
de forma (30, 258) en dataset/<SEÑA>/<número>.npy. Estos archivos serán la
entrada para entrenar el modelo LSTM en la siguiente etapa.

Antes de cada secuencia hay una pausa con cuenta regresiva para acomodarse.

Uso:
    python grabar_dataset.py --sena HOLA
    python grabar_dataset.py --sena GRACIAS --secuencias 30 --pausa 2

Teclas: Esc para salir antes de terminar (lo ya grabado se conserva).
"""

import argparse
import re
import time
import unicodedata
from pathlib import Path

# extractor va antes que cv2: define la variable que acelera la cámara en Windows.
from extractor import Extractor, abrir_camara, dibujar, leer_cuadro

import cv2
import numpy as np

CUADROS_POR_SECUENCIA = 30
CARPETA_DATASET = Path(__file__).resolve().parent / "dataset"


def normalizar_sena(nombre: str) -> str:
    """'baño' → 'BANO', 'por favor' → 'POR_FAVOR'. El nombre es una carpeta que viaja
    por Git entre Windows y Linux: sin tildes, eñes ni espacios se evitan problemas de
    codificación, y OpenCV tampoco puede escribir esos caracteres en la ventana."""
    sin_tildes = unicodedata.normalize("NFKD", nombre.strip().upper())
    sin_tildes = "".join(c for c in sin_tildes if not unicodedata.combining(c))
    limpio = re.sub(r"[^A-Z0-9]+", "_", sin_tildes).strip("_")
    if not limpio:
        raise SystemExit(f"Nombre de seña inválido: {nombre!r}")
    return limpio


def siguiente_indice(carpeta: Path) -> int:
    existentes = [int(p.stem) for p in carpeta.glob("*.npy") if p.stem.isdigit()]
    return max(existentes, default=-1) + 1


def texto(cuadro, mensaje: str, color=(0, 200, 0), y: int = 30) -> None:
    cv2.putText(cuadro, mensaje, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


def main():
    parser = argparse.ArgumentParser(description="Graba secuencias de una seña")
    parser.add_argument("--sena", required=True, help="Nombre de la seña, p. ej. HOLA")
    parser.add_argument("--secuencias", type=int, default=30)
    parser.add_argument("--pausa", type=float, default=2.0,
                        help="Segundos de cuenta regresiva antes de cada secuencia")
    parser.add_argument("--camara", type=int, default=0)
    args = parser.parse_args()

    sena = normalizar_sena(args.sena)
    if sena != args.sena:
        print(f"La seña se guardará como {sena}")
    carpeta = CARPETA_DATASET / sena
    carpeta.mkdir(parents=True, exist_ok=True)
    inicio = siguiente_indice(carpeta)

    cap = abrir_camara(args.camara)
    extractor = Extractor()
    ventana = f"Grabando {sena}"

    try:
        for n in range(inicio, inicio + args.secuencias):
            # Cuenta regresiva (se sigue procesando para mantener el seguimiento).
            fin_pausa = time.monotonic() + args.pausa
            while time.monotonic() < fin_pausa:
                cuadro = leer_cuadro(cap)
                cuadro = cv2.flip(cuadro, 1)
                _, res_manos, res_postura = extractor.procesar(cuadro)
                dibujar(cuadro, res_manos, res_postura)
                restante = fin_pausa - time.monotonic()
                texto(cuadro, f"{sena} - secuencia {n} - preparate: {restante:.1f} s", (0, 165, 255))
                cv2.imshow(ventana, cuadro)
                if cv2.waitKey(1) & 0xFF == 27:
                    return

            secuencia = []
            sin_manos = 0
            while len(secuencia) < CUADROS_POR_SECUENCIA:
                cuadro = leer_cuadro(cap)
                cuadro = cv2.flip(cuadro, 1)
                vector, res_manos, res_postura = extractor.procesar(cuadro)
                secuencia.append(vector)
                if not res_manos.hand_landmarks:
                    sin_manos += 1
                dibujar(cuadro, res_manos, res_postura)
                texto(cuadro, f"GRABANDO {sena} #{n}: {len(secuencia)}/{CUADROS_POR_SECUENCIA}",
                      (0, 0, 255))
                cv2.imshow(ventana, cuadro)
                if cv2.waitKey(1) & 0xFF == 27:
                    return

            np.save(carpeta / f"{n:03d}.npy", np.stack(secuencia))
            aviso = f" (ojo: {sin_manos} cuadros sin manos)" if sin_manos > 10 else ""
            print(f"Guardada {sena}/{n:03d}.npy{aviso}")
    finally:
        cap.release()
        extractor.cerrar()
        cv2.destroyAllWindows()
        total = len(list(carpeta.glob("*.npy")))
        print(f"Seña {sena}: {total} secuencias en {carpeta}")


if __name__ == "__main__":
    main()
