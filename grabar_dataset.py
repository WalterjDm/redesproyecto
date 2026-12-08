"""Grabación del dataset de señas.

Graba N secuencias de una seña y guarda cada una como un arreglo
de forma (30, 258) en dataset/<SEÑA>/<número>.npy. Estos archivos serán la
entrada para entrenar el modelo LSTM en la siguiente etapa.

Antes de cada secuencia hay una pausa con cuenta regresiva para acomodarse.
La duración de captura puede ser mayor que un segundo; al final se remuestrea
temporalmente a 30 cuadros para conservar el formato del modelo.

Uso:
    python grabar_dataset.py --sena HOLA
    python grabar_dataset.py --sena GRACIAS --secuencias 30 --pausa 2
    python grabar_dataset.py --sena BUENOS_DIAS --duracion 2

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
    codificación en los nombres de archivo."""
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
    parser.add_argument("--duracion", type=float, default=1.0,
                        help="Segundos para hacer la seña antes de remuestrear a 30 cuadros")
    parser.add_argument("--camara", type=int, default=0)
    parser.add_argument("--ancho", type=int, default=640)
    parser.add_argument("--alto", type=int, default=480)
    parser.add_argument("--normalizar-iluminacion", action="store_true",
                        help="Mejorar contraste local antes de detectar manos y postura")
    args = parser.parse_args()

    if args.duracion <= 0:
        raise SystemExit("--duracion debe ser mayor que cero")

    sena = normalizar_sena(args.sena)
    if sena != args.sena:
        print(f"La seña se guardará como {sena}")
    carpeta = CARPETA_DATASET / sena
    carpeta.mkdir(parents=True, exist_ok=True)
    inicio = siguiente_indice(carpeta)

    cap = abrir_camara(args.camara, ancho=args.ancho, alto=args.alto)
    extractor = Extractor(normalizar_iluminacion=args.normalizar_iluminacion)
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

            secuencia_cruda = []
            sin_manos = 0
            inicio_captura = time.monotonic()
            while (time.monotonic() - inicio_captura < args.duracion
                   or len(secuencia_cruda) < CUADROS_POR_SECUENCIA):
                cuadro = leer_cuadro(cap)
                cuadro = cv2.flip(cuadro, 1)
                vector, res_manos, res_postura = extractor.procesar(cuadro)
                secuencia_cruda.append(vector)
                if not res_manos.hand_landmarks:
                    sin_manos += 1
                dibujar(cuadro, res_manos, res_postura)
                transcurrido = time.monotonic() - inicio_captura
                texto(cuadro, f"GRABANDO {sena} #{n}: {transcurrido:.1f}/{args.duracion:.1f} s",
                      (0, 0, 255))
                cv2.imshow(ventana, cuadro)
                if cv2.waitKey(1) & 0xFF == 27:
                    return

            indices = np.linspace(
                0, len(secuencia_cruda) - 1, CUADROS_POR_SECUENCIA
            ).round().astype(int)
            secuencia = [secuencia_cruda[indice] for indice in indices]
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
