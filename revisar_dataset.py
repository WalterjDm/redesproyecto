"""Revisión del dataset grabado con grabar_dataset.py.

Para cada seña cuenta las secuencias y señala las que conviene borrar y volver a
grabar: archivos con la forma equivocada, o secuencias donde las manos no se vieron
en muchos cuadros. ``SIN_SENA`` es la excepción: las manos ausentes son ejemplos
válidos para esa clase.

Uso:
    python revisar_dataset.py
    python revisar_dataset.py --minimo 30 --max-sin-manos 0.3

No necesita cámara ni MediaPipe.
"""

import argparse
from pathlib import Path

import numpy as np

CARPETA_DATASET = Path(__file__).resolve().parent / "dataset"
FORMA = (30, 258)
POSTURA = 132  # las columnas 132..257 son las dos manos


def revisar_secuencia(ruta: Path) -> tuple[str | None, float]:
    """Devuelve (problema o None, fracción de cuadros sin ninguna mano)."""
    try:
        datos = np.load(ruta)
    except (OSError, ValueError) as error:
        return f"no se pudo leer ({error})", 1.0
    if datos.shape != FORMA:
        return f"forma {datos.shape}, se esperaba {FORMA}", 1.0
    manos = datos[:, POSTURA:]
    sin_manos = float(np.mean(~manos.any(axis=1)))
    sin_postura = float(np.mean(~datos[:, :POSTURA].any(axis=1)))
    if sin_postura > 0.5:
        return f"sin cuerpo en {sin_postura:.0%} de los cuadros", sin_manos
    return None, sin_manos


def main():
    parser = argparse.ArgumentParser(description="Revisa el dataset de señas")
    parser.add_argument("--carpeta", type=Path, default=CARPETA_DATASET)
    parser.add_argument("--minimo", type=int, default=30,
                        help="Secuencias mínimas recomendadas por seña")
    parser.add_argument("--max-sin-manos", type=float, default=0.3,
                        help="Fracción máxima de cuadros sin manos antes de marcar la secuencia")
    args = parser.parse_args()

    if not args.carpeta.is_dir():
        raise SystemExit(f"No existe {args.carpeta}. Graba primero con grabar_dataset.py.")

    senas = sorted(d for d in args.carpeta.iterdir() if d.is_dir())
    if not senas:
        raise SystemExit(f"{args.carpeta} no tiene señas grabadas.")

    total = 0
    por_revisar = []
    print(f"{'Seña':<14}{'Secuencias':>11}{'Útiles':>8}{'Sin manos (prom.)':>19}")
    for carpeta in senas:
        archivos = sorted(carpeta.glob("*.npy"))
        utiles = 0
        fracciones = []
        for ruta in archivos:
            problema, sin_manos = revisar_secuencia(ruta)
            fracciones.append(sin_manos)
            if (problema is None and carpeta.name != "SIN_SENA"
                    and sin_manos > args.max_sin_manos):
                problema = f"sin manos en {sin_manos:.0%} de los cuadros"
            if problema:
                por_revisar.append((ruta, problema))
            else:
                utiles += 1
        total += utiles
        promedio = f"{np.mean(fracciones):.0%}" if fracciones else "-"
        aviso = "" if utiles >= args.minimo else f"   ← faltan {args.minimo - utiles}"
        print(f"{carpeta.name:<14}{len(archivos):>11}{utiles:>8}{promedio:>19}{aviso}")

    print(f"\n{len(senas)} señas, {total} secuencias útiles.")
    if por_revisar:
        print(f"\nConviene borrar y volver a grabar estas {len(por_revisar)}:")
        for ruta, problema in por_revisar:
            print(f"  {ruta.parent.name}/{ruta.name}: {problema}")


if __name__ == "__main__":
    main()
