"""Entrena un clasificador LSTM con el dataset de señas.

Cada archivo ``dataset/<SEÑA>/*.npy`` debe tener forma (30, 258). El programa
separa una parte estratificada para validación, normaliza usando únicamente el
conjunto de entrenamiento y guarda todo lo necesario para inferencia posterior.

Uso:
    python entrenar.py
    python entrenar.py --dataset dataset --epochs 40 --salida modelos
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np

FORMA = (30, 258)


def cargar_dataset(
    carpeta: Path, validacion: float, semilla: int, excluir: set[str]
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str], np.ndarray, np.ndarray
]:
    """Carga el dataset y devuelve train/validation con sus etiquetas."""
    if not carpeta.is_dir():
        raise SystemExit(f"No existe el dataset: {carpeta}")

    generador = random.Random(semilla)
    archivos_por_sena: dict[str, list[Path]] = {}
    for sena_dir in sorted(p for p in carpeta.iterdir() if p.is_dir()):
        if sena_dir.name in excluir:
            continue
        archivos = sorted(sena_dir.glob("*.npy"))
        if len(archivos) < 2:
            raise SystemExit(
                f"La seña {sena_dir.name} necesita al menos 2 secuencias; "
                f"solo tiene {len(archivos)}."
            )
        archivos_por_sena[sena_dir.name] = archivos

    senas = sorted(archivos_por_sena)
    if len(senas) < 2:
        raise SystemExit("Se necesitan al menos dos señas para entrenar.")

    entrenamiento: list[tuple[Path, int]] = []
    validacion_archivos: list[tuple[Path, int]] = []
    for indice, sena in enumerate(senas):
        archivos = archivos_por_sena[sena].copy()
        generador.shuffle(archivos)
        cantidad_validacion = max(1, round(len(archivos) * validacion))
        cantidad_validacion = min(cantidad_validacion, len(archivos) - 1)
        validacion_archivos.extend((ruta, indice) for ruta in archivos[:cantidad_validacion])
        entrenamiento.extend((ruta, indice) for ruta in archivos[cantidad_validacion:])

    def cargar(entradas: list[tuple[Path, int]]) -> tuple[np.ndarray, np.ndarray]:
        datos = []
        etiquetas = []
        for ruta, etiqueta in entradas:
            matriz = np.load(ruta)
            if matriz.shape != FORMA:
                raise SystemExit(f"{ruta} tiene forma {matriz.shape}; se esperaba {FORMA}.")
            datos.append(matriz.astype(np.float32))
            etiquetas.append(etiqueta)
        return np.stack(datos), np.asarray(etiquetas, dtype=np.int64)

    x_train, y_train = cargar(entrenamiento)
    x_validacion, y_validacion = cargar(validacion_archivos)
    media = x_train.mean(axis=(0, 1), keepdims=True)
    desviacion = x_train.std(axis=(0, 1), keepdims=True)
    desviacion[desviacion < 1e-6] = 1.0
    return (
        (x_train - media) / desviacion,
        (x_validacion - media) / desviacion,
        y_train,
        y_validacion,
        senas,
        media.reshape(-1),
        desviacion.reshape(-1),
    )


def construir_modelo(numero_senas: int):
    from tensorflow import keras

    modelo = keras.Sequential(
        [
            keras.Input(shape=FORMA),
            keras.layers.Masking(mask_value=0.0),
            keras.layers.LSTM(96, return_sequences=True),
            keras.layers.Dropout(0.3),
            keras.layers.LSTM(64),
            keras.layers.Dropout(0.3),
            keras.layers.Dense(64, activation="relu"),
            keras.layers.Dense(numero_senas, activation="softmax"),
        ]
    )
    modelo.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return modelo


def main() -> None:
    parser = argparse.ArgumentParser(description="Entrena el modelo LSTM de señas")
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--salida", type=Path, default=Path("modelos"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--validacion", type=float, default=0.2)
    parser.add_argument("--semilla", type=int, default=42)
    parser.add_argument("--excluir", nargs="*", default=[],
                        help="Etiquetas que no se incluirán, por ejemplo SALUDO")
    args = parser.parse_args()

    if not 1 <= args.epochs:
        raise SystemExit("--epochs debe ser mayor que cero")
    if not 1 <= args.batch_size:
        raise SystemExit("--batch-size debe ser mayor que cero")
    if not 0 < args.validacion < 0.5:
        raise SystemExit("--validacion debe estar entre 0 y 0.5")

    np.random.seed(args.semilla)
    random.seed(args.semilla)
    excluir = {etiqueta.strip().upper() for etiqueta in args.excluir}
    x_train, x_val, y_train, y_val, senas, media, desviacion = cargar_dataset(
        args.dataset, args.validacion, args.semilla, excluir
    )
    print(f"Señas: {', '.join(senas)}")
    print(f"Entrenamiento: {len(x_train)} | validación: {len(x_val)}")

    try:
        from tensorflow import keras
    except ImportError as error:
        raise SystemExit(
            "Falta TensorFlow. Instálalo con: "
            "python -m pip install -r requirements.txt, con el Python del entorno "
                "(.venv\\Scripts\\python en Windows, .venv/bin/python en Linux)"
        ) from error

    modelo = construir_modelo(len(senas))
    args.salida.mkdir(parents=True, exist_ok=True)
    mejor = args.salida / "mejor_modelo.keras"
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_accuracy", patience=10, restore_best_weights=True
        ),
        keras.callbacks.ModelCheckpoint(
            mejor, monitor="val_accuracy", save_best_only=True
        ),
    ]
    historial = modelo.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=args.epochs,
        batch_size=args.batch_size,
        callbacks=callbacks,
        verbose=2,
    )
    modelo.save(args.salida / "modelo_final.keras")
    (args.salida / "etiquetas.json").write_text(
        json.dumps(senas, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    np.savez(args.salida / "normalizacion.npz", media=media, desviacion=desviacion)
    np.save(args.salida / "historial.npy", historial.history, allow_pickle=True)

    perdida, precision = modelo.evaluate(x_val, y_val, verbose=0)
    print(f"\nValidación final: precisión={precision:.1%}, pérdida={perdida:.4f}")
    print(f"Archivos guardados en {args.salida}/")


if __name__ == "__main__":
    main()
