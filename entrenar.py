"""Entrena un clasificador LSTM con el dataset de señas.

Cada archivo ``dataset/<SEÑA>/*.npy`` debe tener forma (30, 258). El programa:

1. separa para validación sesiones completas que el modelo no ve al entrenar
   (no ventanas sueltas del mismo video, que inflaban el porcentaje);
2. agrega copias en espejo (la seña con la otra mano) y copias con otra posición,
   tamaño, giro y velocidad (``--aumento``), para que el modelo no dependa de la mano
   ni del encuadre;
3. pasa las coordenadas a valores relativos al cuerpo (caracteristicas.py);
4. normaliza usando solo el entrenamiento y guarda todo lo que necesita
   reconocimiento.py.

Uso:
    python entrenar.py
    python entrenar.py --dataset dataset --epochs 40 --aumento 2 --salida modelos

Para el modelo que se usa en la demo, primero se entrena con validación para elegir
el número de épocas y después se entrena con TODAS las grabaciones:
    python entrenar.py --sin-validacion --epochs 12
Así el modelo aprende también de las sesiones que la validación dejaba afuera (por
ejemplo, las grabaciones de la persona que va a hacer las señas).
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from caracteristicas import FORMATO, aumentar, espejo, sesiones, transformar

FORMA = (30, 258)


def cargar_dataset(
    carpeta: Path, validacion: float, semilla: int, excluir: set[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """Carga el dataset y lo separa por sesión en entrenamiento y validación."""
    if not carpeta.is_dir():
        raise SystemExit(f"No existe el dataset: {carpeta}")

    generador = random.Random(semilla)
    senas = sorted(p.name for p in carpeta.iterdir() if p.is_dir() and p.name not in excluir)
    if len(senas) < 2:
        raise SystemExit("Se necesitan al menos dos señas para entrenar.")

    x_train, y_train, x_val, y_val = [], [], [], []
    for indice, sena in enumerate(senas):
        archivos = sorted((carpeta / sena).glob("*.npy"))
        if len(archivos) < 2:
            raise SystemExit(
                f"La seña {sena} necesita al menos 2 secuencias; solo tiene {len(archivos)}."
            )
        matrices = []
        for ruta in archivos:
            matriz = np.load(ruta)
            if matriz.shape != FORMA:
                raise SystemExit(f"{ruta} tiene forma {matriz.shape}; se esperaba {FORMA}.")
            matrices.append(matriz.astype(np.float32))

        grupos = sesiones(matrices)
        distintos = sorted(set(grupos))
        generador.shuffle(distintos)
        if len(distintos) >= 2:
            cantidad = min(max(1, round(len(distintos) * validacion)), len(distintos) - 1)
            de_validacion = set(distintos[:cantidad])
            elegidos = [g in de_validacion for g in grupos]
        else:  # una sola sesión: se separan archivos sueltos
            orden = list(range(len(matrices)))
            generador.shuffle(orden)
            cantidad = min(max(1, round(len(matrices) * validacion)), len(matrices) - 1)
            elegidos = [i in set(orden[:cantidad]) for i in range(len(matrices))]

        for matriz, es_validacion in zip(matrices, elegidos):
            (x_val if es_validacion else x_train).append(matriz)
            (y_val if es_validacion else y_train).append(indice)

    return (np.stack(x_train), np.asarray(y_train, dtype=np.int64),
            np.stack(x_val), np.asarray(y_val, dtype=np.int64), senas)


def construir_modelo(dimension: int, numero_senas: int):
    from tensorflow import keras

    modelo = keras.Sequential(
        [
            keras.Input(shape=(FORMA[0], dimension)),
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
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validacion", type=float, default=0.2)
    parser.add_argument("--aumento", type=int, default=2,
                        help="Copias variadas de cada secuencia de entrenamiento (0 = ninguna)")
    parser.add_argument("--sin-espejo", action="store_true",
                        help="No agregar copias en espejo (seña hecha con la otra mano)")
    parser.add_argument("--sin-validacion", action="store_true",
                        help="Entrenar con todas las grabaciones y --epochs fijas (modelo final)")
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
    if args.aumento < 0:
        raise SystemExit("--aumento no puede ser negativo")

    np.random.seed(args.semilla)
    random.seed(args.semilla)
    excluir = {etiqueta.strip().upper() for etiqueta in args.excluir}
    x_train, y_train, x_val, y_val, senas = cargar_dataset(
        args.dataset, args.validacion, args.semilla, excluir
    )
    if args.sin_validacion:
        x_train = np.concatenate([x_train, x_val])
        y_train = np.concatenate([y_train, y_val])
    print(f"Señas: {', '.join(senas)}")
    print(f"Entrenamiento: {len(x_train)} | validación: {len(x_val)} (sesiones no vistas)")

    if not args.sin_espejo:
        x_train = np.concatenate([x_train, espejo(x_train)])
        y_train = np.concatenate([y_train, y_train])
        print(f"Con copias en espejo: {len(x_train)} secuencias de entrenamiento")

    if args.aumento:
        rng = np.random.default_rng(args.semilla)
        copias = [aumentar(x_train, rng) for _ in range(args.aumento)]
        x_train = np.concatenate([x_train, *copias])
        y_train = np.concatenate([y_train] * (args.aumento + 1))
        print(f"Con aumento x{args.aumento}: {len(x_train)} secuencias de entrenamiento")

    x_train = transformar(x_train)
    x_val = transformar(x_val)
    media = x_train.mean(axis=(0, 1))
    desviacion = x_train.std(axis=(0, 1))
    desviacion[desviacion < 1e-6] = 1.0
    x_train = (x_train - media) / desviacion
    x_val = (x_val - media) / desviacion

    try:
        from tensorflow import keras
    except ImportError as error:
        raise SystemExit(
            "Falta TensorFlow. Instálalo con: "
            "python -m pip install -r requirements.txt, con el Python del entorno "
            "(.venv\\Scripts\\python en Windows, .venv/bin/python en Linux)"
        ) from error
    keras.utils.set_random_seed(args.semilla)

    modelo = construir_modelo(x_train.shape[-1], len(senas))
    args.salida.mkdir(parents=True, exist_ok=True)
    mejor = args.salida / "mejor_modelo.keras"
    callbacks = [] if args.sin_validacion else [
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
        shuffle=True,
        callbacks=callbacks,
        verbose=2,
    )
    modelo.save(args.salida / "modelo_final.keras")
    if args.sin_validacion:
        modelo.save(mejor)
    (args.salida / "etiquetas.json").write_text(
        json.dumps(senas, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    np.savez(args.salida / "normalizacion.npz", media=media, desviacion=desviacion,
             formato=np.array(FORMATO))
    np.save(args.salida / "historial.npy", historial.history, allow_pickle=True)

    if args.sin_validacion:
        print("\nEntrenado con todas las grabaciones: la validación de abajo ya no es "
              "independiente (esas sesiones también se usaron para entrenar).")
    perdida, precision = modelo.evaluate(x_val, y_val, verbose=0)
    print(f"\nValidación final (sesiones no vistas): precisión={precision:.1%}, "
          f"pérdida={perdida:.4f}")
    predichas = modelo.predict(x_val, verbose=0).argmax(axis=1)
    print("Precisión por seña:")
    for indice, sena in enumerate(senas):
        mascara = y_val == indice
        if mascara.any():
            acierto = float(np.mean(predichas[mascara] == indice))
            aviso = "  <- necesita más datos" if acierto < 0.7 else ""
            print(f"  {sena:16} {acierto:6.1%}  ({int(mascara.sum())} secuencias){aviso}")
    print(f"Archivos guardados en {args.salida}/")


if __name__ == "__main__":
    main()
