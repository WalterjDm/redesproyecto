"""Transformación de las ventanas de puntos clave antes de entrar al modelo.

Los 258 valores que entrega extractor.py son coordenadas de la IMAGEN (de 0 a 1).
Con ellas, la misma seña hecha más a la izquierda, más lejos de la cámara o por una
persona más alta parece distinta, y el modelo termina aprendiendo dónde estaba la
persona en cada grabación en lugar del movimiento de las manos.

transformar() cambia esas coordenadas por otras relativas al cuerpo:

    postura  25 puntos de la cintura para arriba, centrados en el punto medio de
             los hombros y divididos entre el ancho de hombros       25 x 4 = 100
    cada mano forma de la mano: los 21 puntos respecto de su muñeca,
             divididos entre el tamaño de la mano                    21 x 3 =  63
             posición de la muñeca respecto de los hombros                    2
             1 si la mano está en el cuadro, 0 si no                          1

Total: 100 + 2 x 66 = 232 valores por cuadro.

Entrenamiento y reconocimiento deben usar la misma transformación: entrenar.py
guarda FORMATO en normalizacion.npz y reconocimiento.py la aplica si lo encuentra.
"""

import numpy as np

FORMATO = "relativo-v1"
CUADROS = 30
N_POSTURA = 132
N_MANO = 63
DIMENSION = 25 * 4 + 2 * (N_MANO + 3)  # 232


def transformar(ventanas: np.ndarray) -> np.ndarray:
    """(n, 30, 258) o (30, 258) en coordenadas de imagen -> (n, 30, 232) relativas."""
    una = ventanas.ndim == 2
    x = np.asarray(ventanas, dtype=np.float32)
    if una:
        x = x[None]
    n, t = x.shape[:2]

    postura = x[:, :, :N_POSTURA].reshape(n, t, 33, 4)
    hay_postura = postura[:, :, 0, 3] > 0
    centro = (postura[:, :, 11, :2] + postura[:, :, 12, :2]) / 2
    escala = np.linalg.norm(postura[:, :, 11, :2] - postura[:, :, 12, :2], axis=-1)
    # En los cuadros donde no se detectó el cuerpo se usa el promedio de la ventana.
    for i in range(n):
        if hay_postura[i].any():
            centro[i, ~hay_postura[i]] = centro[i, hay_postura[i]].mean(axis=0)
            escala[i, ~hay_postura[i]] = escala[i, hay_postura[i]].mean()
        else:
            centro[i] = 0.5
            escala[i] = 0.3
    escala = np.maximum(escala, 0.05)

    superior = postura[:, :, :25, :].copy()
    superior[..., :2] = (superior[..., :2] - centro[:, :, None]) / escala[:, :, None, None]
    superior[..., 2] /= escala[:, :, None]
    superior[~hay_postura] = 0
    partes = [superior.reshape(n, t, -1)]

    for inicio in (N_POSTURA, N_POSTURA + N_MANO):
        mano = x[:, :, inicio:inicio + N_MANO].reshape(n, t, 21, 3)
        presente = np.any(mano != 0, axis=(2, 3))
        muneca = mano[:, :, :1, :]
        forma = mano - muneca
        tamano = np.linalg.norm(forma[:, :, 9, :2], axis=-1)  # muñeca -> nudillo medio
        forma = forma / np.maximum(tamano, 1e-3)[:, :, None, None]
        posicion = (muneca[:, :, 0, :2] - centro) / escala[:, :, None]
        bloque = np.concatenate(
            [forma.reshape(n, t, -1), posicion, presente[..., None].astype(np.float32)],
            axis=-1,
        )
        bloque[~presente] = 0
        partes.append(bloque)

    salida = np.concatenate(partes, axis=-1).astype(np.float32)
    return salida[0] if una else salida


def aumentar(ventanas: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Copias de las ventanas crudas con otra posición, tamaño, giro y velocidad.

    Simula que la seña la hace otra persona o con otro encuadre. Se aplica sobre los
    258 valores originales, antes de transformar().
    """
    x = np.array(ventanas, dtype=np.float32, copy=True)
    for i in range(len(x)):
        escala = rng.uniform(0.8, 1.2)
        dx, dy = rng.uniform(-0.12, 0.12, 2)
        angulo = rng.uniform(-0.15, 0.15)
        c, s = np.cos(angulo), np.sin(angulo)
        for a, b, paso in ((0, N_POSTURA, 4), (N_POSTURA, N_POSTURA + N_MANO, 3),
                           (N_POSTURA + N_MANO, N_POSTURA + 2 * N_MANO, 3)):
            bloque = x[i, :, a:b].reshape(CUADROS, -1, paso)
            visible = np.any(bloque[..., :3] != 0, axis=-1)
            xy = bloque[..., :2] - 0.5
            xy = np.stack([c * xy[..., 0] - s * xy[..., 1],
                           s * xy[..., 0] + c * xy[..., 1]], axis=-1)
            xy = xy * escala + 0.5 + np.array([dx, dy])
            bloque[..., :2] = np.where(visible[..., None], xy, 0)
            x[i, :, a:b] = bloque.reshape(CUADROS, -1)
        # Velocidad: la seña hecha entre un 20 % más lenta y un 25 % más rápida.
        factor = rng.uniform(0.8, 1.25)
        desfase = rng.uniform(0, max(0.0, (CUADROS - 1) * (1 - factor)))
        indices = np.round(np.arange(CUADROS) * factor + desfase)
        x[i] = x[i, np.clip(indices, 0, CUADROS - 1).astype(int)]
    return x


# Pares izquierda/derecha de los 33 puntos de postura de MediaPipe (ojos, orejas, boca,
# hombros, codos, muñecas, dedos, caderas, rodillas, tobillos, talones, pies).
PARES_POSTURA = [(1, 4), (2, 5), (3, 6), (7, 8), (9, 10), (11, 12), (13, 14), (15, 16),
                 (17, 18), (19, 20), (21, 22), (23, 24), (25, 26), (27, 28), (29, 30),
                 (31, 32)]


def espejo(ventanas: np.ndarray) -> np.ndarray:
    """La misma seña vista en espejo: x -> 1 - x e izquierda y derecha intercambiadas.

    Con estas copias el modelo reconoce la seña hecha con cualquiera de las dos manos
    y con cámaras que entregan la imagen ya volteada. Se aplica a los 258 valores
    crudos, antes de transformar().
    """
    x = np.array(ventanas, dtype=np.float32, copy=True)
    n = len(x)
    postura = x[:, :, :N_POSTURA].reshape(n, CUADROS, 33, 4)
    visible = np.any(postura[..., :3] != 0, axis=-1)
    postura[..., 0] = np.where(visible, 1 - postura[..., 0], 0)
    orden = list(range(33))
    for izq, der in PARES_POSTURA:
        orden[izq], orden[der] = der, izq
    postura = postura[:, :, orden]
    manos = []
    for inicio in (N_POSTURA, N_POSTURA + N_MANO):
        mano = x[:, :, inicio:inicio + N_MANO].reshape(n, CUADROS, 21, 3).copy()
        presente = np.any(mano != 0, axis=-1)
        mano[..., 0] = np.where(presente, 1 - mano[..., 0], 0)
        manos.append(mano.reshape(n, CUADROS, -1))
    # La mano izquierda pasa a ser la derecha y viceversa.
    return np.concatenate([postura.reshape(n, CUADROS, -1), manos[1], manos[0]], axis=-1)


def sesiones(ventanas: list[np.ndarray], tolerancia: float = 0.06) -> list[int]:
    """Numera las grabaciones de una misma sesión dentro de una seña.

    Dos archivos seguidos son de la misma sesión si se solapan (ventanas del mismo
    video) o si el cuerpo está en la misma posición de la imagen. Sirve para que la
    validación use sesiones que el modelo no vio: si mezcla ventanas del mismo video,
    el porcentaje sale inflado.
    """
    grupos, actual, anterior, firma_anterior = [], -1, None, None
    for x in ventanas:
        postura = x[:, :N_POSTURA].reshape(CUADROS, 33, 4)
        con_cuerpo = postura[:, 0, 3] > 0
        firma = None
        if con_cuerpo.any():
            p = postura[con_cuerpo]
            firma = np.array([p[:, 0, 0].mean(), p[:, 0, 1].mean(),
                              np.abs(p[:, 11, 0] - p[:, 12, 0]).mean()])
        misma = False
        if anterior is not None:
            misma = any(np.array_equal(anterior[k:], x[:CUADROS - k]) for k in range(1, CUADROS))
            if not misma and firma is not None and firma_anterior is not None:
                misma = bool(np.all(np.abs(firma - firma_anterior) < tolerancia))
        if not misma:
            actual += 1
        grupos.append(actual)
        anterior, firma_anterior = x, firma
    return grupos
