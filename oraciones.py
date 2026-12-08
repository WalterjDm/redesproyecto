"""Convierte la secuencia de señas reconocidas en una oración en español.

Dos piezas:

- armar_oracion(senas): reglas y plantillas para el vocabulario del proyecto.
  HOLA + QUERER + AYUDAR → "Hola, quiero ayudarte."
- Acumulador: junta las señas que llegan del modelo y decide cuándo terminó la
  oración. La oración se cierra cuando las manos dejan de verse durante
  PAUSA_MANOS_S segundos (el usuario bajó las manos) o, como respaldo, cuando pasan
  ESPERA_MAXIMA_S segundos sin una seña nueva.

No depende de TensorFlow ni de la red: se puede probar solo.

Decisiones del equipo (17 nov 2026):
- ENFERMO_ENFERMA se lee "me siento mal": la seña no indica el género de quien la hace.
- AYUDAR sola se lee "necesito ayuda"; QUERER + AYUDAR, "quiero ayudarte".
"""

PAUSA_MANOS_S = 1.0     # manos abajo durante este tiempo → fin de la oración
ESPERA_MAXIMA_S = 4.0   # sin señas nuevas durante este tiempo → fin de la oración

# Señas que funcionan como saludo al principio de la oración.
SALUDOS = {
    "HOLA": "hola",
    "SALUDO": "hola",
    "BUENOS_DIAS": "buenos días",
    "BUENAS_TARDES": "buenas tardes",
}

DESPEDIDAS = {
    "ADIOS": "adiós",
}

# Verbos que después de QUERER van en infinitivo: "quiero caminar".
VERBOS = {
    "CAMINAR": "caminar",
    "CORRER": "correr",
    "ENTENDER": "entender",
    "HABLAR": "hablar",
}

# Señas que forman una frase completa por sí solas.
FRASES = {
    "AYUDAR": "necesito ayuda",
    "ENFERMO_ENFERMA": "me siento mal",
}

# Lo que va después de "quiero" cuando no es un verbo de la tabla VERBOS.
DESPUES_DE_QUERER = {
    "AYUDAR": "ayudarte",
}

PALABRAS = {
    "AGUA": "agua",
    "BEBER": "beber",
    "CASA": "casa",
    "COMER": "comer",
    "DONDE": "dónde",
    "IR": "ir",
    "QUE": "qué",
    "SI": "sí",
    "TENER": "tener",
    "TU": "tú",
}

IGNORADAS = {"SIN_SENA"}  # nunca deberían llegar, pero si llegan no se leen


def _texto_sena(sena: str) -> str:
    """Texto de una seña que no tiene regla: el nombre en minúsculas."""
    return sena.replace("_", " ").lower()


def armar_oracion(senas: list[str]) -> str | None:
    """Arma una oración a partir de las señas, en el orden en que se hicieron.

    >>> armar_oracion(["HOLA", "QUERER", "AYUDAR"])
    'Hola, quiero ayudarte.'
    >>> armar_oracion(["YO", "NECESITAR", "AYUDAR"])
    'Yo necesito ayuda.'
    >>> armar_oracion(["YO", "PODER", "CAMINAR"])
    'Yo puedo caminar.'
    >>> armar_oracion(["YO", "PODER", "AYUDAR"])
    '¿Me puedes ayudar?'
    >>> armar_oracion(["NO", "ENTENDER"])
    'No entiendo.'
    >>> armar_oracion(["YO", "QUERER", "ENTENDER"])
    'Yo quiero entender.'
    >>> armar_oracion(["SI", "ENTENDER"])
    'Sí, entiendo.'
    >>> armar_oracion(["BUENAS_TARDES"])
    'Buenas tardes.'
    >>> armar_oracion(["ADIOS"])
    'Adiós.'
    >>> armar_oracion(["YO", "PODER", "CAMINAR", "PREGUNTA"])
    '¿Yo puedo caminar?'
    >>> armar_oracion(["YO", "BIEN"])
    'Estoy bien.'
    >>> armar_oracion(["TU", "TENER", "AGUA", "PREGUNTA"])
    '¿Tienes agua?'
    >>> armar_oracion(["YO", "PODER", "AYUDAR", "PREGUNTA"])
    '¿Me puedes ayudar?'
    >>> armar_oracion(["DONDE"])
    'Dónde.'
    >>> armar_oracion(["DONDE", "PREGUNTA"])
    '¿Dónde?'
    >>> armar_oracion(["SI"])
    'Sí.'
    >>> armar_oracion(["PREGUNTA"]) is None
    True
    """
    # Quitar señas ignoradas y repeticiones seguidas (HOLA HOLA → HOLA).
    limpias: list[str] = []
    for sena in senas:
        if sena in IGNORADAS:
            continue
        if not limpias or limpias[-1] != sena:
            limpias.append(sena)
    if not limpias:
        return None

    es_pregunta = "PREGUNTA" in limpias
    limpias = [sena for sena in limpias if sena != "PREGUNTA"]
    if not limpias:
        return None

    partes: list[str] = []
    i = 0
    while i < len(limpias):
        sena = limpias[i]
        siguiente = limpias[i + 1] if i + 1 < len(limpias) else None
        tercera = limpias[i + 2] if i + 2 < len(limpias) else None

        if sena in SALUDOS:
            partes.append(SALUDOS[sena])
        elif sena in DESPEDIDAS:
            partes.append(DESPEDIDAS[sena])
        elif sena == "NO" and siguiente == "ENTENDER":
            partes.append("no entiendo")
            i += 1
        elif sena == "SI" and siguiente == "ENTENDER":
            partes.append("sí, entiendo")
            i += 1
        elif sena == "YO" and siguiente == "BIEN":
            partes.append("estoy bien")
            i += 1
        elif sena == "TU" and siguiente == "TENER" and tercera == "AGUA":
            partes.append("tienes agua")
            i += 2
        elif sena == "YO" and siguiente == "PODER" and tercera == "AYUDAR":
            partes.append("¿me puedes ayudar?")
            i += 2
        elif sena == "YO" and siguiente == "NECESITAR":
            if tercera == "AYUDAR":
                partes.append("yo necesito ayuda")
                i += 2
            else:
                partes.append("yo necesito")
                i += 1
        elif sena == "YO" and siguiente == "PODER" and tercera in VERBOS:
            partes.append(f"yo puedo {VERBOS[tercera]}")
            i += 2
        elif sena == "YO" and siguiente == "QUERER" and tercera in VERBOS:
            partes.append(f"yo quiero {VERBOS[tercera]}")
            i += 2
        elif sena == "QUERER":
            if siguiente in VERBOS:
                partes.append(f"quiero {VERBOS[siguiente]}")
                i += 1
            elif siguiente in DESPUES_DE_QUERER:
                partes.append(f"quiero {DESPUES_DE_QUERER[siguiente]}")
                i += 1
            else:
                partes.append("quiero")
        elif sena in FRASES:
            partes.append(FRASES[sena])
        elif sena in VERBOS:
            partes.append(VERBOS[sena])
        elif sena in PALABRAS:
            partes.append(PALABRAS[sena])
        else:
            partes.append(_texto_sena(sena))
        i += 1

    if len(partes) > 1 and limpias[0] in SALUDOS:
        oracion = f"{partes[0]}, {' '.join(partes[1:])}"
    else:
        oracion = " ".join(partes)
    if oracion.startswith(("¿", "¡")):
        oracion = oracion[0] + oracion[1].upper() + oracion[2:]
    else:
        oracion = oracion[0].upper() + oracion[1:]
    if es_pregunta:
        contenido = oracion.lstrip("¿¡").rstrip(".!?")
        oracion = f"¿{contenido}?"
    elif not oracion.endswith((".", "?", "!")):
        oracion += "."
    return oracion


class Acumulador:
    """Junta señas de un cliente de captura y detecta el fin de la oración.

    Los tiempos se pasan como parámetro (segundos de un reloj monótono) para poder
    probarlo sin esperar de verdad.
    """

    def __init__(self, pausa_manos_s: float = PAUSA_MANOS_S,
                 espera_maxima_s: float = ESPERA_MAXIMA_S):
        self.pausa_manos_s = pausa_manos_s
        self.espera_maxima_s = espera_maxima_s
        self.senas: list[str] = []
        self.ultima_sena_t: float | None = None
        self.sin_manos_desde: float | None = None

    def agregar_sena(self, sena: str, t: float) -> None:
        self.senas.append(sena)
        self.ultima_sena_t = t

    def actualizar(self, hay_manos: bool, t: float) -> tuple[str, list[str]] | None:
        """Se llama con cada cuadro recibido. Devuelve (oración, señas) cuando la
        oración terminó, o None mientras siga abierta."""
        if hay_manos:
            self.sin_manos_desde = None
        elif self.sin_manos_desde is None:
            self.sin_manos_desde = t

        if not self.senas:
            return None
        manos_abajo = (self.sin_manos_desde is not None
                       and t - self.sin_manos_desde >= self.pausa_manos_s)
        sin_senas_nuevas = t - self.ultima_sena_t >= self.espera_maxima_s
        if not (manos_abajo or sin_senas_nuevas):
            return None

        senas = self.senas
        self.senas = []
        self.ultima_sena_t = None
        oracion = armar_oracion(senas)
        return (oracion, senas) if oracion else None
