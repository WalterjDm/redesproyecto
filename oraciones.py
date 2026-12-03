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
- AYUDAR sola se lee "necesito ayuda".

Decisiones del equipo (dic 2026, con el vocabulario de 22 señas):
- QUERER + AYUDAR se lee "quiero ayudarte".
- QUERER, NECESITAR y PODER se conjugan en primera persona aunque falte YO, y YO y
  NO delante del verbo forman una sola frase: YO + NO + PODER + CAMINAR → "Yo no puedo
  caminar". YO + PODER + AYUDAR se lee literal: "Yo puedo ayudar".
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

# Verbos que después de QUERER, PODER o NECESITAR van en infinitivo: "quiero caminar".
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

# Lo que va después de cada verbo modal cuando no es un verbo de la tabla VERBOS.
DESPUES_DE_QUERER = {
    "AYUDAR": "ayudarte",
}
DESPUES_DE_NECESITAR = {
    "AYUDAR": "ayuda",
}
DESPUES_DE_PODER = {
    "AYUDAR": "ayudar",
}

# Verbos modales: la seña, cómo se conjuga en primera persona y qué puede seguirle.
MODALES = {
    "QUERER": ("quiero", DESPUES_DE_QUERER),
    "NECESITAR": ("necesito", DESPUES_DE_NECESITAR),
    "PODER": ("puedo", DESPUES_DE_PODER),
}

# Palabras sueltas cuyo texto no sale de pasar el nombre a minúsculas.
PALABRAS = {
    "SI": "sí",
}

IGNORADAS = {"SIN_SENA"}  # nunca deberían llegar, pero si llegan no se leen


def _texto_sena(sena: str) -> str:
    """Texto de una seña que no tiene regla: el nombre en minúsculas."""
    if sena in PALABRAS:
        return PALABRAS[sena]
    return sena.replace("_", " ").lower()


def _verbo_modal(limpias: list[str], i: int) -> tuple[str, int]:
    """Conjuga el verbo modal de la posición i y, si lo hay, el complemento que le
    sigue. Devuelve el texto y cuántas señas usó."""
    conjugado, complementos = MODALES[limpias[i]]
    siguiente = limpias[i + 1] if i + 1 < len(limpias) else None
    if siguiente in VERBOS:
        return f"{conjugado} {VERBOS[siguiente]}", 2
    if siguiente in complementos:
        return f"{conjugado} {complementos[siguiente]}", 2
    return conjugado, 1


def armar_oracion(senas: list[str]) -> str | None:
    """Arma una oración a partir de las señas, en el orden en que se hicieron.

    >>> armar_oracion(["HOLA", "QUERER", "AYUDAR"])
    'Hola, quiero ayudarte.'
    >>> armar_oracion(["YO", "NECESITAR", "AYUDAR"])
    'Yo necesito ayuda.'
    >>> armar_oracion(["YO", "PODER", "CAMINAR"])
    'Yo puedo caminar.'
    >>> armar_oracion(["YO", "PODER", "AYUDAR"])
    'Yo puedo ayudar.'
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

    Sin YO, el verbo modal también se conjuga (el modelo puede perder la seña YO):

    >>> armar_oracion(["NECESITAR", "AYUDAR"])
    'Necesito ayuda.'
    >>> armar_oracion(["YO", "NECESITAR", "HABLAR"])
    'Yo necesito hablar.'
    >>> armar_oracion(["PODER"])
    'Puedo.'
    >>> armar_oracion(["NO", "QUERER", "CORRER"])
    'No quiero correr.'
    >>> armar_oracion(["YO", "NO", "PODER", "CAMINAR"])
    'Yo no puedo caminar.'
    >>> armar_oracion(["SI"])
    'Sí.'
    >>> armar_oracion(["SI", "PODER"])
    'Sí, puedo.'
    >>> armar_oracion(["YO", "PODER", "AYUDAR", "GRACIAS"])
    'Yo puedo ayudar, gracias.'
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

    partes: list[str] = []
    i = 0
    while i < len(limpias):
        sena = limpias[i]
        siguiente = limpias[i + 1] if i + 1 < len(limpias) else None

        # YO y NO delante de un verbo forman una sola frase: "yo no puedo caminar".
        j = i
        sujeto = negacion = False
        while j < len(limpias) and limpias[j] in ("YO", "NO"):
            if limpias[j] == "YO":
                sujeto = True
            else:
                negacion = True
            j += 1
        verbo = limpias[j] if j < len(limpias) else None
        if verbo in MODALES or (verbo == "ENTENDER" and j > i):
            prefijo = ("yo " if sujeto else "") + ("no " if negacion else "")
            if verbo == "ENTENDER":
                texto, usadas = "entiendo", 1
            else:
                texto, usadas = _verbo_modal(limpias, j)
            partes.append(prefijo + texto)
            i = j + usadas
            continue

        if sena in SALUDOS:
            partes.append(SALUDOS[sena])
        elif sena in DESPEDIDAS:
            partes.append(DESPEDIDAS[sena])
        elif sena == "SI" and siguiente == "ENTENDER":
            partes.append("sí, entiendo")
            i += 1
        elif sena in FRASES:
            partes.append(FRASES[sena])
        elif sena in VERBOS:
            partes.append(VERBOS[sena])
        else:
            partes.append(_texto_sena(sena))
        i += 1

    oracion = ", ".join(partes)
    if oracion.startswith(("¿", "¡")):
        oracion = oracion[0] + oracion[1].upper() + oracion[2:]
    else:
        oracion = oracion[0].upper() + oracion[1:]
    if not oracion.endswith((".", "?", "!")):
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
